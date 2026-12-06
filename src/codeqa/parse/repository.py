"""Repository discovery and revision-aware source access."""

import errno
import os
import re
import stat
import subprocess
import tokenize
from collections.abc import Callable, Iterator
from contextlib import ExitStack
from dataclasses import dataclass
from functools import cache
from io import BytesIO
from pathlib import Path, PurePosixPath

from pathspec import GitIgnoreSpec
from pathspec.patterns.gitwildmatch import GitWildMatchPattern, GitWildMatchPatternError

from codeqa.errors import RepositoryError

_TEXT_EXTENSIONS = {".py", ".md", ".rst", ".toml", ".ini", ".cfg", ".yaml", ".yml", ".json", ".txt"}
_EXCLUDED_DIRS = {"__pycache__", "venv", "private", "credentials", "secrets", "keys"}
_ROOT_ARTIFACTS = {"models", "data", "results"}
_SECRET_NAMES = {
    "credential",
    "credentials",
    "secret",
    "secrets",
    "client_secret",
    "client_secrets",
    "private_key",
    "private-key",
    "key",
    "keys",
    "api_key",
}
_SECRET_PREFIXES = (
    "id_rsa",
    "id_ed25519",
    "id_ecdsa",
    "id_dsa",
    "client_secret_",
    "private_key_",
)
_REGULAR_MODES = {b"100644", b"100755"}
_MAX_IGNORE_BYTES = 1024 * 1024
_IgnoreLoader = Callable[[str], GitIgnoreSpec | None]


@dataclass(frozen=True, slots=True)
class _Blob:
    oid: bytes
    size: int | None


@dataclass(frozen=True, slots=True)
class RepositoryReader:
    root: Path
    max_file_bytes: int = 1024 * 1024

    def __post_init__(self) -> None:
        if self.max_file_bytes <= 0:
            raise RepositoryError("Maximum source file size must be positive")

    def paths(self, *, revision: str | None = None) -> Iterator[str]:
        """Yield safe source paths from the working tree, a Git tree, or the Git index."""
        if revision is None:
            yield from sorted(self._worktree_paths())
            return

        entries = self._git_entries(revision)
        load_ignore = cache(lambda directory: self._git_ignore(entries, directory))
        candidates = [
            path for path in sorted(entries) if _safe_path(path) and not _ignored(path, load_ignore)
        ]
        if revision == ":index" and candidates:
            batch = b"\n".join(entries[path].oid for path in candidates) + b"\n"
            sizes = self._git("cat-file", "--batch-check=%(objectsize)", data=batch).splitlines()
            if len(sizes) != len(candidates) or not all(size.isdigit() for size in sizes):
                raise RepositoryError("Cannot inspect blobs in the Git index")
            for path, object_size in zip(candidates, sizes, strict=True):
                if int(object_size) <= self.max_file_bytes:
                    yield path
        else:
            for path in candidates:
                size = entries[path].size
                if size is not None and size <= self.max_file_bytes:
                    yield path

    def read(self, path: str, *, revision: str | None = None) -> str:
        """Read a verified regular source file, without checking out another revision."""
        if not _safe_path(path):
            raise RepositoryError("Source path is not allowed")
        try:
            if revision is None:
                if _ignored(path, self._worktree_ignore):
                    raise RepositoryError(f"Ignored source path: {path}")
                data = self._worktree_bytes(path, self.max_file_bytes)
            else:
                parents = PurePosixPath(path).parents
                targets = (path, *(_ignore_path(parent.as_posix()) for parent in parents))
                entries = self._git_entries(revision, targets)
                blob = entries.get(path)
                if blob is None or _ignored(
                    path, cache(lambda directory: self._git_ignore(entries, directory))
                ):
                    raise RepositoryError(f"Source path unavailable in Git snapshot: {path}")
                data = self._git_blob(blob, self.max_file_bytes)
        except OSError:
            raise RepositoryError(f"Cannot read source path: {path}") from None

        if len(data) > self.max_file_bytes:
            raise RepositoryError(f"Source file exceeds the size limit: {path}")
        if b"\0" in data:
            raise RepositoryError(f"Source file contains binary data: {path}")
        try:
            encoding = "utf-8-sig"
            if PurePosixPath(path).suffix.lower() == ".py":
                encoding, _ = tokenize.detect_encoding(BytesIO(data).readline)
            return data.decode(encoding)
        except (LookupError, SyntaxError, UnicodeError):
            raise RepositoryError(f"Cannot decode source path: {path}") from None

    def _worktree_paths(self) -> Iterator[str]:
        if not self.root.is_dir():
            raise RepositoryError("Repository directory is unavailable")
        load_ignore = cache(self._worktree_ignore)
        try:
            for directory_name, subdirectories, files in os.walk(
                self.root, onerror=_raise_walk_error
            ):
                directory = Path(directory_name)
                subdirectories[:] = [
                    name
                    for name in subdirectories
                    if _safe_path(
                        (relative := (directory / name).relative_to(self.root).as_posix()),
                        directory=True,
                    )
                    and not (directory / name).is_symlink()
                    and not _ignored(relative, load_ignore, directory=True)
                ]
                for name in files:
                    child = directory / name
                    relative = child.relative_to(self.root).as_posix()
                    if _safe_path(relative) and not _ignored(relative, load_ignore):
                        metadata = child.lstat()
                        if (
                            stat.S_ISREG(metadata.st_mode)
                            and metadata.st_size <= self.max_file_bytes
                        ):
                            yield relative
        except OSError:
            raise RepositoryError("Cannot discover source files in the repository") from None

    def _worktree_bytes(self, path: str, limit: int) -> bytes:
        parts = PurePosixPath(path).parts
        with ExitStack() as stack:
            directory_fd = os.open(self.root, os.O_RDONLY | os.O_DIRECTORY)
            stack.callback(os.close, directory_fd)
            for component in parts[:-1]:
                directory_fd = os.open(
                    component, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=directory_fd
                )
                stack.callback(os.close, directory_fd)
            fd = os.open(
                parts[-1], os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory_fd
            )
            with os.fdopen(fd, "rb") as file:
                if not stat.S_ISREG(os.fstat(file.fileno()).st_mode):
                    raise OSError("Source path does not point to a regular file")
                return file.read(limit + 1)

    def _worktree_ignore(self, directory: str) -> GitIgnoreSpec | None:
        try:
            data = self._worktree_bytes(_ignore_path(directory), _MAX_IGNORE_BYTES)
        except OSError as error:
            if error.errno in {errno.ENOENT, errno.ELOOP}:
                return None
            raise
        return _ignore_spec(data)

    def _git_entries(self, revision: str, paths: tuple[str, ...] = ()) -> dict[str, _Blob]:
        if revision == ":index":
            output = self._git("ls-files", "--stage", "-z", "--", *paths)
        else:
            tree = self._git("rev-parse", "--verify", "--end-of-options", f"{revision}^{{tree}}")
            output = self._git("ls-tree", "-rlz", tree.decode("ascii").strip(), "--", *paths)
        entries = {}
        for entry in output.rstrip(b"\0").split(b"\0") if output else ():
            metadata, path = entry.split(b"\t", 1)
            if revision == ":index":
                mode, oid, stage = metadata.split()
                if stage != b"0":
                    raise RepositoryError("The Git index contains unmerged paths")
                size = None
            else:
                mode, _, oid, object_size = metadata.split()
                size = int(object_size) if object_size.isdigit() else None
            if mode in _REGULAR_MODES:
                entries[os.fsdecode(path)] = _Blob(oid, size)
        return entries

    def _git_ignore(self, entries: dict[str, _Blob], directory: str) -> GitIgnoreSpec | None:
        blob = entries.get(_ignore_path(directory))
        return _ignore_spec(self._git_blob(blob, _MAX_IGNORE_BYTES)) if blob else None

    def _git_blob(self, blob: _Blob, limit: int) -> bytes:
        oid = blob.oid.decode("ascii")
        size = blob.size
        if size is None:
            size = int(self._git("cat-file", "-s", oid))
        if size > limit:
            raise RepositoryError("Git blob exceeds the file size limit")
        return self._git("cat-file", "blob", oid)

    def _git(self, *args: str, data: bytes | None = None) -> bytes:
        try:
            return subprocess.run(
                ["git", "-c", "core.fsmonitor=false", "-C", os.fspath(self.root), *args],
                input=data,
                capture_output=True,
                check=True,
                env={
                    **os.environ,
                    "GIT_ALLOW_PROTOCOL": "",
                    "GIT_LITERAL_PATHSPECS": "1",
                    "GIT_NO_LAZY_FETCH": "1",
                    "GIT_NO_REPLACE_OBJECTS": "1",
                },
            ).stdout
        except (OSError, ValueError, subprocess.CalledProcessError):
            raise RepositoryError("Cannot read the requested Git snapshot") from None


def _safe_path(path: str, *, directory: bool = False) -> bool:
    pure = PurePosixPath(path)
    parts = pure.parts
    if (
        not parts
        or pure.is_absolute()
        or pure.as_posix() != path
        or "\\" in path
        or not path.isprintable()
    ):
        return False
    if any(part.startswith(".") for part in parts):
        return False
    if parts[0].lower() in _ROOT_ARTIFACTS:
        return False
    directories = parts if directory else parts[:-1]
    if any(part.lower() in _EXCLUDED_DIRS for part in directories):
        return False
    if directory:
        return True
    stem = pure.stem.lower()
    return (
        pure.suffix.lower() in _TEXT_EXTENSIONS
        and stem.split(".")[0] not in _SECRET_NAMES
        and not stem.startswith(_SECRET_PREFIXES)
    )


def _ignore_path(directory: str) -> str:
    return ".gitignore" if directory in {"", "."} else f"{directory}/.gitignore"


def _ignore_spec(data: bytes) -> GitIgnoreSpec:
    if len(data) > _MAX_IGNORE_BYTES:
        raise RepositoryError("Git ignore file exceeds the size limit")
    patterns = []
    for line in data.decode("utf-8-sig", errors="surrogateescape").split("\n"):
        try:
            patterns.append(GitWildMatchPattern(line.rstrip("\r")))
        except (GitWildMatchPatternError, re.error):
            continue
    return GitIgnoreSpec(patterns)


def _ignored(path: str, load_ignore: _IgnoreLoader, *, directory: bool = False) -> bool:
    parts = path.split("/")
    for end in range(1, len(parts) + 1):
        ignored = False
        for start in range(end):
            spec = load_ignore("/".join(parts[:start]))
            if spec is not None:
                relative = "/".join(parts[start:end])
                if end < len(parts) or directory:
                    relative += "/"
                match = spec.check_file(relative).include
                if match is not None:
                    ignored = match
        if ignored:
            return True
    return False


def _raise_walk_error(error: OSError) -> None:
    raise error
