"""GitPython boundary for immutable revisions and changed source paths."""

from dataclasses import dataclass
from pathlib import Path

from git import BadName, GitCommandError, InvalidGitRepositoryError, NoSuchPathError, Repo

from codeqa.errors import GitRevisionUnavailableError, NotGitRepositoryError, RepositoryError


@dataclass(frozen=True, slots=True)
class ChangeSet:
    added: tuple[str, ...]
    modified: tuple[str, ...]
    deleted: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class GitHistory:
    root: Path

    def _repo(self) -> Repo:
        try:
            return Repo(self.root, search_parent_directories=False)
        except (InvalidGitRepositoryError, NoSuchPathError):
            raise NotGitRepositoryError("The selected directory is not a Git repository") from None

    def resolve(self, revision: str) -> str:
        if not revision or revision.startswith("-") or "\0" in revision:
            raise RepositoryError("Invalid Git revision")
        try:
            repository = self._repo()
            with repository.git.custom_environment(
                GIT_NO_REPLACE_OBJECTS="1", GIT_NO_LAZY_FETCH="1"
            ):
                return repository.commit(revision).hexsha
        except (GitCommandError, ValueError, BadName):
            raise GitRevisionUnavailableError("The requested Git commit is unavailable") from None

    def changes(self, base: str, target: str) -> ChangeSet:
        """Use name-status diff; represent renames as deletion plus addition.

        Use NUL-delimited paths. Missing base commits require a full rebuild.
        """
        before, after = self.resolve(base), self.resolve(target)
        try:
            repository = self._repo()
            with repository.git.custom_environment(
                GIT_NO_REPLACE_OBJECTS="1", GIT_NO_LAZY_FETCH="1"
            ):
                diff = repository.git.diff("--name-status", "--no-renames", "-z", before, after)
        except GitCommandError:
            raise RepositoryError("Git change detection failed") from None
        entries = diff.split("\0")
        changed: dict[str, list[str]] = {"A": [], "D": [], "M": []}
        for index in range(0, len(entries) - 1, 2):
            status, path = entries[index : index + 2]
            changed[status if status in {"A", "D"} else "M"].append(path)
        return ChangeSet(*(tuple(sorted(changed[kind])) for kind in ("A", "M", "D")))

    def head(self) -> str:
        return self.resolve("HEAD")

    def staged_tree(self) -> str:
        """Freeze staged blobs without checkout; Git writes only immutable tree objects."""
        try:
            return str(self._repo().git.write_tree())
        except GitCommandError:
            raise RepositoryError(
                "Cannot read staged content; resolve Git index conflicts first"
            ) from None
