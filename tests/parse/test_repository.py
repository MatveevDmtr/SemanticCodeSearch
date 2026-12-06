import subprocess
from pathlib import Path

import pytest

from codeqa.errors import RepositoryError
from codeqa.parse.repository import RepositoryReader


def _git(root: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(root), *args], check=True, capture_output=True, text=True
    ).stdout.strip()


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    _git(tmp_path, "init", "--quiet")
    _git(tmp_path, "config", "user.name", "Test User")
    _git(tmp_path, "config", "user.email", "codeqa@example.test")
    return tmp_path


def test_worktree_uses_nested_ignore_scope_negation_and_size_limit(tmp_path: Path) -> None:
    (tmp_path / ".gitignore").write_text("*.txt\nskip/\n", encoding="utf-8")
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / ".gitignore").write_text("!keep.txt\n/local.py\n", encoding="utf-8")
    (tmp_path / "skip").mkdir()
    (tmp_path / "skip" / ".gitignore").write_text("!ignored.py\n", encoding="utf-8")
    for path in ("pkg/keep.txt", "pkg/local.py", "local.py", "skip/ignored.py", "weights.gguf"):
        (tmp_path / path).write_text("ok", encoding="utf-8")
    (tmp_path / "large.py").write_text("#" * 65, encoding="utf-8")
    reader = RepositoryReader(tmp_path, max_file_bytes=64)

    assert tuple(reader.paths()) == ("local.py", "pkg/keep.txt")
    assert reader.read("pkg/keep.txt") == "ok"
    with pytest.raises(RepositoryError):
        reader.read("pkg/local.py")
    with pytest.raises(RepositoryError):
        reader.read("large.py")


def test_worktree_rejects_symlinks_and_direct_path_traversal(tmp_path: Path) -> None:
    (tmp_path / "internal").mkdir()
    (tmp_path / "internal" / "good.py").write_text("x = 1", encoding="utf-8")
    (tmp_path / "link").symlink_to(tmp_path / "internal", target_is_directory=True)
    (tmp_path / "link.py").symlink_to(tmp_path / "internal" / "good.py")
    reader = RepositoryReader(tmp_path)

    assert tuple(reader.paths()) == ("internal/good.py",)
    for path in ("link.py", "link/good.py", "internal/../link.py", "/tmp/outside.py"):
        with pytest.raises(RepositoryError):
            reader.read(path)


def test_malformed_ignore_line_does_not_discard_valid_rules(tmp_path: Path) -> None:
    (tmp_path / ".gitignore").write_text("!\nexcluded.py\n", encoding="utf-8")
    (tmp_path / "excluded.py").write_text("pass", encoding="utf-8")
    (tmp_path / "included.py").write_text("pass", encoding="utf-8")

    assert tuple(RepositoryReader(tmp_path).paths()) == ("included.py",)


def test_repository_decodes_python_cookie_and_reports_invalid_utf8(tmp_path: Path) -> None:
    (tmp_path / "latin.py").write_bytes(b'# coding: latin-1\r\nname = "caf\xe9"\r\n')
    (tmp_path / "bad.md").write_bytes(b"\xff")
    reader = RepositoryReader(tmp_path)

    assert reader.read("latin.py") == '# coding: latin-1\r\nname = "café"\r\n'
    with pytest.raises(RepositoryError, match=r"bad\.md"):
        reader.read("bad.md")


def test_commit_staged_and_dirty_reads_are_distinct_without_checkout(repo: Path) -> None:
    src = repo / "café source.py"
    src.write_text("value = 'committed'\n", encoding="utf-8")
    _git(repo, "add", "--", src.name)
    _git(repo, "commit", "--quiet", "-m", "initial")
    head = _git(repo, "rev-parse", "HEAD")
    src.write_text("value = 'staged'\n", encoding="utf-8")
    _git(repo, "add", "--", src.name)
    staged_tree = _git(repo, "write-tree")
    src.write_text("value = 'dirty'\n", encoding="utf-8")
    (repo / "untracked.py").write_text("pass", encoding="utf-8")
    reader = RepositoryReader(repo)

    assert tuple(reader.paths(revision=head)) == (src.name,)
    assert tuple(reader.paths(revision=":index")) == (src.name,)
    assert tuple(reader.paths(revision=staged_tree)) == (src.name,)
    assert tuple(reader.paths()) == (src.name, "untracked.py")
    assert reader.read(src.name, revision="HEAD") == "value = 'committed'\n"
    assert reader.read(src.name, revision=":index") == "value = 'staged'\n"
    assert reader.read(src.name, revision=staged_tree) == "value = 'staged'\n"
    assert reader.read(src.name) == "value = 'dirty'\n"
    with pytest.raises(RepositoryError):
        tuple(reader.paths(revision="--help"))


def test_git_snapshots_filter_tracked_sensitive_ignored_and_large_files(repo: Path) -> None:
    for dirname in ("pkg", "models", "pkg/models"):
        (repo / dirname).mkdir()
    files = {
        "pkg/.gitignore": "ignored.py\n",
        "pkg/ignored.py": "pass\n",
        "pkg/models/reader.py": "pass\n",
        "pkg/.env.txt": "secret",
        "credentials.json": "secret",
        "models/dump.txt": "weights",
        "large.py": "#" * 65,
        "good.py": "pass\n",
    }
    for path, source in files.items():
        (repo / path).write_text(source, encoding="utf-8")
    (repo / "symlink.py").symlink_to(repo / "good.py")
    _git(repo, "add", "-f", ".")
    _git(repo, "commit", "--quiet", "-m", "initial")
    (repo / "pkg/.gitignore").write_text("reader.py\n", encoding="utf-8")
    reader = RepositoryReader(repo, max_file_bytes=64)

    expected = ("good.py", "pkg/models/reader.py")
    assert tuple(reader.paths(revision="HEAD")) == expected
    assert tuple(reader.paths(revision=":index")) == expected
    for path in ("pkg/ignored.py", "pkg/.env.txt", "credentials.json", "symlink.py", "large.py"):
        with pytest.raises(RepositoryError):
            reader.read(path, revision="HEAD")
