from pathlib import Path

import pytest
from git import Repo

from codeqa.errors import RepositoryError
from codeqa.index.git import GitHistory


@pytest.fixture
def git_repo(tmp_path: Path) -> Repo:
    repository = Repo.init(tmp_path)
    with repository.config_writer() as config:
        config.set_value("user", "name", "Tests")
        config.set_value("user", "email", "tests@example.invalid")
    return repository


def test_resolve_and_changed_paths_include_renames_and_spaces(git_repo: Repo) -> None:
    root = Path(git_repo.working_tree_dir or "")
    (root / "old name.py").write_text("def first():\n    return 1\n", encoding="utf-8")
    (root / "changed.py").write_text("x = 1\n", encoding="utf-8")
    git_repo.index.add(["old name.py", "changed.py"])
    base = git_repo.index.commit("base").hexsha
    (root / "old name.py").rename(root / "new name.py")
    (root / "changed.py").write_text("x = 2\n", encoding="utf-8")
    git_repo.git.add("-A")
    target = git_repo.index.commit("target").hexsha
    history = GitHistory(root)
    assert history.resolve("HEAD") == target
    assert history.head() == target
    change = history.changes(base, target)
    assert change.added == ("new name.py",)
    assert change.deleted == ("old name.py",)
    assert change.modified == ("changed.py",)


def test_invalid_revisions_and_non_repository_fail_safely(tmp_path: Path) -> None:
    with pytest.raises(RepositoryError):
        GitHistory(tmp_path).resolve("HEAD")
    Repo.init(tmp_path)
    with pytest.raises(RepositoryError):
        GitHistory(tmp_path).head()
    with pytest.raises(RepositoryError):
        GitHistory(tmp_path).resolve("--help")


def test_staged_tree_is_immutable_and_excludes_dirty_changes(git_repo: Repo) -> None:
    root = Path(git_repo.working_tree_dir or "")
    (root / "sample.py").write_text("staged = 1\n", encoding="utf-8")
    git_repo.index.add(["sample.py"])
    history = GitHistory(root)
    tree = history.staged_tree()
    (root / "sample.py").write_text("dirty = 2\n", encoding="utf-8")
    assert git_repo.git.show(f"{tree}:sample.py") == "staged = 1"
