import sys
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path

import pytest
from git import Repo

from codeqa.errors import IndexCompatibilityError, ModelError, RepositoryError
from codeqa.index.git import GitHistory
from codeqa.index.service import RepositoryIndexer
from codeqa.index.store import LanceIndexStore
from codeqa.parse.documents import DocumentParser
from codeqa.parse.python import PythonParser
from codeqa.parse.repository import RepositoryReader


@dataclass
class Embeddings:
    inputs: list[str] = field(default_factory=list)
    fail: bool = False

    def embed(self, texts: Sequence[str]) -> tuple[tuple[float, ...], ...]:
        self.inputs.extend(texts)
        if self.fail:
            raise ModelError("Unavailable test model")
        return tuple((1.0, float(len(text))) for text in texts)


@pytest.fixture
def repository(tmp_path: Path) -> Repo:
    root = tmp_path / "repo"
    root.mkdir()
    repo = Repo.init(root)
    with repo.config_writer() as config:
        config.set_value("user", "name", "Tests")
        config.set_value("user", "email", "tests@example.invalid")
    (root / "code.py").write_text(
        "def first():\n    return 1\n\ndef second():\n    return 2\n", encoding="utf-8"
    )
    repo.git.add("-A")
    repo.index.commit("base")
    return repo


@pytest.fixture
def indexer(repository: Repo, tmp_path: Path) -> RepositoryIndexer:
    root = Path(repository.working_tree_dir or "")
    return RepositoryIndexer(
        RepositoryReader(root),
        PythonParser(),
        DocumentParser(),
        Embeddings(),
        LanceIndexStore(tmp_path / "index"),
        GitHistory(root),
        embedding_model="test",
        dimensions=2,
    )


def test_full_index_persists_original_source_and_noop_reuses(indexer: RepositoryIndexer) -> None:
    first = indexer.index()
    assert first.files_processed == 1
    assert first.units_embedded == 2
    with indexer.store.read() as view:
        assert view is not None
        assert len(view.records()) == 2
        assert view.records()[0].unit.code.startswith("def first")
    second = indexer.index()
    assert second.units_embedded == 0
    assert second.files_processed == 0
    assert second.snapshot_id == first.snapshot_id


def test_incremental_removes_old_definitions_and_reuses_unchanged_units(
    indexer: RepositoryIndexer,
    repository: Repo,
) -> None:
    indexer.index()
    root = indexer.repository.root
    (root / "code.py").write_text(
        "def first():\n    return 1\n\ndef third():\n    return 3\n", encoding="utf-8"
    )
    repository.git.add("-A")
    repository.index.commit("update")
    report = indexer.index()
    assert report.units_embedded == 1
    assert report.units_reused == 1
    with indexer.store.read() as view:
        assert view is not None
        assert {record.unit.qualname for record in view.records()} == {"first", "third"}


def test_failed_update_keeps_previous_snapshot(
    indexer: RepositoryIndexer, repository: Repo
) -> None:
    original = indexer.index()
    (indexer.repository.root / "code.py").write_text(
        "def changed():\n    return 9\n", encoding="utf-8"
    )
    repository.git.add("-A")
    repository.index.commit("changed")
    failing = replace(indexer, embeddings=Embeddings(fail=True))
    with pytest.raises(ModelError):
        failing.index()
    with indexer.store.read() as view:
        assert view is not None
        assert view.manifest.snapshot_id == original.snapshot_id


def test_changed_model_rebuilds_all_embeddings(indexer: RepositoryIndexer) -> None:
    indexer.index()
    updated = replace(indexer, embedding_revision="new-revision")
    assert updated.index().units_embedded == 2


def test_deleted_files_and_ignore_changes_remove_units(
    indexer: RepositoryIndexer,
    repository: Repo,
) -> None:
    indexer.index()
    (indexer.repository.root / ".gitignore").write_text("code.py\n", encoding="utf-8")
    repository.git.add("-A")
    repository.index.commit("ignore source")
    indexer.index()
    with indexer.store.read() as view:
        assert view is not None
        assert not any(record.unit.path == "code.py" for record in view.records())


def test_staged_index_uses_staged_source_and_preserves_dirty_worktree(
    indexer: RepositoryIndexer,
    repository: Repo,
) -> None:
    indexer.index()
    source = indexer.repository.root / "code.py"
    source.write_text("def staged():\n    return 1\n", encoding="utf-8")
    repository.git.add("code.py")
    source.write_text("def dirty():\n    return 2\n", encoding="utf-8")
    report = indexer.index_staged()
    assert report.snapshot_id.startswith("staged:")
    with indexer.store.read() as view:
        assert view is not None
        assert {record.unit.qualname for record in view.records()} == {"staged"}
    assert "dirty" in source.read_text(encoding="utf-8")


@pytest.mark.parametrize(
    "source",
    [
        "def broken(SECRET_CONTENT\n",
        pytest.param(
            "class A[T]:\n    pass\n",
            marks=pytest.mark.skipif(sys.version_info >= (3, 12), reason="Supported grammar"),
        ),
    ],
)
def test_full_index_skips_unparseable_files_and_reports_safe_warnings(
    indexer: RepositoryIndexer, repository: Repo, caplog: pytest.LogCaptureFixture, source: str
) -> None:
    (indexer.repository.root / "unsupported.py").write_text(source, encoding="utf-8")
    repository.git.add("-A")
    repository.index.commit("add unsupported syntax")

    report = indexer.index()

    assert report.files_processed == 2
    assert report.files_skipped == 1
    with indexer.store.read() as view:
        assert view is not None
        assert {record.unit.qualname for record in view.records()} == {"first", "second"}
    assert any(record.levelname == "WARNING" for record in caplog.records)
    assert "unsupported.py" in caplog.text
    assert "SECRET_CONTENT" not in caplog.text


@pytest.mark.parametrize("full", [False, True])
def test_invalid_python_removes_stale_units_and_can_be_fixed(
    indexer: RepositoryIndexer, repository: Repo, full: bool
) -> None:
    (indexer.repository.root / "helper.py").write_text("def helper(): return 1\n")
    repository.git.add("-A")
    repository.index.commit("add healthy file")
    original = indexer.index()
    (indexer.repository.root / "code.py").write_text("def broken(\n", encoding="utf-8")
    repository.git.add("-A")
    repository.index.commit("bad syntax")

    report = indexer.index(full=full)

    assert report.files_skipped == 1
    with indexer.store.read() as view:
        assert view is not None
        assert view.manifest.snapshot_id != original.snapshot_id
        assert {record.unit.qualname for record in view.records()} == {"helper"}

    (indexer.repository.root / "code.py").write_text("def fixed(): return 2\n")
    repository.git.add("-A")
    repository.index.commit("fix syntax")

    assert indexer.index().files_skipped == 0
    with indexer.store.read() as view:
        assert view is not None
        assert {record.unit.qualname for record in view.records()} == {"helper", "fixed"}


def test_unreadable_source_still_preserves_the_previous_index(
    indexer: RepositoryIndexer, repository: Repo
) -> None:
    original = indexer.index()
    (indexer.repository.root / "code.py").write_bytes(b"\xff\xfe\xff")
    repository.git.add("-A")
    repository.index.commit("unreadable source")
    with pytest.raises(RepositoryError):
        indexer.index()
    with indexer.store.read() as view:
        assert view is not None
        assert view.manifest.snapshot_id == original.snapshot_id


def test_repository_mismatch_rejected_even_for_full_build(indexer: RepositoryIndexer) -> None:
    indexer.index()
    with pytest.raises(IndexCompatibilityError):
        indexer.index_units((), snapshot_id="dataset", repository_id="other")
