from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from threading import Barrier

import pytest

from codeqa.domain import Unit
from codeqa.errors import IndexCompatibilityError, IndexConflictError
from codeqa.index.schema import IndexedUnit, IndexManifest, IndexUpdate
from codeqa.index.store import LanceIndexStore


@pytest.fixture
def store(tmp_path: Path) -> LanceIndexStore:
    return LanceIndexStore(tmp_path / "index")


def manifest(snapshot_id: str = "first") -> IndexManifest:
    return IndexManifest("repo", snapshot_id, None, "embedding", "1", 2, "1")


def record(path: str, name: str, vector: tuple[float, ...] = (1.0, 0.0)) -> IndexedUnit:
    unit = Unit(
        f"{path}::{name}",
        path,
        name,
        "function",
        1,
        2,
        f"def {name}()",
        None,
        f"def {name}():\n    pass\n",
    )
    return IndexedUnit(unit, "source", "representation", vector, (name,))


def test_missing_index_does_not_create_directory(store: LanceIndexStore) -> None:
    with store.read() as view:
        assert view is None
    assert not store.directory.exists()


def test_persists_manifest_records_and_filtered_paths(store: LanceIndexStore) -> None:
    first = record("a.py", "first")
    second = record("d'ir/b.py", "second")
    store.apply(IndexUpdate(("a.py", "d'ir/b.py"), (second, first), manifest()))

    with LanceIndexStore(store.directory).read() as view:
        assert view is not None
        assert view.manifest == manifest()
        assert view.records() == (first, second)
        assert view.records(("d'ir/b.py", "missing.py")) == (second,)
        assert view.records(()) == ()


def test_file_replacement_and_deletion_preserve_pinned_view(store: LanceIndexStore) -> None:
    old = record("a.py", "changed")
    removed = record("a.py", "obsolete")
    deleted = record("deleted.py", "will_disappear")
    retained = record("retained.py", "stay")
    store.apply(
        IndexUpdate(
            ("a.py", "deleted.py", "retained.py"),
            (old, removed, deleted, retained),
            manifest(),
        )
    )

    with store.read() as before:
        assert before is not None
        changed = replace(old, unit=replace(old.unit, code="def changed():\n    return 7\n"))
        store.apply(
            IndexUpdate(
                ("a.py", "deleted.py"),
                (changed,),
                manifest("second"),
                expected_snapshot_id="first",
            )
        )
        assert before.manifest.snapshot_id == "first"
        assert before.records() == (old, removed, deleted, retained)
        assert before.identifier_search(("obsolete",), 1)[0].unit == removed.unit
        assert before.lexical_search("will_disappear", 1)[0].unit == deleted.unit
        assert before.vector_search((1.0, 0.0), 1)[0].unit == old.unit

        with store.read() as after:
            assert after is not None
            assert after.manifest.snapshot_id == "second"
            assert after.records() == (changed, retained)
            assert after.identifier_search(("obsolete",), 1) == ()
            assert after.lexical_search("will_disappear", 1) == ()


def test_full_rebuild_can_change_model_and_publish_an_empty_index(store: LanceIndexStore) -> None:
    store.apply(IndexUpdate(("a.py",), (record("a.py", "old"),), manifest()))
    rebuilt = replace(manifest("second"), dimensions=3, embedding_model="next")
    store.apply(IndexUpdate((), (), rebuilt, full_rebuild=True, expected_snapshot_id="first"))

    with store.read() as view:
        assert view is not None
        assert view.manifest == rebuilt
        assert view.records() == ()
        assert view.vector_search((1.0, 0.0, 0.0), 5) == ()
        assert view.lexical_search("old", 5) == ()
        assert view.identifier_search(("old",), 5) == ()


@pytest.mark.parametrize("expected", [None, "stale"])
def test_stale_writer_cannot_overwrite_published_generation(
    store: LanceIndexStore, expected: str | None
) -> None:
    store.apply(IndexUpdate((), (), manifest()))
    with pytest.raises(IndexConflictError):
        LanceIndexStore(store.directory).apply(
            IndexUpdate(
                (), (), manifest("second"), full_rebuild=True, expected_snapshot_id=expected
            )
        )

    with store.read() as view:
        assert view is not None
        assert view.manifest.snapshot_id == "first"


def test_competing_writers_publish_exactly_one_generation(store: LanceIndexStore) -> None:
    store.apply(IndexUpdate((), (), manifest()))
    ready = Barrier(2)

    def publish(snapshot_id: str) -> str | None:
        ready.wait(timeout=10)
        try:
            LanceIndexStore(store.directory).apply(
                IndexUpdate(
                    ("a.py",),
                    (record("a.py", snapshot_id),),
                    manifest(snapshot_id),
                    expected_snapshot_id="first",
                )
            )
        except IndexConflictError:
            return None
        return snapshot_id

    with ThreadPoolExecutor(max_workers=2) as pool:
        outcomes = list(pool.map(publish, ("second", "third")))
    assert outcomes.count(None) == 1
    winner = next(snapshot_id for snapshot_id in outcomes if snapshot_id is not None)
    with store.read() as view:
        assert view is not None
        assert view.manifest.snapshot_id == winner
        assert view.records() == (record("a.py", winner),)


@pytest.mark.parametrize(
    ("new_manifest", "full_rebuild"),
    [
        (replace(manifest("second"), repository_id="unrelated"), True),
        (replace(manifest("second"), embedding_revision="2"), False),
    ],
)
def test_incompatible_update_preserves_published_index(
    store: LanceIndexStore, new_manifest: IndexManifest, full_rebuild: bool
) -> None:
    store.apply(IndexUpdate((), (), manifest()))
    with pytest.raises(IndexCompatibilityError):
        store.apply(IndexUpdate((), (), new_manifest, full_rebuild, expected_snapshot_id="first"))

    with store.read() as view:
        assert view is not None
        assert view.manifest.snapshot_id == "first"


@pytest.mark.parametrize(
    ("paths", "records"),
    [
        (("a.py",), (record("a.py", "wrong_dim", (1.0,)),)),
        (("a.py",), (record("a.py", "not_finite", (float("inf"), 0.0)),)),
        (("a.py",), (record("a.py", "too_large", (1e100, 0.0)),)),
        (("a.py",), (record("a.py", "duplicate"), record("a.py", "duplicate"))),
        (("a.py",), (record("other.py", "not_replaced"),)),
        (("../a.py",), (record("../a.py", "outside"),)),
        (("/a.py",), ()),
        (("a/./b.py",), ()),
    ],
)
def test_invalid_update_preserves_published_index(
    store: LanceIndexStore, paths: tuple[str, ...], records: tuple[IndexedUnit, ...]
) -> None:
    current = record("a.py", "valid")
    store.apply(IndexUpdate(("a.py",), (current,), manifest()))
    with pytest.raises(ValueError):
        store.apply(IndexUpdate(paths, records, manifest("second"), expected_snapshot_id="first"))

    with store.read() as view:
        assert view is not None
        assert view.manifest.snapshot_id == "first"
        assert view.records() == (current,)


def test_failure_during_publication_preserves_published_index(
    store: LanceIndexStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    existing = record("a.py", "existing")
    store.apply(IndexUpdate(("a.py",), (existing,), manifest()))

    def fail_to_replace(self: Path, target: Path) -> Path:
        raise OSError("failed to publish pointer")

    with monkeypatch.context() as patch:
        patch.setattr(Path, "replace", fail_to_replace)
        with pytest.raises(OSError, match="failed to publish pointer"):
            store.apply(
                IndexUpdate(
                    ("a.py",),
                    (),
                    manifest("second"),
                    expected_snapshot_id="first",
                )
            )

    with store.read() as view:
        assert view is not None
        assert view.manifest.snapshot_id == "first"
        assert view.records() == (existing,)

    store.apply(IndexUpdate(("a.py",), (), manifest("third"), expected_snapshot_id="first"))
    with store.read() as view:
        assert view is not None
        assert view.manifest.snapshot_id == "third"
        assert view.records() == ()
