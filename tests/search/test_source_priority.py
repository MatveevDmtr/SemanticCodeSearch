"""Source priority is applied before top-k in every retrieval mode."""

from dataclasses import replace
from pathlib import Path

import pytest

from codeqa.index.schema import IndexedUnit, IndexManifest, IndexUpdate
from codeqa.index.store import LanceIndexStore
from codeqa.search.hybrid import HybridSearcher, SearchMode
from tests.search.test_search import Embeddings, entry


def _publish(store: LanceIndexStore, records: tuple[IndexedUnit, ...]) -> None:
    store.apply(
        IndexUpdate(
            tuple(record.unit.path for record in records),
            records,
            IndexManifest("example", "snapshot", None, "model", "1", 2, "1"),
        )
    )


def _markdown(path: str = "README.md") -> IndexedUnit:
    record = entry("timeout", "timeout " * 30, (1.0, 0.0))
    return replace(
        record,
        unit=replace(record.unit, id=f"{path}::timeout", path=path, kind="document"),
    )


@pytest.mark.parametrize("mode", ["hybrid", "lexical", "vector"])
@pytest.mark.parametrize("limit", [1, 2])
def test_source_precedes_markdown_before_applying_limit(
    tmp_path: Path, mode: SearchMode, limit: int
) -> None:
    store = LanceIndexStore(tmp_path / "index")
    source = entry("handle_timeout", "timeout", (0.6, 0.8))
    documentation = _markdown()
    _publish(store, (documentation, source))
    result = HybridSearcher(store, Embeddings("timeout"), mode=mode).search("timeout", limit=limit)
    assert result.hits[0].unit == source.unit
    if limit == 2:
        assert result.hits[1].unit == documentation.unit


@pytest.mark.parametrize("mode", ["hybrid", "lexical", "vector"])
def test_markdown_only_results_are_still_available(tmp_path: Path, mode: SearchMode) -> None:
    store = LanceIndexStore(tmp_path / "index")
    documentation = _markdown("docs/TIMEOUT.MD")
    _publish(store, (documentation,))
    result = HybridSearcher(store, Embeddings("timeout"), mode=mode).search("timeout", limit=1)
    assert result.hits[0].unit == documentation.unit
