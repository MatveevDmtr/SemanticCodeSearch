from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import httpx
import pytest

from codeqa.application import open_application
from codeqa.config import Settings
from codeqa.domain import Unit
from codeqa.errors import IndexCompatibilityError, IndexNotFoundError, ModelError
from codeqa.index.schema import IndexedUnit, IndexManifest, IndexUpdate
from codeqa.index.store import LanceIndexStore
from codeqa.search.hybrid import HybridSearcher


@dataclass
class Embeddings:
    expected_text: str
    output: tuple[tuple[float, ...], ...] = ((1.0, 0.0),)
    during_embedding: Callable[[], None] | None = None

    def embed(self, texts: Sequence[str]) -> tuple[tuple[float, ...], ...]:
        assert texts == [self.expected_text]
        if self.during_embedding:
            self.during_embedding()
        return self.output


def entry(name: str, description: str, vector: tuple[float, ...]) -> IndexedUnit:
    unit = Unit(f"example.py::{name}", "example.py", name, "function", 1, 2, "", None, description)
    return IndexedUnit(unit, "", "", vector, (name,))


def publish(
    store: LanceIndexStore, records: tuple[IndexedUnit, ...], expected: str | None = None
) -> None:
    snapshot_id = "updated" if expected else "original"
    manifest = IndexManifest("example", snapshot_id, None, "model", "1", 2, "1")
    store.apply(IndexUpdate(("example.py",), records, manifest, expected_snapshot_id=expected))


@pytest.fixture
def store(tmp_path: Path) -> LanceIndexStore:
    return LanceIndexStore(tmp_path / "index")


@pytest.mark.parametrize(("query", "limit"), [("", 5), ("  \n ", 5), ("valid", 0), ("valid", 51)])
def test_search_rejects_invalid_input(store: LanceIndexStore, query: str, limit: int) -> None:
    with pytest.raises(ValueError):
        HybridSearcher(store, Embeddings("unused")).search(query, limit=limit)


def test_search_requires_a_published_index(store: LanceIndexStore) -> None:
    with pytest.raises(IndexNotFoundError):
        HybridSearcher(store, Embeddings("unused")).search("function")


def test_translated_semantic_query_preserves_original_identifier_priority(
    store: LanceIndexStore,
) -> None:
    named = entry("check_answer", "Проверка ответа", (0.0, 1.0))
    semantic = entry("other", "Check open-ended answers", (1.0, 0.0))
    publish(store, (semantic, named))

    class BudgetedEmbeddings(Embeddings):
        max_tokens = 512

    searcher = HybridSearcher(
        store,
        BudgetedEmbeddings("Where are open-ended answers checked?"),
        query_translator=lambda query: "Where are open-ended answers checked?",
    )

    result = searcher.search("Где вызывается `check_answer`?", limit=2)

    assert result.hits[0].unit.id == named.unit.id
    assert "identifier" in result.hits[0].sources
    assert result.hits[1].unit.id == semantic.unit.id


def test_application_translates_before_embedding_a_russian_question(
    store: LanceIndexStore, tmp_path: Path
) -> None:
    import json

    publish(
        store,
        (
            entry("checker", "Check open-ended answers", (1.0, 0.0)),
            entry("unrelated", "Select questions", (0.0, 1.0)),
        ),
    )
    translated = "Where are open-ended answers checked?"

    def respond(request: httpx.Request) -> httpx.Response:
        data = json.loads(request.content)
        if request.url.path.endswith("/embeddings"):
            vector = [1, 0] if data["input"] == [translated] else [0, 1]
            return httpx.Response(200, json={"data": [{"index": 0, "embedding": vector}]})
        return httpx.Response(200, json={"choices": [{"message": {"content": translated}}]})

    settings = Settings(
        _env_file=None,
        embedding_base_url="http://embedding.test/v1",
        embedding_model="model",
        embedding_revision="1",
        embedding_dimensions=2,
        chat_base_url="http://chat.test/v1",
        chat_model="chat",
        index_dir=tmp_path,
    )
    with open_application(settings, store=store, transport=httpx.MockTransport(respond)) as app:
        result = app.searcher.search("Как проверяются развёрнутые ответы?", limit=1)
    assert result.hits[0].unit.qualname == "checker"


def test_search_handles_empty_index_without_embedding(store: LanceIndexStore) -> None:
    publish(store, ())
    result = HybridSearcher(store, Embeddings("unused")).search("function", limit=50)
    assert result.hits == ()
    assert result.snapshot_id == "original"


def test_lexical_bm25_ranks_rare_terms_and_excludes_nonmatches(store: LanceIndexStore) -> None:
    repeated = entry("a", "needle needle needle", (0.0, 1.0))
    once = entry("b", "needle filler filler", (0.0, 1.0))
    unrelated = entry("c", "filler filler filler", (1.0, 0.0))
    publish(store, (once, unrelated, repeated))

    result = HybridSearcher(store, Embeddings("unused"), mode="lexical").search("needle")
    assert [hit.unit for hit in result.hits] == [repeated.unit, once.unit]
    assert all(hit.sources == ("lexical",) for hit in result.hits)

    with store.read() as view:
        assert view is not None
        hits = view.lexical_search("needle", 5)
        # All three documents have equal length. IDF is ln(1 + 1.5 / 2.5).
        assert [hit.score for hit in hits] == pytest.approx([0.738577, 0.470004], abs=1e-6)


def test_lexical_search_splits_snake_case_and_camel_case(store: LanceIndexStore) -> None:
    snake = entry("read_config", "parse settings", (0.0, 1.0))
    camel = entry("HTTPServer", "run listener", (0.0, 1.0))
    publish(store, (snake, camel))
    searcher = HybridSearcher(store, Embeddings("unused"), mode="lexical")

    assert [hit.unit for hit in searcher.search("http server").hits] == [camel.unit]
    assert [hit.unit for hit in searcher.search("read config").hits] == [snake.unit]
    assert searcher.search("http").hits[0].sources == ("lexical",)


def test_exact_identifier_priority_overrides_vector_rank(store: LanceIndexStore) -> None:
    exact = entry("read_config", "read options", (0.0, 1.0))
    competitor = entry("reader", "read_config read_config read_config", (1.0, 0.0))
    publish(store, (competitor, exact))

    result = HybridSearcher(store, Embeddings("read_config")).search("read_config", limit=1)
    assert result.hits[0].unit == exact.unit
    assert result.hits[0].sources == ("vector", "lexical", "identifier")


def test_full_identifier_disambiguates_methods_with_the_same_name(store: LanceIndexStore) -> None:
    name_only = entry("read", "read config", (1.0, 0.0))
    qualified = entry("Config.read", "read config", (0.0, 1.0))
    publish(store, (name_only, qualified))

    result = HybridSearcher(store, Embeddings("Config.read")).search("Config.read", limit=1)
    assert result.hits[0].unit == qualified.unit
    assert result.hits[0].sources == ("vector", "lexical", "identifier")


def test_rrf_rewards_agreement_and_deduplicates(store: LanceIndexStore) -> None:
    keyword = entry("a", "logging logging logging", (0.0, 1.0))
    blended = entry("b", "logging handler", (1.0, 1.0))
    semantic = entry("c", "diagnostics", (1.0, 0.0))
    publish(store, (semantic, keyword, blended))

    result = HybridSearcher(store, Embeddings("prefix logging"), query_prefix="prefix ").search(
        " logging ", limit=3
    )
    assert [hit.unit for hit in result.hits] == [keyword.unit, blended.unit, semantic.unit]
    assert [hit.sources for hit in result.hits] == [
        ("vector", "lexical"),
        ("vector", "lexical"),
        ("vector",),
    ]
    assert [hit.score for hit in result.hits] == pytest.approx([1 / 61 + 1 / 63, 2 / 62, 1 / 61])


def test_vector_search_uses_cosine_and_stable_ties(store: LanceIndexStore) -> None:
    first = entry("a", "first", (10.0, 0.0))
    second = entry("b", "second", (2.0, 0.0))
    closer_by_l2 = entry("c", "third", (1.0, 1.0))
    publish(store, (closer_by_l2, second, first))

    result = HybridSearcher(store, Embeddings("query"), mode="vector").search("query", limit=2)
    assert [hit.unit for hit in result.hits] == [first.unit, second.unit]
    assert all(hit.sources == ("vector",) for hit in result.hits)


def test_hybrid_search_keeps_read_view_pinned_during_embedding(store: LanceIndexStore) -> None:
    older = entry("same", "old content", (1.0, 0.0))
    newer = entry("same", "new content", (1.0, 0.0))
    publish(store, (older,))

    def publish_during_embedding() -> None:
        publish(store, (newer,), expected="original")

    results = HybridSearcher(
        store,
        Embeddings("same", during_embedding=publish_during_embedding),
    ).search("same")
    assert results.snapshot_id == "original"
    assert [hit.unit for hit in results.hits] == [older.unit]


@pytest.mark.parametrize("output", [(), ((1.0,),), ((float("nan"), 0.0),)])
def test_search_rejects_malformed_query_embedding(
    store: LanceIndexStore, output: tuple[tuple[float, ...], ...]
) -> None:
    publish(store, (entry("sample", "sample", (1.0, 0.0)),))

    with pytest.raises((IndexCompatibilityError, ModelError)):
        HybridSearcher(store, Embeddings("query", output)).search("query")


def test_search_rejects_configured_fingerprint_before_embedding(store: LanceIndexStore) -> None:
    publish(store, (entry("sample", "sample", (1.0, 0.0)),))
    searcher = HybridSearcher(store, Embeddings("unused"), embedding_revision="2")

    with pytest.raises(IndexCompatibilityError):
        searcher.search("sample")
