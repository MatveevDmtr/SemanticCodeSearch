"""Hybrid retrieval and rank fusion."""

import re
from collections.abc import Callable
from dataclasses import dataclass, field
from math import isfinite
from typing import Literal

from codeqa.domain import SearchHit, SearchResults, Unit, is_markdown
from codeqa.errors import IndexCompatibilityError, IndexNotFoundError, ModelError
from codeqa.index.schema import IndexManifest
from codeqa.index.store import IndexReadView, IndexStore
from codeqa.models.base import EmbeddingClient
from codeqa.models.budget import truncate_for_tokens
from codeqa.search.lexical import identifier_tokens

SearchMode = Literal["hybrid", "vector", "lexical"]
SearchSource = Literal["vector", "lexical", "identifier"]
_RRF_K = 60


def _prefer_sources(hits: tuple[SearchHit, ...], limit: int) -> tuple[SearchHit, ...]:
    """Stable partition: preserve relevance within source and Markdown groups."""
    return tuple(sorted(hits, key=lambda hit: is_markdown(hit.unit.path))[:limit])


def _explicit_identifiers(query: str) -> tuple[str, ...]:
    """Apply exact priority to symbol queries, code spelling, and quoted identifiers."""
    if re.fullmatch(r"\w+(?:\.\w+)*", query):
        return identifier_tokens(query)
    tokens = re.findall(r"`([^`]+)`", query)
    tokens.extend(
        word
        for word in re.findall(r"\w+(?:\.\w+)*", query)
        if "_" in word or "." in word or re.search(r"[a-z][A-Z]", word)
    )
    return tuple(dict.fromkeys(name for token in tokens for name in identifier_tokens(token)))


@dataclass(slots=True)
class _FusedHit:
    unit: Unit
    score: float = 0.0
    sources: list[SearchSource] = field(default_factory=list)
    identifier_matches: float = 0.0


def _fuse(
    vector: tuple[SearchHit, ...],
    lexical: tuple[SearchHit, ...],
    identifiers: tuple[SearchHit, ...],
) -> tuple[SearchHit, ...]:
    fused: dict[str, _FusedHit] = {}
    rankings: tuple[tuple[SearchSource, tuple[SearchHit, ...]], ...] = (
        ("vector", vector),
        ("lexical", lexical),
        ("identifier", identifiers),
    )
    for source, hits in rankings:
        for rank, hit in enumerate(hits, 1):
            item = fused.setdefault(hit.unit.id, _FusedHit(hit.unit))
            if source in item.sources:
                continue
            item.sources.append(source)
            if source == "identifier":
                item.identifier_matches = hit.score
            else:
                item.score += 1 / (_RRF_K + rank)

    ranked = sorted(
        fused.values(), key=lambda hit: (-hit.identifier_matches, -hit.score, hit.unit.id)
    )
    return tuple(SearchHit(hit.unit, hit.score, tuple(hit.sources)) for hit in ranked)


@dataclass(slots=True)
class HybridSearcher:
    store: IndexStore
    embeddings: EmbeddingClient
    query_prefix: str = ""
    mode: SearchMode = "hybrid"
    candidate_multiplier: int = 4
    embedding_model: str | None = None
    embedding_revision: str | None = None
    embedding_dimensions: int | None = None
    query_translator: Callable[[str], str] | None = None

    def search(self, query: str, *, limit: int = 5) -> SearchResults:
        """Fuse ranks in one pinned read view and prioritize exact identifiers."""
        query = query.strip()
        if not query:
            raise ValueError("Search query must be nonempty")
        if not 1 <= limit <= 50:
            raise ValueError("Search limit must be between 1 and 50")

        with self.store.read() as view:
            if view is None:
                raise IndexNotFoundError("Build the repository index before searching")
            self.check_compatibility(view.manifest)
            hits = self._search_view(view, query, limit)
            return SearchResults(hits, view.manifest.snapshot_id)

    def check_compatibility(self, manifest: IndexManifest) -> None:
        """Validate configured embeddings against a pinned index manifest without HTTP."""
        configured = (self.embedding_model, self.embedding_revision, self.embedding_dimensions)
        indexed = (manifest.embedding_model, manifest.embedding_revision, manifest.dimensions)
        if any(
            expected is not None and expected != actual
            for expected, actual in zip(configured, indexed, strict=True)
        ):
            raise IndexCompatibilityError("Configured embedding model differs from the index")

    def _search_view(self, view: IndexReadView, query: str, limit: int) -> tuple[SearchHit, ...]:
        candidate_limit = limit * max(1, self.candidate_multiplier)
        if self.mode == "lexical":
            return _prefer_sources(view.lexical_search(query, candidate_limit), limit)
        empty = getattr(view, "is_empty", None)
        if empty is None:
            empty = not view.records()
        if empty:
            return ()

        budget = getattr(self.embeddings, "max_tokens", None)
        embedding_query = self.query_translator(query) if self.query_translator else query
        if isinstance(budget, int):
            query_budget = budget - len(self.query_prefix.encode("utf-8"))
            if query_budget < 6:
                raise ModelError("Embedding token budget leaves no room for the search query")
            embedding_query = truncate_for_tokens(embedding_query, query_budget)
        vectors = self.embeddings.embed([self.query_prefix + embedding_query])
        if len(vectors) != 1 or any(not isfinite(value) for value in vectors[0]):
            raise ModelError("Embedding response must contain one finite search vector")
        vector = vectors[0]
        if len(vector) != view.manifest.dimensions:
            raise IndexCompatibilityError("Query embedding dimensions differ from the index")
        if self.mode == "vector":
            return _prefer_sources(view.vector_search(vector, candidate_limit), limit)

        candidates = _fuse(
            view.vector_search(vector, candidate_limit),
            view.lexical_search(query, candidate_limit),
            view.identifier_search(_explicit_identifiers(query), candidate_limit),
        )
        return _prefer_sources(candidates, limit)
