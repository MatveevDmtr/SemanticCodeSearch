"""Hybrid retrieval and rank fusion."""

from dataclasses import dataclass

from codeqa.domain import SearchResults
from codeqa.errors import FeatureNotImplementedError
from codeqa.index.store import IndexStore
from codeqa.models.base import EmbeddingClient


@dataclass(slots=True)
class HybridSearcher:
    store: IndexStore
    embeddings: EmbeddingClient
    query_prefix: str = ""

    def search(self, query: str, *, limit: int = 5) -> SearchResults:
        """Fuse ranks in one pinned read view; prioritize identifiers and deduplicate IDs."""
        raise FeatureNotImplementedError("Hybrid retrieval is not implemented")
