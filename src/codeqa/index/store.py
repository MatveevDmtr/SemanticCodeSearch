"""A store boundary and the planned embedded LanceDB adapter."""

from collections.abc import Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from codeqa.domain import SearchHit
from codeqa.errors import FeatureNotImplementedError
from codeqa.index.schema import IndexedUnit, IndexManifest, IndexUpdate


class IndexReadView(Protocol):
    """Immutable generation held for the duration of the store's read context."""

    @property
    def manifest(self) -> IndexManifest: ...

    def records(self, paths: Sequence[str] | None = None) -> tuple[IndexedUnit, ...]:
        """Retrieve records for hash/vector reuse; None enumerates the pinned generation."""
        ...

    def vector_search(self, vector: Sequence[float], limit: int) -> tuple[SearchHit, ...]: ...

    def lexical_search(self, query: str, limit: int) -> tuple[SearchHit, ...]: ...

    def identifier_search(
        self, identifiers: Sequence[str], limit: int
    ) -> tuple[SearchHit, ...]: ...


class IndexStore(Protocol):
    def read(self) -> AbstractContextManager[IndexReadView | None]:
        """Pin one generation; None means no published index exists."""
        ...

    def apply(self, update: IndexUpdate) -> None:
        """Publish atomically; full_rebuild replaces the entire previous generation."""
        ...


@dataclass(slots=True)
class LanceIndexStore:
    """One directory per repository; imported without opening or creating a database."""

    directory: Path

    def read(self) -> AbstractContextManager[IndexReadView | None]:
        raise FeatureNotImplementedError("Snapshot reading is not implemented")

    def apply(self, update: IndexUpdate) -> None:
        raise FeatureNotImplementedError("LanceDB writes are not implemented")


@dataclass(slots=True)
class LanceReadView:
    manifest: IndexManifest

    def records(self, paths: Sequence[str] | None = None) -> tuple[IndexedUnit, ...]:
        raise FeatureNotImplementedError("Record lookup is not implemented")

    def vector_search(self, vector: Sequence[float], limit: int) -> tuple[SearchHit, ...]:
        raise FeatureNotImplementedError("Vector search is not implemented")

    def lexical_search(self, query: str, limit: int) -> tuple[SearchHit, ...]:
        raise FeatureNotImplementedError("Lexical search is not implemented")

    def identifier_search(self, identifiers: Sequence[str], limit: int) -> tuple[SearchHit, ...]:
        raise FeatureNotImplementedError("Identifier search is not implemented")
