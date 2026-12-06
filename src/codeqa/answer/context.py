"""Bounded context assembled from the indexed snapshot rather than live files."""

from dataclasses import dataclass

from codeqa.domain import Citation, SearchResults
from codeqa.errors import FeatureNotImplementedError


@dataclass(frozen=True, slots=True)
class SourceContext:
    text: str
    citations: tuple[Citation, ...]


class ContextBuilder:
    def build(self, results: SearchResults, *, max_tokens: int) -> SourceContext:
        """Number source lines, merge overlaps, reserve answer budget and bound call context."""
        raise FeatureNotImplementedError("Context assembly is not implemented")
