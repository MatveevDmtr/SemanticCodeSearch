"""Immutable values shared by parsing, storage, search, and presentation."""

from dataclasses import dataclass
from typing import Literal

UnitKind = Literal["function", "method", "class", "module", "document", "config"]


def is_markdown(path: str) -> bool:
    return path.casefold().endswith(".md")


@dataclass(frozen=True, slots=True)
class Unit:
    """A source unit; paths use repository-relative POSIX form, lines are 1-based/inclusive."""

    id: str
    path: str
    qualname: str
    kind: UnitKind
    start: int
    end: int
    signature: str
    docstring: str | None
    code: str


@dataclass(frozen=True, slots=True)
class SearchHit:
    """A ranked unit; fused scores are relative, not probabilities."""

    unit: Unit
    score: float
    sources: tuple[Literal["vector", "lexical", "identifier"], ...]


@dataclass(frozen=True, slots=True)
class SearchResults:
    """All hits belong to the same pinned generation, even during concurrent indexing."""

    hits: tuple[SearchHit, ...]
    snapshot_id: str


@dataclass(frozen=True, slots=True)
class Citation:
    """A source span pinned to an indexed snapshot."""

    unit_id: str
    path: str
    start: int
    end: int
    snapshot_id: str


@dataclass(frozen=True, slots=True)
class Answer:
    text: str
    citations: tuple[Citation, ...]
    snapshot_id: str = ""


@dataclass(frozen=True, slots=True)
class SourceExcerpt:
    """Saved code around a verified citation; start/end describe the visible context."""

    citation: Citation
    start: int
    end: int
    code: str


@dataclass(frozen=True, slots=True)
class AnswerResult:
    answer: Answer
    sources: tuple[SourceExcerpt, ...]


@dataclass(frozen=True, slots=True)
class CallEdge:
    """An AST call candidate; unresolved names need not refer to a local unit."""

    caller_id: str
    callee_name: str
    line: int
    resolved_unit_id: str | None = None
