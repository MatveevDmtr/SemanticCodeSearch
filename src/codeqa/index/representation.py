"""Versioned source-to-embedding representation."""

from codeqa.domain import Unit
from codeqa.errors import FeatureNotImplementedError


def to_text(unit: Unit, max_body_lines: int = 40) -> str:
    """Render metadata and body, or a class summary with fields/methods and no bodies.

    Line truncation is followed by a separate model-token budget check. Query-only
    instructions must never be prepended to indexed documents.
    """
    raise FeatureNotImplementedError("Embedding text rendering is not implemented")
