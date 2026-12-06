"""Python syntax extraction; never import or execute indexed code."""

from codeqa.domain import CallEdge, Unit
from codeqa.errors import FeatureNotImplementedError


class PythonParser:
    def parse(self, path: str, source: str) -> tuple[Unit, ...]:
        """Extract nested definitions, async functions, decorators, signatures and docstrings.

        A decorated unit starts at its first decorator. Class units retain original
        source; the embedding renderer summarizes them without method bodies.
        """
        raise FeatureNotImplementedError("AST parsing is not implemented")

    def calls(self, path: str, source: str) -> tuple[CallEdge, ...]:
        """Extract conservative call candidates; dynamic dispatch remains unresolved."""
        raise FeatureNotImplementedError("Call graph extraction is not implemented")
