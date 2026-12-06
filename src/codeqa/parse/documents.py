"""Section-based parsing for Markdown and configuration files."""

from codeqa.domain import Unit
from codeqa.errors import FeatureNotImplementedError


class DocumentParser:
    def parse(self, path: str, source: str) -> tuple[Unit, ...]:
        """Split Markdown at headings and supported configs at format-specific sections."""
        raise FeatureNotImplementedError("Document parsing is not implemented")
