"""Repository discovery and revision-aware source access."""

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from codeqa.errors import FeatureNotImplementedError


@dataclass(frozen=True, slots=True)
class RepositoryReader:
    root: Path

    def paths(self, *, revision: str | None = None) -> Iterator[str]:
        """Yield safe relative paths; honor .gitignore and exclude secrets, binaries, symlinks."""
        raise FeatureNotImplementedError("Repository discovery is not implemented")

    def read(self, path: str, *, revision: str | None = None) -> str:
        """Read the working tree or a Git blob, without checking out another revision."""
        raise FeatureNotImplementedError("Source reading is not implemented")
