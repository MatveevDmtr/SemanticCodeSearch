"""GitPython boundary for immutable revisions and changed source paths."""

from dataclasses import dataclass
from pathlib import Path

from codeqa.errors import FeatureNotImplementedError


@dataclass(frozen=True, slots=True)
class ChangeSet:
    added: tuple[str, ...]
    modified: tuple[str, ...]
    deleted: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class GitHistory:
    root: Path

    def changes(self, base: str, target: str) -> ChangeSet:
        """Use name-status diff; represent renames as deletion plus addition.

        Use NUL-delimited paths. Missing base commits require a full rebuild.
        """
        raise FeatureNotImplementedError("Git change detection is not implemented")

    def head(self) -> str:
        raise FeatureNotImplementedError("Git revision lookup is not implemented")
