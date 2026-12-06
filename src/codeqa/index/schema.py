"""Storage values; index publication and its manifest form one atomic update."""

from dataclasses import dataclass

from codeqa.domain import Unit


@dataclass(frozen=True, slots=True)
class IndexedUnit:
    unit: Unit
    content_hash: str
    representation_hash: str
    vector: tuple[float, ...]
    identifiers: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class IndexManifest:
    """Reject incremental reuse when model or representation compatibility changes."""

    repository_id: str
    snapshot_id: str
    git_commit: str | None
    embedding_model: str
    embedding_revision: str
    dimensions: int
    representation_version: str
    schema_version: int = 1


@dataclass(frozen=True, slots=True)
class IndexUpdate:
    """Replace all units in changed paths, removing obsolete definitions as well."""

    replace_paths: tuple[str, ...]
    records: tuple[IndexedUnit, ...]
    manifest: IndexManifest
    full_rebuild: bool = False
    expected_snapshot_id: str | None = None


@dataclass(frozen=True, slots=True)
class IndexReport:
    snapshot_id: str
    files_processed: int
    units_embedded: int
    units_reused: int
    elapsed_seconds: float
    files_skipped: int = 0
