"""Store boundary and an embedded LanceDB adapter with immutable generations."""

from __future__ import annotations

import os
import shutil
from collections.abc import Iterator, Sequence
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass, field, replace
from functools import cached_property
from itertools import pairwise
from math import isfinite
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Protocol, TypedDict, cast
from uuid import UUID, uuid4

from filelock import FileLock
from pydantic import TypeAdapter, ValidationError

from codeqa.domain import SearchHit, Unit
from codeqa.errors import IndexCompatibilityError, IndexConflictError
from codeqa.index.schema import IndexedUnit, IndexManifest, IndexUpdate
from codeqa.search.lexical import LexicalIndex

if TYPE_CHECKING:
    from lancedb.db import LanceDBConnection
    from lancedb.table import LanceTable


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


_CURRENT = "CURRENT.json"
_TABLE = "units"
_MAX_FLOAT32 = 3.4028234663852886e38
_UNIT = TypeAdapter(Unit)


@dataclass(frozen=True, slots=True)
class _Publication:
    generation: UUID
    manifest: IndexManifest


_PUBLICATION = TypeAdapter(_Publication)


class _UnitRow(TypedDict):
    unit: bytes


class _LexicalRow(_UnitRow):
    identifiers: list[str]


class _RecordRow(_LexicalRow):
    path: str
    content_hash: str
    representation_hash: str
    vector: list[float]


class _VectorRow(_UnitRow):
    _distance: float


def _connect(directory: Path) -> LanceDBConnection:
    try:
        from lancedb import connect
    except ModuleNotFoundError as exc:
        if exc.name != "lancedb":
            raise
        raise IndexCompatibilityError("Install the index extra to use LanceDB") from None
    return cast("LanceDBConnection", connect(directory))


def _build_generation(directory: Path, records: Sequence[IndexedUnit], dimensions: int) -> None:
    db = _connect(directory)
    import pyarrow as pa  # type: ignore[import-untyped]

    schema = pa.schema(
        [
            pa.field("path", pa.string(), nullable=False),
            pa.field("unit", pa.binary(), nullable=False),
            pa.field("content_hash", pa.string(), nullable=False),
            pa.field("representation_hash", pa.string(), nullable=False),
            pa.field("identifiers", pa.list_(pa.string()), nullable=False),
            pa.field("vector", pa.list_(pa.float32(), dimensions), nullable=False),
        ]
    )
    rows: list[_RecordRow] = [
        {
            "path": record.unit.path,
            "unit": _UNIT.dump_json(record.unit),
            "content_hash": record.content_hash,
            "representation_hash": record.representation_hash,
            "identifiers": list(record.identifiers),
            "vector": list(record.vector),
        }
        for record in records
    ]
    db.create_table(_TABLE, data=pa.Table.from_pylist(rows, schema=schema))


def _valid_path(path: str) -> bool:
    parsed = PurePosixPath(path)
    return (
        bool(parsed.parts)
        and not parsed.is_absolute()
        and parsed.as_posix() == path
        and ".." not in parsed.parts
        and "\0" not in path
    )


def _valid_vector(vector: Sequence[float], dimensions: int) -> bool:
    return len(vector) == dimensions and all(
        isfinite(value) and abs(value) <= _MAX_FLOAT32 for value in vector
    )


def _validate_records(records: Sequence[IndexedUnit], paths: set[str], update: IndexUpdate) -> None:
    dimensions = update.manifest.dimensions
    if dimensions < 1 or not update.manifest.snapshot_id or not update.manifest.repository_id:
        raise ValueError("Index manifest needs positive dimensions and repository and snapshot IDs")
    if any(not _valid_path(path) for path in paths):
        raise ValueError("Replacement paths must be canonical repository-relative POSIX paths")
    ids: set[str] = set()
    for record in records:
        unit = record.unit
        if not _valid_path(unit.path) or (not update.full_rebuild and unit.path not in paths):
            raise ValueError("Indexed unit has a path outside the replacement paths")
        if not unit.id or unit.id in ids:
            raise ValueError("Indexed unit IDs must be unique and nonempty")
        if not _valid_vector(record.vector, dimensions):
            raise ValueError("Indexed vectors must match the manifest dimensions and be finite")
        ids.add(unit.id)


@dataclass(slots=True)
class LanceIndexStore:
    """One local directory per repository, with no I/O until read or apply."""

    directory: Path
    _cached_view: tuple[UUID, LanceReadView] | None = field(
        default=None, init=False, repr=False, compare=False
    )

    def _publication(self) -> _Publication | None:
        try:
            raw = (self.directory / _CURRENT).read_bytes()
        except FileNotFoundError:
            return None
        try:
            return _PUBLICATION.validate_json(raw, strict=True)
        except ValidationError:
            raise IndexCompatibilityError("The published index manifest is invalid") from None

    def _view(self, publication: _Publication) -> LanceReadView:
        cached = self._cached_view
        if cached and cached[0] == publication.generation:
            return cached[1]

        database = self.directory / publication.generation.hex
        if not database.is_dir():
            raise IndexCompatibilityError("The published index generation is missing")
        try:
            table = _connect(database).open_table(_TABLE)
        except ValueError:
            raise IndexCompatibilityError("The published index table is unavailable") from None
        view = LanceReadView(publication.manifest, table)
        self._cached_view = publication.generation, view
        return view

    @contextmanager
    def read(self) -> Iterator[IndexReadView | None]:
        publication = self._publication()
        yield self._view(publication) if publication else None

    def apply(self, update: IndexUpdate) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)
        with FileLock(self.directory / ".writer.lock"):
            self._apply_locked(update)

    def _apply_locked(self, update: IndexUpdate) -> None:
        current = self._publication()
        actual_id = current.manifest.snapshot_id if current else None
        if actual_id != update.expected_snapshot_id:
            raise IndexConflictError("The index changed while the update was being prepared")

        manifest = update.manifest
        retained: tuple[IndexedUnit, ...] = ()
        paths = set(update.replace_paths)
        if current:
            previous = current.manifest
            if previous.repository_id != manifest.repository_id:
                raise IndexCompatibilityError("Index directory belongs to another repository")
            if not update.full_rebuild:
                comparable = replace(
                    previous, snapshot_id=manifest.snapshot_id, git_commit=manifest.git_commit
                )
                if comparable != manifest:
                    raise IndexCompatibilityError("Index configuration changed; rebuild the index")
                retained = tuple(
                    record
                    for record in self._view(current).records()
                    if record.unit.path not in paths
                )

        _validate_records(update.records, paths, update)
        # LanceDB uses row IDs to break ties at the vector candidate cutoff.
        records = sorted((*retained, *update.records), key=lambda record: record.unit.id)
        if any(left.unit.id == right.unit.id for left, right in pairwise(records)):
            raise ValueError("Indexed unit IDs must be unique and nonempty")
        self._publish(records, _Publication(uuid4(), manifest))

    def _publish(self, records: Sequence[IndexedUnit], publication: _Publication) -> None:
        generation = self.directory / publication.generation.hex
        temporary_pointer = generation.with_suffix(".json.tmp")
        try:
            _build_generation(generation, records, publication.manifest.dimensions)
            with temporary_pointer.open("xb") as file:
                file.write(_PUBLICATION.dump_json(publication))
                file.flush()
                os.fsync(file.fileno())
            temporary_pointer.replace(self.directory / _CURRENT)
        except Exception:
            temporary_pointer.unlink(missing_ok=True)
            shutil.rmtree(generation, ignore_errors=True)
            raise


@dataclass(frozen=True)
class LanceReadView:
    manifest: IndexManifest
    _table: LanceTable

    @property
    def is_empty(self) -> bool:
        return self._table.count_rows() == 0

    def records(self, paths: Sequence[str] | None = None) -> tuple[IndexedUnit, ...]:
        query = self._table.search()
        if paths is not None:
            if not paths:
                return ()
            literals = ", ".join("'" + path.replace("'", "''") + "'" for path in paths)
            query = query.where(f"path IN ({literals})")
        rows = cast(list[_RecordRow], query.to_list())
        records = (
            IndexedUnit(
                _UNIT.validate_json(row["unit"]),
                row["content_hash"],
                row["representation_hash"],
                tuple(row["vector"]),
                tuple(row["identifiers"]),
            )
            for row in rows
        )
        return tuple(sorted(records, key=lambda record: record.unit.id))

    def vector_search(self, vector: Sequence[float], limit: int) -> tuple[SearchHit, ...]:
        if not _valid_vector(vector, self.manifest.dimensions):
            raise ValueError("Query vector must match the manifest dimensions and be finite")
        if limit < 1 or not any(vector):
            return ()
        rows = cast(
            list[_VectorRow],
            self._table.search(list(vector), query_type="vector")
            .distance_type("cosine")
            .select(["unit", "_distance"])
            .limit(limit)
            .to_list(),
        )
        hits = (
            SearchHit(_UNIT.validate_json(row["unit"]), 1.0 - row["_distance"], ("vector",))
            for row in rows
            if isfinite(row["_distance"])
        )
        return tuple(sorted(hits, key=lambda hit: (-hit.score, hit.unit.id)))

    @cached_property
    def _lexical(self) -> LexicalIndex:
        rows = cast(
            list[_LexicalRow], self._table.search().select(["unit", "identifiers"]).to_list()
        )
        return LexicalIndex((_UNIT.validate_json(row["unit"]), row["identifiers"]) for row in rows)

    def lexical_search(self, query: str, limit: int) -> tuple[SearchHit, ...]:
        return self._lexical.search(query, limit)

    def identifier_search(self, identifiers: Sequence[str], limit: int) -> tuple[SearchHit, ...]:
        return self._lexical.exact(identifiers, limit)
