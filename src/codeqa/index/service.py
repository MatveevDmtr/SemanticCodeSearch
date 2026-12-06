"""Full and incremental indexing orchestration."""

import logging
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from hashlib import sha256
from time import perf_counter
from uuid import uuid4

from codeqa.domain import Unit
from codeqa.errors import IndexCompatibilityError, ModelError, RepositoryError, SourceParseError
from codeqa.index.git import GitHistory
from codeqa.index.representation import VERSION, identifiers, to_text
from codeqa.index.schema import IndexedUnit, IndexManifest, IndexReport, IndexUpdate
from codeqa.index.store import IndexStore
from codeqa.models.base import EmbeddingClient
from codeqa.models.budget import truncate_for_tokens
from codeqa.parse.documents import DocumentParser
from codeqa.parse.python import PythonParser
from codeqa.parse.repository import RepositoryReader


@dataclass(slots=True)
class RepositoryIndexer:
    repository: RepositoryReader
    python_parser: PythonParser
    document_parser: DocumentParser
    embeddings: EmbeddingClient
    store: IndexStore
    history: GitHistory
    embedding_model: str = ""
    embedding_revision: str = "unversioned"
    dimensions: int = 384
    max_body_lines: int = 40
    max_embedding_tokens: int = 512

    @property
    def representation_version(self) -> str:
        return (
            f"{VERSION}:lines={self.max_body_lines}:tokens={self.max_embedding_tokens}"
            f":maxfile={self.repository.max_file_bytes}"
            f":python={sys.version_info.major}.{sys.version_info.minor}"
        )

    def _previous(self, repository_id: str) -> tuple[IndexManifest | None, tuple[IndexedUnit, ...]]:
        with self.store.read() as view:
            if view is None:
                return None, ()
            if view.manifest.repository_id != repository_id:
                raise IndexCompatibilityError("Index directory belongs to another repository")
            return view.manifest, view.records()

    def _compatible(self, manifest: IndexManifest | None) -> bool:
        return manifest is not None and (
            manifest.embedding_model,
            manifest.embedding_revision,
            manifest.dimensions,
            manifest.representation_version,
            manifest.schema_version,
        ) == (
            self.embedding_model,
            self.embedding_revision,
            self.dimensions,
            self.representation_version,
            1,
        )

    @property
    def repository_id(self) -> str:
        return sha256(str(self.repository.root.resolve()).encode()).hexdigest()

    def index(self, *, revision: str = "HEAD", full: bool = False) -> IndexReport:
        """Parse a snapshot, reuse compatible hashes, embed changes and publish once."""
        commit = self.history.resolve(revision)
        return self._index_revision(commit, commit, full=full, prefix="git")

    def index_staged(self) -> IndexReport:
        """Index Git index blobs, not unstaged working-tree content; optional hook entry."""
        tree = self.history.staged_tree()
        return self._index_revision(tree, None, full=True, prefix="staged")

    def _index_revision(
        self, revision: str, commit: str | None, *, full: bool, prefix: str
    ) -> IndexReport:
        started = perf_counter()
        previous, records = self._previous(self.repository_id)
        compatible = self._compatible(previous)
        rebuild = full or not compatible or previous is None or previous.git_commit is None
        if not rebuild and previous is not None and commit == previous.git_commit:
            return IndexReport(previous.snapshot_id, 0, 0, len(records), perf_counter() - started)
        eligible = set(self.repository.paths(revision=revision))
        old_paths = {record.unit.path for record in records}
        paths = eligible
        if not rebuild and previous is not None and previous.git_commit is not None and commit:
            try:
                changes = self.history.changes(previous.git_commit, commit)
            except RepositoryError:
                rebuild = True
            else:
                changed = {*changes.added, *changes.modified, *changes.deleted}
                if any(path.rsplit("/", 1)[-1] == ".gitignore" for path in changed):
                    rebuild = True
                else:
                    paths = eligible & changed
        if rebuild:
            paths = eligible
        units: list[Unit] = []
        files_skipped = 0
        for path in sorted(paths):
            source = self.repository.read(path, revision=revision)
            parser = self.python_parser if path.lower().endswith(".py") else self.document_parser
            try:
                units.extend(parser.parse(path, source))
            except SourceParseError as error:
                files_skipped += 1
                logging.getLogger(__name__).warning(
                    "Skipping unparseable source on Python %d.%d: %s",
                    sys.version_info.major,
                    sys.version_info.minor,
                    error,
                )
        replacements = (old_paths | eligible) if rebuild else (paths | (old_paths - eligible))
        report = self._publish(
            units,
            previous,
            records,
            replacements,
            rebuild=rebuild,
            commit=commit,
            snapshot=f"{prefix}:{revision}:{uuid4().hex}",
            repository_id=self.repository_id,
        )
        return IndexReport(
            report.snapshot_id,
            len(paths),
            report.units_embedded,
            report.units_reused,
            perf_counter() - started,
            files_skipped=files_skipped,
        )

    def index_units(
        self,
        units: Sequence[Unit],
        *,
        snapshot_id: str,
        repository_id: str = "evaluation",
        git_commit: str | None = None,
        full: bool = True,
    ) -> IndexReport:
        """Index an explicit corpus, isolating benchmark data from a user's repository index."""
        started = perf_counter()
        previous, records = self._previous(repository_id)
        report = self._publish(
            units,
            previous,
            records,
            {unit.path for unit in units},
            rebuild=full,
            commit=git_commit,
            snapshot=f"{snapshot_id}:{uuid4().hex}",
            repository_id=repository_id,
        )
        return IndexReport(
            report.snapshot_id,
            len({unit.path for unit in units}),
            report.units_embedded,
            report.units_reused,
            perf_counter() - started,
        )

    def _publish(
        self,
        units: Sequence[Unit],
        previous: IndexManifest | None,
        records: Sequence[IndexedUnit],
        paths: set[str],
        *,
        rebuild: bool,
        commit: str | None,
        snapshot: str,
        repository_id: str,
    ) -> IndexReport:
        cached = {
            record.representation_hash: record.vector
            for record in records
            if self._compatible(previous)
        }
        texts = [
            truncate_for_tokens(to_text(unit, self.max_body_lines), self.max_embedding_tokens)
            for unit in units
        ]
        hashes = [_hash(text) for text in texts]
        missing = dict.fromkeys(text_hash for text_hash in hashes if text_hash not in cached)
        unique_texts = {text_hash: text for text_hash, text in zip(hashes, texts, strict=True)}
        vectors = (
            self.embeddings.embed([unique_texts[text_hash] for text_hash in missing])
            if missing
            else ()
        )
        if len(vectors) != len(missing):
            raise ModelError("Embedding response count differs from the requested batch")
        for text_hash, vector in zip(missing, vectors, strict=True):
            if len(vector) != self.dimensions:
                raise ModelError("Embedding dimensions differ from the configured index")
            cached[text_hash] = vector
        updated = tuple(
            IndexedUnit(unit, _hash(unit.code), text_hash, cached[text_hash], identifiers(unit))
            for unit, text_hash in zip(units, hashes, strict=True)
        )
        manifest = IndexManifest(
            repository_id,
            snapshot,
            commit,
            self.embedding_model,
            self.embedding_revision,
            self.dimensions,
            self.representation_version,
        )
        self.store.apply(
            IndexUpdate(
                tuple(sorted(paths)),
                updated,
                manifest,
                rebuild,
                previous.snapshot_id if previous else None,
            )
        )
        reused = len(updated) - len(missing)
        if not rebuild:
            reused += sum(record.unit.path not in paths for record in records)
        return IndexReport(snapshot, len(paths), len(missing), reused, 0)


def _hash(text: str) -> str:
    return sha256(text.encode("utf-8")).hexdigest()
