"""Local retrieval-quality and indexing-speed experiments."""

from __future__ import annotations

import ast
import gzip
import hashlib
import json
import logging
import random
import re
from dataclasses import dataclass, replace
from pathlib import Path, PurePosixPath
from statistics import mean, median
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import TYPE_CHECKING

from codeqa.domain import Unit
from codeqa.errors import IndexCompatibilityError
from codeqa.evaluation.metrics import (
    LatencySummary,
    bootstrap_interval,
    latency_summary,
    score_ranking,
)
from codeqa.index.schema import IndexedUnit, IndexReport
from codeqa.index.store import IndexStore, LanceIndexStore
from codeqa.parse.python import definition_signature
from codeqa.search.hybrid import HybridSearcher

LOG = logging.getLogger(__name__)

if TYPE_CHECKING:
    from codeqa.index.service import RepositoryIndexer


@dataclass(frozen=True, slots=True)
class EvaluationExample:
    query: str
    relevant_ids: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class EvaluationDataset:
    """An explicit candidate corpus and sampled queries with reproducibility metadata."""

    corpus: tuple[Unit, ...]
    examples: tuple[EvaluationExample, ...]
    seed: int
    source_sha256: str
    skipped_rows: int = 0
    duplicate_queries: int = 0


@dataclass(frozen=True, slots=True)
class EvaluationRanking:
    query: str
    relevant_ids: tuple[str, ...]
    top_ids: tuple[str, ...]
    first_relevant_rank: int | None
    elapsed_seconds: float = 0.0


@dataclass(frozen=True, slots=True)
class RetrievalMetrics:
    sample_size: int
    candidate_count: int
    seed: int
    cutoff: int
    mrr: float
    recall: float
    rankings: tuple[EvaluationRanking, ...] = ()
    precision: float = 0.0
    hit_rate: float = 0.0
    map: float = 0.0
    ndcg: float = 0.0
    mrr_ci95: tuple[float, float] = (0.0, 0.0)
    recall_ci95: tuple[float, float] = (0.0, 0.0)
    ndcg_ci95: tuple[float, float] = (0.0, 0.0)
    latency: LatencySummary | None = None


_SPLITS = re.compile(r"(?:^|[_.-])(train|valid|validation|test)(?=[_.-]|$)", re.IGNORECASE)


def _dataset_files(path: Path) -> list[Path]:
    if path.is_file():
        paths = [path] if path.name.endswith((".jsonl", ".jsonl.gz")) else []
    else:
        paths = sorted(
            file
            for file in path.rglob("*.jsonl*")
            if file.is_file() and file.name.endswith((".jsonl", ".jsonl.gz"))
        )
    test_files, unspecified = [], []
    for file in paths:
        name_parts = file.relative_to(path).parts if path.is_dir() else (file.name,)
        splits = {split.lower() for part in name_parts for split in _SPLITS.findall(part)}
        if "test" in splits:
            test_files.append(file)
        elif not splits:
            unspecified.append(file)
    if not (test_files or unspecified):
        raise ValueError("Provide a local Python test .jsonl/.jsonl.gz file or shard directory.")
    return test_files or unspecified


def _file_digest(file: Path) -> str:
    with file.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _field(row: dict[str, object], key: str) -> str:
    value = row.get(key)
    return value.strip() if isinstance(value, str) else ""


def _standalone_function(source: str) -> ast.FunctionDef | ast.AsyncFunctionDef | None:
    try:
        body = ast.parse(source).body
    except IndentationError:
        # An enclosing suite preserves the indentation inside multiline strings.
        wrapper = ast.parse("if True:\n" + source).body
        if len(wrapper) != 1 or not isinstance(wrapper[0], ast.If):
            return None
        body = wrapper[0].body
    if len(body) == 1 and isinstance(body[0], (ast.FunctionDef, ast.AsyncFunctionDef)):
        return body[0]
    return None


def _candidate(line: bytes) -> tuple[Unit, str] | None:
    try:
        row: object = json.loads(line)
    except (ValueError, RecursionError):
        return None
    if not isinstance(row, dict):
        return None
    if row.get("partition", "test") != "test" or row.get("language", "python") != "python":
        return None
    query = _field(row, "docstring")
    source = row.get("code")
    if not query or not isinstance(source, str):
        return None
    location = PurePosixPath(_field(row, "repo"), _field(row, "path") or "snippet.py")
    path = location.as_posix()
    if location.is_absolute() or ".." in location.parts or not location.parts or "\0" in path:
        return None
    try:
        function = _standalone_function(source)
        if function is None:
            return None
        for node in ast.walk(function):
            if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                while ast.get_docstring(node, clean=False) is not None:
                    node.body = node.body[1:] or [ast.Pass()]
        # Rendering from the AST also removes comments that could repeat the query.
        code = ast.unparse(function)
        signature = definition_signature(function)
        qualname = _field(row, "func_name") or function.name
        for text in (query, path, qualname):
            text.encode("utf-8")
    except (ValueError, SyntaxError, RecursionError):
        return None
    identity = json.dumps((path, qualname, _field(row, "url"), code))
    unit_id = hashlib.sha256(identity.encode("utf-8")).hexdigest()
    return Unit(
        id=unit_id,
        path=path,
        qualname=qualname,
        kind="method" if "." in qualname else "function",
        start=1,
        end=code.count("\n") + 1,
        signature=signature,
        docstring=None,
        code=code,
    ), query


class CodeSearchNetReader:
    def load(self, path: Path, *, sample_size: int = 200, seed: int = 42) -> EvaluationDataset:
        """Read Python test shards and sample queries separately from the full corpus."""
        if sample_size < 1:
            raise ValueError("sample_size must be positive.")
        files = _dataset_files(path)
        file_digests = [_file_digest(file) for file in files]
        if len(files) == 1:
            source_sha256 = file_digests[0]
        else:
            manifest = [
                (file.relative_to(path).as_posix(), digest)
                for file, digest in zip(files, file_digests, strict=True)
            ]
            source_sha256 = hashlib.sha256(json.dumps(manifest).encode("utf-8")).hexdigest()

        corpus: list[Unit] = []
        examples: list[EvaluationExample] = []
        seen_code: set[str] = set()
        seen_queries: set[str] = set()
        skipped_rows = duplicate_queries = 0
        for file in files:
            with gzip.open(file, "rb") if file.suffix == ".gz" else file.open("rb") as stream:
                for line in stream:
                    candidate = _candidate(line)
                    if candidate is None or candidate[0].code in seen_code:
                        skipped_rows += 1
                        continue
                    unit, query = candidate
                    corpus.append(unit)
                    seen_code.add(unit.code)
                    normalized_query = " ".join(query.casefold().split())
                    if normalized_query in seen_queries:
                        duplicate_queries += 1
                    else:
                        seen_queries.add(normalized_query)
                        examples.append(EvaluationExample(query, (unit.id,)))
        if sample_size > len(examples):
            raise ValueError(
                f"Requested {sample_size} examples but found {len(examples)} unique valid queries. "
                "Reduce sample_size or provide more Python test data."
            )
        selected = random.Random(seed).sample(examples, sample_size)
        return EvaluationDataset(
            tuple(corpus), tuple(selected), seed, source_sha256, skipped_rows, duplicate_queries
        )


@dataclass(slots=True)
class RetrievalEvaluator:
    searcher: HybridSearcher

    def evaluate(self, dataset: EvaluationDataset, *, cutoff: int = 10) -> RetrievalMetrics:
        if cutoff < 1 or not dataset.examples:
            raise ValueError("Evaluation requires a positive cutoff and at least one query.")
        known_ids = {unit.id for unit in dataset.corpus}
        snapshot_id: str | None = None
        rankings: list[EvaluationRanking] = []
        scores = []
        for example in dataset.examples:
            relevant = set(example.relevant_ids)
            if not relevant or not relevant.issubset(known_ids):
                raise ValueError("Each query must have relevant IDs in the candidate corpus.")
            started = perf_counter()
            results = self.searcher.search(example.query, limit=cutoff)
            elapsed = perf_counter() - started
            top_ids = tuple(hit.unit.id for hit in results.hits[:cutoff])
            if snapshot_id is None:
                snapshot_id = results.snapshot_id
            if results.snapshot_id != snapshot_id or not known_ids.issuperset(top_ids):
                raise IndexCompatibilityError(
                    "Evaluation must use one index of the candidate corpus."
                )
            rank = next((i for i, unit_id in enumerate(top_ids, 1) if unit_id in relevant), None)
            scores.append(score_ranking(top_ids, example.relevant_ids, cutoff=cutoff))
            rankings.append(
                EvaluationRanking(example.query, example.relevant_ids, top_ids, rank, elapsed)
            )
        return RetrievalMetrics(
            len(dataset.examples),
            len(dataset.corpus),
            dataset.seed,
            cutoff,
            mean(item.mrr for item in scores),
            mean(item.recall for item in scores),
            tuple(rankings),
            precision=mean(item.precision for item in scores),
            hit_rate=mean(item.hit_rate for item in scores),
            map=mean(item.average_precision for item in scores),
            ndcg=mean(item.ndcg for item in scores),
            mrr_ci95=bootstrap_interval([item.mrr for item in scores], seed=dataset.seed),
            recall_ci95=bootstrap_interval([item.recall for item in scores], seed=dataset.seed),
            ndcg_ci95=bootstrap_interval([item.ndcg for item in scores], seed=dataset.seed),
            latency=latency_summary([item.elapsed_seconds for item in rankings]),
        )


@dataclass(frozen=True, slots=True)
class TimingResult:
    full_seconds: float
    incremental_seconds: float
    changed_files: int
    repeats: int
    full_samples: tuple[float, ...] = ()
    incremental_samples: tuple[float, ...] = ()
    base_commit: str = ""
    target_commit: str = ""
    full_reports: tuple[IndexReport, ...] = ()
    incremental_reports: tuple[IndexReport, ...] = ()
    noop_samples: tuple[float, ...] = ()
    noop_seconds: float = 0.0
    full_p95_seconds: float = 0.0
    incremental_p95_seconds: float = 0.0
    speedup: float = 0.0
    full_units_per_second: float = 0.0
    embedding_reuse_ratio: float | None = None
    full_index_bytes: int = 0
    incremental_index_bytes: int = 0
    max_vector_difference: float = 0.0


def _records(store: IndexStore) -> dict[str, IndexedUnit]:
    with store.read() as view:
        if view is None:
            raise IndexCompatibilityError("The benchmark run did not publish an index.")
        return {record.unit.id: record for record in view.records()}


def _verify_equivalence(full: IndexStore, partial: IndexStore) -> float:
    left, right = _records(full), _records(partial)
    if left.keys() != right.keys():
        raise IndexCompatibilityError("Full and incremental unit IDs differ")
    difference = 0.0
    for identifier, record in left.items():
        other = right[identifier]
        if (record.unit, record.content_hash, record.representation_hash) != (
            other.unit,
            other.content_hash,
            other.representation_hash,
        ):
            raise IndexCompatibilityError("Full and incremental units or hashes differ")
        difference = max(
            difference,
            max(
                (abs(a - b) for a, b in zip(record.vector, other.vector, strict=True)), default=0.0
            ),
        )
    if difference > 1e-6:
        raise IndexCompatibilityError("Full and incremental embedding vectors differ")
    return difference


def _directory_bytes(directory: Path) -> int:
    return sum(file.stat().st_size for file in directory.rglob("*") if file.is_file())


@dataclass(slots=True)
class IndexingBenchmark:
    indexer: RepositoryIndexer

    def run(self, base: str, target: str, *, repeats: int = 3) -> TimingResult:
        """Compare full target builds with base-to-target updates using isolated indexes."""
        if repeats < 1:
            raise ValueError("repeats must be positive.")
        base = self.indexer.history.resolve(base)
        target = self.indexer.history.resolve(target)
        changes = self.indexer.history.changes(base, target)
        changed_files = len(set(changes.added + changes.modified + changes.deleted))
        full_seconds: list[float] = []
        incremental_seconds: list[float] = []
        full_reports: list[IndexReport] = []
        incremental_reports: list[IndexReport] = []
        noop_seconds: list[float] = []
        full_sizes: list[int] = []
        incremental_sizes: list[int] = []
        max_difference = 0.0
        with TemporaryDirectory(prefix="codeqa-benchmark-") as directory:
            for repeat in range(repeats):
                LOG.info("Indexing benchmark repeat %d/%d", repeat + 1, repeats)
                full_store = LanceIndexStore(Path(directory) / f"full-{repeat}")
                partial_store = LanceIndexStore(Path(directory) / f"incremental-{repeat}")
                full = replace(self.indexer, store=full_store)
                partial = replace(self.indexer, store=partial_store)
                partial.index(revision=base, full=True)

                # Alternate the measured order to reduce a consistent warm-cache advantage.
                operations: tuple[tuple[RepositoryIndexer, bool], ...] = (
                    (full, True),
                    (partial, False),
                )
                if repeat % 2:
                    operations = tuple(reversed(operations))
                for operation, is_full in operations:
                    start = perf_counter()
                    report = operation.index(revision=target, full=is_full)
                    elapsed = perf_counter() - start
                    LOG.info(
                        "%s index: %.3fs, %d new vectors, %d reused",
                        "Full" if is_full else "Incremental",
                        elapsed,
                        report.units_embedded,
                        report.units_reused,
                    )
                    if is_full:
                        full_reports.append(report)
                        full_seconds.append(elapsed)
                    else:
                        incremental_reports.append(report)
                        incremental_seconds.append(elapsed)
                max_difference = max(max_difference, _verify_equivalence(full_store, partial_store))
                start = perf_counter()
                noop = partial.index(revision=target)
                noop_seconds.append(perf_counter() - start)
                if noop.units_embedded or noop.files_processed:
                    raise IndexCompatibilityError("Repeated HEAD indexing must not redo work")
                full_sizes.append(_directory_bytes(full_store.directory))
                incremental_sizes.append(_directory_bytes(partial_store.directory))
        total_units = sum(item.units_embedded + item.units_reused for item in incremental_reports)
        return TimingResult(
            full_seconds=median(full_seconds),
            incremental_seconds=median(incremental_seconds),
            changed_files=changed_files,
            repeats=repeats,
            full_samples=tuple(full_seconds),
            incremental_samples=tuple(incremental_seconds),
            base_commit=base,
            target_commit=target,
            full_reports=tuple(full_reports),
            incremental_reports=tuple(incremental_reports),
            noop_samples=tuple(noop_seconds),
            noop_seconds=median(noop_seconds),
            full_p95_seconds=latency_summary(full_seconds).p95_seconds,
            incremental_p95_seconds=latency_summary(incremental_seconds).p95_seconds,
            speedup=median(full_seconds) / median(incremental_seconds),
            full_units_per_second=(
                sum(item.units_embedded + item.units_reused for item in full_reports)
                / sum(full_seconds)
            ),
            embedding_reuse_ratio=(
                sum(item.units_reused for item in incremental_reports) / total_units
                if total_units
                else None
            ),
            full_index_bytes=int(median(full_sizes)),
            incremental_index_bytes=int(median(incremental_sizes)),
            max_vector_difference=max_difference,
        )
