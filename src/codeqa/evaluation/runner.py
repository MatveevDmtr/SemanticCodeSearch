"""Local retrieval-quality and indexing-speed experiments."""

from __future__ import annotations

import ast
import gzip
import hashlib
import json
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
from codeqa.index.schema import IndexReport
from codeqa.index.store import IndexStore, LanceIndexStore
from codeqa.parse.python import definition_signature
from codeqa.search.hybrid import HybridSearcher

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


@dataclass(frozen=True, slots=True)
class RetrievalMetrics:
    sample_size: int
    candidate_count: int
    seed: int
    cutoff: int
    mrr: float
    recall: float
    rankings: tuple[EvaluationRanking, ...] = ()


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
        recalls: list[float] = []
        reciprocal_ranks: list[float] = []
        for example in dataset.examples:
            relevant = set(example.relevant_ids)
            if not relevant or not relevant.issubset(known_ids):
                raise ValueError("Each query must have relevant IDs in the candidate corpus.")
            results = self.searcher.search(example.query, limit=cutoff)
            top_ids = tuple(hit.unit.id for hit in results.hits[:cutoff])
            if snapshot_id is None:
                snapshot_id = results.snapshot_id
            if results.snapshot_id != snapshot_id or not known_ids.issuperset(top_ids):
                raise IndexCompatibilityError(
                    "Evaluation must use one index of the candidate corpus."
                )
            rank = next((i for i, unit_id in enumerate(top_ids, 1) if unit_id in relevant), None)
            reciprocal_ranks.append(1 / rank if rank is not None else 0.0)
            recalls.append(len(relevant.intersection(top_ids)) / len(relevant))
            rankings.append(EvaluationRanking(example.query, example.relevant_ids, top_ids, rank))
        return RetrievalMetrics(
            len(dataset.examples),
            len(dataset.corpus),
            dataset.seed,
            cutoff,
            mean(reciprocal_ranks),
            mean(recalls),
            tuple(rankings),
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


def _record_hashes(store: IndexStore) -> dict[str, tuple[Unit, str, str]]:
    with store.read() as view:
        if view is None:
            raise IndexCompatibilityError("The benchmark run did not publish an index.")
        return {
            record.unit.id: (record.unit, record.content_hash, record.representation_hash)
            for record in view.records()
        }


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
        with TemporaryDirectory(prefix="codeqa-benchmark-") as directory:
            for repeat in range(repeats):
                full_store = LanceIndexStore(Path(directory) / f"full-{repeat}")
                partial_store = LanceIndexStore(Path(directory) / f"incremental-{repeat}")
                full = replace(self.indexer, store=full_store)
                partial = replace(self.indexer, store=partial_store)
                partial.index(revision=base, full=True)

                start = perf_counter()
                full_reports.append(full.index(revision=target, full=True))
                full_seconds.append(perf_counter() - start)
                start = perf_counter()
                incremental_reports.append(partial.index(revision=target))
                incremental_seconds.append(perf_counter() - start)

                if _record_hashes(full_store) != _record_hashes(partial_store):
                    raise IndexCompatibilityError(
                        "Full and incremental indexing produced different units or hashes."
                    )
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
        )
