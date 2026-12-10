import ast
import gzip
import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import pytest
from git import Actor, Repo

from codeqa.domain import SearchHit, SearchResults, Unit
from codeqa.evaluation.runner import (
    CodeSearchNetReader,
    EvaluationDataset,
    EvaluationExample,
    IndexingBenchmark,
    RetrievalEvaluator,
)
from codeqa.index.git import GitHistory
from codeqa.index.service import RepositoryIndexer
from codeqa.index.store import LanceIndexStore
from codeqa.parse.documents import DocumentParser
from codeqa.parse.python import PythonParser
from codeqa.parse.repository import RepositoryReader
from codeqa.search.hybrid import HybridSearcher


def _row(name: str, code: str, docstring: str, **metadata: str) -> dict[str, str]:
    return {
        "repo": "org/project",
        "path": "lib/data.py",
        "func_name": name,
        "code": code,
        "docstring": docstring,
        "partition": "test",
        "language": "python",
        **metadata,
    }


def _jsonl(rows: Sequence[dict[str, str]]) -> str:
    return "".join(json.dumps(row) + "\n" for row in rows)


def test_load_strips_docstrings_from_candidate_code_and_keeps_unsampled_units(
    tmp_path: Path,
) -> None:
    source = tmp_path / "python_test_0.jsonl.gz"
    rows = [
        _row(
            "Cache.value",
            '    @property\n    def value(self):\n        """Return cached café.\n'
            'This docstring starts at column one on the next line."""\n'
            '        def nested():\n            """Nested clue."""\n'
            "        # Return cached café.\n        return 7",
            "Return cached café.",
        ),
        _row("empty", 'def empty():\n    """Document empty body."""', "Document empty body."),
        _row("zero", "def zero():\n    return 0", "Return zero."),
        _row("missing", "def missing():\n    return 1", ""),
        _row("invalid", "def missing(", "Invalid code."),
        _row("copy", "def zero():\n    return 0", "A duplicate."),
        _row("bad_path", "def bad_path(): pass", "Invalid path.", path="../bad.py"),
        _row("bad_unicode", "def unicode(): pass", "\ud800"),
        _row("train", "def train():\n    return -1", "Training only.", partition="train"),
    ]
    source.write_bytes(gzip.compress((_jsonl(rows) + "{bad json}\n").encode("utf-8")))

    dataset = CodeSearchNetReader().load(source, sample_size=2)

    assert dataset == CodeSearchNetReader().load(source, sample_size=2)
    assert dataset.seed == 42
    assert dataset.source_sha256 == hashlib.sha256(source.read_bytes()).hexdigest()
    assert dataset.skipped_rows == 7
    assert len(dataset.examples) == 2
    assert len({unit.id for unit in dataset.corpus}) == 3
    assert {unit.qualname for unit in dataset.corpus} == {"Cache.value", "empty", "zero"}
    assert not any(unit.docstring for unit in dataset.corpus)
    assert all(ast.parse(unit.code) for unit in dataset.corpus)
    assert not any(
        clue in unit.code
        for unit in dataset.corpus
        for clue in ("Return cached café.", "Nested clue.", "Document empty body.")
    )
    assert all(
        example.relevant_ids[0] in {unit.id for unit in dataset.corpus}
        for example in dataset.examples
    )


def test_dataset_directory_prefers_test_shards_and_deduplicates_queries(tmp_path: Path) -> None:
    (tmp_path / "train").mkdir()
    (tmp_path / "test").mkdir()
    (tmp_path / "train" / "shard.jsonl").write_text(
        _jsonl([_row("train", "def train(): pass", "Training.")]), encoding="utf-8"
    )
    (tmp_path / "test" / "00.jsonl").write_text(
        _jsonl([_row("first", "def first(): return 1", "How   to read?")]), encoding="utf-8"
    )
    (tmp_path / "test" / "01.jsonl").write_text(
        _jsonl([_row("second", "def second(): return 2", "how to read?")]), encoding="utf-8"
    )

    dataset = CodeSearchNetReader().load(tmp_path, sample_size=1)

    assert {unit.qualname for unit in dataset.corpus} == {"first", "second"}
    assert len(dataset.examples) == 1
    assert dataset.duplicate_queries == 1
    with pytest.raises(ValueError, match=r"2.*1.*sample_size"):
        CodeSearchNetReader().load(tmp_path, sample_size=2)


@dataclass
class _Rankings:
    rankings: dict[str, tuple[Unit, ...]]

    def search(self, query: str, *, limit: int) -> SearchResults:
        hits = tuple(SearchHit(unit, 1.0, ()) for unit in self.rankings[query][:limit])
        return SearchResults(hits, "evaluation-generation")


def _unit(id_: str) -> Unit:
    return Unit(id_, f"{id_}.py", id_, "function", 1, 1, "", None, "def f(): pass")


def test_evaluation_calculates_cutoff_metrics_with_unique_relevant_ids() -> None:
    a, b, c, d = (_unit(letter) for letter in "abcd")
    dataset = EvaluationDataset(
        (a, b, c, d),
        (
            EvaluationExample("q1", ("a", "b")),
            EvaluationExample("q2", ("b",)),
            EvaluationExample("q3", ("c",)),
        ),
        123,
        "local-dataset",
    )
    rankings = _Rankings({"q1": (c, a, a, b), "q2": (b, a), "q3": (a, a, b, c)})

    metrics = RetrievalEvaluator(cast(HybridSearcher, rankings)).evaluate(dataset, cutoff=3)

    assert (metrics.sample_size, metrics.candidate_count, metrics.seed, metrics.cutoff) == (
        3,
        4,
        123,
        3,
    )
    assert metrics.mrr == pytest.approx((0.5 + 1) / 3)
    assert metrics.recall == pytest.approx((0.5 + 1) / 3)
    assert metrics.precision == pytest.approx(2 / 9)
    assert metrics.hit_rate == pytest.approx(2 / 3)
    assert metrics.map == pytest.approx((0.25 + 1) / 3)
    assert [ranking.first_relevant_rank for ranking in metrics.rankings] == [2, 1, None]
    assert metrics.rankings[0].top_ids == ("c", "a", "a")


class _Embeddings:
    def embed(self, texts: Sequence[str]) -> tuple[tuple[float, ...], ...]:
        return tuple((1.0, 0.0) for _ in texts)


@pytest.mark.integration
def test_benchmark_pins_revisions_and_measures_independent_updates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "source"
    repo = Repo.init(root, mkdir=True)
    author = Actor("Test author", "tests@example.invalid")
    (root / "keep.py").write_text("def keep(): return 1\n", encoding="utf-8")
    (root / "update.py").write_text(
        "def update(): return 2\ndef removed(): pass\n", encoding="utf-8"
    )
    (root / "legacy.py").write_text("def move(): return 3\n", encoding="utf-8")
    repo.git.add(".")
    base = repo.index.commit("base", author=author, committer=author).hexsha
    (root / "update.py").write_text("def update(): return 4\n", encoding="utf-8")
    (root / "new.py").write_text("def new(): return 5\n", encoding="utf-8")
    (root / "legacy.py").rename(root / "relocated.py")
    repo.git.add("-A")
    target = repo.index.commit("target", author=author, committer=author).hexsha

    original_store = tmp_path / "user-index"
    indexer = RepositoryIndexer(
        RepositoryReader(root),
        PythonParser(),
        DocumentParser(),
        _Embeddings(),
        LanceIndexStore(original_store),
        GitHistory(root),
        dimensions=2,
    )
    clock = iter(
        (
            0.0,
            8.0,
            10.0,
            12.0,
            13.0,
            13.5,
            20.0,
            22.0,
            24.0,
            27.0,
            28.0,
            28.5,
            30.0,
            35.0,
            36.0,
            37.0,
            38.0,
            38.5,
        )
    )
    monkeypatch.setattr("codeqa.evaluation.runner.perf_counter", clock.__next__)

    result = IndexingBenchmark(indexer).run("HEAD~1", "HEAD")

    assert (result.base_commit, result.target_commit) == (base, target)
    assert result.full_samples == (8.0, 3.0, 5.0)
    assert result.incremental_samples == (2.0, 2.0, 1.0)
    assert (result.full_seconds, result.incremental_seconds) == (5.0, 2.0)
    assert (result.changed_files, result.repeats) == (4, 3)
    assert result.noop_samples == (0.5, 0.5, 0.5)
    assert result.speedup == 2.5 and result.max_vector_difference == 0
    assert result.full_index_bytes > 0 and result.incremental_index_bytes > 0
    assert all(
        partial.units_embedded < full.units_embedded
        for partial, full in zip(result.incremental_reports, result.full_reports, strict=True)
    )
    assert not original_store.exists()
