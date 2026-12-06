"""CodeSearchNet benchmark contracts; no fabricated evaluation results."""

from dataclasses import dataclass
from pathlib import Path

from codeqa.domain import Unit
from codeqa.errors import FeatureNotImplementedError
from codeqa.index.service import RepositoryIndexer
from codeqa.search.hybrid import HybridSearcher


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


@dataclass(frozen=True, slots=True)
class RetrievalMetrics:
    sample_size: int
    candidate_count: int
    seed: int
    cutoff: int
    mrr: float
    recall: float


class CodeSearchNetReader:
    def load(self, path: Path, *, sample_size: int = 200, seed: int = 42) -> EvaluationDataset:
        """Read a pinned Python test split; sample queries separately from the candidate corpus."""
        raise FeatureNotImplementedError("CodeSearchNet loading is not implemented")


@dataclass(slots=True)
class RetrievalEvaluator:
    searcher: HybridSearcher

    def evaluate(self, dataset: EvaluationDataset, *, cutoff: int = 10) -> RetrievalMetrics:
        raise FeatureNotImplementedError("Retrieval evaluation is not implemented")


@dataclass(frozen=True, slots=True)
class TimingResult:
    full_seconds: float
    incremental_seconds: float
    changed_files: int
    repeats: int


@dataclass(slots=True)
class IndexingBenchmark:
    indexer: RepositoryIndexer

    def run(self, base: str, target: str, *, repeats: int = 3) -> TimingResult:
        """Compare full target builds with base-to-target updates using isolated indexes."""
        raise FeatureNotImplementedError("Indexing benchmarks are not implemented")
