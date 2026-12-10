"""Binary relevance metrics and reproducible statistical summaries."""

from collections.abc import Sequence
from dataclasses import dataclass
from math import floor, isfinite, log2
from random import Random
from statistics import fmean


@dataclass(frozen=True, slots=True)
class RankingScores:
    mrr: float
    recall: float
    precision: float
    hit_rate: float
    average_precision: float
    ndcg: float


def score_ranking(
    retrieved: Sequence[str], relevant: Sequence[str], *, cutoff: int
) -> RankingScores:
    relevant_ids = set(relevant)
    if cutoff < 1 or not relevant_ids:
        raise ValueError("Scoring needs a positive cutoff and at least one relevant item")
    seen: set[str] = set()
    hits = 0
    reciprocal_rank = average_precision = dcg = 0.0
    for rank, identifier in enumerate(retrieved[:cutoff], 1):
        if identifier in relevant_ids and identifier not in seen:
            hits += 1
            if not reciprocal_rank:
                reciprocal_rank = 1 / rank
            average_precision += hits / rank
            dcg += 1 / log2(rank + 1)
        seen.add(identifier)
    ideal_dcg = sum(1 / log2(rank + 1) for rank in range(1, min(cutoff, len(relevant_ids)) + 1))
    return RankingScores(
        reciprocal_rank,
        hits / len(relevant_ids),
        hits / cutoff,
        float(hits > 0),
        average_precision / len(relevant_ids),
        dcg / ideal_dcg,
    )


def percentile(values: Sequence[float], fraction: float) -> float:
    """Linear quantile: h=(n-1)*p, interpolate adjacent order statistics."""
    if not values or not 0 <= fraction <= 1 or not all(isfinite(value) for value in values):
        raise ValueError("Percentiles need finite observations and a fraction in [0, 1]")
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    left = floor(position)
    right = min(left + 1, len(ordered) - 1)
    return ordered[left] + (position - left) * (ordered[right] - ordered[left])


def bootstrap_interval(
    values: Sequence[float], *, seed: int = 42, resamples: int = 2000
) -> tuple[float, float]:
    """Percentile 95% interval for the mean, resampling observations with replacement."""
    if not values or resamples < 1 or not all(isfinite(value) for value in values):
        raise ValueError("Bootstrap needs finite observations and a positive resample count")
    if min(values) == max(values):
        return values[0], values[0]
    random = Random(seed)
    estimates = [fmean(random.choices(values, k=len(values))) for _ in range(resamples)]
    return percentile(estimates, 0.025), percentile(estimates, 0.975)


@dataclass(frozen=True, slots=True)
class LatencySummary:
    count: int
    mean_seconds: float
    p50_seconds: float
    p95_seconds: float
    p99_seconds: float
    queries_per_second: float | None


def latency_summary(values: Sequence[float]) -> LatencySummary:
    if not values or any(not isfinite(value) or value < 0 for value in values):
        raise ValueError("Latency measurements must be finite, nonnegative and nonempty")
    total = sum(values)
    return LatencySummary(
        len(values),
        fmean(values),
        percentile(values, 0.5),
        percentile(values, 0.95),
        percentile(values, 0.99),
        len(values) / total if total else None,
    )
