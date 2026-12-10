"""Hand-calculated retrieval scores and statistical summaries."""

from dataclasses import astuple
from math import log2

import pytest

from codeqa.evaluation.metrics import bootstrap_interval, latency_summary, percentile, score_ranking


def test_ranking_metrics_handle_multiple_relevant_items_and_duplicates() -> None:
    score = score_ranking(("noise", "a", "a", "b"), ("a", "b"), cutoff=4)
    assert score.mrr == 0.5
    assert score.recall == 1 and score.hit_rate == 1
    assert score.precision == 0.5
    assert score.average_precision == 0.5
    assert score.ndcg == pytest.approx((1 / log2(3) + 1 / log2(5)) / (1 + 1 / log2(3)))


def test_short_rankings_keep_k_as_the_precision_denominator() -> None:
    score = score_ranking(("a",), ("a", "b"), cutoff=5)
    assert score.precision == 0.2 and score.recall == 0.5
    assert score.average_precision == 0.5
    assert score.ndcg == pytest.approx(1 / (1 + 1 / log2(3)))


def test_missing_relevant_items_contribute_zero_scores() -> None:
    score = score_ranking(("noise",), ("a",), cutoff=1)
    assert astuple(score) == (0,) * 6


@pytest.mark.parametrize("cutoff,relevant", [(0, ("a",)), (1, ())])
def test_invalid_judgments_are_rejected(cutoff: int, relevant: tuple[str, ...]) -> None:
    with pytest.raises(ValueError):
        score_ranking(("a",), relevant, cutoff=cutoff)


def test_latency_percentiles_use_linear_interpolation() -> None:
    summary = latency_summary((0.4, 0.1, 0.3, 0.2))
    assert summary.mean_seconds == pytest.approx(0.25)
    assert summary.p50_seconds == pytest.approx(0.25)
    assert summary.p95_seconds == pytest.approx(0.385)
    assert summary.p99_seconds == pytest.approx(0.397)
    assert summary.queries_per_second == pytest.approx(4)
    assert percentile((7,), 0.95) == 7


def test_bootstrap_is_reproducible_and_constant_scores_have_no_spread() -> None:
    assert bootstrap_interval((0.2,) * 20, seed=42) == pytest.approx((0.2, 0.2))
    assert bootstrap_interval((0, 1, 0.5), seed=17) == bootstrap_interval((0, 1, 0.5), seed=17)


@pytest.mark.parametrize("values", [(), (-1,), (float("nan"),)])
def test_latency_rejects_empty_negative_or_nonfinite_measurements(
    values: tuple[float, ...],
) -> None:
    with pytest.raises(ValueError):
        latency_summary(values)


def test_zero_clock_resolution_does_not_invent_throughput() -> None:
    assert latency_summary((0.0,)).queries_per_second is None
