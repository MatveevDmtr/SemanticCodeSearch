"""Reproduce retrieval quality and separate uncached local-HTTP latency measurements."""

import argparse
import hashlib
import json
import logging
import platform
import random
import resource
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from statistics import fmean
from time import perf_counter

import httpx

from codeqa.config import Settings
from codeqa.evaluation.metrics import bootstrap_interval, latency_summary, score_ranking
from codeqa.evaluation.runner import CodeSearchNetReader, RetrievalEvaluator
from codeqa.index.representation import identifiers, to_text
from codeqa.index.store import LanceIndexStore
from codeqa.logging import configure_logging
from codeqa.models.budget import truncate_for_tokens
from codeqa.models.http import OpenAIEmbeddingClient
from codeqa.search.hybrid import HybridSearcher, SearchMode

LOG = logging.getLogger(__name__)
MODES: tuple[SearchMode, ...] = ("lexical", "vector", "hybrid")


@dataclass
class QueryVectors:
    vectors: dict[str, tuple[float, ...]]
    max_tokens: int

    def embed(self, texts: Sequence[str]) -> tuple[tuple[float, ...], ...]:
        return tuple(self.vectors[text] for text in texts)


def save(path: Path, report: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset", type=Path, default=Path("data/codesearchnet/python_test.jsonl.gz")
    )
    parser.add_argument("--index-dir", type=Path, default=Path("results/csn-index"))
    parser.add_argument("--env-file", type=Path, default=Path(".env"))
    parser.add_argument("--queries", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--latency-queries", type=int, default=100)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", type=Path, default=Path("results/retrieval-expanded.json"))
    args = parser.parse_args()
    configure_logging("INFO")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    settings = Settings(_env_file=args.env_file)
    if settings.embedding_base_url.host not in {"127.0.0.1", "localhost", "::1"}:
        raise ValueError("This measurement protocol only permits a local embedding API")
    if settings.embedding_model != "bge-small-en-v1.5" or settings.http_trust_env:
        raise ValueError("Use the compact local BGE profile without environment proxies")
    if args.repeats < 1 or not 1 <= args.latency_queries <= args.queries:
        raise ValueError("Choose positive repeats and latency_queries <= queries")
    data = CodeSearchNetReader().load(args.dataset, sample_size=args.queries, seed=args.seed)
    store = LanceIndexStore(args.index_dir)
    with store.read() as view:
        if view is None:
            raise ValueError("Build the evaluation corpus index with codeqa evaluate first")
        records = view.records()
        if {record.unit for record in records} != set(data.corpus):
            raise ValueError("Saved evaluation corpus does not match the supplied dataset")
        for record in records:
            if record.identifiers != identifiers(record.unit):
                raise ValueError("Saved identifiers differ from the current extractor")
            text = truncate_for_tokens(to_text(record.unit), settings.embedding_max_tokens)
            if hashlib.sha256(text.encode()).hexdigest() != record.representation_hash:
                raise ValueError("Saved embedding representation differs from the current renderer")
        manifest = view.manifest
    LOG.info("Validated %d saved corpus vectors; dataset %s", len(records), data.source_sha256)
    budget = settings.embedding_max_tokens - len(settings.embedding_query_prefix.encode())
    query_texts = list(
        dict.fromkeys(
            settings.embedding_query_prefix + truncate_for_tokens(item.query, budget)
            for item in data.examples
        )
    )
    report: dict[str, object] = {
        "dataset": {
            "sha256": data.source_sha256,
            "queries": len(data.examples),
            "candidates": len(data.corpus),
            "seed": data.seed,
            "skipped_rows": data.skipped_rows,
            "duplicate_queries": data.duplicate_queries,
        },
        "profile": {
            "embedding_model": settings.embedding_model,
            "embedding_revision": settings.embedding_revision,
            "dimensions": settings.embedding_dimensions,
            "max_tokens": settings.embedding_max_tokens,
            "query_prefix": settings.embedding_query_prefix,
            "snapshot_id": manifest.snapshot_id,
            "python": platform.python_version(),
        },
        "sampled_ids": [item.relevant_ids for item in data.examples],
        "quality_protocol": "Real query vectors precomputed once; saved corpus vectors validated",
        "latency_protocol": "Warm serial search with fresh embedding HTTP; shuffled method order",
    }
    with httpx.Client(
        base_url=str(settings.embedding_base_url).rstrip("/") + "/",
        headers={"Authorization": f"Bearer {settings.embedding_api_key.get_secret_value()}"},
        timeout=settings.http_timeout_seconds,
        trust_env=False,
    ) as http:
        backend = OpenAIEmbeddingClient(
            http,
            settings.embedding_model,
            settings.embedding_dimensions,
            settings.embedding_batch_size,
            settings.embedding_max_tokens,
            settings.http_retry_attempts,
        )
        base = HybridSearcher(
            store,
            backend,
            settings.embedding_query_prefix,
            embedding_model=settings.embedding_model,
            embedding_revision=settings.embedding_revision,
            embedding_dimensions=settings.embedding_dimensions,
        )
        base.check_compatibility(manifest)
        vectors: list[tuple[float, ...]] = []
        for offset in range(0, len(query_texts), 32):
            vectors.extend(backend.embed(query_texts[offset : offset + 32]))
            LOG.info("Query embeddings: %d/%d", len(vectors), len(query_texts))
        quality_search = replace(
            base,
            embeddings=QueryVectors(
                dict(zip(query_texts, vectors, strict=True)), settings.embedding_max_tokens
            ),
        )
        quality = {}
        per_query_scores = {}
        for mode in MODES:
            LOG.info("Quality: %s on %d queries", mode, len(data.examples))
            metrics = RetrievalEvaluator(replace(quality_search, mode=mode)).evaluate(
                data, cutoff=10
            )
            quality[mode] = asdict(metrics)
            at_k = {}
            for cutoff in (1, 5, 10):
                scores = [
                    score_ranking(row.top_ids, row.relevant_ids, cutoff=cutoff)
                    for row in metrics.rankings
                ]
                at_k[str(cutoff)] = {
                    name: fmean(asdict(score)[name] for score in scores)
                    for name in asdict(scores[0])
                }
            quality[mode]["at_k"] = at_k
            per_query_scores[mode] = [
                score_ranking(row.top_ids, row.relevant_ids, cutoff=10).mrr
                for row in metrics.rankings
            ]
            report["quality"] = quality
            save(args.output, report)
        delta = [
            left - right
            for left, right in zip(
                per_query_scores["vector"], per_query_scores["hybrid"], strict=True
            )
        ]
        report["vector_minus_hybrid_mrr"] = {
            "mean": fmean(delta),
            "ci95": bootstrap_interval(delta, seed=args.seed),
        }
        queries = random.Random(args.seed + 1).sample(list(data.examples), args.latency_queries)
        searchers = {mode: replace(base, mode=mode) for mode in MODES}
        for mode in MODES:
            for example in queries[:5]:
                searchers[mode].search(example.query, limit=10)
        timings: dict[str, list[float]] = {mode: [] for mode in MODES}
        order = random.Random(args.seed + 2)
        for repeat in range(args.repeats):
            LOG.info("HTTP latency repeat %d/%d", repeat + 1, args.repeats)
            for example in queries:
                modes = list(MODES)
                order.shuffle(modes)
                for mode in modes:
                    started = perf_counter()
                    searchers[mode].search(example.query, limit=10)
                    timings[mode].append(perf_counter() - started)
        report["latency"] = {
            mode: {**asdict(latency_summary(samples)), "samples": samples}
            for mode, samples in timings.items()
        }
        report["latency_queries"] = args.latency_queries
        report["latency_repeats"] = args.repeats
        report["process_peak_rss_mib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
        save(args.output, report)
        LOG.info("Saved complete report: %s", args.output)


if __name__ == "__main__":
    main()
