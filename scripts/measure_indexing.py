"""Measure indexing across deterministic Git changes using the real local BGE API."""

import argparse
import json
import logging
import resource
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

from git import Actor, Repo

from codeqa.application import open_application
from codeqa.config import Settings
from codeqa.evaluation.runner import IndexingBenchmark
from codeqa.logging import configure_logging

LOG = logging.getLogger(__name__)
CASES = ("noop", "modify_1", "modify_10", "modify_50", "rename", "delete", "add")
DATE = "2026-01-01T00:00:00+0000"


def fixture(root: Path) -> tuple[Repo, str]:
    repo = Repo.init(root)
    for number in range(100):
        functions = []
        for part in range(2):
            lines = [
                f"def function_{number}_{part}(value):",
                f'    """Process value in unit {number}/{part}."""',
            ]
            lines.extend(f"    value = value + {step}" for step in range(48))
            lines.append("    return value")
            functions.append("\n".join(lines))
        (root / f"unit_{number:03}.py").write_text("\n\n".join(functions) + "\n")
    repo.git.add("-A")
    actor = Actor("Performance fixture", "performance@example.invalid")
    base = repo.index.commit(
        "Base 10300-line fixture", author=actor, committer=actor, author_date=DATE, commit_date=DATE
    ).hexsha
    return repo, base


def target(repo: Repo, base: str, name: str) -> str:
    repo.git.reset("--hard", base)
    root = Path(repo.working_tree_dir or "")
    if name.startswith("modify_"):
        for number in range(int(name.split("_")[1])):
            path = root / f"unit_{number:03}.py"
            path.write_text(
                path.read_text().replace("value = value + 0", "value = value + 1000", 1)
            )
    elif name == "rename":
        (root / "unit_000.py").rename(root / "renamed.py")
    elif name == "delete":
        (root / "unit_000.py").unlink()
    elif name == "add":
        (root / "added.py").write_text("def added(value):\n    return value + 1\n")
    else:
        return base
    repo.git.add("-A")
    actor = Actor("Performance fixture", "performance@example.invalid")
    return repo.index.commit(
        name, author=actor, committer=actor, author_date=DATE, commit_date=DATE
    ).hexsha


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env-file", type=Path, default=Path(".env"))
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--cases", nargs="+", choices=CASES, default=list(CASES))
    parser.add_argument("--output", type=Path, default=Path("results/indexing-expanded.json"))
    args = parser.parse_args()
    configure_logging("INFO")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    settings = Settings(_env_file=args.env_file)
    if (
        settings.embedding_base_url.host not in {"127.0.0.1", "localhost", "::1"}
        or settings.embedding_model != "bge-small-en-v1.5"
        or settings.http_trust_env
    ):
        raise ValueError("Use the compact loopback BGE profile without proxy environment")
    if args.repeats < 1:
        raise ValueError("repeats must be positive")
    results = {}
    with TemporaryDirectory(prefix="codeqa-measure-fixture-") as directory:
        root = Path(directory)
        repo, base = fixture(root)
        for case in args.cases:
            commit = target(repo, base, case)
            repeats = args.repeats if case in CASES[:4] else 1
            LOG.info("Scenario %s, %d repeats", case, repeats)
            with open_application(settings, root) as application:
                application.indexer.embeddings.embed(["Warm up the local embedding model"])
                measured = IndexingBenchmark(application.indexer).run(base, commit, repeats=repeats)
            results[case] = asdict(measured)
            report = {
                "source_files": 100,
                "source_units": 200,
                "source_lines": 10300,
                "embedding_model": settings.embedding_model,
                "embedding_revision": settings.embedding_revision,
                "repeats": args.repeats,
                "edge_case_repeats": 1,
                "process_peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
                "scenarios": results,
            }
            args.output.parent.mkdir(parents=True, exist_ok=True)
            temporary = args.output.with_suffix(".tmp")
            temporary.write_text(json.dumps(report, indent=2) + "\n")
            temporary.replace(args.output)
    LOG.info("Saved complete indexing measurements: %s", args.output)


if __name__ == "__main__":
    main()
