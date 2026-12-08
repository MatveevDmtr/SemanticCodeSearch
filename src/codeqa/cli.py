"""CLI workflows over the same services used by the HTTP API."""

import json
import logging
import os
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Annotated, Literal

import typer
from dotenv import dotenv_values
from pydantic import ValidationError
from pydantic_settings import SettingsError

from codeqa.application import Application, open_application
from codeqa.config import Settings
from codeqa.errors import CodeQAError
from codeqa.evaluation.runner import CodeSearchNetReader, IndexingBenchmark, RetrievalEvaluator
from codeqa.logging import configure_logging
from codeqa.presentation import show_answer, show_index, show_search
from codeqa.search.hybrid import SearchMode

app = typer.Typer(no_args_is_help=True, help="Search and explain a Python repository.")
Limit = Annotated[int, typer.Option(min=1, max=50, help="Number of source units.")]
JsonOutput = Annotated[bool, typer.Option("--json", help="Emit machine-readable JSON.")]


@dataclass(frozen=True)
class _Options:
    env_file: Path
    index_dir: Path | None


def _settings(context: typer.Context) -> Settings:
    options: _Options = context.obj
    try:
        settings = Settings(_env_file=options.env_file)
    except (ValidationError, SettingsError):
        raise CodeQAError(
            "Invalid configuration: set model API URLs and identifiers in the environment or .env"
        ) from None
    return (
        settings.model_copy(update={"index_dir": options.index_dir})
        if options.index_dir
        else settings
    )


@contextmanager
def _runtime(context: typer.Context, repository: Path = Path()) -> Iterator[Application]:
    try:
        with open_application(_settings(context), repository) as application:
            yield application
    except (CodeQAError, ValueError) as error:
        logging.getLogger(__name__).error("%s", error)
        raise typer.Exit(2) from None
    except OSError:
        logging.getLogger(__name__).error("Cannot access the requested local files")
        raise typer.Exit(2) from None


def _output(value: object, path: Path | None = None) -> None:
    text = json.dumps(value, ensure_ascii=False, indent=2)
    if path:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(text + "\n", encoding="utf-8")
        temporary.replace(path)
    typer.echo(text)


@app.callback()
def main(
    context: typer.Context,
    env_file: Annotated[Path, typer.Option(help="Private dotenv settings file.")] = Path(".env"),
    index_dir: Annotated[
        Path | None, typer.Option(help="Override the configured index directory.")
    ] = None,
) -> None:
    context.obj = _Options(env_file, index_dir)
    level = (
        os.getenv("CODEQA_LOG_LEVEL") or dotenv_values(env_file).get("CODEQA_LOG_LEVEL") or "INFO"
    )
    if level not in {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}:
        raise typer.BadParameter("Invalid CODEQA_LOG_LEVEL")
    configure_logging(level)


@app.command("index")
def index_repository(
    context: typer.Context,
    repository: Annotated[Path, typer.Argument(exists=True, file_okay=False)] = Path(),
    full: Annotated[
        bool, typer.Option(help="Reparse all files, rebuilding incompatible indexes.")
    ] = False,
    staged: Annotated[bool, typer.Option(help="Read staged blobs instead of a commit.")] = False,
    revision: Annotated[str, typer.Option(help="Git commit to index.")] = "HEAD",
    json_output: JsonOutput = False,
) -> None:
    """Create or incrementally update an immutable repository snapshot."""
    if staged and (full or revision != "HEAD"):
        raise typer.BadParameter("--staged cannot be combined with --full or --revision")
    with _runtime(context, repository) as runtime:
        report = (
            runtime.indexer.index_staged()
            if staged
            else runtime.indexer.index(revision=revision, full=full)
        )
        if json_output:
            _output(asdict(report))
        else:
            show_index(report)


@app.command()
def search(
    context: typer.Context,
    query: Annotated[str, typer.Argument()],
    limit: Limit = 5,
    mode: Annotated[Literal["hybrid", "vector", "lexical"], typer.Option()] = "hybrid",
    json_output: JsonOutput = False,
) -> None:
    """Find source units using vector, lexical and exact identifier matches."""
    with _runtime(context) as runtime:
        results = replace(runtime.searcher, mode=mode).search(query, limit=limit)
        if json_output:
            _output(asdict(results))
        else:
            show_search(results)


@app.command()
def ask(
    context: typer.Context,
    question: Annotated[str, typer.Argument()],
    limit: Limit = 5,
    json_output: JsonOutput = False,
) -> None:
    """Answer using verified citations from the indexed snapshot."""
    with _runtime(context) as runtime:
        answer = runtime.answers.ask(question, limit=limit)
        if json_output:
            _output(asdict(answer))
        else:
            show_answer(answer)


@app.command()
def evaluate(
    context: typer.Context,
    dataset: Annotated[
        Path, typer.Argument(exists=True, help="Local Python test JSONL or shard directory.")
    ],
    sample_size: Annotated[int, typer.Option(min=1)] = 200,
    seed: int = 42,
    cutoff: Annotated[int, typer.Option(min=1, max=50)] = 10,
    mode: Annotated[Literal["all", "hybrid", "vector", "lexical"], typer.Option()] = "all",
    output: Annotated[Path | None, typer.Option(help="Save the complete JSON report.")] = None,
) -> None:
    """Measure retrieval against all candidates; sample only the queries."""
    with _runtime(context):
        data = CodeSearchNetReader().load(dataset, sample_size=sample_size, seed=seed)
        settings = _settings(context)
        isolated = settings.model_copy(
            update={"index_dir": settings.index_dir / "evaluation" / data.source_sha256}
        )
        with open_application(isolated) as experiment:
            report = experiment.indexer.index_units(
                data.corpus,
                snapshot_id="codesearchnet:" + data.source_sha256,
                repository_id="codesearchnet:" + data.source_sha256,
            )
            modes: tuple[SearchMode, ...] = (
                ("lexical", "vector", "hybrid") if mode == "all" else (mode,)
            )
            metrics = {
                name: asdict(
                    RetrievalEvaluator(replace(experiment.searcher, mode=name)).evaluate(
                        data, cutoff=cutoff
                    )
                )
                for name in modes
            }
            _output(
                {
                    "dataset_sha256": data.source_sha256,
                    "skipped_rows": data.skipped_rows,
                    "duplicate_queries": data.duplicate_queries,
                    "embedding_model": settings.embedding_model,
                    "embedding_revision": settings.embedding_revision,
                    "representation_version": experiment.indexer.representation_version,
                    "query_prefix": settings.embedding_query_prefix,
                    "index": asdict(report),
                    "metrics": metrics,
                },
                output,
            )


@app.command()
def benchmark(
    context: typer.Context,
    base: Annotated[str, typer.Option(help="Base commit.")],
    target: Annotated[str, typer.Option(help="Target commit.")],
    repeats: Annotated[int, typer.Option(min=1)] = 3,
    repository: Annotated[Path, typer.Option(exists=True, file_okay=False)] = Path(),
    output: Path | None = None,
) -> None:
    """Compare independently built full and incremental indexes."""
    with _runtime(context, repository) as runtime:
        _output(
            asdict(IndexingBenchmark(runtime.indexer).run(base, target, repeats=repeats)), output
        )


@app.command()
def serve(
    context: typer.Context,
    host: str = "127.0.0.1",
    port: Annotated[int, typer.Option(min=1, max=65535)] = 8000,
) -> None:
    """Serve search and answers; health/docs also work before configuration."""
    import uvicorn

    from codeqa.web.api import create_app

    try:
        settings = _settings(context)
    except CodeQAError:
        settings = None
    uvicorn.run(
        create_app(settings=settings, env_file=context.obj.env_file),
        host=host,
        port=port,
        log_config=None,
        access_log=False,
    )
