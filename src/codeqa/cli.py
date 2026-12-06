"""Command-line surface; domain operations are intentionally unavailable in this scaffold."""

import logging
import os
from pathlib import Path
from typing import Annotated, NoReturn

import typer

from codeqa.logging import configure_logging

app = typer.Typer(no_args_is_help=True, help="Search and explain a Python repository.")
Limit = Annotated[int, typer.Option(min=1, max=50, help="Number of source units.")]


def _unavailable(feature: str) -> NoReturn:
    logging.getLogger(__name__).error("%s is not implemented (project scaffold)", feature)
    raise typer.Exit(code=2)


@app.callback()
def main() -> None:
    configure_logging(os.getenv("CODEQA_LOG_LEVEL", "INFO"))


@app.command("index")
def index_repository(
    repository: Annotated[Path, typer.Argument(help="Repository directory.")] = Path(),
    full: Annotated[bool, typer.Option(help="Rebuild the entire index.")] = False,
    staged: Annotated[bool, typer.Option(help="Index staged Git blobs.")] = False,
    revision: Annotated[str, typer.Option(help="Git revision to index.")] = "HEAD",
) -> None:
    """Create or incrementally update a repository index."""
    _unavailable("Indexing")


@app.command()
def search(query: Annotated[str, typer.Argument()], limit: Limit = 5) -> None:
    """Find source units using vector, lexical and identifier matches."""
    _unavailable("Search")


@app.command()
def ask(question: Annotated[str, typer.Argument()], limit: Limit = 5) -> None:
    """Answer a question with file and line citations."""
    _unavailable("Question answering")


@app.command()
def evaluate(
    dataset: Annotated[Path, typer.Argument(help="Local CodeSearchNet Python test data.")],
    sample_size: Annotated[int, typer.Option(min=1)] = 200,
    seed: int = 42,
    cutoff: Annotated[int, typer.Option(min=1)] = 10,
) -> None:
    """Measure retrieval MRR and Recall on a reproducible sample."""
    _unavailable("Evaluation")


@app.command()
def benchmark(
    base: Annotated[str, typer.Option(help="Base commit.")],
    target: Annotated[str, typer.Option(help="Target commit.")],
    repeats: Annotated[int, typer.Option(min=1)] = 3,
) -> None:
    """Compare full and incremental indexing times."""
    _unavailable("Benchmarking")


@app.command()
def serve(
    host: str = "127.0.0.1",
    port: Annotated[int, typer.Option(min=1, max=65535)] = 8000,
) -> None:
    """Run the FastAPI scaffold with JSON application/server logs."""
    import uvicorn

    uvicorn.run(
        "codeqa.web.api:create_app",
        factory=True,
        host=host,
        port=port,
        log_config=None,
        access_log=False,
    )
