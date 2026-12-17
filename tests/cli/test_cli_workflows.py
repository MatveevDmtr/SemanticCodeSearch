import json
import re
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager
from pathlib import Path

import httpx
import pytest
from git import Actor, Repo
from typer.testing import CliRunner, Result

import codeqa.cli as cli
from codeqa.application import Application, open_application
from codeqa.config import Settings
from tests.answer.fixtures import approved_evidence


@pytest.fixture
def command(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    model_environment: None,
) -> Iterator[Callable[[list[str]], Result]]:
    monkeypatch.setenv("CODEQA_EMBEDDING_DIMENSIONS", "2")
    monkeypatch.setenv("CODEQA_HTTP_RETRY_ATTEMPTS", "1")

    def response(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        if request.url.path.endswith("embeddings"):
            return httpx.Response(
                200,
                json={
                    "data": [
                        {"index": index, "embedding": [1.0, float(len(text))]}
                        for index, text in enumerate(payload["input"])
                    ]
                },
            )
        label = re.findall(r"\[[^\[\]\n]+:\d+-\d+\]", payload["messages"][-1]["content"])[0]
        decision = approved_evidence(
            payload["messages"][0]["content"], payload["messages"][1]["content"]
        )
        return httpx.Response(
            200, json={"choices": [{"message": {"content": decision or "Evidence " + label}}]}
        )

    def build(settings: Settings, repository: Path = Path()) -> AbstractContextManager[Application]:
        return open_application(settings, repository, transport=httpx.MockTransport(response))

    monkeypatch.setattr(cli, "open_application", build)
    runner = CliRunner()

    def invoke(arguments: list[str]) -> Result:
        return runner.invoke(
            cli.app,
            [
                "--env-file",
                str(tmp_path / "absent.env"),
                "--index-dir",
                str(tmp_path / "index"),
                *arguments,
            ],
        )

    yield invoke


@pytest.fixture
def repository(tmp_path: Path) -> Path:
    path = tmp_path / "repo"
    repo = Repo.init(path, mkdir=True)
    (path / "code.py").write_text("def retry_timeout():\n    return 1\n", encoding="utf-8")
    repo.git.add("-A")
    actor = Actor("Tests", "tests@example.invalid")
    repo.index.commit("base", author=actor, committer=actor)
    return path


def test_cli_index_search_ask_and_json_output(
    command: Callable[[list[str]], Result], repository: Path
) -> None:
    indexed = command(["index", str(repository), "--json"])
    assert indexed.exit_code == 0, indexed.output
    report = json.loads(indexed.stdout)
    assert report["units_embedded"] == 1
    searched = command(["search", "retry_timeout", "--limit", "1", "--json"])
    assert searched.exit_code == 0, searched.output
    results = json.loads(searched.stdout)
    assert results["hits"][0]["unit"]["path"] == "code.py"
    assert results["snapshot_id"] == report["snapshot_id"]
    answer = command(["ask", "retry_timeout", "--json"])
    assert answer.exit_code == 0, answer.output
    assert json.loads(answer.stdout)["citations"][0]["snapshot_id"] == report["snapshot_id"]
    noop = command(["index", str(repository), "--json"])
    assert json.loads(noop.stdout)["units_embedded"] == 0
    assert json.loads(noop.stdout)["snapshot_id"] == report["snapshot_id"]


def test_cli_reports_missing_index_and_invalid_flags(
    command: Callable[[list[str]], Result], repository: Path
) -> None:
    missing = command(["search", "timeout"])
    assert missing.exit_code == 2
    assert "Build the repository index" in missing.output
    invalid = command(["index", str(repository), "--staged", "--full"])
    assert invalid.exit_code == 2
    assert "cannot be combined" in invalid.output


def test_cli_evaluation_isolated_from_user_index(
    command: Callable[[list[str]], Result], repository: Path, tmp_path: Path
) -> None:
    baseline = json.loads(command(["index", str(repository), "--json"]).stdout)
    dataset = tmp_path / "python_test.jsonl"
    rows = [
        {
            "code": "def retry_timeout():\n    return 1",
            "docstring": "Retry timeout",
            "func_name": "retry_timeout",
            "path": "a.py",
        },
        {
            "code": "def render():\n    return 2",
            "docstring": "Render output",
            "func_name": "render",
            "path": "b.py",
        },
    ]
    dataset.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
    output = tmp_path / "report.json"
    result = command(
        ["evaluate", str(dataset), "--sample-size", "2", "--cutoff", "2", "--output", str(output)]
    )
    assert result.exit_code == 0, result.output
    report = json.loads(output.read_text())
    assert set(report["metrics"]) == {"lexical", "vector", "hybrid"}
    assert report["metrics"]["vector"]["sample_size"] == 2
    assert report["metrics"]["vector"]["candidate_count"] == 2
    assert (
        json.loads(command(["search", "retry_timeout", "--json"]).stdout)["snapshot_id"]
        == baseline["snapshot_id"]
    )


def test_cli_benchmark_measures_revisions(
    command: Callable[[list[str]], Result], repository: Path
) -> None:
    repo = Repo(repository)
    (repository / "other.py").write_text("def other():\n    return 3\n")
    repo.git.add("-A")
    actor = Actor("Tests", "tests@example.invalid")
    repo.index.commit("change", author=actor, committer=actor)
    result = command(
        [
            "benchmark",
            "--base",
            "HEAD~1",
            "--target",
            "HEAD",
            "--repository",
            str(repository),
            "--repeats",
            "1",
        ]
    )
    assert result.exit_code == 0, result.output
    report = json.loads(result.stdout)
    assert report["changed_files"] == 1
    assert report["repeats"] == 1
    assert report["full_seconds"] >= 0


def test_cli_renders_readable_results_by_default(
    command: Callable[[list[str]], Result], repository: Path
) -> None:
    indexed = command(["index", str(repository)])
    assert indexed.exit_code == 0, indexed.output
    assert "Индекс" in indexed.stdout and '"units_embedded"' not in indexed.stdout
    searched = command(["search", "retry_timeout"])
    assert searched.exit_code == 0, searched.output
    assert "code.py:1-2" in searched.stdout and '"hits"' not in searched.stdout
    answer = command(["ask", "retry_timeout"])
    assert answer.exit_code == 0, answer.output
    assert "Evidence" in answer.stdout and "Источники" in answer.stdout
    assert "code.py:1-2" in answer.stdout and '"citations"' not in answer.stdout
