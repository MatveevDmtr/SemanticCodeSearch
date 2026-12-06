from pathlib import Path
from unittest.mock import patch

import pytest
from typer.testing import CliRunner

from codeqa.cli import app

runner = CliRunner()


def test_help_is_available_without_models() -> None:
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    assert "search" in result.stdout
    assert "ask" in result.stdout


@pytest.mark.parametrize(
    "arguments",
    [
        ["index", "."],
        ["index", ".", "--full"],
        ["index", ".", "--staged"],
        ["search", "retry on timeout"],
        ["ask", "Where is the request timeout handled?"],
        ["evaluate", "data/python_test.jsonl"],
        ["benchmark", "--base", "HEAD~1", "--target", "HEAD"],
    ],
)
def test_unconfigured_commands_fail_explicitly(
    arguments: list[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    result = runner.invoke(app, arguments)
    assert result.exit_code == 2
    assert "Traceback" not in result.output


def test_invalid_result_limit_is_rejected() -> None:
    assert runner.invoke(app, ["search", "timeout", "--limit", "0"]).exit_code == 2


def test_serve_uses_requested_address_and_environment_log_level(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import logging

    monkeypatch.setenv("CODEQA_LOG_LEVEL", "DEBUG")
    with patch("uvicorn.run") as run_server:
        result = runner.invoke(app, ["serve", "--host", "127.0.0.1", "--port", "8765"])
    assert result.exit_code == 0
    assert run_server.call_args.kwargs == {
        "host": "127.0.0.1",
        "port": 8765,
        "log_config": None,
        "access_log": False,
    }
    assert logging.getLogger().level == logging.DEBUG
