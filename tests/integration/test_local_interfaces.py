"""Opt-in local-model check for terminal output and web workspace requests."""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from git import Actor, Repo
from typer.testing import CliRunner

from codeqa.cli import app
from codeqa.config import Settings
from codeqa.web.api import create_app


@pytest.mark.slow
@pytest.mark.integration
@pytest.mark.live_model
def test_local_model_works_through_pretty_cli_and_selected_web_repository(
    tmp_path: Path, live_settings: Settings, live_env_file: Path
) -> None:
    root = tmp_path / "repository"
    repository = Repo.init(root, mkdir=True)
    source = Path(__file__).resolve().parents[2] / "examples/network_client.py"
    (root / "network_client.py").write_text(source.read_text())
    repository.git.add("network_client.py")
    actor = Actor("Test", "test@example.invalid")
    repository.index.commit("example", author=actor, committer=actor)
    settings = live_settings.model_copy(
        update={
            "repository_root": tmp_path,
            "index_dir": tmp_path / "index",
        }
    )
    options = ["--env-file", str(live_env_file.resolve()), "--index-dir", str(settings.index_dir)]
    runner = CliRunner()
    indexed = runner.invoke(app, [*options, "index", str(root)])
    assert indexed.exit_code == 0, indexed.output
    assert "Индекс" in indexed.stdout
    question = "Where is the timeout argument passed to urlopen? Include a source citation."
    result = runner.invoke(app, [*options, "ask", question, "--limit", "1"])
    assert result.exit_code == 0, result.output
    assert "Источники" in result.stdout and "network_client.py:" in result.stdout
    with TestClient(create_app(settings, profile_files={})) as client:
        response = client.post(
            "/v1/ask",
            json={
                "question": question,
                "limit": 1,
                "profile": "local",
                "repository": str(root),
            },
        )
        assert response.status_code == 200, response.text
        assert "urlopen" in response.json()["answer"]["text"]
        assert response.json()["answer"]["citations"]
