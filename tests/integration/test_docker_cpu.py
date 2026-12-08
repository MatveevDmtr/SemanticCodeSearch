"""Opt-in CPU image check: no credentials, real local models, CLI/API/web."""

import json
import os
import socket
import subprocess
import time
from pathlib import Path

import httpx
import pytest

from codeqa import __version__


def _docker(*args: str, input_text: str | None = None) -> str:
    result = subprocess.run(
        ["docker", *args],
        input=input_text,
        text=True,
        capture_output=True,
        timeout=180,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    return result.stdout


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _wait_http(url: str) -> httpx.Response:
    for _ in range(40):
        try:
            response = httpx.get(url, timeout=2, trust_env=False)
            response.raise_for_status()
            return response
        except httpx.HTTPError:
            time.sleep(0.5)
    pytest.fail(f"Container did not become ready: {url}")


@pytest.mark.slow
@pytest.mark.integration
@pytest.mark.live_model
def test_cpu_image_indexes_and_answers_without_private_credentials(
    pytestconfig: pytest.Config,
) -> None:
    image = str(pytestconfig.getoption("--docker-image"))
    api = f"codeqa-cpu-smoke-{os.getpid()}"
    web, volume = api + "-web", api + "-data"
    try:
        api_port = _free_port()
        _docker(
            "run",
            "-d",
            "--pull=never",
            "--name",
            api,
            "--network",
            "host",
            "--mount",
            f"type=volume,source={volume},target=/data",
            image,
            "codeqa",
            "serve",
            "--host",
            "127.0.0.1",
            "--port",
            str(api_port),
        )
        api_url = f"http://127.0.0.1:{api_port}"
        health = _wait_http(api_url + "/health").json()
        assert health == {"status": "unindexed", "version": __version__}
        _docker(
            "exec",
            api,
            "python",
            "-c",
            """
import os
from pathlib import Path
from codeqa.config import Settings
s = Settings()
assert os.getuid() == 10001
assert str(s.chat_base_url) == 'http://127.0.0.1:8082/v1'
assert str(s.embedding_base_url) == 'http://127.0.0.1:8081/v1'
assert s.chat_model == 'qwen2.5-coder-1.5b-instruct'
assert s.embedding_model == 'bge-small-en-v1.5'
assert not s.chat_api_key.get_secret_value() and not s.embedding_api_key.get_secret_value()
assert not any(name.startswith('CODEQA_SSH_') for name in os.environ)
assert not Path('/app/.env').exists() and not Path('/app/.env.remote').exists()
assert not (Path.home() / '.ssh').exists()
""",
        )
        source = (Path(__file__).resolve().parents[2] / "examples/network_client.py").read_text()
        _docker(
            "exec",
            "-i",
            api,
            "python",
            "-c",
            "import sys; from pathlib import Path; p=Path('/tmp/repository'); "
            "p.mkdir(); (p/'network_client.py').write_text(sys.stdin.read())",
            input_text=source,
        )
        _docker("exec", api, "git", "init", "-q", "/tmp/repository")
        _docker("exec", api, "git", "-C", "/tmp/repository", "add", "network_client.py")
        _docker(
            "exec",
            api,
            "git",
            "-C",
            "/tmp/repository",
            "-c",
            "user.name=Smoke",
            "-c",
            "user.email=smoke@example.invalid",
            "commit",
            "-qm",
            "demo",
        )
        report = json.loads(_docker("exec", api, "codeqa", "index", "/tmp/repository", "--json"))
        assert report["units_embedded"] == 2 and report["files_skipped"] == 0
        with httpx.Client(base_url=api_url, timeout=180, trust_env=False) as client:
            response = client.post("/v1/search", json={"query": "urlopen timeout", "limit": 1})
            response.raise_for_status()
            assert response.json()["hits"][0]["unit"]["qualname"] == "request_with_retry"
            response = client.post(
                "/v1/ask",
                json={
                    "question": (
                        "Where is the timeout argument passed to urlopen? "
                        "Include a source citation."
                    ),
                    "limit": 1,
                },
            )
            response.raise_for_status()
            answer = response.json()["answer"]
            assert answer["citations"] and all(
                citation["unit_id"] == "network_client.py::request_with_retry"
                for citation in answer["citations"]
            )
            assert "urlopen" in answer["text"]
            assert client.get("/health").json()["status"] == "ready"
        web_port = _free_port()
        _docker(
            "run",
            "-d",
            "--pull=never",
            "--name",
            web,
            "--network",
            "host",
            "-e",
            f"CODEQA_API_URL={api_url}",
            image,
            "streamlit",
            "run",
            "/app/streamlit_app.py",
            "--server.address=127.0.0.1",
            f"--server.port={web_port}",
            "--browser.gatherUsageStats=false",
        )
        assert _wait_http(f"http://127.0.0.1:{web_port}/_stcore/health").text.strip() == "ok"
    finally:
        for name in (web, api):
            subprocess.run(["docker", "rm", "-f", name], capture_output=True, check=False)
        subprocess.run(["docker", "volume", "rm", volume], capture_output=True, check=False)
