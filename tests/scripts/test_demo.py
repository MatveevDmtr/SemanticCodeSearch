"""The published demo must finish with a grounded answer from the configured API."""

import importlib.util
import io
import json
import subprocess
import sys
from pathlib import Path
from types import ModuleType
from unittest.mock import Mock

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def example() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "demo_network_client", ROOT / "examples/network_client.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(("attempts", "failures"), [(1, 0), (3, 0), (3, 1), (3, 2), (5, 4)])
def test_example_returns_after_success_without_extra_calls(
    example: ModuleType, monkeypatch: pytest.MonkeyPatch, attempts: int, failures: int
) -> None:
    request = Mock(side_effect=[TimeoutError()] * failures + [io.BytesIO(b"ok")])
    monkeypatch.setattr(example, "urlopen", request)

    assert example.request_with_retry("https://example.test", timeout=2, attempts=attempts) == b"ok"
    assert request.call_count == failures + 1
    assert all(
        call.args == ("https://example.test",) and call.kwargs == {"timeout": 2}
        for call in request.call_args_list
    )


@pytest.mark.parametrize("attempts", [1, 3, 5])
def test_example_propagates_the_last_timeout_after_exactly_the_attempt_limit(
    example: ModuleType, monkeypatch: pytest.MonkeyPatch, attempts: int
) -> None:
    last_timeout = TimeoutError("request timed out")
    request = Mock(side_effect=last_timeout)
    monkeypatch.setattr(example, "urlopen", request)

    with pytest.raises(TimeoutError) as raised:
        example.request_with_retry("https://example.test", attempts=attempts)

    assert raised.value is last_timeout
    assert request.call_count == attempts


@pytest.mark.parametrize("attempts", [0, -1])
def test_example_rejects_invalid_limits_without_making_a_request(
    example: ModuleType, monkeypatch: pytest.MonkeyPatch, attempts: int
) -> None:
    request = Mock()
    monkeypatch.setattr(example, "urlopen", request)

    with pytest.raises(ValueError, match="positive"):
        example.request_with_retry("https://example.test", attempts=attempts)

    assert request.call_count == 0


@pytest.mark.live_model
@pytest.mark.slow
@pytest.mark.integration
@pytest.mark.parametrize("run", range(1, 4))
def test_live_demo_returns_a_cited_timeout_answer(live_env_file: Path, run: int) -> None:
    result = subprocess.run(
        [sys.executable, "scripts/demo.py", "--env-file", str(live_env_file.resolve()), "--json"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )

    assert result.returncode == 0, f"Demo run {run} failed:\n{result.stderr}"
    output = json.loads(result.stdout)
    answer = output["answer"]
    assert output["search"]["hits"]
    assert answer["snapshot_id"] == output["search"]["snapshot_id"]
    assert "urlopen" in answer["text"] and "timeout" in answer["text"].casefold()
    assert "format_status" not in answer["text"]
    assert answer["citations"] and all(
        citation["unit_id"] == "network_client.py::request_with_retry"
        for citation in answer["citations"]
    )
