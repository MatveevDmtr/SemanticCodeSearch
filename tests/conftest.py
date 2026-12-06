"""Shared fixtures; model calls require the explicit --live-models opt-in."""

from collections.abc import Iterator
from pathlib import Path
from unittest.mock import patch

import pytest


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption("--live-models", action="store_true", help="Run real model quality checks")
    parser.addoption("--live-env-file", default=".env", help="Private settings for live checks")


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if config.getoption("--live-models"):
        return
    skip = pytest.mark.skip(reason="Real model checks require --live-models")
    for item in items:
        if item.get_closest_marker("live_model"):
            item.add_marker(skip)


@pytest.fixture(autouse=True)
def isolate_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    import os

    for key in tuple(os.environ):
        if key.startswith("CODEQA_"):
            monkeypatch.delenv(key)


@pytest.fixture(autouse=True)
def forbid_network(request: pytest.FixtureRequest) -> Iterator[None]:
    if request.node.get_closest_marker("live_model") and request.config.getoption("--live-models"):
        yield
        return
    with patch("socket.socket.connect", side_effect=AssertionError("Unexpected network access")):
        yield


@pytest.fixture
def live_env_file(pytestconfig: pytest.Config) -> Path:
    return Path(pytestconfig.getoption("--live-env-file"))


@pytest.fixture
def model_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    values = {
        "CODEQA_EMBEDDING_BASE_URL": "http://127.0.0.1:8081/v1",
        "CODEQA_EMBEDDING_MODEL": "test-embedding",
        "CODEQA_EMBEDDING_API_KEY": "embedding-test-secret",
        "CODEQA_CHAT_BASE_URL": "http://127.0.0.1:8082/v1",
        "CODEQA_CHAT_MODEL": "test-chat",
        "CODEQA_CHAT_API_KEY": "chat-test-secret",
    }
    for key, value in values.items():
        monkeypatch.setenv(key, value)
