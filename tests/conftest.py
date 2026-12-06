"""Shared fixtures; model calls require the explicit --live-models opt-in."""

import os
from collections.abc import Iterator
from pathlib import Path
from unittest.mock import patch

import pytest
from pydantic import ValidationError
from pydantic_settings import SettingsError

from codeqa.config import Settings
from tests.model_policy import validate_compact_profile


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption("--live-models", action="store_true", help="Run real model quality checks")
    parser.addoption("--live-env-file", default=".env", help="Compact local model profile")
    parser.addoption("--docker-image", default="semantic-code-search:cpu", help="Built CPU image")


def pytest_configure(config: pytest.Config) -> None:
    if config.getoption("--live-models") and (
        os.environ.get("CI") or os.environ.get("GITHUB_ACTIONS")
    ):
        raise pytest.UsageError("Real model calls are disabled in CI; use mocked responses")


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    skip = pytest.mark.skip(reason="Real model checks require --live-models")
    for item in items:
        if item.get_closest_marker("live_model"):
            if not all(item.get_closest_marker(mark) for mark in ("slow", "integration")):
                raise pytest.UsageError("Real model tests must be marked slow and integration")
            if not config.getoption("--live-models"):
                item.add_marker(skip)


@pytest.fixture(autouse=True)
def isolate_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in tuple(os.environ):
        if key.startswith("CODEQA_"):
            monkeypatch.delenv(key)


@pytest.fixture(autouse=True)
def forbid_network(request: pytest.FixtureRequest, isolate_environment: None) -> Iterator[None]:
    if request.node.get_closest_marker("live_model") and request.config.getoption("--live-models"):
        request.getfixturevalue("live_settings")
        yield
        return
    with patch("socket.socket.connect", side_effect=AssertionError("Unexpected network access")):
        yield


@pytest.fixture
def live_env_file(pytestconfig: pytest.Config) -> Path:
    return Path(pytestconfig.getoption("--live-env-file"))


@pytest.fixture
def live_settings(live_env_file: Path) -> Settings:
    if not live_env_file.is_file():
        pytest.fail("Create the private compact local model profile before enabling live tests")
    try:
        settings = Settings(_env_file=live_env_file)
        validate_compact_profile(settings)
    except (ValidationError, SettingsError):
        pytest.fail("Invalid local model profile", pytrace=False)
    except ValueError as error:
        pytest.fail(str(error), pytrace=False)
    return settings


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
