"""Shared infrastructure fixtures; tests never contact a model server."""

from collections.abc import Iterator
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from codeqa.web.api import create_app


@pytest.fixture(autouse=True)
def isolate_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    import os

    for key in tuple(os.environ):
        if key.startswith("CODEQA_"):
            monkeypatch.delenv(key)


@pytest.fixture(autouse=True)
def forbid_network() -> Iterator[None]:
    with patch("socket.socket.connect", side_effect=AssertionError("Unexpected network access")):
        yield


@pytest.fixture
def client() -> Iterator[TestClient]:
    with TestClient(create_app()) as test_client:
        yield test_client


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
