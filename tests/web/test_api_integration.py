import json
import re
from collections.abc import Iterator, Sequence
from pathlib import Path
from unittest.mock import Mock

import httpx
import pytest
from fastapi.testclient import TestClient

from codeqa.application import Application, open_application
from codeqa.config import Settings
from codeqa.models.base import ChatMessage
from codeqa.parse.python import PythonParser
from codeqa.web.api import create_app
from tests.answer.fixtures import approved_evidence


@pytest.fixture
def runtime(tmp_path: Path) -> Iterator[Application]:
    def respond(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        if request.url.path.endswith("embeddings"):
            return httpx.Response(
                200,
                json={
                    "data": [
                        {"index": i, "embedding": [1.0, float(len(text))]}
                        for i, text in enumerate(payload["input"])
                    ]
                },
            )
        labels = re.findall(r"\[[^\[\]\n]+:\d+-\d+\]", payload["messages"][-1]["content"])
        decision = approved_evidence(
            payload["messages"][0]["content"], payload["messages"][1]["content"]
        )
        return httpx.Response(
            200,
            json={
                "choices": [
                    {"message": {"content": decision or f"Timeout is handled here {labels[0]}"}}
                ]
            },
        )

    settings = Settings(
        _env_file=None,
        embedding_base_url="http://test/v1",
        embedding_model="embed",
        chat_base_url="http://test/v1",
        chat_model="chat",
        embedding_dimensions=2,
        index_dir=tmp_path / "index",
    )
    with open_application(settings, transport=httpx.MockTransport(respond)) as application:
        yield application


def test_unindexed_routes_and_health(runtime: Application) -> None:
    with TestClient(create_app(application=runtime)) as client:
        assert client.get("/health").json()["status"] == "unindexed"
        response = client.post("/v1/search", json={"query": "timeout"})
        assert response.status_code == 404
        assert response.json()["detail"]["code"] == "index_not_found"


def test_search_and_ask_use_published_source_snapshot(runtime: Application) -> None:
    units = PythonParser().parse("client.py", "def retry_timeout():\n    return 'handled'\n")
    report = runtime.indexer.index_units(units, snapshot_id="integration")
    with TestClient(create_app(application=runtime)) as client:
        assert client.get("/health").json()["status"] == "ready"
        result = client.post("/v1/search", json={"query": "retry_timeout", "limit": 1})
        assert result.status_code == 200
        assert result.json()["hits"][0]["unit"]["path"] == "client.py"
        assert result.json()["snapshot_id"] == report.snapshot_id
        answer = client.post("/v1/ask", json={"question": "retry_timeout"})
        assert answer.status_code == 200
        assert answer.json()["answer"]["citations"][0]["start"] == 1
        assert answer.json()["snapshot_id"] == report.snapshot_id
        source = answer.json()["sources"][0]
        assert source["code"] == "def retry_timeout():\n    return 'handled'"
        assert source["start"] == 1 and source["end"] == 2
        assert source["citation"]["snapshot_id"] == report.snapshot_id
    assert not runtime.embedding_http.is_closed


def test_source_preview_remains_pinned_when_index_changes_during_generation(
    runtime: Application,
) -> None:
    original = PythonParser().parse("client.py", "def timeout():\n    return 'old'\n")
    replacement = PythonParser().parse("client.py", "def timeout():\n    return 'new'\n")
    report = runtime.indexer.index_units(original, snapshot_id="before")

    def generate(messages: Sequence[ChatMessage]) -> str:
        if decision := approved_evidence(messages[0].content, messages[1].content):
            return decision
        runtime.indexer.index_units(replacement, snapshot_id="after")
        return "See [client.py:2-2]."

    runtime.answers.chat = Mock(complete=Mock(side_effect=generate))
    with TestClient(create_app(application=runtime)) as client:
        response = client.post("/v1/ask", json={"question": "timeout"})
    assert response.status_code == 200
    source = response.json()["sources"][0]
    assert "return 'old'" in source["code"] and "return 'new'" not in source["code"]
    assert source["citation"]["snapshot_id"] == report.snapshot_id
    assert response.json()["snapshot_id"] == report.snapshot_id


def test_unrelated_question_returns_refusal_while_search_still_returns_candidates(
    runtime: Application,
) -> None:
    units = PythonParser().parse("client.py", "def retry_timeout():\n    return 5\n")
    runtime.indexer.index_units(units, snapshot_id="integration")
    chat = Mock(complete=Mock(return_value='{"answerable":false,"sources":[]}'))
    runtime.answers.chat = chat
    with TestClient(create_app(application=runtime)) as client:
        search = client.post("/v1/search", json={"query": "apple pie recipe"})
        assert search.status_code == 200 and search.json()["hits"]
        answer = client.post("/v1/ask", json={"question": "apple pie recipe"})
    assert answer.status_code == 200
    data = answer.json()
    assert data["answer"]["text"] == (
        "В проиндексированном репозитории не найдено данных для ответа на этот вопрос"
    )
    assert data["answer"]["citations"] == [] and data["sources"] == []
    assert chat.complete.call_count == 1


def test_model_failure_does_not_leak_http_payload(runtime: Application) -> None:
    units = PythonParser().parse("client.py", "def retry_timeout():\n    pass\n")
    runtime.indexer.index_units(units, snapshot_id="integration")
    runtime.embedding_http.close()
    with TestClient(create_app(application=runtime)) as client:
        response = client.post("/v1/search", json={"query": "timeout"})
    assert response.status_code == 502
    assert "http://" not in response.text


@pytest.mark.parametrize(
    ("model", "revision", "dimensions"),
    [("other", "unversioned", 2), ("embed", "other", 2), ("embed", "unversioned", 3)],
)
def test_health_detects_incompatible_embeddings_without_calling_the_model(
    runtime: Application, model: str, revision: str, dimensions: int
) -> None:
    units = PythonParser().parse("client.py", "def retry_timeout(): pass\n")
    runtime.indexer.index_units(units, snapshot_id="integration")
    runtime.searcher.embedding_model = model
    runtime.searcher.embedding_revision = revision
    runtime.searcher.embedding_dimensions = dimensions
    runtime.embedding_http.close()

    with TestClient(create_app(application=runtime)) as client:
        assert client.get("/health").json()["status"] == "incompatible"
        assert client.post("/v1/search", json={"query": "timeout"}).status_code == 409
