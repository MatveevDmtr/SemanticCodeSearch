from pathlib import Path

import pytest
from fastapi.testclient import TestClient


def test_health_reports_missing_configuration_without_models(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "unconfigured"


@pytest.mark.parametrize(
    ("endpoint", "body"),
    [
        ("/v1/search", {"query": "request timeout", "limit": 5}),
        ("/v1/ask", {"question": "Where is retry handled?", "limit": 5}),
    ],
)
def test_unconfigured_routes_return_503(
    client: TestClient, endpoint: str, body: dict[str, object]
) -> None:
    response = client.post(endpoint, json=body)
    assert response.status_code == 503
    assert response.json()["detail"]["code"] == "unconfigured"


@pytest.mark.parametrize("body", [{"query": ""}, {"query": "   "}, {"query": "retry", "limit": 0}])
def test_invalid_search_request_returns_422(client: TestClient, body: dict[str, object]) -> None:
    assert client.post("/v1/search", json=body).status_code == 422


def test_api_documents_planned_responses(client: TestClient) -> None:
    schema = client.get("/openapi.json").json()
    responses = schema["paths"]["/v1/search"]["post"]["responses"]
    assert "200" in responses
    assert "503" in responses


def test_invalid_json_settings_does_not_crash_api_startup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from codeqa.web.api import create_app

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CODEQA_CHAT_EXTRA_BODY", "{bad-json")
    with TestClient(create_app()) as client:
        assert client.get("/health").json()["status"] == "unconfigured"


@pytest.mark.parametrize("value", [True, 1.5, "5"])
def test_search_limit_requires_a_json_integer(client: TestClient, value: object) -> None:
    assert client.post("/v1/search", json={"query": "retry", "limit": value}).status_code == 422
