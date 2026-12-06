import pytest
from fastapi.testclient import TestClient


def test_health_reports_scaffold_without_dependencies(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "scaffold"


@pytest.mark.parametrize(
    ("endpoint", "body"),
    [
        ("/v1/search", {"query": "request timeout", "limit": 5}),
        ("/v1/ask", {"question": "Where is retry handled?", "limit": 5}),
    ],
)
def test_unimplemented_routes_return_501(
    client: TestClient, endpoint: str, body: dict[str, object]
) -> None:
    response = client.post(endpoint, json=body)
    assert response.status_code == 501
    assert response.json()["detail"]["code"] == "not_implemented"


@pytest.mark.parametrize("body", [{"query": ""}, {"query": "   "}, {"query": "retry", "limit": 0}])
def test_invalid_search_request_returns_422(client: TestClient, body: dict[str, object]) -> None:
    assert client.post("/v1/search", json=body).status_code == 422


def test_api_documents_planned_responses(client: TestClient) -> None:
    schema = client.get("/openapi.json").json()
    responses = schema["paths"]["/v1/search"]["post"]["responses"]
    assert "200" in responses
    assert "501" in responses
