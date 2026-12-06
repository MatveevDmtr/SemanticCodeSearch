import json
from collections.abc import Callable
from functools import partial
from pathlib import Path

import httpx
import pytest
from streamlit.testing.v1 import AppTest

_APP = Path(__file__).parents[2] / "src/codeqa/web/streamlit_app.py"
_SNAPSHOT = "test-revision"
_CODE = "def request_timeout():\n    return 15"
_SEARCH_RESPONSE = {
    "snapshot_id": _SNAPSHOT,
    "hits": [
        {
            "unit": {
                "id": "src/network.py::request_timeout",
                "path": "src/network.py",
                "qualname": "request_timeout",
                "kind": "function",
                "start": 17,
                "end": 18,
                "signature": "def request_timeout()",
                "docstring": None,
                "code": _CODE,
            },
            "score": 0.03,
            "sources": ["lexical", "identifier"],
        }
    ],
}
_ANSWER_RESPONSE = {
    "snapshot_id": _SNAPSHOT,
    "answer": {
        "snapshot_id": _SNAPSHOT,
        "text": "Тайм-аут равен 15 секундам [src/network.py:17-18].",
        "citations": [
            {
                "unit_id": "src/network.py::request_timeout",
                "path": "src/network.py",
                "start": 17,
                "end": 18,
                "snapshot_id": _SNAPSHOT,
            }
        ],
    },
}


def _patch_transport(
    monkeypatch: pytest.MonkeyPatch,
    handle: Callable[[httpx.Request], httpx.Response],
) -> None:
    from codeqa.web.client import CodeQAClient

    monkeypatch.setattr(
        "codeqa.web.client.CodeQAClient",
        partial(CodeQAClient, transport=httpx.MockTransport(handle)),
    )


def test_web_enables_submission_without_contacting_api() -> None:
    app = AppTest.from_file(str(_APP)).run()
    assert not app.exception
    assert not app.button[0].disabled
    assert not app.error


def test_web_search_renders_source_range_code_and_snapshot(monkeypatch: pytest.MonkeyPatch) -> None:
    def handle(request: httpx.Request) -> httpx.Response:
        assert request.method == "POST"
        assert request.url == "http://127.0.0.1:8000/v1/search"
        assert json.loads(request.content) == {"query": "request_timeout", "limit": 5}
        return httpx.Response(200, json=_SEARCH_RESPONSE)

    _patch_transport(monkeypatch, handle)
    app = AppTest.from_file(str(_APP)).run()
    app.text_input[0].set_value("  request_timeout  ")
    app.button[0].click().run()

    assert not app.exception
    assert not app.error
    assert any("src/network.py:17-18" in label.value for label in app.text)
    assert any(_SNAPSHOT in caption.value for caption in app.caption)
    assert app.code[0].value == _CODE
    assert app.code[0].proto.language == "python"
    assert app.code[0].proto.show_line_numbers


def test_web_ask_renders_answer_and_citations(monkeypatch: pytest.MonkeyPatch) -> None:
    def handle(request: httpx.Request) -> httpx.Response:
        assert request.method == "POST"
        assert request.url.path == "/v1/ask"
        assert json.loads(request.content) == {"question": "Какой тайм-аут?", "limit": 5}
        return httpx.Response(200, json=_ANSWER_RESPONSE)

    _patch_transport(monkeypatch, handle)
    app = AppTest.from_file(str(_APP)).run()
    app.text_input[0].set_value("Какой тайм-аут?")
    app.selectbox[0].select_index(1)
    app.button[0].click().run()

    assert not app.exception
    assert not app.error
    assert any("15 секундам" in block.value for block in app.text)
    assert any("src/network.py:17-18" in label.value for label in app.text)
    assert any(_SNAPSHOT in caption.value for caption in app.caption)


def test_web_shows_no_matches(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_transport(
        monkeypatch,
        lambda request: httpx.Response(200, json={"hits": [], "snapshot_id": _SNAPSHOT}),
    )
    app = AppTest.from_file(str(_APP)).run()
    app.text_input[0].set_value("missing")
    app.button[0].click().run()

    assert not app.error
    assert app.info
    assert not app.code


def test_web_rejects_blank_submissions_before_sending() -> None:
    app = AppTest.from_file(str(_APP)).run()
    app.text_input[0].set_value("  ")
    app.button[0].click().run()

    assert not app.exception
    assert app.warning


def test_web_reports_missing_index_without_displaying_response_body(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_transport(
        monkeypatch, lambda request: httpx.Response(404, json={"detail": "private-model-payload"})
    )
    app = AppTest.from_file(str(_APP)).run()
    app.text_input[0].set_value("missing")
    app.button[0].click().run()

    assert not app.exception
    assert "индекс" in app.error[0].value.lower()
    assert "private-model-payload" not in app.error[0].value


def test_client_uses_api_url_and_preserves_path_prefix(monkeypatch: pytest.MonkeyPatch) -> None:
    from codeqa.web.client import CodeQAClient

    monkeypatch.setenv("CODEQA_API_URL", "https://user:private-secret@api.example.org/proxy")

    def handle(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/proxy/v1/search"
        assert request.url.host == "api.example.org"
        assert "private-secret" not in str(request.url)
        assert request.headers["Authorization"].startswith("Basic ")
        assert json.loads(request.content) == {"query": "request_timeout", "limit": 12}
        return httpx.Response(200, json=_SEARCH_RESPONSE)

    with CodeQAClient(transport=httpx.MockTransport(handle)) as client:
        assert "private-secret" not in repr(client)
        response = client.search("request_timeout", limit=12)
    assert response.snapshot_id == _SNAPSHOT
    assert response.hits[0].unit.start == 17


@pytest.mark.parametrize(
    ("status", "message"),
    [
        (400, "параметры"),
        (404, "индекс"),
        (409, "несовместим"),
        (422, "параметры"),
        (502, "модель"),
        (503, "сервис"),
    ],
)
def test_client_maps_api_errors_without_leaking_details(status: int, message: str) -> None:
    from codeqa.web.client import APIError, CodeQAClient

    transport = httpx.MockTransport(lambda request: httpx.Response(status, text="private-payload"))

    with (
        CodeQAClient("https://user:private-key@api.example.org", transport=transport) as client,
        pytest.raises(APIError) as error,
    ):
        client.ask("private-request")
    assert message in str(error.value).lower()
    assert "private-" not in str(error.value)


@pytest.mark.parametrize("error_type", [httpx.ConnectError, httpx.ReadTimeout])
def test_client_reports_transport_errors_without_retrying_generation(
    error_type: type[httpx.RequestError],
) -> None:
    from codeqa.web.client import APIError, CodeQAClient

    attempts = 0

    def handle(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        raise error_type("private-transport-error", request=request)

    with (
        CodeQAClient(transport=httpx.MockTransport(handle)) as client,
        pytest.raises(APIError) as error,
    ):
        client.ask("private-question")
    assert attempts == 1
    assert "private-" not in str(error.value)


@pytest.mark.parametrize(
    "url",
    ["file:///private-secret", "http://", "https://user:private-secret@api.example.org:x"],
)
def test_client_rejects_invalid_base_url(url: str) -> None:
    from codeqa.web.client import APIError, CodeQAClient

    with pytest.raises(APIError) as error:
        CodeQAClient(url)
    assert "CODEQA_API_URL" in str(error.value)
    assert "private-secret" not in str(error.value)


def test_client_rejects_success_body_that_does_not_match_schema() -> None:
    from codeqa.web.client import APIError, CodeQAClient

    transport = httpx.MockTransport(
        lambda request: httpx.Response(200, json={"hits": "private-payload"})
    )
    with CodeQAClient(transport=transport) as client, pytest.raises(APIError) as error:
        client.search("private-query")
    assert "private-" not in str(error.value)
