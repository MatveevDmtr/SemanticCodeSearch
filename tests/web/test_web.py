import json
from collections.abc import Callable
from copy import deepcopy
from functools import partial
from pathlib import Path
from typing import Any

import httpx
import pytest
from streamlit.testing.v1 import AppTest
from streamlit.testing.v1.element_tree import PageLink

_APP = Path(__file__).parents[2] / "src/codeqa/web/streamlit_app.py"
_SNAPSHOT = "test-revision"
_CODE = "def request_timeout():\n    return 15"
_NUMBERED_CODE = "17 │ def request_timeout():\n18 │     return 15"
_PROFILES = {
    "profiles": [
        {"id": "local", "label": "Qwen2.5 — локально", "configured": True},
        {"id": "remote", "label": "Qwen-27B — удалённо", "configured": True},
    ]
}
_SEARCH_RESPONSE: dict[str, Any] = {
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
_ANSWER_RESPONSE: dict[str, Any] = {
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
_ANSWER_RESPONSE["sources"] = [
    {"citation": _ANSWER_RESPONSE["answer"]["citations"][0], "start": 17, "end": 18, "code": _CODE}
]


def _patch_transport(
    monkeypatch: pytest.MonkeyPatch,
    handle: Callable[[httpx.Request], httpx.Response],
) -> None:
    from codeqa.web.client import CodeQAClient

    def respond(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/profiles":
            return httpx.Response(200, json=_PROFILES)
        return handle(request)

    monkeypatch.setattr(
        "codeqa.web.client.CodeQAClient",
        partial(CodeQAClient, transport=httpx.MockTransport(respond)),
    )


@pytest.fixture(autouse=True)
def mock_ui_api(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_transport(monkeypatch, lambda request: httpx.Response(500))


def _submit(app: AppTest) -> AppTest:
    return next(button for button in app.button if button.label == "Найти").click().run()


def test_web_loads_profiles_and_enables_question() -> None:
    app = AppTest.from_file(str(_APP)).run()
    assert not app.exception
    assert not next(button for button in app.button if button.label == "Найти").disabled
    assert not app.error
    assert any(
        isinstance(link, PageLink) and link.label == "Справка и примеры"
        for link in app.get("page_link")
    )


def test_web_initially_selects_the_api_default_model(monkeypatch: pytest.MonkeyPatch) -> None:
    profiles = {**_PROFILES, "default_profile": "remote"}
    monkeypatch.setattr("tests.web.test_web._PROFILES", profiles)
    app = AppTest.from_file(str(_APP)).run()
    assert not app.exception
    assert app.selectbox(key="model_profile").value == "remote"
    app.selectbox(key="model_profile").select("local").run()
    assert app.selectbox(key="model_profile").value == "local"


def test_mode_explanation_is_available_before_submitting() -> None:
    app = AppTest.from_file(str(_APP)).run()
    assert "Поиск по коду" in app.selectbox(key="mode").proto.help
    assert "Ответ со ссылками" in app.selectbox(key="mode").proto.help
    assert any("retry on timeout" in item.value for item in app.caption)
    app.selectbox(key="mode").select("Ответ со ссылками").run()
    assert not app.exception
    assert any("Задайте вопрос" in item.value for item in app.caption)


@pytest.mark.parametrize("selected", ["/repos/project", None])
def test_system_folder_picker_sets_path_or_preserves_it_on_cancel(
    monkeypatch: pytest.MonkeyPatch, selected: str | None
) -> None:
    def handle(request: httpx.Request) -> httpx.Response:
        assert request.method == "POST"
        assert request.url.path == "/v1/repository-picker"
        return httpx.Response(200, json={"path": selected})

    _patch_transport(monkeypatch, handle)
    app = AppTest.from_file(str(_APP)).run()
    app.text_input(key="repository").set_value("/repos/previous").run()
    app.button(key="browse_repository").click().run()
    assert not app.exception
    assert app.text_input(key="repository").value == (selected or "/repos/previous")


def test_web_search_renders_source_range_code_and_snapshot(monkeypatch: pytest.MonkeyPatch) -> None:
    def handle(request: httpx.Request) -> httpx.Response:
        assert request.method == "POST"
        assert request.url == "http://127.0.0.1:8000/v1/search"
        assert json.loads(request.content) == {
            "query": "request_timeout",
            "limit": 5,
            "profile": "local",
        }
        return httpx.Response(200, json=_SEARCH_RESPONSE)

    _patch_transport(monkeypatch, handle)
    app = AppTest.from_file(str(_APP)).run()
    app.text_input(key="query").set_value("  request_timeout  ")
    _submit(app)

    assert not app.exception
    assert not app.error
    assert any("src/network.py:17-18" in label.value for label in app.text)
    assert any(_SNAPSHOT in caption.value for caption in app.caption)
    assert app.code[0].value == _NUMBERED_CODE
    assert app.code[0].proto.language == "python"
    assert not app.code[0].proto.show_line_numbers


@pytest.mark.parametrize("path", ["README.md", "docs/GUIDE.MD"])
@pytest.mark.parametrize("include_source", [True, False])
def test_markdown_results_are_in_a_closed_documentation_expander(
    monkeypatch: pytest.MonkeyPatch, path: str, include_source: bool
) -> None:
    document = deepcopy(_SEARCH_RESPONSE["hits"][0])
    document["unit"].update(
        id=f"{path}::Timeout",
        path=path,
        kind="document",
        qualname="Timeout",
        code="# Timeout\nAn overview of timeouts.",
    )
    hits = [document, *_SEARCH_RESPONSE["hits"]] if include_source else [document]
    _patch_transport(
        monkeypatch,
        lambda request: httpx.Response(200, json={**_SEARCH_RESPONSE, "hits": hits}),
    )
    app = AppTest.from_file(str(_APP)).run()
    app.text_input(key="query").set_value("timeout")
    _submit(app)
    assert not app.exception
    assert len(app.expander) == 1
    documents = app.expander[0]
    assert "Документация" in documents.label
    assert documents.proto.expanded is False
    assert len(documents.code) == 1 and documents.code[0].proto.language == "markdown"
    assert documents.code[0].value.startswith("17 │ # Timeout")
    if include_source:
        assert app.code[0].value == _NUMBERED_CODE
    else:
        assert any("исходников" in info.value for info in app.info)


def test_answer_markdown_citations_are_grouped_separately(monkeypatch: pytest.MonkeyPatch) -> None:
    payload = deepcopy(_ANSWER_RESPONSE)
    payload["answer"]["citations"].append(
        {
            "unit_id": "README.md::Timeout",
            "path": "README.md",
            "start": 1,
            "end": 2,
            "snapshot_id": _SNAPSHOT,
        }
    )
    payload["sources"].append(
        {
            "citation": payload["answer"]["citations"][-1],
            "start": 1,
            "end": 2,
            "code": "# Timeout\nDocumentation.",
        }
    )
    _patch_transport(monkeypatch, lambda request: httpx.Response(200, json=payload))
    app = AppTest.from_file(str(_APP)).run()
    app.selectbox(key="mode").select("Ответ со ссылками")
    app.text_input(key="query").set_value("timeout")
    _submit(app)
    assert not app.exception
    documentation = next(item for item in app.expander if "Документация" in item.label)
    assert not documentation.proto.expanded
    assert documentation.expander[0].label == "README.md:1-2"
    assert documentation.expander[0].code[0].proto.language == "markdown"


def test_web_ask_renders_answer_and_citations(monkeypatch: pytest.MonkeyPatch) -> None:
    def handle(request: httpx.Request) -> httpx.Response:
        assert request.method == "POST"
        assert request.url.path == "/v1/ask"
        assert json.loads(request.content) == {
            "question": "Какой тайм-аут?",
            "limit": 5,
            "profile": "local",
        }
        return httpx.Response(200, json=_ANSWER_RESPONSE)

    _patch_transport(monkeypatch, handle)
    app = AppTest.from_file(str(_APP)).run()
    app.text_input(key="query").set_value("Какой тайм-аут?")
    app.selectbox(key="mode").select_index(1)
    _submit(app)

    assert not app.exception
    assert not app.error
    assert any("15 секундам" in block.value for block in app.markdown)
    source = next(item for item in app.expander if item.label == "src/network.py:17-18")
    assert not source.proto.expanded and source.code[0].value == _NUMBERED_CODE
    assert any("17" in caption.value and "18" in caption.value for caption in source.caption)
    assert any(_SNAPSHOT in caption.value for caption in app.caption)


def test_old_answer_service_labels_are_hidden_when_rendering(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload = deepcopy(_ANSWER_RESPONSE)
    payload["answer"]["text"] = (
        "Тайм-аут равен 15 секундам. Supporting source label: [src/network.py:17-18]."
    )
    _patch_transport(monkeypatch, lambda request: httpx.Response(200, json=payload))
    app = AppTest.from_file(str(_APP)).run()
    app.selectbox(key="mode").select("Ответ со ссылками")
    app.text_input(key="query").set_value("timeout")
    _submit(app)
    assert not app.exception
    text = "\n".join(item.value for item in app.markdown)
    assert "Тайм-аут равен 15 секундам." in text and "Supporting source label" not in text
    assert any(item.label == "src/network.py:17-18" for item in app.expander)


@pytest.mark.parametrize("mode", ["Поиск по коду", "Ответ со ссылками"])
def test_code_uses_original_line_numbers_and_context_start(
    monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    code = "\n".join(f"value = {number}" for number in range(429, 440))
    if mode == "Поиск по коду":
        payload = deepcopy(_SEARCH_RESPONSE)
        payload["hits"][0]["unit"].update(start=429, end=439, code=code)
    else:
        payload = deepcopy(_ANSWER_RESPONSE)
        citation = payload["answer"]["citations"][0]
        citation.update(start=434, end=434)
        payload["sources"][0].update(citation=citation, start=429, end=439, code=code)
    _patch_transport(monkeypatch, lambda request: httpx.Response(200, json=payload))
    app = AppTest.from_file(str(_APP)).run()
    app.selectbox(key="mode").select(mode)
    app.text_input(key="query").set_value("timeout")
    _submit(app)
    assert not app.exception
    lines = app.code[0].value.splitlines()
    assert lines[0] == "429 │ value = 429"
    assert lines[-1] == "439 │ value = 439"
    assert len(lines) == 11
    assert not app.code[0].proto.show_line_numbers


def test_web_shows_no_matches(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_transport(
        monkeypatch,
        lambda request: httpx.Response(200, json={"hits": [], "snapshot_id": _SNAPSHOT}),
    )
    app = AppTest.from_file(str(_APP)).run()
    app.text_input(key="query").set_value("missing")
    _submit(app)

    assert not app.error
    assert app.info
    assert not app.code


def test_web_rejects_blank_submissions_before_sending() -> None:
    app = AppTest.from_file(str(_APP)).run()
    app.text_input(key="query").set_value("  ")
    _submit(app)

    assert not app.exception
    assert app.warning


def test_web_reports_missing_index_without_displaying_response_body(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_transport(
        monkeypatch, lambda request: httpx.Response(404, json={"detail": "private-model-payload"})
    )
    app = AppTest.from_file(str(_APP)).run()
    app.text_input(key="query").set_value("missing")
    _submit(app)

    assert not app.exception
    assert "индекс" in app.error[0].value.lower()
    assert "private-model-payload" not in app.error[0].value


def test_web_passes_selected_model_and_repository_and_clears_old_results(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def handle(request: httpx.Request) -> httpx.Response:
        assert json.loads(request.content) == {
            "query": "request_timeout",
            "limit": 5,
            "repository": "../example",
            "profile": "remote",
        }
        return httpx.Response(200, json=_SEARCH_RESPONSE)

    _patch_transport(monkeypatch, handle)
    app = AppTest.from_file(str(_APP)).run()
    app.selectbox(key="model_profile").select("remote")
    app.text_input(key="repository").set_value("../example").run()
    app.text_input(key="query").set_value("request_timeout")
    _submit(app)
    assert not app.exception and app.code

    app.selectbox(key="model_profile").select("local").run()
    assert not app.exception and not app.code


def test_web_can_index_the_selected_repository(monkeypatch: pytest.MonkeyPatch) -> None:
    def handle(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/index"
        assert json.loads(request.content) == {"repository": "../example", "profile": "local"}
        return httpx.Response(
            200,
            json={
                "report": {
                    "snapshot_id": "test",
                    "files_processed": 2,
                    "units_embedded": 3,
                    "units_reused": 0,
                    "files_skipped": 0,
                    "elapsed_seconds": 0.1,
                }
            },
        )

    _patch_transport(monkeypatch, handle)
    app = AppTest.from_file(str(_APP)).run()
    app.text_input(key="repository").set_value("../example").run()
    app.button(key="index_repository").click().run()
    assert not app.exception and app.success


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
        (400, "путь"),
        (404, "индекс"),
        (409, "несовместим"),
        (422, "формат"),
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


def test_client_explains_repository_root_restriction() -> None:
    from codeqa.web.client import APIError, CodeQAClient

    transport = httpx.MockTransport(
        lambda request: httpx.Response(
            400,
            json={"detail": {"code": "repository_outside_root", "message": "private-path"}},
        )
    )
    with CodeQAClient(transport=transport) as client, pytest.raises(APIError) as error:
        client.pick_repository()
    assert "CODEQA_REPOSITORY_ROOT" in str(error.value)
    assert "private-path" not in str(error.value)


def test_client_rejects_success_body_that_does_not_match_schema() -> None:
    from codeqa.web.client import APIError, CodeQAClient

    transport = httpx.MockTransport(
        lambda request: httpx.Response(200, json={"hits": "private-payload"})
    )
    with CodeQAClient(transport=transport) as client, pytest.raises(APIError) as error:
        client.search("private-query")
    assert "private-" not in str(error.value)
