"""HTTP error codes give actionable messages without exposing backend text."""

import httpx
import pytest

from codeqa.web.client import APIError, CodeQAClient


@pytest.mark.parametrize(
    ("code", "phrase"),
    [
        ("repository_not_git", "не является Git-репозиторием"),
        ("repository_unavailable", "не существует или недоступна"),
        ("repository_outside_root", "CODEQA_REPOSITORY_ROOT"),
        ("git_revision_unavailable", "коммит"),
        ("invalid_repository", "Git"),
        ("index_busy", "индексация"),
        ("index_incompatible", "переиндексируйте"),
        ("unconfigured", "профиль"),
    ],
)
def test_error_codes_are_translated_to_safe_actions(code: str, phrase: str) -> None:
    transport = httpx.MockTransport(
        lambda request: httpx.Response(
            400, json={"detail": {"code": code, "message": "private-backend-payload"}}
        )
    )
    with CodeQAClient(transport=transport) as client, pytest.raises(APIError) as error:
        client.index("/repos/project")
    assert phrase.casefold() in str(error.value).casefold()
    assert "private-backend-payload" not in str(error.value)


@pytest.mark.parametrize(
    ("field", "phrase"),
    [("repository", "путь"), ("profile", "модель"), ("query", "запрос"), ("limit", "1 до 50")],
)
def test_validation_errors_name_the_affected_input(field: str, phrase: str) -> None:
    transport = httpx.MockTransport(
        lambda request: httpx.Response(
            422,
            json={"detail": [{"loc": ["body", field], "msg": "private-msg", "input": "secret"}]},
        )
    )
    with CodeQAClient(transport=transport) as client, pytest.raises(APIError) as error:
        client.search("query")
    assert phrase in str(error.value).lower()
    assert "private" not in str(error.value) and "secret" not in str(error.value)


@pytest.mark.parametrize("payload", [{}, [], {"detail": ["unexpected"]}, {"detail": None}])
def test_malformed_error_bodies_have_a_safe_fallback(payload: object) -> None:
    transport = httpx.MockTransport(lambda request: httpx.Response(400, json=payload))
    with CodeQAClient(transport=transport) as client, pytest.raises(APIError) as error:
        client.index("/repos/project")
    assert "Проверьте параметры запроса" not in str(error.value)
