"""HTTP client for the Streamlit application."""

from os import environ
from types import TracebackType
from typing import Self, TypeVar

import httpx
from pydantic import BaseModel, ValidationError

from codeqa.web.error_messages import error_message
from codeqa.web.schemas import (
    AskResponse,
    IndexResponse,
    ModelProfileId,
    ProfilesResponse,
    RepositoryPickerResponse,
    SearchResponse,
)

_Response = TypeVar("_Response", bound=BaseModel)
_DEFAULT_API_URL = "http://127.0.0.1:8000"


class APIError(Exception):
    """A localized error safe to display in the UI."""


def _api_url(base_url: str | None) -> httpx.URL:
    value = environ.get("CODEQA_API_URL", _DEFAULT_API_URL) if base_url is None else base_url
    message = "Укажите базовый адрес API (http:// или https://) через CODEQA_API_URL."
    try:
        url = httpx.URL(value)
    except httpx.InvalidURL:
        raise APIError(message) from None
    if url.scheme not in {"http", "https"} or not url.host or url.query or url.fragment:
        raise APIError(message)
    return url


class CodeQAClient:
    def __init__(
        self,
        base_url: str | None = None,
        *,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        url = _api_url(base_url)
        # Pass credentials separately so HTTPX's request URL logs omit userinfo.
        auth = (url.username, url.password) if url.userinfo else None
        self._client = httpx.Client(
            base_url=url.copy_with(username=None, password=None),
            auth=auth,
            timeout=httpx.Timeout(300.0, connect=5.0),
            transport=transport,
        )

    def __enter__(self) -> Self:
        self._client.__enter__()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self._client.__exit__(exc_type, value, traceback)

    def profiles(self) -> ProfilesResponse:
        return self._request("GET", "v1/profiles", None, ProfilesResponse)

    def pick_repository(self) -> RepositoryPickerResponse:
        return self._request(
            "POST",
            "v1/repository-picker",
            None,
            RepositoryPickerResponse,
            timeout=httpx.Timeout(None, connect=5),
        )

    def index(self, repository: str, *, profile: ModelProfileId = "local") -> IndexResponse:
        return self._request(
            "POST",
            "v1/index",
            {"repository": repository, "profile": profile},
            IndexResponse,
            timeout=httpx.Timeout(None, connect=5),
        )

    def search(
        self,
        query: str,
        *,
        limit: int = 5,
        repository: str | None = None,
        profile: ModelProfileId | None = None,
    ) -> SearchResponse:
        return self._request(
            "POST",
            "v1/search",
            {
                "query": query,
                "limit": limit,
                **_selection(repository, profile),
            },
            SearchResponse,
        )

    def ask(
        self,
        question: str,
        *,
        limit: int = 5,
        repository: str | None = None,
        profile: ModelProfileId | None = None,
    ) -> AskResponse:
        return self._request(
            "POST",
            "v1/ask",
            {
                "question": question,
                "limit": limit,
                **_selection(repository, profile),
            },
            AskResponse,
        )

    def _request(
        self,
        method: str,
        path: str,
        data: dict[str, object] | None,
        response_type: type[_Response],
        *,
        timeout: httpx.Timeout | None = None,
    ) -> _Response:
        try:
            response = self._client.request(
                method, path, json=data, timeout=timeout or self._client.timeout
            )
        except httpx.TimeoutException:
            raise APIError("Сервис не ответил вовремя.") from None
        except httpx.RequestError:
            raise APIError("Подключение к API недоступно. Проверьте, что сервис запущен.") from None

        if not response.is_success:
            raise APIError(error_message(response))
        try:
            return response_type.model_validate_json(response.content)
        except ValidationError:
            raise APIError("API вернул ответ в неожиданном формате.") from None


def _selection(repository: str | None, profile: ModelProfileId | None) -> dict[str, object]:
    return {
        key: value
        for key, value in {"repository": repository, "profile": profile}.items()
        if value is not None
    }
