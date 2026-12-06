"""HTTP client for the Streamlit application."""

from os import environ
from types import TracebackType
from typing import Self, TypeVar

import httpx
from pydantic import BaseModel, ValidationError

from codeqa.web.schemas import AskResponse, SearchResponse

_Response = TypeVar("_Response", bound=BaseModel)
_DEFAULT_API_URL = "http://127.0.0.1:8000"
_ERROR_MESSAGES = {
    400: "Проверьте параметры запроса.",
    404: "Индекс пока отсутствует. Сначала проиндексируйте репозиторий.",
    409: "Параметры индекса несовместимы или снимок изменился. Проверьте индекс.",
    422: "Проверьте параметры запроса.",
    502: "Модель сейчас недоступна или вернула некорректный ответ.",
    503: "Сервис пока недоступен. Проверьте настройки API.",
    504: "Сервис не ответил вовремя.",
}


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

    def search(self, query: str, *, limit: int = 5) -> SearchResponse:
        return self._post("v1/search", {"query": query, "limit": limit}, SearchResponse)

    def ask(self, question: str, *, limit: int = 5) -> AskResponse:
        return self._post("v1/ask", {"question": question, "limit": limit}, AskResponse)

    def _post(
        self, path: str, data: dict[str, object], response_type: type[_Response]
    ) -> _Response:
        try:
            response = self._client.post(path, json=data)
        except httpx.TimeoutException:
            raise APIError("Сервис не ответил вовремя.") from None
        except httpx.RequestError:
            raise APIError("Подключение к API недоступно. Проверьте, что сервис запущен.") from None

        if not response.is_success:
            raise APIError(
                _ERROR_MESSAGES.get(response.status_code, "Сервис не смог обработать запрос.")
            )
        try:
            return response_type.model_validate_json(response.content)
        except ValidationError:
            raise APIError("API вернул ответ в неожиданном формате.") from None
