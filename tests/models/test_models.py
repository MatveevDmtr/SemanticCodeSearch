import json
from collections.abc import Iterator

import httpx
import pytest

from codeqa.errors import ModelError
from codeqa.models.base import ChatMessage
from codeqa.models.http import OpenAIChatClient, OpenAIEmbeddingClient


def test_embeddings_preserve_response_index_and_api_prefix() -> None:
    def respond(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/embeddings"
        assert request.headers["Authorization"] == "Bearer local-secret"
        assert json.loads(request.content) == {"model": "embed-alias", "input": ["one", "two"]}
        return httpx.Response(
            200,
            json={
                "data": [
                    {"index": 1, "embedding": [0.0, 1.0]},
                    {"index": 0, "embedding": [1.0, 0.0]},
                ]
            },
        )

    with httpx.Client(
        base_url="http://test/v1/",
        headers={"Authorization": "Bearer local-secret"},
        transport=httpx.MockTransport(respond),
    ) as client:
        assert OpenAIEmbeddingClient(client, "embed-alias", 2).embed(["one", "two"]) == (
            (1.0, 0.0),
            (0.0, 1.0),
        )


@pytest.mark.parametrize(
    "data",
    [
        [],
        [{"index": 0, "embedding": [1.0]}],
        [{"index": 0, "embedding": ["1", "2"]}],
        [{"index": 0, "embedding": [True, False]}],
        [{"index": 1, "embedding": [1, 2]}],
        [{"index": 0, "embedding": [0, 0]}],
        [{"index": 0, "embedding": [1, 2]}, {"index": 0, "embedding": [1, 2]}],
    ],
)
def test_malformed_vectors_are_rejected(data: list[dict[str, object]]) -> None:
    with (
        httpx.Client(
            transport=httpx.MockTransport(lambda request: httpx.Response(200, json={"data": data})),
            base_url="http://test/v1/",
        ) as client,
        pytest.raises(ModelError),
    ):
        OpenAIEmbeddingClient(client, "embed", 2).embed(["input"])


@pytest.mark.parametrize("body", [b"not json", b'{"data":[{"index":0,"embedding":[NaN,1]}]}'])
def test_non_json_or_non_finite_vectors_are_rejected(body: bytes) -> None:
    with (
        httpx.Client(
            transport=httpx.MockTransport(lambda request: httpx.Response(200, content=body)),
            base_url="http://test/v1/",
        ) as client,
        pytest.raises(ModelError),
    ):
        OpenAIEmbeddingClient(client, "embed", 2).embed(["input"])


def test_embeddings_empty_batch_and_multiple_batches() -> None:
    batches: list[list[str]] = []

    def respond(request: httpx.Request) -> httpx.Response:
        inputs = json.loads(request.content)["input"]
        batches.append(inputs)
        return httpx.Response(
            200,
            json={
                "data": [
                    {"index": index, "embedding": [1.0, float(index + 1)]}
                    for index, _ in enumerate(inputs)
                ]
            },
        )

    with httpx.Client(transport=httpx.MockTransport(respond), base_url="http://test/v1/") as client:
        embeddings = OpenAIEmbeddingClient(client, "embed", 2, batch_size=2)
        assert embeddings.embed([]) == ()
        assert len(embeddings.embed(["a", "b", "c"])) == 3
    assert batches == [["a", "b"], ["c"]]


@pytest.mark.parametrize("status", [401, 403, 404, 400])
def test_permanent_http_errors_are_safe_and_not_retried(status: int) -> None:
    requests: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(status, text="private-api-key from internal.example")

    with httpx.Client(transport=httpx.MockTransport(respond), base_url="http://test/v1/") as client:
        with pytest.raises(ModelError) as error:
            OpenAIEmbeddingClient(client, "embed", 2).embed(["input"])
        assert "private-api-key" not in str(error.value)
        assert "internal.example" not in str(error.value)
    assert len(requests) == 1


@pytest.mark.parametrize("status", [429, 500, 502, 503, 504])
def test_transient_error_retries_are_bounded(status: int) -> None:
    replies: Iterator[int] = iter([status, status, 200])

    def respond(request: httpx.Request) -> httpx.Response:
        return httpx.Response(next(replies), json={"data": [{"index": 0, "embedding": [1, 2]}]})

    with httpx.Client(transport=httpx.MockTransport(respond), base_url="http://test/v1/") as client:
        embeddings = OpenAIEmbeddingClient(client, "embed", 2, retry_delay=0)
        assert embeddings.embed(["input"]) == ((1.0, 2.0),)


def test_timeout_retries_end_in_safe_model_error() -> None:
    attempts = 0

    def respond(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        raise httpx.ReadTimeout("secret endpoint", request=request)

    with (
        httpx.Client(transport=httpx.MockTransport(respond), base_url="http://test/v1/") as client,
        pytest.raises(ModelError, match="unavailable"),
    ):
        OpenAIEmbeddingClient(client, "embed", 2, retry_delay=0).embed(["input"])
    assert attempts == 3


def test_chat_request_and_content() -> None:
    def respond(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/custom/v1/chat/completions"
        payload = json.loads(request.content)
        assert payload["model"] == "chat-alias"
        assert payload["messages"] == [{"role": "user", "content": "explain timeout"}]
        assert payload["max_tokens"] == 512
        return httpx.Response(200, json={"choices": [{"message": {"content": "Answer"}}]})

    with httpx.Client(
        transport=httpx.MockTransport(respond), base_url="http://test/custom/v1/"
    ) as client:
        assert (
            OpenAIChatClient(client, "chat-alias").complete(
                [ChatMessage("user", "explain timeout")]
            )
            == "Answer"
        )


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"choices": []},
        {"choices": [{"message": {"content": None}}]},
        {"choices": [{"message": {"content": " "}}]},
    ],
)
def test_chat_rejects_invalid_content(payload: dict[str, object]) -> None:
    with (
        httpx.Client(
            transport=httpx.MockTransport(lambda request: httpx.Response(200, json=payload)),
            base_url="http://test/v1/",
        ) as client,
        pytest.raises(ModelError),
    ):
        OpenAIChatClient(client, "chat").complete([ChatMessage("user", "question")])


def test_chat_accepts_provider_options_without_overriding_core_fields() -> None:
    def respond(request: httpx.Request) -> httpx.Response:
        assert json.loads(request.content)["chat_template_kwargs"] == {"enable_thinking": False}
        return httpx.Response(200, json={"choices": [{"message": {"content": "OK"}}]})

    with httpx.Client(base_url="http://test/v1/", transport=httpx.MockTransport(respond)) as client:
        chat = OpenAIChatClient(
            client, "alias", extra_body={"chat_template_kwargs": {"enable_thinking": False}}
        )
        assert chat.complete([ChatMessage("user", "test")]) == "OK"
        chat.extra_body = {"model": "other-model"}
        with pytest.raises(ValueError):
            chat.complete([ChatMessage("user", "test")])
