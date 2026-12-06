"""Validated OpenAI HTTP adapters with bounded retries and safe error messages."""

import math
import struct
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from typing import Annotated

import httpx
from pydantic import BaseModel, Field, StrictInt, ValidationError

from codeqa.errors import ModelError
from codeqa.models.base import ChatMessage
from codeqa.models.budget import truncate_for_tokens

Number = Annotated[float, Field(strict=True, allow_inf_nan=False)]


class _EmbeddingData(BaseModel):
    index: StrictInt
    embedding: list[Number]


class _Embeddings(BaseModel):
    data: list[_EmbeddingData]


class _Message(BaseModel):
    content: str = Field(strict=True, min_length=1)


class _Choice(BaseModel):
    message: _Message


class _Completion(BaseModel):
    choices: list[_Choice] = Field(min_length=1)


def _post(
    client: httpx.Client, path: str, payload: dict[str, object], attempts: int, delay: float
) -> httpx.Response:
    if attempts < 1 or delay < 0:
        raise ValueError("Retry attempts must be positive and delay nonnegative")
    for attempt in range(attempts):
        try:
            response = client.post(path, json=payload)
        except httpx.TransportError:
            pass
        except RuntimeError:
            raise ModelError("Model HTTP client is unavailable") from None
        else:
            if 200 <= response.status_code < 300:
                return response
            if response.status_code not in {408, 429, 500, 502, 503, 504}:
                raise ModelError(f"Model API rejected the request (HTTP {response.status_code})")
        if attempt + 1 < attempts:
            time.sleep(min(delay * 2**attempt, 5.0))
    raise ModelError("Model API is unavailable after bounded retries")


@dataclass(slots=True)
class OpenAIEmbeddingClient:
    """The caller owns the HTTP client's base URL, authentication, timeout and lifetime."""

    client: httpx.Client
    model: str
    dimensions: int
    batch_size: int = 32
    max_tokens: int = 512
    retry_attempts: int = 3
    retry_delay: float = 0.25

    def embed(self, texts: Sequence[str]) -> tuple[tuple[float, ...], ...]:
        if self.dimensions < 1 or self.batch_size < 1 or not self.model.strip():
            raise ValueError("A model, positive dimensions and batch size are required")
        if isinstance(texts, str) or any(not text.strip() for text in texts):
            raise ValueError("Embedding inputs must be nonempty text items")
        vectors: list[tuple[float, ...]] = []
        for start in range(0, len(texts), self.batch_size):
            inputs = [
                truncate_for_tokens(text, self.max_tokens)
                for text in texts[start : start + self.batch_size]
            ]
            response = _post(
                self.client,
                "embeddings",
                {"model": self.model, "input": inputs},
                self.retry_attempts,
                self.retry_delay,
            )
            try:
                records = _Embeddings.model_validate_json(response.content).data
            except ValidationError:
                raise ModelError("Model API returned invalid embedding data") from None
            if sorted(record.index for record in records) != list(range(len(inputs))):
                raise ModelError("Model API returned invalid embedding indices")
            for record in sorted(records, key=lambda record: record.index):
                vector = tuple(record.embedding)
                if len(vector) != self.dimensions or not any(vector):
                    raise ModelError(
                        "Model API returned an invalid embedding dimension or zero vector"
                    )
                if not math.isfinite(sum(value * value for value in vector)):
                    raise ModelError("Model API returned an invalid embedding magnitude")
                try:
                    stored = [struct.unpack("f", struct.pack("f", value))[0] for value in vector]
                except OverflowError:
                    raise ModelError(
                        "Model API returned a vector outside the storage range"
                    ) from None
                if not any(stored):
                    raise ModelError("Model API returned an embedding too small for storage")
                vectors.append(vector)
        return tuple(vectors)


@dataclass(slots=True)
class OpenAIChatClient:
    client: httpx.Client
    model: str
    max_tokens: int = 512
    retry_attempts: int = 3
    retry_delay: float = 0.25
    extra_body: dict[str, object] = field(default_factory=dict)

    def complete(self, messages: Sequence[ChatMessage]) -> str:
        if not messages or not self.model.strip() or self.max_tokens < 1:
            raise ValueError("A model, messages and positive output budget are required")
        if self.extra_body.keys() & {"model", "messages", "max_tokens", "temperature"}:
            raise ValueError("Provider options cannot override core chat parameters")
        response = _post(
            self.client,
            "chat/completions",
            {
                "model": self.model,
                "messages": [asdict(message) for message in messages],
                "max_tokens": self.max_tokens,
                "temperature": 0,
                **self.extra_body,
            },
            self.retry_attempts,
            self.retry_delay,
        )
        try:
            text = _Completion.model_validate_json(response.content).choices[0].message.content
        except ValidationError:
            raise ModelError("Model API returned invalid chat data") from None
        if not text.strip():
            raise ModelError("Model API returned an empty answer")
        return text.strip()
