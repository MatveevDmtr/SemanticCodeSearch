"""Model boundaries independent of HTTP clients and deployment providers."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, Protocol


@dataclass(frozen=True, slots=True)
class ChatMessage:
    role: Literal["system", "user", "assistant"]
    content: str


class EmbeddingClient(Protocol):
    def embed(self, texts: Sequence[str]) -> tuple[tuple[float, ...], ...]:
        """Return one vector per input in input order, rejecting wrong dimensions."""
        ...


class ChatClient(Protocol):
    def complete(self, messages: Sequence[ChatMessage]) -> str:
        """Generate text through an OpenAI-compatible chat API."""
        ...
