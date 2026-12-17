"""English embeddings must receive a translated query, with safe fallback."""

from collections.abc import Sequence
from dataclasses import dataclass

import pytest

from codeqa.errors import ModelError
from codeqa.models.base import ChatMessage


@dataclass
class Chat:
    response: str | Exception

    def complete(self, messages: Sequence[ChatMessage]) -> str:
        if isinstance(self.response, Exception):
            raise self.response
        return self.response


def test_russian_query_is_translated_for_english_embeddings() -> None:
    from codeqa.search.query import EnglishQueryTranslator

    translator = EnglishQueryTranslator(Chat("Where is check_answer called?"))
    assert translator("Где вызывается check_answer?") == "Where is check_answer called?"


def test_english_queries_do_not_need_the_chat_api() -> None:
    from codeqa.search.query import EnglishQueryTranslator

    translator = EnglishQueryTranslator(Chat(AssertionError("Unexpected chat API request")))
    assert translator("Where is check_answer called?") == "Where is check_answer called?"


@pytest.mark.parametrize("reply", [ModelError("Unavailable"), "", "Поиск по коду"])
def test_translation_failure_preserves_original_search(reply: str | Exception) -> None:
    from codeqa.search.query import EnglishQueryTranslator

    query = "Где вызывается check_answer?"
    assert EnglishQueryTranslator(Chat(reply))(query) == query
