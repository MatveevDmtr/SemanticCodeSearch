"""Behavioral prompt regressions; live cases never substitute a canned LLM response."""

import re
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import cast

import pytest

from codeqa.application import Application, open_application
from codeqa.config import Settings
from codeqa.domain import Answer, Citation, SearchHit, SearchResults
from codeqa.errors import ModelError
from codeqa.models.base import ChatClient, ChatMessage
from codeqa.parse.python import PythonParser
from codeqa.search.hybrid import HybridSearcher

_WORDS = {0: "zero|no", 1: "one|single", 2: "two", 3: "three", 4: "four", 5: "five"}
_EXAMPLE = Path(__file__).resolve().parents[2] / "examples/network_client.py"


def _has_count(text: str, count: int, noun: str) -> bool:
    number = rf"\b(?:{count}|{_WORDS[count]})\b"
    modifiers = r"(?:(?:total|additional|extra|further|more|maximum|max|initial)\s+)*"
    return bool(
        re.search(
            rf"{number}\s+{modifiers}{noun}\b|\b{noun}\s*"
            rf"(?:\([^)]*\)\s*)?(?::|=|is|are|of|to)?\s*{number}",
            text,
            re.IGNORECASE,
        )
    )


def _check_retry_answer(answer: Answer, attempts: int, retries: int) -> None:
    text = re.sub(r"\[[^\]\n]+:\d+(?:-\d+)?\]", "", answer.text).replace("`", "")
    assert "format_status" not in text, "The answer discusses an unrelated function"
    assert answer.citations and all(
        citation.unit_id.endswith("::request_with_retry") for citation in answer.citations
    ), "Citations must refer only to the timeout handler"
    assert "urlopen" in text and "timeout" in text.casefold(), "Missing timeout location"
    assert _has_count(text, attempts, "attempts?"), "Missing or wrong total attempt count"
    assert _has_count(text, retries, "retr(?:y|ies)"), "Missing or wrong additional retry count"
    assert not any(
        _has_count(text, other, noun)
        for expected, noun in ((attempts, "attempts?"), (retries, "retr(?:y|ies)"))
        for other in _WORDS
        if other != expected
    ), "Contradictory attempt or retry counts"
    assert "TimeoutError" in text, "Missing final exception type"
    assert re.search(r"re.?rais|propagat|rethrow|rais(?:ed|es)", text, re.IGNORECASE), (
        "Missing propagation of the final timeout"
    )


@dataclass
class _FixedSearch:
    results: SearchResults

    def search(self, query: str, *, limit: int = 5) -> SearchResults:
        return self.results


@dataclass
class _RecordedChat:
    delegate: ChatClient
    response: str = ""

    def complete(self, messages: Sequence[ChatMessage]) -> str:
        self.response = self.delegate.complete(messages)
        return self.response


def _search_with_distractor(attempts: int) -> HybridSearcher:
    source = _EXAMPLE.read_text().replace("attempts: int = 3", f"attempts: int = {attempts}")
    units = PythonParser().parse("network_client.py", source)
    results = SearchResults(tuple(SearchHit(unit, 1, ("vector",)) for unit in units), "quality")
    return cast(HybridSearcher, _FixedSearch(results))


@pytest.fixture
def live_application(live_settings: Settings) -> Iterator[Application]:
    with open_application(live_settings) as application:
        yield application


def _ask_live(application: Application, attempts: int, question: str) -> Answer:
    chat = _RecordedChat(application.answers.chat)
    service = replace(
        application.answers,
        searcher=_search_with_distractor(attempts),
        chat=chat,
        fallback_searcher=None,
    )
    try:
        return service.ask(question)
    except ModelError as error:
        pytest.fail(f"{error}\nGenerated answer:\n{chat.response}", pytrace=False)


@pytest.mark.live_model
@pytest.mark.slow
@pytest.mark.integration
@pytest.mark.parametrize(("attempts", "retries"), [(1, 0), (3, 2), (5, 4)])
def test_live_answer_is_focused_and_explains_retry_limits(
    live_application: Application,
    attempts: int,
    retries: int,
) -> None:
    answer = _ask_live(
        live_application,
        attempts,
        "Where is request timeout handled? State the maximum total attempts, the maximum "
        "additional retries after the first attempt, and what happens on the final timeout.",
    )
    _check_retry_answer(answer, attempts, retries)


@pytest.mark.live_model
@pytest.mark.slow
@pytest.mark.integration
def test_live_answer_selects_the_other_function_when_the_question_changes(
    live_application: Application,
) -> None:
    answer = _ask_live(live_application, 3, "What does format_status return?")
    assert "HTTP" in answer.text and "status" in answer.text.casefold()
    assert "request_with_retry" not in answer.text and "urlopen" not in answer.text
    assert answer.citations and all(
        citation.unit_id.endswith("::format_status") for citation in answer.citations
    )


def _recorded_answer(text: str) -> Answer:
    return Answer(
        text,
        (Citation("network_client.py::request_with_retry", "network_client.py", 6, 17, "quality"),),
        "quality",
    )


@pytest.mark.parametrize(("attempts", "retries"), [(1, 0), (3, 2), (5, 4)])
def test_quality_checks_accept_complete_focused_answers(attempts: int, retries: int) -> None:
    text = (
        f"request_with_retry passes timeout to urlopen. There are {attempts} total attempts "
        f"and {retries} additional retries. The final TimeoutError is re-raised. "
        "[network_client.py:6-17]"
    )
    _check_retry_answer(_recorded_answer(text), attempts, retries)


@pytest.mark.parametrize(
    "text",
    [
        "urlopen handles timeout: 3 attempts, 2 retries; the final TimeoutError is re-raised. "
        "format_status formats HTTP status.",
        "urlopen handles timeout: 3 attempts, 3 retries; the final TimeoutError is re-raised.",
        "urlopen handles timeout: 3 attempts, 2 retries, or 3 retries. "
        "The final TimeoutError is re-raised.",
        "urlopen handles timeout: 3 attempts, 2 retries.",
        "urlopen handles timeout; the final TimeoutError is re-raised.",
    ],
)
def test_quality_checks_reject_irrelevance_incorrect_counts_or_incomplete_answers(
    text: str,
) -> None:
    with pytest.raises(AssertionError):
        _check_retry_answer(_recorded_answer(text), 3, 2)
