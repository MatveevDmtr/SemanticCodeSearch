"""Citation previews come from the same immutable search results as the answer."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import cast

import pytest

from codeqa.answer.context import ContextBuilder
from codeqa.answer.service import AnswerService
from codeqa.domain import Citation, SearchHit, SearchResults, Unit
from codeqa.models.base import ChatMessage
from codeqa.search.hybrid import HybridSearcher
from tests.answer.fixtures import approved_evidence


@dataclass
class Search:
    results: SearchResults

    def search(self, query: str, *, limit: int) -> SearchResults:
        return self.results


@dataclass
class Chat:
    response: str

    def complete(self, messages: Sequence[ChatMessage]) -> str:
        if decision := approved_evidence(messages[0].content, messages[1].content):
            return decision
        return self.response


def service(response: str, hits: tuple[SearchHit, ...]) -> AnswerService:
    searcher = cast(HybridSearcher, Search(SearchResults(hits, "pinned")))
    return AnswerService(searcher, ContextBuilder(), Chat(response))


def hit(path: str, start: int, code: str) -> SearchHit:
    unit = Unit(
        path, path, "example", "function", start, start + len(code.splitlines()) - 1, "", None, code
    )
    return SearchHit(unit, 1, ())


@pytest.mark.parametrize("line", [220, 225, 230])
def test_one_line_citation_includes_neighbors_with_correct_coordinates(line: int) -> None:
    lines = [f"value_{number} = {number}\n" for number in range(220, 231)]
    application = service(
        f"Result [src/code.py:{line}-{line}]", (hit("src/code.py", 220, "".join(lines)),)
    )
    result = application.ask_with_sources("question")
    source = result.sources[0]
    assert source.citation == Citation("src/code.py", "src/code.py", line, line, "pinned")
    assert (source.start, source.end) == (max(220, line - 5), min(230, line + 5))
    assert source.code.splitlines() == [
        f"value_{number} = {number}" for number in range(source.start, source.end + 1)
    ]
    assert result.answer == application.ask("question")


def test_preview_merges_overlapping_units_without_duplicating_lines() -> None:
    application = service(
        "Result [pkg.py:10-13]",
        (hit("pkg.py", 10, "one\ntwo\nthree\n"), hit("pkg.py", 12, "three\nfour\n")),
    )
    source = application.ask_with_sources("question").sources[0]
    assert (source.start, source.end) == (10, 13)
    assert source.code.splitlines() == ["one", "two", "three", "four"]


def test_preview_includes_only_cited_fragments() -> None:
    application = service(
        "Result [cited.py:1-1]",
        (hit("cited.py", 1, "value = 1\n"), hit("unrelated.py", 1, "secret = 2\n")),
    )
    result = application.ask_with_sources("question")
    assert len(result.sources) == 1
    assert result.sources[0].code == "value = 1"


def test_abstention_has_no_source_previews() -> None:
    application = service("INSUFFICIENT_EVIDENCE", (hit("code.py", 1, "value = 1\n"),))
    result = application.ask_with_sources("question")
    assert result.answer.citations == () and result.sources == ()
