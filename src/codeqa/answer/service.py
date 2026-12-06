"""Question answering orchestration, independent of CLI and HTTP presentation."""

from dataclasses import dataclass

from codeqa.answer.context import ContextBuilder
from codeqa.domain import Answer
from codeqa.errors import FeatureNotImplementedError
from codeqa.models.base import ChatClient
from codeqa.search.hybrid import HybridSearcher


@dataclass(slots=True)
class AnswerService:
    searcher: HybridSearcher
    context_builder: ContextBuilder
    chat: ChatClient

    def ask(self, question: str, *, limit: int = 5) -> Answer:
        """Retrieve evidence, generate an answer, validate citations; abstain without evidence."""
        raise FeatureNotImplementedError("Question answering is not implemented")
