"""Composition root: shared services and explicit HTTP-client lifetime."""

from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, replace
from pathlib import Path

import httpx

from codeqa.answer.context import ContextBuilder
from codeqa.answer.service import AnswerService
from codeqa.config import Settings
from codeqa.index.git import GitHistory
from codeqa.index.service import RepositoryIndexer
from codeqa.index.store import IndexStore, LanceIndexStore
from codeqa.models.http import OpenAIChatClient, OpenAIEmbeddingClient
from codeqa.parse.documents import DocumentParser
from codeqa.parse.python import PythonParser
from codeqa.parse.repository import RepositoryReader
from codeqa.search.hybrid import HybridSearcher
from codeqa.search.query import EnglishQueryTranslator


@dataclass(slots=True)
class Application:
    indexer: RepositoryIndexer
    searcher: HybridSearcher
    answers: AnswerService
    embedding_http: httpx.Client
    chat_http: httpx.Client


@contextmanager
def open_application(
    settings: Settings,
    repository: Path = Path(),
    *,
    transport: httpx.BaseTransport | None = None,
    store: IndexStore | None = None,
) -> Iterator[Application]:
    """Create services without connecting to models; close both clients on every exit."""
    embedding_key = settings.embedding_api_key.get_secret_value()
    chat_key = settings.chat_api_key.get_secret_value()
    with ExitStack() as stack:
        embedding_http = stack.enter_context(
            httpx.Client(
                base_url=str(settings.embedding_base_url).rstrip("/") + "/",
                headers={"Authorization": f"Bearer {embedding_key}"} if embedding_key else {},
                timeout=httpx.Timeout(
                    settings.http_timeout_seconds, connect=min(10, settings.http_timeout_seconds)
                ),
                transport=transport,
                trust_env=settings.http_trust_env,
            )
        )
        chat_http = stack.enter_context(
            httpx.Client(
                base_url=str(settings.chat_base_url).rstrip("/") + "/",
                headers={"Authorization": f"Bearer {chat_key}"} if chat_key else {},
                timeout=httpx.Timeout(
                    settings.http_timeout_seconds, connect=min(10, settings.http_timeout_seconds)
                ),
                transport=transport,
                trust_env=settings.http_trust_env,
            )
        )
        embeddings = OpenAIEmbeddingClient(
            embedding_http,
            settings.embedding_model,
            settings.embedding_dimensions,
            batch_size=settings.embedding_batch_size,
            max_tokens=settings.embedding_max_tokens,
            retry_attempts=settings.http_retry_attempts,
        )
        chat = OpenAIChatClient(
            chat_http,
            settings.chat_model,
            settings.chat_max_tokens,
            retry_attempts=settings.http_retry_attempts,
            extra_body=settings.chat_extra_body,
        )
        store = store if store is not None else LanceIndexStore(settings.index_dir)
        indexer = RepositoryIndexer(
            RepositoryReader(repository.resolve(), max_file_bytes=settings.max_file_bytes),
            PythonParser(),
            DocumentParser(),
            embeddings,
            store,
            GitHistory(repository.resolve()),
            embedding_model=settings.embedding_model,
            embedding_revision=settings.embedding_revision,
            dimensions=settings.embedding_dimensions,
            max_embedding_tokens=settings.embedding_max_tokens,
        )
        searcher = HybridSearcher(
            store,
            embeddings,
            settings.embedding_query_prefix,
            embedding_model=settings.embedding_model,
            embedding_revision=settings.embedding_revision,
            embedding_dimensions=settings.embedding_dimensions,
            query_translator=EnglishQueryTranslator(chat),
        )
        answers = AnswerService(
            searcher,
            ContextBuilder(),
            chat,
            context_max_tokens=settings.context_max_tokens,
            fallback_searcher=replace(searcher, mode="vector"),
        )
        yield Application(indexer, searcher, answers, embedding_http, chat_http)
