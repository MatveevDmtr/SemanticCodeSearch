import json
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

import httpx
import pytest
from git import Actor, Repo
from pydantic import ValidationError

from codeqa.application import open_application
from codeqa.config import Settings
from codeqa.errors import ModelError
from codeqa.index.git import GitHistory
from codeqa.index.service import RepositoryIndexer
from codeqa.index.store import LanceIndexStore
from codeqa.models.http import OpenAIEmbeddingClient
from codeqa.parse.documents import DocumentParser
from codeqa.parse.python import PythonParser
from codeqa.parse.repository import RepositoryReader

_AUTHOR = Actor("Index tests", "tests@example.invalid")


class _Embeddings:
    def embed(self, texts: Sequence[str]) -> tuple[tuple[float, ...], ...]:
        return ((1.0, 0.0),) * len(texts)


@pytest.fixture
def repository(tmp_path: Path) -> Repo:
    return Repo.init(tmp_path / "source", mkdir=True)


@pytest.fixture
def indexer(repository: Repo, tmp_path: Path) -> RepositoryIndexer:
    assert repository.working_tree_dir is not None
    root = Path(repository.working_tree_dir)
    return RepositoryIndexer(
        repository=RepositoryReader(root),
        python_parser=PythonParser(),
        document_parser=DocumentParser(),
        embeddings=_Embeddings(),
        store=LanceIndexStore(tmp_path / "index"),
        history=GitHistory(root),
        embedding_model="test",
        dimensions=2,
    )


def _commit(repo: Repo, sources: dict[str, str]) -> str:
    assert repo.working_tree_dir is not None
    for name, source in sources.items():
        (Path(repo.working_tree_dir) / name).write_text(source, encoding="utf-8")
    repo.git.add("-A")
    return repo.index.commit("Source snapshot", author=_AUTHOR, committer=_AUTHOR).hexsha


def test_file_size_policy_change_is_applied_even_for_same_commit(
    repository: Repo, indexer: RepositoryIndexer
) -> None:
    _commit(repository, {"large.py": "def target():\n    return 'long value'\n"})
    before = indexer.index()
    stricter = replace(indexer, repository=replace(indexer.repository, max_file_bytes=15))
    after = stricter.index()

    with stricter.store.read() as view:
        assert view is not None
        assert view.manifest.git_commit == repository.head.commit.hexsha
        assert view.records() == ()
    assert before.snapshot_id != after.snapshot_id

    indexer.index()
    with indexer.store.read() as view:
        assert view is not None
        assert tuple(record.unit.path for record in view.records()) == ("large.py",)


def test_incremental_diff_and_blob_reads_agree_when_commit_has_git_replace_ref(
    repository: Repo, indexer: RepositoryIndexer
) -> None:
    base = _commit(repository, {"module.py": "def result():\n    return 1\n"})
    indexer.index(revision=base)
    target = _commit(repository, {"module.py": "def result():\n    return 2\n"})
    repository.git.replace(target, base)

    indexer.index(revision=target)

    with indexer.store.read() as view:
        assert view is not None
        assert view.manifest.git_commit == target
        (record,) = view.records()
        assert record.unit.code == "def result():\n    return 2\n"


def test_snake_case_subterm_matches_bm25_without_exact_identifier_priority(
    repository: Repo, indexer: RepositoryIndexer
) -> None:
    _commit(
        repository,
        {
            "compound.py": "def read_config():\n    return 1\n",
            "exact.py": "def read():\n    return 2\n",
        },
    )
    indexer.index()

    with indexer.store.read() as view:
        assert view is not None
        assert {hit.unit.qualname for hit in view.lexical_search("read", 5)} == {
            "read",
            "read_config",
        }
        assert tuple(hit.unit.qualname for hit in view.identifier_search(("read",), 5)) == ("read",)


def test_http_embedding_cannot_publish_an_all_zero_vector_after_float32_conversion(
    repository: Repo, indexer: RepositoryIndexer
) -> None:
    _commit(repository, {"module.py": "def result():\n    return 1\n"})
    original = indexer.index()
    _commit(repository, {"module.py": "def result():\n    return 2\n"})
    transport = httpx.MockTransport(
        lambda request: httpx.Response(200, json={"data": [{"index": 0, "embedding": [1e-100, 0]}]})
    )

    with httpx.Client(base_url="http://models.test/v1/", transport=transport) as client:
        updated = replace(indexer, embeddings=OpenAIEmbeddingClient(client, "test", 2))
        try:
            published = updated.index()
        except ModelError:
            published = original

    with indexer.store.read() as view:
        assert view is not None
        assert view.manifest.snapshot_id == published.snapshot_id
        (record,) = view.records()
        assert any(record.vector)


def test_query_prefix_cannot_silently_consume_the_entire_embedding_budget(
    tmp_path: Path, repository: Repo, indexer: RepositoryIndexer
) -> None:
    _commit(repository, {"module.py": "def needle():\n    return 1\n"})
    try:
        settings = Settings(
            _env_file=None,
            embedding_base_url="http://models.test/v1/",
            embedding_model="test",
            chat_base_url="http://chat.test/v1/",
            chat_model="test",
            embedding_dimensions=2,
            embedding_max_tokens=24,
            embedding_query_prefix="Represent the query for retrieving code: ",
            index_dir=tmp_path / "assembled-index",
        )
    except ValidationError:
        return

    requests: list[str] = []

    def embed(request: httpx.Request) -> httpx.Response:
        (text,) = json.loads(request.content)["input"]
        requests.append(text)
        return httpx.Response(200, json={"data": [{"index": 0, "embedding": [1, 0]}]})

    with open_application(
        settings, indexer.repository.root, transport=httpx.MockTransport(embed)
    ) as app:
        app.indexer.index()
        requests.clear()
        try:
            app.searcher.search("needle")
        except (ModelError, ValueError):
            assert not requests
            return
    assert requests and "needle" in requests[-1]


def test_natural_language_words_do_not_receive_explicit_identifier_priority(
    repository: Repo, indexer: RepositoryIndexer
) -> None:
    from codeqa.search.hybrid import HybridSearcher

    _commit(
        repository,
        {
            "irrelevant.py": "def get():\n    return 1\n",
            "timeouts.py": (
                'def retry_on_timeout():\n    """Handle request timeout."""\n    return 2\n'
            ),
        },
    )
    indexer.index()
    searcher = HybridSearcher(indexer.store, _Embeddings())
    result = searcher.search("where do we get request timeout handling", limit=2)
    assert all("identifier" not in hit.sources for hit in result.hits)
    exact = searcher.search("get", limit=1)
    assert exact.hits[0].unit.qualname == "get"
    assert "identifier" in exact.hits[0].sources
