"""Full and incremental indexing orchestration."""

from dataclasses import dataclass

from codeqa.errors import FeatureNotImplementedError
from codeqa.index.git import GitHistory
from codeqa.index.schema import IndexReport
from codeqa.index.store import IndexStore
from codeqa.models.base import EmbeddingClient
from codeqa.parse.documents import DocumentParser
from codeqa.parse.python import PythonParser
from codeqa.parse.repository import RepositoryReader


@dataclass(slots=True)
class RepositoryIndexer:
    repository: RepositoryReader
    python_parser: PythonParser
    document_parser: DocumentParser
    embeddings: EmbeddingClient
    store: IndexStore
    history: GitHistory

    def index(self, *, revision: str = "HEAD", full: bool = False) -> IndexReport:
        """Parse a snapshot, reuse compatible hashes, embed changes and publish once."""
        raise FeatureNotImplementedError("Repository indexing is not implemented")

    def index_staged(self) -> IndexReport:
        """Index Git index blobs, not unstaged working-tree content; optional hook entry."""
        raise FeatureNotImplementedError("Staged indexing is not implemented")
