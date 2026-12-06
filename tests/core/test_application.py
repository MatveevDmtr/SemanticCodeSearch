from pathlib import Path

import httpx

from codeqa.application import open_application
from codeqa.config import Settings


def test_application_configures_api_paths_and_closes_clients(tmp_path: Path) -> None:
    def respond(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/custom/v1/embeddings"
        assert request.headers["authorization"] == "Bearer private-test-key"
        return httpx.Response(200, json={"data": [{"index": 0, "embedding": [1, 2]}]})

    settings = Settings(
        _env_file=None,
        embedding_base_url="http://test/custom/v1",
        embedding_model="embed",
        embedding_api_key="private-test-key",
        chat_base_url="http://chat/v1",
        chat_model="chat",
        embedding_dimensions=2,
        index_dir=tmp_path,
    )
    with open_application(settings, transport=httpx.MockTransport(respond)) as application:
        embeddings = application.indexer.embeddings
        assert embeddings.embed(["query"]) == ((1.0, 2.0),)
        assert not application.embedding_http.is_closed
        assert not application.chat_http.is_closed
    assert application.embedding_http.is_closed
    assert application.chat_http.is_closed
