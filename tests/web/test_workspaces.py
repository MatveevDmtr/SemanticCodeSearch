"""Model and repository selection stay independent between requests."""

import json
import re
from collections.abc import Iterator
from pathlib import Path
from unittest.mock import Mock

import httpx
import pytest
from fastapi.testclient import TestClient
from git import Actor, Repo

from codeqa.application import open_application
from codeqa.config import Settings
from codeqa.search.lexical import LexicalIndex
from codeqa.web.api import create_app
from codeqa.web.workspaces import WorkspaceService
from tests.answer.fixtures import approved_evidence


def _repository(path: Path, symbol: str) -> str:
    path.mkdir()
    (path / "code.py").write_text(f"def {symbol}(): return 1\n")
    repo = Repo.init(path)
    repo.git.add("code.py")
    actor = Actor("Test", "test@example.invalid")
    repo.index.commit("example", author=actor, committer=actor)
    return str(path)


@pytest.fixture
def workspace_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    monkeypatch.chdir(tmp_path)
    profiles = {}
    for name in ("local", "remote"):
        file = tmp_path / f"{name}.env"
        file.write_text(
            f"CODEQA_CHAT_BASE_URL=http://{name}.test/v1\n"
            f"CODEQA_CHAT_MODEL={name}-model\nCODEQA_CHAT_API_KEY={name}-secret\n"
        )
        profiles[name] = file

    def respond(request: httpx.Request) -> httpx.Response:
        data = json.loads(request.content)
        if request.url.path.endswith("embeddings"):
            assert request.url.host == "embedding.test"
            return httpx.Response(
                200,
                json={
                    "data": [
                        {"index": index, "embedding": [1, len(text)]}
                        for index, text in enumerate(data["input"])
                    ]
                },
            )
        label = re.findall(r"\[[^\]\n]+:\d+-\d+\]", data["messages"][1]["content"])[0]
        profile = request.url.host.split(".")[0]
        assert data["model"] == f"{profile}-model"
        assert request.headers["authorization"] == f"Bearer {profile}-secret"
        decision = approved_evidence(data["messages"][0]["content"], data["messages"][1]["content"])
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": decision or f"{profile} answer {label}"}}]},
        )

    settings = Settings(
        _env_file=None,
        embedding_base_url="http://embedding.test/v1",
        embedding_model="embed",
        embedding_dimensions=2,
        chat_base_url="http://local.test/v1",
        chat_model="local-model",
        chat_api_key="local-secret",
        repository_root=tmp_path,
        index_dir=tmp_path / "indexes",
    )
    # Exported model settings must not overwrite the selected server-side profile.
    monkeypatch.setenv("CODEQA_CHAT_BASE_URL", "http://wrong.test/v1")
    with TestClient(
        create_app(settings, profile_files=profiles, transport=httpx.MockTransport(respond))
    ) as client:
        yield client


def test_profile_list_does_not_expose_configuration(workspace_client: TestClient) -> None:
    response = workspace_client.get("/v1/profiles")
    assert response.status_code == 200
    assert {item["id"] for item in response.json()["profiles"]} == {"local", "remote"}
    assert all(item["configured"] for item in response.json()["profiles"])
    assert "secret" not in response.text and ".test" not in response.text
    assert response.json()["default_profile"] == "local"


def test_each_model_uses_its_own_context_budget(
    workspace_client: TestClient, tmp_path: Path
) -> None:
    profile = Path("remote.env")
    profile.write_text(profile.read_text() + "CODEQA_CONTEXT_MAX_TOKENS=8192\n")
    repository = _repository(tmp_path / "large", "example")
    source = Path(repository) / "code.py"
    source.write_text(
        "def example():\n" + "    # detail about this implementation\n" * 150 + "    return 1\n"
    )
    repo = Repo(repository)
    repo.git.add("code.py")
    actor = Actor("Test", "test@example.invalid")
    repo.index.commit("long implementation", author=actor, committer=actor)
    assert workspace_client.post("/v1/index", json={"repository": repository}).status_code == 200

    ends = []
    for selected in ("local", "remote"):
        response = workspace_client.post(
            "/v1/ask",
            json={
                "repository": repository,
                "profile": selected,
                "question": "What does example do?",
            },
        )
        assert response.status_code == 200, response.text
        ends.append(response.json()["answer"]["citations"][0]["end"])
    assert ends[1] > ends[0]


def test_remote_startup_profile_is_the_default_in_api(tmp_path: Path) -> None:
    settings = Settings(
        _env_file=None,
        embedding_base_url="http://embedding.test/v1",
        embedding_model="embed",
        chat_base_url="http://remote.test/v1",
        chat_model="remote-model",
        index_dir=tmp_path / "index",
    )
    with TestClient(create_app(settings, env_file=Path(".env.remote"), profile_files={})) as client:
        response = client.get("/v1/profiles")
        assert response.status_code == 200
        assert response.json()["default_profile"] == "remote"


def test_default_profile_keeps_resolved_startup_settings(tmp_path: Path) -> None:
    dotenv = tmp_path / ".env"
    dotenv.write_text("CODEQA_CHAT_MODEL=stale-model\n")
    settings = Settings(
        _env_file=None,
        embedding_base_url="http://embedding.test/v1",
        embedding_model="embed",
        chat_base_url="http://startup.test/v1",
        chat_model="startup-model",
        chat_api_key="startup-secret",
        index_dir=tmp_path / "index",
    )
    selected = WorkspaceService(settings, None, profile_files={"local": dotenv})
    assert selected.profiles()[0].configured
    with selected.open("local", None) as application:
        assert str(application.chat_http.base_url) == "http://startup.test/v1/"
        assert application.chat_http.headers["authorization"] == "Bearer startup-secret"


def test_models_share_embeddings_but_repositories_have_separate_indexes(
    workspace_client: TestClient, tmp_path: Path
) -> None:
    first, second = (
        _repository(tmp_path / "first", "alpha"),
        _repository(tmp_path / "second", "beta"),
    )
    for path in (first, second):
        response = workspace_client.post("/v1/index", json={"repository": path, "profile": "local"})
        assert response.status_code == 200
        assert response.json()["report"]["units_embedded"] == 1
    for profile, path, symbol in [
        ("remote", first, "alpha"),
        ("local", second, "beta"),
        ("local", first, "alpha"),
    ]:
        selection = {"repository": path, "profile": profile}
        result = workspace_client.post("/v1/search", json={**selection, "query": symbol})
        assert result.status_code == 200
        assert [hit["unit"]["qualname"] for hit in result.json()["hits"]] == [symbol]
        answer = workspace_client.post("/v1/ask", json={**selection, "question": symbol})
        assert answer.status_code == 200
        assert answer.json()["answer"]["text"].startswith(profile + " answer")
    reuse = workspace_client.post("/v1/index", json={"repository": first, "profile": "remote"})
    assert reuse.json()["report"]["units_embedded"] == 0


def test_selected_repository_reuses_the_search_cache(
    workspace_client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lexical_index = Mock(wraps=LexicalIndex)
    monkeypatch.setattr("codeqa.index.store.LexicalIndex", lexical_index)
    repository = _repository(tmp_path / "cached", "cached_symbol")
    workspace_client.post("/v1/index", json={"repository": repository})
    for profile in ("local", "remote", "local"):
        result = workspace_client.post(
            "/v1/search",
            json={"repository": repository, "profile": profile, "query": "cached_symbol"},
        )
        assert result.status_code == 200
    assert lexical_index.call_count == 1


@pytest.mark.parametrize("selection", ["repository", "cancel", "outside"])
def test_native_picker_validates_selection_and_handles_cancel(
    workspace_client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, selection: str
) -> None:
    repository = Path(_repository(tmp_path / "picked", "picked"))
    selected = {"repository": repository, "cancel": None, "outside": tmp_path.parent}[selection]
    monkeypatch.setattr("codeqa.web.workspaces.choose_directory", lambda root: selected)
    response = workspace_client.post("/v1/repository-picker")
    assert response.status_code == (400 if selection == "outside" else 200)
    if selection != "outside":
        assert response.json() == {"path": str(repository) if selected is not None else None}
    else:
        assert response.json()["detail"]["code"] == "repository_outside_root"


def test_unknown_profile_and_outside_repository_are_rejected(
    workspace_client: TestClient, tmp_path: Path
) -> None:
    assert (
        workspace_client.post("/v1/search", json={"query": "x", "profile": "other"}).status_code
        == 422
    )
    response = workspace_client.post("/v1/index", json={"repository": str(tmp_path.parent)})
    assert response.status_code == 400


@pytest.mark.parametrize("kind", ["missing", "file", "not_git", "empty_git"])
def test_invalid_repositories_return_specific_codes(
    workspace_client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    path = tmp_path / "invalid"
    if kind == "file":
        path.write_text("not a directory")
    elif kind == "not_git":
        path.mkdir()
    elif kind == "empty_git":
        Repo.init(path, mkdir=True)
    monkeypatch.setattr("codeqa.web.workspaces.choose_directory", lambda root: path)
    expected = {
        "missing": "repository_unavailable",
        "file": "repository_unavailable",
        "not_git": "repository_not_git",
        "empty_git": "git_revision_unavailable",
    }[kind]
    for endpoint, body in [
        ("/v1/repository-picker", None),
        ("/v1/index", {"repository": str(path)}),
    ]:
        response = workspace_client.post(endpoint, json=body)
        assert response.status_code == 400
        assert response.json()["detail"]["code"] == expected


def test_selected_repository_reuses_the_index_created_by_cli(tmp_path: Path) -> None:
    repository = Path(_repository(tmp_path / "repo", "existing"))
    settings = Settings(
        _env_file=None,
        embedding_base_url="http://model.test/v1",
        embedding_model="embed",
        embedding_dimensions=2,
        chat_base_url="http://model.test/v1",
        chat_model="chat",
        repository_root=tmp_path,
        index_dir=tmp_path / "index",
    )
    transport = httpx.MockTransport(
        lambda request: httpx.Response(200, json={"data": [{"index": 0, "embedding": [1, 2]}]})
    )
    with open_application(settings, repository, transport=transport) as application:
        report = application.indexer.index()
    with TestClient(create_app(settings, profile_files={}, transport=transport)) as client:
        response = client.post(
            "/v1/search", json={"query": "existing", "repository": str(repository)}
        )
        assert response.status_code == 200
        assert response.json()["snapshot_id"] == report.snapshot_id


def test_missing_remote_profile_is_reported_without_loading_a_model(tmp_path: Path) -> None:
    settings = Settings(
        _env_file=None,
        embedding_base_url="http://model.test/v1",
        embedding_model="embed",
        chat_base_url="http://model.test/v1",
        chat_model="local",
        index_dir=tmp_path,
    )
    with TestClient(create_app(settings, profile_files={})) as client:
        options = client.get("/v1/profiles").json()["profiles"]
        assert options[1]["id"] == "remote" and not options[1]["configured"]
        assert (
            client.post("/v1/ask", json={"question": "x", "profile": "remote"}).status_code == 503
        )


def test_repository_symlink_cannot_escape_allowed_root(
    workspace_client: TestClient, tmp_path: Path
) -> None:
    (tmp_path / "outside").symlink_to(tmp_path.parent, target_is_directory=True)
    response = workspace_client.post("/v1/index", json={"repository": str(tmp_path / "outside")})
    assert response.status_code == 400
