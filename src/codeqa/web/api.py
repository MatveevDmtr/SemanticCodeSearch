"""FastAPI factory with shared services, safe errors and explicit client lifetime."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import ValidationError
from pydantic_settings import SettingsError

from codeqa import __version__
from codeqa.application import Application, open_application
from codeqa.config import Settings
from codeqa.errors import (
    CodeQAError,
    GitRevisionUnavailableError,
    IndexCompatibilityError,
    IndexConflictError,
    IndexNotFoundError,
    ModelError,
    NativePickerError,
    NotGitRepositoryError,
    ProfileNotConfiguredError,
    RepositoryError,
    RepositoryOutsideRootError,
    RepositoryUnavailableError,
)
from codeqa.web.schemas import (
    AskRequest,
    AskResponse,
    HealthResponse,
    IndexRequest,
    IndexResponse,
    ProfilesResponse,
    RepositoryPickerResponse,
    SearchRequest,
    SearchResponse,
)
from codeqa.web.workspaces import WorkspaceService


def create_app(
    settings: Settings | None = None,
    *,
    application: Application | None = None,
    env_file: Path | None = Path(".env"),
    profile_files: dict[str, Path] | None = None,
    transport: httpx.BaseTransport | None = None,
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if application is not None:
            app.state.runtime = application
            app.state.workspaces = WorkspaceService(settings, application)
            yield
            return
        try:
            configured = settings or Settings(_env_file=env_file)
        except (ValidationError, SettingsError, OSError):
            app.state.runtime = None
            app.state.workspaces = WorkspaceService(None, None)
            yield
            return
        with open_application(configured, transport=transport) as runtime:
            app.state.runtime = runtime
            options = {"profile_files": profile_files} if profile_files is not None else {}
            app.state.workspaces = WorkspaceService(
                configured,
                runtime,
                default_profile="remote"
                if env_file and env_file.name == ".env.remote"
                else "local",
                transport=transport,
                **options,
            )
            yield

    app = FastAPI(title="SemanticCodeSearch", version=__version__, lifespan=lifespan)

    @app.exception_handler(CodeQAError)
    def application_error(request: Request, error: CodeQAError) -> JSONResponse:
        status, code = 400, "invalid_operation"
        if isinstance(error, IndexNotFoundError):
            status, code = 404, "index_not_found"
        elif isinstance(error, IndexCompatibilityError):
            status, code = 409, "index_incompatible"
        elif isinstance(error, IndexConflictError):
            status, code = 409, "index_busy"
        elif isinstance(error, ProfileNotConfiguredError):
            status, code = 503, "unconfigured"
        elif isinstance(error, ModelError):
            status, code = 502, "model_unavailable"
        elif isinstance(error, NativePickerError):
            status, code = 501, "native_picker_unavailable"
        elif isinstance(error, RepositoryOutsideRootError):
            code = "repository_outside_root"
        elif isinstance(error, RepositoryUnavailableError):
            code = "repository_unavailable"
        elif isinstance(error, NotGitRepositoryError):
            code = "repository_not_git"
        elif isinstance(error, GitRevisionUnavailableError):
            code = "git_revision_unavailable"
        elif isinstance(error, RepositoryError):
            code = "invalid_repository"
        return JSONResponse({"detail": {"code": code, "message": str(error)}}, status_code=status)

    @app.exception_handler(ValueError)
    def invalid_operation(request: Request, error: ValueError) -> JSONResponse:
        return JSONResponse(
            {"detail": {"code": "invalid_input", "message": "Invalid operation input"}},
            status_code=400,
        )

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        value: Application | None = getattr(app.state, "runtime", None)
        if value is None:
            return HealthResponse(status="unconfigured", version=__version__)
        try:
            with value.searcher.store.read() as view:
                if view is not None:
                    value.searcher.check_compatibility(view.manifest)
                return HealthResponse(
                    status="ready" if view is not None else "unindexed", version=__version__
                )
        except CodeQAError:
            return HealthResponse(status="incompatible", version=__version__)

    @app.post(
        "/v1/search",
        response_model=SearchResponse,
        responses={404: {"description": "No index"}, 503: {"description": "Missing configuration"}},
    )
    def search(request: SearchRequest) -> SearchResponse:
        workspaces: WorkspaceService = app.state.workspaces
        with workspaces.open(request.profile, request.repository) as selected:
            result = selected.searcher.search(request.query, limit=request.limit)
        return SearchResponse(hits=result.hits, snapshot_id=result.snapshot_id)

    @app.post(
        "/v1/ask",
        response_model=AskResponse,
        responses={404: {"description": "No index"}, 503: {"description": "Missing configuration"}},
    )
    def ask(request: AskRequest) -> AskResponse:
        workspaces: WorkspaceService = app.state.workspaces
        with workspaces.open(request.profile, request.repository) as selected:
            result = selected.answers.ask_with_sources(request.question, limit=request.limit)
        return AskResponse(
            answer=result.answer, snapshot_id=result.answer.snapshot_id, sources=result.sources
        )

    @app.get("/v1/profiles", response_model=ProfilesResponse)
    def profiles() -> ProfilesResponse:
        workspaces: WorkspaceService = app.state.workspaces
        return ProfilesResponse(
            profiles=workspaces.profiles(), default_profile=workspaces.default_profile
        )

    @app.post("/v1/repository-picker", response_model=RepositoryPickerResponse)
    def pick_repository() -> RepositoryPickerResponse:
        workspaces: WorkspaceService = app.state.workspaces
        return RepositoryPickerResponse(path=workspaces.pick_repository())

    @app.post("/v1/index", response_model=IndexResponse)
    def index(request: IndexRequest) -> IndexResponse:
        workspaces: WorkspaceService = app.state.workspaces
        with workspaces.open(request.profile, request.repository) as selected:
            return IndexResponse(report=selected.indexer.index())

    return app
