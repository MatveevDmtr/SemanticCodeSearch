"""FastAPI factory with shared services, safe errors and explicit client lifetime."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import ValidationError
from pydantic_settings import SettingsError

from codeqa import __version__
from codeqa.application import Application, open_application
from codeqa.config import Settings
from codeqa.errors import (
    CodeQAError,
    IndexCompatibilityError,
    IndexConflictError,
    IndexNotFoundError,
    ModelError,
)
from codeqa.web.schemas import (
    AskRequest,
    AskResponse,
    HealthResponse,
    SearchRequest,
    SearchResponse,
)


def create_app(
    settings: Settings | None = None,
    *,
    application: Application | None = None,
    env_file: Path | None = Path(".env"),
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if application is not None:
            app.state.runtime = application
            yield
            return
        try:
            configured = settings or Settings(_env_file=env_file)
        except (ValidationError, SettingsError, OSError):
            app.state.runtime = None
            yield
            return
        with open_application(configured) as runtime:
            app.state.runtime = runtime
            yield

    app = FastAPI(title="SemanticCodeSearch", version=__version__, lifespan=lifespan)

    def runtime() -> Application:
        value: Application | None = getattr(app.state, "runtime", None)
        if value is None:
            raise HTTPException(
                503,
                detail={
                    "code": "unconfigured",
                    "message": "Configure the model API settings first",
                },
            )
        return value

    @app.exception_handler(CodeQAError)
    def application_error(request: Request, error: CodeQAError) -> JSONResponse:
        status, code = 400, "invalid_operation"
        if isinstance(error, IndexNotFoundError):
            status, code = 404, "index_not_found"
        elif isinstance(error, (IndexCompatibilityError, IndexConflictError)):
            status, code = 409, "index_incompatible"
        elif isinstance(error, ModelError):
            status, code = 502, "model_unavailable"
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
        result = runtime().searcher.search(request.query, limit=request.limit)
        return SearchResponse(hits=result.hits, snapshot_id=result.snapshot_id)

    @app.post(
        "/v1/ask",
        response_model=AskResponse,
        responses={404: {"description": "No index"}, 503: {"description": "Missing configuration"}},
    )
    def ask(request: AskRequest) -> AskResponse:
        answer = runtime().answers.ask(request.question, limit=request.limit)
        return AskResponse(answer=answer, snapshot_id=answer.snapshot_id)

    return app
