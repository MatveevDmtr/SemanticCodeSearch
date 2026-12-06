"""Import-safe FastAPI factory; business routes remain explicit HTTP 501 placeholders."""

from fastapi import FastAPI, HTTPException

from codeqa import __version__
from codeqa.web.schemas import (
    AskRequest,
    AskResponse,
    HealthResponse,
    SearchRequest,
    SearchResponse,
)


def create_app() -> FastAPI:
    app = FastAPI(title="SemanticCodeSearch", version=__version__)

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        return HealthResponse(version=__version__)

    @app.post(
        "/v1/search", response_model=SearchResponse, responses={501: {"description": "Scaffold"}}
    )
    def search(request: SearchRequest) -> SearchResponse:
        raise HTTPException(
            status_code=501, detail={"code": "not_implemented", "feature": "search"}
        )

    @app.post("/v1/ask", response_model=AskResponse, responses={501: {"description": "Scaffold"}})
    def ask(request: AskRequest) -> AskResponse:
        raise HTTPException(status_code=501, detail={"code": "not_implemented", "feature": "ask"})

    return app
