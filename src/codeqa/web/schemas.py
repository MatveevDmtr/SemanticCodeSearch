"""Public HTTP schemas; no repository paths are accepted from remote clients."""

from typing import Annotated, Literal

from pydantic import BaseModel, Field, StringConstraints

from codeqa.domain import Answer, SearchHit

QueryText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=4000)]


class SearchRequest(BaseModel):
    query: QueryText
    limit: int = Field(default=5, ge=1, le=50, strict=True)


class AskRequest(BaseModel):
    question: QueryText
    limit: int = Field(default=5, ge=1, le=50, strict=True)


class SearchResponse(BaseModel):
    hits: tuple[SearchHit, ...]
    snapshot_id: str


class AskResponse(BaseModel):
    answer: Answer
    snapshot_id: str


class HealthResponse(BaseModel):
    status: Literal["ready", "unindexed", "unconfigured", "incompatible"]
    version: str
