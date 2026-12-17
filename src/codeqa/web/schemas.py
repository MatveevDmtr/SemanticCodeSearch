"""Public HTTP schemas; credentials and profile files never come from clients."""

from typing import Annotated, Literal

from pydantic import BaseModel, Field, StringConstraints

from codeqa.domain import Answer, SearchHit, SourceExcerpt
from codeqa.index.schema import IndexReport

QueryText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=4000)]
RepositoryPath = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=4096)
]
ModelProfileId = Literal["local", "remote"]


class WorkspaceSelection(BaseModel):
    repository: RepositoryPath | None = None
    profile: ModelProfileId | None = None


class SearchRequest(WorkspaceSelection):
    query: QueryText
    limit: int = Field(default=5, ge=1, le=50, strict=True)


class AskRequest(WorkspaceSelection):
    question: QueryText
    limit: int = Field(default=5, ge=1, le=50, strict=True)


class SearchResponse(BaseModel):
    hits: tuple[SearchHit, ...]
    snapshot_id: str


class AskResponse(BaseModel):
    answer: Answer
    snapshot_id: str
    sources: tuple[SourceExcerpt, ...] = ()


class HealthResponse(BaseModel):
    status: Literal["ready", "unindexed", "unconfigured", "incompatible"]
    version: str


class ModelProfile(BaseModel):
    id: ModelProfileId
    label: str
    configured: bool


class ProfilesResponse(BaseModel):
    profiles: tuple[ModelProfile, ...]
    default_profile: ModelProfileId = "local"


class RepositoryPickerResponse(BaseModel):
    path: str | None


class IndexRequest(BaseModel):
    repository: RepositoryPath
    profile: ModelProfileId = "local"


class IndexResponse(BaseModel):
    report: IndexReport
