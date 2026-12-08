"""Environment-driven application settings. Deployment-only variables are ignored."""

from pathlib import Path
from typing import Literal

from pydantic import AnyHttpUrl, Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="CODEQA_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        env_ignore_empty=True,
    )

    embedding_base_url: AnyHttpUrl = Field(repr=False)
    embedding_model: str = Field(min_length=1)
    embedding_revision: str = Field(default="unversioned", min_length=1)
    embedding_api_key: SecretStr = Field(default=SecretStr(""), repr=False)
    embedding_dimensions: int = Field(default=384, gt=0)
    embedding_max_tokens: int = Field(default=512, ge=4)
    embedding_batch_size: int = Field(default=32, ge=1, le=256)
    embedding_query_prefix: str = ""
    chat_base_url: AnyHttpUrl = Field(repr=False)
    chat_model: str = Field(min_length=1)
    chat_api_key: SecretStr = Field(default=SecretStr(""), repr=False)
    chat_max_tokens: int = Field(default=512, ge=1)
    chat_extra_body: dict[str, object] = Field(default_factory=dict, repr=False)
    context_max_tokens: int = Field(default=2048, ge=64)
    http_timeout_seconds: float = Field(default=120.0, gt=0)
    http_retry_attempts: int = Field(default=3, ge=1, le=5)
    http_trust_env: bool = False
    max_file_bytes: int = Field(default=1024 * 1024, ge=1)
    index_dir: Path = Path(".codeqa/index")
    repository_root: Path = Path("..")
    top_k: int = Field(default=5, ge=1, le=50)
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"

    @field_validator("embedding_model", "chat_model", "embedding_revision")
    @classmethod
    def nonempty_name(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Model identifiers must be nonempty")
        return value.strip()

    @field_validator("embedding_base_url", "chat_base_url")
    @classmethod
    def clean_base_url(cls, value: AnyHttpUrl) -> AnyHttpUrl:
        if value.username or value.password or value.query or value.fragment:
            raise ValueError("Use a plain HTTP base URL and a separate API key")
        return value
