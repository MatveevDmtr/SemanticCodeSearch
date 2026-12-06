"""Environment-driven application settings. Deployment-only variables are ignored."""

from pathlib import Path
from typing import Literal

from pydantic import AnyHttpUrl, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="CODEQA_", env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )

    embedding_base_url: AnyHttpUrl = Field(repr=False)
    embedding_model: str = Field(min_length=1)
    embedding_revision: str = Field(default="unversioned", min_length=1)
    embedding_api_key: SecretStr = Field(default=SecretStr(""), repr=False)
    embedding_dimensions: int = Field(default=384, gt=0)
    embedding_max_tokens: int = Field(default=512, gt=0)
    embedding_query_prefix: str = ""
    chat_base_url: AnyHttpUrl = Field(repr=False)
    chat_model: str = Field(min_length=1)
    chat_api_key: SecretStr = Field(default=SecretStr(""), repr=False)
    http_timeout_seconds: float = Field(default=120.0, gt=0)
    index_dir: Path = Path(".codeqa/index")
    top_k: int = Field(default=5, ge=1, le=50)
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"
