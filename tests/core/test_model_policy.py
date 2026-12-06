"""Real model tests must never target remote or large models."""

from pathlib import Path

import pytest
from pydantic import AnyHttpUrl

from codeqa.config import Settings
from tests.model_policy import validate_compact_profile


@pytest.fixture
def compact_settings(tmp_path: Path) -> Settings:
    return Settings(
        _env_file=None,
        embedding_base_url="http://127.0.0.1:8081/v1",
        embedding_model="bge-small-en-v1.5",
        chat_base_url="http://127.0.0.1:8082/v1",
        chat_model="qwen2.5-coder-1.5b-instruct",
        index_dir=tmp_path,
    )


def test_local_compact_profile_is_allowed(compact_settings: Settings) -> None:
    validate_compact_profile(compact_settings)


@pytest.mark.parametrize(
    "change", ["large_chat", "large_embedding", "remote_chat", "remote_embedding", "proxy"]
)
def test_other_model_profiles_are_rejected_without_http(
    compact_settings: Settings, change: str
) -> None:
    if change == "large_chat":
        compact_settings.chat_model = "Qwen-27B"
    elif change == "large_embedding":
        compact_settings.embedding_model = "large-embedding"
    elif change == "remote_chat":
        compact_settings.chat_base_url = AnyHttpUrl("https://remote.example/v1")
    elif change == "remote_embedding":
        compact_settings.embedding_base_url = AnyHttpUrl("https://remote.example/v1")
    else:
        compact_settings.http_trust_env = True

    with pytest.raises(ValueError):
        validate_compact_profile(compact_settings)
