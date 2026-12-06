from pathlib import Path

import pytest
from pydantic import ValidationError

from codeqa.config import Settings


def test_models_and_endpoints_are_required() -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_environment_selects_models_without_code_changes(model_environment: None) -> None:
    settings = Settings(_env_file=None)
    assert settings.chat_model == "test-chat"
    assert str(settings.embedding_base_url) == "http://127.0.0.1:8081/v1"
    assert "chat-test-secret" not in repr(settings)
    assert "embedding-test-secret" not in repr(settings)


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("CODEQA_TOP_K", "0"),
        ("CODEQA_TOP_K", "51"),
        ("CODEQA_EMBEDDING_DIMENSIONS", "0"),
        ("CODEQA_EMBEDDING_MAX_TOKENS", "0"),
        ("CODEQA_HTTP_TIMEOUT_SECONDS", "-1"),
        ("CODEQA_CHAT_BASE_URL", "ssh://localhost"),
        ("CODEQA_CHAT_MODEL", ""),
    ],
)
def test_invalid_settings_fail_early(
    model_environment: None, monkeypatch: pytest.MonkeyPatch, name: str, value: str
) -> None:
    monkeypatch.setenv(name, value)
    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_dotenv_accepts_deployment_only_values(tmp_path: Path) -> None:
    env = tmp_path / ".env"
    env.write_text(
        "CODEQA_CHAT_BASE_URL=http://localhost:8082/v1\n"
        "CODEQA_CHAT_MODEL=remote-alias\n"
        "CODEQA_EMBEDDING_BASE_URL=http://localhost:8081/v1\n"
        "CODEQA_EMBEDDING_MODEL=embedding-alias\n"
        "CODEQA_SSH_HOST_ALIAS=personal-alias\n",
        encoding="utf-8",
    )
    assert Settings(_env_file=env).chat_model == "remote-alias"
