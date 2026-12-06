"""Keep opt-in model integration tests on the supported compact local profile."""

from codeqa.config import Settings


def validate_compact_profile(settings: Settings) -> None:
    if settings.http_trust_env:
        raise ValueError("Real model tests must ignore environment proxies")
    urls = (settings.embedding_base_url, settings.chat_base_url)
    if any(url.host not in {"localhost", "127.0.0.1", "::1"} for url in urls):
        raise ValueError("Real model tests require local loopback HTTP APIs")
    if settings.chat_model.casefold() not in {
        "qwen2.5-coder-1.5b-instruct",
        "qwen/qwen2.5-coder-1.5b-instruct",
    }:
        raise ValueError("Real model tests require compact Qwen2.5-Coder-1.5B-Instruct")
    if settings.embedding_model.casefold() not in {"bge-small-en-v1.5", "baai/bge-small-en-v1.5"}:
        raise ValueError("Real model tests require compact BGE-small-en-v1.5")
