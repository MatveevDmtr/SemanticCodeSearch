FROM ghcr.io/astral-sh/uv:0.10.3 AS uv

FROM python:3.11-slim AS builder
COPY --from=uv /uv /usr/local/bin/uv
ENV UV_LINK_MODE=copy UV_COMPILE_BYTECODE=1 UV_NO_CACHE=1
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --all-extras --no-install-project
COPY README.md ./
COPY src ./src
RUN uv sync --frozen --no-dev --all-extras --no-editable

FROM python:3.11-slim AS runtime
ENV PATH="/app/.venv/bin:$PATH" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
ENV CODEQA_EMBEDDING_BASE_URL=http://127.0.0.1:8081/v1 \
    CODEQA_EMBEDDING_MODEL=bge-small-en-v1.5 \
    CODEQA_CHAT_BASE_URL=http://127.0.0.1:8082/v1 \
    CODEQA_CHAT_MODEL=qwen2.5-coder-1.5b-instruct \
    CODEQA_INDEX_DIR=/data/index \
    CODEQA_REPOSITORY_ROOT=/repositories
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --uid 10001 --create-home codeqa \
    && mkdir /data /repositories && chown codeqa:codeqa /data /repositories
COPY --from=builder /app/.venv /app/.venv
COPY --from=builder /app/src/codeqa/web/streamlit_app.py /app/streamlit_app.py
COPY .streamlit/config.toml /app/.streamlit/config.toml
USER codeqa
EXPOSE 8000 8501
CMD ["codeqa", "serve", "--host", "0.0.0.0", "--port", "8000"]
