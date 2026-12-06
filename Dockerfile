FROM ghcr.io/astral-sh/uv:0.10.3 AS uv

FROM python:3.11-slim AS builder
COPY --from=uv /uv /usr/local/bin/uv
ENV UV_LINK_MODE=copy UV_COMPILE_BYTECODE=1
WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --all-extras --no-install-project
COPY src ./src
RUN uv sync --frozen --no-dev --all-extras --no-editable

FROM python:3.11-slim AS runtime
ENV PATH="/app/.venv/bin:$PATH" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
WORKDIR /app
RUN useradd --uid 10001 --create-home codeqa \
    && mkdir /data && chown codeqa:codeqa /data
COPY --from=builder /app/.venv /app/.venv
COPY --from=builder /app/src/codeqa/web/streamlit_app.py /app/streamlit_app.py
USER codeqa
EXPOSE 8000 8501
CMD ["codeqa", "serve", "--host", "0.0.0.0", "--port", "8000"]
