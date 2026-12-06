.PHONY: install check demo demo-local stop api web

install:
	uv sync --locked --all-extras
	uv run --locked pre-commit install

check:
	uv run --locked ruff check .
	uv run --locked ruff format --check .
	uv run --locked mypy
	uv run --locked --all-extras pytest

demo:
	docker compose up --build

demo-local:
	uv run --locked --env-file .env python scripts/local_models.py start all
	uv run --locked --extra index python scripts/demo.py

stop:
	docker compose down

api:
	uv run --locked codeqa serve

web:
	uv run --locked --extra web streamlit run src/codeqa/web/streamlit_app.py --browser.gatherUsageStats=false
