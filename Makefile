.PHONY: install check demo stop api web

install:
	uv sync --locked --all-extras
	uv run --locked pre-commit install

check:
	uv run --locked ruff check .
	uv run --locked ruff format --check .
	uv run --locked mypy
	uv run --locked --extra web pytest

demo:
	docker compose up --build

stop:
	docker compose down

api:
	uv run --locked codeqa serve

web:
	uv run --locked --extra web streamlit run src/codeqa/web/streamlit_app.py --browser.gatherUsageStats=false
