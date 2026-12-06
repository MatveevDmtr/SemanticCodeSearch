# Implementation Plan

**Goal:** Полный рабочий сценарий index → search → ask через CLI/API/web.

**Spec:** `docs/superpowers/specs/2026-12-06-implementation-design.md`.

**Architecture:** Общие синхронные сервисы, встроенный LanceDB, pinned snapshots,
HTTP-only модельные адаптеры. Независимые пакеты реализуются с отдельными тестами.

## Global Constraints

- Python >=3.11,<3.14; uv.lock, Ruff, strict mypy, pytest с branch coverage >=70%.
- Модели вызываются только по OpenAI-compatible HTTP API; URL/model/keys из окружения.
- Не читать личный SSH config, не копировать сведения о сервере, не делать push.
- Не публиковать частичный индекс, не смешивать поколения поиска/цитат.
- Тесты не требуют моделей; реальные метрики не подменять mock-результатами.

## Tasks

- [x] AST, документы, repository reader, renderer и граничные тесты.
- [x] LanceDB snapshots, BM25/identifier retrieval, RRF и интеграционные тесты.
- [x] Контекст, ответы с цитатами, CodeSearchNet reader/метрики и тесты.
- [x] HTTP-клиенты, Git diff, index orchestration, composition root и тесты.
- [x] CLI/API/Streamlit, evaluation/benchmark команды, Docker/demo и end-to-end.
- [x] Общий прогон, ревью, исправления, документация и проверка упаковки.

## Review Focus

Публикация индекса при ошибке; смена модели и renderer; staged/HEAD различия;
секреты в ошибках; docstring leakage в оценке; ссылки на сохранённый снимок;
сценарии недоступной модели и отсутствующего индекса.

## Execution notes

Независимые задачи 1–3 делегируются по `dispatching-parallel-agents` с непересекающимися
файлами. Общие доменные типы меняет основной исполнитель. Задачи 4–6 интегрируют
результаты в текущем чистом рабочем каталоге пользователя; дополнительный worktree
не создаётся, чтобы результат оставался доступен по указанному пути.
