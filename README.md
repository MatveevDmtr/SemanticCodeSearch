# SemanticCodeSearch

Инструмент для поиска по Python-репозиторию: «где обрабатывается тайм-аут запроса?»
Результат будущей реализации — подходящие функции и методы, а также ответ модели
со ссылками на файл и строки. Целевой размер репозитория: 10–50 тысяч строк
(`httpx`, `rich`, `typer`, `fastapi`, `requests`).

**Текущий статус: каркас.** Определены основные классы, типы и границы компонентов.
Работают CLI help, проверка конфигурации, JSON-логирование, FastAPI health/OpenAPI
и стартовая страница Streamlit. Парсер, индексация, поиск, HTTP-вызовы моделей,
генерация ответов, оценка и обновление индекса из Git **ещё не реализованы**.
Их методы явно выбрасывают `FeatureNotImplementedError`; CLI завершает команды
с кодом 2, HTTP-маршруты поиска и ответа возвращают 501.

## Быстрый запуск

Для демонстрации каркаса достаточно Docker с Compose v2:

```bash
docker compose up --build
```

- Веб: <http://localhost:8501> — форма с пояснением текущего статуса.
- API: <http://localhost:8000/docs> — схемы запросов и будущих ответов.
- Health: <http://localhost:8000/health> — `status: scaffold`, не готовность поиска.

Модели и `.env` для этой демонстрации не нужны. При первом запуске требуется
интернет для базовых образов и Python-зависимостей. Остановка:
`docker compose down`; именованный том индекса сохраняется.

Для разработки нужны Python 3.11–3.13, [uv](https://docs.astral.sh/uv/), Git;
для SSH-профиля — клиент OpenSSH. Основная проверяемая версия — Python 3.11.

```bash
cp .env.example .env
uv sync --locked --all-extras
uv run --locked pre-commit install
uv run --locked codeqa --help
```

Без активации virtualenv доступны команды:

```bash
uv run --locked codeqa index .
uv run --locked codeqa index . --full
uv run --locked codeqa index . --revision HEAD~1
uv run --locked codeqa search "retry on timeout" --limit 5
uv run --locked codeqa ask "Где обрабатывается тайм-аут запроса?"
uv run --locked codeqa evaluate data/python_test.jsonl --sample-size 200 --seed 42
uv run --locked codeqa benchmark --base HEAD~1 --target HEAD --repeats 3
```

Эти команды пока подтверждают отсутствие реализации. Для локального запуска
интерфейсов в двух терминалах:

```bash
uv run --locked codeqa serve
uv run --locked --extra web streamlit run src/codeqa/web/streamlit_app.py --browser.gatherUsageStats=false
```

`make install`, `make check`, `make demo`, `make api`, `make web` — сокращения
для тех же операций. В Windows можно использовать приведённые команды без Make.

## Архитектура

Диаграмма описывает целевую реализацию; сейчас связи закреплены контрактами.

```mermaid
flowchart LR
    Repo[Python / Markdown / configs] --> Parse[parse: AST + sections]
    Git[Git revisions / diff] --> Index[index: hashes + incremental updates]
    Parse --> Index
    Index --> Emb[Embeddings HTTP API]
    Index --> DB[(LanceDB + manifest)]
    CLI[Typer CLI] --> Search[search: vector + lexical + identifiers]
    API[FastAPI] --> Search
    Web[Streamlit] --> API
    Search --> DB
    Search --> Emb
    Search --> Context[answer: numbered source context]
    Context --> Chat[Chat completions HTTP API]
    Chat --> Answer[Answer + file / line citations]
```

```text
src/codeqa/
  domain.py             Unit, SearchHit, SearchResults, Citation, Answer, CallEdge
  config.py             Settings из окружения / .env
  logging.py            JSON-логи в stderr
  cli.py                Typer-команды
  parse/
    repository.py       RepositoryReader: обход и чтение снимков
    python.py           PythonParser: AST и кандидаты графа вызовов
    documents.py        DocumentParser: Markdown и конфиги
  models/
    base.py             протоколы EmbeddingClient / ChatClient
    http.py             OpenAIEmbeddingClient / OpenAIChatClient
  index/
    schema.py           IndexedUnit, IndexManifest, IndexUpdate, IndexReport
    representation.py   to_text: отдельное представление для эмбеддинга
    store.py            IndexStore, закреплённый IndexReadView и LanceDB-адаптеры
    git.py              GitHistory и ChangeSet
    service.py          RepositoryIndexer
  search/hybrid.py      HybridSearcher
  answer/
    context.py          ContextBuilder и SourceContext
    service.py          AnswerService
  evaluation/runner.py  CodeSearchNetReader, RetrievalEvaluator, IndexingBenchmark
  web/
    schemas.py          входные и выходные HTTP-схемы
    api.py              фабрика FastAPI
    streamlit_app.py    веб-каркас
tests/                  инфраструктурные тесты и общие фикстуры
docs/                   решения, оценка, этапы реализации
scripts/ssh-tunnel.sh    универсальный SSH-туннель
```

Выбрана встроенная **LanceDB**: для указанного масштаба отдельный сервер БД
не обязателен. Адаптер закрыт протоколом `IndexStore`; CLI и веб не зависят
от формата хранения. Пакет `index` устанавливается через extra `index`;
`web` добавляет Streamlit. Ни один импорт не открывает БД и не загружает модели.

`Unit` хранит полный исходный текст, квалифицированное имя, сигнатуру, docstring
и включительные номера строк, начиная с 1. Пути — относительно корня репозитория,
с `/` как разделителем. Пример ID: `httpx/_client.py::Client._merge_headers`.
В эмбеддинг класса должны попадать имя, документация, поля и сигнатуры методов
без тел; функции и методы получают тело с отдельным ограничением по токенам.

Гибридный поиск должен объединять векторную и лексическую выдачу через RRF,
выделять точные идентификаторы и возвращать по умолчанию пять Unit. Контекст
собирается из сохранённого снимка, содержит номера строк и ограничивается
бюджетом модели. Граф вызовов — дополнительный контекст, не доказательство
вызова при динамической диспетчеризации Python.

Правила Git-снимков, удаления старых Unit, версии эмбеддингов и атомарной
публикации индекса: [docs/architecture.md](docs/architecture.md).

## Модели и развёртывание

Приложение будет обращаться к моделям **только по HTTP**:
`POST /v1/embeddings` и `POST /v1/chat/completions`. Базовый URL включает `/v1`.
URL, ключи и имена моделей задаются окружением. Прямых вызовов Transformers,
PyTorch, llama-cpp-python или загрузки весов внутри приложения нет.
В этом каркасе сами HTTP-вызовы также оставлены заглушками.

Локальный профиль выбран в пользу доступности CPU:

| Назначение | Модель | Решение |
| --- | --- | --- |
| Эмбеддинги | BAAI/bge-small-en-v1.5 | 384 измерения, до 512 токенов, отдельный HTTP-сервер |
| Ответы | Qwen2.5-Coder-1.5B-Instruct | GGUF Q4_K_M, llama.cpp, контекст 4096 токенов |
| Удалённые ответы | Qwen-27B, точный alias сервера | Тот же HTTP-контракт через SSH |

BGE-small выбран как компактная исходная модель, а не как победитель по качеству
на коде: качество ещё нужно сравнить с jina-code на CodeSearchNet.
Для BGE инструкция применяется только к запросу; шаблон `.env.example` её содержит.
40 строк кода могут превышать 512 токенов, поэтому будущая реализация обязана
проверять фактический бюджет. Источники: [карточка BGE](https://huggingface.co/BAAI/bge-small-en-v1.5),
[официальный Qwen GGUF](https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B-Instruct-GGUF),
[llama.cpp server](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md).

CPU-профиль не требует GPU. Практический ориентир для разработки — 8 ГБ RAM
и несколько ГБ свободного диска; это предварительная оценка, не результат замера.
Задержка ответа зависит от CPU и длины контекста. Для небольшого GPU можно
запустить внешний llama.cpp с частичным offload; точные параметры требуют
данных о VRAM. Qwen 3B можно подключить позже заменой файла и alias в `.env`.

Инструкции запуска двух локальных HTTP-серверов, профиль Compose и подключение
по SSH: [docs/model-serving.md](docs/model-serving.md).

## Проверки и CI

```bash
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked mypy
uv run --locked --extra web pytest
uv build
```

Pytest использует фикстуры, параметризацию и блокирует внешние сетевые соединения
через mock. Проверяются конфигурация, скрытие ключей, CLI, health, 501/422 API,
JSON-логирование и загрузка страницы Streamlit. Тесты алгоритмов добавляются
при реализации соответствующего этапа, а HTTP-модели будут тестироваться через
`httpx.MockTransport`. Реальные LLM не нужны для CI.

Порог покрытия — **70%**. Явные `raise FeatureNotImplementedError` исключены
из расчёта; остальные файлы пакета учитываются. Это покрытие каркаса,
а не подтверждение покрытия отсутствующей бизнес-логики. По мере реализации
тела методов автоматически попадут под тот же порог.

GitHub Actions запускает Ruff, strict mypy, pytest, сборку wheel/sdist,
проверку Compose, сборку Docker-образа и smoke-проверку health/CLI в образе.
Образ не публикуется автоматически; доступ к моделям и SSH не требуется.
JSON-логи приложения и сервера API идут в stderr; `print` запрещён Ruff T20.
Обычный вывод стороннего инструментария и Streamlit не преобразуется в JSON.
Нельзя логировать настройки целиком, тела исходников, запросы HTTP или ключи.

Pre-commit проверяет форматирование, линтинг, типы и тесты. Хук `codeqa-index`
подготовлен как **manual** и пока завершится ошибкой отсутствия реализации:

```bash
uv run --locked pre-commit run codeqa-index --hook-stage manual
```

После реализации `index_staged()` его можно включить на стадии `pre-commit`.
Хук должен читать именно staged blobs; он не должен добавлять индекс в коммит.

## Оценка и ограничения

Результаты на текущем этапе отсутствуют:

| Эксперимент | Данные | Метрика | Результат |
| --- | --- | --- | --- |
| Лексический baseline | CodeSearchNet Python test, 200 запросов | MRR@10 / Recall@10 | Не измерено |
| Векторный baseline | Тот же набор и корпус | MRR@10 / Recall@10 | Не измерено |
| Гибридный поиск | Тот же набор и корпус | MRR@10 / Recall@10 | Не измерено |
| Полный / частичный индекс | Пара фиксированных Git-коммитов | секунды, ускорение | Не измерено |

Чтобы выполнить итоговое требование проекта о метриках, после реализации нужно
запустить эксперименты и заменить эту таблицу измеренными результатами.
Воспроизводимый протокол: [docs/evaluation.md](docs/evaluation.md).
План дальнейшей реализации: [docs/roadmap.md](docs/roadmap.md).

Другие ограничения:

- BGE-small-en ориентирован на английский. Русский запрос из примера не имеет
  гарантированного качества; основной benchmark — английский, русский проверяется отдельно.
- AST не исполняет код и не разрешает все импорты, monkey patching и динамические вызовы.
- Сначала поддерживаются Python и явно перечисленные форматы документов/конфигов.
- При смене модели, её версии, размерности или представления нужен полный индекс.
- API в каркасе не реализует авторизацию и доступ к произвольным репозиториям;
  Compose публикует интерфейсы только на loopback.
- Репозиторий и веса моделей не включаются в образ. Их лицензии проверяются отдельно.
- Адреса, ключи, alias и SSH-конфигурация пользователя отсутствуют в публичных файлах.
  `.gitignore` не удаляет ранее добавленные секреты из истории Git.

Локальная подготовка не создаёт GitHub-репозиторий и не выполняет push.
