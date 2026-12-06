# SemanticCodeSearch

Поиск по Python-репозиторию и ответы на вопросы вроде «где обрабатывается
тайм-аут запроса?» со ссылками на файл и строки. Поддерживаются AST-разбиение,
эмбеддинги через HTTP, LanceDB, BM25, точные идентификаторы и инкрементальное
обновление по Git. Общие сервисы используются из Typer CLI, FastAPI и Streamlit.

Реализация протестирована с настоящими локальными BGE-small и Qwen2.5-Coder-1.5B,
а также с удалённой моделью через SSH. Автономные тесты не требуют весов или сети.

## Запуск

Нужны Python 3.11–3.13, Git и [uv](https://docs.astral.sh/uv/). Проверки выполняются
на Python 3.11. Для локальных CPU-моделей нужен llama.cpp; веса скачиваются отдельно.

```bash
uv sync --locked --all-extras
cp .env.example .env             # только если своего .env ещё нет
uv run --locked pre-commit install
```

Настройте в `.env` URL и alias двух OpenAI-совместимых API. Базовые URL включают
`/v1`. Внутри приложения модели вызываются исключительно через `/v1/embeddings`
и `/v1/chat/completions`; Transformers/PyTorch и прямого инференса нет.

Для выбранных локальных моделей подготовлены запуск, остановка и проверка:

```bash
uv run --locked --env-file .env python scripts/local_models.py start all
uv run --locked --env-file .env python scripts/local_models.py status
uv run --locked --env-file .env python scripts/local_models.py stop all
```

Менеджер нативных процессов рассчитан на Linux; по умолчанию используется
`.local/llama/llama-server`, веса находятся в `models/`. При повторном запуске он
проверяет собственный PID, при остановке проверяет его идентичность. Установка
llama.cpp, источники и контрольные суммы весов: [docs/model-serving.md](docs/model-serving.md).

**Демонстрация основных сценариев одной командой после подготовки весов:**

```bash
make demo-local
```

Команда запускает CPU-серверы и выполняет `index → search → ask` на небольшом
изолированном Git-репозитории из [examples/network_client.py](examples/network_client.py).
Результат — JSON с фрагментами исходника и проверенными цитатами. Демонстрация
не изменяет историю основного репозитория. Без Make: последовательно выполните
команду `start all` выше и `uv run --locked --extra index python scripts/demo.py`.

Для своего репозитория:

```bash
uv run --locked codeqa index /path/to/repository
uv run --locked codeqa search "retry on timeout" --limit 5
uv run --locked codeqa search "request_with_retry" --mode hybrid
uv run --locked codeqa search "request timeout handling" --mode vector
uv run --locked codeqa ask "Where is request timeout handled?"
```

По умолчанию индексируется **HEAD**, а не незафиксированные файлы.

```bash
uv run --locked codeqa index . --revision HEAD~1
uv run --locked codeqa index . --full
uv run --locked codeqa index . --staged
uv run --locked codeqa --index-dir .codeqa/another-index index /another/repository
uv run --locked codeqa --env-file .env.remote ask "Where is timeout handled?"
```

Глобальные `--env-file` и `--index-dir` ставятся **перед** именем команды.
`--staged` читает неизменяемое дерево staged blobs и не включает unstaged-правки;
его нельзя сочетать с `--full`/`--revision`. Каждому репозиторию нужен свой каталог
индекса. Смена модели, версии весов или правил представления вызывает rebuild.

## Веб и Docker

Запустить в двух терминалах:

```bash
uv run --locked codeqa serve
uv run --locked --extra web streamlit run src/codeqa/web/streamlit_app.py --browser.gatherUsageStats=false
```

Веб: <http://localhost:8501>; API/OpenAPI: <http://localhost:8000/docs>.
Поиск показывает подсвеченный код, исходный диапазон строк и snapshot ID.
Ответы содержат только ссылки на строки, переданные модели. Если доказательств
нет, возвращается отказ; неизвестные цитаты отклоняются. Проверка диапазона
подтверждает наличие строк, а не логическую истинность каждого утверждения LLM.

```bash
docker compose up --build
```

Это запуск API и веба. Без настроек/индекса интерфейсы объясняют, что нужно
настроить и проиндексировать. Health имеет статусы `unconfigured`, `unindexed`,
`ready`, `incompatible`; он проверяет состояние индекса, не вызывает LLM.
Контейнеры работают непривилегированным пользователем; системный Git включён.
Модели и исходные репозитории не копируются в образ.

CPU-модели можно поднять в общей Compose-сети:

```bash
CODEQA_DOCKER_EMBEDDING_BASE_URL=http://embeddings:8080/v1 \
CODEQA_DOCKER_CHAT_BASE_URL=http://chat:8080/v1 \
docker compose --profile local-models up --build
```

Предварительно остановите нативные серверы, занимающие порты 8081/8082.
После запуска, в другом терминале, можно индексировать read-only репозиторий:

```bash
docker compose run --rm --volume "$PWD:/repository:ro" api codeqa index /repository
```

При этом API-сервис и одноразовый индексатор должны использовать одинаковые
`CODEQA_DOCKER_*` URL. Том `index-data` общий; для другой копии/точки монтирования
репозитория используйте отдельный том/индекс. Без профиля API обращается к
`host.docker.internal`; loopback-сервер хоста на Linux по этому адресу недоступен,
поэтому предпочтительна общая Compose-сеть. Порты публикуются только на loopback.

## Архитектура

```mermaid
flowchart LR
    Git[Git HEAD / revision / staged tree] --> Parse[AST / Markdown / configs]
    Parse --> Index[Hashes and incremental indexing]
    Index --> Emb[OpenAI embeddings HTTP API]
    Index --> DB[(Immutable LanceDB generations)]
    CLI[CLI] --> Search[Vector + BM25 + identifiers / RRF]
    Web[Streamlit] --> API[FastAPI]
    API --> Search
    Search --> Emb
    Search --> DB
    Search --> Context[Numbered snapshot excerpts]
    Context --> Chat[OpenAI chat HTTP API]
    Chat --> Answer[Answer + verified source ranges]
```

| Пакет | Назначение |
| --- | --- |
| `parse/` | Безопасное чтение Git blobs/файлов, вложенные `.gitignore`, AST и секции документов |
| `models/` | HTTP-клиенты: таймауты, ограниченные повторы, проверка ответов и размерности |
| `index/` | Представление Unit, хеши, Git diff, reuse векторов, атомарная публикация LanceDB |
| `search/` | Cosine retrieval, BM25, явные идентификаторы, слияние рангов |
| `answer/` | Бюджет контекста, номера строк, отказ без доказательств, проверка цитат |
| `evaluation/` | CodeSearchNet, MRR/Recall, сравнение полного и частичного индексов |
| `web/` | FastAPI и HTTP-клиент/интерфейс Streamlit |
| `application.py` | Сборка сервисов и время жизни HTTP-клиентов |

`Unit` хранит полный исходник, qualname, сигнатуру, docstring и включительные
номера строк с 1. Класс векторизуется именем, документацией, полями и сигнатурами
методов; методы/функции — с ограниченным телом. Исходники не импортируются и
не исполняются. Markdown делится по заголовкам вне code fences, TOML/INI — по
секциям; YAML/JSON сохраняются целиком в пределах лимита файла.

LanceDB встроена: для целевых 10–50 тысяч строк отдельный сервер БД не нужен.
BM25/идентификаторы рассчитываются в памяти и кешируются на поколение. Писатель
строит новую таблицу и атомарно меняет указатель после успешного завершения.
Читатель закрепляет одну версию на все ветки поиска. Неудачная индексация не
портит старый индекс, конфликт писателей отклоняется. Ссылки относятся к
сохранённому снимку, даже если рабочее дерево уже изменилось.

Точный приоритет получают запросы-символы, snake_case/CamelCase, квалифицированные
имена и имена в обратных кавычках. Обычные слова предложения участвуют в BM25.
Извлечение кандидатов графа вызовов доступно через `PythonParser.calls()`;
автоматическое расширение LLM-контекста графом пока не включено.
Подробности: [docs/architecture.md](docs/architecture.md).

## Модели и приватность

| Профиль | Эмбеддинги | Ответы |
| --- | --- | --- |
| Локальный CPU | BAAI/bge-small-en-v1.5, GGUF F16, 384 измерения | Qwen2.5-Coder-1.5B-Instruct, GGUF Q4_K_M |
| Удалённый | Можно оставить локальные BGE | Любой совместимый API, включая Qwen-27B, через SSH |

Компактный BGE выбран для ограниченных ресурсов; превосходство над jina-code
не утверждается — такое сравнение ещё не проводилось. Идентификатор модели
на сервере задаётся окружением. Для специальных параметров провайдера есть
`CODEQA_CHAT_EXTRA_BODY` (JSON); менять `model`/`messages` через него нельзя.

SSH использует личный alias из `~/.ssh/config`; детали подключения приложению
не нужны. Создайте приватный профиль, затем в отдельном терминале:

```bash
uv run --env-file .env.remote bash scripts/ssh-tunnel.sh
```

Реальные URL, alias, ключи, SSH-конфигурация и результаты запросов остаются в
игнорируемых `.env*`, `.local/`, `results/`. Публичный `.env.example` содержит
только безопасные примеры. Docker build context задан разрешающим списком.
Не публикуйте `docker compose config` с настоящими ключами; проверяйте через
`docker compose config --quiet`. Подробности: [docs/model-serving.md](docs/model-serving.md).

## Измеренное качество

CodeSearchNet **Python test**: 200 запросов, seed 42, 21 948 кандидатов из 22 176
исходных строк. Из индексируемого кода удалены docstrings и комментарии.
Запросы взяты из документации; положительный пример — связанная с ней функция.
Одинаковый корпус, модель и cutoff=10 для всех вариантов.

| Метод | MRR@10 | Recall@10 |
| --- | ---: | ---: |
| BM25 | 0.5867 | 0.7650 |
| BGE vector | **0.7716** | **0.9050** |
| Hybrid: RRF + явные идентификаторы | 0.6070 | 0.7700 |

На этой выборке **vector лучше hybrid** для английских естественных запросов;
в CLI его можно выбрать `--mode vector`. Гибридный режим сохраняет явный
приоритет запрошенных символов. Это пилотное измерение на небольшой выборке,
а не гарантия качества для всех репозиториев или русского языка.

Производительность: синтетический Python-репозиторий **10 300 строк, 100 файлов,
200 Unit**, изменение одной функции; настоящие BGE через HTTP, CPU i5-11300H,
2 потока, прогретая модель, три независимых повтора:

| Индексация | Медиана |
| --- | ---: |
| Полная | 19.237 с |
| Частичная | 0.215 с |
| Ускорение | 89.3× |

Полный и частичный результаты сверяются по Unit/хешам. Эти времена относятся
к синтетическому примеру с одним изменением; они не экстраполируются на все Git diff.
Параметры, контрольные суммы и протокол: [docs/evaluation.md](docs/evaluation.md),
[docs/experiments/results.json](docs/experiments/results.json).

Воспроизведение на локальном Python test JSONL/JSONL.GZ:

```bash
uv run --locked codeqa evaluate data/codesearchnet/python_test.jsonl.gz \
  --sample-size 200 --seed 42 --cutoff 10 --output results/evaluation.json
uv run --locked codeqa benchmark --repository /path/to/repository \
  --base COMMIT_A --target COMMIT_B --repeats 3 --output results/performance.json
```

Оценка использует отдельный каталог внутри `index_dir/evaluation/`; пользовательский
индекс не заменяется. Исходные данные и детальные rankings не коммитятся.

## Тестирование и ограничения

```bash
make check
uv build
```

Pytest проверяет AST/границы строк, Git snapshots/rename/delete/staged, `.gitignore`,
symlink и секреты, реальную LanceDB, сбой публикации/конфликт писателей, BM25/RRF,
ответы HTTP через MockTransport, malformed JSON/векторы, retry, цитаты/бюджеты,
CLI/API и Streamlit через AppTest. Внешняя сеть блокируется общей mock-фикстурой.
Порог branch coverage — 70%; измеренные результаты — [docs/verification.md](docs/verification.md).
GitHub Actions выполняет те же проверки, wheel/sdist и Docker build + smoke.

Pre-commit проверяет Ruff, strict mypy и тесты. Рабочий хук staged-индексации
оставлен **opt-in**, чтобы коммит не требовал запущенной модели:

```bash
uv run --locked pre-commit run codeqa-index --hook-stage manual
```

Для автоматического запуска поменяйте `stages: [manual]` на `stages: [pre-commit]`
у `codeqa-index`. Индекс не добавляется в Git. JSON-логи приложения и API идут
в stderr, результаты CLI — JSON в stdout. Вывод сторонних процессов llama.cpp
и Streamlit хранится/показывается их собственным способом.

Известные ограничения:

- BGE-small-en ориентирован на английский; русский поиск отдельно не оценивался.
- Бюджет эмбеддингов/контекста консервативно оценивается по UTF-8 байтам. Это
  предотвращает переполнение BGE, но использует не всё реальное токенное окно.
- AST-граф не разрешает все динамические вызовы; сканирование не следует symlink.
- Обычная индексация требует Git и читает коммиты. Максимум файла по умолчанию 1 МиБ.
- Предыдущие поколения остаются на диске для читателей; автоматического GC нет.
- API не имеет встроенной авторизации; по умолчанию доступен только на loopback.
- Нативный менеджер процессов использует Linux `/proc`/pidfd; на других ОС запускайте
  отдельный совместимый HTTP-сервер или Docker-профиль.
- Локально проверен CPU-режим. GPU-offload требует подходящего llama.cpp и проверки
  VRAM. Для небольшой GPU режим не обязателен.
- Ориентир: 8 ГБ RAM для отдельного запуска, 6–8 ГБ свободного диска для разработки
  с весами/образами/данными. Совместная работа с другими тяжёлыми программами увеличивает требования.
