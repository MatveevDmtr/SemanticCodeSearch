# HTTP-серверы моделей

Приложение и инференс — отдельные процессы. Python-код использует только
OpenAI-совместимые HTTP API. Установка и запуск inference runtime не входят в
импорт приложения и не выполняются из запросов API.

## Проверенный локальный профиль

CPU, llama.cpp **b12921 / 08dc1cea9**, 2 потока, без GPU-offload:

| Модель | Файл | Размер | SHA256 |
| --- | --- | ---: | --- |
| BGE-small-en-v1.5 F16 | `bge-small-en-v1.5-f16.gguf` | 67 308 128 байт | `f0b2fef971e8366438bfd2d9aefea1b0115919389448806d290237f638bae999` |
| Qwen2.5-Coder-1.5B-Instruct Q4_K_M | `qwen2.5-coder-1.5b-instruct-q4_k_m.gguf` | 1 117 320 768 байт | `cc324af070c2ecbfd324a30884d2f951a7ff756aba85cb811a6ec436933bb046` |

Источники: [BGE GGUF conversion](https://huggingface.co/CompendiumLabs/bge-small-en-v1.5-gguf),
[оригинальная модель BAAI](https://huggingface.co/BAAI/bge-small-en-v1.5),
[официальный Qwen GGUF](https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B-Instruct-GGUF),
[llama.cpp release](https://github.com/ggml-org/llama.cpp/releases/tag/b12921).
Это проверенный community-конверт BGE; оригинальные веса также можно
конвертировать `convert_hf_to_gguf.py` из llama.cpp в отдельном окружении.

Скачать только нужные файлы, без полных репозиториев весов:

```bash
mkdir -p models .local
curl --fail --location --retry 3 \
  https://huggingface.co/CompendiumLabs/bge-small-en-v1.5-gguf/resolve/main/bge-small-en-v1.5-f16.gguf \
  --output models/bge-small-en-v1.5-f16.gguf
curl --fail --location --retry 3 \
  https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B-Instruct-GGUF/resolve/main/qwen2.5-coder-1.5b-instruct-q4_k_m.gguf \
  --output models/qwen2.5-coder-1.5b-instruct-q4_k_m.gguf
sha256sum models/*.gguf
```

Сравните контрольные суммы с таблицей перед запуском. `main` может измениться;
при несовпадении не используйте файл под старой версией индекса. Веса и бинарники
не коммитятся. Для индекса задайте `CODEQA_EMBEDDING_REVISION` равным SHA256
фактического GGUF. `unversioned` не обнаруживает замену весов автоматически.

Установите готовую CPU-сборку llama.cpp либо соберите её по
[официальной инструкции](https://github.com/ggml-org/llama.cpp/blob/master/docs/build.md).
Нативный менеджер ищет `.local/llama/llama-server`; другой путь задаётся
`CODEQA_LLAMA_SERVER`. Распакуйте всю поставку с библиотеками, а не только executable.

```bash
uv run --locked --env-file .env python scripts/local_models.py start all
uv run --locked --env-file .env python scripts/local_models.py status
uv run --locked --env-file .env python scripts/local_models.py stop all
```

Доступны роли `embedding`, `chat`, `all`. Логи/PID хранятся в `.local/`.
Остановка сверяет PID, start ticks и boot ID, затем использует pidfd;
устаревший файл не приводит к завершению чужого процесса. Этот helper предназначен
для Linux. На других ОС запустите сервер самостоятельно или используйте Docker.

Эквивалентные ручные команды:

```bash
llama-server --model models/bge-small-en-v1.5-f16.gguf \
  --alias bge-small-en-v1.5 --embedding --pooling cls \
  --ctx-size 512 --batch-size 512 --ubatch-size 512 \
  --threads 2 --n-gpu-layers 0 --host 127.0.0.1 --port 8081
llama-server --model models/qwen2.5-coder-1.5b-instruct-q4_k_m.gguf \
  --alias qwen2.5-coder-1.5b-instruct --ctx-size 4096 \
  --threads 2 --n-gpu-layers 0 --host 127.0.0.1 --port 8082
```

BGE должен возвращать 384 конечных числа на вход. Префикс
`Represent this sentence for searching relevant passages: ` применяется только
к поисковому запросу, а не к документам. Обрезка резервирует место под сам запрос.
Число строк тела и токенный бюджет — разные ограничения; приложение использует
консервативную верхнюю оценку токенов через UTF-8 байты.

## Docker Compose

### Готовый CPU-образ 0.2.0

Образ приложения `matveevdmtr/semantic-code-search:0.2.0` предназначен для
Linux amd64. Репозиторий Docker Hub приватный; требуется доступ к нему:

```bash
docker login
docker pull matveevdmtr/semantic-code-search:0.2.0
```

Без доступа к приватному репозиторию соберите тот же образ из исходников:

```bash
docker build -t semantic-code-search:cpu .
```

В образе по умолчанию настроены локальные BGE на `127.0.0.1:8081/v1` и
Qwen2.5-Coder-1.5B-Instruct на `127.0.0.1:8082/v1`. Веса и inference runtime
остаются отдельными HTTP-сервисами. После их запуска на Linux запустите API:

```bash
docker run --rm --network host --volume codeqa-cpu-data:/data \
  matveevdmtr/semantic-code-search:0.2.0 \
  codeqa serve --host 127.0.0.1 --port 18000
```

Для своего локально собранного образа замените имя на `semantic-code-search:cpu`.
API доступен на `http://127.0.0.1:18000/docs`. Индекс хранится в томе
`codeqa-cpu-data`, по пути `/data/index`. Репозиторий индексируется отдельной
CLI-командой с тем же томом и read-only-монтированием исходников, как ниже.
Приватные `.env`, настройки SSH и ключи в образ не копируются и при этом запуске
контейнеру не передаются. Ключи локальным API не требуются.

### Все сервисы в Compose

После подготовки весов и `.env`:

```bash
CODEQA_DOCKER_EMBEDDING_BASE_URL=http://embeddings:8080/v1 \
CODEQA_DOCKER_CHAT_BASE_URL=http://chat:8080/v1 \
docker compose --profile local-models up --build
```

Перед этим остановите нативные серверы на тех же портах. Веса монтируются
read-only, GPU не требуется. `CODEQA_LLAMA_IMAGE` позволяет закрепить tag/digest
llama.cpp-образа. По умолчанию upstream-тег `:server` изменяем; проверка нативной
сборки не заменяет проверку произвольного нового образа.

Без профиля API использует `host.docker.internal`. Loopback-only сервер хоста
на Linux по gateway-адресу недоступен; используйте общую Compose-сеть или
доступный контейнеру адрес. Не открывайте локальный inference API во внешнюю сеть.

## Удалённая модель через SSH

В личном `~/.ssh/config` настройте alias. Адрес, логин, ключи и параметры
подключения остаются в личной конфигурации, не в исходниках проекта.

В игнорируемой `.env.remote` задайте:

- `CODEQA_SSH_HOST_ALIAS` — свой alias OpenSSH;
- `CODEQA_SSH_LOCAL_PORT` — свободный локальный порт;
- `CODEQA_SSH_TARGET_HOST` / `CODEQA_SSH_TARGET_PORT` — адрес HTTP API,
  доступный с SSH-сервера;
- `CODEQA_CHAT_BASE_URL` — `http://127.0.0.1:<локальный порт>/v1`;
- `CODEQA_CHAT_MODEL` — фактический model ID из `/v1/models`;
- `CODEQA_CHAT_API_KEY` — ключ, если требуется API.

Для модели с большим контекстным окном можно задать в `.env.remote`
`CODEQA_CONTEXT_MAX_TOKENS=16384`. Это консервативный бюджет исходников: приложение
считает каждый байт UTF-8 за один токен. Реальный текст обычно занимает меньше
токенов; дополнительно нужны место для вопроса, инструкций и ответа. Значение
выбирайте с учётом окна сервера. По умолчанию используется значение 4096; для
длинных функций локальный бюджет можно увеличить до 8192, если запрос помещается
в окно модели. Это не меняет размер окна сервера и не требует переиндексации.
При переключении моделей в вебе у каждого профиля свой бюджет контекста.

Остальные настройки, включая локальные BGE, можно скопировать из `.env.example`.
В отдельном терминале:

```bash
uv run --env-file .env.remote bash scripts/ssh-tunnel.sh
```

Затем:

```bash
uv run --locked codeqa --env-file .env.remote ask "Where is request timeout handled?"
```

API проверен запросами `/v1/models` и `/v1/chat/completions`, затем настоящим
ответом со ссылками на индекс. Для reasoning-моделей сервер может поддерживать
отключение thinking через настройки шаблона. Они передаются без изменений кода:

```dotenv
CODEQA_CHAT_EXTRA_BODY='{"chat_template_kwargs":{"enable_thinking":false}}'
```

Это параметр сервера, а не универсальное требование OpenAI API. Сначала
проверьте поддержку у своего провайдера. Имена моделей не определяются по числу
параметров: описания «Qwen-27B» недостаточно для определения served ID.

Туннель слушает только loopback и не отключает проверку ключа хоста.
Скрипт не меняет SSH config и не запускает модель удалённо. Он читает окружение;
`.env` загружается `uv`, без `source/eval`. Для SSH-профиля удобнее CLI/API на хосте:
контейнер не видит loopback-туннель хоста по своему `127.0.0.1`.

`.env*` кроме шаблона, `.ssh/`, `private/`, `models/`, `.local/` и `results/`
игнорируются Git и не попадают в Docker build context. Проверка `.gitignore`
не удаляет секреты, ранее добавленные в историю.
