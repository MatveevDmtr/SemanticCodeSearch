# Проверка рабочей реализации

6 декабря 2026; Python 3.11.2, uv 0.10.3, Linux x86_64.

| Проверка | Результат |
| --- | --- |
| Pytest | **184 passed**, без предупреждений |
| Coverage приложения | **91.51%** с учётом ветвей; порог 70% |
| Строки / ветви | 1792/1909 строк, 429/518 ветвей |
| Ruff lint и format | Пройдены |
| Strict mypy | Без ошибок, 56 исходных файлов |
| uv lock --check --offline | Lock согласован |
| uv build --offline | Wheel и sdist собраны |
| Compose, включая local-models | Синтаксис проверен |
| pre-commit validate-config / bash -n | Пройдены |
| Docker build | Образ собирается; системный Git включён |
| Docker CLI / API smoke | CLI help проходит, health возвращает HTTP 200 |
| Локальные BGE и Qwen | Настоящий index → search → ask через HTTP прошёл |
| Удалённый API через SSH | Models/chat HTTP 200, ответ с 6 проверенными цитатами |
| CodeSearchNet | Реальные 200 запросов / 21 948 кандидатов, три режима поиска |
| Производительность | Три повтора full/incremental с настоящими BGE на 10 300 строках |

Числовые эксперименты: [evaluation.md](evaluation.md),
[experiments/results.json](experiments/results.json).
Веса, данные, подробные rankings, ответы и логи остаются в игнорируемых каталогах.

## Что покрывают тесты

- AST: вложенные классы/функции, async, decorators, сигнатуры, Unicode/кодировки,
  повторные имена, строки, ошибки синтаксиса и консервативные call edges.
- Reader: working tree/commit/staged, вложенные `.gitignore`, tracked ignored files,
  symlink/выход за корень, секреты, бинарные/большие файлы, недоступные ревизии.
- Git/index: rename/delete, исчезнувшая функция, no-op, новые fingerprints,
  изменение size policy, staged/dirty различия, Git replace refs, reuse векторов.
- LanceDB: persistence, пустые наборы, частичная/полная замена, rollback при ошибке,
  stale writer, pinned старый reader, некорректные metadata/векторы.
- HTTP: batch order/count, invalid JSON/index/dimensions/числа, нулевые/underflow
  векторы, 4xx/429/5xx/timeout, bounded retry, безопасные ошибки и закрытие клиентов.
- Поиск: BM25, raw/compound/qualified identifiers, RRF, limits, query-only prefix,
  отсутствие ошибочного exact-приоритета обычных слов и сохранение места для запроса.
- Ответы: overlap/обрезка/Unicode budget, pinned snapshot, отказ без доказательств,
  неизвестные ссылки, корректные поддиапазоны и запрет ссылок за пределы контекста.
- Интерфейсы: реальные CLI-workflows, изоляция evaluation-индекса, API 200/400/404/
  409/422/502/503, повреждённая JSON-конфигурация, Streamlit AppTest/MockTransport.
- Менеджер моделей: запуск/остановка фиктивного процесса, повторный start,
  отсутствие файлов и защита от завершения чужого процесса по старому PID.

Покрытие относится к `src/codeqa`; заглушек бизнес-методов больше нет. Protocol
и `__main__` guards не являются бизнес-логикой. Автономные тесты блокируют внешнюю
сеть общей mock-фикстурой и не требуют серверов моделей. Live smoke/эксперименты
выполнены отдельно, с настоящими локальными процессами и SSH-туннелем.

В песочнице этого окружения asyncio cross-thread wakeup и LanceDB Rust init
зависали даже в минимальном воспроизведении. Тесты с локальными сокетами/нативной
БД запускались вне этого ограничения; сетевой запрет внутри pytest сохранялся.

## Исправления по результатам проверок

Независимая проверка выявила регрессии в size-policy fingerprint, согласованности
Git diff и blobs при replace refs, false exact subwords, float32 underflow и
обрезке query prefix. Они воспроизведены тестами и исправлены. Реальная удалённая
модель показала необходимость проверять валидные поддиапазоны строк; добавлены
положительные/отрицательные тесты. Docker smoke обнаружил отсутствие Git в slim
образе; Dockerfile исправлен и запуск перепроверен.

Тесты не доказывают отсутствие всех ошибок и не заменяют независимую оценку
фактической корректности LLM-ответов. GPU-режим, контекст по графу вызовов и
автоматический GC индекса не входят в подтверждённые сценарии.
