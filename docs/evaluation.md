# Воспроизводимая оценка

6 декабря 2026 выполнены реальные измерения локальных BGE через HTTP.
Полные входы, rankings и кеш эмбеддингов остаются в игнорируемом `results/`;
публичные агрегаты — [experiments/results.json](experiments/results.json).

## CodeSearchNet

Источник: [официальный Python test shard](https://huggingface.co/datasets/code-search-net/code_search_net/resolve/bd0cf261e357a3eb5c8fba490d23ec1a1cd59555/python/test-00000-of-00001.parquet),
revision `bd0cf261e357a3eb5c8fba490d23ec1a1cd59555`.

- Исходный Parquet: 28 744 352 байт, SHA256
  `3167e79ee7f081d825bf97b96d3a6b2d96428b00f6a98125be943384d8afae5f`.
- Локальный JSONL.GZ: 6 415 598 байт, SHA256
  `66d7b768a1f06329c346a877cc02f5850a7a6903f5509b8b38aac516e64fa5b9`.
- 22 176 исходных строк → 21 948 корректных уникальных функций; 228 строк
  отброшены после разбора/нормализации. 691 повтор документации исключён
  из выбора запросов; соответствующий код остаётся в candidate corpus.
- Выбрано 200 запросов без возвращения, Python `random.Random(42).sample`.
  Одна связанная функция считается положительным примером запроса.

`CodeSearchNetReader` принимает JSONL, JSONL.GZ или каталог Python test shards.
Поля: `code`, `docstring`, `func_name`, `path`, необязательные `repo`/`url`,
`language`/`partition`. Train/validation файлы не смешиваются с test. Неправильные
строки учитываются как skipped; слишком большая выборка вызывает явную ошибку.

Перед индексацией AST-нормализация удаляет **docstrings из всех вложенных
определений и поля Unit.docstring**, а также комментарии. Нельзя оставлять
запрос буквально в индексируемом тексте. Дедупликация кода идёт после нормализации,
дедупликация документации — по whitespace/casefold. Входные позиции не перемешиваются
до фиксированного выбора запросов. Dataset hash и sampled IDs сохраняются в отчёте.

Во всех трёх режимах корпус один и тот же; выборка относится к запросам, а не
к числу кандидатов. Модель: BAAI/bge-small-en-v1.5, проверенный F16 GGUF,
SHA256 `f0b2fef971e8366438bfd2d9aefea1b0115919389448806d290237f638bae999`.
384 измерения, cosine. До 40 строк тела, затем консервативный бюджет 512 по UTF-8
байтам с резервом двух special tokens. Query-only BGE instruction:
`Represent this sentence for searching relevant passages: `.

BM25: k1=1.2, b=0.75, Unicode words, snake_case/CamelCase terms. Hybrid:
RRF k=60, по 4×limit кандидатов каждой ветки; точный приоритет получают только
явные code identifiers/запросы-символы. Гиперпараметры не оптимизировались на
независимом validation split; это пилотное измерение, использовавшееся при
инженерной проверке. Для итоговых исследовательских выводов нужна новая
независимая выборка и оценка разброса.

| Вариант | MRR@10 | Recall@10 |
| --- | ---: | ---: |
| BM25 | 0.5866508 | 0.765 |
| BGE vector | 0.7716290 | 0.905 |
| Hybrid | 0.6070278 | 0.770 |

`MRR@10 = mean(1/rank)` первого релевантного результата в top-10, иначе 0.
`Recall@10` — доля известных релевантных ID в top-10, усреднённая по запросам;
здесь один положительный ID, поэтому равен HitRate@10. Это не MRR полного
ранжирования. Другие подходящие функции могут оставаться неразмеченными.
Vector на этом наборе лучше hybrid; это отражено в README, а не скрыто за
средним результатом. Качество русского поиска и текста ответов этой метрикой
не измеряется. Сравнения с jina-code пока нет.

Повторить на том же локальном наборе:

```bash
uv run --locked codeqa evaluate data/codesearchnet/python_test.jsonl.gz \
  --sample-size 200 --seed 42 --cutoff 10 --output results/evaluation.json
```

Для преобразования исходного Parquet достаточно установленного PyArrow:

```python
import gzip
import json
from pathlib import Path
import pyarrow.parquet as pq

source = Path("data/python_test.parquet")
with gzip.open("data/python_test.jsonl.gz", "wt", encoding="utf-8") as output:
    for batch in pq.ParquetFile(source).iter_batches(batch_size=256):
        for row in batch.to_pylist():
            output.write(json.dumps(row, ensure_ascii=False) + "\n")
```

Новая упаковка gzip может иметь другой hash из-за заголовка/mtime/сериализации.
Сверяйте upstream hash, число строк/кандидатов, фиксируйте hash своего входного
файла и сохраняйте sampled IDs. Исходные файлы не коммитятся.

## Полная и частичная индексация

Реально измерен детерминированный синтетический Git-репозиторий:
100 Python-файлов × 2 функции, 10 300 строк. Функция содержит сигнатуру, docstring,
48 последовательных сложений и return. Target меняет первое сложение одной
функции в `unit_000.py`; остальные 199 Unit остаются прежними.

Для каждого из трёх повторов создаются независимые временные индексы:

1. Пустой индекс → target; это full measurement.
2. Пустой индекс → base вне таймера.
3. Индекс base → target; это incremental measurement.
4. Сверяются конечные Unit, source hashes и representation hashes.

Модель BGE заранее загружена/прогрета, 2 потока, без GPU. Кеш векторов между
независимыми полными индексами не используется. Внутри частичного обновления
reuse — предусмотренная часть алгоритма. CPU: Intel i5-11300H, 15 GiB RAM,
Linux x86_64, Python 3.11.2, llama.cpp b12921.

| Измерение | Повторы, секунды | Медиана |
| --- | --- | ---: |
| Full | 20.584 / 19.237 / 18.328 | 19.237 |
| Incremental | 0.215 / 0.198 / 0.293 | 0.215 |

Ускорение медиан — **89.3×**. Частичный прогон векторизует одну Unit; полный —
200. Это результат конкретного synthetic diff и оборудования, а не обещание
ускорения для произвольного репозитория. Измерения холодного старта моделей,
пика RAM и GPU-производительности не проводились.

Для настоящего репозитория и своих commit SHA:

```bash
uv run --locked codeqa benchmark --repository /path/to/repository \
  --base COMMIT_A --target COMMIT_B --repeats 3 --output results/performance.json
```

Benchmark закрепляет commit SHA до измерений и сохраняет отчёты каждого повтора.
Он не меняет рабочее дерево, историю или пользовательский индекс. Публикация
нового staged-снимка в обычной индексации создаёт только immutable tree objects.
