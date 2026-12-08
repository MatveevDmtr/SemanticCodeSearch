"""Terminal views; machine-readable serialization stays in the CLI boundary."""

from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from codeqa.domain import Answer, SearchResults
from codeqa.index.schema import IndexReport

console = Console()


def show_index(report: IndexReport) -> None:
    table = Table(title="Индекс обновлён", box=None, padding=(0, 2))
    table.add_column("Файлы", justify="right")
    table.add_column("Новые векторы", justify="right")
    table.add_column("Повторно использованы", justify="right")
    table.add_column("Пропущены", justify="right")
    table.add_column("Время", justify="right")
    table.add_row(
        str(report.files_processed),
        str(report.units_embedded),
        str(report.units_reused),
        str(report.files_skipped),
        f"{report.elapsed_seconds:.2f} сек.",
    )
    console.print(table)


def show_search(results: SearchResults) -> None:
    if not results.hits:
        console.print("Совпадений не найдено.")
        return
    table = Table(title="Результаты поиска", box=None, padding=(0, 1), expand=True)
    table.add_column("№", style="dim", width=3)
    table.add_column("Символ", style="bold", ratio=1)
    table.add_column("Файл и строки", ratio=2)
    for rank, hit in enumerate(results.hits, 1):
        unit = hit.unit
        table.add_row(str(rank), Text(unit.qualname), Text(f"{unit.path}:{unit.start}-{unit.end}"))
    console.print(table)


def show_answer(answer: Answer) -> None:
    console.print(Panel(Markdown(answer.text), title="Ответ", border_style="blue", padding=(1, 2)))
    if answer.citations:
        sources = Table(title="Источники", box=None, padding=(0, 1))
        sources.add_column("Файл и строки", style="cyan")
        for citation in answer.citations:
            sources.add_row(Text(f"{citation.path}:{citation.start}-{citation.end}"))
        console.print(sources)
    if answer.snapshot_id:
        console.print(Text(f"Снимок: {answer.snapshot_id}", style="dim"))
