"""Bounded context assembled from the published index snapshot."""

from dataclasses import dataclass
from io import StringIO

from codeqa.domain import Citation, SearchResults, SourceExcerpt, Unit

_PATH_ESCAPES = str.maketrans({"%": "%25", "[": "%5B", "]": "%5D", "\r": "%0D", "\n": "%0A"})
_LINE_ESCAPES = str.maketrans({"\r": r"\r", "\n": r"\n"})


def citation_label(citation: Citation) -> str:
    path = citation.path.translate(_PATH_ESCAPES)
    return f"[{path}:{citation.start}-{citation.end}]"


@dataclass(frozen=True, slots=True)
class SourceContext:
    text: str
    citations: tuple[Citation, ...]


@dataclass(slots=True)
class _Fragment:
    path: str
    start: int
    lines: list[str]
    units: list[tuple[int, Unit]]

    @property
    def best_hit(self) -> tuple[int, Unit]:
        return min(self.units, key=lambda item: item[0])

    def render(self, snapshot_id: str, budget: int, *, start: int) -> tuple[str, Citation] | None:
        ranked_units = sorted(self.units, key=lambda item: item[0])
        rendered_lines: list[str] = []
        lines_size = 0
        result = None
        for line_number, line in enumerate(self.lines[start - self.start :], start):
            visible_units = [
                unit for _, unit in ranked_units if unit.start <= line_number and unit.end >= start
            ]
            citation = Citation(visible_units[0].id, self.path, start, line_number, snapshot_id)
            symbols = ", ".join(f"{unit.qualname} ({unit.id})" for unit in visible_units)
            symbols = symbols.translate(_LINE_ESCAPES)
            header = f"{citation_label(citation)} {symbols}\n"
            numbered_line = f"{line_number} | {line}"
            lines_size += len(numbered_line.encode("utf-8"))
            if len(header.encode("utf-8")) + lines_size > budget:
                break
            rendered_lines.append(numbered_line)
            if line.strip() or result is not None:
                result = (header, citation)
            lines_size += 1  # Newline before any subsequent source line.
        if result is None:
            return None
        header, citation = result
        return header + "\n".join(rendered_lines), citation


def _fragments(results: SearchResults) -> list[_Fragment]:
    by_location = sorted(
        enumerate(hit.unit for hit in results.hits),
        key=lambda item: (item[1].path, item[1].start, item[0]),
    )
    fragments: list[_Fragment] = []
    for rank, unit in by_location:
        if not unit.code.strip():
            continue
        lines = [
            line.removesuffix("\n")
            for line in StringIO(unit.code, newline=None).readlines()[: unit.end - unit.start + 1]
        ]
        if fragments:
            previous = fragments[-1]
            overlap = previous.start + len(previous.lines) - unit.start
            if unit.path == previous.path and overlap >= 0:
                previous.lines.extend(lines[overlap:])
                previous.units.append((rank, unit))
                continue
        fragments.append(_Fragment(unit.path, unit.start, lines, [(rank, unit)]))
    return sorted(fragments, key=lambda fragment: fragment.best_hit[0])


def source_excerpts(
    results: SearchResults, citations: tuple[Citation, ...], *, context_lines: int = 5
) -> tuple[SourceExcerpt, ...]:
    """Keep the cited span and nearby indexed lines, without rereading the repository."""
    fragments = _fragments(results)
    sources = []
    for citation in citations:
        fragment = next(
            (
                item
                for item in fragments
                if item.path == citation.path
                and item.start <= citation.start <= citation.end < item.start + len(item.lines)
            ),
            None,
        )
        if fragment is None or citation.snapshot_id != results.snapshot_id:
            raise ValueError("Citation is not part of the retrieved source snapshot")
        start = max(fragment.start, citation.start - context_lines)
        end = min(fragment.start + len(fragment.lines) - 1, citation.end + context_lines)
        code = "\n".join(fragment.lines[start - fragment.start : end - fragment.start + 1])
        sources.append(SourceExcerpt(citation, start, end, code))
    return tuple(sources)


class ContextBuilder:
    def build(self, results: SearchResults, *, max_tokens: int) -> SourceContext:
        """Budget one token per UTF-8 byte of context, including labels and separators."""
        remaining = max_tokens
        sections: list[str] = []
        citations: list[Citation] = []
        selected: list[_Fragment] = []
        fragments = _fragments(results)
        for index, fragment in enumerate(fragments):
            separator_size = 2 if sections else 0
            available = remaining - separator_size
            budget = available // (len(fragments) - index)
            rendered = fragment.render(results.snapshot_id, budget, start=fragment.start)
            first_line = fragment.best_hit[1].start
            if first_line > fragment.start and (rendered is None or rendered[1].end < first_line):
                rendered = (
                    fragment.render(results.snapshot_id, budget, start=first_line) or rendered
                )
            if rendered is None and available > budget:
                rendered = fragment.render(results.snapshot_id, available, start=first_line)
            if rendered is None:
                continue
            text, citation = rendered
            sections.append(text)
            citations.append(citation)
            selected.append(fragment)
            remaining -= len(text.encode("utf-8")) + separator_size
        for index, fragment in enumerate(selected):
            if remaining <= 0:
                break
            previous_size = len(sections[index].encode("utf-8"))
            expanded = fragment.render(
                results.snapshot_id, previous_size + remaining, start=citations[index].start
            )
            if expanded is not None:
                text, citation = expanded
                remaining -= len(text.encode("utf-8")) - previous_size
                sections[index], citations[index] = text, citation
        return SourceContext("\n\n".join(sections), tuple(citations))
