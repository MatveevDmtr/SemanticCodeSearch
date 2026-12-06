"""Section-based parsing for Markdown and configuration files."""

import re
from collections import Counter
from collections.abc import Iterator
from io import StringIO
from pathlib import PurePosixPath

from codeqa.domain import Unit, UnitKind

_FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})(.*)$")
_ATX = re.compile(r"^ {0,3}#{1,6}(?:[ \t]+(.*)|$)")
_SETEXT = re.compile(r"^ {0,3}(?:=+|-+)[ \t]*$")
_INI = re.compile(r"^[ \t]*\[([^\]]+)\][ \t]*(?:[;#].*)?$")
_TOML_KEY = r"""(?:[A-Za-z0-9_-]+|"(?:[^"\\]|\\.)*"|'[^']*')"""
_TOML_PATH = rf"{_TOML_KEY}(?:\s*\.\s*{_TOML_KEY})*"
_TOML = re.compile(rf"^\s*\[(?:\[\s*({_TOML_PATH})\s*\]|\s*({_TOML_PATH})\s*)\]\s*(?:#.*)?$")
_TOML_DELIMITER = re.compile(r"""["'#\\]""")
_CONFIG_EXTENSIONS = {".toml", ".ini", ".cfg", ".yaml", ".yml", ".json"}


class DocumentParser:
    def parse(self, path: str, source: str) -> tuple[Unit, ...]:
        """Split format-specific sections and retain whole files for other formats."""
        file = PurePosixPath(path)
        suffix = file.suffix.lower()
        kind: UnitKind = "config" if suffix in _CONFIG_EXTENSIONS else "document"
        lines = StringIO(source, newline="").readlines()

        sections: list[tuple[int, str]] = []
        if suffix == ".md":
            sections = list(_markdown_headings(lines))
        elif suffix == ".toml":
            sections = list(_toml_sections(lines))
        elif suffix in {".ini", ".cfg"}:
            sections = [
                (index, match[1].strip())
                for index, line in enumerate(lines)
                if (match := _INI.fullmatch(line.rstrip("\r\n"))) is not None
            ]
        if not sections or sections[0][0] > 0:
            sections.insert(0, (0, file.stem))

        counts: Counter[str] = Counter()
        names = {name for _, name in sections}
        units = []
        for index, (start, name) in enumerate(sections):
            end = sections[index + 1][0] if index + 1 < len(sections) else len(lines)
            counts[name] += 1
            unique_name = name
            if counts[name] > 1:
                unique_name = f"{name}#{counts[name]}"
                while unique_name in names:
                    counts[name] += 1
                    unique_name = f"{name}#{counts[name]}"
            code = "".join(lines[start:end])
            units.append(
                Unit(
                    f"{path}::{unique_name}",
                    path,
                    name,
                    kind,
                    start + 1,
                    max(1, end),
                    "",
                    None,
                    code,
                )
            )
        return tuple(units)


def _markdown_headings(lines: list[str]) -> Iterator[tuple[int, str]]:
    fence = ""
    paragraph: int | None = None
    for index, line in enumerate(lines):
        line = line.rstrip("\r\n")
        marker = _FENCE.match(line)
        if fence:
            if marker and marker[1].startswith(fence) and not marker[2].strip():
                fence = ""
            continue
        if marker and (marker[1][0] == "~" or "`" not in marker[2]):
            fence = marker[1]
            paragraph = None
            continue
        atx = _ATX.fullmatch(line)
        if atx:
            title = re.sub(r"(?:^|[ \t]+)#+[ \t]*$", "", atx[1] or "").strip()
            yield index, title
            paragraph = None
        elif paragraph is not None and _SETEXT.fullmatch(line):
            yield paragraph, " ".join(text.strip() for text in lines[paragraph:index])
            paragraph = None
        elif not line.strip() or line.startswith(("    ", "\t")):
            paragraph = None
        elif paragraph is None:
            paragraph = index


def _toml_sections(lines: list[str]) -> Iterator[tuple[int, str]]:
    delimiter = ""
    for index, line in enumerate(lines):
        header = _TOML.fullmatch(line.rstrip("\r\n")) if not delimiter else None
        if header:
            yield index, header[1] or header[2]
        else:
            delimiter = _toml_multiline_state(line, delimiter)


def _toml_multiline_state(line: str, delimiter: str) -> str:
    offset = 0
    while match := _TOML_DELIMITER.search(line, offset):
        character = match[0]
        offset = match.end()
        if delimiter:
            if character == "\\" and delimiter.startswith('"'):
                offset += 1
            elif line.startswith(delimiter, match.start()):
                offset = match.start() + len(delimiter)
                if len(delimiter) == 3:
                    while line.startswith(character, offset):
                        offset += 1
                delimiter = ""
        elif character == "#":
            break
        elif character != "\\":
            triple = character * 3
            delimiter = triple if line.startswith(triple, match.start()) else character
            offset = match.start() + len(delimiter)
    return delimiter if len(delimiter) == 3 else ""
