"""Versioned source-to-embedding representation."""

import ast
import keyword
import re
import token
import tokenize
from io import StringIO

from codeqa.domain import Unit
from codeqa.parse.python import definition_signature

VERSION = "2"
_IDENTIFIER = re.compile(r"[^\W\d]\w*", re.UNICODE)
_PYTHON_KINDS = {"class", "function", "method", "module"}
_MAX_BODY_LINES = 40


def to_text(unit: Unit, max_body_lines: int = _MAX_BODY_LINES) -> str:
    """Render source metadata, a bounded body or class members."""
    if type(max_body_lines) is not int or max_body_lines < 0:
        raise ValueError("max_body_lines must be a non-negative integer")

    lines = [f"{unit.path} | {unit.kind} | {unit.qualname}"]
    if unit.signature:
        lines.append(unit.signature)
    if unit.docstring:
        lines.append(unit.docstring)

    definition = _definition(unit)
    if isinstance(definition, ast.ClassDef):
        lines.extend(_class_members(definition))
    elif unit.kind != "class":
        body = _body(unit, definition)
        lines.extend(body[: min(max_body_lines, _MAX_BODY_LINES)])
    return "\n".join(lines)


def identifiers(unit: Unit) -> tuple[str, ...]:
    """Extract whole source identifiers; lexical splitting belongs to the BM25 branch."""
    names = dict.fromkeys(_IDENTIFIER.findall(f"{unit.path} {unit.qualname}"))
    if unit.qualname:
        names[unit.qualname] = None
    if unit.kind in _PYTHON_KINDS:
        try:
            for item in tokenize.generate_tokens(StringIO(unit.code, newline=None).readline):
                if item.type == token.NAME and not keyword.iskeyword(item.string):
                    names[item.string] = None
        except (SyntaxError, tokenize.TokenError):
            # The qualified definition name remains available for a source fragment.
            pass

    return tuple(names)


def _definition(unit: Unit) -> ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef | None:
    if unit.kind not in {"class", "method", "function"} or not unit.code:
        return None
    # A nested fragment retains its original indentation, including continuation lines.
    indented = unit.code.startswith((" ", "\t", "\f"))
    text = f"if True:\n{unit.code}" if indented else unit.code
    try:
        statements = ast.parse(text).body
    except (SyntaxError, RecursionError, ValueError):
        return None
    if indented and statements and isinstance(statements[0], ast.If):
        statements = statements[0].body
        ast.increment_lineno(statements[0], -1)
    if statements:
        first = statements[0]
        if isinstance(first, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            return first
    return None


def _class_members(node: ast.ClassDef) -> list[str]:
    members = []
    for statement in node.body:
        if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef)):
            members.append(definition_signature(statement))
        elif isinstance(statement, (ast.AnnAssign, ast.Assign)):
            members.append(ast.unparse(statement))
    return members


def _body(unit: Unit, definition: ast.FunctionDef | ast.AsyncFunctionDef | None) -> list[str]:
    lines = StringIO(unit.code, newline="").readlines()
    if definition is not None:
        statements = definition.body
        if ast.get_docstring(definition, clean=False) is not None:
            statements = statements[1:]
        if not statements:
            return []
        first = statements[0]
        lines = lines[first.lineno - 1 :]
        # AST column offsets are in UTF-8 bytes, including for an inline body.
        first_line = lines[0].encode()
        if first_line[: first.col_offset].strip():
            lines[0] = first_line[first.col_offset :].decode()
    return [line.rstrip("\r\n") for line in lines]
