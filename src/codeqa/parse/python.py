"""Python syntax extraction without importing or executing indexed code."""

from __future__ import annotations

import ast
from collections import Counter
from dataclasses import dataclass, field
from io import StringIO
from pathlib import PurePosixPath

from codeqa.domain import CallEdge, Unit, UnitKind
from codeqa.errors import SourceParseError

Definition = ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef


def definition_signature(node: Definition) -> str:
    type_params: list[ast.AST] = getattr(node, "type_params", [])
    parameters = f"[{', '.join(map(ast.unparse, type_params))}]" if type_params else ""
    name = f"{node.name}{parameters}"
    if isinstance(node, ast.ClassDef):
        bases = ", ".join(map(ast.unparse, [*node.bases, *node.keywords]))
        return f"class {name}({bases})" if bases else f"class {name}"

    prefix = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
    result = f" -> {ast.unparse(node.returns)}" if node.returns is not None else ""
    return f"{prefix} {name}({ast.unparse(node.args)}){result}"


class PythonParser:
    def parse(self, path: str, source: str) -> tuple[Unit, ...]:
        """Extract nested definitions with inclusive source ranges and original indentation."""
        tree, collector = _collect(path, source)
        return tuple(collector.units) or (_module_unit(path, source, tree),)

    def calls(self, path: str, source: str) -> tuple[CallEdge, ...]:
        """Extract conservative call candidates, resolving unambiguous lexical definitions."""
        tree, collector = _collect(path, source, track_calls=True)
        if not collector.units:
            collector.scope.unit = _module_unit(path, source, tree)

        edges = []
        pending = sorted(collector.calls, key=lambda call: (call[0].lineno, call[0].col_offset))
        for node, scope in pending:
            name = _callee_name(node.func)
            if scope.unit is not None and name is not None:
                target = scope.resolve(name) if isinstance(node.func, ast.Name) else None
                edges.append(CallEdge(scope.unit.id, name, node.lineno, target))
        return tuple(edges)


def _collect(path: str, source: str, *, track_calls: bool = False) -> tuple[ast.Module, _Collector]:
    try:
        tree = ast.parse(source, filename=path)
        collector = _Collector(path, StringIO(source, newline="").readlines(), tree, track_calls)
        collector.visit(tree)
    except SyntaxError as error:
        raise SourceParseError(f"Invalid Python syntax at {path}:{error.lineno or 1}") from None
    except (RecursionError, ValueError):
        raise SourceParseError(f"Cannot parse Python source at {path}") from None
    return tree, collector


def _module_unit(path: str, source: str, tree: ast.Module) -> Unit:
    name = PurePosixPath(path).stem
    end = max(1, len(StringIO(source, newline="").readlines()))
    docstring = ast.get_docstring(tree)
    return Unit(f"{path}::{name}", path, name, "module", 1, end, "", docstring, source)


def _callee_name(node: ast.expr) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        parent = _callee_name(node.value)
        return f"{parent}.{node.attr}" if parent else node.attr
    return None


@dataclass(slots=True)
class _Scope:
    unit: Unit | None
    parent: _Scope | None
    direct_statements: set[ast.stmt] = field(default_factory=set)
    bindings: dict[str, str | None] = field(default_factory=dict)

    def bind(self, name: str, target: str | None = None) -> None:
        self.bindings[name] = None if name in self.bindings else target

    def resolve(self, name: str) -> str | None:
        scope: _Scope | None = self
        while scope is not None:
            if name in scope.bindings:
                return scope.bindings[name]
            scope = scope.parent
        return None


class _Collector(ast.NodeVisitor):
    def __init__(self, path: str, lines: list[str], tree: ast.Module, track_calls: bool) -> None:
        self.path = path
        self.lines = lines
        self.track_calls = track_calls
        self.scope = _Scope(None, None, set(tree.body))
        self.units: list[Unit] = []
        self.calls: list[tuple[ast.Call, _Scope]] = []
        self.names: Counter[str] = Counter()

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self._definition(node, "class")

    def visit_FunctionDef(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        owner = self.scope.unit
        kind: UnitKind = "method" if owner is not None and owner.kind == "class" else "function"
        self._definition(node, kind)

    visit_AsyncFunctionDef = visit_FunctionDef

    def _definition(self, node: Definition, kind: UnitKind) -> None:
        owner = self.scope.unit
        qualname = f"{owner.qualname}.{node.name}" if owner else node.name
        self.names[qualname] += 1
        count = self.names[qualname]
        unit_id = f"{self.path}::{qualname}"
        if count > 1:
            unit_id += f"#{count}"

        start = node.lineno
        if node.decorator_list:
            start = node.decorator_list[0].lineno
            while start > 1 and not self.lines[start - 1].lstrip().startswith("@"):
                start -= 1
        end = node.end_lineno or node.lineno
        unit = Unit(
            unit_id,
            self.path,
            qualname,
            kind,
            start,
            end,
            definition_signature(node),
            ast.get_docstring(node),
            "".join(self.lines[start - 1 : end]),
        )
        self.units.append(unit)

        previous = self.scope
        self.scope.bind(node.name, unit_id if node in self.scope.direct_statements else None)
        # A class namespace is not a lexical enclosing scope for its methods.
        parent = previous.parent if owner is not None and owner.kind == "class" else previous
        self.scope = _Scope(unit, parent, set(node.body))
        if self.track_calls and isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for arg in ast.iter_child_nodes(node.args):
                if isinstance(arg, ast.arg):
                    self.scope.bind(arg.arg)
        for statement in node.body:
            self.visit(statement)
        self.scope = previous

    def visit_Call(self, node: ast.Call) -> None:
        if self.track_calls:
            self.calls.append((node, self.scope))
            self.generic_visit(node)

    def visit_Name(self, node: ast.Name) -> None:
        if self.track_calls and isinstance(node.ctx, (ast.Store, ast.Del)):
            self.scope.bind(node.id)

    def visit_alias(self, node: ast.alias) -> None:
        if self.track_calls:
            self.scope.bind(node.asname or node.name.split(".", 1)[0])

    def visit_ExceptHandler(self, node: ast.ExceptHandler) -> None:
        if self.track_calls and node.name is not None:
            self.scope.bind(node.name)
        self.generic_visit(node)

    def visit_MatchAs(self, node: ast.MatchAs) -> None:
        if self.track_calls and node.name is not None:
            self.scope.bind(node.name)
        self.generic_visit(node)

    def visit_MatchStar(self, node: ast.MatchStar) -> None:
        if self.track_calls and node.name is not None:
            self.scope.bind(node.name)

    def visit_MatchMapping(self, node: ast.MatchMapping) -> None:
        if self.track_calls and node.rest is not None:
            self.scope.bind(node.rest)
        self.generic_visit(node)

    def visit_Global(self, node: ast.Global | ast.Nonlocal) -> None:
        if self.track_calls:
            for name in node.names:
                self.scope.bind(name)

    visit_Nonlocal = visit_Global

    def visit_Lambda(self, node: ast.Lambda) -> None:
        if self.track_calls:
            previous = self.scope
            self.scope = _Scope(previous.unit, previous)
            for arg in ast.iter_child_nodes(node.args):
                if isinstance(arg, ast.arg):
                    self.scope.bind(arg.arg)
            self.visit(node.body)
            self.scope = previous

    def visit_ListComp(
        self, node: ast.ListComp | ast.SetComp | ast.DictComp | ast.GeneratorExp
    ) -> None:
        if self.track_calls:
            previous = self.scope
            self.scope = _Scope(previous.unit, previous)
            self.generic_visit(node)
            self.scope = previous

    visit_SetComp = visit_ListComp
    visit_DictComp = visit_ListComp
    visit_GeneratorExp = visit_ListComp
