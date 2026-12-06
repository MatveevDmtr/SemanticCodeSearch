from textwrap import dedent

import pytest

from codeqa.errors import RepositoryError
from codeqa.parse.documents import DocumentParser
from codeqa.parse.python import PythonParser


def test_python_units_keep_qualified_names_signatures_and_original_lines() -> None:
    source = dedent('''\
        @(
            decorate("λ")
        )
        async def café(a: int, /, *, limit: int = 2) -> str:
            """Read a café."""
            class Reader:
                @staticmethod
                async def fetch(value):
                    def inner():
                        return "\u2028"
                    return inner()
            return str(a)
        ''')

    outer, cls, method, nested = PythonParser().parse("pkg/mod.py", source)

    assert outer.id == "pkg/mod.py::café"
    assert outer.signature == "async def café(a: int, /, *, limit: int=2) -> str"
    assert outer.docstring == "Read a café."
    assert outer.code == source
    assert [(u.qualname, u.kind, u.start, u.end) for u in (outer, cls, method, nested)] == [
        ("café", "function", 1, 12),
        ("café.Reader", "class", 6, 11),
        ("café.Reader.fetch", "method", 7, 11),
        ("café.Reader.fetch.inner", "function", 9, 10),
    ]
    assert nested.code.endswith('return "\u2028"\n')


def test_repeated_definitions_receive_distinct_ids() -> None:
    source = "class A:\n    def read(self): pass\nclass A:\n    def read(self): pass\n"

    units = PythonParser().parse("dupes.py", source)

    assert [unit.qualname for unit in units] == ["A", "A.read", "A", "A.read"]
    assert units[0].id == "dupes.py::A"
    assert units[1].id == "dupes.py::A.read"
    assert len({unit.id for unit in units}) == 4
    assert units == PythonParser().parse("dupes.py", source)


def test_python_without_definitions_retains_module() -> None:
    source = '"""Metadata."""\n\nVERSION = 1\n'

    (unit,) = PythonParser().parse("pkg/version.py", source)

    assert (unit.kind, unit.start, unit.end, unit.docstring, unit.code) == (
        "module",
        1,
        3,
        "Metadata.",
        source,
    )


def test_syntax_error_reports_path_and_line_without_source() -> None:
    with pytest.raises(RepositoryError, match=r"pkg/bad\.py:2") as exc:
        PythonParser().parse("pkg/bad.py", "x = 1\ninvalid(SECRET_CONTENT\n")

    assert "SECRET_CONTENT" not in str(exc.value)


def test_calls_resolve_unique_lexical_targets_and_preserve_dynamic_candidates() -> None:
    source = dedent("""\
        def helper(): pass
        def caller():
            def nested():
                return helper()
            return nested(), service.fetch()
        def shadowed(helper):
            return helper()
        """)

    calls = PythonParser().calls("calls.py", source)

    assert [(c.caller_id, c.callee_name, c.line, c.resolved_unit_id) for c in calls] == [
        ("calls.py::caller.nested", "helper", 4, "calls.py::helper"),
        ("calls.py::caller", "nested", 5, "calls.py::caller.nested"),
        ("calls.py::caller", "service.fetch", 5, None),
        ("calls.py::shadowed", "helper", 7, None),
    ]


@pytest.mark.parametrize("fence", ["```", "~~~~"])
def test_markdown_sections_preserve_preface_and_fenced_headings(fence: str) -> None:
    source = f"Quick start.\n\n# Usage\n{fence}py\n# hidden\n{fence}\n## Options\nText\n"

    intro, usage, options = DocumentParser().parse("README.md", source)

    assert [(unit.start, unit.end) for unit in (intro, usage, options)] == [(1, 2), (3, 6), (7, 8)]
    assert all(unit.kind == "document" for unit in (intro, usage, options))
    assert "# hidden" in usage.code
    assert intro.code + usage.code + options.code == source


def test_markdown_setext_and_duplicate_headings() -> None:
    source = "Usage\n=====\nFirst\n\nUsage\n-----\nSecond\n"

    first, second = DocumentParser().parse("README.md", source)

    assert (first.qualname, second.qualname) == ("Usage", "Usage")
    assert first.id != second.id
    assert (first.start, first.end, second.start, second.end) == (1, 4, 5, 7)


def test_explicit_heading_does_not_collide_with_duplicate_heading_suffix() -> None:
    source = "# Usage\nFirst\n# Usage\nSecond\n# Usage#2\nThird\n"

    units = DocumentParser().parse("README.md", source)

    assert len({unit.id for unit in units}) == 3
    assert units[-1].id == "README.md::Usage#2"


def test_toml_sections_ignore_header_like_content_in_multiline_strings() -> None:
    source = '[main]\nbody = """\n[ignored]\n"""\n[[plugins]]\nname = "value"\n'

    main, plugin = DocumentParser().parse("app.toml", source)

    assert (main.qualname, main.start, main.end) == ("main", 1, 4)
    assert (plugin.qualname, plugin.start, plugin.end) == ("plugins", 5, 6)
    assert main.kind == plugin.kind == "config"


def test_ini_sections_keep_initial_settings() -> None:
    source = "debug = true\n[app]\nport = 8080\n[colors] # comment\ntext = blue\n"

    first, app, colors = DocumentParser().parse("settings.ini", source)

    assert (first.code, app.qualname, colors.qualname) == ("debug = true\n", "app", "colors")
    assert [unit.start for unit in (first, app, colors)] == [1, 2, 4]


@pytest.mark.parametrize(
    ("path", "source"),
    [("config.yaml", 'message: "[fake]"\n'), ("config.json", '{"message": "[fake]"}\n')],
)
def test_non_sectioned_configuration_retains_full_source(path: str, source: str) -> None:
    (whole,) = DocumentParser().parse(path, source)

    assert (whole.kind, whole.start, whole.end, whole.code) == ("config", 1, 1, source)
