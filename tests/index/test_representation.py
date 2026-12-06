import pytest

from codeqa.index.representation import identifiers, to_text
from codeqa.parse.python import PythonParser


def test_class_representation_includes_fields_and_signatures_without_method_bodies() -> None:
    source = '''\
class Reader(Base, metaclass=Meta):
    """Read source files."""
    encoding: str = "utf-8"

    @property
    def path(self) -> str:
        return "method-body-marker"

    async def read(self, size: int, /) -> bytes:
        return await decode(size)
'''
    unit = PythonParser().parse("src/reader.py", source)[0]

    text = to_text(unit)

    assert "src/reader.py" in text
    assert "class Reader(Base, metaclass=Meta)" in text
    assert "Read source files." in text
    assert "encoding: str = 'utf-8'" in text
    assert "def path(self) -> str" in text
    assert "async def read(self, size: int, /) -> bytes" in text
    assert "method-body-marker" not in text
    assert "await decode" not in text


def test_function_body_budget_excludes_signature_and_docstring() -> None:
    source = 'def work():\n    """Do work."""\n' + "".join(
        f"    action_{idx}()\n" for idx in range(45)
    )
    (unit,) = PythonParser().parse("work.py", source)

    text = to_text(unit)

    assert text.count("Do work.") == 1
    assert "action_39()" in text
    assert "action_40()" not in text
    assert "action_40()" not in to_text(unit, max_body_lines=100)
    assert "action_0()" not in to_text(unit, max_body_lines=0)
    with pytest.raises(ValueError):
        to_text(unit, max_body_lines=-1)


def test_identifier_tokens_keep_qualified_and_compound_names() -> None:
    source = "class CodeReader:\n    def load_file(self):\n        return readUTF8()\n"
    unit = PythonParser().parse("src/file.py", source)[1]

    names = set(identifiers(unit))

    assert {"CodeReader.load_file", "CodeReader", "load_file", "file", "readUTF8"} <= names
    assert "load" not in names
