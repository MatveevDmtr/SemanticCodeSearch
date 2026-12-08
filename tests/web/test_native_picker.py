"""Native folder dialogs are mocked in automated tests."""

import subprocess
from pathlib import Path
from unittest.mock import Mock

import pytest

from codeqa.errors import NativePickerError
from codeqa.web.native_picker import choose_directory


@pytest.mark.parametrize(
    "code,output,expected", [(0, "/repos/project\n", Path("/repos/project")), (1, "", None)]
)
def test_native_picker_returns_selection_or_cancel(
    code: int, output: str, expected: Path | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("codeqa.web.native_picker.shutil.which", lambda name: "/usr/bin/zenity")
    run = Mock(return_value=subprocess.CompletedProcess([], code, output, ""))
    monkeypatch.setattr("codeqa.web.native_picker.subprocess.run", run)
    assert choose_directory(Path("/repos")) == expected
    command = run.call_args.args[0]
    assert "--directory" in command and "--file-selection" in command
    assert "--filename=/repos/" in command


def test_native_picker_reports_missing_desktop_tool(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("codeqa.web.native_picker.shutil.which", lambda name: None)
    with pytest.raises(NativePickerError, match="Zenity"):
        choose_directory(Path("/repos"))


def test_native_picker_hides_process_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("codeqa.web.native_picker.shutil.which", lambda name: "/usr/bin/zenity")
    monkeypatch.setattr(
        "codeqa.web.native_picker.subprocess.run",
        Mock(return_value=subprocess.CompletedProcess([], 2, "", "private display details")),
    )
    with pytest.raises(NativePickerError) as error:
        choose_directory(Path("/repos"))
    assert "private" not in str(error.value)
