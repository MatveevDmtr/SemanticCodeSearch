"""Open the desktop's native folder chooser on the API machine."""

import os
import shutil
import subprocess
from pathlib import Path

from codeqa.errors import NativePickerError


def choose_directory(initial: Path) -> Path | None:
    executable = shutil.which("zenity")
    if executable is None:
        raise NativePickerError("Install Zenity to use the system folder picker")
    try:
        result = subprocess.run(
            [
                executable,
                "--file-selection",
                "--directory",
                "--title=Выберите Git-репозиторий",
                f"--filename={initial}{os.sep}",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=300,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        raise NativePickerError("The system folder picker could not be opened") from None
    if result.returncode == 1:
        return None
    if result.returncode != 0 or not result.stdout.strip():
        raise NativePickerError("The system folder picker requires a graphical desktop session")
    return Path(result.stdout.strip())
