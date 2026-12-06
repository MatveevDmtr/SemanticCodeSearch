"""Every scaffold module must import without constructing clients or opening an index."""

import importlib
import pkgutil
from unittest.mock import patch

import codeqa


def test_all_modules_import_without_external_clients() -> None:
    with patch("httpx.Client.__init__", side_effect=AssertionError("Client created at import")):
        for module in pkgutil.walk_packages(codeqa.__path__, prefix="codeqa."):
            importlib.import_module(module.name)
