import json
import logging

import pytest

from codeqa.logging import configure_logging


def test_standard_library_logs_are_json_on_stderr(capsys: pytest.CaptureFixture[str]) -> None:
    configure_logging("INFO")
    logging.getLogger("codeqa.test").info("index_started")
    output = capsys.readouterr()
    event = json.loads(output.err)
    assert event["event"] == "index_started"
    assert event["level"] == "info"
    assert "timestamp" in event
    assert output.out == ""
