import importlib.util
import os
import socket
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from types import ModuleType

import pytest


@pytest.fixture
def helper(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    path = Path(__file__).resolve().parents[2] / "scripts/local_models.py"
    spec = importlib.util.spec_from_file_location("local_models_tested", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "ROOT", tmp_path)
    monkeypatch.setattr(module, "STATE", tmp_path / ".local")
    (tmp_path / ".local").mkdir()
    for role in ("EMBEDDING", "CHAT"):
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        monkeypatch.setattr(module, role, replace(getattr(module, role), port=port))
    return module


def test_stale_pid_file_never_stops_an_unrelated_process(helper: ModuleType) -> None:
    process = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(20)"])
    try:
        helper.EMBEDDING.pidfile.write_text(f"{process.pid} wrong-identity\n")
        assert helper.running_pid(helper.EMBEDDING) is None
        assert helper.stop(helper.EMBEDDING)
        assert process.poll() is None
        assert not helper.EMBEDDING.pidfile.exists()
    finally:
        process.terminate()
        process.wait(timeout=5)


def test_missing_models_fail_without_leaving_pid_state(helper: ModuleType) -> None:
    with pytest.raises(RuntimeError, match="installed files"):
        helper.start(helper.CHAT)
    assert not helper.CHAT.pidfile.exists()


def test_start_and_stop_only_the_owned_process(
    helper: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = helper.ROOT
    binary = root / "fake-server"
    binary.write_text("#!/usr/bin/python3\nimport time\ntime.sleep(30)\n")
    binary.chmod(0o700)
    (root / "models").mkdir()
    (root / "models" / helper.EMBEDDING.filename).write_bytes(b"model fixture")
    monkeypatch.setenv("CODEQA_LLAMA_SERVER", str(binary))
    monkeypatch.setattr(helper, "ready", lambda service: True)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    service = helper.Service(
        "embedding",
        "fixture",
        "fixture-alias",
        port,
        "CODEQA_EMBEDDING_GGUF",
        helper.EMBEDDING.filename,
        (),
    )
    try:
        assert helper.start(service)
        pid = helper.running_pid(service)
        assert pid is not None
        assert pid != os.getpid()
        assert helper.start(service)
        assert helper.running_pid(service) == pid
        assert helper.stop(service)
        assert helper.running_pid(service) is None
        assert not service.pidfile.exists()
    finally:
        helper.stop(service)
