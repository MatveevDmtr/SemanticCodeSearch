#!/usr/bin/env python3
"""Manage the project's CPU llama-server processes on Linux."""

import argparse
import fcntl
import http.client
import os
import select
import signal
import socket
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STATE = ROOT / ".local"
HOST = "127.0.0.1"


@dataclass(frozen=True)
class Service:
    role: str
    name: str
    alias: str
    port: int
    model_variable: str
    filename: str
    options: tuple[str, ...]

    @property
    def pidfile(self) -> Path:
        return STATE / f"{self.name}.pid"

    @property
    def logfile(self) -> Path:
        return STATE / f"{self.name}.log"


EMBEDDING = Service(
    "embedding",
    "bge-small",
    "bge-small-en-v1.5",
    8081,
    "CODEQA_EMBEDDING_GGUF",
    "bge-small-en-v1.5-f16.gguf",
    ("--embedding", "--pooling", "cls", "-c", "512", "-b", "512", "-ub", "512"),
)
CHAT = Service(
    "chat",
    "qwen-coder",
    "qwen2.5-coder-1.5b-instruct",
    8082,
    "CODEQA_CHAT_GGUF",
    "qwen2.5-coder-1.5b-instruct-q4_k_m.gguf",
    ("-c", "4096", "-b", "256", "-ub", "128"),
)


def identity(pid: int) -> str:
    fields = Path(f"/proc/{pid}/stat").read_text().rsplit(") ", 1)[1].split()
    if fields[0] == "Z":
        raise ProcessLookupError(pid)
    boot_id = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    return f"{pid} {fields[19]} {boot_id}"


def running_pid(service: Service) -> int | None:
    try:
        recorded = service.pidfile.read_text().strip()
        pid = int(recorded.split(" ", 1)[0])
        return pid if pid > 1 and identity(pid) == recorded else None
    except (FileNotFoundError, ProcessLookupError, ValueError):
        return None


def ready(service: Service) -> bool:
    connection = http.client.HTTPConnection(HOST, service.port, timeout=1)
    try:
        connection.request("GET", "/health")
        return connection.getresponse().status == 200
    except (OSError, http.client.HTTPException):
        return False
    finally:
        connection.close()


def status(service: Service) -> bool:
    pid = running_pid(service)
    if pid is None:
        sys.stdout.write(f"{service.role} stopped\n")
        return False
    healthy = ready(service)
    state = "ready" if healthy else "starting or unavailable"
    sys.stdout.write(f"{service.role} {state} at {HOST}:{service.port} (PID {pid})\n")
    return healthy


def start(service: Service) -> bool:
    if running_pid(service) is not None:
        return status(service)
    with socket.socket() as probe:
        probe.settimeout(1)
        if probe.connect_ex((HOST, service.port)) == 0:
            raise RuntimeError(f"Port {service.port} is already in use")

    binary = ROOT / os.getenv("CODEQA_LLAMA_SERVER", ".local/llama/llama-server")
    model_dir = ROOT / os.getenv("CODEQA_MODELS_DIR", "models")
    model = model_dir / os.getenv(service.model_variable, service.filename)
    if not os.access(binary, os.X_OK) or not model.is_file():
        raise RuntimeError(
            f"Set CODEQA_LLAMA_SERVER and {service.model_variable} to installed files"
        )

    command = [
        str(binary),
        "--offline",
        "--no-ui",
        "--host",
        HOST,
        "--port",
        str(service.port),
        "--alias",
        os.getenv(
            "CODEQA_EMBEDDING_MODEL" if service.role == "embedding" else "CODEQA_CHAT_MODEL",
            service.alias,
        ),
        "-m",
        str(model),
        "-ngl",
        "0",
        "-t",
        "2",
        "-tb",
        "2",
        "--threads-http",
        "2",
        "-np",
        "1",
        *service.options,
    ]
    with service.logfile.open("ab") as log:
        process = subprocess.Popen(
            command,
            cwd=ROOT,
            env={"PATH": os.defpath},
            start_new_session=True,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
    try:
        service.pidfile.write_text(identity(process.pid) + "\n")
    except OSError:
        process.terminate()
        process.wait()
        raise
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline and process.poll() is None:
        if ready(service):
            return status(service)
        time.sleep(0.25)
    if process.poll() is not None:
        service.pidfile.unlink(missing_ok=True)
    raise RuntimeError(f"Server did not become ready. See {service.logfile.relative_to(ROOT)}")


def stop(service: Service) -> bool:
    pid = running_pid(service)
    if pid is not None:
        try:
            handle = os.pidfd_open(pid)
        except ProcessLookupError:
            handle = None
        if handle is not None:
            try:
                if running_pid(service) == pid:
                    signal.pidfd_send_signal(handle, signal.SIGTERM)
                    if not select.select([handle], [], [], 15)[0]:
                        raise RuntimeError(f"PID {pid} did not stop within 15 seconds")
            except ProcessLookupError:
                pass
            finally:
                os.close(handle)
    service.pidfile.unlink(missing_ok=True)
    sys.stdout.write(f"{service.role} stopped\n")
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("start", "stop", "status"))
    parser.add_argument("role", choices=("embedding", "chat", "all"), nargs="?", default="all")
    args = parser.parse_args()
    action = {"start": start, "stop": stop, "status": status}[args.action]
    os.umask(0o077)
    STATE.mkdir(exist_ok=True)
    success = True
    with (STATE / "models.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for service in (EMBEDDING, CHAT):
            if args.role in {service.role, "all"}:
                try:
                    success = action(service) and success
                except (OSError, RuntimeError) as error:
                    sys.stderr.write(f"{service.role}: {error}\n")
                    success = False
    return 0 if success else 1


if __name__ == "__main__":
    raise SystemExit(main())
