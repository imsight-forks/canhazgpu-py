"""Verify console workloads and reservation messages with an isolated allocator."""

import json
import os
import pty
import select
import signal
import subprocess
import sys
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest

from canhazgpu import supervisor


@pytest.fixture
def pool_cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[list[str]]:
    """Start an isolated fake pool through the installed command interface."""
    monkeypatch.setenv("HOME", str(tmp_path))
    command = [
        sys.executable,
        "-m",
        "canhazgpu.cli",
        "--socket",
        str(tmp_path / "control.sock"),
        "--launch-path",
        str(tmp_path / "launch.json"),
    ]
    _cli(command, "service", "start", "--db-path", str(tmp_path / "state.sqlite3"))
    try:
        _cli(command, "admin", "--gpus", "2", "--provider", "fake")
        yield command
    finally:
        stopping = subprocess.run(
            [*command, "service", "stop"], check=False, capture_output=True, timeout=10
        )
        assert stopping.returncode == 0, stopping.stderr.decode()


def _cli(command: list[str], *args: str) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(
        [*command, *args], check=False, capture_output=True, text=True, timeout=15
    )
    assert result.returncode == 0, result.stderr
    return result


def _await(condition: Callable[[], bool]) -> None:
    deadline = time.monotonic() + 8
    while not condition():
        assert time.monotonic() < deadline, "timed out waiting for the probe condition"
        time.sleep(0.05)


def _all_available(command: list[str]) -> bool:
    return all(
        device["status"] == "AVAILABLE"
        for device in json.loads(_cli(command, "status", "--json").stdout)
    )


def test_waited_short_reservation_and_report(pool_cli: list[str]) -> None:
    assert "Reserved 2 GPUs" in _cli(
        pool_cli, "reserve", "-g2", "--user", "custom"
    ).stdout.replace("GPU(s)", "GPUs")
    with subprocess.Popen(
        [*pool_cli, "reserve", "--gpu-ids", "1,0", "--short", "--wait", "6s"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    ) as waiter:
        try:
            _await(
                lambda: bool(
                    json.loads(_cli(pool_cli, "queue", "--json").stdout)["entries"]
                )
            )
            assert "Released 2 GPU(s)" in _cli(pool_cli, "release").stdout
            stdout, stderr = waiter.communicate(timeout=8)
            assert waiter.returncode == 0, stderr
            assert stdout == "0,1"
            assert "Waiting for GPUs" in stderr
        finally:
            if waiter.poll() is None:
                waiter.kill()
    assert "Released 2 GPU(s)" in _cli(pool_cli, "release", "-G0", "-G1").stdout
    report = json.loads(_cli(pool_cli, "report", "--days", "7", "--json").stdout)
    assert report["total_reservations"] == 4
    assert report["days"] == 7
    assert _all_available(pool_cli)


def test_workload_argv_visibility_exit_and_failed_exec(pool_cli: list[str]) -> None:
    child = "import os, sys; print(os.environ['CUDA_VISIBLE_DEVICES'], sys.argv[1:]); sys.exit(17)"
    result = subprocess.run(
        [
            *pool_cli,
            "run",
            "-G1,0",
            "--",
            sys.executable,
            "-c",
            child,
            "--help",
            "--redis-port",
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode == 17, result.stderr
    assert "0,1 ['--help', '--redis-port']" in result.stdout
    _await(lambda: _all_available(pool_cli))

    failed = subprocess.run(
        [*pool_cli, "run", "-G0", "--", "/canhazgpu/test-missing-executable"],
        check=False,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert failed.returncode == 1
    assert "test-missing-executable" in failed.stderr
    assert _all_available(pool_cli)


def test_job_survives_service_restart(pool_cli: list[str], tmp_path: Path) -> None:
    marker = tmp_path / "allow-exit"
    child = "import pathlib,sys,time; p=pathlib.Path(sys.argv[1]); print('ready', flush=True)\nwhile not p.exists():\n time.sleep(.05)"
    with subprocess.Popen(
        [*pool_cli, "run", "-G0", "--", sys.executable, "-c", child, str(marker)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    ) as workload:
        try:
            assert workload.stdout is not None
            assert b"ready" in _read_until(workload.stdout.fileno(), b"ready")
            assert _cli(pool_cli, "service", "restart").stdout
            observed = json.loads(_cli(pool_cli, "status", "--json").stdout)
            assert observed[0]["status"] == "IN_USE"
            result = subprocess.run(
                [*pool_cli, "reserve", "-G0", "--nonblock"],
                check=False,
                capture_output=True,
                timeout=10,
            )
            assert result.returncode == 1
            marker.touch()
            assert workload.wait(timeout=6) == 0
            _await(lambda: _all_available(pool_cli))
        finally:
            if workload.poll() is None:
                workload.kill()


def _read_until(fd: int, marker: bytes) -> bytes:
    data = b""
    end = time.monotonic() + 6
    while marker not in data:
        assert end > time.monotonic(), data
        ready, _, _ = select.select([fd], [], [], end - time.monotonic())
        assert ready, data
        block = os.read(fd, 8192)
        assert block, data
        data += block
    return data


def test_foreground_terminal_receives_ctrl_c(pool_cli: list[str]) -> None:
    master, slave = pty.openpty()
    acquire_terminal = (
        "import fcntl,os,sys,termios; os.setsid(); "
        "fcntl.ioctl(0, termios.TIOCSCTTY, 0); os.execv(sys.argv[1], sys.argv[1:])"
    )
    child = "import os,time; print('foreground-tty', os.isatty(0), flush=True)\nwhile True:\n time.sleep(1)"
    try:
        with subprocess.Popen(
            [
                sys.executable,
                "-c",
                acquire_terminal,
                *pool_cli,
                "run",
                "--",
                sys.executable,
                "-c",
                child,
            ],
            stdin=slave,
            stdout=slave,
            stderr=slave,
        ) as workload:
            try:
                assert b"foreground-tty True" in _read_until(
                    master, b"foreground-tty True"
                )
                os.write(master, b"\x03")
                assert workload.wait(timeout=5) == -signal.SIGINT
            finally:
                if workload.poll() is None:
                    workload.kill()
    finally:
        os.close(slave)
        os.close(master)
    _await(lambda: _all_available(pool_cli))


def test_timeout_escalates_against_a_verified_child(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    child = "import signal,time; signal.signal(signal.SIGINT, signal.SIG_IGN); print('ready', flush=True); time.sleep(30)"
    calls: list[tuple[str, dict[str, Any]]] = []

    def record(_socket: str, operation: str, **params: Any) -> None:
        calls.append((operation, params))

    monkeypatch.setattr(supervisor, "call", record)
    assert supervisor._GRACE_PERIOD == 30
    monkeypatch.setattr(supervisor, "_GRACE_PERIOD", 0.1)
    with subprocess.Popen(
        [sys.executable, "-c", child], stdout=subprocess.PIPE
    ) as workload:
        fd = supervisor._pidfd(workload.pid)
        try:
            assert workload.stdout is not None
            _read_until(workload.stdout.fileno(), b"ready")
            started = supervisor._start_ticks(workload.pid)
            assert started is not None
            supervisor._monitor("fixture", "grant", workload.pid, started, fd, 0.1)
            assert workload.wait(timeout=2) == -signal.SIGKILL
            assert calls == [("complete", {"grant": "grant"})]
        finally:
            if workload.poll() is None:
                workload.kill()
            if fd is not None:
                os.close(fd)
