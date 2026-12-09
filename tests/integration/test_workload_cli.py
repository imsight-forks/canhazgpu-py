"""Verify console workloads and reservation messages with an isolated allocator."""

import json
import os
import pty
import pwd
import select
import signal
import socket
import socketserver
import struct
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest

from canhazgpu import supervisor
from canhazgpu.providers import GPUObservation, GPUProcess
from canhazgpu.reservations import Engine
from canhazgpu.state import Peer, SQLiteStore, boot_id, proc_start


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


@contextmanager
def _controllable_engine_socket(
    tmp_path: Path,
    probe: Callable[[str, int], dict[int, GPUObservation]],
) -> Iterator[tuple[list[str], Engine]]:
    """Serve a real Engine + SQLiteStore over a real Unix socket with a controllable probe."""
    sock_path = tmp_path / "arbiter.sock"
    db_path = tmp_path / "arbiter.sqlite3"
    store = SQLiteStore(db_path)
    engine = Engine(store, 1024, probe=probe)
    lock = threading.RLock()
    boot = boot_id()

    class _Handler(socketserver.StreamRequestHandler):
        def handle(self) -> None:
            line = self.rfile.readline(1024 * 1024)
            if not line:
                return
            pid, uid, _ = struct.unpack(
                "3i",
                self.connection.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12),
            )
            envelope = json.loads(line)
            method = envelope["operation"]
            params = envelope["params"]
            try:
                with lock:
                    if method == "health":
                        result: Any = {"running": True, "initialized": True}
                    else:
                        if method == "acquire":
                            method = "claim"
                        start_tick = proc_start(pid)
                        assert start_tick is not None
                        user = pwd.getpwuid(uid).pw_name
                        result = engine.dispatch(
                            method,
                            params,
                            Peer(uid, pid, start_tick, boot, user),
                            socket_scope="admin",
                        )
                reply: dict[str, Any] = {"version": 1, "ok": True, "result": result}
            except (RuntimeError, ValueError, TypeError, KeyError, OSError) as exc:
                reply = {"version": 1, "ok": False, "error": str(exc)}
            self.wfile.write(json.dumps(reply).encode() + b"\n")

    server = socketserver.ThreadingUnixStreamServer(str(sock_path), _Handler)
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05})
    thread.start()
    command = [
        sys.executable,
        "-m",
        "canhazgpu.cli",
        "--socket",
        str(sock_path),
        "--launch-path",
        str(tmp_path / "launch.json"),
    ]
    try:
        yield command, engine
    finally:
        server.shutdown()
        thread.join(timeout=5)
        server.server_close()


def test_clean_run_receipt_history_quality_and_admin_ops(
    pool_cli: list[str], tmp_path: Path
) -> None:
    receipt_path = tmp_path / "clean-receipt.json"
    result = _cli(
        pool_cli,
        "run",
        "--gpus",
        "1",
        "--receipt-path",
        str(receipt_path),
        "--",
        sys.executable,
        "-c",
        "print('clean-ok')",
    )
    assert "clean-ok" in result.stdout
    receipt = json.loads(receipt_path.read_text())
    assert receipt["quality"] == "good"
    assert receipt["post_action"] == "none"
    assert receipt["exit_code"] == 0
    assert len(receipt["attempts"]) == 1
    assert receipt["attempts"][0]["contention"]["event_count"] == 0

    report = json.loads(_cli(pool_cli, "report", "--json").stdout)
    assert report["good_runs"] >= 1
    assert report["degraded_runs"] == 0
    assert any(row["quality"] == "good" for row in report["history"])

    # Exercise pool pin/unpin and fence/unfence end-to-end through the CLI.
    pinned = json.loads(_cli(pool_cli, "pool", "pin", "1", "--role", "judge", "--json").stdout)
    assert pinned["pins"]["fake:1"] == {"role": "judge", "owner": None}
    fenced = json.loads(_cli(pool_cli, "fence", "1", "--reason", "check", "--json").stdout)
    assert fenced["status"] == "FENCED"
    statuses = json.loads(_cli(pool_cli, "status", "--json").stdout)
    gpu1 = next(row for row in statuses if row["gpu_id"] == 1)
    assert gpu1["status"] == "FENCED"
    assert gpu1["device_state"] == "FENCED"
    assert gpu1["fence_reason"] == "check"
    unfenced = json.loads(_cli(pool_cli, "unfence", "1", "--json").stdout)
    assert unfenced["status"] == "IDLE"
    unpinned = json.loads(_cli(pool_cli, "pool", "unpin", "1", "--json").stdout)
    assert "fake:1" not in unpinned["pins"]


def test_end_to_end_find_another_gpu_and_non_interrupting_contention(
    tmp_path: Path,
) -> None:
    contended_gpu0 = True

    def dynamic_probe(_provider: str, count: int) -> dict[int, GPUObservation]:
        return {
            0: GPUObservation(
                0,
                "fake:0",
                "Fake",
                "Fake GPU",
                memory=256 if contended_gpu0 else 0,
                processes=(
                    (GPUProcess(999999, "external-probe", "stranger", 256),)
                    if contended_gpu0
                    else ()
                ),
                utilization=88 if contended_gpu0 else 0,
            ),
            1: GPUObservation(1, "fake:1", "Fake", "Fake GPU", memory=0, utilization=0),
        }

    with _controllable_engine_socket(tmp_path, dynamic_probe) as (cmd, _engine):
        # Start with GPU 0 clean so attempt 1 claims GPU 0.
        contended_gpu0 = False
        _cli(cmd, "admin", "--gpus", "2", "--provider", "fake")
        attempt_log = tmp_path / "attempts.log"
        started_marker = tmp_path / "attempt1-started"
        continue_marker = tmp_path / "attempt1-continue"
        receipt_path = tmp_path / "find-another-receipt.json"

        child = (
            "import os, pathlib, signal, sys, time\n"
            "gpu = os.environ['CUDA_VISIBLE_DEVICES']\n"
            "got = []\n"
            "signal.signal(signal.SIGINT, lambda *_: got.append('INT'))\n"
            "signal.signal(signal.SIGTERM, lambda *_: got.append('TERM'))\n"
            "log = pathlib.Path(sys.argv[1])\n"
            "if gpu == '0':\n"
            "    pathlib.Path(sys.argv[2]).touch()\n"
            "    while not pathlib.Path(sys.argv[3]).exists():\n"
            "        time.sleep(0.02)\n"
            "log.write_text((log.read_text() if log.exists() else '') + f'{gpu}:{len(got)}\\n')\n"
        )
        proc = subprocess.Popen(
            [
                *cmd,
                "run",
                "--gpus",
                "1",
                "--on-contention",
                "find_another_gpu",
                "--max-retries",
                "1",
                "--receipt-path",
                str(receipt_path),
                "--",
                sys.executable,
                "-c",
                child,
                str(attempt_log),
                str(started_marker),
                str(continue_marker),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            _await(started_marker.exists)
            # Inject mid-run foreign contention on GPU 0 while attempt 1 is running.
            contended_gpu0 = True
            time.sleep(1.2)
            assert proc.poll() is None, "supervisor must not kill workload on contention"
            continue_marker.touch()
            stdout, stderr = proc.communicate(timeout=15)
            assert proc.returncode == 0, stderr
            assert "Reserved 1 GPU(s): [0]" in stdout
            assert "Reserved 1 GPU(s): [1]" in stdout
        finally:
            if proc.poll() is None:
                proc.kill()

        assert attempt_log.read_text().splitlines() == ["0:0", "1:0"]
        receipt = json.loads(receipt_path.read_text())
        assert receipt["quality"] == "good"
        assert receipt["post_action"] == "find_another_gpu"
        assert receipt["exit_code"] == 0
        assert receipt["gpu_ids"] == [1]
        assert receipt["gpu_uuids"] == ["fake:1"]
        assert len(receipt["attempts"]) == 2
        assert receipt["attempts"][0]["quality"] == "degraded"
        assert receipt["attempts"][0]["gpu_ids"] == [0]
        assert receipt["attempts"][0]["contention"]["max_foreign_pids"] == 1
        assert receipt["attempts"][1]["quality"] == "good"
        assert receipt["attempts"][1]["gpu_ids"] == [1]

        statuses = json.loads(_cli(cmd, "status", "--json").stdout)
        gpu0 = next(row for row in statuses if row["gpu_id"] == 0)
        assert gpu0["device_state"] == "EXTERNAL_BUSY"

        report = json.loads(_cli(cmd, "report", "--json").stdout)
        assert report["degraded_runs"] == 1
        assert report["good_runs"] == 1
        assert sorted(row["quality"] for row in report["history"]) == [
            "degraded",
            "good",
        ]


def test_end_to_end_ignore_wait_idle_and_wait_and_retry_policies(
    tmp_path: Path,
) -> None:
    foreign_on = {0: False, 1: False}

    def dynamic_probe(_provider: str, _count: int) -> dict[int, GPUObservation]:
        return {
            idx: GPUObservation(
                idx,
                f"fake:{idx}",
                "Fake",
                "Fake GPU",
                memory=200 if foreign_on[idx] else 0,
                processes=(
                    (GPUProcess(888888, "ext", "stranger", 200),)
                    if foreign_on[idx]
                    else ()
                ),
                utilization=75 if foreign_on[idx] else 0,
            )
            for idx in (0, 1)
        }

    with _controllable_engine_socket(tmp_path, dynamic_probe) as (cmd, _engine):
        # 0. ignore policy on a 1-GPU pool with a queued high-priority judge waiter:
        # mid-run contention triggers report_contention BEFORE complete() so the
        # contested GPU stays EXTERNAL_BUSY and is NOT handed to the queued judge!
        _cli(cmd, "admin", "--gpus", "1", "--provider", "fake")
        ig_start = tmp_path / "ig-start"
        ig_go = tmp_path / "ig-go"
        ig_log = tmp_path / "ig.log"
        ig_receipt = tmp_path / "ig-receipt.json"
        ig_child = (
            "import pathlib, sys, time\n"
            "pathlib.Path(sys.argv[1]).touch()\n"
            "while not pathlib.Path(sys.argv[2]).exists():\n"
            "    time.sleep(0.02)\n"
            "p = pathlib.Path(sys.argv[3])\n"
            "p.write_text((p.read_text() if p.exists() else '') + 'ignored\\n')\n"
            "sys.exit(11)\n"
        )
        ig_proc = subprocess.Popen(
            [
                *cmd,
                "run",
                "--gpus",
                "1",
                "--on-contention",
                "ignore",
                "--receipt-path",
                str(ig_receipt),
                "--",
                sys.executable,
                "-c",
                ig_child,
                str(ig_start),
                str(ig_go),
                str(ig_log),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        judge_waiter: subprocess.Popen[str] | None = None
        try:
            _await(ig_start.exists)
            judge_waiter = subprocess.Popen(
                [
                    *cmd,
                    "reserve",
                    "--gpus",
                    "1",
                    "--role",
                    "judge",
                    "--wait",
                    "4s",
                    "--short",
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            _await(
                lambda: bool(
                    json.loads(_cli(cmd, "queue", "--json").stdout)["entries"]
                )
            )
            foreign_on[0] = True
            time.sleep(1.1)
            # Clear external telemetry right before exit so ONLY EXTERNAL_BUSY
            # quarantine (set before complete) prevents the queued judge from
            # immediately receiving the contested card on complete().
            foreign_on[0] = False
            ig_go.touch()
            _out, err = ig_proc.communicate(timeout=15)
            assert ig_proc.returncode == 11, err
            time.sleep(0.2)
            assert judge_waiter.poll() is None, (
                "queued judge must not be granted a GPU quarantined by report_contention"
            )
            statuses = json.loads(_cli(cmd, "status", "--json").stdout)
            assert statuses[0]["device_state"] == "EXTERNAL_BUSY"
        finally:
            if ig_proc.poll() is None:
                ig_proc.kill()
            if judge_waiter is not None and judge_waiter.poll() is None:
                judge_waiter.terminate()
                judge_waiter.wait(timeout=5)

        assert ig_log.read_text().splitlines() == ["ignored"]
        receipt0 = json.loads(ig_receipt.read_text())
        assert receipt0["quality"] == "degraded"
        assert receipt0["post_action"] == "ignore"
        assert receipt0["exit_code"] == 11
        assert len(receipt0["attempts"]) == 1

        # 1. wait_idle: attempt 1 on GPU 0 runs degraded while GPU 1 is clean idle;
        # command is NOT re-executed, wait_idle succeeds via eligible GPU 1.
        _cli(cmd, "admin", "--gpus", "2", "--provider", "fake", "--force")
        foreign_on[0] = False
        foreign_on[1] = True
        started = tmp_path / "wi-start"
        go = tmp_path / "wi-go"
        wi_log = tmp_path / "wi.log"
        wi_receipt = tmp_path / "wi-receipt.json"
        child = (
            "import pathlib, sys, time\n"
            "pathlib.Path(sys.argv[1]).touch()\n"
            "while not pathlib.Path(sys.argv[2]).exists():\n"
            "    time.sleep(0.02)\n"
            "p = pathlib.Path(sys.argv[3])\n"
            "p.write_text((p.read_text() if p.exists() else '') + 'ran\\n')\n"
            "sys.exit(9)\n"
        )
        proc = subprocess.Popen(
            [
                *cmd,
                "run",
                "--gpus",
                "1",
                "--on-contention",
                "wait_idle",
                "--wait",
                "6s",
                "--receipt-path",
                str(wi_receipt),
                "--",
                sys.executable,
                "-c",
                child,
                str(started),
                str(go),
                str(wi_log),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            _await(started.exists)
            foreign_on[0] = True
            time.sleep(1.1)
            go.touch()
            time.sleep(0.2)
            # Clear GPU 1 so wait_idle sees clean idle capacity in the pool.
            foreign_on[1] = False
            _out, err = proc.communicate(timeout=15)
            assert proc.returncode == 9, err
        finally:
            if proc.poll() is None:
                proc.kill()

        assert wi_log.read_text().splitlines() == ["ran"]
        receipt = json.loads(wi_receipt.read_text())
        assert receipt["quality"] == "degraded"
        assert receipt["post_action"] == "wait_idle"
        assert receipt["wait_idle_satisfied"] is True
        assert receipt["exit_code"] == 9
        assert len(receipt["attempts"]) == 1

        # 2. wait_and_retry: attempt 1 on GPU 1 is degraded while GPU 0 is EXTERNAL_BUSY;
        # once GPU 0/1 clears (or another GPU clears), attempt 2 retries cleanly!
        # Reset pool cleanly for an isolated wait_and_retry check.
        foreign_on[0] = False
        foreign_on[1] = False
        _cli(cmd, "admin", "--gpus", "2", "--provider", "fake", "--force")
        foreign_on[1] = True
        wr_start = tmp_path / "wr-start"
        wr_go = tmp_path / "wr-go"
        wr_log = tmp_path / "wr.log"
        wr_receipt = tmp_path / "wr-receipt.json"
        wr_child = (
            "import os, pathlib, sys, time\n"
            "gpu = os.environ['CUDA_VISIBLE_DEVICES']\n"
            "if gpu == '0':\n"
            "    pathlib.Path(sys.argv[1]).touch()\n"
            "    while not pathlib.Path(sys.argv[2]).exists():\n"
            "        time.sleep(0.02)\n"
            "p = pathlib.Path(sys.argv[3])\n"
            "p.write_text((p.read_text() if p.exists() else '') + gpu + '\\n')\n"
        )
        proc2 = subprocess.Popen(
            [
                *cmd,
                "run",
                "--gpus",
                "1",
                "--on-contention",
                "wait_and_retry",
                "--max-retries",
                "1",
                "--wait",
                "6s",
                "--receipt-path",
                str(wr_receipt),
                "--",
                sys.executable,
                "-c",
                wr_child,
                str(wr_start),
                str(wr_go),
                str(wr_log),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            _await(wr_start.exists)
            foreign_on[0] = True
            time.sleep(1.1)
            wr_go.touch()
            time.sleep(0.2)
            # GPU 1 becomes clean idle within the wait budget.
            foreign_on[1] = False
            _out, err = proc2.communicate(timeout=15)
            assert proc2.returncode == 0, err
        finally:
            if proc2.poll() is None:
                proc2.kill()

        assert wr_log.read_text().splitlines() == ["0", "1"]
        receipt2 = json.loads(wr_receipt.read_text())
        assert receipt2["quality"] == "good"
        assert receipt2["post_action"] == "wait_and_retry"
        assert receipt2["wait_idle_satisfied"] is True
        assert len(receipt2["attempts"]) == 2
        assert [a["quality"] for a in receipt2["attempts"]] == ["degraded", "good"]
