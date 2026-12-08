"""Same-user workload supervision for foreground exec."""

from __future__ import annotations

import os
import select
import signal
import subprocess
import sys
import time
from contextlib import suppress
from pathlib import Path
from typing import NoReturn

from .config import Settings
from .projections import format_duration
from .service import ServiceError, call

_STARTUP_TIMEOUT = 20.0
_HEARTBEAT = 60.0
_RETRY = 1.0
_GRACE_PERIOD = 30.0
_EXIT_REPORT_WINDOW = 120.0


def _start_ticks(pid: int) -> str | None:
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
        fields = stat.rsplit(")", 1)[1].split()
        return None if fields[0] in {"Z", "X"} else fields[19]
    except (OSError, IndexError):
        return None


def _pidfd(pid: int) -> int | None:
    if not hasattr(os, "pidfd_open") or not hasattr(signal, "pidfd_send_signal"):
        return None
    try:
        return os.pidfd_open(pid)
    except OSError:
        return None


def _wait_ready(fd: int) -> None:
    readable, _, _ = select.select([fd], [], [], _STARTUP_TIMEOUT)
    if not readable:
        raise ServiceError("workload supervisor did not become ready")
    reply = os.read(fd, 4096).decode(errors="replace")
    if reply != "ready":
        raise ServiceError(reply or "workload supervisor exited during setup")


def run_workload(
    settings: Settings,
    grant: str,
    ids: list[int],
    argv: tuple[str, ...],
    timeout: float | None,
) -> NoReturn:
    """Start a supervisor, then replace the CLI with the foreground workload."""
    helper: subprocess.Popen[bytes] | None = None
    try:
        pid = os.getpid()
        started = _start_ticks(pid)
        if started is None:
            raise ServiceError("cannot establish workload process identity")
        ready_read, ready_write = os.pipe()
        try:
            helper = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "canhazgpu.supervisor",
                    settings.socket,
                    grant,
                    str(pid),
                    started,
                    str(ready_write),
                    "" if timeout is None else str(timeout),
                ],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
                pass_fds=(ready_write,),
            )
        except BaseException:
            os.close(ready_read)
            raise
        finally:
            os.close(ready_write)
        try:
            _wait_ready(ready_read)
        finally:
            os.close(ready_read)
        environment = os.environ.copy()
        environment["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, sorted(ids)))
        banner = f"Reserved {len(ids)} GPU(s): [{' '.join(map(str, sorted(ids)))}] for command execution"
        if timeout is not None:
            banner += f" (timeout: {format_duration(timeout)})"
        print(banner, flush=True)
        # Restore the dispositions CPython changes when it starts, just as
        # subprocess restores them for a directly spawned program.
        for signame in ("SIGPIPE", "SIGXFZ", "SIGXFSZ"):
            if hasattr(signal, signame):
                signal.signal(getattr(signal, signame), signal.SIG_DFL)
        os.execvpe(argv[0], argv, environment)
    except BaseException:
        if helper is not None and helper.poll() is None:
            with suppress(ProcessLookupError):
                helper.terminate()
            with suppress(subprocess.TimeoutExpired):
                helper.wait(timeout=2)
        with suppress(ServiceError):
            call(settings.socket, "abort", grant=grant)
        raise
    raise AssertionError("exec returned without replacing the process")


def _alive(pid: int, started: str, fd: int | None) -> bool:
    if fd is not None:
        readable, _, _ = select.select([fd], [], [], 0)
        return not readable
    return _start_ticks(pid) == started


def _signal(pid: int, started: str, fd: int | None, signum: signal.Signals) -> None:
    with suppress(ProcessLookupError, PermissionError):
        if fd is not None:
            signal.pidfd_send_signal(fd, signum)
        elif _start_ticks(pid) == started:
            os.kill(pid, signum)


def _report_exit(socket_path: str, grant: str) -> None:
    deadline = time.monotonic() + _EXIT_REPORT_WINDOW
    while True:
        try:
            call(socket_path, "complete", grant=grant)
            return
        except ServiceError:
            if time.monotonic() >= deadline:
                return
            time.sleep(_RETRY)


def _monitor(
    socket_path: str,
    grant: str,
    pid: int,
    started: str,
    fd: int | None,
    timeout: float | None,
) -> None:
    ready = time.monotonic()
    soft_deadline = ready + timeout if timeout is not None else float("inf")
    hard_deadline = float("inf")
    heartbeat_at = ready + _HEARTBEAT
    while _alive(pid, started, fd):
        now = time.monotonic()
        if now >= soft_deadline:
            _signal(pid, started, fd, signal.SIGINT)
            soft_deadline = float("inf")
            hard_deadline = now + _GRACE_PERIOD
        if now >= hard_deadline:
            _signal(pid, started, fd, signal.SIGKILL)
            hard_deadline = float("inf")
        if now >= heartbeat_at:
            try:
                result = call(socket_path, "heartbeat", grant=grant)
                heartbeat_at = (
                    time.monotonic() + _HEARTBEAT if result["active"] else float("inf")
                )
            except ServiceError:
                heartbeat_at = time.monotonic() + _RETRY
        delay = max(
            0.0, min(heartbeat_at, soft_deadline, hard_deadline) - time.monotonic()
        )
        if fd is None:
            time.sleep(min(delay, 0.2))
        else:
            select.select([fd], [], [], delay if delay != float("inf") else None)
    _report_exit(socket_path, grant)


def _main(args: list[str]) -> int:
    socket_path, grant, pid_text, started, ready_text, timeout_text = args
    pid = int(pid_text)
    ready = int(ready_text)
    fd = _pidfd(pid)
    try:
        try:
            if _start_ticks(pid) != started or not _alive(pid, started, fd):
                raise ServiceError("workload exited before supervisor setup")
            if not call(socket_path, "heartbeat", grant=grant)["active"]:
                raise ServiceError("workload grant ended before supervisor setup")
            os.write(ready, b"ready")
        except (OSError, ServiceError) as exc:
            with suppress(OSError):
                os.write(ready, str(exc).encode()[:4096])
            return 1
        finally:
            os.close(ready)
        timeout = float(timeout_text) if timeout_text else None
        _monitor(socket_path, grant, pid, started, fd, timeout)
        return 0
    finally:
        if fd is not None:
            os.close(fd)


if __name__ == "__main__":
    raise SystemExit(_main(sys.argv[1:]))
