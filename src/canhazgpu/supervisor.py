"""Workload supervision, non-interrupting contention observation, and post-run policies."""

from __future__ import annotations

import json
import os
import select
import signal
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Mapping
from contextlib import suppress
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, NotRequired, TypedDict

from .config import CONTENTION_POLICIES, Settings
from .providers import STRICT_IDLE_MEMORY_MIB
from .service import ServiceError, ServiceUnavailable, call

_STARTUP_TIMEOUT = 20.0
_HEARTBEAT = 60.0
_RETRY = 1.0
_GRACE_PERIOD = 30.0
_EXIT_REPORT_WINDOW = 120.0
_CONTENTION_POLL = 1.0
_WAIT_IDLE_POLL = 0.2
_DEFAULT_COOLDOWN_S = 30.0

type AcquireCallback = Callable[
    [list[str], float | None], tuple[str, list[int], list[str]]
]
type RunQuality = Literal["good", "degraded"]


class ContentionEventReceipt(TypedDict):
    """Sanitized mid-run contention sample serialized in a run receipt."""

    observed_at: str
    gpu_id: int
    gpu_uuid: str
    foreign_pid_count: int
    memory_used_mib: int
    utilization_pct: int


class ContentionSummary(TypedDict):
    """Aggregate sanitized contention evidence for one run attempt."""

    event_count: int
    peak_foreign_memory_mib: int
    peak_foreign_utilization: int
    max_foreign_pids: int
    events: list[ContentionEventReceipt]


class AttemptReceipt(TypedDict):
    """Structured record of one supervised execution attempt."""

    attempt: int
    grant: str
    gpu_ids: list[int]
    gpu_uuids: list[str]
    started_at: str
    ended_at: str
    exit_code: int
    timed_out: bool
    quality: RunQuality
    contested_uuids: list[str]
    contention: ContentionSummary


class RunReceipt(TypedDict):
    """Machine-readable run quality receipt written by ``--receipt-path``."""

    version: int
    command: list[str]
    policy: str
    post_action: str
    max_retries: int
    quality: RunQuality
    exit_code: int
    gpu_ids: list[int]
    gpu_uuids: list[str]
    attempts: list[AttemptReceipt]
    contention: ContentionSummary
    wait_idle_satisfied: NotRequired[bool]
    retry_error: NotRequired[str]


@dataclass(frozen=True)
class _RecordedSample:
    observed_at: float
    gpu_id: int
    gpu_uuid: str
    foreign_pid_count: int
    memory_used_mib: int
    utilization_pct: int


def _iso_timestamp(seconds: float) -> str:
    return datetime.fromtimestamp(seconds, UTC).isoformat().replace("+00:00", "Z")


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


def collect_process_tree(root_pid: int) -> list[int]:
    """Return ``root_pid`` and all currently live descendant PIDs from ``/proc``.

    Parameters
    ----------
    root_pid : int
        Root process identifier of the supervised workload.

    Returns
    -------
    list[int]
        Sorted list of process identifiers belonging to the workload tree.
    """
    if root_pid <= 0:
        return []
    children: dict[int, list[int]] = {}
    proc_root = Path("/proc")
    try:
        entries = list(proc_root.iterdir())
    except OSError:
        return [root_pid]
    for entry in entries:
        if not entry.name.isdecimal():
            continue
        pid = int(entry.name)
        try:
            stat_text = entry.joinpath("stat").read_text(
                encoding="utf-8", errors="replace"
            )
            ppid = int(stat_text.rpartition(") ")[2].split()[1])
        except (OSError, ValueError, IndexError):
            continue
        children.setdefault(ppid, []).append(pid)
    owned = {root_pid}
    stack = [root_pid]
    while stack:
        current = stack.pop()
        for child in children.get(current, ()):
            if child not in owned:
                owned.add(child)
                stack.append(child)
    return sorted(owned)


class ContentionTracker:
    """Accumulate sanitized mid-run foreign contention samples for one attempt.

    Parameters
    ----------
    idle_profile : str, optional
        Claim idle profile (``"normal"`` or ``"strict"``), used to determine
        the unexpected-memory threshold when no workload compute PID is present.
    memory_threshold : int, optional
        Net memory threshold in MiB for unattributed memory contention checks
        under the ``"normal"`` profile.
    """

    def __init__(
        self,
        *,
        idle_profile: str = "normal",
        memory_threshold: int = 1024,
    ) -> None:
        self.idle_profile = idle_profile
        self.memory_threshold = memory_threshold
        self._samples: list[_RecordedSample] = []
        self._contested_uuids: list[str] = []
        self._observed_uuids: list[str] = []
        self.peak_foreign_memory_mib = 0
        self.peak_foreign_utilization = 0
        self.max_foreign_pids = 0

    @property
    def quality(self) -> RunQuality:
        """Return ``"degraded"`` when any foreign contention occurred, else ``"good"``."""
        return "degraded" if self._samples else "good"

    @property
    def contested_uuids(self) -> list[str]:
        """Return canonical UUIDs of leased GPUs that observed foreign contention."""
        return list(self._contested_uuids)

    @property
    def observed_uuids(self) -> list[str]:
        """Return canonical UUIDs observed on the grant during monitoring."""
        return list(self._observed_uuids)

    def observe(self, sample: Mapping[str, Any]) -> bool:
        """Inspect one ``check_contention`` reply and record foreign contention.

        Parameters
        ----------
        sample : Mapping[str, Any]
            JSON payload returned by the daemon ``check_contention`` RPC.

        Returns
        -------
        bool
            True if foreign contention was detected in this sample.
        """
        if not sample.get("active", True):
            return False
        observed_at = float(sample.get("observed_at", time.time()))
        unexpected_limit = (
            STRICT_IDLE_MEMORY_MIB
            if self.idle_profile == "strict"
            else self.memory_threshold
        )
        detected = False
        for device in sample.get("devices", ()):
            if not isinstance(device, Mapping):
                continue
            gpu_id = int(device.get("gpu_id", 0))
            gpu_uuid = str(device.get("gpu_uuid") or "")
            if gpu_uuid and gpu_uuid not in self._observed_uuids:
                self._observed_uuids.append(gpu_uuid)
            foreign_pid_count = max(0, int(device.get("foreign_pid_count", 0)))
            memory_used_mib = max(0, int(device.get("memory_used_mib", 0)))
            signal_mib = max(0, int(device.get("signal_mib", 0)))
            net_memory_mib = max(0, memory_used_mib - signal_mib)
            utilization_pct = max(0, int(device.get("utilization_pct") or 0))
            processes = device.get("processes", ())
            has_any_process = bool(processes)

            is_foreign = foreign_pid_count > 0 or (
                not has_any_process and net_memory_mib > unexpected_limit
            )
            if not is_foreign:
                continue
            detected = True
            self._samples.append(
                _RecordedSample(
                    observed_at=observed_at,
                    gpu_id=gpu_id,
                    gpu_uuid=gpu_uuid,
                    foreign_pid_count=foreign_pid_count,
                    memory_used_mib=net_memory_mib,
                    utilization_pct=utilization_pct,
                )
            )
            self.peak_foreign_memory_mib = max(
                self.peak_foreign_memory_mib, net_memory_mib
            )
            self.peak_foreign_utilization = max(
                self.peak_foreign_utilization, utilization_pct
            )
            self.max_foreign_pids = max(self.max_foreign_pids, foreign_pid_count)
            if gpu_uuid and gpu_uuid not in self._contested_uuids:
                self._contested_uuids.append(gpu_uuid)
        return detected

    def wire_summary(self) -> dict[str, Any]:
        """Return the ``complete`` RPC contention summary using numeric timestamps."""
        return {
            "peak_foreign_memory_mib": self.peak_foreign_memory_mib,
            "peak_foreign_utilization": self.peak_foreign_utilization,
            "max_foreign_pids": self.max_foreign_pids,
            "events": [
                {
                    "observed_at": item.observed_at,
                    "foreign_pid_count": item.foreign_pid_count,
                    "memory_used_mib": item.memory_used_mib,
                    "utilization_pct": item.utilization_pct,
                    "gpu_uuid": item.gpu_uuid,
                }
                for item in self._samples
            ],
        }

    def receipt_summary(self) -> ContentionSummary:
        """Return the sanitized JSON receipt contention summary."""
        return {
            "event_count": len(self._samples),
            "peak_foreign_memory_mib": self.peak_foreign_memory_mib,
            "peak_foreign_utilization": self.peak_foreign_utilization,
            "max_foreign_pids": self.max_foreign_pids,
            "events": [
                {
                    "observed_at": _iso_timestamp(item.observed_at),
                    "gpu_id": item.gpu_id,
                    "gpu_uuid": item.gpu_uuid,
                    "foreign_pid_count": item.foreign_pid_count,
                    "memory_used_mib": item.memory_used_mib,
                    "utilization_pct": item.utilization_pct,
                }
                for item in self._samples
            ],
        }


def write_receipt(path: str | Path, receipt: RunReceipt) -> None:
    """Atomically write a JSON run quality receipt to ``path``.

    Parameters
    ----------
    path : str | Path
        Destination JSON file path. Parent directories are created if needed.
    receipt : RunReceipt
        Structured run summary to serialize.
    """
    target = Path(path).expanduser()
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=target.parent, delete=False
    ) as writer:
        staged = Path(writer.name)
        try:
            json.dump(receipt, writer, ensure_ascii=False, indent=2, allow_nan=False)
            writer.write("\n")
            writer.flush()
            os.fsync(writer.fileno())
            os.replace(staged, target)
        finally:
            staged.unlink(missing_ok=True)


def wait_for_idle(
    socket_path: str,
    *,
    uuids: list[str] | None = None,
    any_eligible: bool = True,
    idle_profile: str = "normal",
    threshold: int | None = None,
    role: str = "agent",
    label: str = "",
    exclude_uuids: list[str] | None = None,
    wait_budget: float | None = None,
) -> bool:
    """Poll the arbiter ``wait_idle`` RPC until clean idle capacity returns.

    Parameters
    ----------
    socket_path : str
        Service Unix socket path.
    uuids : list[str] | None, optional
        Contested GPU UUIDs to monitor.
    any_eligible : bool, optional
        When True, succeed as soon as any eligible GPU is clean idle.
    idle_profile : str, optional
        Idle check strictness (``"normal"`` or ``"strict"``).
    threshold : int | None, optional
        Optional memory threshold override in MiB.
    role : str, optional
        Caller role for pin compatibility.
    label : str, optional
        Caller display label for owner-pin compatibility.
    exclude_uuids : list[str] | None, optional
        UUIDs to exclude from idle readiness.
    wait_budget : float | None, optional
        Maximum seconds to wait; ``None`` waits until idle.

    Returns
    -------
    bool
        True when clean idle capacity became available within ``wait_budget``.
    """
    deadline = (
        time.monotonic() + max(0.0, wait_budget)
        if wait_budget is not None
        else float("inf")
    )
    params: dict[str, Any] = {
        "uuids": list(uuids or ()),
        "any_eligible": any_eligible,
        "idle_profile": idle_profile,
        "role": role,
        "label": label,
        "exclude_uuids": list(exclude_uuids or ()),
    }
    if threshold is not None:
        params["threshold"] = threshold

    while True:
        try:
            reply = call(socket_path, "wait_idle", **params)
            if isinstance(reply, Mapping) and bool(reply.get("ready")):
                return True
        except ServiceError as exc:
            if (
                not isinstance(exc, ServiceUnavailable)
                and str(exc) != "Service is stopping"
            ):
                raise
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return False
        time.sleep(min(_WAIT_IDLE_POLL, remaining))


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


def _report_exit(
    socket_path: str,
    grant: str,
    *,
    quality: RunQuality | None = None,
    contention: dict[str, Any] | list[dict[str, Any]] | None = None,
) -> None:
    params: dict[str, Any] = {"grant": grant}
    if quality is not None:
        params["quality"] = quality
    if contention is not None:
        params["contention"] = contention
    _retry_rpc(socket_path, "complete", _EXIT_REPORT_WINDOW, **params)


def _retry_rpc(socket_path: str, operation: str, window: float, **params: Any) -> Any:
    deadline = time.monotonic() + window
    while True:
        try:
            return call(socket_path, operation, **params)
        except ServiceError as exc:
            if (
                not isinstance(exc, ServiceUnavailable)
                and str(exc) != "Service is stopping"
            ):
                raise
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise
            time.sleep(min(_RETRY, remaining))


def _remember_children(pid: int, started: str | None, known: dict[int, str]) -> None:
    if started is not None and _start_ticks(pid) == started:
        for child in collect_process_tree(pid):
            identity = _start_ticks(child)
            if identity is not None:
                known[child] = identity
    for child, identity in list(known.items()):
        if _start_ticks(child) != identity:
            known.pop(child, None)


def _signal_children(
    pid: int,
    started: str | None,
    known: dict[int, str],
    signum: signal.Signals,
    *,
    process_group: bool,
) -> None:
    _remember_children(pid, started, known)
    group_sent = False
    if process_group:
        with suppress(ProcessLookupError, PermissionError):
            # The direct child remains unreaped until group cleanup finishes.
            if os.getpgid(pid) == pid:
                for entry in Path("/proc").iterdir():
                    if not entry.name.isdecimal():
                        continue
                    with suppress(OSError, ValueError, IndexError):
                        fields = (
                            entry.joinpath("stat")
                            .read_text()
                            .rpartition(") ")[2]
                            .split()
                        )
                        if int(fields[2]) == pid:
                            member = int(entry.name)
                            identity = _start_ticks(member)
                            if identity is not None:
                                known[member] = identity
                os.killpg(pid, signum)
                group_sent = True
    for child, identity in reversed(list(known.items())):
        if _start_ticks(child) == identity:
            with suppress(ProcessLookupError, PermissionError):
                if group_sent and os.getpgid(child) == pid:
                    continue
                os.kill(child, signum)


def _finish_children(
    pid: int, started: str | None, known: dict[int, str], *, process_group: bool
) -> None:
    _signal_children(pid, started, known, signal.SIGKILL, process_group=process_group)
    deadline = time.monotonic() + 5
    while known:
        _remember_children(pid, started, known)
        if known and time.monotonic() >= deadline:
            raise ServiceError("Cannot verify workload process-tree exit")
        if known:
            time.sleep(0.01)


def _execute_attempt(
    *,
    attempt_number: int,
    settings: Settings,
    grant: str,
    ids: list[int],
    uuids: list[str],
    argv: tuple[str, ...],
    timeout: float | None,
    idle_profile: str,
    memory_threshold: int,
    contention_poll_s: float,
    cooldown_s: float,
) -> tuple[AttemptReceipt, bool]:
    """Run one supervised child attempt without interrupting on contention."""
    socket_path = settings.socket
    sorted_ids = sorted(ids)
    child: subprocess.Popen[Any] | None = None
    started: str | None = None
    known: dict[int, str] = {}
    settled = False
    prior_signals: dict[signal.Signals, Any] = {}
    interactive = False
    with suppress(OSError, ValueError):
        interactive = sys.stdin.isatty() or sys.stdout.isatty()
    tracker = ContentionTracker(
        idle_profile=idle_profile, memory_threshold=memory_threshold
    )
    timed_out = False
    received_signal: int | None = None
    hard_deadline = float("inf")
    try:
        heartbeat = _retry_rpc(socket_path, "heartbeat", 10, grant=grant)
        if not isinstance(heartbeat, Mapping) or heartbeat.get("active") is not True:
            raise ServiceError("Workload grant ended before execution")
        environment = os.environ.copy()
        environment["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, sorted_ids))
        print(
            f"Reserved {len(sorted_ids)} GPU(s): [{' '.join(map(str, sorted_ids))}] for command execution",
            flush=True,
        )
        started_wall = time.time()
        child = subprocess.Popen(
            argv, env=environment, start_new_session=not interactive
        )
        started = _start_ticks(child.pid)
        _remember_children(child.pid, started, known)

        def poll_contention() -> None:
            assert child is not None
            _remember_children(child.pid, started, known)
            try:
                sample = call(
                    socket_path,
                    "check_contention",
                    grant=grant,
                    known_pids=sorted(known),
                )
            except ServiceError as exc:
                if (
                    not isinstance(exc, ServiceUnavailable)
                    and str(exc) != "Service is stopping"
                ):
                    raise
                return
            if isinstance(sample, Mapping):
                tracker.observe(sample)

        def on_signal(signum: int, _frame: object) -> None:
            nonlocal received_signal, hard_deadline
            assert child is not None
            received_signal = signum
            hard_deadline = min(hard_deadline, time.monotonic() + _GRACE_PERIOD)
            if signum == signal.SIGTERM or not interactive:
                _signal_children(
                    child.pid,
                    started,
                    known,
                    signal.Signals(signum),
                    process_group=not interactive,
                )

        for signum in (signal.SIGINT, signal.SIGTERM):
            prior_signals[signum] = signal.signal(signum, on_signal)
        ready = time.monotonic()
        soft_deadline = ready + timeout if timeout is not None else float("inf")
        heartbeat_at, poll_at = ready + _HEARTBEAT, ready
        while (
            os.waitid(os.P_PID, child.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT) is None
        ):
            now = time.monotonic()
            if now >= soft_deadline:
                timed_out = True
                _signal_children(
                    child.pid,
                    started,
                    known,
                    signal.SIGINT,
                    process_group=not interactive,
                )
                soft_deadline = float("inf")
                hard_deadline = min(hard_deadline, now + _GRACE_PERIOD)
            if now >= hard_deadline:
                _signal_children(
                    child.pid,
                    started,
                    known,
                    signal.SIGKILL,
                    process_group=not interactive,
                )
                hard_deadline = float("inf")
            if now >= heartbeat_at:
                try:
                    result = call(socket_path, "heartbeat", grant=grant)
                    if result.get("active") is not True:
                        raise ServiceError("Workload grant ended during execution")
                    heartbeat_at = time.monotonic() + _HEARTBEAT
                except ServiceError as exc:
                    if (
                        not isinstance(exc, ServiceUnavailable)
                        and str(exc) != "Service is stopping"
                    ):
                        raise
                    heartbeat_at = time.monotonic() + _RETRY
            if now >= poll_at:
                poll_contention()
                poll_at = time.monotonic() + max(0.01, contention_poll_s)
            next_event = min(heartbeat_at, poll_at, soft_deadline, hard_deadline)
            time.sleep(min(max(0.0, next_event - time.monotonic()), 0.05))
        # A command may exit while its children still own GPU state.
        _finish_children(child.pid, started, known, process_group=not interactive)
        poll_contention()
        returncode = child.wait()
        quality = tracker.quality
        resolved_uuids = list(uuids) if uuids else tracker.observed_uuids
        contested = (
            (
                tracker.contested_uuids
                or list(resolved_uuids)
                or [str(index) for index in sorted_ids]
            )
            if quality == "degraded"
            else []
        )
        if contested:
            _retry_rpc(
                socket_path,
                "report_contention",
                10,
                uuids=contested,
                cooldown_s=cooldown_s,
                reason="mid-run foreign contention",
            )
        _report_exit(
            socket_path, grant, quality=quality, contention=tracker.wire_summary()
        )
        settled = True
        return {
            "attempt": attempt_number,
            "grant": grant,
            "gpu_ids": sorted_ids,
            "gpu_uuids": resolved_uuids,
            "started_at": _iso_timestamp(started_wall),
            "ended_at": _iso_timestamp(time.time()),
            "exit_code": returncode,
            "timed_out": timed_out,
            "quality": quality,
            "contested_uuids": contested,
            "contention": tracker.receipt_summary(),
        }, received_signal is not None or returncode < 0
    finally:
        try:
            for signum, previous in prior_signals.items():
                signal.signal(signum, previous)
            if child is not None and child.returncode is None:
                _finish_children(
                    child.pid, started, known, process_group=not interactive
                )
                child.wait(timeout=5)
        finally:
            if not settled:
                try:
                    _retry_rpc(socket_path, "abort", 10, grant=grant)
                except ServiceError as exc:
                    print(f"Cannot abort workload grant: {exc}", file=sys.stderr)


def run_workload(
    settings: Settings,
    grant: str,
    ids: list[int],
    argv: tuple[str, ...],
    timeout: float | None,
    *,
    uuids: list[str] | None = None,
    on_contention: str = "ignore",
    max_retries: int = 1,
    wait: float | None = None,
    receipt_path: str | None = None,
    idle_profile: str = "normal",
    role: str = "agent",
    label: str = "",
    threshold: int | None = None,
    acquire: AcquireCallback | None = None,
    contention_poll_s: float | None = None,
    cooldown_s: float = _DEFAULT_COOLDOWN_S,
) -> int:
    """Supervise a foreground workload with contention observation and post-run policies.

    Parameters
    ----------
    settings : Settings
        Effective service connection settings.
    grant : str
        Initial run grant identifier acquired from the arbiter.
    ids : list[int]
        Granted host GPU indices for the first attempt.
    argv : tuple[str, ...]
        Workload command and arguments.
    timeout : float | None
        Optional per-attempt execution timeout in seconds.
    uuids : list[str] | None, optional
        Canonical GPU UUIDs corresponding to ``ids``.
    on_contention : str, optional
        Post-run anti-contention policy (``"ignore"``, ``"wait_idle"``,
        ``"wait_and_retry"``, or ``"find_another_gpu"``).
    max_retries : int, optional
        Maximum retry attempts for ``"wait_and_retry"`` and
        ``"find_another_gpu"``.
    wait : float | None, optional
        Optional post-run wait budget in seconds.
    receipt_path : str | None, optional
        Optional filesystem path for writing a JSON run quality receipt.
    idle_profile : str, optional
        Idle profile (``"normal"`` or ``"strict"``) used for contention and
        post-run idle checks.
    role : str, optional
        Request role used for ``wait_idle`` checks.
    label : str, optional
        Caller label used for ``wait_idle`` owner-pin checks.
    threshold : int | None, optional
        Optional memory threshold override in MiB.
    acquire : AcquireCallback | None, optional
        Callback ``(exclude_uuids, remaining_wait) -> (grant, ids, uuids)``
        invoked to obtain fresh leases on retries.
    contention_poll_s : float | None, optional
        Seconds between mid-run ``check_contention`` polls. Defaults to
        ``_CONTENTION_POLL``.
    cooldown_s : float, optional
        Cooldown duration reported to ``report_contention`` on degraded runs.

    Returns
    -------
    int
        Exit status of the final workload attempt (negative when terminated by
        a POSIX signal).
    """
    if on_contention not in CONTENTION_POLICIES:
        raise ValueError(f"Unknown anti-contention policy {on_contention!r}")
    if max_retries < 0:
        raise ValueError("max_retries must be a nonnegative integer")

    effective_poll = (
        _CONTENTION_POLL if contention_poll_s is None else contention_poll_s
    )
    effective_threshold = settings.memory_threshold if threshold is None else threshold

    attempts: list[AttemptReceipt] = []
    current_grant = grant
    current_ids = sorted(ids)
    current_uuids = list(uuids or ())
    excluded_for_retry: list[str] = []
    retries_used = 0
    post_action = "none"
    post_wait_deadline: float | None = None
    wait_idle_satisfied: bool | None = None
    retry_error: str | None = None

    def _remaining_post_wait() -> float | None:
        if post_wait_deadline is None:
            return None
        return max(0.0, post_wait_deadline - time.monotonic())

    try:
        while True:
            attempt_record, interrupted = _execute_attempt(
                attempt_number=len(attempts) + 1,
                settings=settings,
                grant=current_grant,
                ids=current_ids,
                uuids=current_uuids,
                argv=argv,
                timeout=timeout,
                idle_profile=idle_profile,
                memory_threshold=effective_threshold,
                contention_poll_s=effective_poll,
                cooldown_s=cooldown_s,
            )
            attempts.append(attempt_record)

            if (
                attempt_record["quality"] == "good"
                or interrupted
                or attempt_record["timed_out"]
            ):
                break

            post_action = on_contention
            if post_wait_deadline is None and wait is not None:
                post_wait_deadline = time.monotonic() + wait

            if on_contention == "ignore":
                break

            if on_contention == "wait_idle":
                wait_idle_satisfied = wait_for_idle(
                    settings.socket,
                    uuids=attempt_record["contested_uuids"],
                    any_eligible=True,
                    idle_profile=idle_profile,
                    threshold=threshold,
                    role=role,
                    label=label,
                    wait_budget=_remaining_post_wait(),
                )
                break

            if retries_used >= max_retries or acquire is None:
                break

            if on_contention == "wait_and_retry":
                wait_idle_satisfied = wait_for_idle(
                    settings.socket,
                    uuids=attempt_record["contested_uuids"],
                    any_eligible=True,
                    idle_profile=idle_profile,
                    threshold=threshold,
                    role=role,
                    label=label,
                    wait_budget=_remaining_post_wait(),
                )
                if not wait_idle_satisfied:
                    retry_error = (
                        "Wait budget expired before clean idle capacity returned"
                    )
                    break
                try:
                    current_grant, current_ids, current_uuids = acquire(
                        [], _remaining_post_wait()
                    )
                except ServiceError as exc:
                    retry_error = str(exc)
                    break
                retries_used += 1
                continue

            if on_contention == "find_another_gpu":
                for contested_uuid in attempt_record["contested_uuids"]:
                    if contested_uuid not in excluded_for_retry:
                        excluded_for_retry.append(contested_uuid)
                try:
                    current_grant, current_ids, current_uuids = acquire(
                        list(excluded_for_retry), _remaining_post_wait()
                    )
                except ServiceError as exc:
                    retry_error = str(exc)
                    break
                retries_used += 1
                continue

            break
    finally:
        if attempts and receipt_path is not None:
            final_attempt = attempts[-1]
            receipt: RunReceipt = {
                "version": 1,
                "command": list(argv),
                "policy": on_contention,
                "post_action": post_action,
                "max_retries": max_retries,
                "quality": final_attempt["quality"],
                "exit_code": final_attempt["exit_code"],
                "gpu_ids": list(final_attempt["gpu_ids"]),
                "gpu_uuids": list(final_attempt["gpu_uuids"]),
                "attempts": attempts,
                "contention": final_attempt["contention"],
            }
            if wait_idle_satisfied is not None:
                receipt["wait_idle_satisfied"] = wait_idle_satisfied
            if retry_error is not None:
                receipt["retry_error"] = retry_error
            write_receipt(receipt_path, receipt)

    return attempts[-1]["exit_code"]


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
