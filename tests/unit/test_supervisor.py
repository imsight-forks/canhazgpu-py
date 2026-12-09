"""Exercise supervisor retries, non-interrupting contention tracking, and policies."""

import json
import os
import signal
import sys
from pathlib import Path
from typing import Any

import pytest

from canhazgpu import supervisor
from canhazgpu.config import Settings
from canhazgpu.service import ServiceError, ServiceUnavailable


def _dummy_settings(root: Path) -> Settings:
    return Settings(
        config=None,
        socket=str(root / "control.sock"),
        db_path=str(root / "state.sqlite3"),
        group=None,
        backend="sqlite",
        memory_threshold=1024,
        redis_host="localhost",
        redis_port=6379,
        redis_db=0,
        remote_hosts=(),
        foreground=False,
        launch_path=str(root / "launch.json"),
    )


def test_exit_replays_after_service_shutdown(monkeypatch: pytest.MonkeyPatch) -> None:
    attempts: list[str] = []

    def complete(_socket: str, _operation: str, *, grant: str) -> dict[str, bool]:
        attempts.append(grant)
        if len(attempts) == 1:
            raise ServiceError("Service is stopping")
        return {"active": False}

    monkeypatch.setattr(supervisor, "call", complete)
    monkeypatch.setattr(supervisor, "_RETRY", 0)
    supervisor._report_exit("/unused", "finished")
    assert attempts == ["finished", "finished"]


def test_initial_heartbeat_failure_aborts_before_spawning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = []

    def invoke(_socket, operation, **_):
        calls.append(operation)
        return {"active": False}

    monkeypatch.setattr(supervisor, "call", invoke)
    monkeypatch.setattr(
        supervisor.subprocess,
        "Popen",
        lambda *_, **__: pytest.fail("Spawned without a live grant"),
    )
    with pytest.raises(ServiceError, match="ended before execution"):
        supervisor.run_workload(
            _dummy_settings(tmp_path), "ended", [0], ("unused",), None
        )
    assert calls == ["heartbeat", "abort"]


def test_process_group_is_only_inspected_before_leader_is_reaped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    getpgid = os.getpgid
    inspected = []

    def inspect_unreaped(pid: int) -> int:
        # A reaped leader permits PID/PGID reuse by an unrelated process.
        os.waitid(os.P_PID, pid, os.WEXITED | os.WNOHANG | os.WNOWAIT)
        inspected.append(pid)
        return getpgid(pid)

    monkeypatch.setattr(supervisor.os, "getpgid", inspect_unreaped)
    monkeypatch.setattr(supervisor.sys.stdin, "isatty", lambda: False)
    monkeypatch.setattr(supervisor.sys.stdout, "isatty", lambda: False)
    monkeypatch.setattr(
        supervisor, "call", lambda *_args, **_kwargs: {"active": True, "devices": []}
    )
    assert (
        supervisor.run_workload(
            _dummy_settings(tmp_path),
            "grant",
            [0],
            (sys.executable, "-c", "pass"),
            None,
        )
        == 0
    )
    assert inspected


@pytest.mark.parametrize("termination", ["timeout", "sigterm", "failure"])
def test_supervisor_cleans_forked_descendants(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, termination: str
) -> None:
    pids_file = tmp_path / "pids"
    operations = []
    signalled = False

    def invoke(_socket, operation, **_):
        nonlocal signalled
        operations.append(operation)
        if operation == "check_contention" and pids_file.exists() and not signalled:
            signalled = True
            if termination == "sigterm":
                os.kill(os.getpid(), signal.SIGTERM)
            elif termination == "failure":
                raise RuntimeError("test observer failed")
        return {"active": True, "devices": []}

    monkeypatch.setattr(supervisor, "call", invoke)
    monkeypatch.setattr(supervisor, "_GRACE_PERIOD", 0.05)
    code = """import os, signal, sys, time
from pathlib import Path
signal.signal(signal.SIGINT, signal.SIG_IGN)
signal.signal(signal.SIGTERM, signal.SIG_IGN)
child=os.fork()
if child == 0:
    time.sleep(60)
    os._exit(0)
Path(sys.argv[1]).write_text(str(os.getpid()) + " " + str(child))
time.sleep(60)
"""
    try:
        if termination == "failure":
            with pytest.raises(RuntimeError, match="observer failed"):
                supervisor.run_workload(
                    _dummy_settings(tmp_path),
                    "fork",
                    [0],
                    (sys.executable, "-c", code, str(pids_file)),
                    None,
                    contention_poll_s=0.01,
                )
            assert "abort" in operations
        else:
            assert (
                supervisor.run_workload(
                    _dummy_settings(tmp_path),
                    "fork",
                    [0],
                    (sys.executable, "-c", code, str(pids_file)),
                    0.2 if termination == "timeout" else None,
                    contention_poll_s=0.01,
                )
                == -signal.SIGKILL
            )
        assert pids_file.exists()
        assert all(
            supervisor._start_ticks(int(pid)) is None
            for pid in pids_file.read_text().split()
        )
    finally:
        if pids_file.exists():
            for pid in pids_file.read_text().split():
                if supervisor._start_ticks(int(pid)) is not None:
                    os.kill(int(pid), signal.SIGKILL)


def test_permanent_rpc_errors_surface_and_transient_reports_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = 0

    def invoke(*_, **__):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise ServiceUnavailable("restart")
        return {"active": True}

    monkeypatch.setattr(supervisor, "call", invoke)
    monkeypatch.setattr(supervisor, "_RETRY", 0)
    supervisor._retry_rpc("unused", "report_contention", 1)
    assert calls == 2

    def permanent(*_, **__):
        raise ServiceError("invalid grant")

    monkeypatch.setattr(supervisor, "call", permanent)
    with pytest.raises(ServiceError, match="invalid grant"):
        supervisor._report_exit("unused", "grant")
    with pytest.raises(ServiceError, match="invalid grant"):
        supervisor.wait_for_idle("unused", wait_budget=1)


def test_exhausted_alternate_gpus_preserve_completed_receipt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def invoke(_socket, operation, **_):
        if operation == "check_contention":
            return {
                "active": True,
                "devices": [
                    {
                        "gpu_uuid": "fake:0",
                        "foreign_pid_count": 1,
                        "processes": [{"memory_mib": 1}],
                    }
                ],
            }
        return {"active": True}

    def exhausted(*_):
        raise ServiceError("Unsatisfiable GPU selection after exclusions and pins")

    monkeypatch.setattr(supervisor, "call", invoke)
    receipt = tmp_path / "receipt.json"
    result = supervisor.run_workload(
        _dummy_settings(tmp_path),
        "initial",
        [0],
        (sys.executable, "-c", "pass"),
        None,
        uuids=["fake:0"],
        on_contention="find_another_gpu",
        max_retries=2,
        acquire=exhausted,
        receipt_path=str(receipt),
    )
    assert result == 0
    evidence = json.loads(receipt.read_text())
    assert evidence["quality"] == "degraded" and len(evidence["attempts"]) == 1
    assert "Unsatisfiable" in evidence["retry_error"]


def test_contention_tracker_classifies_clean_foreign_and_sanitized_evidence() -> None:
    tracker = supervisor.ContentionTracker(idle_profile="strict", memory_threshold=1024)
    assert not tracker.observe(
        {
            "active": True,
            "observed_at": 1_800_000_000.0,
            "devices": [
                {
                    "gpu_id": 0,
                    "gpu_uuid": "GPU-0",
                    "memory_used_mib": 512,
                    "signal_mib": 512,
                    "utilization_pct": 0,
                    "processes": [{"pid": 123, "name": "python", "user": "me"}],
                    "foreign_pids": [],
                    "foreign_pid_count": 0,
                }
            ],
        }
    )
    assert tracker.quality == "good"
    assert tracker.receipt_summary()["event_count"] == 0

    # Foreign compute PID detected; sanitized receipt omits foreign PIDs/users/names.
    assert tracker.observe(
        {
            "active": True,
            "observed_at": 1_800_000_001.0,
            "devices": [
                {
                    "gpu_id": 0,
                    "gpu_uuid": "GPU-0",
                    "memory_used_mib": 768,
                    "signal_mib": 512,
                    "utilization_pct": 85,
                    "processes": [
                        {"pid": 99999, "name": "secret-job", "user": "otheruser"}
                    ],
                    "foreign_pids": [99999],
                    "foreign_pid_count": 1,
                }
            ],
        }
    )
    assert tracker.quality == "degraded"
    assert tracker.contested_uuids == ["GPU-0"]
    summary = tracker.receipt_summary()
    assert summary["event_count"] == 1
    assert summary["peak_foreign_memory_mib"] == 256
    assert summary["peak_foreign_utilization"] == 85
    assert summary["max_foreign_pids"] == 1
    serialized = json.dumps(summary)
    assert "99999" not in serialized
    assert "otheruser" not in serialized
    assert "secret-job" not in serialized

    # Unattributed memory spike with zero compute PIDs under strict profile (> 4 MiB).
    mem_tracker = supervisor.ContentionTracker(
        idle_profile="strict", memory_threshold=1024
    )
    assert mem_tracker.observe(
        {
            "active": True,
            "observed_at": 1_800_000_002.0,
            "devices": [
                {
                    "gpu_id": 1,
                    "gpu_uuid": "GPU-1",
                    "memory_used_mib": 120,
                    "signal_mib": 0,
                    "utilization_pct": 0,
                    "processes": [],
                    "foreign_pids": [],
                    "foreign_pid_count": 0,
                }
            ],
        }
    )
    assert mem_tracker.quality == "degraded"
    assert mem_tracker.contested_uuids == ["GPU-1"]


def test_mid_run_contention_never_interrupts_child_and_policy_ignore(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple[str, dict[str, Any]]] = []
    polls = 0
    seen_signal_marker = tmp_path / "finished-normally"

    def fake_call(_socket: str, operation: str, **params: Any) -> dict[str, Any]:
        nonlocal polls
        calls.append((operation, params))
        if operation == "heartbeat":
            return {"active": True}
        if operation == "check_contention":
            polls += 1
            return {
                "active": True,
                "observed_at": 1_800_000_000.0 + polls,
                "devices": [
                    {
                        "gpu_id": 2,
                        "gpu_uuid": "fake:2",
                        "memory_used_mib": 320,
                        "signal_mib": 0,
                        "utilization_pct": 92,
                        "processes": [
                            {"pid": 77777, "name": "ext", "user": "stranger"}
                        ],
                        "foreign_pids": [77777],
                        "foreign_pid_count": 1,
                    }
                ],
            }
        if operation in {"complete", "report_contention"}:
            return {"active": True}
        raise AssertionError(f"unexpected RPC {operation}")

    monkeypatch.setattr(supervisor, "call", fake_call)
    child_code = (
        "import pathlib, signal, sys, time\n"
        "got = []\n"
        "signal.signal(signal.SIGINT, lambda *_: got.append('INT'))\n"
        "signal.signal(signal.SIGTERM, lambda *_: got.append('TERM'))\n"
        "time.sleep(0.15)\n"
        "pathlib.Path(sys.argv[1]).write_text(','.join(got) or 'clean')\n"
        "sys.exit(7)\n"
    )
    receipt_path = tmp_path / "ignore-receipt.json"
    exit_code = supervisor.run_workload(
        _dummy_settings(tmp_path),
        "grant-1",
        [2],
        (sys.executable, "-c", child_code, str(seen_signal_marker)),
        timeout=None,
        uuids=["fake:2"],
        on_contention="ignore",
        receipt_path=str(receipt_path),
        contention_poll_s=0.02,
    )
    assert exit_code == 7
    assert seen_signal_marker.read_text() == "clean"
    assert polls >= 2

    complete_calls = [params for op, params in calls if op == "complete"]
    assert len(complete_calls) == 1
    assert complete_calls[0]["quality"] == "degraded"
    assert complete_calls[0]["contention"]["peak_foreign_utilization"] == 92

    report_calls = [params for op, params in calls if op == "report_contention"]
    assert len(report_calls) == 1
    assert report_calls[0]["uuids"] == ["fake:2"]
    assert not any(op == "wait_idle" for op, _ in calls)
    op_names = [op for op, _ in calls]
    assert op_names.index("report_contention") < op_names.index("complete")

    receipt = json.loads(receipt_path.read_text())
    assert receipt["quality"] == "degraded"
    assert receipt["post_action"] == "ignore"
    assert receipt["exit_code"] == 7
    assert len(receipt["attempts"]) == 1
    assert receipt["attempts"][0]["gpu_uuids"] == ["fake:2"]


def test_post_run_policy_wait_idle_waits_without_rerunning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_counter = tmp_path / "runs.txt"
    wait_calls = 0

    def fake_call(_socket: str, operation: str, **params: Any) -> dict[str, Any]:
        nonlocal wait_calls
        if operation == "heartbeat":
            return {"active": True}
        if operation == "check_contention":
            return {
                "active": True,
                "observed_at": 1_800_000_000.0,
                "devices": [
                    {
                        "gpu_id": 0,
                        "gpu_uuid": "fake:0",
                        "memory_used_mib": 200,
                        "signal_mib": 0,
                        "utilization_pct": 50,
                        "processes": [{"pid": 88888, "name": "ext", "user": "other"}],
                        "foreign_pids": [88888],
                        "foreign_pid_count": 1,
                    }
                ],
            }
        if operation == "wait_idle":
            wait_calls += 1
            return {"ready": wait_calls >= 2, "idle_uuids": ["fake:0"], "idle_ids": [0]}
        return {"active": True}

    monkeypatch.setattr(supervisor, "call", fake_call)
    monkeypatch.setattr(supervisor, "_WAIT_IDLE_POLL", 0.01)

    child_code = (
        "import pathlib, sys\n"
        "p = pathlib.Path(sys.argv[1])\n"
        "p.write_text((p.read_text() if p.exists() else '') + 'x')\n"
        "sys.exit(3)\n"
    )
    receipt_path = tmp_path / "wait-idle-receipt.json"
    exit_code = supervisor.run_workload(
        _dummy_settings(tmp_path),
        "grant-wait",
        [0],
        (sys.executable, "-c", child_code, str(run_counter)),
        timeout=None,
        uuids=["fake:0"],
        on_contention="wait_idle",
        wait=5.0,
        receipt_path=str(receipt_path),
        contention_poll_s=0.01,
    )
    assert exit_code == 3
    assert run_counter.read_text() == "x"
    assert wait_calls == 2
    receipt = json.loads(receipt_path.read_text())
    assert receipt["quality"] == "degraded"
    assert receipt["post_action"] == "wait_idle"
    assert receipt["wait_idle_satisfied"] is True
    assert len(receipt["attempts"]) == 1


def test_post_run_policy_wait_and_retry_and_max_retries_bound(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    contended_by_grant = {"grant-1": True, "grant-2": True, "grant-3": False}
    wait_calls = 0
    acquired: list[tuple[list[str], float | None]] = []

    def fake_call(_socket: str, operation: str, **params: Any) -> dict[str, Any]:
        nonlocal wait_calls
        if operation == "heartbeat":
            return {"active": True}
        if operation == "check_contention":
            noisy = contended_by_grant[params["grant"]]
            return {
                "active": True,
                "observed_at": 1_800_000_000.0,
                "devices": [
                    {
                        "gpu_id": 0,
                        "gpu_uuid": "fake:0",
                        "memory_used_mib": 300 if noisy else 0,
                        "signal_mib": 0,
                        "utilization_pct": 80 if noisy else 0,
                        "processes": (
                            [{"pid": 55555, "name": "ext", "user": "other"}]
                            if noisy
                            else []
                        ),
                        "foreign_pids": [55555] if noisy else [],
                        "foreign_pid_count": 1 if noisy else 0,
                    }
                ],
            }
        if operation == "wait_idle":
            wait_calls += 1
            return {"ready": True, "idle_uuids": ["fake:0"], "idle_ids": [0]}
        return {"active": True}

    next_grants = iter([("grant-2", [0], ["fake:0"]), ("grant-3", [0], ["fake:0"])])

    def fake_acquire(
        exclude_uuids: list[str], remaining_wait: float | None
    ) -> tuple[str, list[int], list[str]]:
        acquired.append((exclude_uuids, remaining_wait))
        return next(next_grants)

    monkeypatch.setattr(supervisor, "call", fake_call)
    monkeypatch.setattr(supervisor, "_WAIT_IDLE_POLL", 0.01)

    receipt_path = tmp_path / "retry-receipt.json"
    exit_code = supervisor.run_workload(
        _dummy_settings(tmp_path),
        "grant-1",
        [0],
        (sys.executable, "-c", "print('ok')"),
        timeout=None,
        uuids=["fake:0"],
        on_contention="wait_and_retry",
        max_retries=2,
        wait=10.0,
        receipt_path=str(receipt_path),
        acquire=fake_acquire,
        contention_poll_s=0.01,
    )
    assert exit_code == 0
    assert wait_calls == 2
    assert len(acquired) == 2
    receipt = json.loads(receipt_path.read_text())
    assert receipt["quality"] == "good"
    assert receipt["post_action"] == "wait_and_retry"
    assert [a["quality"] for a in receipt["attempts"]] == [
        "degraded",
        "degraded",
        "good",
    ]


def test_post_run_policy_find_another_gpu_migrates_and_writes_receipt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen_visible: list[str] = []
    seen_excludes: list[list[str]] = []
    reported: list[list[str]] = []
    log_path = tmp_path / "visible.log"

    def fake_call(_socket: str, operation: str, **params: Any) -> dict[str, Any]:
        if operation == "heartbeat":
            return {"active": True}
        if operation == "check_contention":
            on_gpu0 = params["grant"] == "grant-gpu0"
            return {
                "active": True,
                "observed_at": 1_800_000_000.0,
                "devices": [
                    {
                        "gpu_id": 0 if on_gpu0 else 1,
                        "gpu_uuid": "fake:0" if on_gpu0 else "fake:1",
                        "memory_used_mib": 400 if on_gpu0 else 0,
                        "signal_mib": 0,
                        "utilization_pct": 90 if on_gpu0 else 0,
                        "processes": (
                            [{"pid": 44444, "name": "ext", "user": "other"}]
                            if on_gpu0
                            else []
                        ),
                        "foreign_pids": [44444] if on_gpu0 else [],
                        "foreign_pid_count": 1 if on_gpu0 else 0,
                    }
                ],
            }
        if operation == "report_contention":
            reported.append(list(params["uuids"]))
            return {"marked": params["uuids"]}
        return {"active": True}

    def fake_acquire(
        exclude_uuids: list[str], _remaining_wait: float | None
    ) -> tuple[str, list[int], list[str]]:
        seen_excludes.append(list(exclude_uuids))
        return ("grant-gpu1", [1], ["fake:1"])

    monkeypatch.setattr(supervisor, "call", fake_call)
    child_code = (
        "import os, pathlib, sys\n"
        "p = pathlib.Path(sys.argv[1])\n"
        "p.write_text((p.read_text() if p.exists() else '') + os.environ['CUDA_VISIBLE_DEVICES'] + '\\n')\n"
    )
    receipt_path = tmp_path / "migrate-receipt.json"
    exit_code = supervisor.run_workload(
        _dummy_settings(tmp_path),
        "grant-gpu0",
        [0],
        (sys.executable, "-c", child_code, str(log_path)),
        timeout=None,
        uuids=["fake:0"],
        on_contention="find_another_gpu",
        max_retries=1,
        receipt_path=str(receipt_path),
        acquire=fake_acquire,
        contention_poll_s=0.01,
    )
    assert exit_code == 0
    seen_visible = log_path.read_text().splitlines()
    assert seen_visible == ["0", "1"]
    assert reported == [["fake:0"]]
    assert seen_excludes == [["fake:0"]]

    receipt = json.loads(receipt_path.read_text())
    assert receipt["quality"] == "good"
    assert receipt["post_action"] == "find_another_gpu"
    assert receipt["exit_code"] == 0
    assert receipt["gpu_ids"] == [1]
    assert receipt["gpu_uuids"] == ["fake:1"]
    assert len(receipt["attempts"]) == 2
    assert receipt["attempts"][0]["quality"] == "degraded"
    assert receipt["attempts"][0]["gpu_ids"] == [0]
    assert receipt["attempts"][1]["quality"] == "good"
    assert receipt["attempts"][1]["gpu_ids"] == [1]
