"""Exercise the dashboard and status clients without real GPUs or an SSH host."""

import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, TypedDict

import pytest

from canhazgpu.dashboard import create_app
from canhazgpu.presentation import queue_output, report_output, status_output
from canhazgpu.projections import DeviceStatus, QueueSnapshot, ReportSnapshot
from canhazgpu.service import ServiceUnavailable

_NOW = 1_800_000_000.0
_EMPTY_QUEUE: QueueSnapshot = {
    "entries": None,
    "total_waiting": 0,
    "total_gpus_requested": 0,
    "total_gpus_allocated": 0,
}


class _StatusOptions(TypedDict):
    remote_hosts: tuple[str, ...]
    remote: str
    summary: bool
    json_output: bool
    no_color: bool
    threshold: int | None


@pytest.fixture
def devices() -> list[DeviceStatus]:
    return [
        {"gpu_id": 0, "status": "AVAILABLE", "gpu_model": "RTX 3090"},
        {
            "gpu_id": 1,
            "status": "IN_USE",
            "reservation_type": "run",
            "user": "alice",
            "duration": 3600,
            "last_heartbeat": _NOW - 1800,
            "validation_info": "[validated: 2048MB, 1 processes]",
            "gpu_model": "RTX 3090",
            "provider": "NVIDIA",
            "note": "training",
            "model_info": {"model": "sample/model"},
        },
    ]


@pytest.fixture
def stub_ssh(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> list[tuple[str, str]]:
    """Run the actual remote shell dispatch against isolated peer PATHs."""
    calls: list[tuple[str, str]] = []
    local_run = subprocess.run
    stub = tmp_path / "stub"
    stub.write_text(
        """#!/bin/sh
printf '%s\\n' "${0##*/} $*" >> "$REMOTE_CALLS"
case "$REMOTE_PEER:${0##*/}" in
    broken:canhazgpu-py)
        printf '%s\\n' 'test service unavailable' >&2
        exit 1
        ;;
    malformed:canhazgpu-py)
        printf '%s\\n' 'invalid json'
        exit 0
        ;;
esac
case "$1:$2:$#" in
    status:--json:2)
        printf '%s\\n' '[{"gpu_id": 0, "status": "AVAILABLE", "gpu_model": "RTX 3090"}]'
        ;;
    report:--json:4)
        [ "$3" = "--days" ] || exit 99
        if [ "$REMOTE_PEER" = "old-go" ]; then
            printf '%s\\n' 'unknown flag: --json' >&2
            exit 1
        fi
        printf '{"users": null, "total_gpu_hours": 0, "total_reservations": 0, '
        printf '"unique_users": 0, "start_date": "2026-01-01", "end_date": "2026-01-02", '
        printf '"days": %s}\\n' "$4"
        ;;
    *)
        printf 'unexpected arguments: %s\\n' "$*" >&2
        exit 99
        ;;
esac
"""
    )
    stub.chmod(0o755)
    both = ("canhazgpu", "canhazgpu-py")
    commands = {
        "working": both,
        "legacy": ("canhazgpu",),
        "python-only": ("canhazgpu-py",),
        "old-go": ("canhazgpu",),
        "broken": both,
        "malformed": both,
        "missing": (),
    }
    for host, executables in commands.items():
        directory = tmp_path / host
        directory.mkdir()
        (directory / "sh").symlink_to("/bin/sh")
        (directory / "calls").touch()
        for executable in executables:
            (directory / executable).symlink_to(stub)

    def run(
        arguments: list[str], **parameters: Any
    ) -> subprocess.CompletedProcess[str]:
        assert arguments[0] == "ssh"
        assert arguments[-3] == "--"
        assert parameters["timeout"] == 15
        host, command = arguments[-2:]
        if host == "offline":
            return subprocess.CompletedProcess(arguments, 255, "", "Connection refused")
        assert host in commands
        directory = tmp_path / host
        log = directory / "calls"
        offset = log.stat().st_size
        result = local_run(
            ["/bin/sh", "-c", command],
            env={"PATH": str(directory), "REMOTE_PEER": host, "REMOTE_CALLS": str(log)},
            **parameters,
        )
        with log.open() as stream:
            stream.seek(offset)
            calls.extend((host, line.strip()) for line in stream)
        return result

    monkeypatch.setattr("canhazgpu.remote.subprocess.run", run)
    return calls


def test_status_shapes_and_failed_peer(
    devices: list[DeviceStatus], stub_ssh: list[tuple[str, str]]
) -> None:
    def local(operation: str, **kwargs: object) -> object:
        assert operation == "status"
        assert kwargs == {"threshold": 1024}
        return devices

    options: _StatusOptions = {
        "remote_hosts": ("working", "offline"),
        "remote": "",
        "summary": False,
        "json_output": True,
        "no_color": True,
        "threshold": 1024,
    }
    single = json.loads(status_output(local, all_hosts=False, **options))
    assert single[0] == {
        "gpu_id": 0,
        "status": "AVAILABLE",
        "gpu_model": "RTX 3090",
        "details": "never used",
    }
    assert single[1]["duration"] == "1h 0m 0s"
    assert single[1]["type"] == "RUN"
    assert single[1]["model"] == {"model": "sample/model"}
    assert single[1]["validation"] == "2048MB, 1 processes"

    all_hosts = json.loads(status_output(local, all_hosts=True, **options))
    assert all_hosts["localhost"][1]["Duration"] == 3_600_000_000_000
    assert all_hosts["localhost"][1]["ReservationType"] == "run"
    assert all_hosts["localhost"][0]["ExpiryTime"] == "0001-01-01T00:00:00Z"
    assert all_hosts["localhost"][0]["UnreservedUsers"] is None
    assert all_hosts["working"][0]["GPUID"] == 0
    assert "Connection refused" in all_hosts["offline"]["error"]
    assert ("working", "canhazgpu-py status --json") in stub_ssh

    options["summary"] = True
    options["json_output"] = False
    table = status_output(local, all_hosts=True, **options)
    assert "GPU MODELS" in table
    assert "RTX 3090" in table
    assert "ERROR: ssh to offline" in table
    assert "\x1b[" not in table


def test_dashboard_live_shapes(
    devices: list[DeviceStatus], stub_ssh: list[tuple[str, str]]
) -> None:
    request_log: list[tuple[str, dict[str, object]]] = []
    queued_at = datetime.fromtimestamp(_NOW, UTC).isoformat().replace("+00:00", "Z")
    queue: QueueSnapshot = {
        "entries": [
            {
                "id": "q-1",
                "user": "bob",
                "actual_user": "operator",
                "requested_count": 2,
                "requested_ids": [0, 1],
                "allocated_gpus": [0],
                "reservation_type": "manual",
                "expiry_duration": 60_000_000_000,
                "enqueue_time": queued_at,
                "last_heartbeat": queued_at,
            }
        ],
        "total_waiting": 1,
        "total_gpus_requested": 2,
        "total_gpus_allocated": 1,
    }

    def local(operation: str, **kwargs: object) -> object:
        request_log.append((operation, kwargs))
        match operation:
            case "health":
                return {"running": True}
            case "status":
                return devices
            case "queue":
                return queue
            case "report":
                return {"devices": devices, "history": [], "now": _NOW, **kwargs}
        raise AssertionError(operation)

    client = create_app(
        local,
        remote_hosts=("working", "offline"),
        threshold=1024,
    ).test_client()
    home = client.get("/")
    assert home.status_code == 200
    assert b"canhazgpu Dashboard" in home.data
    assert b'data-multi-host="true"' in home.data
    for name in ("dashboard.css", "dashboard.js"):
        assert client.get(f"/static/{name}").status_code == 200

    status = client.get("/api/status").get_json()
    assert status[1]["reservation_type"] == "run"
    assert status[1]["duration"] == 3_600_000_000_000
    assert "duration" not in status[0]
    assert "expiry_time" not in status[0]
    assert "type" not in status[1]
    assert status[1]["model_info"] == {"model": "sample/model"}
    assert ("status", {"threshold": 1024}) in request_log

    assert client.get("/api/hosts").get_json() == [
        {"is_local": True, "name": "localhost"},
        {"is_local": False, "name": "working"},
        {"is_local": False, "name": "offline"},
    ]
    summaries = client.get("/api/hosts/status").get_json()
    assert summaries[0]["summary"] == {
        "total": 2,
        "available": 1,
        "in_use": 1,
        "gpu_models": "RTX 3090",
    }
    assert "error" in summaries[2]
    selected = client.get("/api/hosts/status?host=working").get_json()
    assert selected == {
        "host": "working",
        "statuses": [{"gpu_id": 0, "status": "AVAILABLE", "gpu_model": "RTX 3090"}],
    }
    assert not any(host == "outside-config" for host, _ in stub_ssh)
    assert "error" in client.get("/api/hosts/status?host=outside-config").get_json()
    assert client.get("/api/report?host=outside-config").status_code == 400
    assert not any(host == "outside-config" for host, _ in stub_ssh)

    report = client.get("/api/report?days=-4").get_json()
    assert report["days"] == 30
    assert report["total_gpu_hours"] == 1
    assert client.get("/api/report?host=working&days=7").get_json()["days"] == 7
    assert client.get("/api/report?host=offline").status_code == 500

    http_queue = client.get("/api/queue").get_json()
    projected = http_queue["entries"][0]
    assert projected["allocated_count"] == 1
    assert projected["requested_ids"] == [0, 1]
    assert set(projected).isdisjoint(
        {"actual_user", "last_heartbeat", "expiry_duration", "note"}
    )
    assert "wait_time_seconds" in projected
    assert json.loads(queue_output(queue, json_output=True)) == queue


def test_cli_report_reference_active_run_accounting(
    devices: list[DeviceStatus],
) -> None:
    snapshot: ReportSnapshot = {
        "history": [],
        "devices": devices,
        "now": _NOW,
        "days": 2,
    }
    report = json.loads(report_output(snapshot, json_output=True))
    assert report["total_gpu_hours"] == 0.5
    assert report["total_reservations"] == 1
    assert report["users"][0]["name"] == "alice"
    assert report["users"][0]["run_count"] == 1
    assert "GPU Reservation Report" in report_output(snapshot, json_output=False)
    assert json.loads(queue_output(_EMPTY_QUEUE, json_output=True))["entries"] is None


def test_pool_exposes_the_local_snapshot_during_resize(
    stub_ssh: list[tuple[str, str]],
) -> None:
    requested_bytes = 512 * 1024**2
    ready = {
        "gpu_id": 0,
        "uuid": "GPU-first",
        "actual_signal_bytes": requested_bytes,
        "ready": True,
        "observed_at": "2026-12-09T00:00:00Z",
        "error": None,
    }
    pending = {
        "gpu_id": 1,
        "uuid": "GPU-second",
        "actual_signal_bytes": None,
        "ready": False,
        "observed_at": None,
        "error": None,
    }
    starting = {
        "phase": "starting",
        "desired_state": "active",
        "revision": 2,
        "requested_signal_bytes": requested_bytes,
        "gpus": 2,
        "provider": "nvidia",
        "draining_reservations": 0,
        "devices": [ready, pending],
    }
    failed = {
        **pending,
        "actual_signal_bytes": requested_bytes // 2,
        "observed_at": "2026-12-09T00:00:01Z",
        "error": "Out of memory",
    }
    degraded = {**starting, "phase": "degraded", "devices": [ready, failed]}
    snapshots = iter((starting, degraded))

    def local(operation: str, **kwargs: object) -> object:
        assert operation == "pool_status"
        assert not kwargs
        return next(snapshots)

    client = create_app(local, remote_hosts=("working",)).test_client()
    assert b'class="section hidden" id="pool-section"' in client.get("/").data
    for expected in (starting, degraded):
        response = client.get("/api/pool")
        assert response.status_code == 200
        assert response.get_json() == expected
    assert client.post("/api/pool").status_code == 405
    assert client.get("/api/pool?host=working").status_code == 400
    assert client.get("/api/hosts/status?host=working").get_json()["statuses"]
    assert stub_ssh == [("working", "canhazgpu-py status --json")]


def test_pool_distinguishes_a_stopped_pool_from_an_absent_pool() -> None:
    absent: dict[str, object] = {
        "phase": "absent",
        "desired_state": None,
        "revision": None,
        "requested_signal_bytes": 0,
        "gpus": 0,
        "provider": None,
        "draining_reservations": 0,
        "devices": [],
    }
    stopped = {
        **absent,
        "phase": "stopped",
        "desired_state": "stopped",
        "revision": 3,
        "requested_signal_bytes": 512 * 1024**2,
        "gpus": 1,
        "provider": "nvidia",
        "devices": [
            {
                "gpu_id": 0,
                "uuid": "GPU-stopped",
                "actual_signal_bytes": 0,
                "ready": False,
                "observed_at": "2026-12-09T00:00:00Z",
                "error": None,
            }
        ],
    }
    snapshots = iter((stopped, absent))

    def local(operation: str, **kwargs: object) -> object:
        assert operation == "pool_status"
        return next(snapshots)

    client = create_app(local).test_client()
    assert b'class="section" id="pool-section"' in client.get("/").data
    for expected in (stopped, absent):
        response = client.get("/api/pool?host=localhost")
        assert response.status_code == 200
        assert response.get_json() == expected


def test_remote_only_mode(stub_ssh: list[tuple[str, str]]) -> None:
    def unavailable(operation: str, **kwargs: object) -> object:
        raise ServiceUnavailable("test service unavailable")

    client = create_app(unavailable, remote_hosts=("working",)).test_client()
    assert client.get("/api/hosts").get_json() == [
        {"name": "working", "is_local": False}
    ]
    assert client.get("/api/hosts/status").get_json()[0]["host"] == "working"
    for route in ("/api/status", "/api/queue", "/api/report", "/api/pool"):
        assert client.get(route).status_code == 503
    result = json.loads(
        status_output(
            unavailable,
            remote_hosts=("working",),
            remote="",
            all_hosts=True,
            summary=False,
            json_output=True,
            no_color=True,
            threshold=None,
        )
    )
    assert list(result) == ["working"]
    assert ("working", "canhazgpu-py status --json") in stub_ssh


def test_mixed_remote_commands_report_selected_peer_results(
    stub_ssh: list[tuple[str, str]],
) -> None:
    def unavailable(operation: str, **kwargs: object) -> object:
        raise ServiceUnavailable("test service unavailable")

    installed = {
        "working": "canhazgpu-py",
        "python-only": "canhazgpu-py",
        "legacy": "canhazgpu",
        "old-go": "canhazgpu",
        "broken": "canhazgpu-py",
        "malformed": "canhazgpu-py",
    }
    hosts = (*installed, "missing")
    client = create_app(unavailable, remote_hosts=hosts).test_client()
    statuses = {row["host"]: row for row in client.get("/api/hosts/status").get_json()}
    for host in ("working", "python-only", "legacy", "old-go"):
        assert statuses[host]["summary"]["available"] == 1
    assert "test service unavailable" in statuses["broken"]["error"]
    assert "invalid JSON from malformed" in statuses["malformed"]["error"]
    assert "canhazgpu-py and canhazgpu" in statuses["missing"]["error"]
    assert sorted(stub_ssh) == sorted(
        (host, f"{name} status --json") for host, name in installed.items()
    )

    stub_ssh.clear()
    for host in ("working", "python-only", "legacy"):
        assert client.get(f"/api/report?host={host}&days=7").get_json()["days"] == 7
    failures = {
        "old-go": b"too old to provide JSON GPU utilization reports",
        "broken": b"test service unavailable",
        "malformed": b"invalid JSON from malformed",
        "missing": b"canhazgpu-py and canhazgpu",
    }
    for host, message in failures.items():
        report = client.get(f"/api/report?host={host}&days=7")
        assert report.status_code == 500
        assert message in report.data
    assert stub_ssh == [
        (host, f"{name} report --json --days 7") for host, name in installed.items()
    ]


def test_demo_runs_without_service_or_ssh(stub_ssh: list[tuple[str, str]]) -> None:
    def unavailable(operation: str, **kwargs: object) -> object:
        raise AssertionError(operation)

    client = create_app(
        unavailable, demo=True, remote_hosts=("simulated",)
    ).test_client()
    home = client.get("/").data
    assert b"(DEMO)" in home
    assert b"Local Pool (Simulated)" in home
    assert len(client.get("/api/status").get_json()) == 8
    pool = client.get("/api/pool").get_json()
    assert pool["simulated"] is True
    assert pool["phase"] == "degraded"
    failed, ready = pool["devices"][:2]
    assert ready["actual_signal_bytes"] == pool["requested_signal_bytes"]
    assert ready["ready"] is True
    assert failed["actual_signal_bytes"] < pool["requested_signal_bytes"]
    assert failed["ready"] is False
    assert "Simulated" in failed["error"]
    assert client.get("/api/pool?host=simulated").status_code == 400
    assert client.get("/api/queue").get_json()["total_waiting"] == 2
    assert client.get("/api/hosts/status?host=simulated").get_json()["statuses"]
    assert client.get("/api/report?host=simulated&days=7").get_json()["days"] == 7
    assert stub_ssh == []
