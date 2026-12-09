"""Exercise the installed allocator lifecycle over a real Unix socket."""

import json
import os
import signal
import socket
import stat
import struct
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import asdict, replace
from pathlib import Path

import pytest

from canhazgpu.config import Settings
from canhazgpu.service import (
    ServiceError,
    ServiceUnavailable,
    _peer_scope,
    call,
    restart,
    selected_socket,
    start,
    status,
    stop,
)
from canhazgpu.state import boot_id, proc_start


def settings_at(root: Path) -> Settings:
    """Return isolated settings for one lifecycle test."""
    return Settings(
        config=None,
        socket=str(root / "service.sock"),
        db_path=str(root / "pool.db"),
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


def test_group_socket_peers_receive_client_privileges() -> None:
    assert _peer_scope("admin", 1001, 1000) == "client"
    assert _peer_scope("admin", 1000, 1000) == "admin"
    assert _peer_scope("admin", 0, 1000) == "admin"
    assert _peer_scope("client", 1000, 1000) == "client"


@contextmanager
def _delayed_service(settings: Settings, root: Path):
    code = """import json, sys, time
from pathlib import Path
from canhazgpu.config import Settings
from canhazgpu.pools import PoolSignals
from canhazgpu.service import _serve
root = Path(sys.argv[2])
original = PoolSignals._observe
def delayed(self, pool, **kwargs):
    if (root / "pause").exists():
        (root / "entered").touch()
        deadline = time.monotonic() + 5
        while not (root / "resume").exists() and time.monotonic() < deadline:
            time.sleep(0.01)
    return original(self, pool, **kwargs)
PoolSignals._observe = delayed
_serve(Settings(**json.loads(sys.argv[1])), "slow-test")
"""
    process = subprocess.Popen(
        [sys.executable, "-c", code, json.dumps(asdict(settings)), str(root)]
    )
    try:
        deadline = time.monotonic() + 5
        while not status(settings)["running"] and time.monotonic() < deadline:
            assert process.poll() is None
            time.sleep(0.01)
        assert status(settings)["running"]
        yield
    finally:
        (root / "resume").touch()
        if process.poll() is None:
            process.terminate()
        process.wait(timeout=10)


@pytest.mark.parametrize("disconnect", [False, True])
def test_slow_claim_keeps_admin_responsive_and_aborts_disconnected_grant(
    tmp_path: Path, disconnect: bool
) -> None:
    settings = settings_at(tmp_path)
    with _delayed_service(settings, tmp_path):
        call(
            settings.socket,
            "pool_create",
            provider="fake",
            eligible_gpus=["fake:0", "fake:1"],
        )
        call(settings.socket, "pool_start")
        (tmp_path / "pause").touch()
        params = {
            "request_id": "slow",
            "kind": "run",
            "count": 1,
            "clean_vram": True,
            "eligible_uuids": ["fake:0"],
        }
        with socket.socket(socket.AF_UNIX) as connection:
            connection.connect(settings.socket)
            connection.sendall(
                json.dumps(
                    {"version": 1, "operation": "claim", "params": params}
                ).encode()
                + b"\n"
            )
            deadline = time.monotonic() + 3
            while not (tmp_path / "entered").exists() and time.monotonic() < deadline:
                time.sleep(0.01)
            assert (tmp_path / "entered").exists()
            started = time.monotonic()
            assert call(settings.socket, "verify_grant", grant="unknown") == {
                "verified": False
            }
            assert (
                call(settings.socket, "fence", gpu_uuid="fake:1")["status"] == "FENCED"
            )
            assert time.monotonic() - started < 1
            if disconnect:
                connection.shutdown(socket.SHUT_RDWR)
                connection.close()
            (tmp_path / "resume").touch()
            if not disconnect:
                with connection.makefile("rb") as reader:
                    reply = json.loads(reader.readline())
                assert reply["result"]["state"] == "granted"
                call(settings.socket, "abort", grant=reply["result"]["grant"])
        deadline = time.monotonic() + 3
        while call(settings.socket, "fence", gpu_uuid="fake:0")["lease_active"]:
            assert time.monotonic() < deadline
            time.sleep(0.01)


def test_restart_drains_idle_client_before_rebinding(tmp_path: Path) -> None:
    settings = settings_at(tmp_path)
    start(settings)
    try:
        with socket.socket(socket.AF_UNIX) as idle:
            idle.connect(settings.socket)
            started = time.monotonic()
            assert restart(settings, {})["running"]
            assert time.monotonic() - started < 10
        assert status(settings)["running"]
    finally:
        stop(settings)


@pytest.mark.parametrize("dual", [False, True])
def test_group_socket_directories_are_traversable(tmp_path: Path, dual: bool) -> None:
    settings = replace(
        settings_at(tmp_path),
        socket=str(tmp_path / "sockets" / "admin.sock"),
        group=str(os.getgid()),
    )
    if dual:
        settings = replace(
            settings, client_socket=str(tmp_path / "agents" / "nested" / "client.sock")
        )
    start(settings)
    try:
        endpoint = Path(settings.client_socket or settings.socket)
        assert stat.S_IMODE(endpoint.parent.stat().st_mode) == 0o750
        assert endpoint.parent.stat().st_gid == os.getgid()
        assert stat.S_IMODE(endpoint.stat().st_mode) == 0o660
        if dual:
            assert stat.S_IMODE(Path(settings.socket).stat().st_mode) == 0o600
            assert stat.S_IMODE(endpoint.parent.parent.stat().st_mode) == 0o750
    finally:
        stop(settings)


def test_lifecycle_reuses_flag_settings_and_manual_grant(tmp_path: Path) -> None:
    settings = settings_at(tmp_path)
    assert not status(settings)["running"]
    with pytest.raises(ServiceUnavailable, match="canhazgpu-py service start"):
        call(settings.socket, "status")
    # A stopped instance can leave its own socket inode after a crash.
    with socket.socket(socket.AF_UNIX) as stale:
        stale.bind(settings.socket)

    start(settings)
    try:
        assert not status(settings)["initialized"]
        with pytest.raises(ServiceError, match="canhazgpu-py admin --gpus"):
            call(settings.socket, "status")
        call(settings.socket, "admin", gpus=2, provider="fake")
        grant = call(
            settings.socket,
            "claim",
            request_id="manual",
            count=2,
            kind="manual",
            duration=3600,
            label="bencher",
        )
        assert grant["ids"] == [0, 1]
        assert (
            call(
                settings.socket,
                "claim",
                request_id="manual",
                count=2,
                kind="manual",
                duration=3600,
                label="bencher",
            )
            == grant
        )

        other = settings_at(tmp_path / "second")
        with pytest.raises(ServiceError, match="already manages"):
            start(other)
        with pytest.raises(ServiceError, match="switch"):
            restart(settings, {"db_path": other.db_path})

        default_socket = replace(settings, socket="/run/canhazgpu/control.sock")
        assert selected_socket(default_socket) == settings.socket
        with pytest.raises(ServiceError, match="matching instance"):
            call(settings.socket, "stop", instance="other")
        assert stop(default_socket)["running"] is False
        result = restart(default_socket, {"memory_threshold": 512})
        assert result["initialized"]
        assert result["socket"] == settings.socket
        assert all(
            device["status"] == "IN_USE" for device in call(settings.socket, "status")
        )
        assert call(settings.socket, "release") == {"ids": [0, 1]}
        assert len(call(settings.socket, "report")["history"]) == 2
    finally:
        if status(settings)["running"]:
            stop(settings)


def test_ordinary_file_at_socket_is_preserved(tmp_path: Path) -> None:
    settings = settings_at(tmp_path)
    endpoint = Path(settings.socket)
    endpoint.write_text("existing file")
    with pytest.raises(ServiceError, match="Refusing to replace"):
        start(settings)
    assert endpoint.read_text() == "existing file"


def _wait_pool(settings: Settings, phase: str) -> dict:
    until = time.monotonic() + 10
    while time.monotonic() < until:
        value = call(settings.socket, "pool_status")
        if value["phase"] == phase:
            return value
        time.sleep(0.05)
    raise AssertionError(f"Pool did not reach {phase}: {value}")


def test_pool_concurrent_updates_and_restart_while_draining(tmp_path: Path) -> None:
    settings = settings_at(tmp_path)
    start(settings)
    try:
        assert (
            call(settings.socket, "pool_create", gpus=2, provider="fake")["phase"]
            == "stopped"
        )
        call(settings.socket, "pool_start")
        with ThreadPoolExecutor(max_workers=2) as executor:
            updates = [
                executor.submit(call, settings.socket, "pool_set", signal_bytes=size)
                for size in (1024, 2048)
            ]
            replied = sorted(
                (item.result() for item in updates), key=lambda x: x["revision"]
            )
        assert replied[0]["revision"] + 1 == replied[1]["revision"]
        desired = replied[1]["requested_signal_bytes"]
        before = _wait_pool(settings, "active")
        assert all(row["actual_signal_bytes"] == desired for row in before["devices"])
        grant = call(
            settings.socket, "claim", request_id="hold", kind="manual", duration=60
        )
        assert grant["state"] == "granted"
        assert call(settings.socket, "pool_stop")["phase"] == "draining"
        restart(settings, {})
        assert _wait_pool(settings, "draining")["draining_reservations"] == 1
        with pytest.raises(ServiceError, match="draining"):
            call(settings.socket, "claim", request_id="other", nonblock=True)
        assert call(settings.socket, "release")["ids"] == grant["ids"]
        stopped = _wait_pool(settings, "stopped")
        assert all(row["actual_signal_bytes"] == 0 for row in stopped["devices"])
        assert stopped["requested_signal_bytes"] == desired
        restart(settings, {})
        assert _wait_pool(settings, "stopped")["requested_signal_bytes"] == desired
        assert call(settings.socket, "pool_delete")["phase"] == "absent"
    finally:
        if status(settings)["running"]:
            stop(settings)


def test_active_pool_uses_current_observation_after_service_crash(
    tmp_path: Path,
) -> None:
    settings = settings_at(tmp_path)
    original = start(settings)["instance"]
    try:
        call(settings.socket, "pool_create", gpus=1, provider="fake", signal_bytes=512)
        call(settings.socket, "pool_start")
        _wait_pool(settings, "active")
        call(settings.socket, "pool_set", signal_bytes=1024)
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
            connection.connect(settings.socket)
            pid, uid, _ = struct.unpack(
                "3i", connection.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12)
            )
        assert pid != os.getpid() and uid == os.geteuid()
        assert status(settings)["instance"] == original
        os.kill(pid, signal.SIGKILL)
        deadline = time.monotonic() + 10
        while status(settings)["running"] and time.monotonic() < deadline:
            time.sleep(0.05)
        recovered = restart(settings, {})
        assert recovered["instance"] != original
        active = _wait_pool(settings, "active")
        assert active["requested_signal_bytes"] == 1024
        assert active["devices"][0]["actual_signal_bytes"] == 1024
        assert active["devices"][0]["ready"]
    finally:
        if status(settings)["running"]:
            stop(settings)


def test_dual_socket_trust_boundaries_and_permissions(tmp_path: Path) -> None:
    admin_sock = tmp_path / "admin.sock"
    client_sock = tmp_path / "client.sock"
    same_sock_settings = replace(
        settings_at(tmp_path),
        socket=str(admin_sock),
        client_socket=str(admin_sock),
    )
    with pytest.raises(ServiceError, match="distinct from the admin socket"):
        start(same_sock_settings)

    settings = replace(
        settings_at(tmp_path),
        socket=str(admin_sock),
        client_socket=str(client_sock),
        client_group=str(os.getegid()),
    )
    health = start(settings)
    try:
        assert health["socket_scope"] == "admin"
        assert health["client_socket"] == str(client_sock)
        assert stat.S_IMODE(admin_sock.stat().st_mode) == 0o600
        assert stat.S_IMODE(client_sock.stat().st_mode) == 0o660

        client_health = call(str(client_sock), "health")
        assert client_health["running"] is True
        assert client_health["socket_scope"] == "client"
        assert client_health["instance"] == health["instance"]

        # Admin initializes and starts a 3-GPU pool with a judge pin on GPU 2.
        call(
            str(admin_sock),
            "pool_create",
            gpus=3,
            provider="fake",
            signal_bytes=512 * 1024**2,
            standby_gpus=2,
        )
        call(str(admin_sock), "pool_pin", gpu=2, role="judge")
        call(str(admin_sock), "pool_start")
        _wait_pool(settings, "active")

        # Client socket can read status / pool_status / queue / report.
        assert call(str(client_sock), "pool_status")["phase"] == "active"
        assert len(call(str(client_sock), "status")) == 3

        # Client socket cannot stop the service or mutate pool / pins / fences.
        with pytest.raises(ServiceError, match="Operator authorization"):
            call(str(client_sock), "stop", instance=health["instance"])
        for method, params in (
            ("admin", {"gpus": 1, "provider": "fake", "force": True}),
            ("pool_set", {"signal_bytes": 0}),
            ("pool_stop", {}),
            ("pool_pin", {"gpu": 0, "role": "agent"}),
            ("pool_unpin", {"gpu": 2}),
            ("fence", {"gpu": 0, "reason": "spoofed"}),
            ("unfence", {"gpu": 0}),
            ("verify_grant", {}),
        ):
            with pytest.raises(ServiceError, match="Client socket is not authorized"):
                call(str(client_sock), method, **params)

        # Client socket cannot claim role=judge or priority > 50.
        with pytest.raises(ServiceError, match="not authorized for role"):
            call(
                str(client_sock),
                "claim",
                request_id="spoof-judge",
                count=1,
                kind="manual",
                duration=60,
                role="judge",
            )
        with pytest.raises(ServiceError, match="priority"):
            call(
                str(client_sock),
                "claim",
                request_id="spoof-priority",
                count=1,
                kind="manual",
                duration=60,
                role="agent",
                priority=80,
            )

        # Admin claims a judge lease on GPU 2 with clean_vram and strict idle.
        judge_grant = call(
            str(admin_sock),
            "claim",
            request_id="judge-1",
            count=1,
            kind="manual",
            duration=60,
            role="judge",
            clean_vram=True,
            idle_profile="strict",
        )
        assert judge_grant["state"] == "granted"
        assert judge_grant["ids"] == [2]
        assert judge_grant["uuids"] == ["fake:2"]

        # Client socket cannot release the judge lease even from the same UID.
        with pytest.raises(ServiceError, match="not authorized to release a judge"):
            call(str(client_sock), "release", ids=[2])
        with pytest.raises(ServiceError, match="not authorized to release a judge"):
            call(str(client_sock), "release")

        # Client socket can claim and release its own agent lease on floating GPUs.
        agent_grant = call(
            str(client_sock),
            "claim",
            request_id="agent-1",
            count=1,
            kind="manual",
            duration=60,
            role="agent",
            label="agent-t01",
        )
        assert agent_grant["state"] == "granted"
        assert agent_grant["ids"][0] in {0, 1}
        assert call(str(client_sock), "release", ids=agent_grant["ids"]) == {
            "ids": agent_grant["ids"]
        }

        # Admin can fence/unfence GPU 0 and release the judge lease.
        fenced = call(str(admin_sock), "fence", gpu=0, reason="watchdog quarantine")
        assert fenced["status"] == "FENCED"
        assert fenced["gpu_uuid"] == "fake:0"
        with pytest.raises(ServiceError, match="Client socket is not authorized"):
            call(str(client_sock), "unfence", gpu=0)
        unfenced = call(str(admin_sock), "unfence", gpu=0)
        assert unfenced["status"] == "IDLE"
        assert call(str(admin_sock), "release", ids=[2]) == {"ids": [2]}

        run = call(
            str(admin_sock),
            "claim",
            request_id="judge-run",
            count=1,
            eligible_uuids=["fake:1"],
            kind="run",
            role="judge",
            clean_vram=True,
            idle_profile="strict",
        )
        assert run["uuids"] == ["fake:1"]
        verification = {
            "grant": run["grant"],
            "gpu_uuid": "fake:1",
            "pid": os.getpid(),
            "start_ticks": proc_start(os.getpid()),
            "boot_id": boot_id(),
        }
        assert call(str(admin_sock), "verify_grant", **verification) == {
            "verified": True
        }
        assert call(str(admin_sock), "complete", grant=run["grant"]) == {"active": True}
        assert call(str(admin_sock), "verify_grant", **verification) == {
            "verified": False
        }

        # Restart replays client_socket from launch record and cleans up both sockets on stop.
        restarted = restart(settings, {})
        assert restarted["client_socket"] == str(client_sock)
        assert call(str(client_sock), "health")["running"] is True
        stop(settings)
        assert not admin_sock.exists()
        assert not client_sock.exists()
    finally:
        if status(settings)["running"]:
            stop(settings)
