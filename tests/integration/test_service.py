"""Exercise the installed allocator lifecycle over a real Unix socket."""

import os
import signal
import socket
import struct
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import pytest

from canhazgpu.config import Settings
from canhazgpu.service import (
    ServiceError,
    ServiceUnavailable,
    call,
    restart,
    selected_socket,
    start,
    status,
    stop,
)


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
