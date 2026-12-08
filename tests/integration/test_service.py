"""Exercise the installed allocator lifecycle over a real Unix socket."""

import socket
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
    with pytest.raises(ServiceUnavailable, match="canhazgpu service start"):
        call(settings.socket, "status")
    # A stopped instance can leave its own socket inode after a crash.
    with socket.socket(socket.AF_UNIX) as stale:
        stale.bind(settings.socket)

    start(settings)
    try:
        assert not status(settings)["initialized"]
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
