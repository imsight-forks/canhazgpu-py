"""Go wire-format and live service cutover checks against private Redis."""

import json
import os
import pwd
import shutil
import socket
import subprocess
import sys
import time
from collections.abc import Iterator
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import pytest

redis = pytest.importorskip("redis")

from canhazgpu.config import Settings
from canhazgpu.redis_store import RedisStore, RedisStoreError
from canhazgpu.service import ServiceError, call, restart, start, status, stop
from canhazgpu.state import DeviceFence, DeviceStateRecord, SignalObservation


@pytest.fixture
def redis_endpoint(tmp_path: Path) -> Iterator[tuple[int, redis.Redis]]:
    """Start an isolated Redis server on loopback."""
    executable = shutil.which("redis-server")
    if not executable:
        pytest.skip("The Pixi redis environment supplies redis-server")
    with socket.socket() as locator:
        locator.bind(("127.0.0.1", 0))
        port = locator.getsockname()[1]
    with (
        (tmp_path / "redis.log").open("wb") as log,
        subprocess.Popen(
            [
                executable,
                "--bind",
                "127.0.0.1",
                "--port",
                str(port),
                "--dir",
                str(tmp_path),
                "--save",
                "",
                "--appendonly",
                "no",
            ],
            stdout=log,
            stderr=log,
        ) as server,
    ):
        try:
            client = redis.Redis(
                host="127.0.0.1",
                port=port,
                decode_responses=True,
                socket_timeout=0.25,
                socket_connect_timeout=0.25,
            )
            for _ in range(50):
                try:
                    if client.ping():
                        break
                except redis.ConnectionError:
                    if server.poll() is not None:
                        pytest.fail("isolated Redis exited on startup")
                    time.sleep(0.05)
            else:
                pytest.fail("isolated Redis did not become ready")
            yield port, client
        finally:
            server.terminate()
            server.wait(timeout=5)


def test_legacy_history_and_timestamp_forms(
    redis_endpoint: tuple[int, redis.Redis],
) -> None:
    port, client = redis_endpoint
    now = time.time()
    expires = datetime.fromtimestamp(now + 60, UTC).isoformat()
    username = pwd.getpwuid(os.getuid()).pw_name
    client.set("canhazgpu:gpu_count", "2")
    client.set(
        "canhazgpu:gpu:0",
        json.dumps(
            {
                "user": "tag",
                "actual_user": username,
                "type": "manual",
                "start_time": now,
                "expiry_time": expires,
            }
        ),
    )
    client.set(
        "canhazgpu:usage_history:legacy",
        json.dumps(
            {
                "user": username,
                "gpu_id": 1,
                "reservation_type": "manual",
                "start_time": now - 40,
                "end_time": now - 10,
                "duration_seconds": 30,
            }
        ),
    )
    store = RedisStore("127.0.0.1", port, 0)
    with store.transaction() as snapshot:
        assert snapshot.pool is not None and snapshot.pool.provider == "nvidia"
        assert snapshot.leases[0].owner.uid == os.getuid()
        assert snapshot.leases[0].expires == pytest.approx(now + 60)
        assert len(snapshot.history) == 1
    assert client.zcard("canhazgpu:usage_history_sorted") == 1
    assert len(store.snapshot().history) == 1


def test_missing_redis_endpoint_reports_selected_address() -> None:
    with socket.socket() as closed_port:
        closed_port.bind(("127.0.0.1", 0))
        port = closed_port.getsockname()[1]
        with pytest.raises(RedisStoreError, match=rf"127\.0\.0\.1:{port}/3"):
            RedisStore("127.0.0.1", port, 3)


def test_pool_policy_round_trip_and_delete(
    redis_endpoint: tuple[int, redis.Redis],
) -> None:
    port, client = redis_endpoint
    client.set("canhazgpu:gpu_count", "2")
    store = RedisStore("127.0.0.1", port, 0)
    with store.transaction() as state:
        assert state.pool is not None and state.pool.desired_state == "active"
        assert state.pool.signal_bytes == 0
    pool = store.snapshot().pool
    assert pool is not None and pool.generation
    desired = replace(pool, revision=1, desired_state="stopped", signal_bytes=512)
    observation = SignalObservation(pool.generation, 1, "test", "GPU-one", 512, True, 2)
    fenced = DeviceStateRecord(
        "GPU-one",
        status="FENCED",
        fences={
            "operator": DeviceFence("manual hold", 2, "admin"),
            "watchdog": DeviceFence("repair", 3, "admin"),
        },
    )
    with store.transaction() as state:
        state.pool = desired
        state.signals[0] = observation
        state.device_states["GPU-one"] = fenced
    recovered = RedisStore("127.0.0.1", port, 0).snapshot()
    assert recovered.pool == desired
    assert recovered.signals == {0: observation}
    assert recovered.device_states == {"GPU-one": fenced}
    assert client.get("canhazgpu:provider") == "nvidia"
    with store.transaction() as state:
        state.pool = None
        state.signals.clear()
        state.device_states.clear()
    assert store.snapshot().pool is None
    assert not client.exists(
        "canhazgpu:gpu_count",
        "canhazgpu:provider",
        "canhazgpu:py:pool",
        "canhazgpu:py:signals",
        "canhazgpu:py:device_states",
    )


def test_go_python_go_cutover(
    redis_endpoint: tuple[int, redis.Redis], tmp_path: Path
) -> None:
    path = os.environ.get("CANHAZGPU_GO_REFERENCE")
    if not path:
        pytest.skip(
            "Provide the executable built from org/main in CANHAZGPU_GO_REFERENCE"
        )
    port, _ = redis_endpoint
    username = pwd.getpwuid(os.getuid()).pw_name

    def go(*args: str) -> str:
        return subprocess.check_output(
            [
                path,
                "--config",
                str(tmp_path / "absent.yaml"),
                "--redis-host",
                "127.0.0.1",
                "--redis-port",
                str(port),
                *args,
            ],
            text=True,
            timeout=10,
            env={**os.environ, "USER": username},
        )

    go("admin", "--provider", "fake", "--gpus", "2")
    go("reserve", "--gpu-ids", "1", "--note", "from Go")
    go("release", "--gpu-ids", "1")
    go("reserve", "--gpu-ids", "0", "--note", "persist across cutover")
    settings = Settings(
        config=None,
        socket=str(tmp_path / "service.sock"),
        db_path=str(tmp_path / "unused.db"),
        group=None,
        backend="redis",
        memory_threshold=1024,
        redis_host="127.0.0.1",
        redis_port=port,
        redis_db=0,
        remote_hosts=(),
        foreground=False,
        launch_path=str(tmp_path / "launch.json"),
    )
    assert start(settings)["initialized"]
    try:
        mismatch = subprocess.run(
            [
                sys.executable,
                "-m",
                "canhazgpu.cli",
                "--socket",
                settings.socket,
                "--redis-db",
                "1",
                "status",
                "--json",
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        assert mismatch.returncode == 1
        assert "Redis options disagree" in mismatch.stderr
        snapshots = call(settings.socket, "status")
        assert snapshots[0]["note"] == "persist across cutover"
        assert call(settings.socket, "report")["history"][0]["gpu_id"] == 1
        call(
            settings.socket,
            "claim",
            request_id="history",
            ids=[1],
            count=1,
            kind="manual",
            duration=180,
            note="Python history",
        )
        call(settings.socket, "release", ids=[1])
        call(
            settings.socket,
            "claim",
            request_id="kept",
            ids=[1],
            count=1,
            kind="manual",
            duration=180,
            note="Python hold",
        )
        with pytest.raises(ServiceError, match="switch"):
            restart(replace(settings, backend="sqlite"), {"backend": "sqlite"})
    finally:
        if status(settings)["running"]:
            stop(settings)
    devices = json.loads(go("status", "--json"))
    assert [device["note"] for device in devices] == [
        "persist across cutover",
        "Python hold",
    ]
    go("release", "--gpu-ids", "1")
    report = json.loads(go("report", "--json"))
    assert report["total_reservations"] >= 3
