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
from canhazgpu.providers import observe
from canhazgpu.redis_store import RedisStore, RedisStoreError
from canhazgpu.reservations import Engine
from canhazgpu.service import ServiceError, call, restart, start, status, stop
from canhazgpu.state import DeviceFence, DeviceStateRecord, Peer, SignalObservation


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


def test_noncontiguous_gpu_leases_and_release_survive_redis_reload(
    redis_endpoint: tuple[int, redis.Redis],
) -> None:
    port, client = redis_endpoint
    store = RedisStore("127.0.0.1", port, 0)
    engine = Engine(store, probe=lambda *_: observe("fake", 8), alive=lambda _: True)
    owner = Peer(os.getuid(), os.getpid(), 42, "boot", "operator")
    engine.dispatch("pool_create", {"provider": "fake", "eligible_gpus": [5, 7]}, owner)
    engine.dispatch("pool_start", {}, owner)
    reply = engine.dispatch(
        "claim",
        {
            "request_id": "noncontiguous",
            "ids": [5],
            "kind": "run",
            "role": "judge",
            "idle_profile": "strict",
            "clean_vram": True,
        },
        owner,
    )
    assert reply["ids"] == [5]
    assert store.snapshot().leases[5].device == "fake:5"
    identity = {
        "grant": reply["grant"],
        "gpu_uuid": "fake:5",
        "pid": owner.pid,
        "start_ticks": owner.start,
        "boot_id": owner.boot,
    }
    assert engine.dispatch("verify_grant", identity, owner) == {"verified": True}
    assert engine.dispatch("fence", {"gpu_uuid": "fake:5"}, owner)["lease_active"]
    assert 5 in store.snapshot().leases
    engine.dispatch("abort", {"grant": reply["grant"]}, owner)
    restored = RedisStore("127.0.0.1", port, 0).snapshot()
    assert 5 not in restored.leases and 5 in restored.last_released
    assert client.exists("canhazgpu:gpu:5", "canhazgpu:last_released:5") == 2


def test_snapshot_retries_a_concurrent_redis_generation_change(
    redis_endpoint: tuple[int, redis.Redis], monkeypatch: pytest.MonkeyPatch
) -> None:
    port, client = redis_endpoint
    store = RedisStore("127.0.0.1", port, 0)
    original = store._load
    calls = 0

    def raced_load(reader):
        nonlocal calls
        calls += 1
        result = original(reader)
        if calls == 1:
            client.incr("canhazgpu:py:generation")
        return result

    monkeypatch.setattr(store, "_load", raced_load)
    assert store.snapshot().pool is None
    assert calls == 2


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
