"""Exercise persistence of pool intent separately from owned grants."""

from __future__ import annotations

import json
import sqlite3
from dataclasses import replace
from pathlib import Path

import pytest

from canhazgpu.state import (
    ContentionEvent,
    DeviceFence,
    DevicePin,
    DeviceStateRecord,
    History,
    Lease,
    Outcome,
    Peer,
    Pool,
    Request,
    SignalObservation,
    SQLiteStore,
    Waiter,
)


def test_legacy_fence_row_is_owned_by_operator(tmp_path: Path) -> None:
    path = tmp_path / "state.sqlite"
    store = SQLiteStore(path)
    old = {
        "uuid": "GPU-2",
        "status": "FENCED",
        "fence_reason": "manual teardown",
        "fenced_at": 12.0,
        "fenced_by": "ubuntu",
    }
    with sqlite3.connect(path) as connection:
        connection.execute(
            "INSERT INTO records VALUES ('device_state', ?, ?)",
            ("GPU-2", json.dumps(old)),
        )
    assert store.snapshot().device_states["GPU-2"].fences == {
        "operator": DeviceFence("manual teardown", 12.0, "ubuntu")
    }


@pytest.mark.parametrize(
    "settings", [{"count": 0}, {"signal_bytes": -1}, {"signal_bytes": True}]
)
def test_pool_rejects_invalid_settings(settings: dict[str, int]) -> None:
    with pytest.raises(ValueError):
        replace(Pool(2, "fake"), **settings)


def test_pool_migrates_and_preserves_existing_rows(tmp_path: Path) -> None:
    database = tmp_path / "state.sqlite"
    store = SQLiteStore(database)
    with sqlite3.connect(database) as connection:
        connection.execute(
            "INSERT INTO records VALUES ('pool', 'pool', ?)",
            ('{"count": 2, "provider": "fake"}',),
        )
    assert store.snapshot().pool == Pool(2, "fake")
    with store.transaction():
        pass
    pool = store.snapshot().pool
    assert pool is not None and pool.generation
    owner = Peer(1000, 25, 42, "boot", "owner")
    lease = Lease(0, "active", owner, "owner", "manual", 10, 10, expires=20)
    past = History(1, "past", owner, "owner", "run", 1, 2)
    observation = SignalObservation(
        pool.generation, 1, "instance", "fake:0", 512, True, 12
    )
    stopped = replace(pool, desired_state="stopped", revision=1, signal_bytes=512)
    with store.transaction() as state:
        state.pool = stopped
        state.leases[0] = lease
        state.history.append(past)
        state.signals[0] = observation
    recovered = SQLiteStore(database).snapshot()
    assert recovered.pool == stopped
    assert recovered.leases == {0: lease}
    assert recovered.history == [past]
    assert recovered.signals == {0: observation}
    with pytest.raises(RuntimeError, match="abort"), store.transaction() as state:
        state.pool = None
        state.signals.clear()
        raise RuntimeError("abort")
    assert store.snapshot() == recovered
    with store.transaction() as state:
        state.pool = None
        state.leases.clear()
        state.signals.clear()
    assert SQLiteStore(database).snapshot().pool is None
    with store.transaction() as state:
        state.pool = Pool(1, "fake", desired_state="stopped")
    recreated = store.snapshot()
    assert recreated.pool is not None and recreated.pool.generation != pool.generation
    assert recreated.signals == {} and recreated.history == [past]


def test_v130_sqlite_records_load_with_backward_compatible_defaults(
    tmp_path: Path,
) -> None:
    database = tmp_path / "legacy.sqlite"
    store = SQLiteStore(database)
    legacy_owner = {
        "uid": 1000,
        "pid": 200,
        "start": 99,
        "boot": "boot-id",
        "user": "alice",
    }
    legacy_lease = {
        "gpu": 0,
        "grant": "g1",
        "owner": legacy_owner,
        "label": "alice",
        "kind": "run",
        "started": 100.0,
        "heartbeat": 105.0,
        "expires": None,
        "note": "legacy",
        "request_id": "r1",
        "partial": False,
        "released": False,
        "device": "GPU-0",
        "attached": True,
    }
    legacy_waiter = {
        "request_id": "r2",
        "owner": legacy_owner,
        "request": {
            "count": 1,
            "ids": [1],
            "kind": "manual",
            "duration": 600.0,
            "wait": 30.0,
            "nonblock": False,
            "force": False,
            "label": "alice",
            "note": "",
            "threshold": 1024,
        },
        "enqueued": 101.0,
        "heartbeat": 102.0,
    }
    legacy_history = {
        "gpu": 1,
        "grant": "g0",
        "owner": legacy_owner,
        "label": "alice",
        "kind": "run",
        "start": 10.0,
        "end": 20.0,
    }
    legacy_outcome = {
        "owner": legacy_owner,
        "state": "granted",
        "ids": [0],
        "grant": "g1",
        "at": 100.0,
    }
    with sqlite3.connect(database) as connection:
        connection.executemany(
            "INSERT INTO records VALUES (?, ?, ?)",
            [
                ("pool", "pool", json.dumps({"count": 2, "provider": "nvidia"})),
                ("lease", "0", json.dumps(legacy_lease)),
                ("queue", "r2", json.dumps(legacy_waiter)),
                ("history", "g0:1", json.dumps(legacy_history)),
                ("outcome", "r1", json.dumps(legacy_outcome)),
            ],
        )

    snap = store.snapshot()
    assert snap.pool == Pool(2, "nvidia")
    assert snap.pool is not None
    assert snap.pool.eligible_uuids is None
    assert snap.pool.excluded_uuids == ()
    assert snap.pool.max_gpus is None
    assert snap.pool.standby_gpus is None
    assert snap.pool.pins == {}
    assert snap.pool.eligible_all is False
    assert snap.device_states == {}

    lease = snap.leases[0]
    assert lease.role == "agent"
    assert lease.priority == 50
    assert lease.clean_vram is False
    assert lease.idle_profile == "normal"

    waiter = snap.queue["r2"]
    assert waiter.request.role == "agent"
    assert waiter.request.priority == 50
    assert waiter.request.clean_vram is False
    assert waiter.request.idle_profile == "normal"
    assert waiter.request.exclude_uuids == ()
    assert waiter.request.uuids == ()

    hist = snap.history[0]
    assert hist.quality == "good"
    assert hist.contention_events == ()
    assert hist.peak_foreign_memory_mib == 0

    outcome = snap.outcomes["r1"]
    assert outcome.uuids == ()


def test_arbiter_v140_records_round_trip_through_sqlite(tmp_path: Path) -> None:
    database = tmp_path / "arbiter.sqlite"
    store = SQLiteStore(database)
    owner = Peer(1000, 300, 55, "boot-id", "operator")
    pool = Pool(
        count=8,
        provider="nvidia",
        desired_state="active",
        revision=3,
        signal_bytes=512 * 1024**2,
        eligible_uuids=("GPU-0", "GPU-2", "GPU-5"),
        excluded_uuids=("GPU-7",),
        max_gpus=2,
        standby_gpus=1,
        pins={
            "GPU-5": DevicePin(role="judge"),
            "GPU-2": DevicePin(owner="agent-t01"),
        },
    )
    lease = Lease(
        gpu=5,
        grant="grant-judge",
        owner=owner,
        label="judge",
        kind="run",
        started=200.0,
        heartbeat=201.0,
        device="GPU-5",
        role="judge",
        priority=100,
        clean_vram=True,
        idle_profile="strict",
    )
    req = Request(
        count=1,
        ids=(),
        kind="run",
        duration=0.0,
        wait=60.0,
        nonblock=False,
        force=False,
        label="agent-t01",
        note="retry",
        threshold=1024,
        role="agent",
        priority=50,
        clean_vram=False,
        idle_profile="strict",
        exclude_uuids=("GPU-0",),
        uuids=("GPU-2",),
    )
    waiter = Waiter("req-wait", owner, req, 205.0, 205.0)
    event = ContentionEvent(
        observed_at=150.5,
        foreign_pid_count=2,
        memory_used_mib=2400,
        utilization_pct=75,
        gpu_uuid="GPU-0",
    )
    hist = History(
        gpu=0,
        grant="grant-prev",
        owner=owner,
        label="agent-t01",
        kind="run",
        start=100.0,
        end=160.0,
        device="GPU-0",
        role="agent",
        quality="degraded",
        contention_events=(event,),
        peak_foreign_memory_mib=2400,
        peak_foreign_utilization=75,
        max_foreign_pids=2,
    )
    outcome = Outcome(owner, "granted", (5,), "grant-judge", 200.0, uuids=("GPU-5",))
    states = {
        "GPU-0": DeviceStateRecord(
            uuid="GPU-0",
            status="EXTERNAL_BUSY",
            external_busy_until=230.0,
            clean_scans=1,
            updated_at=200.0,
        ),
        "GPU-2": DeviceStateRecord(
            uuid="GPU-2",
            status="FENCED",
            fence_reason="uncertain cleanup",
            fenced_at=190.0,
            fenced_by="operator",
            updated_at=190.0,
        ),
        "GPU-5": DeviceStateRecord(uuid="GPU-5", status="LEASED", updated_at=200.0),
    }

    with store.transaction() as state:
        state.pool = pool
        state.leases[5] = lease
        state.queue[waiter.request_id] = waiter
        state.history.append(hist)
        state.outcomes["req-judge"] = outcome
        state.device_states.update(states)

    reloaded = SQLiteStore(database).snapshot()
    assert reloaded.pool is not None
    assert reloaded.pool.eligible_uuids == ("GPU-0", "GPU-2", "GPU-5")
    assert reloaded.pool.excluded_uuids == ("GPU-7",)
    assert reloaded.pool.max_gpus == 2
    assert reloaded.pool.standby_gpus == 1
    assert reloaded.pool.pins == pool.pins
    assert reloaded.leases[5] == lease
    assert reloaded.queue["req-wait"] == waiter
    assert reloaded.history == [hist]
    assert reloaded.outcomes["req-judge"] == outcome
    assert reloaded.device_states == states


def test_arbiter_model_validation_and_helpers() -> None:
    with pytest.raises(ValueError, match="role, an owner"):
        DevicePin()
    with pytest.raises(ValueError, match="Unknown pin role"):
        DevicePin(role="superuser")
    with pytest.raises(ValueError, match="non-empty"):
        DevicePin(owner="   ")

    role_pin = DevicePin(role="judge")
    assert role_pin.matches(role="judge", owner_user="op", label="op")
    assert not role_pin.matches(role="agent", owner_user="op", label="op")

    owner_pin = DevicePin(owner="agent-t01")
    assert owner_pin.matches(role="agent", owner_user="ubuntu", label="agent-t01")
    assert owner_pin.matches(role="agent", owner_user="agent-t01", label="custom")
    assert not owner_pin.matches(role="agent", owner_user="ubuntu", label="agent-t02")

    with pytest.raises(ValueError, match="eligible_uuids"):
        Pool(2, "fake", eligible_uuids=())
    with pytest.raises(ValueError, match="eligible_all"):
        Pool(2, "fake", eligible_uuids=("fake:0",), eligible_all=True)
    with pytest.raises(ValueError, match="max_gpus"):
        Pool(2, "fake", max_gpus=0)
    with pytest.raises(ValueError, match="standby_gpus"):
        Pool(2, "fake", standby_gpus=-1)
    with pytest.raises(ValueError, match="Unknown device operational state"):
        DeviceStateRecord(uuid="GPU-0", status="BROKEN")  # type: ignore[arg-type]

    pool = Pool(
        count=8,
        provider="fake",
        signal_bytes=512 * 1024**2,
        eligible_all=True,
        excluded_uuids=("fake:7",),
        max_gpus=5,
        standby_gpus=2,
    )
    assert pool.is_member(0, "fake:0")
    assert not pool.is_member(7, "fake:7")
    assert pool.effective_standby_target(7, 0) == 2
    assert pool.effective_standby_target(3, 4) == 1
    assert pool.effective_standby_target(2, 5) == 0
