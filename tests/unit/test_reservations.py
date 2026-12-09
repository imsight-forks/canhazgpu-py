"""Reservation transitions against a real SQLite database and a fake pool."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import pytest

from canhazgpu import pools, reservations
from canhazgpu.pools import PoolSignals
from canhazgpu.providers import (
    GPUObservation,
    GPUProcess,
    ProviderError,
    observe,
    parse_nvidia,
)
from canhazgpu.reservations import Engine, ReservationError
from canhazgpu.state import Peer, SQLiteStore
from canhazgpu.vram import SignalManager

ALICE = Peer(1000, 123, 7, "boot", "alice")
BOB = Peer(1001, 124, 8, "boot", "bob")


@dataclass
class Clock:
    """Test clock for queue and lease deadlines."""

    now: float = 1_780_000_000

    def __call__(self) -> float:
        return self.now


def claim(engine: Engine, key: str, owner: Peer, **settings: Any) -> dict[str, Any]:
    """Request or replay a specific allocation."""
    result: dict[str, Any] = engine.dispatch(
        "claim", {"request_id": key, **settings}, owner
    )
    return result


def fake_pool(path: Path, clock: Clock, count: int = 3) -> Engine:
    """Create a pool whose worker processes stay live until the test changes them."""
    engine = Engine(SQLiteStore(path), clock=clock, alive=lambda _: True)
    engine.dispatch("admin", {"gpus": count, "provider": "fake"}, ALICE)
    return engine


def test_judge_yields_lower_priority_partial_allocations(tmp_path: Path) -> None:
    engine = fake_pool(tmp_path / "state", Clock(), count=2)
    claim(engine, "busy", BOB, ids=[1])
    assert claim(engine, "agent-two", ALICE, count=2)["ids"] == [0]
    assert claim(engine, "judge-two", ALICE, count=2, role="judge")["ids"] == [0]
    assert engine.store.snapshot().leases[0].request_id == "judge-two"
    engine.dispatch("release", {"ids": [1]}, BOB)
    assert claim(engine, "judge-two", ALICE, count=2, role="judge")["ids"] == [0, 1]


@pytest.mark.parametrize("hold", ["fence", "report_contention"])
def test_quarantining_partial_allocation_releases_it(tmp_path: Path, hold: str) -> None:
    engine = fake_pool(tmp_path / "state", Clock(), count=2)
    claim(engine, "busy", BOB, ids=[1])
    claim(engine, "two", ALICE, count=2)
    reply = engine.dispatch(hold, {"gpu_uuid": "fake:0"}, ALICE)
    assert 0 not in engine.store.snapshot().leases
    if hold == "fence":
        assert reply["lease_active"] is False


@pytest.mark.parametrize("cap", [None, 2])
def test_lower_priority_disjoint_claim_cannot_bypass_judge(
    tmp_path: Path, cap: int | None
) -> None:
    engine = fake_pool(tmp_path / "state", Clock())
    if cap is not None:
        engine.dispatch("pool_set", {"max_gpus": cap}, ALICE)
    claim(engine, "busy", BOB, ids=[1])
    claim(engine, "judge", ALICE, ids=[1], role="judge")
    assert claim(engine, "agent", BOB, ids=[2], nonblock=True)["state"] == "busy"
    assert 2 not in engine.store.snapshot().leases


def test_clean_count_waiter_fails_over_and_empty_exclusions_never_queue(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(pools, "CLEAN_VRAM_TIMEOUT_SECONDS", 0.01)
    dirty = False

    def probe(provider: str, count: int) -> dict[int, GPUObservation]:
        devices = observe(provider, count)
        if dirty:
            devices[0] = replace(devices[0], memory=50)
        return devices

    engine = Engine(SQLiteStore(tmp_path / "state"), probe=probe, alive=lambda _: True)
    engine.dispatch("admin", {"gpus": 2, "provider": "fake"}, ALICE)
    claim(engine, "busy", BOB, count=2)
    claim(engine, "clean", ALICE, count=1, clean_vram=True)
    dirty = True
    engine.dispatch("release", {}, BOB)
    assert claim(engine, "clean", ALICE, count=1, clean_vram=True)["ids"] == [1]
    with pytest.raises(ReservationError, match="Unsatisfiable"):
        claim(engine, "empty", BOB, exclude_uuids=["fake:0", "fake:1"])
    assert "empty" not in engine.store.snapshot().queue


@pytest.mark.parametrize("ownership", ["unleased", "foreign", "partial"])
def test_client_contention_requires_active_owned_lease(
    tmp_path: Path, ownership: str
) -> None:
    engine = fake_pool(tmp_path / "state", Clock(), count=2)
    if ownership == "foreign":
        claim(engine, "other", ALICE, ids=[0])
    elif ownership == "partial":
        claim(engine, "busy", ALICE, ids=[1])
        claim(engine, "partial", ALICE, count=2, role="judge")
    before = engine.store.snapshot()
    expected = "judge-leased" if ownership == "partial" else "active owned"
    with pytest.raises(ReservationError, match=expected):
        engine.dispatch(
            "report_contention",
            {"uuids": ["fake:0"], "cooldown_s": 9000},
            BOB,
            socket_scope="client",
        )
    assert engine.store.snapshot() == before


def test_nvidia_evidence_and_threshold() -> None:
    observations = parse_nvidia(
        "0, GPU-a, NVIDIA GeForce RTX 3090, 1024\n1, GPU-b, NVIDIA H100, 1025\n"
        "2, GPU-c, NVIDIA RTX, [N/A]\n",
        "321, python3, GPU-b, 900 MiB\n",
    )
    assert not observations[0].is_busy(1024)
    assert observations[0].model == "GeForce RTX 3090"
    assert observations[1].is_busy(1024)
    assert observations[1].processes[0].pid == 321
    assert 2 not in observations
    with pytest.raises(ProviderError, match="incomplete"):
        parse_nvidia("0, GPU-a, NVIDIA RTX, 10", "123, python, GPU-a")
    with pytest.raises(ProviderError, match="duplicate"):
        parse_nvidia("0, GPU-a, NVIDIA RTX, 10\n0, GPU-b, NVIDIA RTX, 11", "")


def test_sqlite_snapshots_and_rollback(tmp_path: Path) -> None:
    clock = Clock()
    path = tmp_path / "state.sqlite"
    engine = fake_pool(path, clock)
    second = SQLiteStore(path)
    acquired = claim(engine, "one", ALICE, ids=[0], duration=25)
    with engine.store.transaction() as pending:
        pending.leases.clear()
        assert second.snapshot().leases[0].grant == acquired["grant"]
    with pytest.raises(TransactionFailure), engine.store.transaction() as pending:
        pending.pool = None
        raise TransactionFailure
    assert second.snapshot().pool is not None
    assert second.snapshot().leases == {}


class TransactionFailure(Exception):
    """Fixture-induced transaction failure."""


def test_competing_claims(tmp_path: Path) -> None:
    clock = Clock()
    path = tmp_path / "state.sqlite"
    first = fake_pool(path, clock, 1)
    second = Engine(SQLiteStore(path), clock=clock, alive=lambda _: True)
    with ThreadPoolExecutor(max_workers=2) as executor:
        one = executor.submit(claim, first, "one", ALICE, nonblock=True)
        two = executor.submit(claim, second, "two", BOB, nonblock=True)
    assert sorted((one.result()["state"], two.result()["state"])) == ["busy", "granted"]
    assert first.store.snapshot().queue == {}
    assert len(first.store.snapshot().leases) == 1


def test_immediate_claim_uses_history_and_force(tmp_path: Path) -> None:
    clock = Clock()

    def probe(provider: str, count: int) -> dict[int, GPUObservation]:
        devices = observe(provider, count)
        devices[2] = replace(devices[2], memory=1025)
        return devices

    engine = Engine(
        SQLiteStore(tmp_path / "state.sqlite"),
        clock=clock,
        probe=probe,
        alive=lambda _: True,
    )
    engine.dispatch("admin", {"gpus": 3, "provider": "fake"}, ALICE)
    assert claim(engine, "old", ALICE, ids=[1])["ids"] == [1]
    clock.now += 1
    engine.dispatch("release", {}, ALICE)
    assert claim(engine, "preferred", ALICE)["ids"] == [1]
    assert claim(engine, "forced", BOB, ids=[2], force=True)["ids"] == [2]
    assert claim(engine, "atomic", ALICE, ids=[0, 1], nonblock=True)["state"] == "busy"
    assert 0 not in engine.store.snapshot().leases
    with pytest.raises(ReservationError, match="duplicate"):
        claim(engine, "invalid", ALICE, ids=[0, 0])


def test_queue_partial_and_final_duration(tmp_path: Path) -> None:
    clock = Clock()
    path = tmp_path / "state.sqlite"
    engine = fake_pool(path, clock)
    claim(engine, "owner", ALICE, ids=[0, 2])
    queued = claim(engine, "waiter", BOB, ids=[0, 1], wait=30, duration=10)
    assert queued["state"] == "waiting"
    assert queued["ids"] == [1]
    facts = engine.dispatch("queue", {}, BOB)
    assert facts["total_waiting"] == 1
    assert facts["total_gpus_allocated"] == 1
    engine.dispatch("release", {"ids": [2]}, ALICE)
    assert claim(engine, "bypass", ALICE, ids=[2], nonblock=True)["ids"] == [2]

    recovered = Engine(SQLiteStore(path), clock=clock, alive=lambda _: True)
    clock.now += 5
    recovered.dispatch("release", {"ids": [0]}, ALICE)
    recovered.tick()
    grant = claim(recovered, "waiter", BOB, ids=[0, 1], wait=30, duration=10)
    assert grant["state"] == "granted"
    assert grant["ids"] == [0, 1]
    leases = recovered.store.snapshot().leases
    assert leases[0].expires == leases[1].expires == clock.now + 10
    assert recovered.dispatch("queue", {}, ALICE)["entries"] is None


@pytest.mark.parametrize("expire", [False, True])
def test_partial_cleanup_preserves_later_allocations(
    tmp_path: Path, expire: bool
) -> None:
    clock = Clock()
    engine = fake_pool(tmp_path / "state.sqlite", clock)
    claim(engine, "owner", ALICE, ids=[0])
    assert claim(engine, "waiting", BOB, ids=[0, 1], wait=3)["ids"] == [1]
    if expire:
        clock.now += 4
        engine.tick()
    else:
        engine.dispatch("cancel", {"request_id": "waiting"}, BOB)
    assert (
        claim(engine, "replacement", ALICE, ids=[1], nonblock=True)["state"]
        == "granted"
    )
    engine.dispatch("cancel", {"request_id": "waiting"}, BOB)
    assert engine.store.snapshot().leases[1].request_id == "replacement"


def test_cancel_race_and_attached_run(tmp_path: Path) -> None:
    engine = fake_pool(tmp_path / "state.sqlite", Clock(), 1)
    assert engine.dispatch("cancel", {"request_id": "early"}, ALICE)["cancelled"]
    assert claim(engine, "early", ALICE)["state"] == "cancelled"

    assert claim(engine, "owner", ALICE)["state"] == "granted"
    assert claim(engine, "waiter", BOB)["state"] == "waiting"
    engine.dispatch("release", {}, ALICE)
    engine.tick()
    assert engine.store.snapshot().outcomes["waiter"].state == "granted"
    with pytest.raises(ReservationError, match="another process"):
        engine.dispatch("cancel", {"request_id": "waiter"}, ALICE)
    assert engine.dispatch("cancel", {"request_id": "waiter"}, BOB)["cancelled"]
    assert engine.store.snapshot().leases == {}

    run = claim(engine, "run", ALICE, kind="run")
    engine.dispatch("attach", {"grant": run["grant"]}, ALICE)
    assert not engine.dispatch("cancel", {"request_id": "run"}, ALICE)["cancelled"]
    assert engine.store.snapshot().leases[0].grant == run["grant"]


def test_run_release_waits_for_verified_exit(tmp_path: Path) -> None:
    clock = Clock()
    engine = fake_pool(tmp_path / "state.sqlite", clock)
    live = {ALICE}

    def observe_liveness(peer: Peer) -> bool:
        return peer in live

    recovered = Engine(engine.store, clock=clock, alive=observe_liveness)
    run = claim(recovered, "run", ALICE, ids=[0], kind="run")
    with pytest.raises(ReservationError, match="active"):
        recovered.dispatch(
            "admin", {"gpus": 1, "provider": "fake", "force": True}, ALICE
        )
    assert recovered.dispatch("release", {"ids": [0]}, BOB)["ids"] == []
    assert recovered.dispatch("release", {"ids": [0]}, ALICE)["ids"] == [0]
    assert recovered.store.snapshot().leases[0].released
    recovered.tick()
    assert recovered.store.snapshot().leases[0].grant == run["grant"]
    live.clear()
    recovered.tick()
    live.add(BOB)
    new = claim(recovered, "new", BOB, ids=[0], nonblock=True)
    assert new["state"] == "granted"
    assert recovered.dispatch("complete", {"grant": run["grant"]}, ALICE) == {
        "active": False
    }
    assert recovered.store.snapshot().leases[0].grant == new["grant"]
    assert len(recovered.store.snapshot().history) == 1


def test_manual_label_expiry_and_reset_preserve_history(tmp_path: Path) -> None:
    clock = Clock()
    engine = fake_pool(tmp_path / "state.sqlite", clock)
    claim(engine, "custom", ALICE, label="my-label", ids=[0], duration=5)
    assert engine.dispatch("release", {}, ALICE)["ids"] == [0]
    claim(engine, "expiry", ALICE, ids=[1], duration=4)
    clock.now += 4
    engine.tick()
    assert engine.store.snapshot().leases == {}
    engine.dispatch("admin", {"gpus": 1, "provider": "fake", "force": True}, ALICE)
    report = engine.dispatch("report", {"days": 2}, ALICE)
    assert {item["user"] for item in report["history"]} == {"my-label", "alice"}
    assert report["days"] == 2


def test_incomplete_telemetry_prevents_claim(tmp_path: Path) -> None:
    clock = Clock()
    path = tmp_path / "state.sqlite"
    base = fake_pool(path, clock)
    existing = claim(base, "run", ALICE, ids=[0], kind="run")
    recovered = Engine(
        SQLiteStore(path),
        clock=clock,
        alive=lambda _: False,
        probe=lambda provider, count: {},
    )
    clock.now += 600
    recovered.tick()
    assert recovered.store.snapshot().leases[0].grant == existing["grant"]
    with pytest.raises(ReservationError, match="telemetry"):
        claim(recovered, "new", BOB, ids=[0], nonblock=True)
    assert recovered.dispatch("status", {}, BOB)[0]["status"] == "ERROR"


def test_nvidia_utilization_and_strict_vs_normal_idle_profiles(tmp_path: Path) -> None:
    observations = parse_nvidia(
        (
            "0, GPU-clean, NVIDIA B200, 0, 2\n"
            "1, GPU-lowmem-hot, NVIDIA B200, 85, 120\n"
            "2, GPU-warm-mem, NVIDIA B200, 0, 50\n"
            "3, GPU-warm-util, NVIDIA B200, 5, 0\n"
            "4, GPU-signal, NVIDIA B200, 0, 514\n"
        ),
        "999, python3, GPU-lowmem-hot, 120 MiB\n",
    )
    assert observations[0].is_strict_idle(0)
    assert observations[0].is_normal_idle(0, memory_threshold=1024)

    # Low-VRAM active external kernel (120 MiB, 85% SM util, active PID) is busy under both profiles.
    hot = observations[1]
    assert hot.utilization == 85
    assert hot.processes[0].memory_mib == 120
    assert not hot.is_strict_idle(0)
    assert not hot.is_normal_idle(0, memory_threshold=1024)
    assert hot.is_busy(1024)

    # 50 MiB / 0% / 0 PIDs fails strict (<= 4 MiB) but passes normal (<= 1024 MiB).
    assert not observations[2].is_strict_idle(0)
    assert observations[2].is_normal_idle(0, memory_threshold=1024)

    # 0 MiB / 5% / 0 PIDs fails strict (== 0%) but passes normal (<= 10%).
    assert not observations[3].is_strict_idle(0)
    assert observations[3].is_normal_idle(0, memory_threshold=1024)

    # Own 512 MiB daemon signal leaves 2 MiB net memory <= 4 MiB -> strict idle!
    assert observations[4].is_strict_idle(512)
    assert not observations[4].is_strict_idle(0)

    # Verify engine excludes low-VRAM high-util external kernel under both strict and normal.
    def probe(provider: str, count: int) -> dict[int, GPUObservation]:
        devices = observe(provider, count)
        devices[0] = replace(
            devices[0],
            memory=120,
            utilization=85,
            processes=(GPUProcess(999, "python", "outsider", 120),),
        )
        devices[1] = replace(devices[1], memory=50, utilization=0)
        return devices

    engine = Engine(
        SQLiteStore(tmp_path / "state.sqlite"),
        clock=Clock(),
        probe=probe,
        alive=lambda _: True,
    )
    engine.dispatch("admin", {"gpus": 3, "provider": "fake"}, ALICE)
    # Under normal profile, GPU 0 is excluded, GPU 1 (50 MiB) is allowed.
    assert (
        claim(engine, "norm-0", ALICE, ids=[0], idle_profile="normal", nonblock=True)[
            "state"
        ]
        == "busy"
    )
    assert claim(
        engine, "norm-1", ALICE, ids=[1], idle_profile="normal", nonblock=True
    )["ids"] == [1]
    engine.dispatch("release", {"ids": [1]}, ALICE)
    # Under strict profile, both GPU 0 and GPU 1 (50 MiB > 4 MiB) are excluded; GPU 2 is granted.
    assert (
        claim(engine, "strict-0", ALICE, ids=[0], idle_profile="strict", nonblock=True)[
            "state"
        ]
        == "busy"
    )
    assert (
        claim(engine, "strict-1", ALICE, ids=[1], idle_profile="strict", nonblock=True)[
            "state"
        ]
        == "busy"
    )
    assert claim(engine, "strict-any", ALICE, idle_profile="strict", nonblock=True)[
        "ids"
    ] == [2]


def test_eligible_excluded_noncontiguous_and_max_gpus_cap(tmp_path: Path) -> None:
    clock = Clock()
    engine = Engine(
        SQLiteStore(tmp_path / "state.sqlite"), clock=clock, alive=lambda _: True
    )
    engine.dispatch(
        "pool_create",
        {
            "gpus": 8,
            "provider": "fake",
            "eligible_gpus": "all",
            "excluded_gpus": [7],
            "max_gpus": 5,
            "standby_gpus": 0,
        },
        ALICE,
    )
    engine.dispatch("pool_start", {}, ALICE)

    # Explicitly claiming excluded GPU 7 is rejected.
    with pytest.raises(ReservationError, match="excluded"):
        claim(engine, "bad-7", ALICE, ids=[7], nonblock=True)

    # Team can hold at most 5 GPUs across 0..6, never touching GPU 7.
    granted_ids: list[int] = []
    for idx in range(5):
        res = claim(engine, f"c-{idx}", ALICE, count=1, nonblock=True)
        assert res["state"] == "granted"
        assert res["ids"][0] != 7
        granted_ids.extend(res["ids"])
    assert len(set(granted_ids)) == 5
    assert 7 not in granted_ids
    assert claim(engine, "c-6th", BOB, count=1, nonblock=True)["state"] == "busy"

    # Non-contiguous explicit UUID pool works cleanly without 0..N-1 requirement.
    store2 = SQLiteStore(tmp_path / "noncontig.sqlite")
    engine2 = Engine(store2, clock=clock, alive=lambda _: True)
    engine2.dispatch(
        "pool_create",
        {"gpus": 8, "provider": "fake", "eligible_gpus": [2, 5, 6]},
        ALICE,
    )
    engine2.dispatch("pool_start", {}, ALICE)
    res = claim(engine2, "nc-1", ALICE, count=3, nonblock=True)
    assert res["ids"] == [2, 5, 6]
    assert res["uuids"] == ["fake:2", "fake:5", "fake:6"]


def test_static_role_and_owner_pins_with_floating_overflow(tmp_path: Path) -> None:
    clock = Clock()
    engine = Engine(
        SQLiteStore(tmp_path / "state.sqlite"), clock=clock, alive=lambda _: True
    )
    engine.dispatch("pool_create", {"gpus": 6, "provider": "fake"}, ALICE)
    engine.dispatch("pool_start", {}, ALICE)
    engine.dispatch("pool_pin", {"gpu": 5, "role": "judge"}, ALICE)
    engine.dispatch("pool_pin", {"gpu": 1, "owner": "agent-t01"}, ALICE)

    # Agent explicitly requesting judge-pinned GPU 5 is rejected.
    with pytest.raises(ReservationError, match="pinned"):
        claim(
            engine, "agent-explicit-5", ALICE, ids=[5], role="agent", label="agent-t02"
        )

    # agent-t02 cannot get GPU 1 (owner-pinned) or GPU 5 (judge-pinned); gets floating GPUs.
    t02_ids: list[int] = []
    for idx in range(4):
        res = claim(
            engine,
            f"t02-{idx}",
            BOB,
            count=1,
            role="agent",
            label="agent-t02",
            nonblock=True,
        )
        assert res["state"] == "granted"
        t02_ids.extend(res["ids"])
    assert sorted(t02_ids) == [0, 2, 3, 4]
    assert (
        claim(
            engine,
            "t02-5th",
            BOB,
            count=1,
            role="agent",
            label="agent-t02",
            nonblock=True,
        )["state"]
        == "busy"
    )

    # agent-t01 CAN claim owner-pinned GPU 1!
    t01 = claim(
        engine, "t01-1", BOB, count=1, role="agent", label="agent-t01", nonblock=True
    )
    assert t01["ids"] == [1]

    # Judge prefers GPU 5 first, then can overflow onto a freed floating GPU.
    j1 = claim(engine, "judge-1", ALICE, count=1, role="judge", nonblock=True)
    assert j1["ids"] == [5]
    engine.dispatch("release", {"ids": [0]}, BOB)
    j2 = claim(engine, "judge-2", ALICE, count=1, role="judge", nonblock=True)
    assert j2["ids"] == [0]

    # Unpinning GPU 1 makes it floating again.
    engine.dispatch("release", {"ids": [1]}, BOB)
    engine.dispatch("pool_unpin", {"gpu": "fake:1"}, ALICE)
    t02_after = claim(
        engine,
        "t02-after-unpin",
        BOB,
        count=1,
        role="agent",
        label="agent-t02",
        nonblock=True,
    )
    assert t02_after["ids"] == [1]


def test_non_preemptive_priority_queue_ordering(tmp_path: Path) -> None:
    clock = Clock()
    engine = fake_pool(tmp_path / "state.sqlite", clock, count=2)
    agent1 = Peer(1001, 201, 10, "boot", "agent1")
    agent2 = Peer(1002, 202, 11, "boot", "agent2")
    agent3 = Peer(1003, 203, 12, "boot", "agent3")
    judge = Peer(1000, 204, 13, "boot", "operator")

    # Fill both GPUs with running agent workloads.
    r0 = claim(engine, "run-0", agent1, ids=[0], kind="run", role="agent")
    r1 = claim(engine, "run-1", agent2, ids=[1], kind="run", role="agent")
    assert r0["state"] == "granted" and r1["state"] == "granted"

    # Two agents enqueue behind the busy GPUs.
    clock.now += 1
    w1 = claim(engine, "wait-a1", agent2, count=1, role="agent")
    clock.now += 1
    w2 = claim(engine, "wait-a2", agent3, count=1, role="agent")
    assert w1["position"] == 1 and w2["position"] == 2

    # Judge arrives: running agents are NOT preempted, judge moves to position 1!
    clock.now += 1
    wj = claim(engine, "wait-judge", judge, count=1, role="judge")
    assert wj["state"] == "waiting"
    assert wj["position"] == 1
    assert set(engine.store.snapshot().leases.keys()) == {0, 1}
    queue_entries = engine.dispatch("queue", {}, judge)["entries"]
    assert [entry["id"] for entry in queue_entries] == [
        "wait-judge",
        "wait-a1",
        "wait-a2",
    ]
    assert queue_entries[0]["role"] == "judge" and queue_entries[0]["priority"] == 100

    # Agent 1 completes GPU 0: judge immediately receives GPU 0 ahead of waiting agents!
    clock.now += 1
    engine.dispatch("complete", {"grant": r0["grant"]}, agent1)
    assert claim(engine, "wait-judge", judge, count=1, role="judge")["ids"] == [0]
    assert claim(engine, "wait-a1", agent2, count=1, role="agent")["state"] == "waiting"


def test_exclude_uuids_report_contention_wait_idle_and_degraded_history(
    tmp_path: Path,
) -> None:
    clock = Clock()
    engine = fake_pool(tmp_path / "state.sqlite", clock, count=2)

    run1 = claim(engine, "run-1", ALICE, ids=[0], kind="run", role="agent")
    assert run1["uuids"] == ["fake:0"]

    # Same-process supervised completion records degraded quality + contention and frees lease.
    clock.now += 5
    engine.dispatch(
        "complete",
        {
            "grant": run1["grant"],
            "quality": "degraded",
            "contention": [
                {
                    "observed_at": clock.now - 2,
                    "foreign_pid_count": 1,
                    "memory_used_mib": 640,
                    "utilization_pct": 80,
                    "gpu_uuid": "fake:0",
                }
            ],
        },
        ALICE,
    )
    assert 0 not in engine.store.snapshot().leases
    report = engine.dispatch("report", {"days": 1}, ALICE)
    assert report["history"][0]["quality"] == "degraded"
    assert report["history"][0]["peak_foreign_memory_mib"] == 640
    assert report["history"][0]["peak_foreign_utilization"] == 80
    assert report["history"][0]["max_foreign_pids"] == 1
    assert report["history"][0]["contention_count"] == 1

    # Report contention requires an active owned lease.
    claim(engine, "report-owner", ALICE, ids=[0])
    # Report contention quarantines GPU 0 into EXTERNAL_BUSY cooldown.
    quarantine = engine.dispatch(
        "report_contention",
        {"uuids": ["fake:0"], "cooldown_s": 20.0},
        ALICE,
        socket_scope="client",
    )
    assert quarantine["marked"] == ["fake:0"]
    assert engine.store.snapshot().device_states["fake:0"].status == "EXTERNAL_BUSY"

    engine.dispatch("release", {"ids": [0]}, ALICE)
    # wait_idle: specific GPU 0 is NOT ready, but any_eligible sees GPU 1 ready!
    assert not engine.dispatch(
        "wait_idle", {"uuids": ["fake:0"], "any_eligible": False}, ALICE
    )["ready"]
    any_check = engine.dispatch(
        "wait_idle", {"uuids": ["fake:0"], "any_eligible": True}, ALICE
    )
    assert any_check["ready"] is True
    assert any_check["idle_uuids"] == ["fake:1"]

    # Failover retry using exclude_uuids=["fake:0"] lands on GPU 1.
    run2 = claim(
        engine, "run-2", ALICE, count=1, exclude_uuids=["fake:0"], nonblock=True
    )
    assert run2["ids"] == [1]
    assert run2["uuids"] == ["fake:1"]
    engine.dispatch("release", {"ids": [1]}, ALICE)

    # After cooldown expires + 2 consecutive clean scans, GPU 0 returns to IDLE.
    clock.now += 25.0
    assert not engine.dispatch(
        "wait_idle", {"uuids": ["fake:0"], "any_eligible": False}, ALICE
    )["ready"]
    assert engine.store.snapshot().device_states["fake:0"].clean_scans == 1
    assert engine.dispatch(
        "wait_idle", {"uuids": ["fake:0"], "any_eligible": False}, ALICE
    )["ready"]
    assert engine.store.snapshot().device_states["fake:0"].status == "IDLE"


def test_fence_unfence_and_client_socket_privilege_boundaries(tmp_path: Path) -> None:
    clock = Clock()
    engine = fake_pool(tmp_path / "state.sqlite", clock, count=2)

    # Admin fences GPU 0 -> excluded from agents, judges, force claims, and contention override.
    fenced = engine.dispatch(
        "fence",
        {"gpu": "fake:0", "reason": "uncertain cleanup"},
        ALICE,
        socket_scope="admin",
    )
    assert fenced["status"] == "FENCED"
    assert fenced["gpu_uuid"] == "fake:0"
    statuses = engine.dispatch("status", {}, ALICE)
    assert statuses[0]["status"] == "FENCED"
    assert statuses[0]["fence_reason"] == "uncertain cleanup"
    assert (
        claim(engine, "force-fenced", ALICE, ids=[0], force=True, nonblock=True)[
            "state"
        ]
        == "busy"
    )
    assert claim(engine, "judge-any", ALICE, count=1, role="judge", nonblock=True)[
        "ids"
    ] == [1]

    # report_contention does NOT downgrade FENCED to EXTERNAL_BUSY.
    rc = engine.dispatch("report_contention", {"uuids": ["fake:0"]}, ALICE)
    assert rc["skipped_fenced"] == ["fake:0"]
    assert engine.store.snapshot().device_states["fake:0"].status == "FENCED"

    # Client socket cannot spoof judge role, exceed priority 50, release judge lease,
    # mutate pool/pins, or fence/unfence — all fail without mutating state!
    before = engine.store.snapshot()
    for method, params in (
        ("claim", {"request_id": "spoof-role", "role": "judge"}),
        ("claim", {"request_id": "spoof-prio", "role": "agent", "priority": 80}),
        ("release", {"ids": [1]}),
        ("release", {}),
        ("fence", {"gpu": "fake:1", "reason": "hack"}),
        ("unfence", {"gpu": "fake:0"}),
        ("pool_pin", {"gpu": 1, "role": "agent"}),
        ("pool_unpin", {"gpu": 1}),
        ("pool_set", {"standby_gpus": 0}),
        ("pool_stop", {}),
        ("admin", {"gpus": 1, "provider": "fake", "force": True}),
    ):
        with pytest.raises(ReservationError, match="Client socket"):
            engine.dispatch(method, params, ALICE, socket_scope="client")
    assert engine.store.snapshot() == before

    # Client socket CAN perform standard agent/low claims, status, queue, and release own agent lease.
    engine.dispatch("unfence", {"gpu": "fake:0"}, ALICE, socket_scope="admin")
    assert engine.store.snapshot().device_states["fake:0"].status == "IDLE"
    agent_grant = engine.dispatch(
        "claim",
        {"request_id": "client-ok", "role": "agent", "priority": 50},
        BOB,
        socket_scope="client",
    )
    assert agent_grant["state"] == "granted"
    assert agent_grant["ids"] == [0]
    assert engine.dispatch("release", {"ids": [0]}, BOB, socket_scope="client")[
        "ids"
    ] == [0]

    # Admin socket can release the judge lease cleanly.
    assert engine.dispatch("release", {"ids": [1]}, ALICE, socket_scope="admin")[
        "ids"
    ] == [1]


def test_check_contention_reports_foreign_pids(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(reservations, "_host_processes", lambda _: {123: 7})
    clean = [True]

    def dynamic_probe(provider: str, count: int) -> dict[int, GPUObservation]:
        devices = observe(provider, count)
        if not clean[0]:
            devices[0] = replace(
                devices[0],
                memory=500,
                utilization=60,
                processes=(
                    GPUProcess(123, "my-kernel", "alice", 200),
                    GPUProcess(8888, "outsider", "bob", 300),
                ),
            )
        return devices

    engine = Engine(
        SQLiteStore(tmp_path / "state.sqlite"),
        clock=Clock(),
        probe=dynamic_probe,
        alive=lambda _: True,
    )
    engine.dispatch("admin", {"gpus": 2, "provider": "fake"}, ALICE)
    grant = claim(engine, "run-c", ALICE, ids=[0], kind="run")
    clean[0] = False
    check = engine.dispatch(
        "check_contention",
        {"grant": grant["grant"], "known_pids": [123]},
        ALICE,
        socket_scope="client",
    )
    assert check["active"] is True
    assert check["devices"][0]["gpu_uuid"] == "fake:0"
    assert "foreign_pids" not in check["devices"][0]
    assert all(
        not {"pid", "name", "user"} & row.keys()
        for row in check["devices"][0]["processes"]
    )
    assert check["devices"][0]["foreign_pid_count"] == 1


@pytest.mark.parametrize("same_namespace", [True, False])
def test_contention_ignores_forged_pids_and_retains_verified_short_lived_children(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, same_namespace: bool
) -> None:
    engine = fake_pool(tmp_path / "state", Clock())
    run = claim(engine, "owned", ALICE, kind="run", ids=[0])
    views = iter([{123: 7, 444: 1}, {}, {}, {}, {}, {}])
    monkeypatch.setattr(reservations, "_host_processes", lambda _: next(views))
    monkeypatch.setattr(reservations, "_same_pid_namespace", lambda _: same_namespace)
    monkeypatch.setattr(
        reservations, "_same_process", lambda pid, start: pid == 444 and start == 1
    )
    devices = {
        0: replace(
            observe("fake", 1)[0],
            processes=(
                GPUProcess(444, "helper", "alice"),
                GPUProcess(555, "external", "bob"),
            ),
        )
    }
    monkeypatch.setattr(engine, "_read_devices", lambda _, **__: (devices, ""))
    params = {"grant": run["grant"], "known_pids": [444, 555]}
    first = engine.dispatch("check_contention", params, ALICE)
    assert first["devices"][0]["foreign_pids"] == [555]
    reparented = engine.dispatch("check_contention", params, ALICE)
    assert reparented["devices"][0]["foreign_pids"] == [555]
    monkeypatch.setattr(reservations, "_same_process", lambda *_: False)
    reused = engine.dispatch("check_contention", params, ALICE)
    assert reused["devices"][0]["foreign_pids"] == [444, 555]


def test_queued_clean_vram_dirty_vram_returns_waiting_and_unblocks_unrelated_caller(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(pools, "CLEAN_VRAM_TIMEOUT_SECONDS", 0.02)
    monkeypatch.setattr(pools, "CLEAN_VRAM_POLL_SECONDS", 0.005)
    dirty_gpu0 = [False]

    def probe(provider: str, count: int) -> dict[int, GPUObservation]:
        devices = observe(provider, count)
        if dirty_gpu0[0]:
            # Residual 50 MiB passes normal idle (<= 1024 MiB) but fails clean_vram (<= 4 MiB).
            devices[0] = replace(devices[0], memory=50)
        return devices

    clock = Clock()
    engine = Engine(
        SQLiteStore(tmp_path / "state.sqlite"),
        clock=clock,
        probe=probe,
        alive=lambda _: True,
    )
    engine.dispatch("admin", {"gpus": 2, "provider": "fake"}, ALICE)

    # Occupy GPU 0 and GPU 1, enqueue a judge waiting for GPU 0 with clean_vram=True.
    claim(engine, "hold-0", BOB, ids=[0])
    claim(engine, "hold-1", BOB, ids=[1])
    queued = claim(
        engine,
        "judge-q",
        ALICE,
        ids=[0],
        role="judge",
        clean_vram=True,
        idle_profile="normal",
    )
    assert queued["state"] == "waiting"

    # Release both GPUs while GPU 0 has 50 MiB residual VRAM.
    dirty_gpu0[0] = True
    engine.dispatch("release", {"ids": [0, 1]}, BOB)

    # Polling the queued judge must return waiting (never raise ReservationError).
    polled = claim(
        engine,
        "judge-q",
        ALICE,
        ids=[0],
        role="judge",
        clean_vram=True,
        idle_profile="normal",
    )
    assert polled["state"] == "waiting"

    # A lower-priority caller cannot bypass the waiting judge.
    bob_new = claim(engine, "bob-gpu1", BOB, count=1, nonblock=True)
    assert bob_new["state"] == "busy"
    assert 1 not in engine.store.snapshot().leases

    # Once GPU 0 drains to 0 MiB, polling grants the queued judge cleanly.
    dirty_gpu0[0] = False
    granted = claim(
        engine,
        "judge-q",
        ALICE,
        ids=[0],
        role="judge",
        clean_vram=True,
        idle_profile="normal",
    )
    assert granted["state"] == "granted"
    assert granted["ids"] == [0]


def test_count_based_clean_vram_skips_four_dirty_gpus_and_never_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(pools, "CLEAN_VRAM_TIMEOUT_SECONDS", 0.01)
    monkeypatch.setattr(pools, "CLEAN_VRAM_POLL_SECONDS", 0.005)
    dirty_indices = {0, 1, 2, 3}

    def probe(provider: str, count: int) -> dict[int, GPUObservation]:
        devices = observe(provider, count)
        for idx in dirty_indices:
            devices[idx] = replace(devices[idx], memory=50)
        return devices

    engine = Engine(
        SQLiteStore(tmp_path / "state.sqlite"),
        clock=Clock(),
        probe=probe,
        alive=lambda _: True,
    )
    engine.dispatch("admin", {"gpus": 5, "provider": "fake"}, ALICE)

    restricted = claim(
        engine,
        "restricted-dirty",
        ALICE,
        count=1,
        eligible_uuids=["fake:0", "fake:2"],
        clean_vram=True,
        idle_profile="normal",
        nonblock=True,
    )
    assert restricted["state"] == "busy"

    # Skips all 4 dirty GPUs (0..3) and grants clean GPU 4.
    found = claim(
        engine,
        "find-clean",
        ALICE,
        count=1,
        clean_vram=True,
        idle_profile="normal",
        nonblock=True,
    )
    assert found["state"] == "granted"
    assert found["ids"] == [4]

    # When ALL remaining GPUs are dirty, nonblock returns busy and blocking waits (no exception).
    busy = claim(
        engine,
        "all-dirty-nb",
        BOB,
        count=1,
        clean_vram=True,
        idle_profile="normal",
        nonblock=True,
    )
    assert busy["state"] == "busy"
    waiting = claim(
        engine,
        "all-dirty-wait",
        BOB,
        count=1,
        clean_vram=True,
        idle_profile="normal",
    )
    assert waiting["state"] == "waiting"


def test_claim_allowlist_persists_for_queued_judge_and_respects_pool_rules(
    tmp_path: Path,
) -> None:
    engine = fake_pool(tmp_path / "state.sqlite", Clock(), count=5)
    engine.dispatch("pool_set", {"excluded_gpus": [1]}, ALICE)
    engine.dispatch("pool_pin", {"gpu": 2, "role": "agent"}, ALICE)
    claim(engine, "holder", BOB, ids=[3])
    allowlist = ["fake:1", "fake:2", "fake:3", "fake:4"]
    settings = {
        "count": 1,
        "eligible_uuids": allowlist,
        "exclude_uuids": ["fake:4"],
        "kind": "run",
        "role": "judge",
        "idle_profile": "strict",
        "clean_vram": True,
    }
    waiting = claim(engine, "constrained-judge", ALICE, **settings)
    assert waiting["state"] == "waiting"
    assert engine.store.snapshot().queue[
        "constrained-judge"
    ].request.eligible_uuids == tuple(allowlist)
    with pytest.raises(ReservationError, match="Cannot change eligible_uuids"):
        claim(engine, "constrained-judge", ALICE, eligible_uuids=["fake:0"])
    engine.dispatch("release", {"ids": [3]}, BOB)
    granted = claim(engine, "constrained-judge", ALICE)
    assert granted["uuids"] == ["fake:3"]
    with pytest.raises(ReservationError, match="Existing grant is outside"):
        claim(engine, "constrained-judge", ALICE, eligible_uuids=["fake:0"])


@pytest.mark.parametrize("invalid", [[], [0], ["0"], ["fake:0", "fake:0"]])
def test_claim_rejects_invalid_allowlists(tmp_path: Path, invalid: list[Any]) -> None:
    engine = fake_pool(tmp_path / "state.sqlite", Clock())
    with pytest.raises(ReservationError, match="eligible_uuids"):
        claim(engine, "invalid", ALICE, eligible_uuids=invalid)
    with pytest.raises(ReservationError, match="count-based"):
        claim(engine, "exact", ALICE, uuids=["fake:0"], eligible_uuids=["fake:0"])


def test_verify_grant_checks_record_and_live_owner_without_writing_state(
    tmp_path: Path,
) -> None:
    clock = Clock()
    live: bool | None = True
    engine = Engine(
        SQLiteStore(tmp_path / "state.sqlite"), clock=clock, alive=lambda _: live
    )
    engine.dispatch("admin", {"gpus": 1, "provider": "fake"}, ALICE)
    granted = claim(
        engine,
        "judge",
        ALICE,
        kind="run",
        role="judge",
        idle_profile="strict",
        clean_vram=True,
    )
    verification = {
        "grant": granted["grant"],
        "gpu_uuid": "fake:0",
        "pid": ALICE.pid,
        "start_ticks": ALICE.start,
        "boot_id": ALICE.boot,
    }
    original = engine.store.snapshot()
    assert engine.dispatch("verify_grant", verification, BOB) == {"verified": True}
    assert engine.store.snapshot() == original

    for mismatch in (
        {"grant": "other"},
        {"gpu_uuid": "fake:1"},
        {"pid": BOB.pid},
        {"start_ticks": ALICE.start + 1},
        {"boot_id": "earlier-boot"},
    ):
        assert engine.dispatch("verify_grant", verification | mismatch, BOB) == {
            "verified": False
        }
    for live in (False, None):
        assert engine.dispatch("verify_grant", verification, BOB) == {"verified": False}
    live = True
    for invalid_lease in (
        {"role": "agent"},
        {"kind": "manual"},
        {"idle_profile": "normal"},
        {"clean_vram": False},
        {"partial": True},
        {"released": True},
        {"expires": clock.now},
    ):
        with engine.store.transaction() as state:
            state.leases[0] = replace(original.leases[0], **invalid_lease)
        assert engine.dispatch("verify_grant", verification, BOB) == {"verified": False}


def test_owner_fences_persist_and_clear_independently(tmp_path: Path) -> None:
    path = tmp_path / "state.sqlite"
    engine = fake_pool(path, Clock(), count=1)
    engine.dispatch("fence", {"gpu": "fake:0", "reason": "operator hold"}, ALICE)
    engine.dispatch(
        "fence", {"gpu": "fake:0", "owner": "watchdog", "reason": "maintenance"}, BOB
    )
    recovered = Engine(SQLiteStore(path), alive=lambda _: True)
    status = recovered.dispatch("status", {}, ALICE)[0]
    assert status["fence_owners"] == ["operator", "watchdog"]
    assert status["fence_reason"] == "operator hold"
    unchanged = recovered.dispatch("unfence", {"gpu": "fake:0", "owner": "other"}, BOB)
    assert unchanged["fence_owners"] == ["operator", "watchdog"]
    still_fenced = recovered.dispatch(
        "unfence", {"gpu": "fake:0", "owner": "watchdog"}, BOB
    )
    assert still_fenced["status"] == "FENCED"
    assert still_fenced["fence_owners"] == ["operator"]
    assert claim(recovered, "held", ALICE, nonblock=True)["state"] == "busy"
    cleared = recovered.dispatch("unfence", {"gpu": "fake:0"}, ALICE)
    assert cleared["status"] == "IDLE"
    assert cleared["fence_owners"] == []
    assert claim(recovered, "free", ALICE, nonblock=True)["uuids"] == ["fake:0"]


def test_fence_reports_unsettled_leases_until_release(tmp_path: Path) -> None:
    engine = fake_pool(tmp_path / "state.sqlite", Clock(), count=1)
    grant = claim(engine, "agent", ALICE, kind="run", nonblock=True)
    fence = {"gpu": "fake:0", "owner": "watchdog", "reason": "maintenance"}

    assert engine.dispatch("fence", fence, BOB)["lease_active"] is True
    assert claim(engine, "waiting", BOB, nonblock=True)["state"] == "busy"
    assert engine.dispatch("complete", {"grant": grant["grant"]}, ALICE)["active"]
    assert engine.dispatch("fence", fence, BOB)["lease_active"] is False
    assert claim(engine, "still-fenced", ALICE, nonblock=True)["state"] == "busy"


def test_status_reports_external_busy_not_error_on_legacy_signaled_pool(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(pools, "_RECHECK_SECONDS", 0)
    clock = Clock()
    store = SQLiteStore(tmp_path / "state.sqlite")
    manager = SignalManager()
    signals = PoolSignals(store, manager=manager, clock=clock)
    engine = Engine(store, clock=clock, signals=signals, alive=lambda _: True)

    engine.dispatch(
        "pool_create",
        {"gpus": 2, "provider": "fake", "signal_bytes": 512 * 1024**2},
        ALICE,
    )
    engine.dispatch("pool_start", {}, ALICE)
    signals.reconcile()

    # Contention report yields GPU 0's signal on a legacy standby_gpus=None pool.
    engine.dispatch(
        "report_contention", {"uuids": ["fake:0"], "cooldown_s": 30.0}, ALICE
    )
    assert manager.actual("fake", "fake:0") == 0
    statuses = engine.dispatch("status", {}, ALICE)
    assert statuses[0]["status"] == "UNRESERVED"
    assert statuses[0]["device_state"] == "EXTERNAL_BUSY"
    assert "external_busy_until" in statuses[0]
    assert statuses[1]["status"] == "AVAILABLE"
    assert statuses[1]["device_state"] == "STANDBY"


def test_report_contention_enforces_membership_and_client_judge_boundaries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(pools, "_RECHECK_SECONDS", 0)
    clock = Clock()
    store = SQLiteStore(tmp_path / "state.sqlite")
    manager = SignalManager()
    signals = PoolSignals(store, manager=manager, clock=clock)
    engine = Engine(store, clock=clock, signals=signals, alive=lambda _: True)

    engine.dispatch(
        "pool_create",
        {
            "gpus": 4,
            "provider": "fake",
            "eligible_gpus": "all",
            "excluded_gpus": [3],
            "standby_gpus": 2,
            "signal_bytes": 512 * 1024**2,
            "pins": {"2": {"role": "judge"}},
        },
        ALICE,
    )
    engine.dispatch("pool_start", {}, ALICE)
    signals.reconcile()

    # Judge holds GPU 1; GPU 2 is judge-pinned in STANDBY.
    claim(engine, "judge-lease", ALICE, ids=[1], role="judge")
    before = store.snapshot()
    assert manager.actual("fake", "fake:2") == 512 * 1024**2

    # Non-member (excluded GPU 3) rejected for both admin and client.
    for scope in ("admin", "client"):
        with pytest.raises(ReservationError, match="excluded"):
            engine.dispatch(
                "report_contention",
                {"uuids": ["fake:3"]},
                ALICE,
                socket_scope=scope,
            )

    # Client socket cannot report contention on judge-leased GPU 1 or judge-pinned GPU 2.
    with pytest.raises(ReservationError, match="Client socket"):
        engine.dispatch(
            "report_contention",
            {"uuids": ["fake:1"]},
            BOB,
            socket_scope="client",
        )
    with pytest.raises(ReservationError, match="Client socket"):
        engine.dispatch(
            "report_contention",
            {"uuids": ["fake:2"]},
            BOB,
            socket_scope="client",
        )
    assert store.snapshot() == before
    assert manager.actual("fake", "fake:2") == 512 * 1024**2

    # Admin socket CAN report contention on judge-pinned GPU 2.
    res = engine.dispatch(
        "report_contention",
        {"uuids": ["fake:2"], "cooldown_s": 15.0},
        ALICE,
        socket_scope="admin",
    )
    assert res["marked"] == ["fake:2"]
    assert manager.actual("fake", "fake:2") == 0
    assert store.snapshot().device_states["fake:2"].status == "EXTERNAL_BUSY"
