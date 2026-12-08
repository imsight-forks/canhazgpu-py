"""Reservation transitions against a real SQLite database and a fake pool."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import pytest

from canhazgpu.providers import GPUObservation, ProviderError, observe, parse_nvidia
from canhazgpu.reservations import Engine, ReservationError
from canhazgpu.state import Peer, SQLiteStore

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

    engine = Engine(SQLiteStore(tmp_path / "state.sqlite"), clock=clock, probe=probe)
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
