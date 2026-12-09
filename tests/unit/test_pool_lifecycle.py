"""Exercise pool intent, ownership, and admission with deterministic devices."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from threading import Event
from typing import Any

import pytest

from canhazgpu import pools
from canhazgpu.pools import PoolSignals
from canhazgpu.providers import GPUObservation, observe
from canhazgpu.reservations import Engine, ReservationError
from canhazgpu.state import Peer, SQLiteStore
from canhazgpu.vram import SignalError, SignalManager

MIB = 1024**2
OWNER = Peer(1000, 123, 42, "boot", "owner")
OTHER = Peer(1001, 124, 42, "boot", "other")


class LimitedManager(SignalManager):
    """Fake with a configurable allocation ceiling on one device."""

    limit = 2048 * MIB
    restricted = "fake:1"

    def resize(self, provider: str, identity: str, requested_bytes: int) -> int:
        if identity == self.restricted and requested_bytes > self.limit:
            raise SignalError("Test GPU has insufficient capacity")
        return super().resize(provider, identity, requested_bytes)


@pytest.fixture(autouse=True)
def reconcile_without_delay(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pools, "_RECHECK_SECONDS", 0)


def operation(engine: Engine, name: str, **params: Any) -> Any:
    """Send a simulated operator or client request."""
    return engine.dispatch(name, params, OWNER)


def test_pool_stop_drains_grants_but_cancels_partial_holds(tmp_path: Path) -> None:
    store = SQLiteStore(tmp_path / "state")
    engine = Engine(store, alive=lambda peer: peer != OWNER)
    assert operation(engine, "pool_status")["phase"] == "absent"
    assert (
        operation(
            engine, "pool_create", gpus=2, provider="fake", signal_bytes=512 * MIB
        )["phase"]
        == "stopped"
    )
    engine.signals.reconcile()
    assert operation(engine, "pool_status")["devices"][0]["actual_signal_bytes"] == 0
    with pytest.raises(ReservationError, match="already exists"):
        operation(engine, "pool_create", gpus=2, provider="fake")
    with pytest.raises(ReservationError, match="stopped"):
        operation(engine, "claim", request_id="early", force=True)
    starting = operation(engine, "pool_start")
    assert starting["phase"] == "starting"
    assert operation(engine, "pool_start")["revision"] == starting["revision"]
    engine.signals.reconcile()
    assert operation(engine, "pool_status")["phase"] == "active"

    run = operation(engine, "claim", request_id="run", ids=[0], kind="run")
    operation(engine, "attach", grant=run["grant"])
    queued = engine.dispatch("claim", {"request_id": "queued", "count": 2}, OTHER)
    assert queued["ids"] == [1]
    stopping = operation(engine, "pool_stop")
    assert stopping["phase"] == "draining" and stopping["draining_reservations"] == 1
    assert operation(engine, "pool_stop")["revision"] == stopping["revision"]
    assert (
        engine.dispatch("claim", {"request_id": "queued", "count": 2}, OTHER)["state"]
        == "pool is stopping"
    )
    with pytest.raises(ReservationError, match="draining"):
        operation(engine, "pool_start")
    with pytest.raises(ReservationError, match="settle"):
        operation(engine, "pool_delete")
    engine.signals.reconcile()
    assert (
        operation(engine, "pool_status")["devices"][0]["actual_signal_bytes"]
        == 512 * MIB
    )
    operation(engine, "complete", grant=run["grant"])
    engine.signals.reconcile()
    assert operation(engine, "pool_status")["phase"] == "stopped"
    assert operation(engine, "pool_delete")["phase"] == "absent"
    assert len(store.snapshot().history) == 1


def test_live_update_partial_readiness_and_actual_usage(tmp_path: Path) -> None:
    store = SQLiteStore(tmp_path / "state")
    external_mib = 0

    def probe(provider: str, count: int) -> dict[int, GPUObservation]:
        result = observe(provider, count)
        result[0] = replace(result[0], memory=external_mib)
        return result

    manager = LimitedManager()
    signals = PoolSignals(store, probe, manager=manager)
    engine = Engine(store, signals=signals, alive=lambda _: True)
    operation(engine, "pool_create", gpus=2, provider="fake", signal_bytes=512 * MIB)
    operation(engine, "pool_start")
    signals.reconcile()
    original = operation(engine, "claim", request_id="manual", ids=[1])
    old_expiry = store.snapshot().leases[1].expires
    operation(engine, "pool_set", signal_bytes=3072 * MIB)
    signals.reconcile()
    updated = operation(engine, "pool_status")
    assert updated["phase"] == "degraded"
    assert [row["actual_signal_bytes"] for row in updated["devices"]] == [
        3072 * MIB,
        512 * MIB,
    ]
    assert updated["devices"][1]["error"] and updated["devices"][0]["ready"]
    assert store.snapshot().leases[1].grant == original["grant"]
    assert store.snapshot().leases[1].expires == old_expiry
    operation(engine, "release", ids=[1])
    assert (
        operation(
            engine, "claim", request_id="not-ready", ids=[1], force=True, nonblock=True
        )["state"]
        == "busy"
    )
    assert operation(engine, "claim", request_id="ready", nonblock=True)["ids"] == [0]
    operation(engine, "release", ids=[0])
    # The other client's allocation is larger than the threshold and remains visible.
    external_mib = 3072
    assert operation(engine, "status")[0]["status"] == "UNRESERVED"
    operation(engine, "pool_set", signal_bytes=0)
    signals.reconcile()
    assert operation(engine, "pool_status")["phase"] == "active"
    assert operation(engine, "status")[0]["status"] == "UNRESERVED"
    operation(engine, "pool_stop")
    assert operation(engine, "pool_status")["phase"] == "stopped"
    assert external_mib == 3072


def test_in_flight_reconcile_cannot_publish_old_revision(tmp_path: Path) -> None:
    entered, resume = Event(), Event()

    class BlockingManager(SignalManager):
        def resize(self, provider: str, identity: str, requested_bytes: int) -> int:
            if requested_bytes == MIB:
                entered.set()
                if not resume.wait(5):
                    raise TimeoutError("test resize was not released")
            return super().resize(provider, identity, requested_bytes)

    store = SQLiteStore(tmp_path / "state")
    signals = PoolSignals(store, manager=BlockingManager())
    engine = Engine(store, signals=signals)
    operation(engine, "pool_create", gpus=1, provider="fake", signal_bytes=MIB)
    first = operation(engine, "pool_start")
    with ThreadPoolExecutor(max_workers=2) as executor:
        apply = executor.submit(signals.reconcile)
        try:
            assert entered.wait(2)
            observed = executor.submit(operation, engine, "pool_status").result(
                timeout=2
            )
            assert observed["phase"] == "starting"
            newer = operation(engine, "pool_set", signal_bytes=2 * MIB)
            assert newer["revision"] > first["revision"]
        finally:
            resume.set()
        apply.result(timeout=2)
    assert not store.snapshot().signals
    signals.reconcile()
    assert (
        operation(engine, "pool_status")["devices"][0]["actual_signal_bytes"] == 2 * MIB
    )


def test_legacy_reset_retains_supported_policy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("canhazgpu.reservations.choose_provider", lambda name: name)
    store = SQLiteStore(tmp_path / "state")
    engine = Engine(store)
    operation(engine, "admin", gpus=2, provider="fake")
    before = operation(engine, "pool_set", signal_bytes=512 * MIB)
    with pytest.raises(ValueError, match="AMD"):
        operation(engine, "admin", gpus=2, provider="amd", force=True)
    assert operation(engine, "pool_status") == before
    operation(engine, "admin", gpus=1, provider="fake", force=True)
    assert operation(engine, "pool_status")["requested_signal_bytes"] == 512 * MIB
    engine.signals.reconcile()
    assert operation(engine, "pool_status")["phase"] == "active"


def test_stale_smaller_pool_does_not_remove_readmitted_signal(tmp_path: Path) -> None:
    probing, resume = Event(), Event()

    def probe(provider: str, count: int) -> dict[int, GPUObservation]:
        if count == 1:
            probing.set()
            if not resume.wait(5):
                raise TimeoutError("test probe was not released")
        return observe(provider, count)

    store = SQLiteStore(tmp_path / "state")
    manager = SignalManager()
    signals = PoolSignals(store, probe, manager=manager)
    engine = Engine(store, signals=signals)
    operation(engine, "pool_create", gpus=2, provider="fake", signal_bytes=MIB)
    operation(engine, "pool_start")
    signals.reconcile()
    operation(engine, "admin", gpus=1, provider="fake", force=True)
    with ThreadPoolExecutor(max_workers=1) as executor:
        apply = executor.submit(signals.reconcile)
        try:
            assert probing.wait(2)
            operation(engine, "admin", gpus=2, provider="fake", force=True)
        finally:
            resume.set()
        apply.result(timeout=2)
    assert manager.actual("fake", "fake:1") == MIB
