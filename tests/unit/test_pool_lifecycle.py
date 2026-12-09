"""Exercise pool intent, ownership, and admission with deterministic devices."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from threading import Event
from typing import Any

import pytest

from canhazgpu import pools
from canhazgpu.pools import PoolSignals
from canhazgpu.providers import GPUObservation, GPUProcess, observe, parse_nvidia
from canhazgpu.reservations import Engine, ReservationError
from canhazgpu.state import DeviceStateRecord, Peer, SQLiteStore
from canhazgpu.vram import SignalError, SignalManager

MIB = 1024**2
OWNER = Peer(1000, 123, 42, "boot", "owner")
OTHER = Peer(1001, 124, 42, "boot", "other")


@pytest.mark.parametrize("utilization", ["[N/A]", "N/A", ""])
def test_missing_nvidia_utilization_preserves_device_but_prevents_idle_grant(
    utilization: str,
) -> None:
    devices = parse_nvidia(f"5, GPU-physical, NVIDIA B200, {utilization}, 4\n", "")
    assert devices[5].identity == "GPU-physical"
    assert devices[5].utilization is None
    assert not devices[5].is_strict_idle()
    assert not devices[5].is_normal_idle()


class LimitedManager(SignalManager):
    """Fake with a configurable allocation ceiling on one device."""

    limit = 2048 * MIB
    restricted = "fake:1"

    def resize(
        self,
        provider: str,
        identity: str,
        requested_bytes: int,
        *,
        expected_epoch: int | None = None,
    ) -> int:
        if identity == self.restricted and requested_bytes > self.limit:
            raise SignalError("Test GPU has insufficient capacity")
        return super().resize(
            provider, identity, requested_bytes, expected_epoch=expected_epoch
        )


@pytest.fixture(autouse=True)
def reconcile_without_delay(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pools, "_RECHECK_SECONDS", 0)


def operation(engine: Engine, name: str, **params: Any) -> Any:
    """Send a simulated operator or client request."""
    return engine.dispatch(name, params, OWNER)


@pytest.mark.parametrize("hold", ["fence", "report_contention"])
def test_stale_growth_after_gpu_hold_is_discarded(tmp_path: Path, hold: str) -> None:
    entered, resume = Event(), Event()

    class PausedManager(SignalManager):
        def resize(
            self,
            provider: str,
            identity: str,
            requested_bytes: int,
            *,
            expected_epoch: int | None = None,
        ) -> int:
            if requested_bytes:
                entered.set()
                assert resume.wait(3)
            return super().resize(
                provider, identity, requested_bytes, expected_epoch=expected_epoch
            )

    store = SQLiteStore(tmp_path / "state")
    manager = PausedManager()
    signals = PoolSignals(store, manager=manager)
    engine = Engine(store, signals=signals, alive=lambda _: True)
    operation(
        engine,
        "pool_create",
        gpus=1,
        provider="fake",
        eligible_gpus=["fake:0"],
        signal_bytes=512 * MIB,
    )
    operation(engine, "pool_start")
    pool = store.snapshot().pool
    with ThreadPoolExecutor(max_workers=1) as executor:
        pending = executor.submit(signals._resize, ("fake", "fake:0"), 512 * MIB, pool)
        try:
            assert entered.wait(3)
            operation(engine, hold, gpu_uuid="fake:0")
        finally:
            resume.set()
        assert pending.result(timeout=3) is None
    assert manager.actual("fake", "fake:0") == 0
    assert store.snapshot().device_states["fake:0"].status == (
        "FENCED" if hold == "fence" else "EXTERNAL_BUSY"
    )


def test_signal_growth_rechecks_active_leases_and_pool_capacity(tmp_path: Path) -> None:
    store = SQLiteStore(tmp_path / "state")
    signals = PoolSignals(store)
    engine = Engine(store, signals=signals, alive=lambda _: True)
    operation(engine, "pool_create", gpus=2, provider="fake", max_gpus=1)
    operation(engine, "pool_start")
    operation(
        engine, "claim", request_id="judge", ids=[0], role="judge", clean_vram=True
    )
    pool = store.snapshot().pool
    assert signals._resize(("fake", "fake:0"), MIB, pool) is None
    assert signals._resize(("fake", "fake:1"), MIB, pool) is None
    assert signals._manager.owned() == {}


def test_stale_probe_cannot_overwrite_a_new_lease_or_recovered_gpu(
    tmp_path: Path,
) -> None:
    store = SQLiteStore(tmp_path / "state")
    signals = PoolSignals(store)
    engine = Engine(store, signals=signals, alive=lambda _: True)
    operation(engine, "pool_create", gpus=1, provider="fake")
    operation(engine, "pool_start")
    before = store.snapshot()
    operation(engine, "claim", request_id="new", ids=[0])
    stale = DeviceStateRecord("fake:0", "EXTERNAL_BUSY", updated_at=1)
    signals._publish(before.pool, before.device_states, {}, {"fake:0": stale})
    assert store.snapshot().device_states["fake:0"].status == "LEASED"
    operation(engine, "release", ids=[0])
    with store.transaction() as state:
        state.device_states["fake:0"] = stale
    before = store.snapshot()
    with store.transaction() as state:
        state.device_states["fake:0"] = DeviceStateRecord(
            "fake:0", "IDLE", updated_at=2
        )
    signals._publish(before.pool, before.device_states, {}, {"fake:0": stale})
    assert store.snapshot().device_states["fake:0"].status == "IDLE"


def test_missing_noncontiguous_uuid_does_not_invent_index_zero(tmp_path: Path) -> None:
    missing = False

    def probe(provider: str, count: int) -> dict[int, GPUObservation]:
        inventory = observe(provider, 8)
        return {i: row for i, row in inventory.items() if not (missing and i == 5)}

    store = SQLiteStore(tmp_path / "state")
    signals = PoolSignals(store, probe)
    engine = Engine(store, probe=probe, signals=signals, alive=lambda _: True)
    operation(
        engine, "pool_create", provider="fake", eligible_gpus=[5, 7], signal_bytes=MIB
    )
    operation(engine, "pool_start")
    missing = True
    signals.reconcile()
    state = store.snapshot()
    assert 0 not in state.signals and 7 in state.signals
    missing_row = next(
        row for row in signals.status(state)["devices"] if row["uuid"] == "fake:5"
    )
    assert missing_row["gpu_id"] is None and not missing_row["ready"]
    assert missing_row["error"]
    status = operation(engine, "status")
    assert next(row for row in status if row["uuid"] == "fake:5")["gpu_id"] is None


def test_parallel_status_probes_coalesce_but_clean_checks_are_fresh(
    tmp_path: Path,
) -> None:
    probes = 0

    def probe(provider: str, count: int) -> dict[int, GPUObservation]:
        nonlocal probes
        probes += 1
        return observe(provider, count)

    store = SQLiteStore(tmp_path / "state")
    signals = PoolSignals(store, probe, observation_ttl_s=5)
    engine = Engine(store, signals=signals, alive=lambda _: True)
    operation(engine, "pool_create", provider="fake", gpus=1)
    pool = store.snapshot().pool
    probes = 0
    with ThreadPoolExecutor(max_workers=8) as executor:
        assert all(
            result[0]
            for result in executor.map(lambda _: signals.read_devices(pool), range(8))
        )
    assert probes == 1
    signals.read_devices(pool, fresh=True)
    assert probes == 2


def test_pool_stop_drains_grants_but_cancels_partial_holds(tmp_path: Path) -> None:
    store = SQLiteStore(tmp_path / "state")
    owner_live = True
    engine = Engine(store, alive=lambda peer: peer != OWNER or owner_live)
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
    owner_live = False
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
    assert updated["phase"] == "starting"
    assert [row["actual_signal_bytes"] for row in updated["devices"]] == [
        3072 * MIB,
        512 * MIB,
    ]
    assert updated["devices"][1]["error"] is None and updated["devices"][0]["ready"]
    assert store.snapshot().leases[1].grant == original["grant"]
    assert store.snapshot().leases[1].expires == old_expiry
    operation(engine, "release", ids=[1])
    signals.reconcile()
    assert operation(engine, "pool_status")["phase"] == "degraded"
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
        def resize(
            self,
            provider: str,
            identity: str,
            requested_bytes: int,
            *,
            expected_epoch: int | None = None,
        ) -> int:
            if requested_bytes == MIB:
                entered.set()
                if not resume.wait(5):
                    raise TimeoutError("test resize was not released")
            return super().resize(
                provider, identity, requested_bytes, expected_epoch=expected_epoch
            )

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


def test_standby_selection_prefers_role_pin_and_excludes_serving_card(
    tmp_path: Path,
) -> None:
    store = SQLiteStore(tmp_path / "state")
    manager = SignalManager()
    signals = PoolSignals(store, manager=manager)
    engine = Engine(store, signals=signals, alive=lambda _: True)

    operation(
        engine,
        "pool_create",
        gpus=8,
        provider="fake",
        eligible_gpus="all",
        excluded_gpus=[7],
        max_gpus=5,
        standby_gpus=2,
        signal_bytes=512 * MIB,
        pins={"5": {"role": "judge"}},
    )
    operation(engine, "pool_start")
    signals.reconcile()

    status = operation(engine, "pool_status")
    assert status["phase"] == "active"
    assert status["excluded_uuids"] == ["fake:7"]
    assert status["max_gpus"] == 5
    assert status["standby_gpus"] == 2
    assert manager.actual("fake", "fake:7") == 0
    # Role-pinned GPU 5 is prioritized into standby alongside GPU 0.
    assert manager.owned() == {
        ("fake", "fake:5"): 512 * MIB,
        ("fake", "fake:0"): 512 * MIB,
    }
    by_uuid = {row["uuid"]: row for row in status["devices"]}
    assert "fake:7" not in by_uuid
    assert by_uuid["fake:5"]["device_state"] == "STANDBY"
    assert by_uuid["fake:0"]["device_state"] == "STANDBY"
    assert by_uuid["fake:1"]["device_state"] == "IDLE"
    assert by_uuid["fake:1"]["ready"] is True


def test_chaotic_zero_standby_mode_holds_no_signals(tmp_path: Path) -> None:
    store = SQLiteStore(tmp_path / "state")
    manager = SignalManager()
    signals = PoolSignals(store, manager=manager)
    engine = Engine(store, signals=signals, alive=lambda _: True)

    operation(
        engine,
        "pool_create",
        gpus=4,
        provider="fake",
        eligible_gpus="all",
        standby_gpus=0,
        signal_bytes=0,
    )
    operation(engine, "pool_start")
    signals.reconcile()
    assert manager.owned() == {}
    assert operation(engine, "pool_status")["phase"] == "active"

    grant = operation(engine, "claim", request_id="opportunistic", count=1)
    assert grant["state"] == "granted"
    assert len(grant["ids"]) == 1
    assert manager.owned() == {}
    operation(engine, "release", ids=grant["ids"])
    signals.reconcile()
    assert manager.owned() == {}


def test_clean_vram_handoff_pauses_verifies_and_restores_signal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(pools, "CLEAN_VRAM_TIMEOUT_SECONDS", 0.05)
    monkeypatch.setattr(pools, "CLEAN_VRAM_POLL_SECONDS", 0.01)
    store = SQLiteStore(tmp_path / "state")
    residual_mib = {3: 0}

    def probe(provider: str, count: int) -> dict[int, GPUObservation]:
        devices = observe(provider, count)
        devices[3] = replace(devices[3], memory=residual_mib[3])
        return devices

    manager = SignalManager()
    signals = PoolSignals(store, probe, manager=manager)
    engine = Engine(store, signals=signals, alive=lambda _: True)

    operation(
        engine,
        "pool_create",
        gpus=4,
        provider="fake",
        eligible_gpus="all",
        standby_gpus=1,
        signal_bytes=512 * MIB,
        pins={"3": {"role": "judge"}},
    )
    operation(engine, "pool_start")
    signals.reconcile()
    assert manager.actual("fake", "fake:3") == 512 * MIB

    # Strict judge claim with clean_vram=True must release signal and verify <= 4 MiB.
    grant = operation(
        engine,
        "claim",
        request_id="judge-clean",
        ids=[3],
        role="judge",
        clean_vram=True,
        idle_profile="strict",
    )
    assert grant["state"] == "granted"
    assert grant["ids"] == [3]
    assert grant["uuids"] == ["fake:3"]
    assert manager.actual("fake", "fake:3") == 0

    # Reconcile during the clean_vram lease must NOT re-allocate on GPU 3.
    signals.reconcile()
    assert manager.actual("fake", "fake:3") == 0

    # Clean release restores GPU 3 standby signal on reconcile.
    operation(engine, "release", ids=[3])
    signals.reconcile()
    assert manager.actual("fake", "fake:3") == 512 * MIB
    assert store.snapshot().device_states["fake:3"].status == "STANDBY"

    # When residual VRAM stays above 4 MiB after releasing signal, clean_vram rejects grant.
    residual_mib[3] = 50
    denied = operation(
        engine,
        "claim",
        request_id="judge-dirty",
        ids=[3],
        role="judge",
        clean_vram=True,
        idle_profile="normal",
        nonblock=True,
    )
    assert denied["state"] == "busy"


def test_external_takeover_yields_signal_and_migrates_standby_then_recovers(
    tmp_path: Path,
) -> None:
    now = [1_780_000_000.0]
    external_gpu1 = [False]
    spike_gpu1 = [False]

    def probe(provider: str, count: int) -> dict[int, GPUObservation]:
        devices = observe(provider, count)
        if external_gpu1[0]:
            devices[1] = replace(
                devices[1],
                memory=120,
                utilization=85,
                processes=(GPUProcess(9999, "python", "outsider", 120),),
            )
        elif spike_gpu1[0]:
            devices[1] = replace(devices[1], utilization=40)
        return devices

    store = SQLiteStore(tmp_path / "state")
    manager = SignalManager()
    signals = PoolSignals(
        store,
        probe,
        manager=manager,
        clock=lambda: now[0],
        cooldown_s=30.0,
    )
    engine = Engine(
        store,
        clock=lambda: now[0],
        probe=probe,
        signals=signals,
        alive=lambda _: True,
    )

    operation(
        engine,
        "pool_create",
        gpus=3,
        provider="fake",
        eligible_gpus="all",
        standby_gpus=2,
        signal_bytes=512 * MIB,
    )
    operation(engine, "pool_start")
    signals.reconcile()
    assert manager.owned() == {
        ("fake", "fake:0"): 512 * MIB,
        ("fake", "fake:1"): 512 * MIB,
    }
    assert store.snapshot().device_states["fake:2"].status == "IDLE"

    # External user occupies GPU 1 despite its standby signal.
    external_gpu1[0] = True
    signals.reconcile()
    assert manager.actual("fake", "fake:1") == 0
    assert store.snapshot().device_states["fake:1"].status == "EXTERNAL_BUSY"
    assert manager.actual("fake", "fake:0") == 512 * MIB
    assert manager.actual("fake", "fake:2") == 512 * MIB
    assert store.snapshot().device_states["fake:2"].status == "STANDBY"

    # External user leaves GPU 1, but cooldown hasn't expired yet.
    external_gpu1[0] = False
    now[0] += 10.0
    signals.reconcile()
    assert store.snapshot().device_states["fake:1"].status == "EXTERNAL_BUSY"

    # Cooldown expires: scan 1 counts 1 clean scan, transient spike resets it.
    now[0] += 25.0
    signals.reconcile()
    assert store.snapshot().device_states["fake:1"].status == "EXTERNAL_BUSY"
    assert store.snapshot().device_states["fake:1"].clean_scans == 1
    spike_gpu1[0] = True
    signals.reconcile()
    assert store.snapshot().device_states["fake:1"].status == "EXTERNAL_BUSY"
    assert store.snapshot().device_states["fake:1"].clean_scans == 0

    # Two consecutive clean scans restore GPU 1 to IDLE.
    spike_gpu1[0] = False
    signals.reconcile()
    assert store.snapshot().device_states["fake:1"].clean_scans == 1
    signals.reconcile()
    assert store.snapshot().device_states["fake:1"].status == "IDLE"


def test_contention_cooldown_survives_reconciliation_before_run_completion(
    tmp_path: Path,
) -> None:
    store = SQLiteStore(tmp_path / "state")
    signals = PoolSignals(store)
    engine = Engine(store, signals=signals, alive=lambda _: True)
    operation(
        engine,
        "pool_create",
        gpus=2,
        provider="fake",
        standby_gpus=1,
        signal_bytes=512 * MIB,
    )
    operation(engine, "pool_start")
    signals.reconcile()
    lease = operation(engine, "claim", request_id="run", ids=[0], kind="run")
    assert lease["state"] == "granted"

    operation(engine, "report_contention", uuids=["fake:0"], cooldown_s=30.0)
    quarantined = store.snapshot().device_states["fake:0"]
    assert quarantined.status == "EXTERNAL_BUSY"
    signals.reconcile()
    operation(engine, "complete", grant=lease["grant"], quality="degraded")

    assert store.snapshot().device_states["fake:0"] == quarantined
    assert (
        operation(engine, "claim", request_id="next", ids=[0], nonblock=True)["state"]
        == "busy"
    )


def test_stale_standby_scan_does_not_restore_a_quarantined_signal(
    tmp_path: Path,
) -> None:
    store = SQLiteStore(tmp_path / "state")
    report_during_probe = False

    def probe(provider: str, count: int) -> dict[int, GPUObservation]:
        nonlocal report_during_probe
        if report_during_probe:
            report_during_probe = False
            operation(engine, "report_contention", uuids=["fake:0"], cooldown_s=30.0)
        return observe(provider, count)

    signals = PoolSignals(store, probe)
    engine = Engine(store, probe=probe, signals=signals, alive=lambda _: True)
    operation(
        engine,
        "pool_create",
        gpus=2,
        provider="fake",
        standby_gpus=1,
        signal_bytes=512 * MIB,
    )
    operation(engine, "pool_start")
    signals.reconcile()
    assert signals.actual_bytes("fake", "fake:0") == 512 * MIB

    report_during_probe = True
    signals.reconcile()

    assert store.snapshot().device_states["fake:0"].status == "EXTERNAL_BUSY"
    assert signals.actual_bytes("fake", "fake:0") == 0


def test_stale_recovery_scan_does_not_clear_an_extended_cooldown(
    tmp_path: Path,
) -> None:
    store = SQLiteStore(tmp_path / "state")
    extend_during_probe = False
    now = 1000.0

    def probe(provider: str, count: int) -> dict[int, GPUObservation]:
        nonlocal extend_during_probe
        if extend_during_probe:
            extend_during_probe = False
            operation(engine, "report_contention", uuids=["fake:0"], cooldown_s=30.0)
        return observe(provider, count)

    signals = PoolSignals(store, probe, clock=lambda: now)
    engine = Engine(store, clock=lambda: now, probe=probe, signals=signals)
    operation(engine, "pool_create", gpus=1, provider="fake")
    operation(engine, "pool_start")
    operation(engine, "report_contention", uuids=["fake:0"], cooldown_s=10.0)
    now += 11.0
    signals.reconcile()
    assert store.snapshot().device_states["fake:0"].clean_scans == 1

    extend_during_probe = True
    signals.reconcile()

    quarantined = store.snapshot().device_states["fake:0"]
    assert quarantined.status == "EXTERNAL_BUSY"
    assert quarantined.external_busy_until == now + 30.0
    assert quarantined.clean_scans == 0


def test_fence_drops_standby_signal_and_prevents_resignaling_until_unfence(
    tmp_path: Path,
) -> None:
    store = SQLiteStore(tmp_path / "state")
    manager = SignalManager()
    signals = PoolSignals(store, manager=manager)
    engine = Engine(store, signals=signals, alive=lambda _: True)

    operation(
        engine,
        "pool_create",
        gpus=2,
        provider="fake",
        eligible_gpus="all",
        standby_gpus=1,
        signal_bytes=512 * MIB,
    )
    operation(engine, "pool_start")
    signals.reconcile()
    assert manager.actual("fake", "fake:0") == 512 * MIB
    assert manager.actual("fake", "fake:1") == 0

    # Fencing GPU 0 immediately releases its signal; reconciler migrates standby to GPU 1.
    operation(engine, "fence", gpu="fake:0", reason="driver fault")
    assert manager.actual("fake", "fake:0") == 0
    signals.reconcile()
    assert manager.actual("fake", "fake:0") == 0
    assert manager.actual("fake", "fake:1") == 512 * MIB
    assert store.snapshot().device_states["fake:0"].status == "FENCED"

    # Unfencing restores GPU 0 to IDLE and allows claiming again.
    operation(engine, "unfence", gpu="fake:0")
    assert store.snapshot().device_states["fake:0"].status == "IDLE"
    grant = operation(
        engine, "claim", request_id="after-unfence", ids=[0], nonblock=True
    )
    assert grant["state"] == "granted"
    assert grant["ids"] == [0]


@pytest.mark.parametrize("hold", ["fence", "report_contention"])
def test_fence_persists_when_signal_release_fails(tmp_path: Path, hold: str) -> None:
    class DriverFailure(SignalManager):
        def resize(
            self,
            provider: str,
            identity: str,
            requested_bytes: int,
            *,
            expected_epoch: int | None = None,
        ) -> int:
            if requested_bytes == 0:
                raise SignalError("driver release failed")
            return super().resize(
                provider, identity, requested_bytes, expected_epoch=expected_epoch
            )

    store = SQLiteStore(tmp_path / "state")
    signals = PoolSignals(store, manager=DriverFailure())
    engine = Engine(store, signals=signals, alive=lambda _: True)
    operation(engine, "pool_create", gpus=1, provider="fake", signal_bytes=512 * MIB)
    operation(engine, "pool_start")
    signals.reconcile()
    assert signals.actual_bytes("fake", "fake:0") == 512 * MIB

    reply = operation(engine, hold, gpu="fake:0", owner="watchdog")
    if hold == "fence":
        assert reply["lease_active"] is False
    assert store.snapshot().device_states["fake:0"].status == (
        "FENCED" if hold == "fence" else "EXTERNAL_BUSY"
    )
    assert store.snapshot().signals[0].error == "driver release failed"
    assert (
        operation(engine, "claim", request_id="hold", nonblock=True)["state"] == "busy"
    )


def test_queued_clean_vram_waiter_receives_verified_clean_grant_on_tick(
    tmp_path: Path,
) -> None:
    store = SQLiteStore(tmp_path / "state")
    manager = SignalManager()
    signals = PoolSignals(store, manager=manager)
    engine = Engine(store, signals=signals, alive=lambda _: True)

    operation(
        engine,
        "pool_create",
        gpus=1,
        provider="fake",
        signal_bytes=512 * MIB,
    )
    operation(engine, "pool_start")
    signals.reconcile()
    assert manager.actual("fake", "fake:0") == 512 * MIB

    # Agent holds GPU 0 without clean_vram (signal stays held during lease).
    agent = engine.dispatch(
        "claim",
        {"request_id": "agent-hold", "ids": [0], "role": "agent"},
        OTHER,
    )
    assert agent["state"] == "granted"
    assert manager.actual("fake", "fake:0") == 512 * MIB

    # Judge queues for GPU 0 with clean_vram=True and strict idle profile.
    waiting = operation(
        engine,
        "claim",
        request_id="judge-wait",
        ids=[0],
        role="judge",
        clean_vram=True,
        idle_profile="strict",
    )
    assert waiting["state"] == "waiting"

    # Agent releases GPU 0; tick() pauses signal, verifies <= 4 MiB, and grants to judge!
    engine.dispatch("release", {"ids": [0]}, OTHER)
    engine.tick()
    assert manager.actual("fake", "fake:0") == 0
    granted = operation(
        engine,
        "claim",
        request_id="judge-wait",
        ids=[0],
        role="judge",
        clean_vram=True,
        idle_profile="strict",
    )
    assert granted["state"] == "granted"
    assert granted["ids"] == [0]
    assert store.snapshot().leases[0].clean_vram is True

    # After judge releases, reconcile restores the standby signal.
    operation(engine, "release", ids=[0])
    signals.reconcile()
    assert manager.actual("fake", "fake:0") == 512 * MIB


def test_clean_vram_handoff_racing_with_in_flight_reconcile(
    tmp_path: Path,
) -> None:
    entered, resume = Event(), Event()

    class BlockingResizeManager(SignalManager):
        def _set_size(self, allocation: Any, size: int) -> None:
            if size == 512 * MIB and not entered.is_set():
                entered.set()
                if not resume.wait(5):
                    raise TimeoutError("test resize was not released")
            super()._set_size(allocation, size)

    store = SQLiteStore(tmp_path / "state")
    manager = BlockingResizeManager()
    signals = PoolSignals(store, manager=manager)
    engine = Engine(store, signals=signals, alive=lambda _: True)

    operation(
        engine,
        "pool_create",
        gpus=1,
        provider="fake",
        eligible_gpus="all",
        standby_gpus=1,
        signal_bytes=512 * MIB,
    )
    operation(engine, "pool_start")

    with ThreadPoolExecutor(max_workers=2) as executor:
        reconciling = executor.submit(signals.reconcile)
        try:
            assert entered.wait(2)

            # Reconcile holds allocation.lock with actual == 0 and _working == 1.
            # Start clean_vram_handoff concurrently; it must increment _working to 2,
            # wait for allocation.lock, and immediately zero the new signal cleanly.
            def run_handoff() -> bool:
                with signals.clean_vram_handoff(
                    store.snapshot().pool,  # type: ignore[arg-type]
                    ["fake:0"],
                    idle_profile="strict",
                ) as (verified, _, _):
                    return verified

            handoff = executor.submit(run_handoff)
            while signals._working.get(("fake", "fake:0"), 0) < 2:
                pass
            resume.set()
            assert handoff.result(timeout=2) is True
        finally:
            resume.set()
        reconciling.result(timeout=2)

    assert manager.actual("fake", "fake:0") == 0
    assert not signals._working


def test_target_zero_reconcile_preserves_standby_to_idle_during_external_busy_recovery(
    tmp_path: Path,
) -> None:
    now = [1_780_000_000.0]
    store = SQLiteStore(tmp_path / "state")
    manager = SignalManager()
    signals = PoolSignals(store, manager=manager, clock=lambda: now[0], cooldown_s=10.0)
    engine = Engine(store, clock=lambda: now[0], signals=signals, alive=lambda _: True)

    operation(
        engine,
        "pool_create",
        gpus=2,
        provider="fake",
        eligible_gpus="all",
        standby_gpus=1,
        signal_bytes=512 * MIB,
    )
    operation(engine, "pool_start")
    signals.reconcile()
    assert store.snapshot().device_states["fake:0"].status == "STANDBY"

    # Put GPU 1 into EXTERNAL_BUSY and expire its cooldown.
    operation(engine, "report_contention", uuids=["fake:1"], cooldown_s=10.0)
    now[0] += 15.0

    # Set signal_bytes=0 so target == 0 while has_external_busy is True.
    operation(engine, "pool_set", signal_bytes=0)
    signals.reconcile()
    snap = store.snapshot()
    assert manager.owned() == {}
    assert snap.device_states["fake:0"].status == "IDLE"
    assert snap.device_states["fake:1"].status == "EXTERNAL_BUSY"
    assert snap.device_states["fake:1"].clean_scans == 1

    signals.reconcile()
    assert store.snapshot().device_states["fake:1"].status == "IDLE"


def test_unsignaled_externally_busy_gpus_do_not_stall_pool_status_in_starting(
    tmp_path: Path,
) -> None:
    busy_gpus = {1, 2}

    def probe(provider: str, count: int) -> dict[int, GPUObservation]:
        devices = observe(provider, count)
        for idx in busy_gpus:
            devices[idx] = replace(
                devices[idx],
                memory=200,
                utilization=70,
                processes=(GPUProcess(5000 + idx, "python", "outsider", 200),),
            )
        return devices

    store = SQLiteStore(tmp_path / "state")
    manager = SignalManager()
    signals = PoolSignals(store, probe, manager=manager)
    engine = Engine(store, probe=probe, signals=signals, alive=lambda _: True)

    operation(
        engine,
        "pool_create",
        gpus=3,
        provider="fake",
        eligible_gpus="all",
        standby_gpus=2,
        signal_bytes=512 * MIB,
    )
    operation(engine, "pool_start")
    signals.reconcile()

    status = operation(engine, "pool_status")
    assert status["phase"] == "active"
    assert manager.owned() == {("fake", "fake:0"): 512 * MIB}
    by_uuid = {row["uuid"]: row for row in status["devices"]}
    assert by_uuid["fake:0"]["device_state"] == "STANDBY"
    assert by_uuid["fake:1"]["device_state"] == "EXTERNAL_BUSY"
    assert by_uuid["fake:2"]["device_state"] == "EXTERNAL_BUSY"

    # Once GPU 1 becomes clean, two stability scans clear it to IDLE and promote it to STANDBY.
    busy_gpus.remove(1)
    signals.reconcile()
    assert store.snapshot().device_states["fake:1"].clean_scans == 1
    signals.reconcile()
    assert manager.actual("fake", "fake:1") == 512 * MIB
    assert store.snapshot().device_states["fake:1"].status == "STANDBY"


def test_pool_pin_preserves_immediate_readiness_on_standby_gpu(tmp_path: Path) -> None:
    store = SQLiteStore(tmp_path / "state")
    manager = SignalManager()
    signals = PoolSignals(store, manager=manager)
    engine = Engine(store, signals=signals, alive=lambda _: True)

    operation(
        engine,
        "pool_create",
        gpus=2,
        provider="fake",
        eligible_gpus="all",
        standby_gpus=1,
        signal_bytes=512 * MIB,
    )
    operation(engine, "pool_start")
    signals.reconcile()
    assert manager.actual("fake", "fake:0") == 512 * MIB

    # Pinning GPU 0 bumps pool.revision, but GPU 0 already satisfies signal_bytes
    # and must remain immediately claimable without waiting for another reconcile.
    operation(engine, "pool_pin", gpu="fake:0", role="judge")
    grant = operation(
        engine,
        "claim",
        request_id="judge-right-after-pin",
        ids=[0],
        role="judge",
        clean_vram=True,
        idle_profile="strict",
        nonblock=True,
    )
    assert grant["state"] == "granted"
    assert grant["ids"] == [0]
    assert manager.actual("fake", "fake:0") == 0
