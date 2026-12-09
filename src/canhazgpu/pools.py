"""Reconcile service-owned GPU signals against persistent pool intent."""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import AbstractContextManager, contextmanager, nullcontext
from dataclasses import replace
from datetime import UTC, datetime
from threading import Lock, RLock
from typing import NotRequired, TypedDict
from uuid import uuid4

from .providers import (
    STRICT_IDLE_MEMORY_MIB,
    GPUObservation,
    ProviderError,
    observe,
)
from .state import (
    DevicePin,
    DeviceStateRecord,
    Lease,
    Pool,
    SignalObservation,
    State,
    Store,
)
from .vram import SignalAllocator, SignalError, SignalManager

_MIB = 1024**2
_RECHECK_SECONDS = 2.0
DEFAULT_COOLDOWN_SECONDS = 30.0
STABILITY_CLEAN_SCANS = 2
CLEAN_VRAM_TIMEOUT_SECONDS = 2.0
CLEAN_VRAM_POLL_SECONDS = 0.05


class PoolDeviceStatus(TypedDict):
    """Readiness and last observed service-owned allocation for one member."""

    gpu_id: int | None
    uuid: str | None
    actual_signal_bytes: int | None
    ready: bool
    observed_at: str | None
    error: str | None
    device_state: NotRequired[str]
    pin: NotRequired[dict[str, str | None] | None]
    fence_reason: NotRequired[str | None]
    fence_owners: NotRequired[list[str]]
    external_busy_until: NotRequired[str | None]


class PoolStatus(TypedDict):
    """Pool intent and application status from the running service."""

    phase: str
    desired_state: str | None
    revision: int | None
    requested_signal_bytes: int
    gpus: int
    provider: str | None
    devices: list[PoolDeviceStatus]
    draining_reservations: int
    cleanup_errors: list[str]
    eligible_uuids: NotRequired[list[str] | None]
    eligible_all: NotRequired[bool]
    excluded_uuids: NotRequired[list[str]]
    max_gpus: NotRequired[int | None]
    standby_gpus: NotRequired[int | None]
    pins: NotRequired[dict[str, dict[str, str | None]]]


def _telemetry_error(device: GPUObservation, size: int) -> str | None:
    if device.provider != "Fake" and device.memory < size // _MIB:
        return "GPU telemetry does not account for the owned signal yet"
    return None


def _iso(seconds: float | None) -> str | None:
    if seconds is None:
        return None
    return datetime.fromtimestamp(seconds, UTC).isoformat().replace("+00:00", "Z")


def _pin_wire(pin: DevicePin | None) -> dict[str, str | None] | None:
    if pin is None:
        return None
    return {"role": pin.role, "owner": pin.owner}


def _with_signal(
    pool: Pool, raw_device: GPUObservation, owned_size: int
) -> GPUObservation:
    mib = owned_size // _MIB
    memory = raw_device.memory + mib if pool.provider == "fake" else raw_device.memory
    return replace(raw_device, memory=memory, signal_mib=mib)


def _lease_for_device(
    state: State, index: int | None, identity: str | None
) -> Lease | None:
    if identity:
        for lease in state.leases.values():
            if lease.device == identity:
                return lease
    return state.leases.get(index) if index is not None else None


def reconcile_external_busy_state(
    state: State,
    devices: dict[int, GPUObservation],
    now: float,
    *,
    owned_bytes: Callable[[str], int] | None = None,
) -> bool:
    """Advance ``EXTERNAL_BUSY`` devices to ``IDLE`` after cooldown and 2 clean scans.

    Parameters
    ----------
    state : State
        Mutable state inside a write transaction.
    devices : dict[int, GPUObservation]
        Live telemetry observations keyed by host GPU index.
    now : float
        Current epoch timestamp.
    owned_bytes : Callable[[str], int] | None, optional
        Optional callback returning daemon-owned signal bytes for a GPU UUID.

    Returns
    -------
    bool
        True when at least one device state record was updated.
    """
    by_uuid = {device.identity: device for device in devices.values()}
    changed = False
    for uuid, record in list(state.device_states.items()):
        if record.status != "EXTERNAL_BUSY":
            continue
        device = by_uuid.get(uuid)
        if device is None:
            continue
        if record.external_busy_until is not None and now < record.external_busy_until:
            if record.clean_scans != 0:
                state.device_states[uuid] = replace(
                    record, clean_scans=0, updated_at=now
                )
                changed = True
            continue
        own_bytes = owned_bytes(uuid) if owned_bytes is not None else 0
        if own_bytes == 0 and device.is_strict_idle(0):
            scans = record.clean_scans + 1
            if scans >= STABILITY_CLEAN_SCANS:
                state.device_states[uuid] = DeviceStateRecord(
                    uuid=uuid, status="IDLE", updated_at=now
                )
            else:
                state.device_states[uuid] = replace(
                    record, clean_scans=scans, updated_at=now
                )
            changed = True
        elif record.clean_scans != 0:
            state.device_states[uuid] = replace(record, clean_scans=0, updated_at=now)
            changed = True
    return changed


class PoolSignals:
    """Coordinate native handles and observations without holding a store transaction.

    One maintenance worker calls reconcile. Callers can inspect status or
    change intent concurrently with a driver call.
    """

    def __init__(
        self,
        store: Store,
        probe: Callable[[str, int], dict[int, GPUObservation]] = observe,
        *,
        instance: str | None = None,
        manager: SignalAllocator | None = None,
        publish_lock: AbstractContextManager[object] | None = None,
        clock: Callable[[], float] = time.time,
        memory_threshold: int = 1024,
        cooldown_s: float = DEFAULT_COOLDOWN_SECONDS,
        observation_ttl_s: float = 0.0,
    ) -> None:
        self.store = store
        self.instance = instance or uuid4().hex
        self._probe = probe
        self._manager = manager if manager is not None else SignalManager()
        self._publish_lock = publish_lock if publish_lock is not None else nullcontext()
        self._clock = clock
        self._memory_threshold = memory_threshold
        self._cooldown_s = cooldown_s
        self._lock = Lock()
        self._probe_lock = RLock()
        self._observation_ttl_s = observation_ttl_s
        self._observation: tuple[Pool, float, dict[int, GPUObservation]] | None = None
        self._epochs: dict[tuple[str, str], int] = {}
        self._working: dict[tuple[str, str], int] = {}
        self._paused: dict[tuple[str, str], int] = {}
        self._errors: dict[tuple[str, str], str] = {}
        self._retry: dict[tuple[str, str], tuple[Pool, int, float]] = {}
        self._last_scan = 0.0
        self._last_pool: Pool | None = None

    def notify(self) -> None:
        """Clear the scan throttle so the next reconcile runs immediately."""
        with self._lock:
            self._last_scan = 0.0

    def has_resources(self) -> bool:
        """Report owned allocations or a native change in progress."""
        with self._lock:
            return bool(self._working or self._manager.owned())

    def actual_bytes(self, provider: str, identity: str) -> int:
        """Return currently held daemon VRAM bytes for one physical GPU."""
        return self._manager.actual(provider, identity)

    def invalidate(self, provider: str, identity: str) -> None:
        """Invalidate pending signal growth when ownership changes.

        Parameters
        ----------
        provider, identity
            Provider and physical device UUID entering a lease or hold.
        """
        self._manager.invalidate(provider, identity)

    def _current(self, state: State, index: int) -> SignalObservation | None:
        row = state.signals.get(index)
        pool = state.pool
        if (
            row is not None
            and pool is not None
            and row.instance == self.instance
            and row.generation == pool.generation
        ):
            return row
        return None

    def _current_by_uuid(self, state: State, identity: str) -> SignalObservation | None:
        pool = state.pool
        if pool is None:
            return None
        for row in state.signals.values():
            if (
                row.uuid == identity
                and row.instance == self.instance
                and row.generation == pool.generation
            ):
                return row
        return None

    def member_error(
        self, state: State, index: int, device: GPUObservation | None
    ) -> str | None:
        """Return why a member cannot receive a new grant, if applicable."""
        pool = state.pool
        if pool is None:
            return "GPU pool is not initialized"
        if pool.desired_state != "active":
            return "GPU pool is draining" if state.leases else "GPU pool is stopped"
        if device is not None:
            if not pool.is_member(index, device.identity):
                return "GPU is excluded from the pool"
            rec = state.device_states.get(device.identity)
            if rec is not None and rec.status == "FENCED":
                return (
                    f"GPU is fenced: {rec.fence_reason}"
                    if rec.fence_reason
                    else "GPU is fenced"
                )
            key = (pool.provider, device.identity)
            with self._lock:
                if key in self._working:
                    return "GPU signal is being updated"
                is_paused = key in self._paused
                actual = self._manager.actual(*key)
            if not pool.signal_bytes:
                return "GPU signal is being released" if actual else None
            if is_paused and actual == 0:
                return None
        else:
            actual = None
        if not pool.signal_bytes:
            return None

        row = (
            self._current_by_uuid(state, device.identity)
            if device is not None
            else self._current(state, index)
        )
        if row is None:
            row = self._current(state, index)

        if row is not None and row.revision == pool.revision and row.error:
            return row.error

        # Pools with explicit standby_gpus or max_gpus allow claiming clean
        # IDLE GPUs that are intentionally not holding a standby signal, and
        # already-ready standby GPUs across non-size policy updates like pins.
        if pool.standby_gpus is not None or pool.max_gpus is not None:
            if device is None:
                return "Missing GPU telemetry for pool member"
            if actual == 0:
                return None
            if (
                row is not None
                and row.ready
                and row.uuid == device.identity
                and row.actual_bytes == actual
                and actual is not None
                and actual >= pool.signal_bytes
            ):
                return None
            return "GPU signal is not ready for the current pool policy"

        if (
            row is not None
            and row.ready
            and device is not None
            and row.uuid == device.identity
            and row.actual_bytes == actual
            and actual is not None
            and actual >= pool.signal_bytes
        ):
            return None
        return "GPU signal is not ready for the current pool policy"

    def _status_members(
        self, state: State, pool: Pool
    ) -> list[tuple[int | None, str | None]]:
        """Collect ``(gpu_id, uuid)`` pairs to display in ``pool_status``."""
        known_index_by_uuid: dict[str, int] = {}
        for index, obs in state.signals.items():
            if obs.uuid:
                known_index_by_uuid[obs.uuid] = index
        for index, lease in state.leases.items():
            if lease.device:
                known_index_by_uuid[lease.device] = index

        if pool.eligible_uuids is not None:
            members: list[tuple[int | None, str | None]] = []
            for uuid in pool.eligible_uuids:
                if uuid in pool.excluded_uuids:
                    continue
                members.append((known_index_by_uuid.get(uuid), uuid))
            return sorted(
                members, key=lambda item: (item[0] is None, item[0] or 0, item[1] or "")
            )

        if pool.eligible_all or pool.excluded_uuids:
            by_index: dict[int, str | None] = {}
            for index, obs in state.signals.items():
                if obs.uuid and obs.uuid in pool.excluded_uuids:
                    continue
                if pool.eligible_all or 0 <= index < pool.count:
                    by_index[index] = obs.uuid
            for index, lease in state.leases.items():
                if lease.device and lease.device in pool.excluded_uuids:
                    continue
                if pool.eligible_all or 0 <= index < pool.count:
                    by_index.setdefault(index, lease.device or None)
            if not by_index:
                for index in range(pool.count):
                    by_index[index] = None
            return sorted(by_index.items())

        result: list[tuple[int | None, str | None]] = []
        for index in range(pool.count):
            row = self._current(state, index)
            member_lease = state.leases.get(index)
            identity = (
                row.uuid
                if row and row.uuid
                else member_lease.device
                if member_lease and member_lease.device
                else None
            )
            result.append((index, identity))
        return result

    def status(self, state: State) -> PoolStatus:
        """Project desired state and observations from the current instance."""
        pool = state.pool
        devices: list[PoolDeviceStatus] = []
        with self._lock:
            owned = self._manager.owned()
            working = set(self._working)
            errors = list(self._errors.values())
            device_errors = dict(self._errors)
        draining = 0
        phase = "absent"
        if pool is not None:
            members = self._status_members(state, pool)
            for index, identity in members:
                row = (
                    self._current_by_uuid(state, identity)
                    if identity
                    else self._current(state, index)
                    if index is not None
                    else None
                )
                if row is None and identity is None and index is not None:
                    row = self._current(state, index)
                if identity is None and row is not None:
                    identity = row.uuid
                lease = _lease_for_device(state, index, identity)
                rec = state.device_states.get(identity) if identity else None
                actual = (
                    owned.get((pool.provider, identity), 0)
                    if identity
                    else None
                    if pool.signal_bytes
                    and pool.standby_gpus != 0
                    and pool.desired_state == "active"
                    else 0
                )
                current = row is not None and row.revision == pool.revision
                if rec is not None and rec.status == "FENCED":
                    device_state = "FENCED"
                elif lease is not None:
                    device_state = "LEASED"
                elif rec is not None and rec.status == "EXTERNAL_BUSY":
                    device_state = "EXTERNAL_BUSY"
                elif actual and actual >= pool.signal_bytes and pool.signal_bytes > 0:
                    device_state = "STANDBY"
                else:
                    device_state = "IDLE"

                if (
                    device_state == "FENCED"
                    or index is None
                    or pool.desired_state != "active"
                    or (identity is not None and (pool.provider, identity) in working)
                ):
                    ready = False
                elif not pool.signal_bytes or pool.standby_gpus == 0:
                    ready = (
                        not actual
                        and not working
                        and not (current and row is not None and row.error)
                    )
                elif pool.standby_gpus is not None or pool.max_gpus is not None:
                    # Explicit standby/max_gpus policy: both STANDBY (signaled)
                    # and clean IDLE (unsignaled) members are ready when free of errors.
                    if current and row is not None and row.error:
                        ready = False
                    elif actual and actual > 0:
                        ready = bool(
                            current
                            and row is not None
                            and row.ready
                            and row.actual_bytes == actual
                            and actual >= pool.signal_bytes
                        )
                    else:
                        ready = device_state in {
                            "IDLE",
                            "LEASED",
                            "FENCED",
                            "EXTERNAL_BUSY",
                        }
                else:
                    ready = bool(
                        current
                        and row is not None
                        and row.ready
                        and row.actual_bytes == actual
                    )

                device_entry: PoolDeviceStatus = {
                    "gpu_id": index,
                    "uuid": identity,
                    "actual_signal_bytes": actual,
                    "ready": ready,
                    "observed_at": (
                        datetime.fromtimestamp(row.observed_at, UTC).isoformat()
                        if row
                        else None
                    ),
                    "error": device_errors.get((pool.provider, identity or ""))
                    or (row.error if current and row is not None else None),
                    "device_state": device_state,
                    "pin": _pin_wire(pool.pins.get(identity)) if identity else None,
                    "fence_reason": (
                        rec.fence_reason
                        if rec is not None and rec.status == "FENCED"
                        else None
                    ),
                    "external_busy_until": (
                        _iso(rec.external_busy_until)
                        if rec is not None and rec.status == "EXTERNAL_BUSY"
                        else None
                    ),
                }
                if rec is not None and rec.status == "FENCED":
                    device_entry["fence_owners"] = sorted(rec.fences)
                devices.append(device_entry)

            if pool.desired_state == "stopped":
                draining = len(
                    {
                        lease.grant
                        for lease in state.leases.values()
                        if not lease.partial
                    }
                )
                phase = "draining" if draining or owned or working else "stopped"
            elif errors or any(row["error"] for row in devices):
                phase = "degraded"
            elif not pool.signal_bytes or pool.standby_gpus == 0:
                phase = "active" if not owned and not working else "starting"
            elif pool.standby_gpus is not None or pool.max_gpus is not None:
                unleased_clean = sum(
                    1
                    for row in devices
                    if row.get("device_state")
                    not in {"LEASED", "FENCED", "EXTERNAL_BUSY"}
                )
                active_leased = len(state.leases)
                needed = pool.effective_standby_target(unleased_clean, active_leased)
                standby_ready = sum(
                    1
                    for row in devices
                    if row.get("device_state") == "STANDBY" and row["ready"]
                )
                phase = (
                    "active"
                    if not working
                    and standby_ready >= needed
                    and all(row["ready"] for row in devices)
                    else "starting"
                )
            elif all(
                row["ready"]
                or row.get("device_state") in {"FENCED", "EXTERNAL_BUSY"}
                or (
                    row.get("device_state") == "LEASED"
                    and (
                        (lease := _lease_for_device(state, row["gpu_id"], row["uuid"]))
                        is not None
                        and lease.clean_vram
                    )
                )
                for row in devices
            ):
                phase = "active"
            else:
                phase = "starting"

        result: PoolStatus = {
            "phase": phase,
            "desired_state": pool.desired_state if pool else None,
            "revision": pool.revision if pool else None,
            "requested_signal_bytes": pool.signal_bytes if pool else 0,
            "gpus": len(devices)
            if pool
            and (pool.eligible_uuids or pool.eligible_all or pool.excluded_uuids)
            else (pool.count if pool else 0),
            "provider": pool.provider if pool else None,
            "devices": devices,
            "draining_reservations": draining,
            "cleanup_errors": errors,
        }
        if pool is not None:
            result["eligible_uuids"] = (
                list(pool.eligible_uuids) if pool.eligible_uuids is not None else None
            )
            result["eligible_all"] = pool.eligible_all
            result["excluded_uuids"] = list(pool.excluded_uuids)
            result["max_gpus"] = pool.max_gpus
            result["standby_gpus"] = pool.standby_gpus
            result["pins"] = {
                uuid: {"role": pin.role, "owner": pin.owner}
                for uuid, pin in sorted(pool.pins.items())
            }
        return result

    def _observe(self, pool: Pool, *, fresh: bool = False) -> dict[int, GPUObservation]:
        with self._probe_lock:
            cached = self._observation
            if (
                not fresh
                and cached is not None
                and cached[0] == pool
                and time.monotonic() - cached[1] < self._observation_ttl_s
            ):
                return dict(cached[2])
            devices = self._probe(pool.provider, pool.count)
            self._observation = pool, time.monotonic(), dict(devices)
            return devices

    def read_devices(
        self, pool: Pool, *, fresh: bool = False
    ) -> tuple[dict[int, GPUObservation], str]:
        """Read raw usage and adjust only same-instance, UUID-matched signals."""
        with self._lock:
            epochs = self._epochs.copy()
            busy = set(self._working)
            owned = self._manager.owned()
        try:
            devices = self._observe(pool, fresh=fresh)
        except ProviderError as exc:
            return {}, str(exc)
        adjusted: dict[int, GPUObservation] = {}
        with self._lock:
            for index, device in devices.items():
                key = (pool.provider, device.identity)
                if key in busy or self._epochs.get(key) != epochs.get(key):
                    continue
                size = owned.get(key, 0)
                if _telemetry_error(device, size):
                    continue
                adjusted[index] = _with_signal(pool, device, size)
        return adjusted, ""

    def release_device(self, pool: Pool, identity: str) -> int | None:
        """Immediately release any owned VRAM signal on a single physical GPU.

        Parameters
        ----------
        pool : Pool
            Active pool owning the signal.
        identity : str
            Canonical GPU UUID whose signal should be released.

        Returns
        -------
        int | None
            Remaining owned bytes (0 on success), or ``None`` if the pool
            changed concurrently.
        """
        key = (pool.provider, identity)
        self.invalidate(*key)
        with self._lock:
            active = bool(self._manager.actual(*key) or key in self._working)
        if not active:
            self.notify()
            return 0
        try:
            result = self._resize(key, 0, pool)
        except SignalError as exc:
            with self._lock:
                self._errors[key] = str(exc)
            raise
        else:
            with self._lock:
                self._errors.pop(key, None)
            self.notify()
            return result

    @contextmanager
    def clean_vram_handoff(
        self,
        pool: Pool,
        uuids: Sequence[str],
        *,
        idle_profile: str = "normal",
        timeout_s: float | None = None,
        poll_interval_s: float | None = None,
    ) -> Iterator[tuple[bool, dict[int, GPUObservation], str]]:
        """Pause standby signals on target GPUs and verify <= 4 MiB clean telemetry.

        Keeps target UUIDs paused against background reconciliation for the
        duration of the context so the caller can atomically commit a
        ``clean_vram=True`` lease.

        Parameters
        ----------
        pool : Pool
            Current pool configuration.
        uuids : Sequence[str]
            Canonical GPU UUIDs to prepare for a clean-VRAM grant.
        idle_profile : str, optional
            Idle profile (``"strict"`` also requires ``0%`` utilization).
        timeout_s : float | None, optional
            Maximum seconds to poll telemetry waiting for ``memory <= 4 MiB``.
        poll_interval_s : float | None, optional
            Seconds between telemetry verification polls.

        Yields
        ------
        tuple[bool, dict[int, GPUObservation], str]
            ``(verified, latest_devices, error_message)``.
        """
        effective_timeout = (
            CLEAN_VRAM_TIMEOUT_SECONDS if timeout_s is None else timeout_s
        )
        effective_poll = (
            CLEAN_VRAM_POLL_SECONDS if poll_interval_s is None else poll_interval_s
        )
        keys = [(pool.provider, uuid) for uuid in dict.fromkeys(uuids)]
        with self._lock:
            for key in keys:
                self._paused[key] = self._paused.get(key, 0) + 1
        try:
            for key in keys:
                with self._lock:
                    needs_release = bool(
                        self._manager.actual(*key) or key in self._working
                    )
                if needs_release:
                    try:
                        resized = self._resize(key, 0, pool)
                    except SignalError as exc:
                        yield False, {}, str(exc)
                        return
                    if resized is None:
                        yield False, {}, "GPU pool changed while pausing VRAM signal"
                        return
            deadline = time.monotonic() + max(0.0, effective_timeout)
            last_error = "GPU VRAM did not settle to <= 4 MiB before grant"
            while True:
                devices, probe_error = self.read_devices(pool, fresh=True)
                if not probe_error:
                    by_uuid = {dev.identity: dev for dev in devices.values()}
                    all_clean = True
                    for uuid in uuids:
                        dev = by_uuid.get(uuid)
                        if dev is None:
                            all_clean = False
                            last_error = f"Missing telemetry for GPU {uuid}"
                            break
                        if self._manager.actual(pool.provider, uuid) != 0:
                            all_clean = False
                            last_error = f"Daemon signal still present on GPU {uuid}"
                            break
                        if dev.processes:
                            all_clean = False
                            last_error = (
                                f"External compute process active on GPU {uuid}"
                            )
                            break
                        if dev.memory > STRICT_IDLE_MEMORY_MIB:
                            all_clean = False
                            last_error = (
                                f"GPU {uuid} memory {dev.memory} MiB exceeds 4 MiB"
                            )
                            break
                        if idle_profile == "strict" and dev.utilization != 0:
                            all_clean = False
                            last_error = (
                                f"GPU {uuid} utilization {dev.utilization}% is non-zero"
                            )
                            break
                    if all_clean:
                        yield True, devices, ""
                        return
                else:
                    last_error = probe_error
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    yield False, devices, last_error
                    return
                time.sleep(min(effective_poll, remaining))
        finally:
            with self._lock:
                for key in keys:
                    remaining_count = self._paused.get(key, 0) - 1
                    if remaining_count <= 0:
                        self._paused.pop(key, None)
                    else:
                        self._paused[key] = remaining_count
            self.notify()

    def _resize(
        self,
        key: tuple[str, str],
        size: int,
        pool: Pool | None,
        *,
        closing: bool = False,
    ) -> int | None:
        with self._publish_lock, self._lock:
            if not closing:
                state = self.store.snapshot()
                if state.pool != pool:
                    return None
                current = state.device_states.get(key[1])
                if size > 0:
                    if pool is None or pool.desired_state != "active":
                        return None
                    if key[1] in pool.excluded_uuids or (
                        pool.eligible_uuids is not None
                        and key[1] not in pool.eligible_uuids
                    ):
                        return None
                    if any(lease.device == key[1] for lease in state.leases.values()):
                        return None
                    if current is not None and current.status in {
                        "FENCED",
                        "EXTERNAL_BUSY",
                        "LEASED",
                    }:
                        return None
                    occupied = {lease.device for lease in state.leases.values()}
                    occupied.update(
                        identity
                        for provider, identity in self._manager.owned()
                        if provider == key[0]
                    )
                    occupied.update(
                        identity
                        for provider, identity in self._working
                        if provider == key[0]
                    )
                    if (
                        pool.max_gpus is not None
                        and key[1] not in occupied
                        and len(occupied) >= pool.max_gpus
                    ):
                        return None
            if size > 0 and key in self._paused:
                return None
            self._epochs[key] = self._epochs.get(key, 0) + 1
            self._working[key] = self._working.get(key, 0) + 1
            epoch = (
                self._manager.invalidate(*key)
                if size == 0
                else self._manager.epoch(*key)
            )
        try:
            result = self._manager.resize(*key, size, expected_epoch=epoch)
            return result if self._manager.epoch(*key) == epoch else None
        finally:
            with self._lock:
                self._epochs[key] += 1
                remaining_work = self._working.get(key, 0) - 1
                if remaining_work <= 0:
                    self._working.pop(key, None)
                else:
                    self._working[key] = remaining_work

    def _publish(
        self,
        pool: Pool,
        observed_states: dict[str, DeviceStateRecord],
        updates: dict[int, SignalObservation],
        device_states: dict[str, DeviceStateRecord] | None = None,
    ) -> None:
        if not updates and not device_states:
            return
        with self._publish_lock, self.store.transaction() as state:
            if state.pool != pool:
                return
            changed = {
                uuid
                for uuid in state.device_states.keys() | observed_states.keys()
                if state.device_states.get(uuid) != observed_states.get(uuid)
            }
            with self._lock:
                paused = set(self._paused)
            leased_uuids = {
                lease.device for lease in state.leases.values() if lease.device
            }
            if updates:
                for idx, obs in updates.items():
                    if obs.uuid and (
                        obs.uuid in changed
                        or obs.uuid in leased_uuids
                        or (pool.provider, obs.uuid) in paused
                    ):
                        continue
                    if (
                        obs.uuid
                        and (record := state.device_states.get(obs.uuid)) is not None
                        and record.status == "FENCED"
                    ):
                        obs = replace(obs, ready=False)
                    state.signals[idx] = obs
            if device_states:
                leased_uuids = {
                    lease.device for lease in state.leases.values() if lease.device
                }
                for uuid, record in device_states.items():
                    if uuid in changed:
                        continue
                    if (pool.provider, uuid) in paused and record.status == "STANDBY":
                        continue
                    current = state.device_states.get(uuid)
                    if (
                        current is not None
                        and current.status == "FENCED"
                        and record.status != "FENCED"
                    ):
                        continue
                    if uuid in leased_uuids and record.status != "LEASED":
                        continue
                    if record.status in {"EXTERNAL_BUSY", "FENCED", "LEASED"}:
                        self.invalidate(pool.provider, uuid)
                    state.device_states[uuid] = record
                    observed_states[uuid] = record

    def _release_removed(
        self, keep: set[tuple[str, str]], pool: Pool | None, *, closing: bool = False
    ) -> None:
        for key in self._manager.owned().keys() - keep:
            try:
                if self._resize(key, 0, pool, closing=closing) is None:
                    return
            except SignalError as exc:
                with self._lock:
                    self._errors[key] = str(exc)
            else:
                with self._lock:
                    self._errors.pop(key, None)

    def reconcile(self, stopping: Callable[[], bool] = lambda: False) -> None:
        """Apply one pass of the latest pool policy and publish observations."""
        state = self.store.snapshot()
        pool = state.pool
        mono_now = time.monotonic()
        with self._lock:
            if (
                pool == self._last_pool
                and mono_now - self._last_scan < _RECHECK_SECONDS
            ):
                return
            self._last_scan, self._last_pool = mono_now, pool
        if pool is None:
            self._release_removed(set(), pool)
            return

        now = self._clock()
        # Track the states this scan has observed or published so concurrent
        # contention reports cannot be overwritten by an older probe.
        observed_states = dict(state.device_states)
        target = (
            pool.signal_bytes if pool.desired_state == "active" or state.leases else 0
        )

        # Even when target == 0, still advance EXTERNAL_BUSY cooldown recovery
        # when any device is quarantined.
        has_external_busy = any(
            rec.status == "EXTERNAL_BUSY" for rec in state.device_states.values()
        )
        if not target and not self._manager.owned() and not has_external_busy:
            return

        if not target:
            self._release_removed(set(), pool)
            sig_updates = {
                index: SignalObservation(
                    pool.generation,
                    pool.revision,
                    self.instance,
                    row.uuid,
                    self._manager.actual(pool.provider, row.uuid) if row.uuid else 0,
                    False,
                    now,
                )
                for index, row in state.signals.items()
                if self._current(state, index) is not None
            }
            ds_updates: dict[str, DeviceStateRecord] = {}
            for uuid, rec in state.device_states.items():
                if rec.status == "STANDBY":
                    ds_updates[uuid] = DeviceStateRecord(
                        uuid=uuid, status="IDLE", updated_at=now
                    )
            if has_external_busy:
                devices_for_recovery, recovery_err = self.read_devices(pool)
                if not recovery_err:
                    temp = State(
                        pool=pool,
                        device_states=dict(state.device_states),
                    )
                    if reconcile_external_busy_state(
                        temp,
                        devices_for_recovery,
                        now,
                        owned_bytes=lambda u: self._manager.actual(pool.provider, u),
                    ):
                        for uuid, rec in temp.device_states.items():
                            if rec != state.device_states.get(uuid):
                                ds_updates[uuid] = rec
            self._publish(pool, observed_states, sig_updates, ds_updates)
            return

        try:
            raw_devices = self._probe(pool.provider, pool.count)
            eligible = {
                index: device
                for index, device in raw_devices.items()
                if pool.is_member(index, device.identity)
            }
            probe_error = "Missing GPU telemetry for pool member"
            probe_ok = True
        except ProviderError as exc:
            raw_devices = {}
            eligible = {}
            probe_error = str(exc)
            probe_ok = False

        # Step 1: Advance EXTERNAL_BUSY cooldown + stability scans.
        ds_updates = {}
        effective_states: dict[str, DeviceStateRecord] = dict(state.device_states)
        if probe_ok and has_external_busy:
            temp_state = State(pool=pool, device_states=dict(effective_states))
            adjusted_eligible = {
                idx: _with_signal(
                    pool, dev, self._manager.actual(pool.provider, dev.identity)
                )
                for idx, dev in eligible.items()
            }
            if reconcile_external_busy_state(
                temp_state,
                adjusted_eligible,
                now,
                owned_bytes=lambda u: self._manager.actual(pool.provider, u),
            ):
                for uuid, rec in temp_state.device_states.items():
                    if rec != effective_states.get(uuid):
                        effective_states[uuid] = rec
                        ds_updates[uuid] = rec

        # Step 2: Detect external takeovers on STANDBY GPUs and drop signals on
        # unavailable GPUs and clean_vram leases.
        clean_unleased: list[tuple[int, GPUObservation]] = []
        leased_keep_signal: set[str] = set()
        for index, raw_dev in sorted(eligible.items()):
            uuid = raw_dev.identity
            key = (pool.provider, uuid)
            lease = _lease_for_device(state, index, uuid)
            dev_rec = effective_states.get(uuid)

            # A workload reports contention before releasing its lease. Keep
            # the quarantine even if this scan runs before completion.
            if dev_rec is not None and dev_rec.status in {"FENCED", "EXTERNAL_BUSY"}:
                if self._manager.actual(*key) > 0:
                    try:
                        if self._resize(key, 0, pool) is None:
                            return
                    except SignalError as exc:
                        with self._lock:
                            self._errors[key] = str(exc)
                    else:
                        with self._lock:
                            self._errors.pop(key, None)
                continue

            if lease is not None:
                if dev_rec is None or dev_rec.status != "LEASED":
                    updated_rec = DeviceStateRecord(
                        uuid=uuid, status="LEASED", updated_at=now
                    )
                    effective_states[uuid] = updated_rec
                    ds_updates[uuid] = updated_rec
                if not lease.clean_vram and (
                    pool.standby_gpus is None or self._manager.actual(*key) > 0
                ):
                    leased_keep_signal.add(uuid)
                continue

            with self._lock:
                is_paused = key in self._paused
            if is_paused:
                continue

            owned_size = self._manager.actual(*key)
            obs = _with_signal(pool, raw_dev, owned_size)

            # External process took over an unleased STANDBY GPU -> yield signal
            # and quarantine as EXTERNAL_BUSY so standby migrates to another IDLE GPU.
            if owned_size > 0 and not obs.is_normal_idle(
                memory_threshold=self._memory_threshold
            ):
                try:
                    if self._resize(key, 0, pool) is None:
                        return
                except SignalError as exc:
                    with self._lock:
                        self._errors[key] = str(exc)
                else:
                    with self._lock:
                        self._errors.pop(key, None)
                quarantined = DeviceStateRecord(
                    uuid=uuid,
                    status="EXTERNAL_BUSY",
                    external_busy_until=now + self._cooldown_s,
                    clean_scans=0,
                    updated_at=now,
                )
                effective_states[uuid] = quarantined
                ds_updates[uuid] = quarantined
                self._publish(
                    pool,
                    observed_states,
                    {
                        index: SignalObservation(
                            pool.generation,
                            pool.revision,
                            self.instance,
                            uuid,
                            self._manager.actual(*key),
                            False,
                            now,
                        )
                    },
                    {uuid: quarantined},
                )
                continue

            if obs.is_normal_idle(memory_threshold=self._memory_threshold):
                clean_unleased.append((index, raw_dev))
            else:
                # Unsignaled externally occupied GPU: record EXTERNAL_BUSY
                # without a fixed cooldown so stability scans clear it once
                # external usage stops and pool_status does not stall in starting.
                external_rec = DeviceStateRecord(
                    uuid=uuid,
                    status="EXTERNAL_BUSY",
                    external_busy_until=None,
                    clean_scans=0,
                    updated_at=now,
                )
                effective_states[uuid] = external_rec
                ds_updates[uuid] = external_rec

        # Step 3: Pick desired standby set (role pins -> owner pins -> already
        # signaled -> index order), bounded by standby_gpus and max_gpus.
        desired_standby: set[str] = set()
        if pool.desired_state == "active":
            active_leased_count = len(state.leases)
            standby_target = pool.effective_standby_target(
                len(clean_unleased), active_leased_count
            )

            def _standby_rank(
                item: tuple[int, GPUObservation],
            ) -> tuple[int, int, int, int]:
                idx, dev = item
                pin = pool.pins.get(dev.identity)
                has_role = 0 if (pin is not None and pin.role is not None) else 1
                has_owner = 0 if (pin is not None and pin.owner is not None) else 1
                has_signal = (
                    0 if self._manager.actual(pool.provider, dev.identity) > 0 else 1
                )
                return (has_role, has_owner, has_signal, idx)

            for _, dev in sorted(clean_unleased, key=_standby_rank)[:standby_target]:
                desired_standby.add(dev.identity)

        desired_signaled = desired_standby | leased_keep_signal

        # Step 4: Release signals on devices no longer in the desired set once
        # telemetry confirmed the pool inventory.
        eligible_uuids_seen = {dev.identity for dev in eligible.values()}
        if pool.eligible_uuids is not None:
            expected_members = [
                u for u in pool.eligible_uuids if u not in pool.excluded_uuids
            ]
            expected_complete = probe_ok and all(
                u in eligible_uuids_seen for u in expected_members
            )
        elif pool.eligible_all:
            expected_complete = probe_ok and bool(raw_devices)
        else:
            expected_complete = probe_ok and all(
                idx in raw_devices for idx in range(pool.count)
            )
        if expected_complete:
            if stopping() or self.store.snapshot().pool != pool:
                return
            self._release_removed(
                {(pool.provider, uuid) for uuid in desired_signaled},
                pool,
            )

        # Step 5: Apply signals for desired members and publish observations.
        if ds_updates:
            self._publish(pool, observed_states, {}, ds_updates)

        # Build iteration order covering both observed eligible devices and any
        # missing legacy/explicit members so probe errors are published.
        work_items: list[tuple[int | None, GPUObservation | None, str | None]] = []
        seen_indices: set[int] = set()
        seen_uuids: set[str] = set()
        for index, dev in sorted(eligible.items()):
            work_items.append((index, dev, dev.identity))
            seen_indices.add(index)
            seen_uuids.add(dev.identity)
        if pool.eligible_uuids is not None:
            for uuid in pool.eligible_uuids:
                if uuid not in pool.excluded_uuids and uuid not in seen_uuids:
                    work_items.append((None, None, uuid))
        elif not pool.eligible_all:
            for index in range(pool.count):
                if index not in seen_indices:
                    prev = self._current(state, index)
                    if prev and prev.uuid and prev.uuid in pool.excluded_uuids:
                        continue
                    work_items.append((index, None, prev.uuid if prev else None))

        for member_index, device, identity in work_items:
            if stopping() or self.store.snapshot().pool != pool:
                return
            previous = (
                self._current_by_uuid(state, identity)
                if identity
                else self._current(state, member_index)
                if member_index is not None
                else None
            )
            if previous is None and identity is None and member_index is not None:
                previous = self._current(state, member_index)
            if identity is None and previous is not None:
                identity = previous.uuid

            if device is None:
                if member_index is None:
                    if identity:
                        with self._lock:
                            self._errors[(pool.provider, identity)] = probe_error
                    continue
                size = (
                    self._manager.actual(pool.provider, identity) if identity else None
                )
                self._publish(
                    pool,
                    observed_states,
                    {
                        member_index: SignalObservation(
                            pool.generation,
                            pool.revision,
                            self.instance,
                            identity,
                            size,
                            False,
                            self._clock(),
                            probe_error,
                        )
                    },
                )
                continue

            uuid = device.identity
            assert member_index is not None
            key = (pool.provider, uuid)
            with self._lock:
                self._errors.pop(key, None)
            if uuid not in desired_signaled:
                size = self._manager.actual(*key)
                cur_rec = effective_states.get(uuid)
                lease = _lease_for_device(state, member_index, uuid)
                new_ds: dict[str, DeviceStateRecord] = {}
                obs_check = _with_signal(pool, device, size)
                if (
                    lease is None
                    and (cur_rec is None or cur_rec.status == "STANDBY")
                    and size == 0
                    and obs_check.is_normal_idle(
                        memory_threshold=self._memory_threshold
                    )
                ):
                    new_ds[uuid] = DeviceStateRecord(
                        uuid=uuid, status="IDLE", updated_at=self._clock()
                    )
                self._publish(
                    pool,
                    observed_states,
                    {
                        member_index: SignalObservation(
                            pool.generation,
                            pool.revision,
                            self.instance,
                            uuid,
                            size,
                            size == 0 and pool.standby_gpus is not None,
                            self._clock(),
                            None,
                        )
                    },
                    new_ds,
                )
                continue

            with self._lock:
                if key in self._paused:
                    continue
            fail_pool, failures, retry_at = self._retry.get(key, (pool, 0, 0.0))
            if fail_pool == pool and retry_at > mono_now:
                continue
            size = self._manager.actual(*key)
            error: str | None = None
            try:
                if (
                    not previous
                    or previous.revision != pool.revision
                    or not previous.ready
                    or previous.uuid != uuid
                    or size < target
                ):
                    resized = self._resize(key, target, pool)
                    if resized is None:
                        return
                    size = resized
                    if pool.provider != "fake":
                        fresh_map = self._probe(pool.provider, pool.count)
                        fresh = next(
                            (d for d in fresh_map.values() if d.identity == uuid),
                            None,
                        )
                        if fresh is None or fresh.identity != uuid:
                            raise ProviderError(
                                "GPU identity changed while applying the signal"
                            )
                        device = fresh
                error = _telemetry_error(device, size)
                self._retry.pop(key, None)
            except (SignalError, ProviderError) as exc:
                size = self._manager.actual(*key)
                error = str(exc)
                failures = failures + 1 if fail_pool == pool else 1
                self._retry[key] = (
                    pool,
                    failures,
                    mono_now + min(30, 2 ** min(failures, 5)),
                )

            with self._lock:
                if key in self._paused:
                    continue
            current_actual = self._manager.actual(*key)
            if error is None and current_actual < target:
                continue
            ready = error is None and size is not None and size >= target
            lease = _lease_for_device(state, member_index, uuid)
            ds_update: dict[str, DeviceStateRecord] = {}
            if ready and lease is None and uuid in desired_standby:
                ds_update[uuid] = DeviceStateRecord(
                    uuid=uuid, status="STANDBY", updated_at=self._clock()
                )
            self._publish(
                pool,
                observed_states,
                {
                    member_index: SignalObservation(
                        pool.generation,
                        pool.revision,
                        self.instance,
                        uuid,
                        size,
                        ready,
                        self._clock(),
                        error,
                    )
                },
                ds_update,
            )

    def close(self) -> None:
        """Release service-owned handles after the maintenance worker has stopped."""
        self._release_removed(set(), None, closing=True)
        with self._lock:
            if self._errors:
                raise SignalError("; ".join(self._errors.values()))
