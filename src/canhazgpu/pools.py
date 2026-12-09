"""Reconcile service-owned GPU signals against persistent pool intent."""

from __future__ import annotations

import time
from collections.abc import Callable
from contextlib import AbstractContextManager, nullcontext
from dataclasses import replace
from datetime import UTC, datetime
from threading import Lock
from typing import TypedDict
from uuid import uuid4

from .providers import GPUObservation, ProviderError, observe
from .state import Pool, SignalObservation, State, Store
from .vram import SignalAllocator, SignalError, SignalManager

_MIB = 1024**2
_RECHECK_SECONDS = 2.0


class PoolDeviceStatus(TypedDict):
    """Readiness and last observed service-owned allocation for one member."""

    gpu_id: int
    uuid: str | None
    actual_signal_bytes: int | None
    ready: bool
    observed_at: str | None
    error: str | None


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


def _telemetry_error(device: GPUObservation, size: int) -> str | None:
    if device.provider != "Fake" and device.memory < size // _MIB:
        return "GPU telemetry does not account for the owned signal yet"
    return None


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
    ) -> None:
        self.store = store
        self.instance = instance or uuid4().hex
        self._probe = probe
        self._manager = manager if manager is not None else SignalManager()
        self._publish_lock = publish_lock if publish_lock is not None else nullcontext()
        self._lock = Lock()
        self._epochs: dict[tuple[str, str], int] = {}
        self._working: set[tuple[str, str]] = set()
        self._errors: dict[tuple[str, str], str] = {}
        self._retry: dict[tuple[str, str], tuple[Pool, int, float]] = {}
        self._last_scan = 0.0
        self._last_pool: Pool | None = None

    def has_resources(self) -> bool:
        """Report owned allocations or a native change in progress."""
        with self._lock:
            return bool(self._working or self._manager.owned())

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
            key = (pool.provider, device.identity)
            with self._lock:
                if key in self._working:
                    return "GPU signal is being updated"
                actual = self._manager.actual(*key)
            if not pool.signal_bytes:
                return "GPU signal is being released" if actual else None
        else:
            actual = None
        if not pool.signal_bytes:
            return None
        row = self._current(state, index)
        if (
            row is not None
            and row.revision == pool.revision
            and row.ready
            and device is not None
            and row.uuid == device.identity
            and row.actual_bytes == actual
            and actual is not None
            and actual >= pool.signal_bytes
        ):
            return None
        if row is not None and row.revision == pool.revision and row.error:
            return row.error
        return "GPU signal is not ready for the current pool policy"

    def status(self, state: State) -> PoolStatus:
        """Project desired state and observations from the current instance."""
        pool = state.pool
        devices: list[PoolDeviceStatus] = []
        with self._lock:
            owned = self._manager.owned()
            working = self._working.copy()
            errors = list(self._errors.values())
        draining = 0
        phase = "absent"
        if pool is not None:
            for index in range(pool.count):
                row = self._current(state, index)
                identity = row.uuid if row else None
                actual = (
                    owned.get((pool.provider, identity), 0)
                    if identity
                    else None
                    if pool.signal_bytes and pool.desired_state == "active"
                    else 0
                )
                current = row is not None and row.revision == pool.revision
                ready = (
                    pool.desired_state == "active"
                    and (pool.provider, identity) not in working
                    and (
                        (not pool.signal_bytes and not owned and not working)
                        or bool(
                            current
                            and row is not None
                            and row.ready
                            and row.actual_bytes == actual
                        )
                    )
                )
                devices.append(
                    {
                        "gpu_id": index,
                        "uuid": identity,
                        "actual_signal_bytes": actual,
                        "ready": ready,
                        "observed_at": (
                            datetime.fromtimestamp(row.observed_at, UTC).isoformat()
                            if row
                            else None
                        ),
                        "error": row.error if current and row is not None else None,
                    }
                )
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
            elif all(row["ready"] for row in devices):
                phase = "active"
            else:
                phase = "starting"
        return {
            "phase": phase,
            "desired_state": pool.desired_state if pool else None,
            "revision": pool.revision if pool else None,
            "requested_signal_bytes": pool.signal_bytes if pool else 0,
            "gpus": pool.count if pool else 0,
            "provider": pool.provider if pool else None,
            "devices": devices,
            "draining_reservations": draining,
            "cleanup_errors": errors,
        }

    def read_devices(self, pool: Pool) -> tuple[dict[int, GPUObservation], str]:
        """Read raw usage and adjust only same-instance, UUID-matched signals."""
        with self._lock:
            epochs = self._epochs.copy()
            busy = self._working.copy()
            owned = self._manager.owned()
        try:
            devices = self._probe(pool.provider, pool.count)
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
                mib = size // _MIB
                memory = (
                    device.memory + mib if pool.provider == "fake" else device.memory
                )
                adjusted[index] = replace(device, memory=memory, signal_mib=mib)
        return adjusted, ""

    def _resize(
        self,
        key: tuple[str, str],
        size: int,
        pool: Pool | None,
        *,
        closing: bool = False,
    ) -> int | None:
        with self._publish_lock, self._lock:
            if not closing and self.store.snapshot().pool != pool:
                return None
            self._epochs[key] = self._epochs.get(key, 0) + 1
            self._working.add(key)
        try:
            return self._manager.resize(*key, size)
        finally:
            with self._lock:
                self._epochs[key] += 1
                self._working.remove(key)

    def _publish(self, pool: Pool, updates: dict[int, SignalObservation]) -> None:
        if not updates:
            return
        with self._publish_lock, self.store.transaction() as state:
            if state.pool == pool:
                state.signals.update(updates)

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
        now = time.monotonic()
        if pool == self._last_pool and now - self._last_scan < _RECHECK_SECONDS:
            return
        self._last_scan, self._last_pool = now, pool
        if pool is None:
            self._release_removed(set(), pool)
            return

        target = (
            pool.signal_bytes if pool.desired_state == "active" or state.leases else 0
        )
        if not target and not self._manager.owned():
            return
        if not target:
            self._release_removed(set(), pool)
            self._publish(
                pool,
                {
                    index: SignalObservation(
                        pool.generation,
                        pool.revision,
                        self.instance,
                        row.uuid,
                        self._manager.actual(pool.provider, row.uuid)
                        if row.uuid
                        else 0,
                        False,
                        time.time(),
                    )
                    for index in range(pool.count)
                    if (row := self._current(state, index)) is not None
                },
            )
            return

        try:
            devices = {
                index: device
                for index, device in self._probe(pool.provider, pool.count).items()
                if 0 <= index < pool.count
            }
            probe_error = "Missing GPU telemetry for pool member"
        except ProviderError as exc:
            devices = {}
            probe_error = str(exc)
        if len(devices) == pool.count:
            self._release_removed(
                {(pool.provider, device.identity) for device in devices.values()},
                pool,
            )

        for index in range(pool.count):
            if stopping() or self.store.snapshot().pool != pool:
                return
            device = devices.get(index)
            previous = self._current(state, index)
            identity = (
                device.identity if device else previous.uuid if previous else None
            )
            size = self._manager.actual(pool.provider, identity) if identity else None
            error = probe_error if device is None else None
            if device is not None:
                key = (pool.provider, device.identity)
                fail_pool, failures, retry_at = self._retry.get(key, (pool, 0, 0.0))
                if fail_pool == pool and retry_at > now:
                    continue
                try:
                    if (
                        not previous
                        or previous.revision != pool.revision
                        or not previous.ready
                        or previous.uuid != identity
                    ):
                        size = self._resize(key, target, pool)
                        if size is None:
                            return
                        if pool.provider != "fake":
                            fresh = self._probe(pool.provider, pool.count).get(index)
                            if fresh is None or fresh.identity != identity:
                                raise ProviderError(
                                    "GPU identity changed while applying the signal"
                                )
                            device = fresh
                    assert size is not None
                    error = _telemetry_error(device, size)
                    self._retry.pop(key, None)
                except (SignalError, ProviderError) as exc:
                    size = self._manager.actual(*key)
                    error = str(exc)
                    failures = failures + 1 if fail_pool == pool else 1
                    self._retry[key] = (
                        pool,
                        failures,
                        now + min(30, 2 ** min(failures, 5)),
                    )
            self._publish(
                pool,
                {
                    index: SignalObservation(
                        pool.generation,
                        pool.revision,
                        self.instance,
                        identity,
                        size,
                        error is None and size is not None and size >= target,
                        time.time(),
                        error,
                    ),
                },
            )

    def close(self) -> None:
        """Release service-owned handles after the maintenance worker has stopped."""
        self._release_removed(set(), None, closing=True)
        with self._lock:
            if self._errors:
                raise SignalError("; ".join(self._errors.values()))
