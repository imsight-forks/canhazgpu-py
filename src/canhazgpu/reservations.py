"""Host-local reservation state transitions and read snapshots."""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from dataclasses import replace
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

from .pools import PoolSignals, PoolStatus
from .providers import (
    GPUObservation,
    choose_provider,
    detected_model,
    observe,
)
from .state import (
    History,
    Lease,
    Outcome,
    Peer,
    Pool,
    Request,
    State,
    Store,
    Waiter,
    process_alive,
)

QUEUE_GRACE = 120
RUN_GRACE = 300
HISTORY_RETENTION = 90 * 86_400


class ReservationError(RuntimeError):
    """A reservation operation failed or the pool is unavailable."""


def _natural(value: Any, name: str, *, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise ReservationError(f"{name} must be an integer of at least {minimum}")
    return value


def _seconds(value: Any, name: str) -> float:
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
        raise ReservationError(f"{name} must be a positive duration")
    return float(value)


def _ids(value: Any) -> tuple[int, ...]:
    if not isinstance(value, (list, tuple)):
        raise ReservationError("GPU IDs must be a list")
    ids = tuple(_natural(index, "GPU ID") for index in value)
    if len(set(ids)) != len(ids):
        raise ReservationError("duplicate GPU IDs")
    return ids


def _pool(state: State) -> Pool:
    if state.pool is None:
        raise ReservationError(
            "GPU pool not initialized. Run canhazgpu-py admin --gpus N."
        )
    return state.pool


def _record_usage(state: State, lease: Lease, now: float) -> None:
    if lease.released or lease.partial:
        return
    state.history.append(
        History(
            lease.gpu,
            lease.grant,
            lease.owner,
            lease.label,
            lease.kind,
            lease.started,
            now,
        )
    )


def _end(state: State, lease: Lease, now: float) -> None:
    _record_usage(state, lease, now)
    state.last_released[lease.gpu] = now
    del state.leases[lease.gpu]


def _timestamp(seconds: float) -> str:
    return datetime.fromtimestamp(seconds, UTC).isoformat().replace("+00:00", "Z")


def _matches_process(expected: Peer, actual: Peer) -> bool:
    return (
        expected.uid == actual.uid
        and expected.pid == actual.pid
        and expected.start == actual.start
        and expected.boot == actual.boot
    )


def _available(
    state: State,
    request: Request,
    devices: dict[int, GPUObservation],
    signals: PoolSignals,
) -> list[int]:
    pool = _pool(state)
    return [
        index
        for index in (request.ids or range(pool.count))
        if index not in state.leases
        and index in devices
        and signals.member_error(state, index, devices[index]) is None
        and (request.force or not devices[index].is_busy(request.threshold))
    ]


def _sort_candidates(state: State, indices: list[int], label: str) -> list[int]:
    recent = sorted(state.history, key=lambda item: item.end, reverse=True)[:100]
    affinity: dict[int, float] = {}
    for record in recent:
        if record.label == label:
            affinity.setdefault(record.gpu, record.end)
    return sorted(
        indices,
        key=lambda index: (
            index not in affinity,
            -affinity.get(index, 0)
            if index in affinity
            else state.last_released.get(index, 0),
            index,
        ),
    )


def _write_grant(
    state: State,
    waiter: Waiter,
    indices: list[int],
    grant: str,
    now: float,
    devices: dict[int, GPUObservation],
    *,
    partial: bool,
) -> None:
    request = waiter.request
    for gpu in indices:
        previous = state.leases.get(gpu)
        state.leases[gpu] = Lease(
            gpu,
            grant,
            waiter.owner,
            request.label,
            request.kind,
            now,
            now,
            now + request.duration
            if request.kind == "manual" and not partial
            else None,
            request.note,
            waiter.request_id,
            partial,
            False,
            previous.device if previous else devices[gpu].identity,
        )


def _finish_wait(state: State, waiter: Waiter, reason: str, now: float) -> None:
    for lease in list(state.leases.values()):
        if lease.partial and lease.request_id == waiter.request_id:
            _end(state, lease, now)
    del state.queue[waiter.request_id]
    state.outcomes[waiter.request_id] = Outcome(waiter.owner, reason, (), "", now)


def _grant(
    state: State,
    waiter: Waiter,
    indices: list[int],
    now: float,
    devices: dict[int, GPUObservation],
) -> Outcome:
    grant = uuid4().hex
    _write_grant(state, waiter, indices, grant, now, devices, partial=False)
    state.queue.pop(waiter.request_id, None)
    outcome = Outcome(waiter.owner, "granted", tuple(sorted(indices)), grant, now)
    state.outcomes[waiter.request_id] = outcome
    return outcome


def _reply(outcome: Outcome) -> dict[str, Any]:
    return {"state": outcome.state, "ids": list(outcome.ids), "grant": outcome.grant}


def _head(state: State) -> Waiter:
    return min(state.queue.values(), key=lambda item: (item.enqueued, item.request_id))


def _partials(state: State, request_id: str) -> list[int]:
    return sorted(
        index
        for index, lease in state.leases.items()
        if lease.partial and lease.request_id == request_id
    )


def _status(
    state: State,
    devices: dict[int, GPUObservation],
    threshold: int,
    now: float,
    error: str,
    signals: PoolSignals,
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for index in range(_pool(state).count):
        lease = state.leases.get(index)
        device = devices.get(index)
        blocked = signals.member_error(state, index, device) if lease is None else None
        if blocked or (
            device is None and (lease is None or not _pool(state).signal_bytes)
        ):
            results.append(
                {
                    "gpu_id": index,
                    "status": "ERROR",
                    "error": blocked
                    or error
                    or f"No current telemetry for GPU {index}",
                }
            )
            continue
        result: dict[str, Any] = {"gpu_id": index}
        if device is not None:
            result.update(provider=device.provider, gpu_model=device.model)
        count = len(device.processes) if device is not None else 0
        processes = "process" if count == 1 else "processes"
        if lease:
            user = lease.label
            if lease.owner.user and user != lease.owner.user:
                user = f"{lease.owner.user} ({user})"
            validation = (
                "no usage detected" if device is not None else "telemetry unavailable"
            )
            if device is not None and device.is_busy(threshold):
                validation = (
                    f"{device.memory}MB, {count} processes"
                    if count
                    else f"{device.memory}MB used"
                )
            result.update(
                status="IN_USE",
                user=user,
                reservation_type=lease.kind,
                duration=max(now - lease.started, 0),
                started=lease.started,
                validation_info=f"[validated: {validation}]",
                note=lease.note,
            )
            if lease.kind == "run":
                result["last_heartbeat"] = lease.heartbeat
            if lease.expires is not None:
                result["expiry_time"] = lease.expires
        elif device is not None and device.is_busy(threshold):
            result.update(
                status="UNRESERVED",
                unreserved_users=sorted({process.user for process in device.processes})
                or None,
                process_info=f"{device.memory}MB used by {count} {processes}",
            )
        else:
            assert device is not None
            result.update(
                status="AVAILABLE",
                validation_info=f"[validated: {device.memory}MB used]",
            )
            if index in state.last_released:
                result["last_released"] = state.last_released[index]
        model = detected_model(device.processes) if device is not None else None
        if model:
            result["model_info"] = model
        results.append(result)
    return results


def _queue(state: State) -> dict[str, Any]:
    entries: list[dict[str, Any]] = []
    requested = allocated = 0
    for waiter in sorted(
        state.queue.values(), key=lambda item: (item.enqueued, item.request_id)
    ):
        request = waiter.request
        held = _partials(state, waiter.request_id)
        entry: dict[str, Any] = {
            "id": waiter.request_id,
            "user": request.label,
            "actual_user": waiter.owner.user,
            "requested_count": request.count,
            "allocated_gpus": held,
            "reservation_type": request.kind,
            "enqueue_time": _timestamp(waiter.enqueued),
            "last_heartbeat": _timestamp(waiter.heartbeat),
        }
        if request.ids:
            entry["requested_ids"] = list(request.ids)
        if request.duration:
            entry["expiry_duration"] = round(request.duration * 1e9)
        if request.note:
            entry["note"] = request.note
        if request.wait is not None:
            entry["wait_timeout"] = _timestamp(waiter.enqueued + request.wait)
        entries.append(entry)
        requested += request.size
        allocated += len(held)
    return {
        "entries": entries or None,
        "total_waiting": len(entries),
        "total_gpus_requested": requested,
        "total_gpus_allocated": allocated,
    }


class Engine:
    """Allocate GPUs against a common transactional store."""

    def __init__(
        self,
        store: Store,
        memory_threshold: int = 1024,
        *,
        clock: Callable[[], float] = time.time,
        probe: Callable[[str, int], dict[int, GPUObservation]] = observe,
        alive: Callable[[Peer], bool | None] = process_alive,
        signals: PoolSignals | None = None,
    ) -> None:
        self.store = store
        self.memory_threshold = memory_threshold
        self._clock = clock
        self.signals = signals if signals is not None else PoolSignals(store, probe)
        self._alive = alive

    def _read_devices(self, pool: Pool) -> tuple[dict[int, GPUObservation], str]:
        return self.signals.read_devices(pool)

    def _request(self, params: dict[str, Any], peer: Peer, pool: Pool) -> Request:
        ids = _ids(params.get("ids", []))
        count = _natural(
            params.get("count", 1), "GPU count", minimum=1 if not ids else 0
        )
        if ids and count not in (0, 1, len(ids)):
            raise ReservationError(
                f"conflicting gpu count ({count}) and gpu ids (count: {len(ids)})"
            )
        if any(gpu >= pool.count for gpu in ids) or (not ids and count > pool.count):
            raise ReservationError(f"GPU selection exceeds pool size {pool.count}")
        kind = params.get("kind", "manual")
        if kind not in ("manual", "run"):
            raise ReservationError("Unknown reservation type")
        duration = (
            _seconds(params.get("duration", 1800), "Duration")
            if kind == "manual"
            else 0
        )
        wait = params.get("wait")
        threshold = params.get("threshold")
        return Request(
            count,
            ids,
            kind,
            duration,
            _seconds(wait, "Wait") if wait is not None else None,
            bool(params.get("nonblock")),
            bool(params.get("force")) and kind == "manual",
            str(params.get("label") or peer.user),
            str(params.get("note") or ""),
            self.memory_threshold
            if threshold is None
            else _natural(threshold, "Memory threshold"),
        )

    def _expire(
        self, state: State, devices: dict[int, GPUObservation], now: float
    ) -> None:
        for entry in list(state.queue.values()):
            wait = entry.request.wait
            if (
                (wait is not None and now >= entry.enqueued + wait)
                or now >= entry.heartbeat + QUEUE_GRACE
                or self._alive(entry.owner) is False
            ):
                _finish_wait(state, entry, "expired", now)
        for lease in list(state.leases.values()):
            if lease.partial:
                continue
            if lease.kind == "manual":
                if lease.expires is not None and now >= lease.expires:
                    _end(state, lease, now)
                continue
            device = devices.get(lease.gpu)
            if (
                device
                and (not lease.device or lease.device == device.identity)
                and not device.processes
                and not device.is_busy(self.memory_threshold)
                and self._alive(lease.owner) is False
                and (lease.released or now >= lease.heartbeat + RUN_GRACE)
            ):
                _end(state, lease, now)
        state.outcomes = {
            key: value
            for key, value in state.outcomes.items()
            if value.at >= now - HISTORY_RETENTION
        }

    def _advance(
        self, state: State, devices: dict[int, GPUObservation], now: float
    ) -> None:
        while state.queue and _pool(state).desired_state == "active":
            waiter = _head(state)
            if self._alive(waiter.owner) is not True:
                return
            held = _partials(state, waiter.request_id)
            # Recheck even partial cards before issuing the full workload grant.
            if any(
                index not in devices
                or self.signals.member_error(state, index, devices[index]) is not None
                or devices[index].identity != state.leases[index].device
                or (
                    not waiter.request.force
                    and devices[index].is_busy(waiter.request.threshold)
                )
                for index in held
            ):
                return
            needed = waiter.request.size - len(held)
            selected = sorted(_available(state, waiter.request, devices, self.signals))[
                :needed
            ]
            if len(selected) == needed:
                _grant(state, waiter, held + selected, now, devices)
                continue
            _write_grant(
                state, waiter, selected, waiter.request_id, now, devices, partial=True
            )
            return

    def tick(self) -> None:
        """Reconcile persistent state and advance the currently eligible waiters."""
        snapshot = self.store.snapshot()
        if snapshot.pool is None or not (
            snapshot.leases or snapshot.queue or not snapshot.pool.generation
        ):
            return
        devices: dict[int, GPUObservation] = {}
        if snapshot.queue or any(
            lease.kind == "run"
            and (lease.released or self._clock() >= lease.heartbeat + RUN_GRACE)
            for lease in snapshot.leases.values()
        ):
            devices, _ = self._read_devices(snapshot.pool)
        with self.store.transaction() as state:
            if state.pool == snapshot.pool:
                now = self._clock()
                self._expire(state, devices, now)
                self._advance(state, devices, now)

    def shutdown(self) -> None:
        """Retire queued work and retain owned workloads and manual holds."""
        with self.store.transaction() as state:
            now = self._clock()
            for entry in list(state.queue.values()):
                _finish_wait(state, entry, "stopping", now)

    def _admin(self, params: dict[str, Any]) -> dict[str, Any]:
        count = _natural(
            params.get("gpus", params.get("count")), "GPU count", minimum=1
        )
        provider = choose_provider(params.get("provider"))
        with self.store.transaction() as state:
            if state.pool and not params.get("force"):
                raise ReservationError(
                    "GPU pool is already initialized. Specify --force to reset it."
                )
            if any(
                lease.kind == "run" and not lease.partial
                for lease in state.leases.values()
            ):
                raise ReservationError("Managed GPU work is still active")
            existing = state.pool
            replacement = Pool(
                count,
                provider,
                generation=uuid4().hex,
                desired_state=existing.desired_state if existing else "active",
                signal_bytes=existing.signal_bytes if existing else 0,
            )
            now = self._clock()
            for waiter in list(state.queue.values()):
                _finish_wait(state, waiter, "cancelled", now)
            for lease in list(state.leases.values()):
                _end(state, lease, now)
            state.last_released.clear()
            state.signals.clear()
            state.pool = replacement
        return {"gpus": count, "provider": provider}

    def _pool_operation(self, method: str, params: dict[str, Any]) -> PoolStatus:
        if method == "pool_status":
            return self.signals.status(self.store.snapshot())
        replacement = None
        if method == "pool_create":
            replacement = Pool(
                _natural(params.get("gpus"), "GPU count", minimum=1),
                choose_provider(params.get("provider")),
                generation=uuid4().hex,
                desired_state="stopped",
                signal_bytes=_natural(params.get("signal_bytes", 0), "Signal bytes"),
            )
        with self.store.transaction() as state:
            if replacement is not None:
                if state.pool is not None:
                    raise ReservationError("GPU pool already exists")
                state.pool = replacement
            else:
                pool = _pool(state)
                draining = pool.desired_state == "stopped" and (
                    bool(state.leases) or self.signals.has_resources()
                )
                if method == "pool_start":
                    if draining:
                        raise ReservationError("GPU pool is still draining")
                    if pool.desired_state == "stopped":
                        state.pool = replace(
                            pool, desired_state="active", revision=pool.revision + 1
                        )
                elif method == "pool_stop":
                    if pool.desired_state == "active":
                        state.pool = replace(
                            pool, desired_state="stopped", revision=pool.revision + 1
                        )
                        for waiter in list(state.queue.values()):
                            _finish_wait(
                                state, waiter, "pool is stopping", self._clock()
                            )
                elif method == "pool_set":
                    if draining:
                        raise ReservationError("GPU pool is still draining")
                    size = _natural(params.get("signal_bytes"), "Signal bytes")
                    if size != pool.signal_bytes:
                        state.pool = replace(
                            pool, signal_bytes=size, revision=pool.revision + 1
                        )
                elif method == "pool_delete":
                    if pool.desired_state != "stopped" or draining or state.queue:
                        raise ReservationError(
                            "Stop the GPU pool and let its reservations settle before deleting it"
                        )
                    state.pool = None
                    state.signals.clear()
                    state.last_released.clear()
                else:
                    raise ReservationError(f"Unknown pool operation {method!r}")
        return self.signals.status(self.store.snapshot())

    def _waiting_result(self, state: State, waiter: Waiter) -> dict[str, Any]:
        if outcome := state.outcomes.get(waiter.request_id):
            return _reply(outcome)
        ordered = sorted(
            state.queue.values(), key=lambda item: (item.enqueued, item.request_id)
        )
        return {
            "state": "waiting",
            "ids": _partials(state, waiter.request_id),
            "grant": "",
            "position": ordered.index(waiter) + 1,
        }

    def _claim(self, params: dict[str, Any], peer: Peer) -> dict[str, Any]:
        pool = _pool(self.store.snapshot())
        request_id = params.get("request_id")
        if not isinstance(request_id, str) or not request_id or len(request_id) > 128:
            raise ReservationError("An allocation requires a request ID")
        if peer.start <= 0 or not peer.boot:
            raise ReservationError("The service cannot verify the requesting process")
        request = self._request(params, peer, pool)
        devices, error = self._read_devices(pool)
        with self.store.transaction() as state:
            if state.pool != pool:
                raise ReservationError(
                    "GPU pool changed while preparing the allocation. Retry the request."
                )
            now = self._clock()
            self._expire(state, devices, now)
            if outcome := state.outcomes.get(request_id):
                if not _matches_process(outcome.owner, peer):
                    raise ReservationError(
                        "Allocation request is owned by another process"
                    )
                if outcome.state == "granted" and any(
                    (lease := state.leases.get(gpu)) is None
                    or lease.grant != outcome.grant
                    or lease.released
                    for gpu in outcome.ids
                ):
                    return _reply(replace(outcome, state="expired", ids=(), grant=""))
                return _reply(outcome)
            if pool.desired_state != "active":
                raise ReservationError("GPU pool is stopped or draining")
            if waiter := state.queue.get(request_id):
                if not _matches_process(waiter.owner, peer):
                    raise ReservationError("Queue entry is owned by another process")
                waiter = replace(waiter, heartbeat=now)
                state.queue[request_id] = waiter
                self._advance(state, devices, now)
                return self._waiting_result(state, waiter)
            if error or (
                request.ids and any(index not in devices for index in request.ids)
            ):
                raise ReservationError(
                    error or "Missing GPU telemetry for requested device"
                )
            if not devices:
                raise ReservationError("No GPU telemetry available")
            waiter = Waiter(request_id, peer, request, now, now)
            free = _available(state, request, devices, self.signals)
            if len(free) >= request.size:
                if not request.ids:
                    free = _sort_candidates(state, free, request.label)
                return _reply(_grant(state, waiter, free[: request.size], now, devices))
            if request.nonblock:
                outcome = Outcome(peer, "busy", (), "", now)
                state.outcomes[request_id] = outcome
                return _reply(outcome)
            state.queue[request_id] = waiter
            self._advance(state, devices, now)
            return self._waiting_result(state, waiter)

    def _cancel(self, params: dict[str, Any], peer: Peer) -> dict[str, Any]:
        request_id = params.get("request_id")
        if not isinstance(request_id, str) or not request_id or len(request_id) > 128:
            raise ReservationError("Cancellation requires a request ID")
        with self.store.transaction() as state:
            now = self._clock()
            waiter = state.queue.get(request_id)
            if waiter:
                if not _matches_process(waiter.owner, peer):
                    raise ReservationError("Queue entry is owned by another process")
                _finish_wait(state, waiter, "cancelled", now)
                return {"cancelled": True}
            outcome = state.outcomes.get(request_id)
            if outcome:
                if not _matches_process(outcome.owner, peer):
                    raise ReservationError(
                        "Allocation request is owned by another process"
                    )
                if outcome.state != "granted":
                    return {"cancelled": outcome.state == "cancelled"}
                leases = [
                    lease
                    for lease in state.leases.values()
                    if lease.grant == outcome.grant and lease.request_id == request_id
                ]
                if any(lease.attached for lease in leases):
                    return {"cancelled": False}
                for lease in leases:
                    _end(state, lease, now)
            state.outcomes[request_id] = Outcome(peer, "cancelled", (), "", now)
            return {"cancelled": True}

    def _release(self, params: dict[str, Any], peer: Peer) -> dict[str, Any]:
        ids = _ids(params.get("ids", []))
        with self.store.transaction() as state:
            _pool(state)
            now = self._clock()
            released = []
            for lease in list(state.leases.values()):
                owns = peer.uid == lease.owner.uid or (
                    lease.owner.uid < 0 and lease.owner.user == peer.user
                )
                selected = lease.gpu in ids if ids else lease.kind == "manual"
                if owns and selected and not lease.released and not lease.partial:
                    if lease.kind == "run":
                        _record_usage(state, lease, now)
                        state.leases[lease.gpu] = replace(lease, released=True)
                    else:
                        _end(state, lease, now)
                    released.append(lease.gpu)
        return {"ids": sorted(released)}

    def _supervise(
        self, method: str, params: dict[str, Any], peer: Peer
    ) -> dict[str, Any]:
        grant = params.get("grant")
        if not isinstance(grant, str) or not grant:
            raise ReservationError("A run update requires a grant")
        with self.store.transaction() as state:
            leases = [
                lease
                for lease in state.leases.values()
                if lease.grant == grant and lease.kind == "run" and not lease.partial
            ]
            now = self._clock()
            for lease in leases:
                if lease.owner.uid != peer.uid:
                    raise ReservationError("Run grant is owned by another account")
                if method == "abort":
                    if _matches_process(lease.owner, peer):
                        _end(state, lease, now)
                    elif self._alive(lease.owner) is False:
                        _record_usage(state, lease, now)
                        state.leases[lease.gpu] = replace(lease, released=True)
                    else:
                        raise ReservationError(
                            "Only the launch process can abort its live grant"
                        )
                elif method == "complete":
                    _record_usage(state, lease, now)
                    state.leases[lease.gpu] = replace(lease, released=True)
                else:
                    state.leases[lease.gpu] = replace(
                        lease, heartbeat=now, attached=True
                    )
        if method in {"complete", "abort"}:
            self.tick()
        return {"active": bool(leases)}

    def _snapshot(self, method: str, params: dict[str, Any]) -> Any:
        if method == "queue":
            return _queue(self.store.snapshot())
        threshold = params.get("threshold")
        limit = (
            self.memory_threshold
            if threshold is None
            else _natural(threshold, "Memory threshold")
        )
        snapshot = self.store.snapshot()
        pool = _pool(snapshot)
        devices, error = self._read_devices(pool)
        with self.store.transaction() as state:
            if state.pool != pool:
                raise ReservationError(
                    "GPU pool changed while reading telemetry. Retry the request."
                )
            now = self._clock()
            self._expire(state, devices, now)
            statuses = _status(state, devices, limit, now, error, self.signals)
            if method == "status":
                return statuses
            days = _natural(params.get("days", 30), "Report days", minimum=1)
            history = [
                {
                    "user": row.label,
                    "gpu_id": row.gpu,
                    "start_time": _timestamp(row.start),
                    "end_time": _timestamp(row.end),
                    "duration_seconds": max(row.end - row.start, 0),
                    "reservation_type": row.kind,
                }
                for row in state.history
                if row.end >= now - days * 86_400
            ]
            return {"devices": statuses, "history": history, "days": days, "now": now}

    def dispatch(self, method: str, params: dict[str, Any], peer: Peer) -> Any:
        """Apply a service request for an already authenticated peer."""
        if method == "admin":
            return self._admin(params)
        if method in {
            "pool_create",
            "pool_start",
            "pool_stop",
            "pool_set",
            "pool_delete",
            "pool_status",
        }:
            return self._pool_operation(method, params)
        if method == "claim":
            return self._claim(params, peer)
        if method == "cancel":
            return self._cancel(params, peer)
        if method == "release":
            return self._release(params, peer)
        if method in {"attach", "heartbeat", "complete", "abort"}:
            return self._supervise(method, params, peer)
        if method in {"status", "queue", "report"}:
            return self._snapshot(method, params)
        raise ReservationError(f"Unknown reservation operation {method!r}")
