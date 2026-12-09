"""Host-local reservation state transitions and read snapshots."""

from __future__ import annotations

import math
import os
import time
from collections.abc import Callable
from dataclasses import asdict, replace
from datetime import UTC, datetime
from pathlib import Path
from threading import Lock
from typing import Any
from uuid import uuid4

from .pools import (
    DEFAULT_COOLDOWN_SECONDS,
    PoolSignals,
    PoolStatus,
    reconcile_external_busy_state,
)
from .providers import (
    STRICT_IDLE_MEMORY_MIB,
    GPUObservation,
    choose_provider,
    detected_model,
    observe,
)
from .state import (
    ALL_ROLES,
    CLIENT_ROLES,
    IDLE_PROFILES,
    MAX_CLIENT_PRIORITY,
    ROLE_PRIORITIES,
    RUN_QUALITIES,
    ContentionEvent,
    DeviceFence,
    DevicePin,
    DeviceStateRecord,
    History,
    IdleProfile,
    Lease,
    Outcome,
    Peer,
    Pool,
    Request,
    RunQuality,
    SocketScope,
    State,
    Store,
    Waiter,
    proc_start,
    process_alive,
)
from .vram import SignalError

QUEUE_GRACE = 120
RUN_GRACE = 300
HISTORY_RETENTION = 90 * 86_400
MAX_CLIENT_COOLDOWN = 300.0

_ADMIN_ONLY_METHODS: frozenset[str] = frozenset(
    {
        "admin",
        "pool_create",
        "pool_start",
        "pool_stop",
        "pool_set",
        "pool_delete",
        "pool_pin",
        "pool_unpin",
        "fence",
        "unfence",
        "verify_grant",
    }
)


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


def _fence_owner(params: dict[str, Any]) -> str:
    owner = params.get("owner", "operator")
    if not isinstance(owner, str) or not owner.strip() or len(owner.strip()) > 128:
        raise ReservationError(
            "Fence owner must be a non-empty string of at most 128 characters"
        )
    return owner.strip()


def _pool(state: State) -> Pool:
    if state.pool is None:
        raise ReservationError(
            "GPU pool not initialized. Run canhazgpu-py admin --gpus N."
        )
    return state.pool


def _parse_contention(
    raw: Any,
) -> tuple[tuple[ContentionEvent, ...], int, int, int]:
    if raw is None:
        return (), 0, 0, 0
    raw_events: Any
    peak_mem = 0
    peak_util = 0
    max_pids = 0
    if isinstance(raw, dict):
        raw_events = raw.get("events", [])
        if "peak_foreign_memory_mib" in raw:
            peak_mem = _natural(
                raw["peak_foreign_memory_mib"], "peak_foreign_memory_mib"
            )
        if "peak_foreign_utilization" in raw:
            peak_util = _natural(
                raw["peak_foreign_utilization"], "peak_foreign_utilization"
            )
        if "max_foreign_pids" in raw:
            max_pids = _natural(raw["max_foreign_pids"], "max_foreign_pids")
    elif isinstance(raw, (list, tuple)):
        raw_events = raw
    else:
        raise ReservationError("contention must be a list of events or a summary dict")

    if not isinstance(raw_events, (list, tuple)):
        raise ReservationError("contention events must be a list")

    events: list[ContentionEvent] = []
    for item in raw_events:
        if isinstance(item, ContentionEvent):
            event = item
        elif isinstance(item, dict):
            try:
                event = ContentionEvent(
                    observed_at=float(item["observed_at"]),
                    foreign_pid_count=int(item.get("foreign_pid_count", 0)),
                    memory_used_mib=int(item.get("memory_used_mib", 0)),
                    utilization_pct=int(item.get("utilization_pct", 0)),
                    gpu_uuid=str(item.get("gpu_uuid", "")),
                )
            except (KeyError, TypeError, ValueError) as exc:
                raise ReservationError(f"Invalid contention event: {exc}") from exc
        else:
            raise ReservationError("Contention event must be a mapping")
        events.append(event)
        peak_mem = max(peak_mem, event.memory_used_mib)
        peak_util = max(peak_util, event.utilization_pct)
        max_pids = max(max_pids, event.foreign_pid_count)

    return tuple(events), peak_mem, peak_util, max_pids


def _record_usage(
    state: State,
    lease: Lease,
    now: float,
    *,
    quality: RunQuality = "good",
    contention_events: tuple[ContentionEvent, ...] = (),
    peak_foreign_memory_mib: int = 0,
    peak_foreign_utilization: int = 0,
    max_foreign_pids: int = 0,
) -> None:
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
            device=lease.device,
            role=lease.role,
            quality=quality,
            contention_events=contention_events,
            peak_foreign_memory_mib=peak_foreign_memory_mib,
            peak_foreign_utilization=peak_foreign_utilization,
            max_foreign_pids=max_foreign_pids,
        )
    )


def _end(
    state: State,
    lease: Lease,
    now: float,
    *,
    quality: RunQuality = "good",
    contention_events: tuple[ContentionEvent, ...] = (),
    peak_foreign_memory_mib: int = 0,
    peak_foreign_utilization: int = 0,
    max_foreign_pids: int = 0,
) -> None:
    _record_usage(
        state,
        lease,
        now,
        quality=quality,
        contention_events=contention_events,
        peak_foreign_memory_mib=peak_foreign_memory_mib,
        peak_foreign_utilization=peak_foreign_utilization,
        max_foreign_pids=max_foreign_pids,
    )
    state.last_released[lease.gpu] = now
    del state.leases[lease.gpu]
    if lease.device:
        current = state.device_states.get(lease.device)
        if current is None or current.status == "LEASED":
            state.device_states[lease.device] = DeviceStateRecord(
                uuid=lease.device, status="IDLE", updated_at=now
            )


def _timestamp(seconds: float) -> str:
    return datetime.fromtimestamp(seconds, UTC).isoformat().replace("+00:00", "Z")


def _matches_process(expected: Peer, actual: Peer) -> bool:
    return (
        expected.uid == actual.uid
        and expected.pid == actual.pid
        and expected.start == actual.start
        and expected.boot == actual.boot
    )


def _queue_sort_key(item: Waiter) -> tuple[int, float, str]:
    return (-item.request.priority, item.enqueued, item.request_id)


def _head(state: State) -> Waiter:
    return min(state.queue.values(), key=_queue_sort_key)


def _partials(state: State, request_id: str) -> list[int]:
    return sorted(
        index
        for index, lease in state.leases.items()
        if lease.partial and lease.request_id == request_id
    )


def _leased_uuids(state: State) -> set[str]:
    return {lease.device for lease in state.leases.values() if lease.device}


def _resolve_ref(
    ref: Any,
    devices: dict[int, GPUObservation],
    *,
    known_uuids: set[str] | None = None,
    allow_unobserved_uuid: bool = False,
) -> tuple[str, int | None]:
    by_uuid = {dev.identity: idx for idx, dev in devices.items()}
    if type(ref) is int:
        if ref < 0:
            raise ReservationError(f"GPU index must be nonnegative, got {ref}")
        dev = devices.get(ref)
        if dev is None:
            raise ReservationError(f"Unknown GPU index {ref}")
        return dev.identity, ref
    if isinstance(ref, str):
        text = ref.strip()
        if not text:
            raise ReservationError("GPU identifier must not be empty")
        if text in by_uuid:
            return text, by_uuid[text]
        if known_uuids and text in known_uuids:
            return text, by_uuid.get(text)
        if text.isdecimal():
            idx = int(text)
            dev = devices.get(idx)
            if dev is None:
                raise ReservationError(f"Unknown GPU index {idx}")
            return dev.identity, idx
        if allow_unobserved_uuid:
            return text, by_uuid.get(text)
        raise ReservationError(f"Unknown GPU identifier {ref!r}")
    raise ReservationError("GPU identifier must be a UUID string or integer index")


def _resolve_ref_list(
    raw: Any,
    devices: dict[int, GPUObservation],
    name: str,
    *,
    known_uuids: set[str] | None = None,
    allow_unobserved_uuid: bool = False,
) -> tuple[str, ...]:
    if not isinstance(raw, (list, tuple)):
        raise ReservationError(f"{name} must be a list of GPU UUIDs or indices")
    resolved: list[str] = []
    for item in raw:
        uuid, _ = _resolve_ref(
            item,
            devices,
            known_uuids=known_uuids,
            allow_unobserved_uuid=allow_unobserved_uuid,
        )
        if uuid in resolved:
            raise ReservationError(f"duplicate GPU in {name}: {uuid}")
        resolved.append(uuid)
    return tuple(resolved)


def _max_index_hint(items: list[Any]) -> int | None:
    indices: list[int] = []
    for item in items:
        if type(item) is int and item >= 0:
            indices.append(item)
        elif isinstance(item, str):
            stripped = item.strip()
            if stripped.isdecimal():
                indices.append(int(stripped))
            elif stripped.startswith("fake:") and stripped[5:].isdecimal():
                indices.append(int(stripped[5:]))
    return max(indices) if indices else None


def _is_device_idle(device: GPUObservation, request: Request) -> bool:
    if request.force:
        return True
    if request.idle_profile == "strict":
        return device.is_strict_idle()
    return device.is_normal_idle(memory_threshold=request.threshold)


def _cap_remaining(state: State, pool: Pool, waiter_request_id: str = "") -> int | None:
    if pool.max_gpus is None:
        return None
    other_leases = sum(
        1
        for lease in state.leases.values()
        if not (lease.partial and lease.request_id == waiter_request_id)
    )
    own_partials = len(_partials(state, waiter_request_id)) if waiter_request_id else 0
    return max(0, pool.max_gpus - other_leases - own_partials)


def _matches_candidate(
    pool: Pool, request: Request, peer: Peer, device: GPUObservation
) -> bool:
    uuid = device.identity
    pin = pool.pins.get(uuid)
    return (
        pool.is_member(device.index, uuid)
        and (request.eligible_uuids is None or uuid in request.eligible_uuids)
        and uuid not in request.exclude_uuids
        and (
            pin is None
            or pin.matches(role=request.role, owner_user=peer.user, label=request.label)
        )
    )


def _available(
    state: State,
    request: Request,
    peer: Peer,
    devices: dict[int, GPUObservation],
    signals: PoolSignals,
    *,
    waiter_request_id: str = "",
    extra_exclude_uuids: frozenset[str] = frozenset(),
) -> list[int]:
    pool = _pool(state)
    cap = _cap_remaining(state, pool, waiter_request_id)
    if cap is not None and cap <= 0:
        return []
    leased_uuids = _leased_uuids(state)
    if request.uuids:
        candidate_indices = [
            index
            for index, dev in sorted(devices.items())
            if dev.identity in request.uuids
        ]
    elif request.ids:
        candidate_indices = list(request.ids)
    else:
        candidate_indices = sorted(devices.keys())

    eligible: list[int] = []
    for index in candidate_indices:
        if index in state.leases:
            continue
        device = devices.get(index)
        if device is None:
            continue
        if device.identity in leased_uuids:
            continue
        if device.identity in extra_exclude_uuids or not _matches_candidate(
            pool, request, peer, device
        ):
            continue
        rec = state.device_states.get(device.identity)
        if rec is not None and rec.status in {"FENCED", "EXTERNAL_BUSY"}:
            continue
        if signals.member_error(state, index, device) is not None:
            continue
        if not _is_device_idle(device, request):
            continue
        eligible.append(index)

    return eligible


def _sort_candidates(
    state: State,
    indices: list[int],
    label: str,
    devices: dict[int, GPUObservation],
    pool: Pool,
) -> list[int]:
    recent = sorted(state.history, key=lambda item: item.end, reverse=True)[:100]
    affinity: dict[int, float] = {}
    for record in recent:
        if record.label == label:
            affinity.setdefault(record.gpu, record.end)

    def _key(index: int) -> tuple[int, bool, float, int]:
        dev = devices.get(index)
        # Prefer caller's own pinned GPUs before overflowing onto floating GPUs.
        is_pinned = 0 if (dev is not None and dev.identity in pool.pins) else 1
        return (
            is_pinned,
            index not in affinity,
            -affinity.get(index, 0)
            if index in affinity
            else state.last_released.get(index, 0),
            index,
        )

    return sorted(indices, key=_key)


def _write_grant(
    state: State,
    waiter: Waiter,
    indices: list[int],
    grant: str,
    now: float,
    devices: dict[int, GPUObservation],
    *,
    partial: bool,
    signals: PoolSignals,
) -> None:
    request = waiter.request
    for gpu in indices:
        previous = state.leases.get(gpu)
        identity = (
            previous.device if previous and previous.device else devices[gpu].identity
        )
        signals.invalidate(_pool(state).provider, identity)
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
            identity,
            False,
            role=request.role,
            priority=request.priority,
            clean_vram=request.clean_vram,
            idle_profile=request.idle_profile,
        )
        if not partial and identity:
            current = state.device_states.get(identity)
            if current is None or current.status != "FENCED":
                state.device_states[identity] = DeviceStateRecord(
                    uuid=identity, status="LEASED", updated_at=now
                )
            if request.clean_vram and gpu in state.signals:
                obs = state.signals[gpu]
                state.signals[gpu] = replace(
                    obs, actual_bytes=0, ready=False, observed_at=now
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
    signals: PoolSignals,
) -> Outcome:
    grant = uuid4().hex
    sorted_indices = sorted(indices)
    _write_grant(
        state,
        waiter,
        sorted_indices,
        grant,
        now,
        devices,
        partial=False,
        signals=signals,
    )
    state.queue.pop(waiter.request_id, None)
    uuids = tuple(state.leases[index].device for index in sorted_indices)
    outcome = Outcome(
        waiter.owner, "granted", tuple(sorted_indices), grant, now, uuids=uuids
    )
    state.outcomes[waiter.request_id] = outcome
    return outcome


def _reply(outcome: Outcome) -> dict[str, Any]:
    return {
        "state": outcome.state,
        "ids": list(outcome.ids),
        "uuids": list(outcome.uuids),
        "grant": outcome.grant,
    }


def _host_processes(owner: Peer) -> dict[int, int]:
    """Collect a verified host process tree with start-time identities."""
    root_pid = owner.pid
    children: dict[int, list[int]] = {}
    starts: dict[int, int] = {}
    proc_root = Path("/proc")
    try:
        entries = list(proc_root.iterdir())
    except OSError:
        return {}
    for entry in entries:
        if not entry.name.isdecimal():
            continue
        pid = int(entry.name)
        try:
            stat_text = entry.joinpath("stat").read_text(
                encoding="utf-8", errors="replace"
            )
            fields = stat_text.rpartition(") ")[2].split()
            if fields[0] in {"Z", "X", "x"}:
                continue
            ppid, started = int(fields[1]), int(fields[19])
        except (OSError, ValueError, IndexError):
            continue
        children.setdefault(ppid, []).append(pid)
        starts[pid] = started
    if starts.get(root_pid) != owner.start:
        return {}
    owned = {root_pid}
    stack = [root_pid]
    while stack:
        current = stack.pop()
        for child in children.get(current, ()):
            if child not in owned:
                owned.add(child)
                stack.append(child)
    return {pid: starts[pid] for pid in owned}


def _same_pid_namespace(pid: int) -> bool:
    try:
        if os.readlink(f"/proc/{pid}/ns/pid") != os.readlink("/proc/self/ns/pid"):
            return False
        status = Path(f"/proc/{pid}/status").read_text()
        ns_line = next(
            line for line in status.splitlines() if line.startswith("NSpid:")
        )
        return [int(value) for value in ns_line.split()[1:]] == [pid]
    except (OSError, StopIteration, ValueError):
        return False


def _same_process(pid: int, started: int) -> bool:
    try:
        return proc_start(pid) == started
    except OSError:
        return False


def _status(
    state: State,
    devices: dict[int, GPUObservation],
    threshold: int,
    now: float,
    error: str,
    signals: PoolSignals,
) -> list[dict[str, Any]]:
    pool = _pool(state)
    results: list[dict[str, Any]] = []

    eligible_items: list[tuple[int | None, GPUObservation | None, str | None]] = []
    seen_indices: set[int] = set()
    seen_uuids: set[str] = set()
    for index, observed_dev in sorted(devices.items()):
        if pool.is_member(index, observed_dev.identity):
            eligible_items.append((index, observed_dev, observed_dev.identity))
            seen_indices.add(index)
            seen_uuids.add(observed_dev.identity)
    if pool.eligible_uuids is not None:
        for member_uuid in pool.eligible_uuids:
            if member_uuid not in pool.excluded_uuids and member_uuid not in seen_uuids:
                eligible_items.append((None, None, member_uuid))
    elif not pool.eligible_all:
        for index in range(pool.count):
            if index not in seen_indices:
                obs = state.signals.get(index)
                lease = state.leases.get(index)
                fallback_uuid = (
                    obs.uuid
                    if obs and obs.uuid
                    else lease.device
                    if lease and lease.device
                    else None
                )
                if fallback_uuid and fallback_uuid in pool.excluded_uuids:
                    continue
                eligible_items.append((index, None, fallback_uuid))
    eligible_items.sort(key=lambda item: (item[0] is None, item[0] or 0, item[2] or ""))

    for member_index, device, identity in eligible_items:
        lease = state.leases.get(member_index) if member_index is not None else None
        if lease is None and identity:
            lease = next(
                (item for item in state.leases.values() if item.device == identity),
                None,
            )
        rec = state.device_states.get(identity) if identity else None
        pin = pool.pins.get(identity) if identity else None

        if rec is not None and rec.status == "FENCED":
            fenced_result: dict[str, Any] = {
                "gpu_id": member_index,
                "status": "FENCED",
                "device_state": "FENCED",
                "fence_reason": rec.fence_reason,
                "fence_owners": sorted(rec.fences),
            }
            if identity:
                fenced_result["uuid"] = identity
            if rec.fenced_at is not None:
                fenced_result["fenced_at"] = _timestamp(rec.fenced_at)
            if rec.fenced_by:
                fenced_result["fenced_by"] = rec.fenced_by
            if pin is not None:
                fenced_result["pin"] = {"role": pin.role, "owner": pin.owner}
            if device is not None:
                fenced_result.update(
                    provider=device.provider,
                    gpu_model=device.model,
                    utilization=device.utilization,
                    memory_used_mib=device.memory,
                    signal_mib=device.signal_mib,
                )
            results.append(fenced_result)
            continue

        if (
            pool.desired_state == "active"
            and lease is None
            and rec is not None
            and rec.status == "EXTERNAL_BUSY"
        ):
            ext_count = len(device.processes) if device is not None else 0
            ext_processes = "process" if ext_count == 1 else "processes"
            ext_result: dict[str, Any] = {
                "gpu_id": member_index,
                "status": "UNRESERVED",
                "device_state": "EXTERNAL_BUSY",
                "unreserved_users": (
                    sorted({process.user for process in device.processes})
                    if device is not None and device.processes
                    else None
                ),
                "process_info": (
                    f"{device.memory}MB used by {ext_count} {ext_processes}"
                    if device is not None
                    else "quarantined after external contention"
                ),
            }
            if identity:
                ext_result["uuid"] = identity
            if pin is not None:
                ext_result["pin"] = {"role": pin.role, "owner": pin.owner}
            if device is not None:
                ext_result.update(
                    provider=device.provider,
                    gpu_model=device.model,
                    utilization=device.utilization,
                    memory_used_mib=device.memory,
                    signal_mib=device.signal_mib,
                )
                ext_model = detected_model(device.processes)
                if ext_model:
                    ext_result["model_info"] = ext_model
            if rec.external_busy_until is not None:
                ext_result["external_busy_until"] = _timestamp(rec.external_busy_until)
            results.append(ext_result)
            continue

        blocked = (
            (
                signals.member_error(state, member_index, device)
                if member_index is not None
                else "Missing GPU telemetry"
            )
            if lease is None
            else None
        )
        if blocked or (device is None and (lease is None or not pool.signal_bytes)):
            err_entry: dict[str, Any] = {
                "gpu_id": member_index,
                "status": "ERROR",
                "error": blocked
                or error
                or f"No current telemetry for GPU {member_index}",
            }
            if identity:
                err_entry["uuid"] = identity
            if rec is not None:
                err_entry["device_state"] = rec.status
            if pin is not None:
                err_entry["pin"] = {"role": pin.role, "owner": pin.owner}
            results.append(err_entry)
            continue

        result: dict[str, Any] = {"gpu_id": member_index}
        if identity:
            result["uuid"] = identity
        if pin is not None:
            result["pin"] = {"role": pin.role, "owner": pin.owner}
        if device is not None:
            result.update(
                provider=device.provider,
                gpu_model=device.model,
                utilization=device.utilization,
                memory_used_mib=device.memory,
                signal_mib=device.signal_mib,
            )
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
                device_state="LEASED",
                user=user,
                reservation_type=lease.kind,
                role=lease.role,
                priority=lease.priority,
                clean_vram=lease.clean_vram,
                duration=max(now - lease.started, 0),
                started=lease.started,
                validation_info=f"[validated: {validation}]",
                note=lease.note,
            )
            if lease.kind == "run":
                result["last_heartbeat"] = lease.heartbeat
            if lease.expires is not None:
                result["expiry_time"] = lease.expires
        elif (rec is not None and rec.status == "EXTERNAL_BUSY") or (
            device is not None and device.is_busy(threshold)
        ):
            result.update(
                status="UNRESERVED",
                device_state="EXTERNAL_BUSY",
                unreserved_users=sorted({process.user for process in device.processes})
                if device is not None and device.processes
                else None,
                process_info=(
                    f"{device.memory}MB used by {count} {processes}"
                    if device is not None
                    else "quarantined after external contention"
                ),
            )
            if rec is not None and rec.external_busy_until is not None:
                result["external_busy_until"] = _timestamp(rec.external_busy_until)
        else:
            assert device is not None
            own_bytes = signals.actual_bytes(pool.provider, device.identity)
            op_state = "STANDBY" if own_bytes > 0 and pool.signal_bytes > 0 else "IDLE"
            result.update(
                status="AVAILABLE",
                device_state=op_state,
                validation_info=f"[validated: {device.memory}MB used]",
            )
            if member_index in state.last_released:
                result["last_released"] = state.last_released[member_index]
        model = detected_model(device.processes) if device is not None else None
        if model:
            result["model_info"] = model
        results.append(result)
    return results


def _queue(state: State) -> dict[str, Any]:
    entries: list[dict[str, Any]] = []
    requested = allocated = 0
    for waiter in sorted(state.queue.values(), key=_queue_sort_key):
        request = waiter.request
        held = _partials(state, waiter.request_id)
        entry: dict[str, Any] = {
            "id": waiter.request_id,
            "user": request.label,
            "actual_user": waiter.owner.user,
            "role": request.role,
            "priority": request.priority,
            "clean_vram": request.clean_vram,
            "idle_profile": request.idle_profile,
            "requested_count": request.count,
            "allocated_gpus": held,
            "reservation_type": request.kind,
            "enqueue_time": _timestamp(waiter.enqueued),
            "last_heartbeat": _timestamp(waiter.heartbeat),
        }
        if request.ids:
            entry["requested_ids"] = list(request.ids)
        if request.uuids:
            entry["requested_uuids"] = list(request.uuids)
        if request.exclude_uuids:
            entry["exclude_uuids"] = list(request.exclude_uuids)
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
        self._probe = probe
        self.signals = (
            signals
            if signals is not None
            else PoolSignals(
                store,
                probe,
                clock=clock,
                memory_threshold=memory_threshold,
            )
        )
        self._alive = alive
        self._process_lock = Lock()
        self._owned_processes: dict[str, dict[int, int]] = {}

    def _read_devices(
        self, pool: Pool, *, fresh: bool = False
    ) -> tuple[dict[int, GPUObservation], str]:
        return self.signals.read_devices(pool, fresh=fresh)

    def _admin_device(self, snapshot: State, raw_gpu: Any) -> tuple[str, int | None]:
        pool = _pool(snapshot)
        known = set(snapshot.device_states) | set(pool.eligible_uuids or ())
        known.update(row.uuid for row in snapshot.signals.values() if row.uuid)
        known.update(lease.device for lease in snapshot.leases.values() if lease.device)
        indices = {
            row.uuid: index for index, row in snapshot.signals.items() if row.uuid
        }
        indices.update(
            {
                lease.device: lease.gpu
                for lease in snapshot.leases.values()
                if lease.device
            }
        )
        if isinstance(raw_gpu, str) and raw_gpu.strip() in known:
            uuid = raw_gpu.strip()
            return uuid, indices.get(uuid)
        if type(raw_gpu) is int or (isinstance(raw_gpu, str) and raw_gpu.isdecimal()):
            index = int(raw_gpu)
            indexed_uuid = next(
                (uuid for uuid, pos in indices.items() if pos == index), None
            )
            if indexed_uuid is not None:
                return indexed_uuid, index
        devices, _ = self._read_devices(pool)
        return _resolve_ref(raw_gpu, devices, known_uuids=known)

    def _probe_raw(self, provider: str, count: int) -> dict[int, GPUObservation]:
        return self._probe(provider, count)

    def _needs_clean_handoff(
        self,
        pool: Pool,
        indices: list[int],
        devices: dict[int, GPUObservation],
        idle_profile: str,
    ) -> bool:
        for index in indices:
            dev = devices.get(index)
            if dev is None:
                return True
            if self.signals.actual_bytes(pool.provider, dev.identity) > 0:
                return True
            if dev.processes or dev.memory > STRICT_IDLE_MEMORY_MIB:
                return True
            if idle_profile == "strict" and dev.utilization != 0:
                return True
        return False

    def _request(
        self,
        params: dict[str, Any],
        peer: Peer,
        pool: Pool,
        *,
        socket_scope: SocketScope = "admin",
        devices: dict[int, GPUObservation] | None = None,
    ) -> Request:
        ids = _ids(params.get("ids", []))
        raw_uuids = params.get("uuids", [])
        if raw_uuids and ids:
            raise ReservationError("Specify either GPU IDs or GPU UUIDs, not both")
        uuids: tuple[str, ...] = ()
        if raw_uuids:
            uuids = _resolve_ref_list(
                raw_uuids,
                devices or {},
                "uuids",
                allow_unobserved_uuid=devices is None,
            )
        explicit_len = len(uuids) or len(ids)
        count = _natural(
            params.get("count", 1),
            "GPU count",
            minimum=1 if not explicit_len else 0,
        )
        if explicit_len and count not in (0, 1, explicit_len):
            raise ReservationError(
                f"conflicting gpu count ({count}) and gpu ids (count: {explicit_len})"
            )
        requested_size = explicit_len or count
        eligible_uuids: tuple[str, ...] | None = None
        if "eligible_uuids" in params:
            raw_eligible = params["eligible_uuids"]
            if explicit_len:
                raise ReservationError("eligible_uuids requires count-based selection")
            if (
                not isinstance(raw_eligible, (list, tuple))
                or not raw_eligible
                or any(
                    not isinstance(item, str)
                    or not item.strip()
                    or item.strip().isdecimal()
                    for item in raw_eligible
                )
            ):
                raise ReservationError(
                    "eligible_uuids must be a non-empty list of GPU UUIDs"
                )
            eligible_uuids = _resolve_ref_list(
                raw_eligible,
                devices or {},
                "eligible_uuids",
                allow_unobserved_uuid=True,
            )
            if count > len(eligible_uuids):
                raise ReservationError("GPU count exceeds the eligible_uuids allowlist")
        legacy_indexed = (
            pool.eligible_uuids is None
            and not pool.eligible_all
            and not pool.excluded_uuids
        )
        if legacy_indexed and (
            any(gpu >= pool.count for gpu in ids)
            or (not explicit_len and count > pool.count)
        ):
            raise ReservationError(f"GPU selection exceeds pool size {pool.count}")
        if pool.max_gpus is not None and requested_size > pool.max_gpus:
            raise ReservationError(
                f"GPU selection exceeds pool max_gpus limit ({pool.max_gpus})"
            )

        kind = params.get("kind", "manual")
        if kind not in ("manual", "run"):
            raise ReservationError("Unknown reservation type")
        duration = (
            _seconds(params.get("duration", 1800), "Duration")
            if kind == "manual"
            else 0
        )

        role = params.get("role", "agent")
        if not isinstance(role, str) or role not in ALL_ROLES:
            raise ReservationError(f"Unknown request role {role!r}")
        if socket_scope == "client" and role not in CLIENT_ROLES:
            raise ReservationError(f"Client socket is not authorized for role {role!r}")

        raw_priority = params.get("priority")
        if raw_priority is None:
            priority = ROLE_PRIORITIES[role]
        else:
            if type(raw_priority) is not int:
                raise ReservationError("Priority must be an integer")
            priority = raw_priority
        if socket_scope == "client" and priority > MAX_CLIENT_PRIORITY:
            raise ReservationError(
                f"Client socket priority {priority} exceeds maximum {MAX_CLIENT_PRIORITY}"
            )

        idle_profile = params.get("idle_profile", "normal")
        if not isinstance(idle_profile, str) or idle_profile not in IDLE_PROFILES:
            raise ReservationError(f"Unknown idle profile {idle_profile!r}")
        typed_profile: IdleProfile = "strict" if idle_profile == "strict" else "normal"

        raw_exclude = params.get("exclude_uuids", [])
        exclude_uuids: tuple[str, ...] = ()
        if raw_exclude:
            exclude_uuids = _resolve_ref_list(
                raw_exclude,
                devices or {},
                "exclude_uuids",
                allow_unobserved_uuid=True,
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
            role=role,
            priority=priority,
            clean_vram=bool(params.get("clean_vram", False)),
            idle_profile=typed_profile,
            exclude_uuids=exclude_uuids,
            uuids=uuids,
            eligible_uuids=eligible_uuids,
        )

    def _validate_target_policy(
        self,
        pool: Pool,
        request: Request,
        peer: Peer,
        devices: dict[int, GPUObservation],
    ) -> None:
        """Reject explicit target requests that violate membership or pin policy."""
        by_uuid = {dev.identity: (idx, dev) for idx, dev in devices.items()}
        explicit_devices: list[GPUObservation] = []
        if request.uuids:
            for uuid in request.uuids:
                pair = by_uuid.get(uuid)
                if pair is None:
                    raise ReservationError(f"Missing GPU telemetry for device {uuid}")
                idx, dev = pair
                if not pool.is_member(idx, dev.identity):
                    raise ReservationError(
                        f"GPU {dev.identity} is excluded or not eligible in the pool"
                    )
                explicit_devices.append(dev)
        elif request.ids:
            for idx in request.ids:
                maybe_dev = devices.get(idx)
                if maybe_dev is None:
                    raise ReservationError(
                        f"Missing GPU telemetry for requested device {idx}"
                    )
                if not pool.is_member(idx, maybe_dev.identity):
                    raise ReservationError(
                        f"GPU {idx} ({maybe_dev.identity}) is excluded or not eligible in the pool"
                    )
                explicit_devices.append(maybe_dev)

        for dev in explicit_devices:
            if dev.identity in request.exclude_uuids:
                raise ReservationError(
                    f"Requested GPU {dev.identity} is excluded by exclude_uuids"
                )
            pin = pool.pins.get(dev.identity)
            if pin is not None and not pin.matches(
                role=request.role, owner_user=peer.user, label=request.label
            ):
                raise ReservationError(
                    f"GPU {dev.identity} is pinned and unavailable to role={request.role!r} label={request.label!r}"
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
        if state.pool is not None and devices:
            pool = state.pool
            reconcile_external_busy_state(
                state,
                devices,
                now,
                owned_bytes=lambda u: self.signals.actual_bytes(pool.provider, u),
            )
        state.outcomes = {
            key: value
            for key, value in state.outcomes.items()
            if value.at >= now - HISTORY_RETENTION
        }

    def _advance(
        self,
        state: State,
        devices: dict[int, GPUObservation],
        now: float,
        *,
        failed_clean: dict[str, set[str]] | None = None,
    ) -> tuple[str, list[str], str] | None:
        """Advance head-of-line waiters; return pending clean_vram handoff if needed."""
        pool = _pool(state)
        head = _head(state).request_id if state.queue else None
        for lease in list(state.leases.values()):
            if not lease.partial:
                continue
            waiter = state.queue.get(lease.request_id)
            device = devices.get(lease.gpu)
            if (
                waiter is None
                or waiter.request_id != head
                or device is None
                or device.identity != lease.device
                or not _matches_candidate(pool, waiter.request, waiter.owner, device)
                or not _is_device_idle(device, waiter.request)
                or self.signals.member_error(state, lease.gpu, device) is not None
            ):
                _end(state, lease, now)
        while state.queue and pool.desired_state == "active":
            waiter = _head(state)
            skip_clean_uuids = frozenset(
                (failed_clean or {}).get(waiter.request_id, ())
            )
            if self._alive(waiter.owner) is not True:
                return None
            held = _partials(state, waiter.request_id)
            # Recheck even partial cards before issuing the full workload grant.
            invalid = [
                index
                for index in held
                if (
                    index not in devices
                    or devices[index].identity in skip_clean_uuids
                    or self.signals.member_error(state, index, devices[index])
                    is not None
                    or devices[index].identity != state.leases[index].device
                    or not _matches_candidate(
                        pool, waiter.request, waiter.owner, devices[index]
                    )
                    or (
                        (rec := state.device_states.get(devices[index].identity))
                        is not None
                        and rec.status in {"FENCED", "EXTERNAL_BUSY"}
                    )
                    or not _is_device_idle(devices[index], waiter.request)
                )
            ]
            for index in invalid:
                _end(state, state.leases[index], now)
            held = _partials(state, waiter.request_id)
            needed = waiter.request.size - len(held)
            cap = _cap_remaining(state, pool, waiter.request_id)
            limit = needed if cap is None else min(needed, cap)
            candidates = _available(
                state,
                waiter.request,
                waiter.owner,
                devices,
                self.signals,
                waiter_request_id=waiter.request_id,
                extra_exclude_uuids=skip_clean_uuids,
            )
            if not waiter.request.ids and not waiter.request.uuids:
                candidates = _sort_candidates(
                    state, candidates, waiter.request.label, devices, pool
                )
            else:
                candidates = sorted(candidates)
            selected = candidates[:limit]
            if len(selected) == needed:
                combined = sorted(held + selected)
                if waiter.request.clean_vram and self._needs_clean_handoff(
                    pool, combined, devices, waiter.request.idle_profile
                ):
                    return (
                        waiter.request_id,
                        [devices[idx].identity for idx in combined],
                        waiter.request.idle_profile,
                    )
                _grant(state, waiter, combined, now, devices, self.signals)
                continue
            if selected:
                _write_grant(
                    state,
                    waiter,
                    selected,
                    waiter.request_id,
                    now,
                    devices,
                    partial=True,
                    signals=self.signals,
                )
            return None
        return None

    def tick(self) -> None:
        """Reconcile persistent state and advance the currently eligible waiters."""
        snapshot = self.store.snapshot()
        has_external_busy = any(
            rec.status == "EXTERNAL_BUSY" for rec in snapshot.device_states.values()
        )
        if snapshot.pool is None or not (
            snapshot.leases
            or snapshot.queue
            or not snapshot.pool.generation
            or has_external_busy
        ):
            return
        pool = snapshot.pool
        devices: dict[int, GPUObservation] = {}
        if (
            snapshot.queue
            or has_external_busy
            or any(
                lease.kind == "run"
                and (lease.released or self._clock() >= lease.heartbeat + RUN_GRACE)
                for lease in snapshot.leases.values()
            )
        ):
            devices, _ = self._read_devices(pool)
        pending_clean: tuple[str, list[str], str] | None = None
        with self.store.transaction() as state:
            if state.pool == pool:
                now = self._clock()
                self._expire(state, devices, now)
                pending_clean = self._advance(state, devices, now)
        if pending_clean is not None:
            _, uuids, idle_profile = pending_clean
            with self.signals.clean_vram_handoff(
                pool, uuids, idle_profile=idle_profile
            ) as (verified, fresh_devices, _):
                if verified:
                    with self.store.transaction() as state:
                        if state.pool == pool:
                            now = self._clock()
                            self._expire(state, fresh_devices, now)
                            self._advance(state, fresh_devices, now)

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
            state.device_states.clear()
            state.pool = replacement
        self.signals.notify()
        return {"gpus": count, "provider": provider}

    def _parse_pool_policy(
        self,
        params: dict[str, Any],
        *,
        provider: str,
        base: Pool | None,
    ) -> dict[str, Any]:
        """Validate and resolve UUID-first pool policy fields from RPC params."""
        has_eligible = "eligible_gpus" in params or "eligible_uuids" in params
        raw_eligible = params.get("eligible_gpus", params.get("eligible_uuids"))
        has_excluded = "excluded_gpus" in params or "excluded_uuids" in params
        raw_excluded = params.get("excluded_gpus", params.get("excluded_uuids"))
        has_max = "max_gpus" in params
        raw_max = params.get("max_gpus")
        has_standby = "standby_gpus" in params
        raw_standby = params.get("standby_gpus")
        has_pins = "pins" in params and params["pins"] is not None
        raw_pins = params.get("pins")

        explicit_gpus = params.get("gpus")
        count = (
            _natural(explicit_gpus, "GPU count", minimum=1)
            if explicit_gpus is not None
            else base.count
            if base is not None
            else None
        )

        need_probe = False
        if base is None:
            if has_eligible or has_excluded or has_pins:
                need_probe = True
        elif has_eligible or has_excluded or has_pins:
            need_probe = True

        devices: dict[int, GPUObservation] = {}
        if need_probe:
            probe_count = count or 0
            if provider == "fake" and probe_count == 0:
                ref_items: list[Any] = []
                if isinstance(raw_eligible, (list, tuple)):
                    ref_items.extend(raw_eligible)
                if isinstance(raw_excluded, (list, tuple)):
                    ref_items.extend(raw_excluded)
                if isinstance(raw_pins, dict):
                    ref_items.extend(raw_pins.keys())
                hint = _max_index_hint(ref_items)
                if hint is not None:
                    probe_count = hint + 1
                elif isinstance(raw_eligible, (list, tuple)) and raw_eligible:
                    probe_count = len(raw_eligible)
                else:
                    raise ReservationError(
                        "GPU count (--gpus) is required for fake provider pools"
                    )
            devices = self._probe_raw(provider, probe_count)
            if count is None:
                if devices:
                    count = len(devices)
                elif isinstance(raw_eligible, (list, tuple)) and raw_eligible:
                    count = len(raw_eligible)
                else:
                    raise ReservationError("No host GPUs detected for pool creation")

        if count is None:
            raise ReservationError("GPU count must be an integer of at least 1")

        updates: dict[str, Any] = {}
        if base is None:
            updates["count"] = count

        if has_eligible:
            if raw_eligible is None:
                updates["eligible_uuids"] = None
                updates["eligible_all"] = False
            elif (
                isinstance(raw_eligible, str) and raw_eligible.strip().lower() == "all"
            ):
                updates["eligible_uuids"] = None
                updates["eligible_all"] = True
            else:
                resolved_eligible = _resolve_ref_list(
                    raw_eligible,
                    devices,
                    "eligible_gpus",
                    allow_unobserved_uuid=True,
                )
                if not resolved_eligible:
                    raise ReservationError("eligible_gpus must not be empty")
                updates["eligible_uuids"] = resolved_eligible
                updates["eligible_all"] = False
                if base is None:
                    updates["count"] = max(count, len(resolved_eligible))

        if has_excluded:
            if raw_excluded is None:
                updates["excluded_uuids"] = ()
            else:
                updates["excluded_uuids"] = _resolve_ref_list(
                    raw_excluded,
                    devices,
                    "excluded_gpus",
                    allow_unobserved_uuid=True,
                )

        if has_max:
            updates["max_gpus"] = (
                None if raw_max is None else _natural(raw_max, "max_gpus", minimum=1)
            )

        if has_standby:
            updates["standby_gpus"] = (
                None
                if raw_standby is None
                else _natural(raw_standby, "standby_gpus", minimum=0)
            )

        if has_pins:
            if not isinstance(raw_pins, dict):
                raise ReservationError("pins must be a mapping")
            resolved_pins: dict[str, DevicePin] = {}
            for ref, spec in raw_pins.items():
                uuid, _ = _resolve_ref(ref, devices, allow_unobserved_uuid=True)
                if isinstance(spec, DevicePin):
                    resolved_pins[uuid] = spec
                elif isinstance(spec, dict):
                    try:
                        resolved_pins[uuid] = DevicePin(
                            role=spec.get("role"), owner=spec.get("owner")
                        )
                    except ValueError as exc:
                        raise ReservationError(str(exc)) from exc
                else:
                    raise ReservationError("Pin specification must be a mapping")
            updates["pins"] = resolved_pins

        return updates

    def _pool_operation(self, method: str, params: dict[str, Any]) -> PoolStatus:
        if method == "pool_status":
            return self.signals.status(self.store.snapshot())
        replacement = None
        if method == "pool_create":
            provider = choose_provider(params.get("provider"))
            signal_bytes = _natural(params.get("signal_bytes", 0), "Signal bytes")
            policy = self._parse_pool_policy(params, provider=provider, base=None)
            try:
                replacement = Pool(
                    policy["count"],
                    provider,
                    generation=uuid4().hex,
                    desired_state="stopped",
                    signal_bytes=signal_bytes,
                    eligible_uuids=policy.get("eligible_uuids"),
                    excluded_uuids=policy.get("excluded_uuids", ()),
                    max_gpus=policy.get("max_gpus"),
                    standby_gpus=policy.get("standby_gpus"),
                    pins=policy.get("pins", {}),
                    eligible_all=policy.get("eligible_all", False),
                )
            except (ValueError, TypeError) as exc:
                raise ReservationError(str(exc)) from exc
        elif method == "pool_set":
            snapshot_pool = _pool(self.store.snapshot())
            set_updates = self._parse_pool_policy(
                params, provider=snapshot_pool.provider, base=snapshot_pool
            )
            if "signal_bytes" in params and params["signal_bytes"] is not None:
                set_updates["signal_bytes"] = _natural(
                    params["signal_bytes"], "Signal bytes"
                )
            if not set_updates:
                raise ReservationError("No pool setting provided")
        elif method in {"pool_pin", "pool_unpin"}:
            snapshot = self.store.snapshot()
            snapshot_pool = _pool(snapshot)
            raw_gpu = params.get("gpu", params.get("gpu_uuid", params.get("gpu_id")))
            if raw_gpu is None:
                raise ReservationError("GPU identifier is required")
            devices, _ = self._read_devices(snapshot_pool)
            known_uuids = (
                set(snapshot_pool.pins.keys())
                | set(snapshot.device_states.keys())
                | {obs.uuid for obs in snapshot.signals.values() if obs.uuid}
            )
            target_uuid, target_idx = _resolve_ref(
                raw_gpu,
                devices,
                known_uuids=known_uuids,
                allow_unobserved_uuid=method == "pool_unpin",
            )
            if method == "pool_pin":
                if target_idx is not None and not snapshot_pool.is_member(
                    target_idx, target_uuid
                ):
                    raise ReservationError(
                        f"GPU {target_uuid} is excluded or not eligible in the pool"
                    )
                if target_uuid in snapshot_pool.excluded_uuids:
                    raise ReservationError(
                        f"GPU {target_uuid} is excluded from the pool"
                    )
                try:
                    pin = DevicePin(
                        role=params.get("role"),
                        owner=params.get("owner"),
                    )
                except ValueError as exc:
                    raise ReservationError(str(exc)) from exc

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
                    try:
                        candidate = replace(pool, **set_updates)
                    except ValueError as exc:
                        raise ReservationError(str(exc)) from exc
                    if candidate != pool:
                        state.pool = replace(candidate, revision=pool.revision + 1)
                elif method == "pool_pin":
                    if draining:
                        raise ReservationError("GPU pool is still draining")
                    updated_pins = dict(pool.pins)
                    updated_pins[target_uuid] = pin
                    if updated_pins != pool.pins:
                        state.pool = replace(
                            pool, pins=updated_pins, revision=pool.revision + 1
                        )
                elif method == "pool_unpin":
                    if draining:
                        raise ReservationError("GPU pool is still draining")
                    if target_uuid in pool.pins:
                        updated_pins = dict(pool.pins)
                        del updated_pins[target_uuid]
                        state.pool = replace(
                            pool, pins=updated_pins, revision=pool.revision + 1
                        )
                elif method == "pool_delete":
                    if pool.desired_state != "stopped" or draining or state.queue:
                        raise ReservationError(
                            "Stop the GPU pool and let its reservations settle before deleting it"
                        )
                    state.pool = None
                    state.signals.clear()
                    state.last_released.clear()
                    state.device_states.clear()
                else:
                    raise ReservationError(f"Unknown pool operation {method!r}")
        self.signals.notify()
        return self.signals.status(self.store.snapshot())

    def _waiting_result(self, state: State, waiter: Waiter) -> dict[str, Any]:
        if outcome := state.outcomes.get(waiter.request_id):
            return _reply(outcome)
        ordered = sorted(state.queue.values(), key=_queue_sort_key)
        partials = _partials(state, waiter.request_id)
        return {
            "state": "waiting",
            "ids": partials,
            "uuids": [
                state.leases[idx].device for idx in partials if idx in state.leases
            ],
            "grant": "",
            "position": ordered.index(waiter) + 1,
        }

    def _claim(
        self,
        params: dict[str, Any],
        peer: Peer,
        *,
        socket_scope: SocketScope = "admin",
    ) -> dict[str, Any]:
        pool = _pool(self.store.snapshot())
        request_id = params.get("request_id")
        if not isinstance(request_id, str) or not request_id or len(request_id) > 128:
            raise ReservationError("An allocation requires a request ID")
        if peer.start <= 0 or not peer.boot:
            raise ReservationError("The service cannot verify the requesting process")
        devices, error = self._read_devices(
            pool,
            fresh=params.get("idle_profile") == "strict"
            or bool(params.get("clean_vram")),
        )
        request = self._request(
            params,
            peer,
            pool,
            socket_scope=socket_scope,
            devices=devices if not error else None,
        )

        failed_clean: dict[str, set[str]] = {}
        for _attempt in range(max(4, len(devices) + 2)):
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
                        return _reply(
                            replace(
                                outcome, state="expired", ids=(), uuids=(), grant=""
                            )
                        )
                    if (
                        outcome.state == "granted"
                        and request.eligible_uuids is not None
                        and (
                            not outcome.uuids
                            or not set(outcome.uuids).issubset(request.eligible_uuids)
                        )
                    ):
                        raise ReservationError(
                            "Existing grant is outside eligible_uuids"
                        )
                    return _reply(outcome)
                if pool.desired_state != "active":
                    raise ReservationError("GPU pool is stopped or draining")
                waiter = state.queue.get(request_id)
                if waiter is not None:
                    if not _matches_process(waiter.owner, peer):
                        raise ReservationError(
                            "Queue entry is owned by another process"
                        )
                    if request.eligible_uuids is not None and set(
                        request.eligible_uuids
                    ) != set(waiter.request.eligible_uuids or ()):
                        raise ReservationError(
                            "Cannot change eligible_uuids for a queued request"
                        )
                    waiter = replace(waiter, heartbeat=now)
                else:
                    if error or not devices:
                        raise ReservationError(error or "No GPU telemetry available")
                    self._validate_target_policy(pool, request, peer, devices)
                    candidates = [
                        device
                        for device in devices.values()
                        if _matches_candidate(pool, request, peer, device)
                    ]
                    if request.ids:
                        candidates = [
                            device
                            for device in candidates
                            if device.index in request.ids
                        ]
                    elif request.uuids:
                        candidates = [
                            device
                            for device in candidates
                            if device.identity in request.uuids
                        ]
                    if len(candidates) < request.size:
                        raise ReservationError(
                            "Unsatisfiable GPU selection after exclusions and pins"
                        )
                    waiter = Waiter(request_id, peer, request, now, now)
                state.queue[request_id] = waiter
                pending = self._advance(state, devices, now, failed_clean=failed_clean)
                if outcome := state.outcomes.get(request_id):
                    return _reply(outcome)
                if pending is None:
                    if request.nonblock:
                        _finish_wait(state, waiter, "busy", now)
                        return _reply(state.outcomes[request_id])
                    return self._waiting_result(state, waiter)
            queued_id, uuids, profile = pending
            with self.signals.clean_vram_handoff(pool, uuids, idle_profile=profile) as (
                verified,
                fresh,
                _,
            ):
                if verified:
                    with self.store.transaction() as state:
                        if state.pool != pool or pool.desired_state != "active":
                            raise ReservationError(
                                "GPU pool is stopping or changed during handoff"
                            )
                        self._expire(state, fresh, self._clock())
                        self._advance(
                            state, fresh, self._clock(), failed_clean=failed_clean
                        )
                        if outcome := state.outcomes.get(request_id):
                            return _reply(outcome)
                else:
                    dirty = {
                        uuid
                        for uuid in uuids
                        if not any(
                            device.identity == uuid
                            and not self._needs_clean_handoff(
                                pool, [index], fresh, profile
                            )
                            for index, device in fresh.items()
                        )
                    }
                    failed_clean.setdefault(queued_id, set()).update(dirty or uuids)
                devices = fresh or devices
        with self.store.transaction() as state:
            if state.pool != pool or pool.desired_state != "active":
                raise ReservationError("GPU pool is stopping or changed during handoff")
            if outcome := state.outcomes.get(request_id):
                return _reply(outcome)
            waiter = state.queue[request_id]
            if request.nonblock:
                _finish_wait(state, waiter, "busy", self._clock())
                return _reply(state.outcomes[request_id])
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

    def _release(
        self,
        params: dict[str, Any],
        peer: Peer,
        *,
        socket_scope: SocketScope = "admin",
    ) -> dict[str, Any]:
        ids = _ids(params.get("ids", []))
        raw_uuids = params.get("uuids", [])
        target_uuids: set[str] = set()
        if raw_uuids:
            if not isinstance(raw_uuids, (list, tuple)) or any(
                not isinstance(item, str) or not item for item in raw_uuids
            ):
                raise ReservationError("GPU UUIDs must be a list of non-empty strings")
            target_uuids = set(raw_uuids)

        with self.store.transaction() as state:
            _pool(state)
            now = self._clock()
            matched_leases: list[Lease] = []
            for lease in list(state.leases.values()):
                if lease.released or lease.partial:
                    continue
                owns = peer.uid == lease.owner.uid or (
                    lease.owner.uid < 0 and lease.owner.user == peer.user
                )
                if target_uuids:
                    selected = lease.device in target_uuids
                elif ids:
                    selected = lease.gpu in ids
                else:
                    selected = lease.kind == "manual"
                if not selected:
                    continue
                if socket_scope == "client" and lease.role == "judge":
                    if ids or target_uuids or owns:
                        raise ReservationError(
                            "Client socket is not authorized to release a judge lease"
                        )
                    continue
                if owns:
                    matched_leases.append(lease)

            released: list[int] = []
            for lease in matched_leases:
                if lease.kind == "run":
                    _record_usage(state, lease, now)
                    state.leases[lease.gpu] = replace(lease, released=True)
                else:
                    _end(state, lease, now)
                released.append(lease.gpu)
        if released:
            self.signals.notify()
        return {"ids": sorted(released)}

    def _supervise(
        self,
        method: str,
        params: dict[str, Any],
        peer: Peer,
        *,
        socket_scope: SocketScope = "admin",
    ) -> dict[str, Any]:
        grant = params.get("grant")
        if not isinstance(grant, str) or not grant:
            raise ReservationError("A run update requires a grant")
        quality: RunQuality = "good"
        contention_events: tuple[ContentionEvent, ...] = ()
        peak_mem = peak_util = max_pids = 0
        if method == "complete":
            raw_quality = params.get("quality", "good")
            if not isinstance(raw_quality, str) or raw_quality not in RUN_QUALITIES:
                raise ReservationError(f"Unknown run quality {raw_quality!r}")
            quality = "degraded" if raw_quality == "degraded" else "good"
            contention_events, peak_mem, peak_util, max_pids = _parse_contention(
                params.get("contention")
            )
        with self.store.transaction() as state:
            leases = [
                lease
                for lease in state.leases.values()
                if lease.grant == grant and lease.kind == "run" and not lease.partial
            ]
            now = self._clock()
            for lease in leases:
                if socket_scope == "client" and lease.role == "judge":
                    raise ReservationError(
                        "Client socket is not authorized to manage a judge lease"
                    )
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
                    if _matches_process(lease.owner, peer):
                        # Supervised child-process mode: the owning CLI process
                        # stays alive for post-run policies and explicitly ends
                        # its completed child's grant here.
                        _end(
                            state,
                            lease,
                            now,
                            quality=quality,
                            contention_events=contention_events,
                            peak_foreign_memory_mib=peak_mem,
                            peak_foreign_utilization=peak_util,
                            max_foreign_pids=max_pids,
                        )
                    else:
                        _record_usage(
                            state,
                            lease,
                            now,
                            quality=quality,
                            contention_events=contention_events,
                            peak_foreign_memory_mib=peak_mem,
                            peak_foreign_utilization=peak_util,
                            max_foreign_pids=max_pids,
                        )
                        state.leases[lease.gpu] = replace(lease, released=True)
                else:
                    state.leases[lease.gpu] = replace(
                        lease, heartbeat=now, attached=True
                    )
        if method in {"complete", "abort"}:
            self.signals.notify()
            self.tick()
        return {"active": bool(leases)}

    def _verify_grant(self, params: dict[str, Any]) -> dict[str, bool]:
        grant = params.get("grant")
        uuid = params.get("gpu_uuid")
        pid = params.get("pid")
        start = params.get("start_ticks")
        boot = params.get("boot_id")
        if (
            not isinstance(grant, str)
            or not grant
            or not isinstance(uuid, str)
            or not uuid
            or type(pid) is not int
            or pid <= 0
            or type(start) is not int
            or start <= 0
            or not isinstance(boot, str)
            or not boot
        ):
            return {"verified": False}
        state = self.store.snapshot()
        record = state.device_states.get(uuid)
        if state.pool is None or (
            record is not None and record.status in {"FENCED", "EXTERNAL_BUSY"}
        ):
            return {"verified": False}
        now = self._clock()
        return {
            "verified": any(
                lease.grant == grant
                and lease.device == uuid
                and lease.kind == "run"
                and lease.role == "judge"
                and lease.clean_vram
                and lease.idle_profile == "strict"
                and not lease.partial
                and not lease.released
                and (lease.expires is None or now < lease.expires)
                and (lease.owner.pid, lease.owner.start, lease.owner.boot)
                == (pid, start, boot)
                and self._alive(lease.owner) is True
                for lease in state.leases.values()
            )
        }

    def _fence(self, params: dict[str, Any], peer: Peer) -> dict[str, Any]:
        owner = _fence_owner(params)
        snapshot = self.store.snapshot()
        pool = _pool(snapshot)
        raw_gpu = params.get("gpu", params.get("gpu_uuid", params.get("gpu_id")))
        if raw_gpu is None:
            raise ReservationError("fence requires a GPU identifier")
        reason = str(params.get("reason") or "")
        uuid, index = self._admin_device(snapshot, raw_gpu)
        now = self._clock()
        with self.store.transaction() as state:
            if state.pool != pool:
                raise ReservationError("GPU pool changed while fencing device")
            current = state.device_states.get(uuid)
            fences = (
                dict(current.fences) if current and current.status == "FENCED" else {}
            )
            fences[owner] = DeviceFence(reason, now, peer.user)
            record = DeviceStateRecord(
                uuid=uuid,
                status="FENCED",
                updated_at=now,
                fences=fences,
            )
            state.device_states[uuid] = record
            for lease in list(state.leases.values()):
                if lease.partial and (lease.device == uuid or lease.gpu == index):
                    _end(state, lease, now)
            # A fence preserves any pre-existing grant. Report it while holding
            # the same transaction that bars new grants, so a repair can wait.
            lease_active = any(
                lease.device == uuid or (not lease.device and gpu == index)
                for gpu, lease in state.leases.items()
            )
            if index is not None and index in state.signals:
                state.signals[index] = replace(
                    state.signals[index],
                    ready=False,
                    observed_at=now,
                )
        # Commit the fence before releasing the signal so a failed driver
        # cleanup still leaves the GPU unavailable to other callers.
        self._release_signal(pool, uuid, index)
        return {
            "gpu_uuid": uuid,
            "gpu_id": index,
            "status": "FENCED",
            "reason": reason,
            "fenced_at": _timestamp(now),
            "fenced_by": peer.user,
            "owner": owner,
            "fence_owners": sorted(record.fences),
            "lease_active": lease_active,
        }

    def _release_signal(self, pool: Pool, uuid: str, index: int | None) -> None:
        error = None
        try:
            self.signals.release_device(pool, uuid)
        except SignalError as exc:
            error = str(exc)
        with self.store.transaction() as state:
            observation = state.signals.get(index) if index is not None else None
            if (
                index is not None
                and state.pool == pool
                and observation is not None
                and observation.uuid == uuid
            ):
                state.signals[index] = replace(
                    observation,
                    actual_bytes=self.signals.actual_bytes(pool.provider, uuid),
                    ready=False,
                    error=error,
                    observed_at=self._clock(),
                )
        self.signals.notify()

    def _unfence(self, params: dict[str, Any]) -> dict[str, Any]:
        owner = _fence_owner(params)
        snapshot = self.store.snapshot()
        pool = _pool(snapshot)
        raw_gpu = params.get("gpu", params.get("gpu_uuid", params.get("gpu_id")))
        if raw_gpu is None:
            raise ReservationError("unfence requires a GPU identifier")
        uuid, index = self._admin_device(snapshot, raw_gpu)
        now = self._clock()
        with self.store.transaction() as state:
            if state.pool != pool:
                raise ReservationError("GPU pool changed while unfencing device")
            current = state.device_states.get(uuid)
            if current and current.status == "FENCED" and owner in current.fences:
                remaining = dict(current.fences)
                del remaining[owner]
                if remaining:
                    current = replace(current, fences=remaining, updated_at=now)
                else:
                    has_lease = any(
                        lease.device == uuid for lease in state.leases.values()
                    )
                    current = DeviceStateRecord(
                        uuid=uuid,
                        status="LEASED" if has_lease else "IDLE",
                        updated_at=now,
                    )
                state.device_states[uuid] = current
        if current is None or current.status != "FENCED":
            self.signals.notify()
            self.tick()
        return {
            "gpu_uuid": uuid,
            "gpu_id": index,
            "status": current.status if current else "IDLE",
            "owner": owner,
            "fence_owners": sorted(current.fences) if current else [],
        }

    def _report_contention(
        self,
        params: dict[str, Any],
        peer: Peer,
        *,
        socket_scope: SocketScope = "admin",
    ) -> dict[str, Any]:
        snapshot = self.store.snapshot()
        pool = _pool(snapshot)
        raw_targets = params.get("uuids", params.get("gpus"))
        if raw_targets is None:
            single = params.get("gpu", params.get("gpu_uuid"))
            raw_targets = [single] if single is not None else []
        if not isinstance(raw_targets, (list, tuple)) or not raw_targets:
            raise ReservationError(
                "report_contention requires at least one GPU identifier"
            )
        cooldown_s = _seconds(
            params.get("cooldown_s", DEFAULT_COOLDOWN_SECONDS), "Cooldown"
        )
        if socket_scope == "client":
            cooldown_s = min(cooldown_s, MAX_CLIENT_COOLDOWN)
        devices, _ = self._read_devices(pool)
        known_uuids = (
            set(snapshot.device_states.keys())
            | {obs.uuid for obs in snapshot.signals.values() if obs.uuid}
            | {lease.device for lease in snapshot.leases.values() if lease.device}
            | set(pool.eligible_uuids or ())
        )
        resolved_targets = [
            _resolve_ref(item, devices, known_uuids=known_uuids) for item in raw_targets
        ]
        # Validate pool membership and client-scope judge protections upfront
        # before releasing any signals or mutating state.
        for uuid, index in resolved_targets:
            if (
                uuid in pool.excluded_uuids
                or (pool.eligible_uuids is not None and uuid not in pool.eligible_uuids)
                or (index is not None and not pool.is_member(index, uuid))
            ):
                raise ReservationError(
                    f"GPU {uuid} is excluded or not eligible in the pool"
                )
            if socket_scope == "client":
                pin = pool.pins.get(uuid)
                if pin is not None and pin.role == "judge":
                    raise ReservationError(
                        f"Client socket is not authorized to report contention on judge-pinned GPU {uuid}"
                    )
                for lease in snapshot.leases.values():
                    if (
                        (
                            lease.device == uuid
                            or (index is not None and lease.gpu == index)
                        )
                        and lease.role == "judge"
                    ):
                        raise ReservationError(
                            f"Client socket is not authorized to report contention on judge-leased GPU {uuid}"
                        )

        now = self._clock()
        marked: list[str] = []
        skipped_fenced: list[str] = []
        max_until = now + cooldown_s
        with self.store.transaction() as state:
            if state.pool != pool:
                raise ReservationError("GPU pool changed while reporting contention")
            if socket_scope == "client":
                for uuid, index in resolved_targets:
                    owned = [
                        lease
                        for lease in state.leases.values()
                        if lease.device == uuid
                        or (index is not None and lease.gpu == index)
                    ]
                    if not any(
                        not lease.partial
                        and not lease.released
                        and lease.owner.uid == peer.uid
                        and lease.role in CLIENT_ROLES
                        and (lease.expires is None or now < lease.expires)
                        for lease in owned
                    ):
                        raise ReservationError(
                            "Client socket requires an active owned GPU lease to report contention"
                        )
                    for lease in state.leases.values():
                        if (
                            (
                                lease.device == uuid
                                or (index is not None and lease.gpu == index)
                            )
                            and lease.role == "judge"
                        ):
                            raise ReservationError(
                                f"Client socket is not authorized to report contention on judge-leased GPU {uuid}"
                            )
            for uuid, index in resolved_targets:
                current = state.device_states.get(uuid)
                if current is not None and current.status == "FENCED":
                    skipped_fenced.append(uuid)
                    continue
                prior_until = (
                    current.external_busy_until
                    if current is not None and current.external_busy_until is not None
                    else 0.0
                )
                until = max(prior_until, now + cooldown_s)
                max_until = max(max_until, until)
                state.device_states[uuid] = DeviceStateRecord(
                    uuid=uuid,
                    status="EXTERNAL_BUSY",
                    external_busy_until=until,
                    clean_scans=0,
                    updated_at=now,
                )
                for lease in list(state.leases.values()):
                    if lease.partial and (lease.device == uuid or lease.gpu == index):
                        _end(state, lease, now)
                if index is not None and index in state.signals:
                    state.signals[index] = replace(
                        state.signals[index],
                        actual_bytes=0,
                        ready=False,
                        observed_at=now,
                    )
                marked.append(uuid)
        for uuid, index in resolved_targets:
            if uuid in marked:
                self._release_signal(pool, uuid, index)
        self.signals.notify()
        return {
            "marked": marked,
            "external_busy_until": _timestamp(max_until),
            "skipped_fenced": skipped_fenced,
        }

    def _wait_idle(
        self,
        params: dict[str, Any],
        peer: Peer,
        *,
        socket_scope: SocketScope = "admin",
    ) -> dict[str, Any]:
        snapshot = self.store.snapshot()
        pool = _pool(snapshot)
        role = params.get("role", "agent")
        if not isinstance(role, str) or role not in ALL_ROLES:
            raise ReservationError(f"Unknown request role {role!r}")
        if socket_scope == "client" and role not in CLIENT_ROLES:
            raise ReservationError(f"Client socket is not authorized for role {role!r}")
        idle_profile = params.get("idle_profile", "normal")
        if not isinstance(idle_profile, str) or idle_profile not in IDLE_PROFILES:
            raise ReservationError(f"Unknown idle profile {idle_profile!r}")
        threshold = params.get("threshold")
        limit = (
            self.memory_threshold
            if threshold is None
            else _natural(threshold, "Memory threshold")
        )
        label = str(params.get("label") or peer.user)
        any_eligible = bool(params.get("any_eligible", True))

        devices, error = self._read_devices(pool)
        if error:
            raise ReservationError(error)

        raw_uuids = params.get("uuids", [])
        target_uuids = (
            _resolve_ref_list(raw_uuids, devices, "uuids", allow_unobserved_uuid=True)
            if raw_uuids
            else ()
        )
        raw_exclude = params.get("exclude_uuids", [])
        exclude_set = set(
            _resolve_ref_list(
                raw_exclude, devices, "exclude_uuids", allow_unobserved_uuid=True
            )
            if raw_exclude
            else ()
        )

        with self.store.transaction() as state:
            if state.pool != pool:
                raise ReservationError(
                    "GPU pool changed while checking idle capacity. Retry."
                )
            now = self._clock()
            self._expire(state, devices, now)

            leased_uuids = _leased_uuids(state)
            cap_exhausted = (
                pool.max_gpus is not None and len(state.leases) >= pool.max_gpus
            )
            checked_uuids: list[str] = []
            idle_ids: list[int] = []
            idle_uuids: list[str] = []

            for index, dev in sorted(devices.items()):
                if not pool.is_member(index, dev.identity):
                    continue
                if dev.identity in exclude_set:
                    continue
                if (
                    target_uuids
                    and not any_eligible
                    and dev.identity not in target_uuids
                ):
                    continue
                checked_uuids.append(dev.identity)
                if cap_exhausted:
                    continue
                if index in state.leases or dev.identity in leased_uuids:
                    continue
                pin = pool.pins.get(dev.identity)
                if pin is not None and not pin.matches(
                    role=role, owner_user=peer.user, label=label
                ):
                    continue
                rec = state.device_states.get(dev.identity)
                if rec is not None and rec.status in {"FENCED", "EXTERNAL_BUSY"}:
                    continue
                if self.signals.member_error(state, index, dev) is not None:
                    continue
                if not dev.is_idle(idle_profile, memory_threshold=limit):
                    continue
                idle_ids.append(index)
                idle_uuids.append(dev.identity)

            if target_uuids and not any_eligible:
                ready = all(u in set(idle_uuids) for u in target_uuids)
            else:
                ready = bool(idle_uuids)

        return {
            "ready": ready,
            "idle_uuids": idle_uuids,
            "idle_ids": idle_ids,
            "checked_uuids": checked_uuids,
        }

    def _check_contention(
        self,
        params: dict[str, Any],
        peer: Peer,
        *,
        socket_scope: SocketScope = "admin",
    ) -> dict[str, Any]:
        grant = params.get("grant")
        if not isinstance(grant, str) or not grant:
            raise ReservationError("check_contention requires a grant")
        raw_pids = params.get("known_pids", [])
        if not isinstance(raw_pids, (list, tuple)):
            raise ReservationError("known_pids must be a list of PIDs")
        known_pids = (
            {pid for pid in raw_pids if type(pid) is int and pid > 0}
            if _same_pid_namespace(peer.pid)
            else set()
        )

        snapshot = self.store.snapshot()
        pool = _pool(snapshot)
        leases = [
            lease
            for lease in snapshot.leases.values()
            if lease.grant == grant and not lease.partial
        ]
        for lease in leases:
            if socket_scope == "client" and lease.role == "judge":
                raise ReservationError(
                    "Client socket is not authorized to inspect a judge lease"
                )
            if socket_scope != "admin" and lease.owner.uid != peer.uid:
                raise ReservationError("Grant is owned by another account")

        now = self._clock()
        if not leases:
            return {"active": False, "observed_at": now, "devices": []}

        before = _host_processes(leases[0].owner)
        devices, error = self._read_devices(pool, fresh=True)
        if error:
            raise ReservationError(error)
        by_uuid = {dev.identity: dev for dev in devices.values()}
        after = _host_processes(leases[0].owner)
        with self._process_lock:
            previous = {
                pid: started
                for pid, started in self._owned_processes.get(grant, {}).items()
                if _same_process(pid, started)
            }
            verified = previous | before | after
            # Namespace-local PID hints can only confirm identities already
            # established by the daemon, never add an unverified host process.
            owned_pids = set(verified) | (known_pids & verified.keys())
            self._owned_processes = {
                key: value
                for key, value in self._owned_processes.items()
                if any(lease.grant == key for lease in snapshot.leases.values())
            }
            self._owned_processes[grant] = dict(list(verified.items())[-4096:])

        device_reports: list[dict[str, Any]] = []
        for lease in sorted(leases, key=lambda item: item.gpu):
            dev = by_uuid.get(lease.device) if lease.device else devices.get(lease.gpu)
            if dev is None:
                continue
            foreign_pids = [
                proc.pid for proc in dev.processes if proc.pid not in owned_pids
            ]
            report = {
                "gpu_id": dev.index,
                "gpu_uuid": dev.identity,
                "memory_used_mib": dev.memory,
                "signal_mib": dev.signal_mib,
                "utilization_pct": dev.utilization,
                "processes": [
                    {
                        "pid": proc.pid,
                        "name": proc.name,
                        "user": proc.user,
                        "memory_mib": proc.memory_mib,
                    }
                    for proc in dev.processes
                ],
                "foreign_pids": foreign_pids,
                "foreign_pid_count": len(foreign_pids),
            }
            if socket_scope == "client":
                report.pop("foreign_pids")
                report["processes"] = [
                    {"memory_mib": proc.memory_mib} for proc in dev.processes
                ]
            device_reports.append(report)
        return {
            "active": True,
            "observed_at": now,
            "devices": device_reports,
        }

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
                    "gpu_uuid": row.device,
                    "role": row.role,
                    "start_time": _timestamp(row.start),
                    "end_time": _timestamp(row.end),
                    "duration_seconds": max(row.end - row.start, 0),
                    "reservation_type": row.kind,
                    "quality": row.quality,
                    "contention_count": len(row.contention_events),
                    "peak_foreign_memory_mib": row.peak_foreign_memory_mib,
                    "peak_foreign_utilization": row.peak_foreign_utilization,
                    "max_foreign_pids": row.max_foreign_pids,
                    "contention_events": [asdict(ev) for ev in row.contention_events],
                }
                for row in state.history
                if row.end >= now - days * 86_400
            ]
            return {"devices": statuses, "history": history, "days": days, "now": now}

    def dispatch(
        self,
        method: str,
        params: dict[str, Any],
        peer: Peer,
        *,
        socket_scope: SocketScope = "admin",
    ) -> Any:
        """Apply a service request for an already authenticated peer.

        Parameters
        ----------
        method : str
            Service RPC operation name.
        params : dict[str, Any]
            JSON-decoded operation parameters.
        peer : Peer
            Kernel-verified caller process identity.
        socket_scope : SocketScope, optional
            Trust boundary of the accepting socket (``"admin"`` or
            ``"client"``). Defaults to ``"admin"`` for backward compatibility.

        Returns
        -------
        Any
            JSON-serializable operation reply.
        """
        if socket_scope not in {"admin", "client"}:
            raise ReservationError(f"Unknown socket scope {socket_scope!r}")
        if socket_scope == "client" and method in _ADMIN_ONLY_METHODS:
            raise ReservationError(f"Client socket is not authorized for {method}")
        if method == "admin":
            return self._admin(params)
        if method in {
            "pool_create",
            "pool_start",
            "pool_stop",
            "pool_set",
            "pool_delete",
            "pool_status",
            "pool_pin",
            "pool_unpin",
        }:
            return self._pool_operation(method, params)
        if method == "claim":
            return self._claim(params, peer, socket_scope=socket_scope)
        if method == "cancel":
            return self._cancel(params, peer)
        if method == "release":
            return self._release(params, peer, socket_scope=socket_scope)
        if method in {"attach", "heartbeat", "complete", "abort"}:
            return self._supervise(method, params, peer, socket_scope=socket_scope)
        if method == "fence":
            return self._fence(params, peer)
        if method == "unfence":
            return self._unfence(params)
        if method == "verify_grant":
            return self._verify_grant(params)
        if method == "report_contention":
            return self._report_contention(params, peer, socket_scope=socket_scope)
        if method == "wait_idle":
            return self._wait_idle(params, peer, socket_scope=socket_scope)
        if method == "check_contention":
            return self._check_contention(params, peer, socket_scope=socket_scope)
        if method in {"status", "queue", "report"}:
            return self._snapshot(method, params)
        raise ReservationError(f"Unknown reservation operation {method!r}")
