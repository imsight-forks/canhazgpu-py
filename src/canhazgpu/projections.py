"""Wire projections for GPU status, queue entries, and usage reports."""

from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import UTC, date, datetime
from typing import NotRequired, TypedDict


class ModelInfo(TypedDict):
    """Model name and optional provider reported by a device probe."""

    model: str
    provider: NotRequired[str]


class DeviceStatus(TypedDict):
    """Canonical service snapshot of one GPU.

    Durations and timestamps are measured in seconds.
    """

    gpu_id: int | None
    status: str
    uuid: NotRequired[str]
    device_state: NotRequired[str]
    utilization: NotRequired[int | None]
    memory_used_mib: NotRequired[int]
    signal_mib: NotRequired[int]
    pin: NotRequired[dict[str, str | None] | None]
    role: NotRequired[str]
    priority: NotRequired[int]
    clean_vram: NotRequired[bool]
    external_busy_until: NotRequired[float | str | None]
    fence_reason: NotRequired[str]
    fence_owners: NotRequired[list[str]]
    fenced_at: NotRequired[float | str | None]
    fenced_by: NotRequired[str]
    user: NotRequired[str]
    reservation_type: NotRequired[str]
    duration: NotRequired[float]
    last_heartbeat: NotRequired[float | str | None]
    expiry_time: NotRequired[float | str | None]
    last_released: NotRequired[float | str | None]
    validation_info: NotRequired[str]
    unreserved_users: NotRequired[list[str] | None]
    process_info: NotRequired[str]
    error: NotRequired[str]
    model_info: NotRequired[ModelInfo | None]
    provider: NotRequired[str]
    gpu_model: NotRequired[str]
    note: NotRequired[str]


class QueueEntry(TypedDict):
    """Reference queue entry as published by the service."""

    id: str
    user: str
    actual_user: str
    role: NotRequired[str]
    priority: NotRequired[int]
    clean_vram: NotRequired[bool]
    idle_profile: NotRequired[str]
    requested_count: int
    requested_ids: NotRequired[list[int]]
    requested_uuids: NotRequired[list[str]]
    exclude_uuids: NotRequired[list[str]]
    allocated_gpus: list[int] | None
    reservation_type: str
    expiry_duration: NotRequired[int]
    note: NotRequired[str]
    enqueue_time: str | float
    last_heartbeat: str | float
    wait_timeout: NotRequired[str | float]


class QueueSnapshot(TypedDict):
    """Raw queue entries and aggregate counts."""

    entries: list[QueueEntry] | None
    total_waiting: int
    total_gpus_requested: int
    total_gpus_allocated: int


class UsageRecord(TypedDict):
    """Historical per-GPU usage used to assemble utilization reports."""

    user: str
    duration_seconds: float
    reservation_type: str
    gpu_id: NotRequired[int]
    gpu_uuid: NotRequired[str]
    role: NotRequired[str]
    start_time: NotRequired[str]
    end_time: NotRequired[str]
    quality: NotRequired[str]
    contention_count: NotRequired[int]
    peak_foreign_memory_mib: NotRequired[int]
    peak_foreign_utilization: NotRequired[int]
    max_foreign_pids: NotRequired[int]
    contention_events: NotRequired[list[dict[str, object]]]


class ReportSnapshot(TypedDict):
    """Inputs to the separate CLI and dashboard report formats."""

    devices: list[DeviceStatus]
    history: list[UsageRecord]
    days: int
    now: float


class UserUsage(TypedDict):
    """One user's display values in the usage report."""

    name: str
    gpu_hours: float
    percentage: float
    run_count: int
    manual_count: int
    good_run_count: NotRequired[int]
    degraded_run_count: NotRequired[int]


class Report(TypedDict):
    """Reference utilization report JSON."""

    users: list[UserUsage] | None
    total_gpu_hours: float
    total_reservations: int
    unique_users: int
    start_date: str
    end_date: str
    days: int
    good_runs: NotRequired[int]
    degraded_runs: NotRequired[int]
    history: NotRequired[list[UsageRecord]]


_GO_ZERO_TIME = "0001-01-01T00:00:00Z"
_SECONDS_PER_NANOSECOND = 1e-9


def format_duration(seconds: float) -> str:
    """Format elapsed seconds as the reference CLI's hours, minutes, and seconds."""
    duration = int(seconds)
    if duration < 0:
        return f"0h 0m {duration}s"
    minutes, secs = divmod(duration, 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours}h {minutes}m {secs}s"


def _as_seconds(value: float | str | None) -> float | None:
    if value is None or value == _GO_ZERO_TIME:
        return None
    if isinstance(value, str):
        return datetime.fromisoformat(value).timestamp()
    return value


def _as_date(value: float | str | None) -> str | None:
    if value is None or value == _GO_ZERO_TIME:
        return None
    if isinstance(value, str):
        return value
    return datetime.fromtimestamp(value, UTC).isoformat().replace("+00:00", "Z")


def _model(device: DeviceStatus) -> dict[str, str]:
    model = device.get("model_info")
    if not model or not model["model"]:
        return {}
    result = {"model": model["model"]}
    if provider := model.get("provider"):
        result["provider"] = provider
    return result


def _device_optional_values(device: DeviceStatus) -> dict[str, object]:
    return {
        "user": device.get("user"),
        "note": device.get("note"),
        "gpu_model": device.get("gpu_model"),
    }


def _arbiter_device_fields(device: DeviceStatus) -> dict[str, object]:
    """Extract optional arbiter telemetry and state fields when present."""
    extra: dict[str, object] = {}
    for key in (
        "uuid",
        "device_state",
        "role",
        "fence_reason",
        "fenced_by",
        "fence_owners",
    ):
        value = device.get(key)
        if value:
            extra[key] = value
    if (pin := device.get("pin")) is not None:
        extra["pin"] = pin
    for key in (
        "utilization",
        "memory_used_mib",
        "signal_mib",
        "priority",
        "clean_vram",
    ):
        if key in device and device[key] is not None:  # type: ignore[literal-required]
            extra[key] = device[key]  # type: ignore[literal-required]
    if (fenced_at := _as_date(device.get("fenced_at"))) is not None:
        extra["fenced_at"] = fenced_at
    if (busy_until := _as_date(device.get("external_busy_until"))) is not None:
        extra["external_busy_until"] = busy_until
    return extra


def cli_device(device: DeviceStatus, now: float) -> dict[str, object]:
    """Return the single-host CLI status wire object at the supplied epoch time."""
    status, reservation_type = device["status"], device.get("reservation_type", "")
    duration = device.get("duration", 0.0)
    validation = device.get("validation_info", "").strip("[]").strip()
    optional = {
        **_device_optional_values(device),
        "type": reservation_type.upper(),
        "duration": format_duration(duration) if duration > 0 else None,
        "validation": validation.removeprefix("validated: "),
        "model": _model(device),
    }
    match status:
        case "AVAILABLE":
            last_released = _as_seconds(device.get("last_released"))
            optional["details"] = (
                "never used"
                if last_released is None
                else f"free for {format_duration(now - last_released)}"
            )
            optional["last_released"] = _as_date(device.get("last_released"))
        case "IN_USE":
            if reservation_type == "run":
                heartbeat = _as_seconds(device.get("last_heartbeat"))
                if heartbeat is None:
                    details = "active"
                elif heartbeat > now:
                    details = "heartbeat in the future"
                else:
                    details = f"heartbeat {format_duration(now - heartbeat)} ago"
                optional["details"] = details
                optional["last_heartbeat"] = _as_date(device.get("last_heartbeat"))
            if reservation_type == "manual":
                expiry = _as_seconds(device.get("expiry_time"))
                if expiry is None:
                    details = "manual reservation"
                elif expiry < now:
                    details = "expires expired"
                else:
                    details = f"expires in {format_duration(expiry - now)}"
                optional["details"] = details
                optional["expiry_time"] = _as_date(device.get("expiry_time"))
        case "UNRESERVED":
            optional["details"] = "WITHOUT RESERVATION"
            optional["unreserved_users"] = device.get("unreserved_users")
            optional["process_info"] = device.get("process_info")
        case "FENCED":
            optional["details"] = device.get("fence_reason") or "FENCED"
        case "ERROR":
            optional["details"] = optional["error"] = device.get("error")
        case _:
            optional["details"] = "unknown status"

    result: dict[str, object] = {
        "gpu_id": device["gpu_id"],
        "status": status,
        **{key: value for key, value in optional.items() if value},
    }
    result.update(_arbiter_device_fields(device))
    return result


def http_device(device: DeviceStatus) -> dict[str, object]:
    """Return the dashboard's lowercase status projection with nanosecond duration."""
    optional = {
        **_device_optional_values(device),
        "reservation_type": device.get("reservation_type"),
        "duration": round(device.get("duration", 0.0) / _SECONDS_PER_NANOSECOND),
        "last_heartbeat": _as_date(device.get("last_heartbeat")),
        "expiry_time": _as_date(device.get("expiry_time")),
        "last_released": _as_date(device.get("last_released")),
        "validation_info": device.get("validation_info"),
        "unreserved_users": device.get("unreserved_users"),
        "process_info": device.get("process_info"),
        "error": device.get("error"),
        "model_info": _model(device),
        "provider": device.get("provider"),
    }
    result: dict[str, object] = {
        "gpu_id": device["gpu_id"],
        "status": device["status"],
        **{key: value for key, value in optional.items() if value},
    }
    result.update(_arbiter_device_fields(device))
    return result


def aggregate_device(device: DeviceStatus) -> dict[str, object]:
    """Return the Go-struct fields used by aggregate CLI JSON."""
    result: dict[str, object] = {
        "GPUID": device["gpu_id"],
        "Status": device["status"],
        "User": device.get("user", ""),
        "ReservationType": device.get("reservation_type", ""),
        "Duration": round(device.get("duration", 0.0) / _SECONDS_PER_NANOSECOND),
        "LastHeartbeat": _as_date(device.get("last_heartbeat")) or _GO_ZERO_TIME,
        "ExpiryTime": _as_date(device.get("expiry_time")) or _GO_ZERO_TIME,
        "LastReleased": _as_date(device.get("last_released")) or _GO_ZERO_TIME,
        "ValidationInfo": device.get("validation_info", ""),
        "UnreservedUsers": device.get("unreserved_users"),
        "ProcessInfo": device.get("process_info", ""),
        "Error": device.get("error", ""),
    }
    optional = {**_device_optional_values(device), "provider": device.get("provider")}
    optional.pop("user")
    result.update({key: value for key, value in optional.items() if value})
    if model := _model(device):
        result["model_info"] = model
    result.update(_arbiter_device_fields(device))
    return result


def requested_count(entry: QueueEntry) -> int:
    """Count the requested devices, preferring explicit UUIDs or GPU IDs."""
    return (
        len(entry.get("requested_uuids", ()))
        or len(entry.get("requested_ids", ()))
        or entry["requested_count"]
    )


def waited_seconds(entry: QueueEntry, now: float) -> float:
    """Calculate the elapsed queue time from a service timestamp."""
    return now - (_as_seconds(entry["enqueue_time"]) or 0.0)


def http_queue(snapshot: QueueSnapshot) -> dict[str, object]:
    """Return queue counts and the dashboard's reduced queue-entry objects."""
    now = time.time()
    entries = []
    for raw in snapshot["entries"] or ():
        elapsed = waited_seconds(raw, now)
        entry = {
            "id": raw["id"],
            "user": raw["user"],
            "requested_count": requested_count(raw),
            "allocated_gpus": raw["allocated_gpus"],
            "allocated_count": len(raw["allocated_gpus"] or ()),
            "reservation_type": raw["reservation_type"],
            "wait_time": format_duration(elapsed),
            "wait_time_seconds": elapsed,
        }
        if ids := raw.get("requested_ids"):
            entry["requested_ids"] = ids
        if uuids := raw.get("requested_uuids"):
            entry["requested_uuids"] = uuids
        if excluded := raw.get("exclude_uuids"):
            entry["exclude_uuids"] = excluded
        if role := raw.get("role"):
            entry["role"] = role
        if "priority" in raw and raw["priority"] is not None:
            entry["priority"] = raw["priority"]
        if "clean_vram" in raw and raw["clean_vram"] is not None:
            entry["clean_vram"] = raw["clean_vram"]
        if idle_profile := raw.get("idle_profile"):
            entry["idle_profile"] = idle_profile
        if note := raw.get("note"):
            entry["note"] = note
        entries.append(entry)
    return {**snapshot, "entries": entries}


@dataclass
class _Usage:
    seconds: float = 0.0
    runs: int = 0
    manual: int = 0
    good_runs: int = 0
    degraded_runs: int = 0


def usage_report(snapshot: ReportSnapshot, *, web: bool = False) -> Report:
    """Aggregate recorded and active GPU usage in the selected report format."""
    now = snapshot["now"]
    days = snapshot["days"]
    recorded_history: list[UsageRecord] = [
        {**record, "quality": record.get("quality", "good")}
        for record in snapshot["history"]
    ]
    records: list[tuple[UsageRecord, bool]] = [
        (record, True) for record in recorded_history
    ]
    for device in snapshot["devices"]:
        user = device.get("user")
        if not user or (not web and device["status"] != "IN_USE"):
            continue
        duration = device.get("duration", 0)
        kind = device.get("reservation_type", "")
        # The Go CLI accounts for runs from the last heartbeat, while its
        # dashboard uses the elapsed duration of the reservation.
        if not web and (kind != "manual" or not device.get("expiry_time")):
            heartbeat = _as_seconds(device.get("last_heartbeat"))
            if heartbeat is not None:
                duration = now - heartbeat
        records.append(
            (
                {
                    "user": user,
                    "duration_seconds": duration,
                    "reservation_type": kind,
                },
                False,
            )
        )

    grouped: dict[str, _Usage] = {}
    total_good_runs = 0
    total_degraded_runs = 0
    for record, is_recorded in records:
        user_usage = grouped.setdefault(record["user"], _Usage())
        user_usage.seconds += record["duration_seconds"]
        if record["reservation_type"] == "run":
            user_usage.runs += 1
            if is_recorded:
                if record.get("quality") == "degraded":
                    user_usage.degraded_runs += 1
                    total_degraded_runs += 1
                else:
                    user_usage.good_runs += 1
                    total_good_runs += 1
        else:
            user_usage.manual += 1

    total = sum(usage.seconds for usage in grouped.values())
    users: list[UserUsage] = [
        {
            "name": name,
            "gpu_hours": item.seconds / 3600,
            "percentage": (item.seconds / total) * 100 if total > 0 else 0.0,
            "run_count": item.runs,
            "manual_count": item.manual,
            "good_run_count": item.good_runs,
            "degraded_run_count": item.degraded_runs,
        }
        for name, item in sorted(
            grouped.items(), key=lambda pair: (-pair[1].seconds, pair[0])
        )
    ]
    end = datetime.fromtimestamp(now).date()
    start = date.fromordinal(max(1, min(end.toordinal() - days, date.max.toordinal())))
    return {
        "users": users or None,
        "total_gpu_hours": total / 3600,
        "total_reservations": len(records),
        "unique_users": len(grouped),
        "start_date": start.isoformat(),
        "end_date": end.isoformat(),
        "days": days,
        "good_runs": total_good_runs,
        "degraded_runs": total_degraded_runs,
        "history": recorded_history,
    }
