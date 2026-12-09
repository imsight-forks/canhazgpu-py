"""Formatting and remote aggregation used by status, queue, and report commands."""

from __future__ import annotations

import json
import os
import re
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Protocol, TypedDict, cast

import click

from .projections import (
    DeviceStatus,
    QueueSnapshot,
    ReportSnapshot,
    aggregate_device,
    cli_device,
    format_duration,
    requested_count,
    usage_report,
    waited_seconds,
)
from .remote import RemoteError, remote_status
from .service import ServiceError, ServiceUnavailable


class Fetch(Protocol):
    """A frontend's bound service request callback."""

    def __call__(self, operation: str, **parameters: object) -> object:
        """Return service data for the requested operation."""


class HostSummary(TypedDict):
    """Resource counts and hardware model display for one host."""

    total: int
    available: int
    in_use: int
    gpu_models: str


@dataclass
class HostStatus:
    """One successful GPU snapshot or one host-local failure."""

    host: str
    devices: list[DeviceStatus] | None = None
    error: str | None = None


_STATUS_COLOR = {
    "AVAILABLE": ("● AVAILABLE", "green"),
    "IN_USE": ("● IN_USE   ", "blue"),
    "UNRESERVED": ("⚠ UNRESERVED", "yellow"),
    "ERROR": ("✗ ERROR    ", "red"),
    "FENCED": ("✗ FENCED   ", "red"),
}
_ANSI = re.compile(r"\x1b\[[0-9;]*m")


def _json(payload: object) -> str:
    return json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False)


def _text(value: object) -> str:
    return "".join(char if char.isprintable() else " " for char in str(value))


def local_status(fetch: Fetch, threshold: int | None) -> list[DeviceStatus]:
    """Read the service's local GPU snapshot using the selected threshold."""
    response = (
        fetch("status") if threshold is None else fetch("status", threshold=threshold)
    )
    return cast(list[DeviceStatus], response)


def remote_results(hosts: tuple[str, ...]) -> list[HostStatus]:
    """Fetch configured peers in parallel while retaining configuration order."""

    def one(host: str) -> HostStatus:
        try:
            return HostStatus(host, remote_status(host))
        except RemoteError as exc:
            return HostStatus(host, error=str(exc))

    if not hosts:
        return []
    with ThreadPoolExecutor(max_workers=min(len(hosts), 8)) as executor:
        return list(executor.map(one, hosts))


def summarize_host(devices: list[DeviceStatus], *, web: bool = False) -> HostSummary:
    """Count available and occupied GPUs and format the hardware model inventory."""
    status_counts = Counter(device["status"] for device in devices)
    model_counts = Counter(
        model for device in devices if (model := device.get("gpu_model"))
    )
    if len(model_counts) == 1:
        models = next(iter(model_counts))
    else:
        format_item = "{count}× {model}" if web else "{count} {model}"
        models = (
            ", ".join(
                format_item.format(count=count, model=model)
                for model, count in sorted(model_counts.items())
            )
            or "-"
        )
    return {
        "total": len(devices),
        "available": status_counts["AVAILABLE"],
        "in_use": status_counts["IN_USE"] + status_counts["UNRESERVED"],
        "gpu_models": models,
    }


def _table(headers: list[str], rows: list[list[str]], color: bool) -> str:
    widths = [
        max([len(label), *(len(_ANSI.sub("", row[index])) for row in rows)])
        for index, label in enumerate(headers)
    ]

    def render(row: list[str]) -> str:
        padded = [
            value + (" " * (width - len(_ANSI.sub("", value))))
            for value, width in zip(row, widths, strict=True)
        ]
        return " " + " │ ".join(padded) + " "

    heading = [
        click.style(label, fg="cyan", bold=True) if color else label
        for label in headers
    ]
    separator = "┼".join("─" * (width + 2) for width in widths)
    return "\n".join([render(heading), separator, *(render(row) for row in rows)])


def _unreserved_users(value: list[str] | None) -> str:
    users = value or []
    if not users:
        return "unknown"
    if len(users) < 3:
        return " and ".join(users)
    return f"{users[0]}, {users[1]} and {len(users) - 2} more"


def _status_table(devices: list[DeviceStatus], now: float, color: bool) -> str:
    header = ["GPU", "STATUS", "USER", "DURATION", "TYPE", "DETAILS", "VALIDATION"]
    include_model = any(
        model["model"] for gpu in devices if (model := gpu.get("model_info"))
    )
    if include_model:
        header.append("MODEL")
    header.append("NOTE")
    rows = []
    for device in devices:
        wire = cli_device(device, now)
        state = device["status"]
        label, fg = _STATUS_COLOR.get(state, ("UNKNOWN", "white"))
        if color:
            label = click.style(label, fg=fg, bold=state != "IN_USE")
        user = device.get("user", "-")
        details = wire.get("details", "")
        validation = wire.get("validation", "-")
        if state == "UNRESERVED":
            user = _unreserved_users(device.get("unreserved_users"))
            details = device.get("process_info", "")
        fields = [
            _text(user),
            format_duration(device.get("duration", 0.0)) if state == "IN_USE" else "-",
            _text(wire.get("type", "-")),
            _text(details),
            _text(validation),
        ]
        if include_model:
            model = device.get("model_info")
            fields.append(_text(model["model"] if model else "-"))
        fields.append(_text(device.get("note", "-")))
        rows.append([str(device["gpu_id"]), label, *fields])
    return _table(header, rows, color)


def _summary_table(results: list[HostStatus], color: bool) -> str:
    rows: list[list[str]] = []
    for result in results:
        if result.error is not None:
            rows.append(
                [_text(result.host), "ERR", f"ERROR: {_text(result.error)}", "-", "-"]
            )
            continue
        info = summarize_host(result.devices or [])
        available = info["available"]
        glyph = "✓" if available else "✗"
        if color:
            glyph = click.style(glyph, fg="green" if available else "red")
        rows.append(
            [
                _text(result.host),
                str(info["total"]),
                _text(info["gpu_models"]),
                f"{glyph} {available}",
                str(info["in_use"]),
            ]
        )
    return (
        "\n"
        + _table(["HOST", "TOTAL", "GPU MODELS", "AVAILABLE", "IN USE"], rows, color)
        + "\n"
    )


def status_output(
    fetch: Fetch,
    *,
    remote_hosts: tuple[str, ...],
    remote: str,
    all_hosts: bool,
    summary: bool,
    json_output: bool,
    no_color: bool,
    threshold: int | None,
) -> str:
    """Render local or remote status using the reference flags and output modes."""
    if all_hosts and remote:
        raise ValueError("cannot use --all and --remote together")
    color = not no_color and sys.stdout.isatty() and "NO_COLOR" not in os.environ
    now = time.time()

    if not all_hosts:
        devices = remote_status(remote) if remote else local_status(fetch, threshold)
        if summary:
            return _summary_table([HostStatus(remote or "localhost", devices)], color)
        if json_output:
            return _json([cli_device(device, now) for device in devices])
        prefix = f"Status for {_text(remote)}:\n" if remote else ""
        return prefix + _status_table(devices, now, color)

    results = []
    try:
        results.append(HostStatus("localhost", local_status(fetch, threshold)))
    except (ServiceUnavailable, ConnectionError):
        if not remote_hosts:
            raise
        click.echo(
            "Warning: local service unavailable, showing remote hosts only", err=True
        )
    except ServiceError as exc:
        results.append(HostStatus("localhost", error=str(exc)))
    results.extend(remote_results(remote_hosts))

    if json_output:
        return _json(
            {
                result.host: {"error": result.error}
                if result.error is not None
                else [aggregate_device(device) for device in result.devices or []]
                for result in sorted(results, key=lambda result: result.host)
            }
        )
    if summary:
        return _summary_table(results, color)
    blocks = []
    for result in results:
        block = f"┌─ {_text(result.host)} ─┐\n"
        if result.error is not None:
            block += f"│ ERROR: {_text(result.error)}\n└────────────┘"
        else:
            block += _status_table(result.devices or [], now, color)
        blocks.append(block)
    return "\n" + "\n\n".join(blocks)


def _truncate(value: str, length: int) -> str:
    return value if len(value) <= length else value[: length - 3] + "..."


def queue_output(raw: object, *, json_output: bool) -> str:
    """Render the service's raw queue JSON or the reference waiting table."""
    snapshot = cast(QueueSnapshot, raw)
    if json_output:
        return _json(snapshot)

    prefix = "GPU Reservation Queue\n====================="
    if not snapshot["total_waiting"]:
        return prefix + "\nNo entries waiting in queue."
    header = "{:<10} {:<15} {:<15} {:<12} {}"
    lines = [
        prefix,
        "",
        header.format("Position", "User", "Requested", "Allocated", "Waiting"),
        header.format("--------", "----", "---------", "---------", "-------"),
    ]
    now = time.time()
    for index, entry in enumerate(snapshot["entries"] or (), 1):
        count = requested_count(entry)
        ids = entry.get("requested_ids")
        requested = f"IDs: [{' '.join(map(str, ids))}]" if ids else f"{count} GPUs"
        allocated = len(entry["allocated_gpus"] or ())
        lines.append(
            header.format(
                index,
                _truncate(_text(entry["user"]), 15),
                _truncate(requested, 15),
                f"{allocated}/{count}",
                format_duration(waited_seconds(entry, now)),
            )
        )
    total = snapshot["total_gpus_allocated"]
    waiting = snapshot["total_gpus_requested"] - total
    lines.extend(
        [
            "",
            (
                f"Total: {snapshot['total_waiting']} entries waiting for {waiting} GPUs "
                f"({total} partially allocated)"
            ),
        ]
    )
    return "\n".join(lines)


def report_output(raw: object, *, json_output: bool) -> str:
    """Render the reference CLI utilization report as JSON or a table."""
    report = usage_report(cast(ReportSnapshot, raw))
    if json_output:
        return _json(report)
    lines = [
        "",
        "=== GPU Reservation Report ===",
        f"Period: {report['start_date']} to {report['end_date']} ({report['days']} days)",
        "",
        "{:<20} {:>15} {:>15} {:>10} {:>10}".format(
            "User",
            "GPU Hours",
            "Percentage",
            "Run",
            "Manual",
        ),
        "-" * 75,
    ]
    for user in report["users"] or ():
        lines.append(
            f"{_text(user['name']):<20} {user['gpu_hours']:>15.2f} "
            f"{user['percentage']:>14.1f}% {user['run_count']:>10} {user['manual_count']:>10}"
        )
    lines.extend(
        [
            "-" * 75,
            (
                f"{'TOTAL':<20} {report['total_gpu_hours']:>15.2f} {'100.0%':>14}"
                f" {report['total_reservations']:>10} {0:>10}"
            ),
            "",
            f"Total reservations: {report['total_reservations']}",
            f"Unique users: {report['unique_users']}",
            "",
        ]
    )
    return "\n".join(lines)
