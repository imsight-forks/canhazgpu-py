"""Read status and report data from compatible hosts through system SSH."""

from __future__ import annotations

import json
import math
import re
import shlex
import subprocess
from datetime import datetime
from typing import cast

from .projections import DeviceStatus, Report, UserUsage

_SSH_TIMEOUT = 15
_REMOTE_CLI = """\
if command -v canhazgpu-py >/dev/null 2>&1; then
    exec canhazgpu-py "$@"
elif command -v canhazgpu >/dev/null 2>&1; then
    exec canhazgpu "$@"
else
    printf '%s\\n' 'canhazgpu-py and canhazgpu are missing from the remote PATH' >&2
    exit 127
fi
"""


class RemoteError(RuntimeError):
    """A remote observer could not obtain a compatible response."""


def _ssh(host: str, arguments: tuple[str, ...]) -> str:
    if (
        not host
        or host.startswith("-")
        or any(char.isspace() or ord(char) < 32 or ord(char) == 127 for char in host)
    ):
        raise RemoteError(f"invalid SSH destination {host!r}")
    try:
        completed = subprocess.run(
            [
                "ssh",
                "-T",
                "-o",
                "BatchMode=yes",
                "-o",
                "ConnectTimeout=10",
                "-o",
                "StrictHostKeyChecking=accept-new",
                "--",
                host,
                shlex.join(arguments),
            ],
            capture_output=True,
            text=True,
            errors="replace",
            timeout=_SSH_TIMEOUT,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise RemoteError(f"SSH request to {host} timed out") from exc
    except OSError as exc:
        raise RemoteError(f"unable to start ssh for {host}: {exc}") from exc

    if completed.returncode:
        message = completed.stderr.strip()
        detail = f": {message}" if message else ""
        raise RemoteError(
            f"ssh to {host} exited with status {completed.returncode}{detail}"
        )
    return completed.stdout


def _remote_cli(host: str, *arguments: str) -> str:
    return _ssh(host, ("sh", "-c", _REMOTE_CLI, "canhazgpu-remote", *arguments))


def _read_json(stdout: str, host: str) -> object:
    try:
        return json.loads(stdout)
    except ValueError as exc:
        raise RemoteError(f"invalid JSON from {host}: {exc}") from exc


def _probe_model(host: str) -> str:
    try:
        output = _ssh(
            host,
            ("nvidia-smi", "--query-gpu=gpu_name", "--format=csv,noheader,nounits"),
        )
        if models := output.splitlines():
            return models[0].strip()
    except RemoteError:
        pass

    try:
        devices = _read_json(_ssh(host, ("amd-smi", "list", "--json")), host)
    except RemoteError:
        return ""
    if isinstance(devices, list) and devices and isinstance(devices[0], dict):
        name = devices[0].get("name")
        return str(name) if isinstance(name, str) else ""
    return ""


def remote_status(host: str) -> list[DeviceStatus]:
    """Read the single-host Go wire format and reconstruct canonical GPU rows."""
    payload = _read_json(_remote_cli(host, "status", "--json"), host)
    if not isinstance(payload, list):
        raise RemoteError(f"invalid GPU status array from {host}")

    string_fields = (
        "user",
        "note",
        "last_released",
        "last_heartbeat",
        "expiry_time",
        "process_info",
        "error",
        "gpu_model",
    )
    devices: list[DeviceStatus] = []
    for item in payload:
        if (
            not isinstance(item, dict)
            or type(item.get("gpu_id")) is not int
            or not isinstance(item.get("status"), str)
        ):
            raise RemoteError(f"invalid GPU status record from {host}")
        row = {
            "gpu_id": item["gpu_id"],
            "status": item["status"],
            **{
                key: item[key]
                for key in string_fields
                if isinstance(item.get(key), str)
            },
        }
        for key in ("last_released", "last_heartbeat", "expiry_time"):
            if item.get(key) is None:
                continue
            try:
                has_zone = datetime.fromisoformat(item[key]).utcoffset() is not None
            except (TypeError, ValueError):
                has_zone = False
            if not has_zone:
                raise RemoteError(f"invalid {key} timestamp from {host}")
        # The Go compatibility decoder leaves remote duration at zero because
        # single-host status publishes a formatted elapsed time.
        if isinstance(kind := item.get("type"), str):
            row["reservation_type"] = kind.lower()
        if isinstance(validation := item.get("validation"), str):
            row["validation_info"] = validation
        if isinstance(model := item.get("model"), dict) and isinstance(
            model.get("model"), str
        ):
            row["model_info"] = {
                key: model[key]
                for key in ("model", "provider")
                if isinstance(model.get(key), str)
            }
        if isinstance(users := item.get("unreserved_users"), list) and all(
            isinstance(user, str) for user in users
        ):
            row["unreserved_users"] = users
        devices.append(cast(DeviceStatus, row))

    if any(not gpu.get("gpu_model") for gpu in devices):
        model_name = _probe_model(host)
        if model_name:
            for gpu in devices:
                if not gpu.get("gpu_model"):
                    gpu["gpu_model"] = model_name
    return devices


def _integer(value: object) -> bool:
    return type(value) is int


def _number(value: object) -> bool:
    if isinstance(value, float):
        return math.isfinite(value)
    return _integer(value)


def _report_users(value: object) -> list[UserUsage] | None:
    if value is None:
        return None
    if not isinstance(value, list) or not all(
        isinstance(user, dict)
        and isinstance(user.get("name"), str)
        and _number(user.get("gpu_hours"))
        and _number(user.get("percentage"))
        and _integer(user.get("run_count"))
        and _integer(user.get("manual_count"))
        for user in value
    ):
        raise ValueError("invalid report users")
    return cast(list[UserUsage], value)


def remote_report(host: str, days: int) -> Report:
    """Fetch the pinned utilization report shape from a Go or Python host."""
    try:
        stdout = _remote_cli(host, "report", "--json", "--days", str(days))
    except RemoteError as exc:
        if "unknown flag: --json" in str(exc):
            raise RemoteError(
                f"canhazgpu on {host} is too old to provide JSON GPU utilization reports"
            ) from exc
        raise
    payload = _read_json(stdout, host)
    if (
        not isinstance(payload, dict)
        or not _number(payload.get("total_gpu_hours"))
        or not all(
            _integer(payload.get(key))
            for key in ("total_reservations", "unique_users", "days")
        )
        or not all(
            isinstance(payload.get(key), str)
            and re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", payload[key])
            for key in ("start_date", "end_date")
        )
    ):
        raise RemoteError(f"invalid GPU usage report from {host}")
    try:
        users = _report_users(payload.get("users"))
    except ValueError as exc:
        raise RemoteError(f"invalid GPU usage report from {host}: {exc}") from exc
    return {
        "users": users,
        "total_gpu_hours": payload["total_gpu_hours"],
        "total_reservations": payload["total_reservations"],
        "unique_users": payload["unique_users"],
        "start_date": payload["start_date"],
        "end_date": payload["end_date"],
        "days": payload["days"],
    }
