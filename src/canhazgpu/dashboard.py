"""The packaged web dashboard and its reference-compatible HTTP API."""

from __future__ import annotations

import re
import socket
import time
from datetime import UTC, datetime
from typing import cast

import click
from flask import Flask, Response, jsonify, render_template, request
from waitress import serve as waitress_serve

from .presentation import (
    Fetch,
    HostStatus,
    local_status,
    remote_results,
    summarize_host,
)
from .projections import (
    DeviceStatus,
    QueueSnapshot,
    ReportSnapshot,
    http_device,
    http_queue,
    usage_report,
)
from .remote import RemoteError, remote_report, remote_status
from .service import ServiceError, ServiceUnavailable

_LOCAL_UNAVAILABLE = "localhost not available (canhazgpu service unavailable)"
_DEMO_LOCAL_GPUS = 8


def _local_available(fetch: Fetch) -> bool:
    try:
        fetch("health")
    except ServiceUnavailable:
        return False
    return True


def _demo_status(host: str = "localhost") -> list[DeviceStatus]:
    now = time.time()
    host_offset = sum(ord(char) for char in host) if host != "localhost" else 0
    count = 4 + host_offset % 5 if host_offset else _DEMO_LOCAL_GPUS
    names = ("alice", "bob", "charlie", "david", "eve")
    models = (
        ("meta-llama", "Llama-3.1-8B-Instruct"),
        ("deepseek-ai", "DeepSeek-V2"),
        ("qwen", "Qwen2.5-72B-Instruct"),
        ("mistralai", "Mistral-Large-2"),
    )
    rows: list[DeviceStatus] = []
    for index in range(count):
        gpu: DeviceStatus = {
            "gpu_id": index,
            "uuid": f"GPU-demo-{host}-{index}",
            "status": "AVAILABLE",
            "device_state": "STANDBY",
            "utilization": 0,
            "memory_used_mib": 512,
            "signal_mib": 512,
            "provider": "NVIDIA",
            "gpu_model": (
                ("H100", "A100", "RTX 4090")[host_offset % 3]
                if host_offset
                else ("H100", "A100", "RTX 4090", "RTX 4090")[index // 2]
            ),
        }
        if (index + host_offset) % 7 == 0:
            gpu["last_released"] = now - (index + 1) * 3600
            gpu["validation_info"] = "[validated: 45MB used]"
        else:
            gpu["status"] = "IN_USE"
            gpu["device_state"] = "LEASED"
            gpu["role"] = "judge" if index == 0 else "agent"
            gpu["priority"] = 100 if index == 0 else 50
            gpu["utilization"] = 72
            gpu["memory_used_mib"] = 8000 + index * 1000
            gpu["user"] = names[(index + host_offset - 1) % len(names)]
            gpu["duration"] = (30 + index * 15) * 60
            gpu["validation_info"] = (
                f"[validated: {8000 + index * 1000}MB, 1 processes]"
            )
            if index == 4:
                gpu["reservation_type"] = "manual"
                gpu["expiry_time"] = now + 21600
            else:
                gpu["reservation_type"] = "run"
                gpu["last_heartbeat"] = now - index * 5
            provider, name = models[(index + host_offset - 1) % len(models)]
            gpu["model_info"] = {"provider": provider, "model": f"{provider}/{name}"}
        rows.append(gpu)
    return rows


def _demo_pool() -> dict[str, object]:
    requested_bytes = 512 * 1024**2
    observed_at = datetime.now(UTC).isoformat(timespec="seconds")
    return {
        "simulated": True,
        "phase": "degraded",
        "desired_state": "active",
        "revision": 2,
        "requested_signal_bytes": requested_bytes,
        "gpus": _DEMO_LOCAL_GPUS,
        "provider": "nvidia",
        "draining_reservations": 0,
        "eligible_all": True,
        "excluded_uuids": [],
        "max_gpus": _DEMO_LOCAL_GPUS,
        "standby_gpus": _DEMO_LOCAL_GPUS,
        "pins": {},
        "devices": [
            {
                "gpu_id": index,
                "uuid": f"GPU-demo-localhost-{index}",
                "actual_signal_bytes": requested_bytes
                if index
                else requested_bytes // 2,
                "ready": index != 0,
                "observed_at": observed_at,
                "error": None if index else "Simulated allocation failure",
                "device_state": "STANDBY" if index else "IDLE",
                "pin": None,
                "fence_reason": None,
                "external_busy_until": None,
            }
            for index in range(_DEMO_LOCAL_GPUS)
        ],
    }


def _demo_queue() -> QueueSnapshot:
    now = time.time()
    return {
        "entries": [
            {
                "id": "demo-queue-1",
                "user": "alice",
                "actual_user": "alice",
                "role": "judge",
                "priority": 100,
                "requested_count": 4,
                "allocated_gpus": [0, 1],
                "reservation_type": "run",
                "note": "Training large model",
                "enqueue_time": now - 330,
                "last_heartbeat": now,
            },
            {
                "id": "demo-queue-2",
                "user": "bob",
                "actual_user": "bob",
                "role": "agent",
                "priority": 50,
                "requested_count": 2,
                "allocated_gpus": [],
                "reservation_type": "manual",
                "note": "Inference testing",
                "enqueue_time": now - 135,
                "last_heartbeat": now,
            },
        ],
        "total_waiting": 2,
        "total_gpus_requested": 6,
        "total_gpus_allocated": 2,
    }


def _plain_error(message: str, status: int) -> Response:
    return Response(
        message + "\n",
        status=status,
        mimetype="text/plain",
        headers={"X-Content-Type-Options": "nosniff"},
    )


def _host_wire(result: HostStatus, *, summarized: bool) -> dict[str, object]:
    answer: dict[str, object] = {"host": result.host}
    if result.error is not None:
        answer["error"] = result.error
        return answer
    devices = result.devices or []
    if devices:
        answer["statuses"] = [http_device(device) for device in devices]
    if summarized:
        answer["summary"] = summarize_host(devices, web=True)
    return answer


def _days(value: str) -> int:
    if len(value) < 22 and re.fullmatch(r"[+-]?[0-9]+", value):
        days = int(value)
        if 0 < days <= (2**63 - 1):
            return days
    return 30


def create_app(
    fetch: Fetch,
    *,
    remote_hosts: tuple[str, ...] = (),
    demo: bool = False,
    threshold: int | None = None,
) -> Flask:
    """Expose the dashboard HTTP API over a supplied service client.

    Parameters
    ----------
    fetch
        Local service request callback.
    remote_hosts
        SSH aliases that the dashboard can select.
    demo
        Serve simulated data without contacting the local service or SSH.
    threshold
        Optional device memory threshold for live snapshots.
    """
    app = Flask(__name__)
    remotes = tuple(dict.fromkeys(host for host in remote_hosts if host != "localhost"))

    def local_devices() -> list[DeviceStatus]:
        return _demo_status() if demo else local_status(fetch, threshold)

    def remote_devices(host: str) -> list[DeviceStatus]:
        if host not in remotes:
            raise RemoteError(f"host {host!r} is not configured")
        return _demo_status(host) if demo else remote_status(host)

    def host_result(host: str) -> HostStatus:
        try:
            devices = local_devices() if host == "localhost" else remote_devices(host)
        except ServiceUnavailable:
            return HostStatus(host, error=_LOCAL_UNAVAILABLE)
        except (ServiceError, RemoteError) as exc:
            return HostStatus(host, error=str(exc))
        return HostStatus(host, devices)

    @app.get("/")
    def index() -> str:
        return render_template(
            "dashboard.html",
            hostname=socket.gethostname(),
            multi_host=bool(remotes),
            demo=demo,
        )

    @app.get("/api/hosts")
    def hosts() -> Response:
        catalog = [{"name": host, "is_local": False} for host in remotes]
        if demo or _local_available(fetch):
            catalog.insert(0, {"name": "localhost", "is_local": True})
        return jsonify(catalog or None)

    @app.get("/api/status")
    def status() -> Response:
        try:
            return jsonify([http_device(device) for device in local_devices()])
        except ServiceUnavailable:
            return _plain_error(_LOCAL_UNAVAILABLE, 503)
        except ServiceError as exc:
            return _plain_error(f"Failed to get GPU status: {exc}", 500)

    @app.get("/api/pool")
    def pool_status() -> Response:
        if request.args.get("host", "") not in ("", "localhost"):
            return _plain_error("Pool status is available only for localhost", 400)
        try:
            return jsonify(_demo_pool() if demo else fetch("pool_status"))
        except ServiceUnavailable:
            return _plain_error(_LOCAL_UNAVAILABLE, 503)
        except ServiceError as exc:
            return _plain_error(f"Failed to get pool status: {exc}", 500)

    @app.get("/api/hosts/status")
    def hosts_status() -> Response:
        if selected := request.args.get("host"):
            return jsonify(_host_wire(host_result(selected), summarized=False))
        results = []
        if demo or _local_available(fetch):
            results.append(host_result("localhost"))
        if demo:
            results.extend(host_result(host) for host in remotes)
        else:
            results.extend(remote_results(remotes))
        return jsonify(
            [_host_wire(result, summarized=True) for result in results] or None
        )

    @app.get("/api/report")
    def report() -> Response:
        days = _days(request.args.get("days", ""))
        selected = request.args.get("host", "localhost") or "localhost"
        if selected != "localhost" and selected not in remotes:
            return _plain_error(f"host {selected!r} is not configured", 400)
        if demo:
            snapshot: ReportSnapshot = {
                "history": [
                    {
                        "user": "alice",
                        "duration_seconds": 10800,
                        "reservation_type": "run",
                        "role": "judge",
                        "quality": "good",
                    },
                    {
                        "user": "bob",
                        "duration_seconds": 7200,
                        "reservation_type": "manual",
                        "role": "agent",
                        "quality": "good",
                    },
                ],
                "devices": _demo_status(selected),
                "now": time.time(),
                "days": days,
            }
            return jsonify(usage_report(snapshot, web=True))
        if selected != "localhost":
            try:
                return jsonify(remote_report(selected, days))
            except RemoteError as exc:
                return _plain_error(f"Failed to get report from {selected}: {exc}", 500)
        try:
            args = {} if threshold is None else {"threshold": threshold}
            raw = fetch("report", days=days, **args)
            return jsonify(usage_report(cast(ReportSnapshot, raw), web=True))
        except ServiceUnavailable:
            return _plain_error(_LOCAL_UNAVAILABLE, 503)
        except ServiceError as exc:
            return _plain_error(f"Failed to get usage report: {exc}", 500)

    @app.get("/api/queue")
    def queue() -> Response:
        try:
            raw = _demo_queue() if demo else cast(QueueSnapshot, fetch("queue"))
            return jsonify(http_queue(raw))
        except ServiceUnavailable:
            return _plain_error(_LOCAL_UNAVAILABLE, 503)
        except ServiceError as exc:
            return _plain_error(f"Failed to get queue status: {exc}", 500)

    return app


def serve(
    fetch: Fetch,
    *,
    remote_hosts: tuple[str, ...],
    host: str,
    port: int,
    demo: bool,
    threshold: int | None,
) -> None:
    """Start the dashboard and block until the web server exits.

    Parameters
    ----------
    fetch
        Local service request callback.
    remote_hosts
        Configured SSH aliases for monitoring.
    host
        Address on which the web server listens.
    port
        Port on which the web server listens.
    demo
        Display simulated devices, pool, queue, and reports.
    threshold
        Optional memory threshold for local device observations.
    """
    if not demo:
        try:
            fetch("health")
        except ServiceUnavailable:
            if not remote_hosts:
                raise
            click.echo(
                "Warning: local service unavailable, showing remote hosts only",
                err=True,
            )
    else:
        click.echo("Starting web server in DEMO mode")
    app = create_app(fetch, remote_hosts=remote_hosts, demo=demo, threshold=threshold)
    click.echo(f"Starting web server on http://{host}:{port}")
    waitress_serve(app, host=host, port=port)
