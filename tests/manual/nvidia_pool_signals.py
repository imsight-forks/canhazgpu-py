"""Qualify pool VRAM signals on two explicitly selected idle NVIDIA cards."""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import shlex
import shutil
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, cast
from uuid import UUID

from nvidia_multigpu import _ALLOCATION_MIB, _IDLE_MIB, _cuda_worker, _query

if TYPE_CHECKING:
    from canhazgpu.pools import PoolStatus

_MIB = 1024**2
_INITIAL_MIB = 512
_GROWN_MIB = 768
_SHRUNK_MIB = 256
_SAMPLE_MARGIN_MIB = 16
_SAMPLE_TIMEOUT = 30
_GPU_QUERY = (
    "--query-gpu=index,gpu_uuid,name,memory.used",
    "--format=csv,noheader,nounits",
)
_PROCESS_QUERY = (
    "--query-compute-apps=pid,process_name,gpu_uuid,used_memory",
    "--format=csv,noheader",
)


@dataclass(frozen=True)
class _Device:
    index: int
    uuid: str
    model: str
    driver: str
    total_mib: int
    baseline_mib: int


def _run(
    arguments: list[str],
    *,
    env: dict[str, str] | None = None,
    timeout: float = _SAMPLE_TIMEOUT,
) -> str:
    result = subprocess.run(
        arguments, check=False, env=env, capture_output=True, text=True, timeout=timeout
    )
    if result.returncode:
        raise RuntimeError(
            f"{shlex.join(arguments)} exited with {result.returncode}\n"
            f"{result.stdout}{result.stderr}"
        )
    return result.stdout


def _smi_adapter(config_path: Path, arguments: tuple[str, ...]) -> None:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if arguments not in (("--help",), _GPU_QUERY, _PROCESS_QUERY):
        raise RuntimeError(f"Unsupported NVIDIA telemetry query: {arguments}")
    output = _run([config["executable"], *arguments], timeout=7)
    if arguments == ("--help",):
        sys.stdout.write(output)
        return
    indices = {uuid: index for index, uuid in enumerate(config["uuids"])}
    writer = csv.writer(sys.stdout, lineterminator="\n")
    for row in csv.reader(output.splitlines()):
        values = [value.strip() for value in row]
        if arguments == _GPU_QUERY and len(values) == 4 and values[1] in indices:
            writer.writerow([indices[values[1]], *values[1:]])
        elif arguments == _PROCESS_QUERY and len(values) == 4 and values[2] in indices:
            writer.writerow(values)


def _selected_devices(smi: str, indices: list[int]) -> list[_Device]:
    inventory = {
        int(index): (uuid, name, driver, used, utilization, capacity)
        for index, uuid, name, driver, used, utilization, capacity in _query(
            "gpu",
            "index,uuid,name,driver_version,memory.used,utilization.gpu,memory.total",
            executable=smi,
        )
    }
    busy = {uuid for uuid, _ in _query("compute-apps", "gpu_uuid,pid", executable=smi)}
    selected = []
    for index in indices:
        if index not in inventory:
            raise RuntimeError(f"NVIDIA GPU {index} is not visible")
        uuid, name, driver, used, utilization, capacity = inventory[index]
        if not uuid.startswith("GPU-") or str(UUID(uuid[4:])) != uuid[4:].lower():
            raise RuntimeError(f"GPU {index} has an invalid physical UUID: {uuid}")
        if int(used) > _IDLE_MIB or int(utilization) != 0 or uuid in busy:
            raise RuntimeError(f"GPU {index} ({uuid}) is not idle")
        if int(capacity) < 2 * _GROWN_MIB:
            raise RuntimeError(f"GPU {index} ({uuid}) has insufficient test capacity")
        selected.append(_Device(index, uuid, name, driver, int(capacity), int(used)))
    return selected


def _wait_for[T](
    read: Callable[[], T], ready: Callable[[T], bool], description: str
) -> T:
    deadline = time.monotonic() + _SAMPLE_TIMEOUT
    current = read()
    while not ready(current):
        if time.monotonic() >= deadline:
            raise TimeoutError(
                f"Timed out waiting for {description}. Observed {current}"
            )
        time.sleep(0.2)
        current = read()
    return current


def _actual_bytes(snapshot: PoolStatus, uuids: list[str]) -> dict[str, int]:
    members = [(row["gpu_id"], row["uuid"]) for row in snapshot["devices"]]
    result = {
        device["uuid"]: device["actual_signal_bytes"] for device in snapshot["devices"]
    }
    if members != list(enumerate(uuids)) or any(
        size is None for size in result.values()
    ):
        raise RuntimeError(
            f"Signal observation did not match the selected GPUs: {snapshot}"
        )
    return cast(dict[str, int], result)


def _release_worker(worker: subprocess.Popen[str], directory: Path) -> None:
    (directory / "exit").touch()
    try:
        output, errors = worker.communicate(timeout=10)
    except subprocess.TimeoutExpired:
        worker.kill()
        worker.communicate(timeout=5)
        raise
    if worker.returncode:
        raise RuntimeError(
            f"CUDA client exited with {worker.returncode}\n{output}{errors}"
        )


def _qualify(
    executable: str, smi: str, indices: list[int], directory: Path
) -> dict[str, object]:
    selected = _selected_devices(smi, indices)
    uuids = [device.uuid for device in selected]
    if len(set(uuids)) != 2:
        raise RuntimeError("The selected indices must map to two physical GPU UUIDs")
    baseline = {device.uuid: device.baseline_mib for device in selected}
    script = Path(__file__).resolve()
    config = directory / "blank.yaml"
    config.write_text("{}\n", encoding="utf-8")
    adapter_config = directory / "telemetry.json"
    adapter_config.write_text(
        json.dumps({"executable": smi, "uuids": uuids}), encoding="utf-8"
    )
    adapter = directory / "nvidia-smi"
    command = shlex.join(
        [sys.executable, str(script), "--smi-adapter", str(adapter_config)]
    )
    adapter.write_text(f'#!/bin/sh\nexec {command} "$@"\n', encoding="utf-8")
    adapter.chmod(0o700)

    env = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith("CANHAZGPU_PY_")
    }
    env.update(
        PATH=str(directory) + os.pathsep + os.environ.get("PATH", os.defpath),
        CUDA_VISIBLE_DEVICES=",".join(uuids),
    )
    control = [
        executable,
        "--config",
        str(config),
        "--socket",
        str(directory / "control.sock"),
        "--launch-path",
        str(directory / "launch.json"),
    ]

    def invoke(*arguments: str) -> str:
        return _run([*control, *arguments], env=env, timeout=45)

    def pool(operation: str = "status", *arguments: str) -> PoolStatus:
        if operation != "status":
            invoke("pool", operation, *arguments)
        return cast("PoolStatus", json.loads(invoke("pool", "status", "--json")))

    def active(requested_mib: int) -> PoolStatus:
        result = _wait_for(
            pool,
            lambda snapshot: (
                snapshot["phase"] == "active"
                and snapshot["requested_signal_bytes"] == requested_mib * _MIB
            ),
            f"active {requested_mib} MiB signals",
        )
        assert all(row["ready"] for row in result["devices"]), result
        assert min(_actual_bytes(result, uuids).values()) >= requested_mib * _MIB, (
            result
        )
        return result

    def gpu_memory() -> dict[str, int]:
        return {
            uuid: int(used)
            for uuid, used in _query("gpu", "uuid,memory.used", executable=smi)
            if uuid in uuids
        }

    samples = {"baseline": baseline}
    snapshots: dict[str, PoolStatus] = {}

    def measure(
        name: str, reference: dict[str, int], signal_delta: dict[str, int]
    ) -> None:
        expected = {
            uuid: reference[uuid] + signal_delta[uuid] // _MIB for uuid in uuids
        }
        samples[name] = _wait_for(
            gpu_memory,
            lambda sample: (
                set(sample) == set(uuids)
                and all(
                    abs(sample[uuid] - expected[uuid]) <= _SAMPLE_MARGIN_MIB
                    for uuid in uuids
                )
            ),
            name,
        )
        print(f"Verified GPU telemetry for {name}", file=sys.stderr, flush=True)

    client_dir = directory / "client"
    client_dir.mkdir()
    client: subprocess.Popen[str] | None = None
    service_launched = False
    try:
        launched = invoke(
            "service",
            "start",
            "--backend",
            "sqlite",
            "--db-path",
            str(directory / "state.sqlite3"),
            "--log-path",
            str(directory / "allocator.log"),
            "--memory-threshold",
            str(_IDLE_MIB),
        )
        service_launched = True
        first_service = json.loads(launched)
        fresh = _selected_devices(smi, indices)
        assert [device.uuid for device in fresh] == uuids, fresh
        created = pool(
            "create",
            "--provider",
            "nvidia",
            "--gpus",
            "2",
            "--signal-vram",
            f"{_INITIAL_MIB}MiB",
        )
        assert created["phase"] == "stopped", created
        pool("start")
        snapshots["initial"] = active(_INITIAL_MIB)
        initial_bytes = _actual_bytes(snapshots["initial"], uuids)
        measure("initial", baseline, initial_bytes)
        reservation = invoke(
            "reserve", "--gpu-ids", "0,1", "--duration", "10m", "--nonblock", "--short"
        )
        assert reservation.strip() == "0,1", reservation

        client = process = subprocess.Popen(
            [sys.executable, str(script), "--worker", str(client_dir)],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        marker = client_dir / "ready.json"
        _wait_for(
            lambda: marker.exists() or process.poll() is not None,
            bool,
            "CUDA client readiness",
        )
        if process.poll() is not None:
            output, errors = process.communicate()
            raise RuntimeError(f"CUDA client exited before readiness\n{output}{errors}")
        client_identity = json.loads(marker.read_text(encoding="utf-8"))
        assert client_identity["pid"] == process.pid, client_identity
        assert client_identity["visible"] == ",".join(uuids), client_identity
        assert client_identity["uuids"] == uuids, client_identity

        def client_memory() -> dict[str, int]:
            return {
                uuid: int(used)
                for uuid, pid, used in _query(
                    "compute-apps", "gpu_uuid,pid,used_gpu_memory", executable=smi
                )
                if int(pid) == process.pid and uuid in uuids
            }

        initial_client = _wait_for(
            client_memory,
            lambda data: (
                set(data) == set(uuids) and min(data.values()) >= _ALLOCATION_MIB
            ),
            "independent client VRAM on both GPUs",
        )
        samples["initial_with_client"] = gpu_memory()

        pool("set", "--signal-vram", f"{_GROWN_MIB}MiB")
        snapshots["grown"] = active(_GROWN_MIB)
        grown_bytes = _actual_bytes(snapshots["grown"], uuids)
        measure(
            "grown",
            samples["initial_with_client"],
            {uuid: grown_bytes[uuid] - initial_bytes[uuid] for uuid in uuids},
        )
        assert client_memory() == initial_client

        pool("set", "--signal-vram", f"{_SHRUNK_MIB}MiB")
        snapshots["shrunk"] = active(_SHRUNK_MIB)
        shrunk_bytes = _actual_bytes(snapshots["shrunk"], uuids)
        assert all(
            shrunk_bytes[uuid] < initial_bytes[uuid] < grown_bytes[uuid]
            for uuid in uuids
        )
        measure(
            "shrunk",
            samples["grown"],
            {uuid: shrunk_bytes[uuid] - grown_bytes[uuid] for uuid in uuids},
        )
        assert client_memory() == initial_client

        oversized_mib = max(device.total_mib for device in selected) + 1024
        pool("set", "--signal-vram", f"{oversized_mib}MiB")
        failed = _wait_for(
            pool,
            lambda snapshot: (
                snapshot["phase"] == "degraded"
                and snapshot["requested_signal_bytes"] == oversized_mib * _MIB
                and len(snapshot["devices"]) == len(uuids)
                and all(
                    not row["ready"] and "exceeds the capacity" in (row["error"] or "")
                    for row in snapshot["devices"]
                )
            ),
            "capacity rejection on both GPUs",
        )
        snapshots["capacity_rejected"] = failed
        assert _actual_bytes(failed, uuids) == shrunk_bytes, failed
        measure("failed_growth", samples["shrunk"], dict.fromkeys(uuids, 0))
        assert client_memory() == initial_client

        pool("set", "--signal-vram", f"{_SHRUNK_MIB}MiB")
        before_restart = active(_SHRUNK_MIB)
        assert _actual_bytes(before_restart, uuids) == shrunk_bytes
        released = {uuid: -size for uuid, size in shrunk_bytes.items()}
        invoke("service", "stop")
        measure("service_stopped", samples["shrunk"], released)
        assert client_memory() == initial_client
        next_service = json.loads(invoke("service", "restart"))
        assert next_service["instance"] != first_service["instance"]
        restarted = snapshots["restarted"] = active(_SHRUNK_MIB)
        assert restarted["revision"] == before_restart["revision"], restarted
        assert _actual_bytes(restarted, uuids) == shrunk_bytes, restarted
        measure("service_restarted", samples["service_stopped"], shrunk_bytes)
        assert client_memory() == initial_client

        draining = snapshots["draining"] = pool("stop")
        assert (
            draining["phase"] == "draining" and draining["draining_reservations"] == 1
        ), draining
        assert _actual_bytes(draining, uuids) == shrunk_bytes, draining
        invoke("release", "--gpu-ids", "0,1")
        stopped = snapshots["stopped"] = _wait_for(
            pool, lambda snapshot: snapshot["phase"] == "stopped", "pool drain"
        )
        assert [row["actual_signal_bytes"] for row in stopped["devices"]] == [0, 0], (
            stopped
        )
        assert not stopped["cleanup_errors"], stopped
        measure("pool_drained", samples["service_restarted"], released)
        assert client_memory() == initial_client
        deleted = pool("delete")
        assert deleted["phase"] == "absent", deleted
        client = None
        _release_worker(process, client_dir)
        invoke("service", "stop")
        service_launched = False
        samples["final"] = _wait_for(
            gpu_memory,
            lambda sample: (
                set(sample) == set(uuids)
                and all(sample[uuid] <= baseline[uuid] + 1 for uuid in uuids)
            ),
            "idle GPU baseline",
        )
        assert not client_memory()
        return {
            "architecture": platform.machine(),
            "python": platform.python_version(),
            "canhazgpu": invoke("--version").strip(),
            "devices": [asdict(device) for device in selected],
            "uuid_order": uuids,
            "client_memory_mib": initial_client,
            "snapshots": snapshots,
            "device_memory_mib": samples,
        }
    finally:
        try:
            if client is not None:
                _release_worker(client, client_dir)
        finally:
            if service_launched and json.loads(invoke("service", "status"))["running"]:
                invoke("service", "stop")


def main() -> None:
    """Run the qualification or its internal worker and telemetry modes."""
    if len(sys.argv) >= 3 and sys.argv[1] == "--smi-adapter":
        _smi_adapter(Path(sys.argv[2]), tuple(sys.argv[3:]))
        return
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--gpu-ids", nargs=2, type=int, metavar=("FIRST", "SECOND"))
    mode.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--executable", default="canhazgpu-py")
    args = parser.parse_args()
    if args.worker is not None:
        _cuda_worker(
            args.worker,
            hold_timeout=8 * _SAMPLE_TIMEOUT,
            expected_uuids=tuple(os.environ["CUDA_VISIBLE_DEVICES"].split(",")),
        )
        return
    if len(set(args.gpu_ids)) != 2 or min(args.gpu_ids) < 0:
        parser.error("--gpu-ids needs two distinct nonnegative GPU indices")
    smi = shutil.which("nvidia-smi")
    executable = shutil.which(args.executable)
    if not smi or not executable:
        parser.error("Install nvidia-smi and the canhazgpu-py wheel before qualifying")
    with TemporaryDirectory(prefix="chg-signals-") as temp:
        receipt = _qualify(
            os.path.abspath(executable),
            os.path.abspath(smi),
            args.gpu_ids,
            Path(temp),
        )
        print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
