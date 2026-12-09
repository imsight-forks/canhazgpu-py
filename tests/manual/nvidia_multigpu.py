"""Qualify a real dual-GPU run on two explicitly selected idle NVIDIA cards."""

from __future__ import annotations

import argparse
import csv
import ctypes
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from uuid import UUID

_IDLE_MIB = 32
_ALLOCATION_MIB = 16


def _query(
    kind: str, fields: str, *, executable: str = "nvidia-smi"
) -> list[list[str]]:
    result = subprocess.run(
        [executable, f"--query-{kind}={fields}", "--format=csv,noheader,nounits"],
        check=True,
        capture_output=True,
        text=True,
        timeout=10,
    )
    return [
        [value.strip() for value in row]
        for row in csv.reader(result.stdout.splitlines())
    ]


def _cuda_worker(
    directory: Path,
    *,
    hold_timeout: float = 25,
    expected_uuids: tuple[str, ...] | None = None,
) -> None:
    cuda = ctypes.CDLL("libcuda.so.1")
    cuda.cuInit.argtypes = [ctypes.c_uint]
    cuda.cuDeviceGetCount.argtypes = [ctypes.POINTER(ctypes.c_int)]
    cuda.cuDeviceGet.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int]
    cuda.cuDeviceGetUuid.argtypes = [ctypes.c_void_p, ctypes.c_int]
    cuda.cuCtxCreate_v2.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_uint,
        ctypes.c_int,
    ]
    cuda.cuMemAlloc_v2.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t]
    cuda.cuCtxDestroy_v2.argtypes = [ctypes.c_void_p]

    def call(name: str, *values: object) -> None:
        code: int = getattr(cuda, name)(*values)
        if code != 0:
            raise RuntimeError(f"{name} returned CUDA error {code}")

    call("cuInit", 0)
    count = ctypes.c_int()
    call("cuDeviceGetCount", ctypes.byref(count))
    if count.value != 2:
        raise RuntimeError(f"Expected two visible CUDA devices, got {count.value}")

    devices: list[int] = []
    uuids: list[str] = []
    for index in range(count.value):
        device = ctypes.c_int()
        call("cuDeviceGet", ctypes.byref(device), index)
        uuid = ctypes.create_string_buffer(16)
        call("cuDeviceGetUuid", ctypes.byref(uuid), device)
        devices.append(device.value)
        uuids.append(f"GPU-{UUID(bytes=uuid.raw)}")
    if expected_uuids is not None and tuple(uuids) != expected_uuids:
        raise RuntimeError(f"Unexpected CUDA device UUIDs: {uuids}")

    contexts: list[ctypes.c_void_p] = []
    try:
        for ordinal in devices:
            context = ctypes.c_void_p()
            call("cuCtxCreate_v2", ctypes.byref(context), 0, ordinal)
            contexts.append(context)
            pointer = ctypes.c_uint64()
            call("cuMemAlloc_v2", ctypes.byref(pointer), _ALLOCATION_MIB * 1024**2)

        staged = directory / "ready.tmp"
        staged.write_text(
            json.dumps(
                {
                    "pid": os.getpid(),
                    "visible": os.environ["CUDA_VISIBLE_DEVICES"],
                    "uuids": uuids,
                }
            ),
            encoding="utf-8",
        )
        staged.replace(directory / "ready.json")
        deadline = time.monotonic() + hold_timeout
        while not (directory / "exit").exists():
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    "The qualification runner did not acknowledge GPU occupancy"
                )
            time.sleep(0.1)
    finally:
        for context in reversed(contexts):
            call("cuCtxDestroy_v2", context)


def _qualify(executable: str, ids: list[int], directory: Path) -> dict[str, Any]:
    inventory = {
        int(index): (uuid, name, int(memory), int(util), driver)
        for index, uuid, name, memory, util, driver in _query(
            "gpu", "index,uuid,name,memory.used,utilization.gpu,driver_version"
        )
    }
    processes = _query("compute-apps", "gpu_uuid,pid,used_gpu_memory")
    busy = {row[0] for row in processes}
    if not all(
        gpu in inventory
        and inventory[gpu][2] <= _IDLE_MIB
        and inventory[gpu][3] == 0
        and inventory[gpu][0] not in busy
        for gpu in ids
    ):
        raise RuntimeError(f"Select two idle visible NVIDIA GPUs. Requested {ids}.")

    config = directory / "blank.yaml"
    config.write_text("{}\n", encoding="utf-8")
    control = [
        executable,
        "--config",
        str(config),
        "--socket",
        str(directory / "control.sock"),
    ]
    start = [
        *control,
        "service",
        "start",
        "--backend",
        "sqlite",
        "--no-foreground",
        "--db-path",
        str(directory / "state.sqlite3"),
        "--launch-path",
        str(directory / "launch.json"),
        "--log-path",
        str(directory / "allocator.log"),
        "--memory-threshold",
        str(_IDLE_MIB),
    ]
    subprocess.run(start, check=True, capture_output=True, text=True, timeout=25)
    process: subprocess.Popen[str] | None = None
    try:
        subprocess.run(
            [
                *control,
                "admin",
                "--gpus",
                str(max(inventory) + 1),
                "--provider",
                "nvidia",
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=15,
        )
        selected = ",".join(map(str, ids))
        # CUDA and nvidia-smi index the cards in PCI order on this host.
        process = subprocess.Popen(
            [
                *control,
                "run",
                "--nonblock",
                "--gpu-ids",
                selected,
                "--",
                sys.executable,
                str(Path(__file__).resolve()),
                "--worker",
                str(directory),
            ],
            env={**os.environ, "CUDA_DEVICE_ORDER": "PCI_BUS_ID"},
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        marker = directory / "ready.json"
        deadline = time.monotonic() + 20
        while not marker.exists():
            if process.poll() is not None:
                stdout, stderr = process.communicate()
                raise RuntimeError(
                    f"CUDA workload exited before readiness\n{stdout}{stderr}"
                )
            if time.monotonic() >= deadline:
                raise TimeoutError("CUDA workload did not become ready")
            time.sleep(0.1)

        receipt: dict[str, Any] = json.loads(marker.read_text(encoding="utf-8"))
        expected = {inventory[gpu][0] for gpu in ids}
        assert receipt["visible"] == selected, receipt
        assert set(receipt["uuids"]) == expected, receipt
        assert receipt["pid"] == process.pid, receipt
        observed = {
            uuid: int(memory)
            for uuid, pid, memory in _query(
                "compute-apps", "gpu_uuid,pid,used_gpu_memory"
            )
            if int(pid) == process.pid
        }
        assert (
            set(observed) == expected and min(observed.values()) >= _ALLOCATION_MIB
        ), observed

        def statuses() -> dict[int, str]:
            output = subprocess.check_output(
                [*control, "status", "--json"],
                text=True,
                timeout=15,
            )
            return {row["gpu_id"]: row["status"] for row in json.loads(output)}

        active = statuses()
        assert all(active[gpu] == "IN_USE" for gpu in ids), active
        (directory / "exit").touch()
        stdout, stderr = process.communicate(timeout=15)
        assert process.returncode == 0, (stdout, stderr)

        deadline = time.monotonic() + 15
        while True:
            final = statuses()
            if all(final[gpu] == "AVAILABLE" for gpu in ids):
                break
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Expected released GPUs {ids}. Observed {final}.")
            time.sleep(0.1)
        return {
            "gpus": [
                {
                    "index": gpu,
                    "model": inventory[gpu][1],
                    "driver": inventory[gpu][4],
                    "observed_process_mib": observed[inventory[gpu][0]],
                }
                for gpu in ids
            ],
            "cuda_visible_devices": receipt["visible"],
            "status_during_run": [active[gpu] for gpu in ids],
            "status_after_exit": [final[gpu] for gpu in ids],
            "python": platform.python_version(),
            "architecture": platform.machine(),
        }
    finally:
        if process is not None and process.poll() is None:
            (directory / "exit").touch()
            try:
                process.communicate(timeout=5)
            except subprocess.TimeoutExpired:
                process.terminate()
                try:
                    process.communicate(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.communicate(timeout=5)
        subprocess.run(
            [*control, "service", "stop"],
            check=True,
            capture_output=True,
            text=True,
            timeout=15,
        )


def main() -> None:
    """Run the qualification or start its internal CUDA workload."""
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--gpu-ids", nargs=2, type=int, metavar=("FIRST", "SECOND"))
    mode.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--executable", default="canhazgpu-py")
    args = parser.parse_args()
    if args.worker is not None:
        _cuda_worker(args.worker)
        return
    if len(set(args.gpu_ids)) != 2 or min(args.gpu_ids) < 0:
        parser.error("--gpu-ids needs two distinct nonnegative GPU indices")
    with TemporaryDirectory(prefix="canhazgpu-nvidia-") as temp:
        receipt = _qualify(args.executable, sorted(args.gpu_ids), Path(temp))
        print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
