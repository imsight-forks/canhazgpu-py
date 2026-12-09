"""Qualify shared-host GPU arbiter behaviors on two explicitly selected idle NVIDIA GPUs.

Exercises UUID-first standby signaling, atomic ``clean_vram`` handoff and
restore, external-takeover signal yield and standby migration, non-interrupting
mid-run ``"degraded"`` recording, and ``find_another_gpu`` post-run retry
strictly scoped to the two selected physical GPU UUIDs.
"""

from __future__ import annotations

import argparse
import csv
import ctypes
import json
import os
import platform
import shlex
import shutil
import signal
import subprocess
import sys
import time
from collections.abc import Callable
from contextlib import suppress
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from uuid import UUID

_MIB = 1024**2
_STRICT_IDLE_MIB = 4
_SIGNAL_MIB = 512
_SAMPLE_MARGIN_MIB = 24
_WORKER_ALLOC_MIB = 32
_FOREIGN_ALLOC_MIB = 64
_WAIT_TIMEOUT = 45.0


@dataclass(frozen=True)
class _Device:
    index: int
    uuid: str
    model: str
    driver: str
    total_mib: int
    baseline_mib: int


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
        if row
    ]


def _run(
    arguments: list[str],
    *,
    env: dict[str, str] | None = None,
    timeout: float = _WAIT_TIMEOUT,
) -> str:
    result = subprocess.run(
        arguments,
        check=False,
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    if result.returncode:
        raise RuntimeError(
            f"{shlex.join(arguments)} exited with {result.returncode}\n"
            f"{result.stdout}{result.stderr}"
        )
    return result.stdout


def _wait_for[T](
    read: Callable[[], T],
    ready: Callable[[T], bool],
    description: str,
    *,
    timeout: float = _WAIT_TIMEOUT,
    interval: float = 0.25,
) -> T:
    deadline = time.monotonic() + timeout
    current = read()
    while not ready(current):
        if time.monotonic() >= deadline:
            raise TimeoutError(
                f"Timed out waiting for {description}. Observed: {current}"
            )
        time.sleep(interval)
        current = read()
    return current


def _selected_devices(smi: str, indices: list[int]) -> list[_Device]:
    inventory = {
        int(index): (uuid, name, driver, int(used), int(util), int(capacity))
        for index, uuid, name, driver, used, util, capacity in _query(
            "gpu",
            "index,uuid,name,driver_version,memory.used,utilization.gpu,memory.total",
            executable=smi,
        )
    }
    busy = {uuid for uuid, _ in _query("compute-apps", "gpu_uuid,pid", executable=smi)}
    selected: list[_Device] = []
    for index in indices:
        if index not in inventory:
            raise RuntimeError(f"NVIDIA GPU {index} is not visible")
        uuid, name, driver, used, util, capacity = inventory[index]
        if not uuid.startswith("GPU-") or str(UUID(uuid[4:])) != uuid[4:].lower():
            raise RuntimeError(f"GPU {index} has an invalid physical UUID: {uuid}")
        if used > _STRICT_IDLE_MIB or util != 0 or uuid in busy:
            raise RuntimeError(
                f"GPU {index} ({uuid}) is not strictly idle "
                f"(memory={used} MiB, util={util}%, busy={uuid in busy})"
            )
        if capacity < 4 * _SIGNAL_MIB:
            raise RuntimeError(f"GPU {index} ({uuid}) has insufficient VRAM capacity")
        selected.append(_Device(index, uuid, name, driver, capacity, used))
    return selected


def _open_single_gpu_context(
    alloc_mib: int,
) -> tuple[ctypes.CDLL, ctypes.c_void_p, str]:
    cuda = ctypes.CDLL("libcuda.so.1")
    cuda.cuInit.argtypes = [ctypes.c_uint]
    cuda.cuDeviceGetCount.argtypes = [ctypes.POINTER(ctypes.c_int)]
    cuda.cuDeviceGet.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int]
    cuda.cuDeviceGetUuid_v2.argtypes = [ctypes.c_void_p, ctypes.c_int]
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
    if count.value != 1:
        raise RuntimeError(f"Expected 1 visible CUDA device, got {count.value}")
    device = ctypes.c_int()
    call("cuDeviceGet", ctypes.byref(device), 0)
    raw_uuid = ctypes.create_string_buffer(16)
    call("cuDeviceGetUuid_v2", ctypes.byref(raw_uuid), device)
    gpu_uuid = f"GPU-{UUID(bytes=raw_uuid.raw)}"

    context = ctypes.c_void_p()
    call("cuCtxCreate_v2", ctypes.byref(context), 0, device.value)
    try:
        pointer = ctypes.c_uint64()
        call("cuMemAlloc_v2", ctypes.byref(pointer), alloc_mib * _MIB)
    except BaseException:
        call("cuCtxDestroy_v2", context)
        raise
    return cuda, context, gpu_uuid


def _cuda_holder(
    directory: Path,
    *,
    alloc_mib: int,
    prefix: str = "",
    hold_timeout: float = 35.0,
) -> None:
    """Hold one real CUDA context until the coordinator writes its exit marker."""
    received_signals: list[int] = []

    def _on_signal(signum: int, _frame: object) -> None:
        received_signals.append(signum)

    signal.signal(signal.SIGINT, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)

    cuda, context, gpu_uuid = _open_single_gpu_context(alloc_mib)
    ready_file = directory / f"{prefix}ready.json"
    exit_file = directory / f"{prefix}exit"
    try:
        staged = directory / f".{prefix}ready.tmp"
        staged.write_text(
            json.dumps(
                {
                    "pid": os.getpid(),
                    "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
                    "gpu_uuid": gpu_uuid,
                }
            ),
            encoding="utf-8",
        )
        staged.replace(ready_file)
        deadline = time.monotonic() + hold_timeout
        while not exit_file.exists():
            if received_signals:
                raise RuntimeError(
                    f"Workload unexpectedly received signal(s): {received_signals}"
                )
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Timed out waiting for exit marker {exit_file}")
            time.sleep(0.05)
    finally:
        cuda.cuCtxDestroy_v2(context)


def _retry_workload(directory: Path) -> None:
    """Increment an attempt counter and hold a CUDA context on the assigned GPU."""
    attempt = 1
    while True:
        claim_file = directory / f"attempt_{attempt}.claimed"
        try:
            fd = os.open(claim_file, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        except FileExistsError:
            attempt += 1
            continue
        os.close(fd)
        break
    _cuda_holder(
        directory,
        alloc_mib=_WORKER_ALLOC_MIB,
        prefix=f"attempt_{attempt}_",
        hold_timeout=40.0,
    )


def _stop_process(
    process: subprocess.Popen[str] | None,
    exit_marker: Path | None = None,
) -> tuple[str, str]:
    if process is None:
        return "", ""
    if exit_marker is not None:
        exit_marker.touch()
    try:
        stdout, stderr = process.communicate(timeout=15)
    except subprocess.TimeoutExpired:
        process.terminate()
        try:
            stdout, stderr = process.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            stdout, stderr = process.communicate(timeout=5)
    return stdout, stderr


def _qualify(
    executable: str, smi: str, indices: list[int], directory: Path
) -> dict[str, Any]:
    selected = _selected_devices(smi, sorted(indices))
    if len({dev.uuid for dev in selected}) != 2:
        raise RuntimeError("Selected GPU indices must resolve to two distinct UUIDs")
    gpu_a, gpu_b = selected[0], selected[1]
    uuids = [gpu_a.uuid, gpu_b.uuid]
    uuid_set = set(uuids)
    script = Path(__file__).resolve()

    blank_cfg = directory / "blank.yaml"
    blank_cfg.write_text("{}\n", encoding="utf-8")
    admin_sock = directory / "admin.sock"
    agent_sock = directory / "agent.sock"

    base_env = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith("CANHAZGPU_PY_")
    }
    base_env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"

    admin_cmd = [
        executable,
        "--config",
        str(blank_cfg),
        "--socket",
        str(admin_sock),
        "--launch-path",
        str(directory / "launch.json"),
    ]
    agent_cmd = [
        executable,
        "--config",
        str(blank_cfg),
        "--socket",
        str(agent_sock),
    ]

    def run_admin(*args: str, timeout: float = _WAIT_TIMEOUT) -> str:
        return _run([*admin_cmd, *args], env=base_env, timeout=timeout)

    def pool_status() -> dict[str, Any]:
        result: dict[str, Any] = json.loads(run_admin("pool", "status", "--json"))
        return result

    def device_statuses() -> dict[str, dict[str, Any]]:
        rows: list[dict[str, Any]] = json.loads(run_admin("status", "--json"))
        return {str(row["uuid"]): row for row in rows if row.get("uuid")}

    def gpu_telemetry() -> dict[str, dict[str, int]]:
        apps = _query("compute-apps", "gpu_uuid,pid,used_gpu_memory", executable=smi)
        pids_by_uuid: dict[str, list[int]] = {u: [] for u in uuids}
        for app_uuid, pid_str, _ in apps:
            if app_uuid in pids_by_uuid:
                pids_by_uuid[app_uuid].append(int(pid_str))
        result: dict[str, dict[str, int]] = {}
        for uuid, mem_str, util_str in _query(
            "gpu", "uuid,memory.used,utilization.gpu", executable=smi
        ):
            if uuid in uuid_set:
                result[uuid] = {
                    "memory_mib": int(mem_str),
                    "utilization_pct": int(util_str),
                    "pid_count": len(pids_by_uuid[uuid]),
                }
        return result

    def gpu_pids(target_uuid: str) -> list[int]:
        return [
            int(pid_str)
            for app_uuid, pid_str in _query(
                "compute-apps", "gpu_uuid,pid", executable=smi
            )
            if app_uuid == target_uuid
        ]

    def spawn_external(target_uuid: str, work_dir: Path) -> subprocess.Popen[str]:
        work_dir.mkdir(parents=True, exist_ok=True)
        holder_env = {**base_env, "CUDA_VISIBLE_DEVICES": target_uuid}
        return subprocess.Popen(
            [sys.executable, str(script), "--external-holder", str(work_dir)],
            env=holder_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )

    evidence: dict[str, Any] = {
        "host": platform.node(),
        "architecture": platform.machine(),
        "python": platform.python_version(),
        "selected_gpus": [asdict(gpu_a), asdict(gpu_b)],
        "checks": {},
    }

    service_started = False
    active_children: list[tuple[subprocess.Popen[str], Path | None]] = []

    try:
        start_out = run_admin(
            "service",
            "start",
            "--backend",
            "sqlite",
            "--db-path",
            str(directory / "state.sqlite3"),
            "--log-path",
            str(directory / "allocator.log"),
            "--client-socket",
            str(agent_sock),
            "--memory-threshold",
            "1024",
        )
        service_started = True
        evidence["service"] = json.loads(start_out)

        # ------------------------------------------------------------------
        # Check 1: UUID-first standby signaling (eligible=[A,B], standby=1, 512MiB)
        # ------------------------------------------------------------------
        run_admin(
            "pool",
            "create",
            "--provider",
            "nvidia",
            "--eligible-gpus",
            f"{gpu_a.uuid},{gpu_b.uuid}",
            "--standby-gpus",
            "1",
            "--signal-vram",
            f"{_SIGNAL_MIB}MiB",
        )
        run_admin("pool", "start")
        active_snap = _wait_for(
            pool_status,
            lambda snap: snap["phase"] == "active",
            "active standby pool on selected UUIDs",
        )
        spoof = subprocess.run(
            [*agent_cmd, "reserve", "--role", "judge", "--nonblock"],
            env=base_env,
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        assert spoof.returncode != 0 and "not authorized for role" in spoof.stderr, (
            spoof.stdout,
            spoof.stderr,
        )
        by_uuid = {row["uuid"]: row for row in active_snap["devices"]}
        assert set(by_uuid) == uuid_set, active_snap
        assert by_uuid[gpu_a.uuid]["device_state"] == "STANDBY", by_uuid
        assert (by_uuid[gpu_a.uuid]["actual_signal_bytes"] or 0) >= _SIGNAL_MIB * _MIB
        assert by_uuid[gpu_b.uuid]["device_state"] == "IDLE", by_uuid
        assert by_uuid[gpu_b.uuid]["actual_signal_bytes"] == 0, by_uuid

        standby_telem = _wait_for(
            gpu_telemetry,
            lambda t: (
                t[gpu_a.uuid]["memory_mib"]
                >= gpu_a.baseline_mib + _SIGNAL_MIB - _SAMPLE_MARGIN_MIB
                and t[gpu_b.uuid]["memory_mib"] <= _STRICT_IDLE_MIB
                and t[gpu_a.uuid]["pid_count"] == 0
                and t[gpu_b.uuid]["pid_count"] == 0
            ),
            "512 MiB standby signal visible only on GPU A in nvidia-smi",
        )
        evidence["checks"]["1_uuid_standby_signaling"] = {
            "passed": True,
            "pool_devices": by_uuid,
            "nvidia_smi": standby_telem,
        }
        print("Check 1 passed: UUID-first standby signaling", file=sys.stderr, flush=True)

        # ------------------------------------------------------------------
        # Check 2: clean_vram handoff (<= 4 MiB before grant) + restore on release
        # ------------------------------------------------------------------
        # Pin GPU A to role=judge so standby prioritization deterministically
        # restores the standby signal back onto GPU A after clean release.
        run_admin("pool", "pin", gpu_a.uuid, "--role", "judge")
        reserved_out = run_admin(
            "reserve",
            "--gpu-ids",
            str(gpu_a.index),
            "--role",
            "judge",
            "--clean-vram",
            "--idle-profile",
            "strict",
            "--duration",
            "2m",
            "--nonblock",
            "--short",
        )
        assert reserved_out.strip() == str(gpu_a.index), reserved_out
        clean_grant_telem = gpu_telemetry()
        assert clean_grant_telem[gpu_a.uuid]["memory_mib"] <= _STRICT_IDLE_MIB, (
            clean_grant_telem
        )
        assert clean_grant_telem[gpu_a.uuid]["utilization_pct"] == 0, clean_grant_telem
        assert clean_grant_telem[gpu_a.uuid]["pid_count"] == 0, clean_grant_telem
        during_clean = {row["uuid"]: row for row in pool_status()["devices"]}
        assert during_clean[gpu_a.uuid]["actual_signal_bytes"] == 0, during_clean

        run_admin("release", "--gpu-ids", str(gpu_a.index))
        restored_snap = _wait_for(
            pool_status,
            lambda snap: (
                snap["phase"] == "active"
                and any(
                    row["uuid"] == gpu_a.uuid
                    and row["device_state"] == "STANDBY"
                    and (row["actual_signal_bytes"] or 0) >= _SIGNAL_MIB * _MIB
                    for row in snap["devices"]
                )
            ),
            "standby signal restoration on GPU A after clean release",
        )
        restored_telem = _wait_for(
            gpu_telemetry,
            lambda t: (
                t[gpu_a.uuid]["memory_mib"]
                >= gpu_a.baseline_mib + _SIGNAL_MIB - _SAMPLE_MARGIN_MIB
            ),
            "restored 512 MiB VRAM on GPU A in nvidia-smi",
        )
        run_admin("pool", "unpin", gpu_a.uuid)
        evidence["checks"]["2_clean_vram_handoff_and_restore"] = {
            "passed": True,
            "during_grant_nvidia_smi": clean_grant_telem[gpu_a.uuid],
            "after_release_nvidia_smi": restored_telem[gpu_a.uuid],
            "restored_pool_phase": restored_snap["phase"],
        }
        print("Check 2 passed: clean_vram handoff & restore", file=sys.stderr, flush=True)

        # ------------------------------------------------------------------
        # Check 5: find_another_gpu post-run retry (attempt 1 degraded -> attempt 2 good)
        # Run while both GPUs are clean so no pre-wait is needed.
        # ------------------------------------------------------------------
        work2_dir = directory / "work_retry"
        work2_dir.mkdir()
        foreign2_dir = directory / "foreign_retry"
        retry_receipt_path = directory / "retry-receipt.json"

        run_retry = subprocess.Popen(
            [
                *agent_cmd,
                "run",
                "--gpus",
                "1",
                "--on-contention",
                "find_another_gpu",
                "--max-retries",
                "1",
                "--wait",
                "20s",
                "--receipt-path",
                str(retry_receipt_path),
                "--",
                sys.executable,
                str(script),
                "--retry-workload",
                str(work2_dir),
            ],
            env=base_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        active_children.append((run_retry, None))

        _wait_for(
            lambda: (work2_dir / "attempt_1_ready.json").exists()
            or run_retry.poll() is not None,
            bool,
            "attempt 1 workload readiness",
        )
        if run_retry.poll() is not None:
            out, err = run_retry.communicate()
            raise RuntimeError(f"Check 5 attempt 1 exited early:\n{out}{err}")
        attempt1_info = json.loads(
            (work2_dir / "attempt_1_ready.json").read_text(encoding="utf-8")
        )
        first_uuid = str(attempt1_info["gpu_uuid"])
        assert first_uuid in uuid_set, attempt1_info

        foreign2 = spawn_external(first_uuid, foreign2_dir)
        active_children.append((foreign2, foreign2_dir / "exit"))
        _wait_for(
            lambda: (foreign2_dir / "ready.json").exists() or foreign2.poll() is not None,
            bool,
            f"foreign CUDA process on {first_uuid}",
        )
        foreign2_info = json.loads(
            (foreign2_dir / "ready.json").read_text(encoding="utf-8")
        )
        _wait_for(
            lambda: set(gpu_pids(first_uuid)),
            lambda pids: {attempt1_info["pid"], foreign2_info["pid"]}.issubset(pids),
            f"both attempt 1 and foreign PIDs visible on {first_uuid}",
        )
        time.sleep(2.5)
        assert run_retry.poll() is None, (
            "Supervisor must not interrupt attempt 1 during contention"
        )

        (work2_dir / "attempt_1_exit").touch()
        _wait_for(
            lambda: (work2_dir / "attempt_2_ready.json").exists()
            or run_retry.poll() is not None,
            bool,
            "attempt 2 workload readiness on alternate GPU",
        )
        f2_out, f2_err = _stop_process(foreign2, foreign2_dir / "exit")
        assert foreign2.returncode == 0, (f2_out, f2_err)
        active_children.remove((foreign2, foreign2_dir / "exit"))

        if run_retry.poll() is not None:
            out, err = run_retry.communicate()
            raise RuntimeError(f"Check 5 exited before attempt 2 ready:\n{out}{err}")
        attempt2_info = json.loads(
            (work2_dir / "attempt_2_ready.json").read_text(encoding="utf-8")
        )
        second_uuid = str(attempt2_info["gpu_uuid"])
        assert second_uuid in uuid_set and second_uuid != first_uuid, (
            first_uuid,
            attempt2_info,
        )
        time.sleep(1.5)
        (work2_dir / "attempt_2_exit").touch()

        retry_out, retry_err = run_retry.communicate(timeout=20)
        assert run_retry.returncode == 0, (retry_out, retry_err)
        active_children.remove((run_retry, None))

        retry_receipt = json.loads(retry_receipt_path.read_text(encoding="utf-8"))
        assert len(retry_receipt["attempts"]) == 2, retry_receipt
        assert retry_receipt["attempts"][0]["quality"] == "degraded", retry_receipt
        assert retry_receipt["attempts"][0]["gpu_uuids"] == [first_uuid], retry_receipt
        assert retry_receipt["attempts"][1]["quality"] == "good", retry_receipt
        assert retry_receipt["attempts"][1]["gpu_uuids"] == [second_uuid], retry_receipt
        assert retry_receipt["quality"] == "good", retry_receipt
        assert retry_receipt["post_action"] == "find_another_gpu", retry_receipt
        assert retry_receipt["exit_code"] == 0, retry_receipt

        evidence["checks"]["5_find_another_gpu_retry"] = {
            "passed": True,
            "attempt_1_uuid": first_uuid,
            "attempt_2_uuid": second_uuid,
            "receipt": retry_receipt,
        }
        print(
            "Check 5 passed: find_another_gpu post-run retry",
            file=sys.stderr,
            flush=True,
        )

        # ------------------------------------------------------------------
        # Check 4: Non-interrupting mid-run "degraded" recording (--on-contention ignore)
        # Run immediately on the clean second GPU while first_uuid cools down.
        # ------------------------------------------------------------------
        ignore_gpu = gpu_b if second_uuid == gpu_b.uuid else gpu_a
        work1_dir = directory / "work_ignore"
        work1_dir.mkdir()
        foreign1_dir = directory / "foreign_ignore"
        ignore_receipt_path = directory / "ignore-receipt.json"

        run_ignore = subprocess.Popen(
            [
                *agent_cmd,
                "run",
                "--gpu-ids",
                str(ignore_gpu.index),
                "--on-contention",
                "ignore",
                "--receipt-path",
                str(ignore_receipt_path),
                "--",
                sys.executable,
                str(script),
                "--workload",
                str(work1_dir),
            ],
            env=base_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        active_children.append((run_ignore, work1_dir / "exit"))

        _wait_for(
            lambda: (work1_dir / "ready.json").exists() or run_ignore.poll() is not None,
            bool,
            f"supervised workload readiness on {ignore_gpu.uuid}",
        )
        if run_ignore.poll() is not None:
            out, err = run_ignore.communicate()
            raise RuntimeError(f"Check 4 workload exited early:\n{out}{err}")
        work1_info = json.loads((work1_dir / "ready.json").read_text(encoding="utf-8"))
        assert work1_info["gpu_uuid"] == ignore_gpu.uuid, work1_info

        foreign1 = spawn_external(ignore_gpu.uuid, foreign1_dir)
        active_children.append((foreign1, foreign1_dir / "exit"))
        _wait_for(
            lambda: (foreign1_dir / "ready.json").exists() or foreign1.poll() is not None,
            bool,
            f"foreign CUDA process on {ignore_gpu.uuid}",
        )
        foreign1_info = json.loads(
            (foreign1_dir / "ready.json").read_text(encoding="utf-8")
        )
        _wait_for(
            lambda: set(gpu_pids(ignore_gpu.uuid)),
            lambda pids: {work1_info["pid"], foreign1_info["pid"]}.issubset(pids),
            f"both workload and foreign PIDs visible on {ignore_gpu.uuid}",
        )
        time.sleep(2.5)
        assert run_ignore.poll() is None, (
            "Supervisor must NEVER interrupt or kill the workload on mid-run contention"
        )

        (work1_dir / "exit").touch()
        ignore_out, ignore_err = run_ignore.communicate(timeout=20)
        assert run_ignore.returncode == 0, (ignore_out, ignore_err)
        active_children.remove((run_ignore, work1_dir / "exit"))

        f1_out, f1_err = _stop_process(foreign1, foreign1_dir / "exit")
        assert foreign1.returncode == 0, (f1_out, f1_err)
        active_children.remove((foreign1, foreign1_dir / "exit"))

        ignore_receipt = json.loads(ignore_receipt_path.read_text(encoding="utf-8"))
        assert ignore_receipt["quality"] == "degraded", ignore_receipt
        assert ignore_receipt["post_action"] == "ignore", ignore_receipt
        assert ignore_receipt["exit_code"] == 0, ignore_receipt
        assert ignore_receipt["contention"]["event_count"] >= 1, ignore_receipt
        for ev in ignore_receipt["contention"]["events"]:
            assert "pid" not in ev and "user" not in ev, ev

        report_data = json.loads(run_admin("report", "--days", "1", "--json"))
        degraded_entries = [
            row
            for row in report_data.get("history", [])
            if row.get("quality") == "degraded"
        ]
        assert degraded_entries, report_data
        post_ignore_status = device_statuses()
        assert post_ignore_status[ignore_gpu.uuid]["device_state"] == "EXTERNAL_BUSY", (
            post_ignore_status
        )
        evidence["checks"]["4_non_interrupting_degraded_recording"] = {
            "passed": True,
            "gpu_uuid": ignore_gpu.uuid,
            "receipt": ignore_receipt,
            "report_degraded_runs": report_data.get("degraded_runs"),
            "gpu_state_after_exit": post_ignore_status[ignore_gpu.uuid]["device_state"],
        }
        print(
            "Check 4 passed: non-interrupting degraded recording",
            file=sys.stderr,
            flush=True,
        )

        # Wait for both GPUs to finish cooldown + stability recovery (1 STANDBY, 1 IDLE).
        pre_takeover = _wait_for(
            pool_status,
            lambda snap: (
                snap["phase"] == "active"
                and {row["device_state"] for row in snap["devices"]}
                == {"STANDBY", "IDLE"}
            ),
            "both GPUs recovered to STANDBY + IDLE before Check 3",
            timeout=50.0,
            interval=0.5,
        )
        standby_row = next(
            row for row in pre_takeover["devices"] if row["device_state"] == "STANDBY"
        )
        standby_gpu = gpu_a if standby_row["uuid"] == gpu_a.uuid else gpu_b
        idle_gpu = gpu_b if standby_gpu is gpu_a else gpu_a

        # ------------------------------------------------------------------
        # Check 3: External takeover signal yield + standby migration
        # ------------------------------------------------------------------
        takeover_dir = directory / "takeover"
        ext_holder = spawn_external(standby_gpu.uuid, takeover_dir)
        active_children.append((ext_holder, takeover_dir / "exit"))
        _wait_for(
            lambda: (takeover_dir / "ready.json").exists()
            or ext_holder.poll() is not None,
            bool,
            f"external CUDA holder readiness on {standby_gpu.uuid}",
        )
        if ext_holder.poll() is not None:
            out, err = ext_holder.communicate()
            raise RuntimeError(f"External holder failed early:\n{out}{err}")
        ext_info = json.loads((takeover_dir / "ready.json").read_text(encoding="utf-8"))
        assert ext_info["gpu_uuid"] == standby_gpu.uuid, ext_info

        migrated_snap = _wait_for(
            pool_status,
            lambda snap: (
                any(
                    row["uuid"] == standby_gpu.uuid
                    and row["device_state"] == "EXTERNAL_BUSY"
                    and row["actual_signal_bytes"] == 0
                    for row in snap["devices"]
                )
                and any(
                    row["uuid"] == idle_gpu.uuid
                    and row["device_state"] == "STANDBY"
                    and (row["actual_signal_bytes"] or 0) >= _SIGNAL_MIB * _MIB
                    for row in snap["devices"]
                )
            ),
            f"signal yield on {standby_gpu.uuid} and standby migration to {idle_gpu.uuid}",
        )
        migrated_telem = _wait_for(
            gpu_telemetry,
            lambda t: (
                t[idle_gpu.uuid]["memory_mib"]
                >= idle_gpu.baseline_mib + _SIGNAL_MIB - _SAMPLE_MARGIN_MIB
            ),
            f"migrated 512 MiB signal visible on {idle_gpu.uuid} in nvidia-smi",
        )
        out, err = _stop_process(ext_holder, takeover_dir / "exit")
        assert ext_holder.returncode == 0, (out, err)
        active_children.pop()
        _wait_for(
            lambda: gpu_pids(standby_gpu.uuid),
            lambda pids: not pids,
            f"external holder exit on {standby_gpu.uuid}",
        )
        evidence["checks"]["3_external_takeover_yield_and_migration"] = {
            "passed": True,
            "yielded_uuid": standby_gpu.uuid,
            "promoted_uuid": idle_gpu.uuid,
            "migrated_devices": {row["uuid"]: row for row in migrated_snap["devices"]},
            "nvidia_smi": migrated_telem,
        }
        print(
            "Check 3 passed: external takeover yield & standby migration",
            file=sys.stderr,
            flush=True,
        )

        # Clean pool teardown + post-test idle verification.
        run_admin("pool", "stop")
        _wait_for(
            pool_status,
            lambda snap: snap["phase"] == "stopped",
            "pool stop and signal release",
        )
        run_admin("pool", "delete")
        run_admin("service", "stop")
        service_started = False

        final_telem = _wait_for(
            gpu_telemetry,
            lambda t: all(
                t[u]["memory_mib"] <= _STRICT_IDLE_MIB
                and t[u]["utilization_pct"] == 0
                and t[u]["pid_count"] == 0
                for u in uuids
            ),
            "post-test strict idle state on both GPUs",
        )
        evidence["post_test_idle"] = final_telem
        return evidence
    finally:
        for child, marker in reversed(active_children):
            _stop_process(child, marker)
        if service_started:
            with suppress(
                RuntimeError, OSError, ValueError, subprocess.SubprocessError
            ):
                if json.loads(run_admin("service", "status")).get("running"):
                    run_admin("service", "stop")


def main() -> None:
    """Run the live arbiter qualification or its internal CUDA helper modes."""
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--gpu-ids", nargs=2, type=int, metavar=("FIRST", "SECOND"))
    mode.add_argument("--external-holder", type=Path, help=argparse.SUPPRESS)
    mode.add_argument("--workload", type=Path, help=argparse.SUPPRESS)
    mode.add_argument("--retry-workload", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--executable", default="canhazgpu-py")
    args = parser.parse_args()

    if args.external_holder is not None:
        _cuda_holder(args.external_holder, alloc_mib=_FOREIGN_ALLOC_MIB)
        return
    if args.workload is not None:
        _cuda_holder(args.workload, alloc_mib=_WORKER_ALLOC_MIB)
        return
    if args.retry_workload is not None:
        _retry_workload(args.retry_workload)
        return

    if len(set(args.gpu_ids)) != 2 or min(args.gpu_ids) < 0:
        parser.error("--gpu-ids needs two distinct nonnegative GPU indices")
    smi = shutil.which("nvidia-smi")
    executable = shutil.which(args.executable)
    if not smi or not executable:
        parser.error("Install nvidia-smi and canhazgpu-py before qualifying")
    with TemporaryDirectory(prefix="chg-arbiter-qual-") as temp:
        result = _qualify(
            os.path.abspath(executable),
            os.path.abspath(smi),
            args.gpu_ids,
            Path(temp),
        )
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
