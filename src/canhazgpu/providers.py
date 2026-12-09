"""Probe the provider selected for this host's GPU pool."""

from __future__ import annotations

import csv
import json
import pwd
import subprocess
from dataclasses import dataclass, replace
from pathlib import Path
from shutil import which
from typing import Any


class ProviderError(RuntimeError):
    """A provider could not supply suitable telemetry."""


@dataclass(frozen=True)
class GPUProcess:
    """A compute process reported by a GPU management utility."""

    pid: int
    name: str
    user: str


@dataclass(frozen=True)
class GPUObservation:
    """Device identity, usage, and processes from one observation."""

    index: int
    identity: str
    provider: str
    model: str
    memory: int
    processes: tuple[GPUProcess, ...] = ()
    signal_mib: int = 0

    def is_busy(self, threshold: int) -> bool:
        """Check whether unreserved memory exceeds the configured threshold."""
        return self.memory - self.signal_mib > threshold


def _run(*command: str) -> str:
    try:
        completed = subprocess.run(
            command, check=True, capture_output=True, text=True, timeout=8
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise ProviderError(f"{command[0]} query failed: {exc}") from exc
    return completed.stdout


def choose_provider(name: str | None = None) -> str:
    """Select one native provider or validate an explicit provider selection."""
    if name == "fake":
        return name
    if name not in (None, "", "nvidia", "amd"):
        raise ProviderError(f"Unknown GPU provider {name!r}")
    candidates = {"nvidia": "nvidia-smi", "amd": "amd-smi"}
    present: list[str] = []
    for provider, binary in candidates.items():
        if name and name != provider:
            continue
        if which(binary):
            try:
                _run(binary, "--help")
            except ProviderError:
                continue
            present.append(provider)
    if len(present) == 1:
        return present[0]
    if present:
        raise ProviderError("Multiple GPU providers available. Specify --provider.")
    raise ProviderError(
        "GPU provider unavailable. Check the driver tool or use --provider fake."
    )


def _owner(pid: int) -> str:
    try:
        return pwd.getpwuid(Path(f"/proc/{pid}").stat().st_uid).pw_name
    except (OSError, KeyError):
        return "unknown"


def _csv(value: str) -> list[list[str]]:
    return [
        [field.strip() for field in row]
        for row in csv.reader(value.splitlines())
        if row
    ]


def parse_nvidia(devices: str, processes: str) -> dict[int, GPUObservation]:
    """Decode NVIDIA CSV output with GPU UUIDs joining the process records."""
    observations: dict[int, GPUObservation] = {}
    identities: dict[str, int] = {}
    for row in _csv(devices):
        if len(row) != 4:
            continue
        index_str, identity, model, memory_str = row
        try:
            index, memory = int(index_str), int(memory_str)
        except ValueError:
            continue
        if index < 0 or memory < 0 or not identity:
            continue
        if index in observations or identity in identities:
            raise ProviderError("NVIDIA telemetry returned duplicate indices or UUIDs")
        observations[index] = GPUObservation(
            index, identity, "NVIDIA", model.removeprefix("NVIDIA "), memory
        )
        identities[identity] = index
    by_gpu: dict[int, list[GPUProcess]] = {}
    for row in _csv(processes):
        if len(row) != 4:
            raise ProviderError("NVIDIA process telemetry row is incomplete")
        pid_str, name, identity, _memory = row
        try:
            pid = int(pid_str)
        except ValueError as exc:
            raise ProviderError("NVIDIA process telemetry has an invalid PID") from exc
        if pid <= 0:
            raise ProviderError("NVIDIA process telemetry has an invalid PID")
        if identity in identities:
            by_gpu.setdefault(identities[identity], []).append(
                GPUProcess(pid, name, _owner(pid))
            )
    return {
        index: replace(device, processes=tuple(by_gpu.get(index, ())))
        for index, device in observations.items()
    }


def _amd_rows(stdout: str) -> list[dict[str, Any]]:
    if not stdout.strip():
        return []
    rows = json.loads(stdout)
    if isinstance(rows, dict):
        rows = rows.get("gpu_data")
    if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
        raise ProviderError("Invalid AMD SMI GPU data")
    return rows


def _amd_observations() -> dict[int, GPUObservation]:
    inventory = {
        row["gpu"]: row
        for row in _amd_rows(_run("amd-smi", "list", "--json"))
        if type(row.get("gpu")) is int
    }
    processes: dict[int, list[GPUProcess]] = {}
    for row in _amd_rows(_run("amd-smi", "process", "--json")):
        index = row.get("gpu")
        if type(index) is not int:
            continue
        for entry in row.get("process_list", []):
            process = entry.get("process_info", {})
            if not isinstance(process, dict) or type(process.get("pid")) is not int:
                continue
            pid = process["pid"]
            name = str(process.get("name", ""))
            processes.setdefault(index, []).append(GPUProcess(pid, name, _owner(pid)))
    result = {}
    for row in _amd_rows(_run("amd-smi", "metric", "-m", "--json")):
        index = row.get("gpu")
        if type(index) is not int or index not in inventory:
            continue
        memory = row.get("mem_usage", {}).get("used_vram", {})
        value = memory.get("value")
        if type(value) not in (int, float) or value < 0:
            continue
        unit = memory.get("unit", "MB")
        factors = {
            "B": 2**-20,
            "KB": 2**-10,
            "MB": 1,
            "GB": 1024,
            "KiB": 2**-10,
            "MiB": 1,
            "GiB": 1024,
        }
        if unit not in factors:
            continue
        detail = inventory[index]
        identity = str(detail.get("uuid") or detail.get("bdf") or index)
        model = str(detail.get("market_name") or detail.get("name") or "")
        result[index] = GPUObservation(
            index,
            identity,
            "AMD",
            model,
            int(value * factors[unit]),
            tuple(processes.get(index, ())),
        )
    return result


def observe(provider: str, count: int) -> dict[int, GPUObservation]:
    """Read observations for the native or fake provider."""
    if provider == "fake":
        return {
            index: GPUObservation(index, f"fake:{index}", "Fake", "Fake GPU", 0)
            for index in range(count)
        }
    if provider == "nvidia":
        return parse_nvidia(
            _run(
                "nvidia-smi",
                "--query-gpu=index,gpu_uuid,name,memory.used",
                "--format=csv,noheader,nounits",
            ),
            _run(
                "nvidia-smi",
                "--query-compute-apps=pid,process_name,gpu_uuid,used_memory",
                "--format=csv,noheader",
            ),
        )
    if provider == "amd":
        try:
            return _amd_observations()
        except (ValueError, AttributeError, TypeError) as exc:
            raise ProviderError("Invalid AMD SMI telemetry") from exc
    raise ProviderError(f"Unknown GPU provider {provider!r}")


def _option(arguments: list[str], option: str) -> str:
    for index, argument in enumerate(arguments):
        if argument.startswith(f"{option}="):
            return argument.partition("=")[2]
        if argument == option and index + 1 < len(arguments):
            return arguments[index + 1]
    return ""


def _model(arguments: list[str]) -> str:
    command = " ".join(arguments)
    if "lm_eval" in command:
        model_args = _option(arguments, "--model_args")
        if model_args.startswith("{"):
            try:
                payload = json.loads(model_args)
            except ValueError:
                return ""
            model = payload.get("pretrained") if isinstance(payload, dict) else None
            return model if isinstance(model, str) else ""
        model = next(
            (
                part.strip().removeprefix("pretrained=")
                for part in model_args.split(",")
                if part.strip().startswith("pretrained=")
            ),
            "",
        )
        if model.startswith("/"):
            filename = Path(model).name
            prefixes = (
                ("meta-llama", "meta-llama"),
                ("llama", "meta-llama"),
                ("qwen", "qwen"),
                ("deepseek", "deepseek-ai"),
                ("mistral", "mistralai"),
                ("mixtral", "mistralai"),
                ("gpt", "openai"),
                ("whisper", "openai"),
            )
            return next(
                (
                    f"{vendor}/{filename}"
                    for prefix, vendor in prefixes
                    if filename.lower().startswith(prefix)
                ),
                "",
            )
        return model

    model = _option(arguments, "--model")
    if model:
        return model
    if "vllm" in command and "serve" in arguments:
        index = arguments.index("serve") + 1
        if index < len(arguments) and not arguments[index].startswith("--"):
            return arguments[index]
    return ""


def _read_process(pid: int) -> tuple[list[str], int]:
    path = Path(f"/proc/{pid}")
    try:
        arguments = (
            path.joinpath("cmdline").read_bytes().decode(errors="replace").rstrip("\0")
        )
        stat = path.joinpath("stat").read_text(encoding="utf-8", errors="replace")
        parent = int(stat.rpartition(") ")[2].split()[1])
    except (OSError, ValueError, IndexError):
        return [], 0
    return arguments.split("\0"), parent


def detected_model(processes: tuple[GPUProcess, ...]) -> dict[str, str] | None:
    """Identify a model from compute command lines and their parent processes."""
    for process in processes:
        pid = process.pid
        model = _model(process.name.split())
        for _ in range(3):
            if model or pid <= 1:
                break
            arguments, pid = _read_process(pid)
            model = _model(arguments)
        if model:
            vendor = model.partition("/")[0] if "/" in model else ""
            result = {"model": model if len(model) <= 50 else model[:50] + "..."}
            if vendor:
                result["provider"] = vendor
            return result
    return None
