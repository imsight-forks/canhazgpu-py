"""Typed options and command configuration precedence."""

from __future__ import annotations

import json
import os
import re
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass, fields, replace
from decimal import ROUND_CEILING, Decimal, localcontext
from pathlib import Path
from typing import Any, Literal

import yaml

from .state import ALL_ROLES, IDLE_PROFILES, MAX_SIGNAL_BYTES

type Value = str | int | bool | tuple[str, ...] | tuple[int, ...] | None
type Kind = (
    type[str | int | bool]
    | Literal[
        "ids",
        "hosts",
        "size",
        "devices",
        "eligible",
        "opt_int",
        "opt_pos_int",
        "opt_nonneg_int",
    ]
)

CONTENTION_POLICIES: frozenset[str] = frozenset(
    {"ignore", "wait_idle", "wait_and_retry", "find_another_gpu"}
)
_CLEAR_SENTINELS: frozenset[str] = frozenset({"", "none", "null", "unlimited", "clear"})

_ENV_PREFIX = "CANHAZGPU_PY_"

_SIZE_MULTIPLIERS = {
    "": 1,
    "b": 1,
    **{f"{prefix}b": 1000**power for power, prefix in enumerate("kmgtpe", 1)},
    **{f"{prefix}ib": 1024**power for power, prefix in enumerate("kmgtpe", 1)},
}


def parse_signal_bytes(text: str) -> int:
    """Convert an explicit VRAM size to a whole byte count rounded upward.

    Parameters
    ----------
    text
        Nonnegative decimal amount with an optional byte unit.

    Returns
    -------
    int
        Requested bytes, bounded by the durable pool record's integer range.
    """
    match = re.fullmatch(
        r"\+?([0-9]+(?:\.[0-9]*)?|\.[0-9]+)\s*([a-z]*)", text.strip().lower()
    )
    if match is None or match[2] not in _SIZE_MULTIPLIERS:
        raise ValueError(
            f"invalid signal size {text!r}. Use a nonnegative amount such as 0, 512MiB, or 1GB"
        )
    multiplier = _SIZE_MULTIPLIERS[match[2]]
    amount = Decimal(match[1])
    if amount > MAX_SIGNAL_BYTES:
        raise ValueError(f"signal size exceeds {MAX_SIGNAL_BYTES} bytes")
    with localcontext() as context:
        context.prec = len(match[1]) + len(str(multiplier))
        byte_count = (amount * multiplier).to_integral_value(rounding=ROUND_CEILING)
    if byte_count > MAX_SIGNAL_BYTES:
        raise ValueError(f"signal size exceeds {MAX_SIGNAL_BYTES} bytes")
    return int(byte_count)


@dataclass(frozen=True)
class Option:
    """A setting shared by flags, environment variables and config files."""

    name: str
    flags: tuple[str, ...]
    kind: Kind
    default: Value
    help: str
    key: str = ""

    @property
    def long_flag(self) -> str:
        """Return the primary long option name."""
        return self.flags[0]

    def convert(self, raw: object) -> Value:
        """Decode a value supplied by any configuration source."""
        if self.kind == "size":
            if isinstance(raw, bool) or not isinstance(raw, (int, float, str)):
                raise ValueError(
                    f"invalid value for {self.long_flag}: {raw!r}. Use a byte size such as 512MiB"
                )
            return parse_signal_bytes(
                format(Decimal(str(raw)), "f") if isinstance(raw, float) else str(raw)
            )
        if raw is None:
            return self.default
        try:
            if self.kind is bool:
                if isinstance(raw, bool):
                    return raw
                text = str(raw).lower()
                if text in {"1", "true", "t", "yes", "on"}:
                    return True
                if text in {"0", "false", "f", "no", "off"}:
                    return False
                raise ValueError
            if self.kind is int:
                if isinstance(raw, bool) or not isinstance(raw, (str, int)):
                    raise TypeError
                return int(raw)
            if self.kind == "opt_int":
                return _optional_int(raw)
            if self.kind == "opt_pos_int":
                return _optional_int(raw, minimum=1)
            if self.kind == "opt_nonneg_int":
                return _optional_int(raw, minimum=0)
            if self.kind == "ids":
                return _ids(raw)
            if self.kind == "hosts":
                return _hosts(raw)
            if self.kind == "devices":
                return _devices(raw)
            if self.kind == "eligible":
                return _eligible(raw)
            if not isinstance(raw, (str, int)) or isinstance(raw, bool):
                raise TypeError
            return str(raw)
        except (ValueError, TypeError):
            raise ValueError(f"invalid value for {self.long_flag}: {raw!r}") from None


@dataclass(frozen=True)
class Settings:
    """Effective connection and service settings for an invocation."""

    config: str | None
    socket: str
    db_path: str
    group: str | None
    backend: str
    memory_threshold: int
    redis_host: str
    redis_port: int
    redis_db: int
    remote_hosts: tuple[str, ...]
    foreground: bool
    launch_path: str
    log_path: str | None = None
    client_socket: str | None = None
    client_group: str | None = None


@dataclass(frozen=True)
class Resolved:
    """Resolved settings, operation parameters, and supplied values."""

    settings: Settings
    params: dict[str, Any]
    supplied: dict[str, Value]
    cli: dict[str, Value]


def _optional_int(raw: object, *, minimum: int | None = None) -> int | None:
    if raw is None:
        return None
    if isinstance(raw, bool):
        raise TypeError
    if isinstance(raw, str) and raw.strip().lower() in _CLEAR_SENTINELS:
        return None
    if not isinstance(raw, (str, int)):
        raise TypeError
    value = int(raw)
    if minimum is not None and value < minimum:
        raise ValueError
    return value


def _devices(raw: object) -> tuple[str, ...]:
    if isinstance(raw, bool):
        raise TypeError
    if isinstance(raw, str):
        items: tuple[object, ...] = (raw,)
    elif isinstance(raw, (list, tuple)):
        items = tuple(raw)
    elif isinstance(raw, int):
        items = (raw,)
    else:
        raise TypeError
    devices: list[str] = []
    for entry in items:
        if isinstance(entry, bool):
            raise TypeError
        if isinstance(entry, int):
            if entry < 0:
                raise ValueError
            token = str(entry)
            if token in devices:
                raise ValueError
            devices.append(token)
            continue
        if not isinstance(entry, str):
            raise TypeError
        stripped = entry.strip()
        if not stripped:
            devices.clear()
            continue
        for part in stripped.split(","):
            token = part.strip()
            if not token:
                continue
            if token.startswith("-") and token[1:].isdecimal():
                raise ValueError
            if token in devices:
                raise ValueError
            devices.append(token)
    return tuple(devices)


def _eligible(raw: object) -> str | tuple[str, ...]:
    if isinstance(raw, str) and raw.strip().lower() == "all":
        return "all"
    if (
        isinstance(raw, (list, tuple))
        and len(raw) == 1
        and isinstance(raw[0], str)
        and raw[0].strip().lower() == "all"
    ):
        return "all"
    devices = _devices(raw)
    if not devices or any(item.lower() == "all" for item in devices):
        raise ValueError
    return devices


def _ids(raw: object) -> tuple[int, ...]:
    items = raw if isinstance(raw, (list, tuple)) else (raw,)
    parts = [item for entry in items for item in str(entry).split(",") if item]
    ids = tuple(map(int, parts))
    if len(ids) != len(set(ids)) or any(index < 0 for index in ids):
        raise ValueError
    return ids


def _hosts(raw: object) -> tuple[str, ...]:
    if isinstance(raw, str):
        return tuple(part for part in re.split(r"[\s,]+", raw.strip()) if part)
    if isinstance(raw, (list, tuple)) and all(isinstance(part, str) for part in raw):
        hosts: list[str] = []
        for part in raw:
            if part:
                hosts.append(part)
            else:
                hosts.clear()
        return tuple(hosts)
    raise ValueError


COMMON = (
    Option("config", ("--config",), str, None, "Configuration file."),
    Option(
        "socket",
        ("--socket",),
        str,
        "/run/canhazgpu/control.sock",
        "Host service admin socket.",
    ),
    Option(
        "client_socket",
        ("--client-socket",),
        str,
        None,
        "Optional unprivileged client service socket.",
    ),
    Option(
        "db_path",
        ("--db-path",),
        str,
        "/var/lib/canhazgpu/state.sqlite3",
        "SQLite state file.",
    ),
    Option(
        "group", ("--group",), str, None, "Group permitted to connect to the socket."
    ),
    Option(
        "client_group",
        ("--client-group",),
        str,
        None,
        "Group permitted to connect to the client socket.",
    ),
    Option(
        "backend", ("--backend",), str, "sqlite", "Storage backend (sqlite or redis)."
    ),
    Option(
        "launch_path",
        ("--launch-path",),
        str,
        None,
        "Recorded service startup settings.",
    ),
    Option("log_path", ("--log-path",), str, None, "Background service log file."),
    Option(
        "foreground",
        ("--foreground",),
        bool,
        False,
        "Run the service in the foreground.",
    ),
    Option(
        "memory_threshold",
        ("--memory-threshold",),
        int,
        1024,
        "GPU memory threshold in MiB.",
        "memory.threshold",
    ),
    Option(
        "redis_host", ("--redis-host",), str, "localhost", "Redis host.", "redis.host"
    ),
    Option("redis_port", ("--redis-port",), int, 6379, "Redis port.", "redis.port"),
    Option("redis_db", ("--redis-db",), int, 0, "Redis database.", "redis.db"),
    Option(
        "remote_hosts",
        ("--remote-host",),
        "hosts",
        (),
        "Configured SSH host. Repeat to add hosts.",
        "remote_hosts",
    ),
)

_GPU_IDS = Option(
    "gpu_ids",
    ("--gpu-ids", "-G"),
    "ids",
    (),
    "Specific GPU IDs, comma-separated or repeated.",
)
_GPU_COUNT = Option("gpus", ("--gpus", "-g"), int, 1, "Number of GPUs to reserve.")
_LABEL = Option("user", ("--user", "-u"), str, "", "Custom reservation display name.")
_NOTE = Option("note", ("--note", "-n"), str, "", "Reservation note.")
_NONBLOCK = Option(
    "nonblock",
    ("--nonblock",),
    bool,
    False,
    "Fail immediately if GPUs are unavailable.",
)
_WAIT = Option("wait", ("--wait", "-w"), str, "", "Maximum time to wait for GPUs.")
_ROLE = Option(
    "role", ("--role",), str, "agent", "Request role (judge, agent, or low)."
)
_PRIORITY = Option(
    "priority",
    ("--priority",),
    "opt_int",
    None,
    "Optional numeric queue priority override.",
)
_CLEAN_VRAM = Option(
    "clean_vram",
    ("--clean-vram",),
    bool,
    False,
    "Pause standby signal and verify <= 4 MiB VRAM before grant.",
)
_IDLE_PROFILE = Option(
    "idle_profile",
    ("--idle-profile",),
    str,
    "normal",
    "Idle telemetry profile (normal or strict).",
)
_JSON = Option("json_output", ("--json", "-j"), bool, False, "Output JSON.", "json")
_SELECTION = (
    _GPU_COUNT,
    _GPU_IDS,
    _LABEL,
    _NOTE,
    _NONBLOCK,
    _WAIT,
    _ROLE,
    _PRIORITY,
    _CLEAN_VRAM,
    _IDLE_PROFILE,
)
_POOL_GPU_COUNT = Option(
    "gpus", ("--gpus", "-g"), int, 0, "Number of host GPU indices in the pool."
)
_POOL_PROVIDER = Option(
    "provider", ("--provider", "-p"), str, "", "GPU provider (nvidia, amd or fake)."
)
_SIGNAL_VRAM = Option(
    "signal_bytes",
    ("--signal-vram",),
    "size",
    None,
    "Signal per GPU, for example 512MiB or 0 to disable.",
)
_ELIGIBLE_GPUS = Option(
    "eligible_gpus",
    ("--eligible-gpus", "--eligible"),
    "eligible",
    None,
    "Eligible GPUs: 'all' or comma-separated/repeated UUIDs or indices.",
)
_EXCLUDED_GPUS = Option(
    "excluded_gpus",
    ("--excluded-gpus", "--excluded"),
    "devices",
    (),
    "Excluded GPU UUIDs or indices, comma-separated or repeated.",
)
_MAX_GPUS = Option(
    "max_gpus",
    ("--max-gpus",),
    "opt_pos_int",
    None,
    "Maximum GPUs concurrently held by the pool (or 'none' to clear).",
)
_STANDBY_GPUS = Option(
    "standby_gpus",
    ("--standby-gpus",),
    "opt_nonneg_int",
    None,
    "Number of warm-reserved standby GPUs holding VRAM signals.",
)
_TARGET_GPU = Option("gpu", ("--gpu",), str, "", "GPU UUID or host index.")
_FENCE_OWNER = Option("owner", ("--owner",), str, "operator", "Owner of the fence.")
_PIN_ROLE = Option(
    "role", ("--role",), str, "", "Pin GPU to a role (judge, agent, or low)."
)
_PIN_OWNER = Option("owner", ("--owner",), str, "", "Pin GPU to a user or agent label.")

COMMANDS: dict[str, tuple[Option, ...]] = {
    "admin": (
        Option("gpus", ("--gpus", "-g"), int, 0, "Number of GPUs to initialize."),
        Option(
            "provider",
            ("--provider", "-p"),
            str,
            "",
            "GPU provider (nvidia, amd or fake).",
        ),
        Option("force", ("--force",), bool, False, "Reinitialize the pool."),
    ),
    "run": (
        *_SELECTION,
        Option("timeout", ("--timeout", "-t"), str, "", "Workload execution timeout."),
        Option(
            "on_contention",
            ("--on-contention",),
            str,
            "ignore",
            "Post-run anti-contention policy (ignore, wait_idle, wait_and_retry, find_another_gpu).",
        ),
        Option(
            "max_retries",
            ("--max-retries",),
            int,
            1,
            "Maximum retries for retry anti-contention policies.",
        ),
        Option(
            "receipt_path",
            ("--receipt-path",),
            str,
            None,
            "Write a JSON run quality receipt to this path.",
        ),
    ),
    "reserve": (
        *_SELECTION,
        Option("duration", ("--duration", "-d"), str, "30m", "Reservation duration."),
        Option("force", ("--force", "-f"), bool, False, "Allow unreserved GPU usage."),
        Option(
            "short",
            ("--short", "-s"),
            bool,
            False,
            "Print only comma-separated GPU IDs.",
        ),
    ),
    "release": (_GPU_IDS,),
    "fence": (
        _TARGET_GPU,
        _FENCE_OWNER,
        Option("reason", ("--reason",), str, "", "Reason for fencing the GPU."),
        _JSON,
    ),
    "unfence": (_TARGET_GPU, _FENCE_OWNER, _JSON),
    "status": (
        _JSON,
        Option(
            "summary", ("--summary", "-s"), bool, False, "Summarize GPU availability."
        ),
        Option("no_color", ("--no-color",), bool, False, "Disable terminal colors."),
        Option("remote", ("--remote", "-r"), str, "", "Show status from an SSH host."),
        Option(
            "all_hosts",
            ("--all",),
            bool,
            False,
            "Show status for all configured hosts.",
        ),
    ),
    "queue": (Option("json_output", ("--json",), bool, False, "Output JSON.", "json"),),
    "report": (
        _JSON,
        Option("days", ("--days", "-d"), int, 30, "Number of days to report."),
    ),
    "web": (
        Option("host", ("--host",), str, "0.0.0.0", "Dashboard listen address."),
        Option("port", ("--port", "-p"), int, 8080, "Dashboard listen port."),
        Option("demo", ("--demo",), bool, False, "Show simulated GPU data."),
    ),
    "pool.create": (
        _POOL_GPU_COUNT,
        _POOL_PROVIDER,
        replace(_SIGNAL_VRAM, default=0),
        _ELIGIBLE_GPUS,
        _EXCLUDED_GPUS,
        _MAX_GPUS,
        _STANDBY_GPUS,
    ),
    "pool.set": (
        _SIGNAL_VRAM,
        _ELIGIBLE_GPUS,
        _EXCLUDED_GPUS,
        _MAX_GPUS,
        _STANDBY_GPUS,
    ),
    "pool.pin": (_TARGET_GPU, _PIN_ROLE, _PIN_OWNER, _JSON),
    "pool.unpin": (_TARGET_GPU, _JSON),
    "pool.status": (_JSON,),
}
_SETTINGS = frozenset(field.name for field in fields(Settings))


def _flatten(mapping: Mapping[Any, Any], prefix: str = "") -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in mapping.items():
        if not isinstance(key, str):
            raise TypeError("configuration keys must be strings")
        path = f"{prefix}{key.lower()}"
        if isinstance(value, Mapping):
            result.update(_flatten(value, f"{path}."))
        else:
            result[path] = value
    return result


def _file_values(selected: str | None) -> dict[str, object]:
    path: Path | None
    if selected:
        path = Path(selected).expanduser()
    else:
        candidates = (
            directory / f".canhazgpu-py{suffix}"
            for directory in (Path.home(), Path.cwd())
            for suffix in (".yaml", ".yml", ".json", ".toml")
        )
        path = next(
            (candidate for candidate in candidates if candidate.is_file()), None
        )
        if path is None:
            return {}
    try:
        text = path.read_text()
        match path.suffix.lower():
            case ".json":
                value = json.loads(text)
            case ".toml":
                value = tomllib.loads(text)
            case ".yml" | ".yaml" | "":
                value = yaml.safe_load(text)
            case _:
                raise ValueError(f"unsupported configuration format {path.suffix!r}")
        if value is None:
            return {}
        if not isinstance(value, Mapping):
            raise TypeError("configuration must be a mapping")
        return _flatten(value)
    except (OSError, TypeError, ValueError, yaml.YAMLError) as exc:
        raise ValueError(f"cannot read config {path}: {exc}") from exc


def _env_keys(key: str) -> tuple[str, str]:
    uppercase = key.upper()
    return (
        f"{_ENV_PREFIX}{uppercase.replace('.', '_').replace('-', '_')}",
        f"{_ENV_PREFIX}{uppercase}",
    )


def resolve(
    command: str, explicit: Mapping[str, Any], environ: Mapping[str, str] | None = None
) -> Resolved:
    """Resolve command settings in CLI, environment, file, default order."""
    environ = os.environ if environ is None else environ
    if "XDG_STATE_HOME" in environ and not environ["XDG_STATE_HOME"].strip():
        raise ValueError("XDG_STATE_HOME must not be empty")
    selected = explicit.get("config", environ.get(f"{_ENV_PREFIX}CONFIG"))
    file = _file_values(selected)
    params: dict[str, Any] = {}
    supplied: dict[str, Value] = {}
    cli: dict[str, Value] = {}
    options = (*COMMON, *COMMANDS.get(command, ()))
    for option in options:
        flag = option.long_flag.removeprefix("--")
        key = option.key or flag
        aliases: tuple[str, ...]
        if option not in COMMON:
            long_aliases = tuple(
                alt.removeprefix("--")
                for alt in option.flags[1:]
                if alt.startswith("--")
            )
            aliases = (
                f"{command}.{key}",
                *(f"{command}.{alt}" for alt in long_aliases),
            )
        else:
            aliases = (key, option.name, flag, f"service.{key}", f"service.{flag}")
        keys = tuple(
            dict.fromkeys(
                spelling
                for alias in aliases
                for spelling in (alias, alias.replace("-", "_"))
            )
        )
        env_names = tuple(
            dict.fromkeys(name for candidate in keys for name in _env_keys(candidate))
        )
        if option.name in explicit:
            value = cli[option.name] = option.convert(explicit[option.name])
        elif (
            env_name := next((name for name in env_names if name in environ), None)
        ) is not None:
            value = option.convert(environ[env_name])
        elif (
            file_key := next(
                (candidate for candidate in keys if candidate in file), None
            )
        ) is not None:
            value = option.convert(file[file_key])
        else:
            params[option.name] = option.default
            continue
        supplied[option.name] = params[option.name] = value
    for name in ("group", "client_group", "receipt_path"):
        if name in supplied and not str(params[name] or "").strip():
            raise ValueError(f"{name.replace('_', '-')} must not be empty")
    if params.get("nonblock") and "wait" in supplied:
        raise ValueError("--nonblock and --wait cannot be combined")
    if params["launch_path"] is None:
        state_home = Path(
            environ.get("XDG_STATE_HOME", str(Path.home() / ".local/state"))
        )
        params["launch_path"] = str(state_home / "canhazgpu/launch.json")
    for name in ("client_socket", "client_group", "log_path"):
        if params[name] == "":
            params[name] = None
    for name in ("socket", "client_socket", "db_path", "launch_path", "log_path"):
        if params[name] is not None:
            params[name] = str(Path(params[name]).expanduser().absolute())
    for name in (
        "socket",
        "client_socket",
        "client_group",
        "db_path",
        "launch_path",
        "log_path",
    ):
        if name in supplied:
            supplied[name] = params[name]
        if name in cli:
            cli[name] = params[name]
    if params["backend"] not in {"sqlite", "redis"}:
        raise ValueError("backend must be sqlite or redis")
    if not (
        params["memory_threshold"] >= 0
        and params["redis_db"] >= 0
        and 0 < params["redis_port"] <= 65535
    ):
        raise ValueError(
            "memory threshold and Redis database must be nonnegative and Redis port in 1–65535"
        )
    if "role" in params:
        role_value = params["role"]
        if command == "pool.pin":
            if role_value and role_value not in ALL_ROLES:
                raise ValueError(
                    f"invalid role {role_value!r}: expected one of {', '.join(sorted(ALL_ROLES))}"
                )
        elif role_value not in ALL_ROLES:
            raise ValueError(
                f"invalid role {role_value!r}: expected one of {', '.join(sorted(ALL_ROLES))}"
            )
    if "idle_profile" in params and params["idle_profile"] not in IDLE_PROFILES:
        raise ValueError(
            f"invalid idle profile {params['idle_profile']!r}: expected 'normal' or 'strict'"
        )
    if "on_contention" in params and params["on_contention"] not in CONTENTION_POLICIES:
        raise ValueError(
            "invalid contention policy "
            f"{params['on_contention']!r}: expected one of "
            f"{', '.join(sorted(CONTENTION_POLICIES))}"
        )
    if "max_retries" in params and params["max_retries"] < 0:
        raise ValueError("max_retries must be a nonnegative integer")
    settings = Settings(
        **{key: value for key, value in params.items() if key in _SETTINGS}
    )
    return Resolved(
        settings,
        {key: value for key, value in params.items() if key not in _SETTINGS},
        supplied,
        cli,
    )


def duration_seconds(text: str, *, empty: float | None = None) -> float | None:
    """Parse reference wait and reservation duration forms."""
    if not text:
        return empty
    match = re.fullmatch(r"\+?(\d+(?:\.\d*)?|\.\d+)([smhd])", text)
    if match is None or ("." in match[1] and match[2] in {"s", "m"}):
        raise ValueError(
            f"invalid duration format: {text} (use formats like 30s, 30m, 2h, 1d)"
        )
    seconds = float(match[1]) * {"s": 1, "m": 60, "h": 3600, "d": 86400}[match[2]]
    if seconds <= 0 or seconds > 9_223_372_036:
        raise ValueError(
            "duration must be positive and fit within the supported duration range"
        )
    return seconds
