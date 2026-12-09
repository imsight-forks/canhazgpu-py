"""Durable pool records and the SQLite transaction boundary."""

from __future__ import annotations

import copy
import json
import math
import os
import sqlite3
from collections.abc import Iterator
from contextlib import AbstractContextManager, closing, contextmanager
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Literal, Protocol
from uuid import uuid4

MAX_SIGNAL_BYTES = 2**63 - 1

type Role = Literal["judge", "agent", "low"]
type IdleProfile = Literal["strict", "normal"]
type DeviceOperationalState = Literal[
    "IDLE", "STANDBY", "LEASED", "EXTERNAL_BUSY", "FENCED"
]
type RunQuality = Literal["good", "degraded"]
type SocketScope = Literal["admin", "client"]

ALL_ROLES: frozenset[str] = frozenset({"judge", "agent", "low"})
CLIENT_ROLES: frozenset[str] = frozenset({"agent", "low"})
ROLE_PRIORITIES: dict[str, int] = {"judge": 100, "agent": 50, "low": 10}
MAX_CLIENT_PRIORITY = 50
DEVICE_STATES: frozenset[str] = frozenset(
    {"IDLE", "STANDBY", "LEASED", "EXTERNAL_BUSY", "FENCED"}
)
IDLE_PROFILES: frozenset[str] = frozenset({"strict", "normal"})
RUN_QUALITIES: frozenset[str] = frozenset({"good", "degraded"})


@dataclass(frozen=True)
class Peer:
    """A local OS account and the identity of one of its processes."""

    uid: int
    pid: int
    start: int
    boot: str
    user: str


@dataclass(frozen=True)
class DevicePin:
    """Static role or owner restriction bound to one physical GPU UUID.

    Parameters
    ----------
    role : str | None, optional
        Authorized request role (``"judge"``, ``"agent"``, or ``"low"``).
    owner : str | None, optional
        Authorized verified OS username or cooperative ``--user`` label.
    """

    role: str | None = None
    owner: str | None = None

    def __post_init__(self) -> None:
        if self.role == "":
            object.__setattr__(self, "role", None)
        if self.owner == "":
            object.__setattr__(self, "owner", None)
        if self.role is not None and self.role not in ALL_ROLES:
            raise ValueError(f"Unknown pin role {self.role!r}")
        if self.owner is not None and (
            not isinstance(self.owner, str) or not self.owner.strip()
        ):
            raise ValueError("Pin owner must be a non-empty string")
        if self.role is None and self.owner is None:
            raise ValueError("DevicePin must specify a role, an owner, or both")

    def matches(self, *, role: str, owner_user: str, label: str) -> bool:
        """Check whether a caller satisfies this device pin.

        Parameters
        ----------
        role : str
            Validated request role.
        owner_user : str
            Kernel-verified OS username of the requesting peer.
        label : str
            Cooperative display/agent label on the request.

        Returns
        -------
        bool
            True when the caller is allowed to claim the pinned GPU.
        """
        if self.role is not None and self.role != role:
            return False
        return self.owner is None or self.owner in {owner_user, label}


@dataclass(frozen=True)
class DeviceFence:
    """One owner's independent hold on a physical GPU.

    Parameters
    ----------
    reason : str
        Reason the owner withheld the GPU.
    fenced_at : float | None
        Epoch timestamp when the owner last placed the fence, if known.
    fenced_by : str
        OS username of the operator process that placed the fence.
    """

    reason: str
    fenced_at: float | None
    fenced_by: str


@dataclass(frozen=True)
class DeviceStateRecord:
    """Persisted per-GPU operational state keyed by canonical device UUID.

    Parameters
    ----------
    uuid : str
        Canonical physical GPU UUID.
    status : DeviceOperationalState, optional
        Operational state (``IDLE``, ``STANDBY``, ``LEASED``,
        ``EXTERNAL_BUSY``, or ``FENCED``).
    external_busy_until : float | None, optional
        Epoch timestamp until which an ``EXTERNAL_BUSY`` device remains in
        cooldown.
    clean_scans : int, optional
        Number of consecutive clean idle telemetry scans observed after
        cooldown expiry.
    fence_reason : str, optional
        Operator or watchdog reason recorded when ``status == "FENCED"``.
    fenced_at : float | None, optional
        Epoch timestamp when the device was fenced.
    fenced_by : str, optional
        OS username that fenced the device.
    updated_at : float, optional
        Epoch timestamp of the last state transition.
    fences : dict[str, DeviceFence], optional
        Independent fence records keyed by owner. Older fenced records with
        only the scalar fields are attributed to the operator owner.
    """

    uuid: str
    status: DeviceOperationalState = "IDLE"
    external_busy_until: float | None = None
    clean_scans: int = 0
    fence_reason: str = ""
    fenced_at: float | None = None
    fenced_by: str = ""
    updated_at: float = 0.0
    fences: dict[str, DeviceFence] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.uuid, str) or not self.uuid:
            raise ValueError("Device state record requires a GPU UUID")
        if self.status not in DEVICE_STATES:
            raise ValueError(f"Unknown device operational state {self.status!r}")
        if type(self.clean_scans) is not int or self.clean_scans < 0:
            raise ValueError("clean_scans must be a nonnegative integer")
        if self.external_busy_until is not None and (
            type(self.external_busy_until) not in (int, float)
            or not math.isfinite(self.external_busy_until)
        ):
            raise ValueError("external_busy_until must be a finite timestamp or None")
        if self.fenced_at is not None and (
            type(self.fenced_at) not in (int, float)
            or not math.isfinite(self.fenced_at)
        ):
            raise ValueError("fenced_at must be a finite timestamp or None")
        if self.status == "FENCED":
            fences = self.fences or {
                "operator": DeviceFence(
                    self.fence_reason, self.fenced_at, self.fenced_by
                )
            }
            primary = fences.get("operator") or fences[min(fences)]
            object.__setattr__(self, "fences", fences)
            object.__setattr__(self, "fence_reason", primary.reason)
            object.__setattr__(self, "fenced_at", primary.fenced_at)
            object.__setattr__(self, "fenced_by", primary.fenced_by)


@dataclass(frozen=True)
class ContentionEvent:
    """Sanitized external contention observation captured during a run.

    Parameters
    ----------
    observed_at : float
        Epoch timestamp when foreign contention was observed.
    foreign_pid_count : int, optional
        Number of foreign compute PIDs observed on the leased GPU.
    memory_used_mib : int, optional
        Observed GPU memory usage in MiB at the contention sample.
    utilization_pct : int, optional
        Observed GPU utilization percentage at the contention sample.
    gpu_uuid : str, optional
        Canonical UUID of the affected GPU.
    """

    observed_at: float
    foreign_pid_count: int = 0
    memory_used_mib: int = 0
    utilization_pct: int = 0
    gpu_uuid: str = ""

    def __post_init__(self) -> None:
        if type(self.observed_at) not in (int, float) or not math.isfinite(
            self.observed_at
        ):
            raise ValueError("ContentionEvent.observed_at must be finite")
        for field_name in (
            "foreign_pid_count",
            "memory_used_mib",
            "utilization_pct",
        ):
            value = getattr(self, field_name)
            if type(value) is not int or value < 0:
                raise ValueError(
                    f"ContentionEvent.{field_name} must be a nonnegative integer"
                )


def _normalize_uuid_tuple(
    value: tuple[str, ...] | list[str] | None, name: str, *, allow_none: bool
) -> tuple[str, ...] | None:
    if value is None:
        if allow_none:
            return None
        raise ValueError(f"{name} must not be None")
    if isinstance(value, list):
        items = tuple(value)
    elif isinstance(value, tuple):
        items = value
    else:
        raise TypeError(f"{name} must be a sequence of GPU UUIDs")
    if any(not isinstance(item, str) or not item for item in items):
        raise ValueError(f"{name} entries must be non-empty GPU UUID strings")
    if len(set(items)) != len(items):
        raise ValueError(f"{name} must not contain duplicate GPU UUIDs")
    return items


@dataclass(frozen=True)
class Pool:
    """Persisted membership and operator intent for the host pool.

    A blank generation identifies a legacy record until its first transaction.
    Legacy records (with ``eligible_uuids=None`` and ``eligible_all=False``)
    retain contiguous ``0..count-1`` index membership and signal all members
    when ``standby_gpus is None`` and ``signal_bytes > 0``.
    """

    count: int
    provider: str
    generation: str = ""
    revision: int = 0
    desired_state: Literal["active", "stopped"] = "active"
    signal_bytes: int = 0
    eligible_uuids: tuple[str, ...] | None = None
    excluded_uuids: tuple[str, ...] = ()
    max_gpus: int | None = None
    standby_gpus: int | None = None
    pins: dict[str, DevicePin] = field(default_factory=dict)
    eligible_all: bool = False

    def __post_init__(self) -> None:
        if type(self.count) is not int or self.count <= 0:
            raise ValueError("GPU count must be a positive integer")
        if self.provider not in {"nvidia", "amd", "fake"}:
            raise ValueError("Unknown pool GPU provider")
        if self.desired_state not in {"active", "stopped"}:
            raise ValueError("Unknown desired pool state")
        if type(self.revision) is not int or self.revision < 0:
            raise ValueError("Pool revision must be a nonnegative integer")
        if (
            type(self.signal_bytes) is not int
            or not 0 <= self.signal_bytes <= MAX_SIGNAL_BYTES
        ):
            raise ValueError("Signal size must be a nonnegative byte count in range")
        if self.signal_bytes and self.provider == "amd":
            raise ValueError("VRAM signaling is not supported for AMD pools")
        if type(self.eligible_all) is not bool:
            raise ValueError("eligible_all must be a boolean")

        eligible = _normalize_uuid_tuple(
            self.eligible_uuids, "eligible_uuids", allow_none=True
        )
        if eligible is not None and len(eligible) == 0:
            raise ValueError("eligible_uuids must be non-empty when specified")
        if eligible is not None and self.eligible_all:
            raise ValueError("eligible_all cannot be True when eligible_uuids is set")
        object.__setattr__(self, "eligible_uuids", eligible)

        excluded = _normalize_uuid_tuple(
            self.excluded_uuids, "excluded_uuids", allow_none=False
        )
        assert excluded is not None
        object.__setattr__(self, "excluded_uuids", excluded)

        if self.max_gpus is not None and (
            type(self.max_gpus) is not int or self.max_gpus <= 0
        ):
            raise ValueError("max_gpus must be a positive integer")
        if self.standby_gpus is not None and (
            type(self.standby_gpus) is not int or self.standby_gpus < 0
        ):
            raise ValueError("standby_gpus must be a nonnegative integer")

        if not isinstance(self.pins, dict):
            raise TypeError("pins must be a mapping from GPU UUID to DevicePin")
        normalized_pins: dict[str, DevicePin] = {}
        for uuid_key, pin_value in self.pins.items():
            if not isinstance(uuid_key, str) or not uuid_key:
                raise ValueError("Pin keys must be non-empty GPU UUID strings")
            if isinstance(pin_value, DevicePin):
                normalized_pins[uuid_key] = pin_value
            elif isinstance(pin_value, dict):
                normalized_pins[uuid_key] = DevicePin(**pin_value)
            else:
                raise TypeError("Pin values must be DevicePin instances")
        object.__setattr__(self, "pins", normalized_pins)

    def is_member(self, index: int, identity: str) -> bool:
        """Return whether a physical GPU belongs to this pool's eligible set.

        Parameters
        ----------
        index : int
            Live host GPU index reported by the provider.
        identity : str
            Canonical GPU UUID reported by the provider.

        Returns
        -------
        bool
            True when the GPU is eligible and not excluded.
        """
        if identity in self.excluded_uuids:
            return False
        if self.eligible_uuids is not None:
            return identity in self.eligible_uuids
        if self.eligible_all:
            return True
        return 0 <= index < self.count

    def effective_standby_target(
        self, eligible_unleased_count: int, active_leased_count: int
    ) -> int:
        """Compute how many unleased eligible GPUs should hold standby signals.

        Parameters
        ----------
        eligible_unleased_count : int
            Count of currently unleased, clean, eligible GPUs.
        active_leased_count : int
            Count of currently leased GPUs held by the team.

        Returns
        -------
        int
            Target number of unleased GPUs to hold in ``STANDBY``.
        """
        if self.signal_bytes <= 0 or eligible_unleased_count <= 0:
            return 0
        desired = (
            eligible_unleased_count
            if self.standby_gpus is None
            else self.standby_gpus
        )
        if self.max_gpus is not None:
            remaining_cap = max(0, self.max_gpus - active_leased_count)
            desired = min(desired, remaining_cap)
        return max(0, min(desired, eligible_unleased_count))


@dataclass(frozen=True)
class SignalObservation:
    """Observed allocation for one member, keyed to its pool and service.

    Persisted observations are informational. Only the owning service can use
    current observations and live handles to adjust GPU usage.
    """

    generation: str
    revision: int
    instance: str
    uuid: str | None
    actual_bytes: int | None
    ready: bool
    observed_at: float
    error: str | None = None


@dataclass(frozen=True)
class Lease:
    """Ownership and accounting for one GPU within a grant."""

    gpu: int
    grant: str
    owner: Peer
    label: str
    kind: str
    started: float
    heartbeat: float
    expires: float | None = None
    note: str = ""
    request_id: str = ""
    partial: bool = False
    released: bool = False
    device: str = ""
    attached: bool = False
    role: str = "agent"
    priority: int = 50
    clean_vram: bool = False
    idle_profile: IdleProfile = "normal"

    def __post_init__(self) -> None:
        if self.role not in ALL_ROLES:
            raise ValueError(f"Unknown lease role {self.role!r}")
        if type(self.priority) is not int:
            raise ValueError("Lease priority must be an integer")
        if self.idle_profile not in IDLE_PROFILES:
            raise ValueError(f"Unknown idle profile {self.idle_profile!r}")


@dataclass(frozen=True)
class Request:
    """Validated allocation settings for an immediate request or waiter."""

    count: int
    ids: tuple[int, ...]
    kind: str
    duration: float
    wait: float | None
    nonblock: bool
    force: bool
    label: str
    note: str
    threshold: int
    role: str = "agent"
    priority: int = 50
    clean_vram: bool = False
    idle_profile: IdleProfile = "normal"
    exclude_uuids: tuple[str, ...] = ()
    uuids: tuple[str, ...] = ()
    eligible_uuids: tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        if isinstance(self.ids, list):
            object.__setattr__(self, "ids", tuple(self.ids))
        exclude = _normalize_uuid_tuple(
            self.exclude_uuids, "exclude_uuids", allow_none=False
        )
        assert exclude is not None
        object.__setattr__(self, "exclude_uuids", exclude)
        uuids = _normalize_uuid_tuple(self.uuids, "uuids", allow_none=False)
        assert uuids is not None
        object.__setattr__(self, "uuids", uuids)
        eligible = _normalize_uuid_tuple(
            self.eligible_uuids, "eligible_uuids", allow_none=True
        )
        if eligible is not None and (not eligible or self.ids or self.uuids):
            raise ValueError("eligible_uuids requires non-empty count-based selection")
        object.__setattr__(self, "eligible_uuids", eligible)
        if self.role not in ALL_ROLES:
            raise ValueError(f"Unknown request role {self.role!r}")
        if type(self.priority) is not int:
            raise ValueError("Request priority must be an integer")
        if self.idle_profile not in IDLE_PROFILES:
            raise ValueError(f"Unknown idle profile {self.idle_profile!r}")

    @property
    def size(self) -> int:
        """Return the requested number of GPUs."""
        return len(self.uuids) or len(self.ids) or self.count


@dataclass(frozen=True)
class Waiter:
    """A persisted queue position and the process that can resume it."""

    request_id: str
    owner: Peer
    request: Request
    enqueued: float
    heartbeat: float


@dataclass(frozen=True)
class History:
    """One GPU usage interval recorded for a completed grant."""

    gpu: int
    grant: str
    owner: Peer
    label: str
    kind: str
    start: float
    end: float
    device: str = ""
    role: str = "agent"
    quality: RunQuality = "good"
    contention_events: tuple[ContentionEvent, ...] = ()
    peak_foreign_memory_mib: int = 0
    peak_foreign_utilization: int = 0
    max_foreign_pids: int = 0

    def __post_init__(self) -> None:
        if self.role not in ALL_ROLES:
            raise ValueError(f"Unknown history role {self.role!r}")
        if self.quality not in RUN_QUALITIES:
            raise ValueError(f"Unknown run quality {self.quality!r}")
        raw_events = self.contention_events
        if isinstance(raw_events, list):
            raw_events = tuple(raw_events)
        normalized = tuple(
            event if isinstance(event, ContentionEvent) else ContentionEvent(**event)
            for event in raw_events
        )
        object.__setattr__(self, "contention_events", normalized)
        for field_name in (
            "peak_foreign_memory_mib",
            "peak_foreign_utilization",
            "max_foreign_pids",
        ):
            value = getattr(self, field_name)
            if type(value) is not int or value < 0:
                raise ValueError(f"History.{field_name} must be a nonnegative integer")


@dataclass(frozen=True)
class Outcome:
    """The recorded outcome of a retriable allocation request."""

    owner: Peer
    state: str
    ids: tuple[int, ...]
    grant: str
    at: float
    uuids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if isinstance(self.ids, list):
            object.__setattr__(self, "ids", tuple(self.ids))
        uuids = _normalize_uuid_tuple(self.uuids, "uuids", allow_none=False)
        assert uuids is not None
        object.__setattr__(self, "uuids", uuids)


@dataclass
class State:
    """Pool records within an isolated storage transaction."""

    pool: Pool | None = None
    leases: dict[int, Lease] = field(default_factory=dict)
    queue: dict[str, Waiter] = field(default_factory=dict)
    history: list[History] = field(default_factory=list)
    outcomes: dict[str, Outcome] = field(default_factory=dict)
    last_released: dict[int, float] = field(default_factory=dict)
    signals: dict[int, SignalObservation] = field(default_factory=dict)
    device_states: dict[str, DeviceStateRecord] = field(default_factory=dict)


def assign_pool_generation(state: State) -> None:
    """Assign a stable generation before publishing a legacy or new pool."""
    if state.pool is not None and not state.pool.generation:
        state.pool = replace(state.pool, generation=uuid4().hex)


class Store(Protocol):
    """Atomic persistence interface shared by the service backends."""

    def transaction(self) -> AbstractContextManager[State]:
        """Open a write transaction and publish changes on successful exit."""
        ...

    def snapshot(self) -> State:
        """Return a consistent, independent read snapshot."""
        ...


def proc_start(pid: int) -> int | None:
    """Return the Linux process start tick, or None when it has exited.

    Raises
    ------
    OSError
        The process exists but its identity cannot be read.
    """
    if pid <= 0:
        return None
    try:
        line = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8", errors="replace")
    except FileNotFoundError as exc:
        # A hidepid mount can mask a live process with ENOENT.
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return None
        raise OSError(f"Cannot read identity for PID {pid}") from exc
    fields = line.rpartition(") ")[2].split()
    if len(fields) < 20:
        raise OSError(f"Incomplete process identity for PID {pid}")
    if fields[0] in {"Z", "X", "x"}:
        return None
    try:
        return int(fields[19])
    except ValueError as exc:
        raise OSError(f"Invalid process start tick for PID {pid}") from exc


def boot_id() -> str:
    """Return the identity of the running Linux kernel boot."""
    return Path("/proc/sys/kernel/random/boot_id").read_text(encoding="ascii").strip()


def process_alive(peer: Peer) -> bool | None:
    """Check a stored process identity, keeping unreadable identities uncertain."""
    if not peer.boot or peer.start <= 0:
        return None
    try:
        if peer.boot != boot_id():
            return False
        return proc_start(peer.pid) == peer.start
    except OSError:
        return None


@dataclass(frozen=True)
class _Row:
    bucket: str
    key: str
    data: str


def _decode_record[Record: (Lease, Waiter, History, Outcome)](
    kind: type[Record], encoded: str
) -> Record:
    row: dict[str, Any] = json.loads(encoded)
    row["owner"] = Peer(**row["owner"])
    if kind is Waiter:
        request_row = dict(row["request"])
        request_row["ids"] = tuple(request_row["ids"])
        if "exclude_uuids" in request_row:
            request_row["exclude_uuids"] = tuple(request_row["exclude_uuids"])
        if "uuids" in request_row:
            request_row["uuids"] = tuple(request_row["uuids"])
        row["request"] = Request(**request_row)
    elif kind is Outcome:
        row["ids"] = tuple(row["ids"])
        if "uuids" in row:
            row["uuids"] = tuple(row["uuids"])
    elif kind is History and "contention_events" in row:
        row["contention_events"] = tuple(
            ContentionEvent(**event) for event in row["contention_events"]
        )
    return kind(**row)


def _decode_device_state(row: dict[str, Any]) -> DeviceStateRecord:
    fences = {
        owner: DeviceFence(**fence) for owner, fence in row.get("fences", {}).items()
    }
    return DeviceStateRecord(**(row | {"fences": fences}))


def _load(connection: sqlite3.Connection) -> State:
    state = State()
    for bucket, key, data in connection.execute(
        "SELECT bucket, key, data FROM records"
    ):
        if bucket == "pool":
            state.pool = Pool(**json.loads(data))
        elif bucket == "lease":
            state.leases[int(key)] = _decode_record(Lease, data)
        elif bucket == "queue":
            state.queue[key] = _decode_record(Waiter, data)
        elif bucket == "history":
            state.history.append(_decode_record(History, data))
        elif bucket == "outcome":
            state.outcomes[key] = _decode_record(Outcome, data)
        elif bucket == "released":
            state.last_released[int(key)] = float(data)
        elif bucket == "signal":
            state.signals[int(key)] = SignalObservation(**json.loads(data))
        elif bucket == "device_state":
            state.device_states[key] = _decode_device_state(json.loads(data))
        else:
            raise sqlite3.DatabaseError(f"Unknown pool record type {bucket!r}")
    return state


def _rows(state: State) -> dict[tuple[str, str], _Row]:
    rows = []
    if state.pool:
        rows.append(_Row("pool", "pool", json.dumps(asdict(state.pool))))
    for bucket, records in (
        ("lease", ((str(gpu), value) for gpu, value in state.leases.items())),
        ("queue", state.queue.items()),
        ("history", ((f"{row.grant}:{row.gpu}", row) for row in state.history)),
        ("outcome", state.outcomes.items()),
        ("signal", ((str(gpu), value) for gpu, value in state.signals.items())),
        ("device_state", state.device_states.items()),
    ):
        rows.extend(
            _Row(bucket, key, json.dumps(asdict(value))) for key, value in records
        )
    rows.extend(
        _Row("released", str(gpu), str(at)) for gpu, at in state.last_released.items()
    )
    return {(row.bucket, row.key): row for row in rows}


class SQLiteStore:
    """Persist independent pool records using short SQLite transactions."""

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        with closing(self._connect()) as connection:
            connection.execute(
                """CREATE TABLE IF NOT EXISTS records (
                    bucket TEXT NOT NULL,
                    key TEXT NOT NULL,
                    data TEXT NOT NULL,
                    PRIMARY KEY (bucket, key)
                ) WITHOUT ROWID"""
            )

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.path, isolation_level=None, timeout=10)

    @contextmanager
    def transaction(self) -> Iterator[State]:
        """Yield a mutable snapshot and commit its changed rows atomically."""
        with closing(self._connect()) as connection:
            connection.execute("BEGIN IMMEDIATE")
            state = _load(connection)
            before = copy.deepcopy(state)
            yield state
            assign_pool_generation(state)
            if before != state:
                previous = _rows(before)
                updated = _rows(state)
                connection.executemany(
                    "DELETE FROM records WHERE bucket = ? AND key = ?",
                    previous.keys() - updated.keys(),
                )
                connection.executemany(
                    """INSERT INTO records(bucket, key, data) VALUES (?, ?, ?)
                    ON CONFLICT(bucket, key) DO UPDATE SET data = excluded.data""",
                    (
                        (row.bucket, row.key, row.data)
                        for key, row in updated.items()
                        if row != previous.get(key)
                    ),
                )
            connection.commit()

    def snapshot(self) -> State:
        """Read a consistent snapshot using a separate database connection."""
        with closing(self._connect()) as connection:
            return _load(connection)
