"""Durable pool records and the SQLite transaction boundary."""

from __future__ import annotations

import copy
import json
import os
import sqlite3
from collections.abc import Iterator
from contextlib import AbstractContextManager, closing, contextmanager
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Literal, Protocol
from uuid import uuid4

MAX_SIGNAL_BYTES = 2**63 - 1


@dataclass(frozen=True)
class Peer:
    """A local OS account and the identity of one of its processes."""

    uid: int
    pid: int
    start: int
    boot: str
    user: str


@dataclass(frozen=True)
class Pool:
    """Persisted membership and operator intent for the host pool.

    A blank generation identifies a legacy record until its first transaction.
    """

    count: int
    provider: str
    generation: str = ""
    revision: int = 0
    desired_state: Literal["active", "stopped"] = "active"
    signal_bytes: int = 0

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

    @property
    def size(self) -> int:
        """Return the requested number of GPUs."""
        return len(self.ids) or self.count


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


@dataclass(frozen=True)
class Outcome:
    """The recorded outcome of a retriable allocation request."""

    owner: Peer
    state: str
    ids: tuple[int, ...]
    grant: str
    at: float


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
        row["request"]["ids"] = tuple(row["request"]["ids"])
        row["request"] = Request(**row["request"])
    elif kind is Outcome:
        row["ids"] = tuple(row["ids"])
    return kind(**row)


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
