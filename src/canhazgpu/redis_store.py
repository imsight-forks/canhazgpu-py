"""Redis persistence for deployments using the reference Go keyspace."""

from __future__ import annotations

import copy
import hashlib
import json
import pwd
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict
from datetime import UTC, datetime
from threading import RLock
from typing import Any, cast

from redis import Redis
from redis.client import Pipeline
from redis.exceptions import RedisError, WatchError

from .state import (
    History,
    Lease,
    Outcome,
    Peer,
    Pool,
    SignalObservation,
    State,
    Waiter,
    _decode_device_state,
    _decode_record,
    assign_pool_generation,
)

_PREFIX = "canhazgpu:"
_COUNT = _PREFIX + "gpu_count"
_PROVIDER = _PREFIX + "provider"
_GPU = _PREFIX + "gpu:"
_RELEASED = _PREFIX + "last_released:"
_QUEUE = _PREFIX + "queue"
_ENTRY = _PREFIX + "queue:entry:"
_HISTORY = _PREFIX + "usage_history_sorted"
_OUTCOMES = _PREFIX + "py:outcomes"
_POOL = _PREFIX + "py:pool"
_SIGNALS = _PREFIX + "py:signals"
_DEVICE_STATES = _PREFIX + "py:device_states"
_GENERATION = _PREFIX + "py:generation"
_META = "_canhazgpu_py"
_HISTORY_TTL = 90 * 24 * 3600


class RedisStoreError(RuntimeError):
    """Report a Redis transport or reference codec failure."""


def _stamp(value: Any) -> float:
    if value is None or value == "" or str(value).startswith("0001-01-01"):
        return 0.0
    try:
        return float(value)
    except (TypeError, ValueError):
        return datetime.fromisoformat(value).timestamp()


def _wire_time(value: float) -> str:
    return datetime.fromtimestamp(value, UTC).isoformat().replace("+00:00", "Z")


def _legacy_peer(user: str) -> Peer:
    try:
        uid = pwd.getpwnam(user).pw_uid
    except KeyError:
        uid = -1
    return Peer(uid, 0, 0, "", user)


def _legacy_id(data: str) -> str:
    return "go-" + hashlib.sha256(data.encode()).hexdigest()


def _lease(index: int, raw: str) -> Lease | None:
    record = json.loads(raw)
    if not record.get("user"):
        return None
    if _META in record:
        return _decode_record(Lease, json.dumps(record[_META]))
    if record["type"] != "manual" or record.get("partial_queue_id"):
        raise RedisStoreError(
            "Drain Go runs and queued requests before starting the Python service"
        )
    return Lease(
        gpu=index,
        grant=_legacy_id(f"{index}:{raw}"),
        owner=_legacy_peer(record.get("actual_user") or record["user"]),
        label=record["user"],
        kind="manual",
        started=_stamp(record["start_time"]),
        heartbeat=_stamp(record.get("last_heartbeat")),
        expires=_stamp(record.get("expiry_time")) or None,
        note=record.get("note", ""),
    )


def _encode_lease(value: Lease) -> str:
    return json.dumps(
        {
            "user": value.label,
            "actual_user": value.owner.user,
            "type": value.kind,
            "start_time": value.started,
            "last_heartbeat": value.heartbeat or None,
            "expiry_time": value.expires,
            "note": value.note,
            "partial_queue_id": value.request_id if value.partial else "",
            _META: asdict(value),
        }
    )


def _history(raw: str) -> History:
    record = json.loads(raw)
    if _META in record:
        return _decode_record(History, json.dumps(record[_META]))
    return History(
        int(record["gpu_id"]),
        _legacy_id(raw),
        _legacy_peer(record["user"]),
        record["user"],
        record["reservation_type"],
        _stamp(record["start_time"]),
        _stamp(record["end_time"]),
    )


def _encode_history(value: History) -> str:
    return json.dumps(
        {
            "user": value.label,
            "gpu_id": value.gpu,
            "start_time": _wire_time(value.start),
            "end_time": _wire_time(value.end),
            "duration_seconds": value.end - value.start,
            "reservation_type": value.kind,
            _META: asdict(value),
        }
    )


def _encode_waiter(waiter: Waiter, leases: dict[int, Lease]) -> str:
    req = waiter.request
    return json.dumps(
        {
            "id": waiter.request_id,
            "user": req.label,
            "actual_user": waiter.owner.user,
            "requested_count": req.count,
            "requested_ids": req.ids,
            "allocated_gpus": sorted(
                lease.gpu
                for lease in leases.values()
                if lease.partial and lease.request_id == waiter.request_id
            ),
            "reservation_type": req.kind,
            "expiry_duration": int(req.duration * 1e9),
            "note": req.note,
            "enqueue_time": _wire_time(waiter.enqueued),
            "last_heartbeat": _wire_time(waiter.heartbeat),
            "wait_timeout": _wire_time(waiter.enqueued + req.wait)
            if req.wait is not None
            else None,
            _META: asdict(waiter),
        }
    )


class RedisStore:
    """Read the Go schema and publish allocation changes in Redis transactions."""

    def __init__(self, host: str, port: int, database: int) -> None:
        self._transaction_lock = RLock()
        self.endpoint = f"{host}:{port}/{database}"
        self.client = Redis(
            host=host,
            port=port,
            db=database,
            decode_responses=True,
            socket_timeout=3,
            socket_connect_timeout=3,
        )
        try:
            self.client.ping()
        except RedisError as exc:
            raise RedisStoreError(
                f"Cannot connect to Redis at {self.endpoint}: {exc}"
            ) from exc

    def _load(self, reader: Pipeline) -> tuple[State, bool]:
        state = State()
        count = cast(str | None, reader.get(_COUNT))
        if count is not None:
            provider = cast(str | None, reader.get(_PROVIDER))
            state.pool = Pool(int(count), provider or "nvidia")
            metadata = cast(str | None, reader.get(_POOL))
            if metadata:
                saved = Pool(**json.loads(metadata))
                if (saved.count, saved.provider) == (
                    state.pool.count,
                    state.pool.provider,
                ):
                    state.pool = saved
                    signals = cast(str | None, reader.get(_SIGNALS))
                    if signals:
                        state.signals = {
                            int(index): SignalObservation(**record)
                            for index, record in json.loads(signals).items()
                            if record["generation"] == saved.generation
                        }
                    device_states = cast(str | None, reader.get(_DEVICE_STATES))
                    if device_states:
                        saved_states = json.loads(device_states)
                        if saved_states["generation"] == saved.generation:
                            state.device_states = {
                                uuid: _decode_device_state(record)
                                for uuid, record in saved_states["records"].items()
                            }
            keys = sorted(
                key
                for key in reader.scan_iter(match=_GPU + "*")
                if key.removeprefix(_GPU).isdecimal()
            )
            if keys:
                for key, raw in zip(
                    keys, cast(list[str | None], reader.mget(keys)), strict=True
                ):
                    index = int(key.removeprefix(_GPU))
                    if raw is None:
                        continue
                    lease = _lease(index, raw)
                    if lease is not None:
                        state.leases[index] = lease
                    released = _stamp(json.loads(raw).get("last_released"))
                    if released:
                        state.last_released[index] = released
            for key in reader.scan_iter(match=_RELEASED + "*"):
                if not key.removeprefix(_RELEASED).isdecimal():
                    continue
                raw = cast(str | None, reader.get(key))
                if raw is None:
                    continue
                try:
                    value = json.loads(raw)
                except ValueError:
                    value = raw
                if isinstance(value, dict):
                    value = value.get("last_released")
                released = _stamp(value)
                if released:
                    state.last_released[int(key.removeprefix(_RELEASED))] = released
        for key in cast(list[str], reader.zrange(_QUEUE, 0, -1)):
            raw = cast(str | None, reader.get(_ENTRY + key))
            if raw is None:
                continue
            record = json.loads(raw)
            if _META not in record:
                raise RedisStoreError(
                    "Drain Go queued requests before starting the Python service"
                )
            state.queue[key] = _decode_record(Waiter, json.dumps(record[_META]))
        history = cast(list[str], reader.zrange(_HISTORY, 0, -1))
        legacy = not history
        if legacy:
            keys = list(reader.scan_iter(match=_PREFIX + "usage_history:*"))
            history = (
                [
                    row
                    for row in cast(list[str | None], reader.mget(keys))
                    if row is not None
                ]
                if keys
                else []
            )
        state.history = [_history(row) for row in history]
        raw = cast(str | None, reader.get(_OUTCOMES))
        if raw:
            state.outcomes = {
                key: _decode_record(Outcome, value)
                for key, value in json.loads(raw).items()
            }
        return state, legacy and bool(history)

    def _save(
        self, writer: Pipeline, before: State, after: State, migrate: bool
    ) -> None:
        if before.pool != after.pool:
            if after.pool is None:
                writer.delete(_COUNT, _PROVIDER, _POOL, _SIGNALS, _DEVICE_STATES)
            else:
                writer.set(_COUNT, after.pool.count)
                writer.set(_PROVIDER, after.pool.provider)
                writer.set(_POOL, json.dumps(asdict(after.pool)))
        if before.signals != after.signals and after.pool is not None:
            if after.signals:
                writer.set(
                    _SIGNALS,
                    json.dumps(
                        {index: asdict(value) for index, value in after.signals.items()}
                    ),
                )
            else:
                writer.delete(_SIGNALS)
        if before.device_states != after.device_states and after.pool is not None:
            if after.device_states:
                writer.set(
                    _DEVICE_STATES,
                    json.dumps(
                        {
                            "generation": after.pool.generation,
                            "records": {
                                uuid: asdict(record)
                                for uuid, record in after.device_states.items()
                            },
                        }
                    ),
                )
            else:
                writer.delete(_DEVICE_STATES)
        gpu_ids = (
            set(before.leases)
            | set(before.last_released)
            | set(after.leases)
            | set(after.last_released)
        )
        for index in gpu_ids:
            old, new = before.leases.get(index), after.leases.get(index)
            released = after.last_released.get(index)
            if old == new and before.last_released.get(index) == released:
                continue
            if new is not None:
                writer.set(f"{_GPU}{index}", _encode_lease(new))
            elif released is not None and after.pool is not None:
                writer.set(
                    f"{_GPU}{index}",
                    json.dumps({"last_released": _wire_time(released)}),
                )
            else:
                writer.delete(f"{_GPU}{index}")
            if released is not None and after.pool is not None:
                writer.set(
                    f"{_RELEASED}{index}",
                    json.dumps({"last_released": _wire_time(released)}),
                )
            else:
                writer.delete(f"{_RELEASED}{index}")
        for key in before.queue.keys() - after.queue.keys():
            writer.zrem(_QUEUE, key)
            writer.delete(_ENTRY + key)
        for key, waiter in after.queue.items():
            encoded = _encode_waiter(waiter, after.leases)
            old_waiter = before.queue.get(key)
            if (
                old_waiter is None
                or _encode_waiter(old_waiter, before.leases) != encoded
            ):
                writer.zadd(_QUEUE, {key: int(waiter.enqueued * 1e9)})
                writer.set(_ENTRY + key, encoded)
        existing = {(row.grant, row.gpu) for row in before.history}
        additions = {
            _encode_history(row): int(row.end)
            for row in after.history
            if migrate or (row.grant, row.gpu) not in existing
        }
        if additions:
            writer.zadd(_HISTORY, additions)
            writer.expire(_HISTORY, _HISTORY_TTL)
        if after.outcomes != before.outcomes:
            writer.set(
                _OUTCOMES,
                json.dumps(
                    {
                        key: json.dumps(asdict(outcome))
                        for key, outcome in after.outcomes.items()
                    }
                ),
            )

    @contextmanager
    def transaction(self) -> Iterator[State]:
        """Yield a mutable view and publish its changes with a generation check."""
        try:
            with self._transaction_lock, self.client.pipeline() as pipeline:
                pipeline.watch(_GENERATION)
                previous, legacy = self._load(pipeline)
                state = copy.deepcopy(previous)
                yield state
                assign_pool_generation(state)
                pipeline.multi()
                if previous != state or legacy:
                    self._save(pipeline, previous, state, legacy)
                    pipeline.incr(_GENERATION)
                else:
                    pipeline.get(_GENERATION)
                pipeline.execute()
        except (RedisError, TypeError, ValueError, KeyError) as exc:
            raise RedisStoreError(
                f"Redis operation failed at {self.endpoint}: {exc}"
            ) from exc

    def snapshot(self) -> State:
        """Read a snapshot consistent with the allocator generation."""
        for attempt in range(5):
            try:
                return self._snapshot()
            except WatchError:
                if attempt == 4:
                    raise RedisStoreError(
                        f"Concurrent Redis updates prevented a consistent snapshot at {self.endpoint}"
                    ) from None
                time.sleep(0.01 * (attempt + 1))
        raise AssertionError("Snapshot retry budget exhausted")

    def _snapshot(self) -> State:
        try:
            with self.client.pipeline() as pipeline:
                pipeline.watch(_GENERATION)
                state, _ = self._load(pipeline)
                pipeline.multi()
                pipeline.get(_GENERATION)
                pipeline.execute()
                return state
        except WatchError:
            raise
        except (RedisError, TypeError, ValueError, KeyError) as exc:
            raise RedisStoreError(
                f"Cannot read Redis at {self.endpoint}: {exc}"
            ) from exc
