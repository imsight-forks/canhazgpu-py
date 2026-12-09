"""Exercise persistence of pool intent separately from owned grants."""

import sqlite3
from dataclasses import replace
from pathlib import Path

import pytest

from canhazgpu.state import History, Lease, Peer, Pool, SignalObservation, SQLiteStore


@pytest.mark.parametrize(
    "settings", [{"count": 0}, {"signal_bytes": -1}, {"signal_bytes": True}]
)
def test_pool_rejects_invalid_settings(settings: dict[str, int]) -> None:
    with pytest.raises(ValueError):
        replace(Pool(2, "fake"), **settings)


def test_pool_migrates_and_preserves_existing_rows(tmp_path: Path) -> None:
    database = tmp_path / "state.sqlite"
    store = SQLiteStore(database)
    with sqlite3.connect(database) as connection:
        connection.execute(
            "INSERT INTO records VALUES ('pool', 'pool', ?)",
            ('{"count": 2, "provider": "fake"}',),
        )
    assert store.snapshot().pool == Pool(2, "fake")
    with store.transaction():
        pass
    pool = store.snapshot().pool
    assert pool is not None and pool.generation
    owner = Peer(1000, 25, 42, "boot", "owner")
    lease = Lease(0, "active", owner, "owner", "manual", 10, 10, expires=20)
    past = History(1, "past", owner, "owner", "run", 1, 2)
    observation = SignalObservation(
        pool.generation, 1, "instance", "fake:0", 512, True, 12
    )
    stopped = replace(pool, desired_state="stopped", revision=1, signal_bytes=512)
    with store.transaction() as state:
        state.pool = stopped
        state.leases[0] = lease
        state.history.append(past)
        state.signals[0] = observation
    recovered = SQLiteStore(database).snapshot()
    assert recovered.pool == stopped
    assert recovered.leases == {0: lease}
    assert recovered.history == [past]
    assert recovered.signals == {0: observation}
    with pytest.raises(RuntimeError, match="abort"), store.transaction() as state:
        state.pool = None
        state.signals.clear()
        raise RuntimeError("abort")
    assert store.snapshot() == recovered
    with store.transaction() as state:
        state.pool = None
        state.leases.clear()
        state.signals.clear()
    assert SQLiteStore(database).snapshot().pool is None
    with store.transaction() as state:
        state.pool = Pool(1, "fake", desired_state="stopped")
    recreated = store.snapshot()
    assert recreated.pool is not None and recreated.pool.generation != pool.generation
    assert recreated.signals == {} and recreated.history == [past]
