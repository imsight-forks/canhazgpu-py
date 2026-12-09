# Reuse a Go deployment's Redis data

Existing Go installations can run the Python service against the same Redis pool. Install the `redis` extra and keep the Redis endpoint active.

```bash
uv tool install 'canhazgpu-py[redis]'
canhazgpu-py service start --backend redis \
  --redis-host localhost --redis-port 6379 --redis-db 0
canhazgpu-py status --json
canhazgpu-py report --json
```

Before cutover, allow Go-managed runs to finish and have waiting requests finish or cancel. Stop invoking Go clients and observers for this pool so the Python service becomes the sole writer. Start the Python service against the existing database, then verify the provider, card count, manual holds, and usage reports before resuming work. The service reads the initialized pool from Redis. On a host operated with several pools over time, manage the correct service launch record explicitly with `--launch-path`.

The Redis backend retains the reference keyspace, timestamp encodings, and usage history. Python extension records hold pool lifecycle, signal policy, observations, and owner-scoped GPU fences. A Go pool without those records opens as active with signaling disabled. Before rollback, set the signal to zero and confirm its allocations have been released. Resolve active fences before switching back because the Go client cannot enforce them. Leave the pool active because Go does not enforce Python's stopped or draining state. Drain Python runs and waiters, stop the Python service, and switch callers back to the pinned Go executable with the original endpoint. Manual holds and usage history carry through this sequence.

The base installation reports the required extra if Redis is selected. An inaccessible configured endpoint fails startup and identifies the endpoint. Legacy connection flags on client requests must match the running Redis-backed service.
