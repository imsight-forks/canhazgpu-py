# Design

## Context

See `proposal.md` for motivation and scope. `canhazgpu-py` coordinates shared-host GPUs through three interacting layers: a durable store (`sqlite_store.py` / `redis_store.py`), a reservation and queue state machine (`reservations.py`), a background standby/signal reconciler (`pools.py` + `vram.py`), an IPC service (`service.py`), and a client-side process supervisor (`supervisor.py`). Several defects stem from three root architectural weaknesses: (1) background reconciliation and native `cuMemCreate` calls execute asynchronously without per-device state epochs or optimistic CAS against live store state; (2) `service.py` serializes blocking telemetry subprocesses, `clean_vram_handoff` sleep loops, and per-accept `engine.tick()` under one global `dispatch_lock`; and (3) `reservations.py` and `supervisor.py` assume contiguous `0..N-1` indices, single-PID-namespace ownership, and single-priority queue heads.

## Goals / Non-Goals

**Goals:**
- Make all GPU state and native VRAM transitions strictly serializable per physical GPU UUID against leases, fences, `EXTERNAL_BUSY`, and `max_gpus`.
- Preserve Redis compatibility with the pinned Go reference while supporting arbitrary non-contiguous GPU indices (`>= pool.count`).
- Guarantee deadlock-free, starvation-free priority queueing with at most one active partial-allocation holder.
- Isolate host PID ownership from container PID namespaces and eliminate short-lived subprocess false positives while redacting foreign host process details from unprivileged callers.
- Keep `admin_socket` RPCs responsive under heavy `client_socket` load and guarantee deterministic, race-free daemon shutdown/restart and supervisor teardown.

**Non-Goals:**
- Changing the wire JSON envelope or breaking operator `admin_socket` contracts consumed by KernelBot, Host Watchdog, or `rsi-eval`.
- Adding preemptive killing of running agent leases (priority remains strictly non-preemptive).
- Rewriting `SignalManager` to use a separate child process (in-process `cuMemCreate` stays intact, hardened with per-device locks and epochs).

## Decisions

### 1. Per-Device Epoch Guard and Optimistic CAS in `PoolSignals` + `SignalManager`
- **Decision:** Add a monotonic per-UUID `device_epoch` (incremented under `_publish_lock` whenever a GPU transitions into `LEASED`, `FENCED`, or `EXTERNAL_BUSY` or when `release_device()` is invoked) and serialize per-key native ops in `SignalManager` by always creating/acquiring the `allocation.lock` entry even when releasing a not-yet-allocated key (via a keyed mutex map keyed by `(provider, index)`). `PoolSignals._resize()` captures `(epoch, live_state)` before calling `SignalManager.resize(..., target_bytes, expected_epoch=...)`; inside `allocation.lock`, if `current_epoch != expected_epoch`, allocation aborts immediately without calling `cuMemCreate`. Before every `_resize()` and inside `_publish()`, re-read live `state.leases`, `state.device_states`, `pool.max_gpus`, and `pool.fences`:
  - Never allocate nonzero VRAM onto a `LEASED` GPU (`clean_vram=True` or any active lease), `FENCED` GPU, `EXTERNAL_BUSY` GPU, or beyond `max_gpus`.
  - In `_publish()`, apply per-UUID CAS comparing the probed pre-state against live state: never overwrite any UUID currently in `leased_uuids` with `EXTERNAL_BUSY`, never regress a recovered `IDLE`/`STANDBY`/`LEASED` GPU back to `EXTERNAL_BUSY` from a stale scan, and never publish `ready=True` or `actual_bytes > 0` for a `FENCED` GPU.
  - When an `eligible_uuids` entry is absent from live observations, track it strictly by UUID without synthesizing a fake host GPU index from its list position `pos`.
- **Alternatives considered:** Holding `dispatch_lock` across `nvidia-smi` and `cuMemCreate` calls was rejected because driver calls can take seconds and would reintroduce global starvation.

### 2. Fault-Tolerant Signal Release in `_fence()` and `_report_contention()`
- **Decision:** Wrap `signals.release_device()` inside `_fence()` and `_report_contention()` so that `SignalError` is caught, recorded in the device's signal error field, and does **not** abort the store transaction. The `FENCED` (for the requested `owner`) or `EXTERNAL_BUSY` state is always committed first (or atomically with signal-release best effort) and `fence()` always returns `{"fenced": True, "lease_active": ...}`.
- **Alternatives considered:** Raising `SignalError` to callers was rejected because a wedged/Xid GPU is precisely the case where Watchdog must fence the card and poll `lease_active` until leases drain.

### 3. Arbitrary-Index Redis Store Keys + `WatchError` Retry
- **Decision:** In `RedisStore._load()`, discover all active GPU keys by scanning/tracking `canhazgpu:gpu:*` (and `canhazgpu:last_released:*` / persisted index set) rather than iterating `range(state.pool.count)`. Keep the exact Go-compatible key names (`canhazgpu:gpu:<index>`, `canhazgpu:last_released:<index>`) so Go rollbacks remain compatible when contiguous indices are used, and preserve indices `>= pool.count` during cleanup in `_save()`. Wrap `RedisStore.snapshot()` in the same bounded `WatchError` retry loop already used by `update()`.
- **Alternatives considered:** Storing all leases in a single JSON blob was rejected because it breaks the Go-compatible `canhazgpu:gpu:<index>` schema required by `canhazgpu-reservations`.

### 4. Single-Partial-Holder Priority Queue & Fair Claim Admission
- **Decision:**
  - Before advancing the queue in `_advance()`, scan all queued waiters and release any `partial=True` leases whose GPU is now `FENCED`, `EXTERNAL_BUSY`, excluded, unpinned/repinned away from the waiter, or outside its `eligible_uuids`.
  - Enforce the invariant that **only `_head(state)` may hold partial allocations**: whenever `_head(state)` changes (e.g., a higher-priority `judge` arrives ahead of a waiting `agent`), immediately release all `partial=True` leases held by non-head waiters before attempting to allocate for `_head(state)`.
  - In `_claim()`, before allowing an immediate grant to bypass the queue, verify that: (a) taking the requested GPUs does not consume a `max_gpus` slot needed by a strictly higher-priority queued waiter, and (b) no strictly higher-priority queued waiter is eligible for any of those GPUs (or blocked on capacity that the incoming lower-priority request would consume).
  - For count-based `clean_vram=True` queued waiters, track failed candidate UUIDs per `(queued_id, uuid)` for the current cycle instead of blacklisting `queued_id` globally, so the waiter tries the next clean eligible GPU immediately.
  - Check `pool.desired_state != "running"` in the post-loop fallback path of `_claim()` so stopping pools never leak grants.
  - In `_claim()` / `_validate_claim_candidates()`, when `exclude_uuids` leaves zero pool-eligible GPUs that match the caller's role/owner pins (even ignoring transient busy states), reject immediately with an explicit unsatisfiable-candidates error (`400`/`busy_exhausted`) instead of enqueueing a permanent head-of-line waiter. `supervisor.py`'s `find_another_gpu` catches this and finishes cleanly with the last degraded attempt's receipt and exit code.
- **Alternatives considered:** Allowing multiple concurrent partial holders with banker's-algorithm checks was rejected as needlessly complex and still prone to external GPU disappearances; single-head partial ownership matches `canhazgpu-reservations` ("Among queued requests the head alone SHALL accumulate eligible partial allocations").

### 5. PID-Namespace-Safe Contention Tracking and Client Redaction
- **Decision:**
  - On `check_contention`, inspect `os.readlink(f"/proc/{peer.pid}/ns/pid")` against the daemon's own `/proc/self/ns/pid` (and inspect `/proc/<pid>/status` `NSpid:` lines when validating descendants).
  - Never union raw caller-supplied `known_pids` blindly onto host PIDs: accept `known_pids` only when the peer is in the host PID namespace *and* each supplied PID is verified to be a descendant (or previously observed daemon-verified descendant `(host_pid, start_ticks)`) of the grant's host `owner.pid`—or translate container-NS PIDs strictly by matching `(ns_ino, inner_pid)` among descendants of the grant's host container supervisor PID.
  - In the daemon, maintain a per-grant bounded set of verified `(host_pid, start_ticks)` tuples observed across polls, and bracket each `nvidia-smi` invocation with `before = _host_descendants(owner_pid)` and `after = _host_descendants(owner_pid)` (treating `before | after | verified_grant_pids` as owned, pruning exited entries whose `(pid, start_ticks)` no longer match live foreign processes). This eliminates false positives for short-lived CUDA helpers exiting between `nvidia-smi` and `/proc` walks and reparented grandchildren during final teardown.
  - When `socket_scope == "client"`, strip raw `foreign_pids` and per-process `pid`/`user`/`name` from `check_contention` responses, keeping `contended`, `foreign_process_count`, `foreign_memory_mib`, `utilization`, and timestamps.
- **Alternatives considered:** Relying solely on `supervisor.py` to prune `seen_owned_pids` was rejected because container PIDs can still collide numerically with unrelated host PIDs and an unprivileged client could still forge `known_pids`.

### 6. Lock Decomposition, Socket Security, and Ordered Daemon Shutdown
- **Decision:**
  - **Authorization (`service.py` + `reservations.py`):** In single-socket `--group` mode, determine `socket_scope` from peer UID/operator check (`"admin"` only if peer UID is root or the service operator UID; `"client"` for all other group members). In `_report_contention()`, when `socket_scope == "client"`, require that the caller currently holds an active non-expired lease (owned by the authenticated peer user) on every reported GPU UUID, clamp cooldown to the configured maximum client cooldown, and check `lease.owner` across **both** full and partial leases (`lease is not None`, removing the `not lease.partial` exemption that allowed quarantining partial judge GPUs).
  - **Socket parent permissions:** Create group-shared socket parent directories explicitly with `0o750` (and `chgrp` to the target group) before binding, instead of relying on `mkdir` under `os.umask(0o077)`.
  - **Unlocking blocking work:** Run `provider.observe()` (with a short TTL snapshot cache of ~0.25–0.5s coalesced across concurrent callers so fleet polls share one `nvidia-smi` invocation) and `clean_vram_handoff` polling loops *outside* `dispatch_lock`. Acquire `dispatch_lock` only for fast store transactions and in-memory queue mutations. Move periodic `engine.tick()` onto a dedicated background timer thread (throttled to `0.25s` minimum interval) instead of executing synchronously on the `selector` accept thread.
  - **Client disconnect & shutdown safety:** Apply explicit per-connection read/write timeouts (e.g., `10s`) and a bounded worker pool / active-thread semaphore. If writing a `claim` grant response fails with `OSError`/`BrokenPipeError`, immediately invoke `abort`/`cancel` for the newly minted grant before returning. On shutdown, stop accepting, set a shutdown flag, wait up to a bounded drain deadline (`5s`) for handler threads to exit, close active client sockets if needed, unlink socket paths only after handlers finish, and release the abstract `\0canhazgpu.allocator.v1` guard last.
- **Alternatives considered:** Moving to `asyncio` was rejected to minimize diff risk and avoid wrapping synchronous SQLite/Redis/ctypes CUDA calls in an event loop refactor.

### 7. Supervisor Process-Tree Teardown, Telemetry Parsing, and CLI/Presentation Polish
- **Decision:**
  - **`supervisor.py`:** Perform and verify an initial `heartbeat` before spawning the child (aborting the claim cleanly if rejected). When stdin/stdout is **not** a TTY, launch the child with `start_new_session=True` and signal the process group (`os.killpg`) on timeout/`SIGTERM`; when interactive (TTY attached), keep the child in the caller's foreground terminal group (preserving `canhazgpu-service` interactive TTY guarantees) and walk `/proc` to collect verified `(pid, start_ticks)` descendants rooted at `child.pid` before signaling them (`SIGINT`/`SIGTERM`, then `SIGKILL` after grace). Wrap the execution block in `try ... finally` so any unexpected exception terminates the child tree and aborts/completes the grant. Retry transient `ServiceUnavailable` on `report_contention`, and let permanent `ServiceError` propagate/log cleanly in `wait_for_idle` and `_report_exit`.
  - **`providers.py`:** In `parse_nvidia()`, parse `util_str` defensively so `[N/A]` (or non-integer utilization tokens) maps to `None` / conservative unknown utilization (never dropping the GPU row; `strict` idle checks treat missing utilization as non-idle unless corroborated, while status/normal tracking retains the device).
  - **`presentation.py` & `cli.py` / `config.py`:** Add `"FENCED": ("⛔ FENCED   ", "magenta")` (and non-color `"FENCED"`) to `_STATUS_COLOR`. Validate CLI arguments upfront to reject positional GPU + `--gpu`, `--nonblock` + `--wait`, and empty string values for `--group`, `--client-group`, `--receipt-path`, and `XDG_STATE_HOME`.

## Risks / Trade-offs

- **Single-socket `--group` scope tightening** → Non-operator scripts that previously relied on a shared `--group` socket for admin commands (`fence`, `role=judge`, `pool-set`) will now be rejected with an authorization error. Mitigation: document that operators/judges MUST connect via `--socket` (operator UID) or dual-socket (`--socket` + `--client-socket`) as already specified in `canhazgpu-arbiter`.
- **Short-TTL telemetry cache coalescing** → Cached telemetry up to 0.25s could delay detecting a brand-new external process by up to 250 ms during burst polling. Mitigation: bypass cache for `clean_vram_handoff` verification and explicit `strict` claim re-checks, and invalidate cache on lease/fence/contention mutations.
- **Interactive TTY vs non-interactive process group signaling** → An interactive workload that explicitly detaches a daemon grandchild into a new session could escape `killpg`, though `/proc` descendant traversal catches still-attached descendants. Mitigation: combine `killpg` (non-TTY) with verified `/proc` descendant collection (both modes).

## Migration Plan

1. Implement and test all fixes in `extern/tracked/canhazgpu-py` first (before applying `harden-unified-gpu-allocation` in `rsi-kernel-study`).
2. Run `pixi run --locked ruff check .`, `pixi run --locked mypy src`, and `pixi run --locked test` (including new concurrency, Redis non-contiguous, namespace, and authorization regression tests).
3. Restart host `canhazgpu-py` daemons using `service restart` (verify zero socket-unlink race and clean recovery of existing state).
4. Rollback is a standard git revert + `service restart`; no incompatible on-disk SQLite or Redis schema migration is introduced.
