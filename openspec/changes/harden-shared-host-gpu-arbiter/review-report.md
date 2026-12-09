# Code Review Report: `canhazgpu-py` Shared-Host Arbiter (Motivation)

- **Date:** 2026-12-09
- **Scope:** Adversarial review of `add-shared-host-gpu-arbiter` (`extern/tracked/canhazgpu-py`, commits `b594694..708efd6`). See `openspec/changes/harden-unified-gpu-allocation/review-report.md` in the parent `rsi-kernel-study` repository for the cross-repo findings covering KernelBot, Host Watchdog, `rsi-eval`, and the campaign broker.
- **Verdict:** Changes Requested — 6 Critical, 9 High, and 6 Medium issues must be fixed before production deployment.

## Automated Checks Baseline

- `pixi run --locked ruff check .`: clean (`All checks passed!`).
- `pixi run --locked mypy src`: clean (`Success: no issues found in 15 source files`).
- `pixi run --locked test`: `152 passed, 1 skipped in 26.11s`.

---

## CRITICAL Issues (C1–C6)

### C1. `PoolSignals.reconcile()` stale-snapshot races corrupt active `LEASED` judge GPUs and allocate VRAM onto `clean_vram=True` runs
- **Locations:** `src/canhazgpu/pools.py:732-745, 768-815, 833-946, 987-1040, 1202`; `src/canhazgpu/reservations.py:2028-2032`.
- **Failure trace:** `reconcile()` snapshots `state` at line 833 without `dispatch_lock`, probes GPUs at line 903, and publishes against the stale snapshot:
  1. A `judge` claims an `IDLE`/`STANDBY` GPU after line 833 and starts its CUDA workload before line 903. `reconcile()` sees the judge's PID against stale `lease=None` and writes `EXTERNAL_BUSY`. `_publish()` (line 812) only skips `record.status in {"IDLE", "STANDBY"}` for `leased_uuids`, not `EXTERNAL_BUSY`. Active judge GPU is overwritten to `EXTERNAL_BUSY`, breaking `verify_grant` (`reservations.py:2028-2032`) and causing `_end()` to preserve the bogus quarantine.
  2. A `judge` claims an `IDLE` GPU with `clean_vram=True` after line 833/903. `_resize()` (lines 732–745) never checks live `current.status == "LEASED"`, `state.leases` (`clean_vram`), or `max_gpus`, allocating `signal_bytes` via `cuMemCreate` onto an active strict-clean judge GPU (and potentially exceeding `max_gpus`).
  3. A stale `EXTERNAL_BUSY(clean_scans=1)` publish can revert an already-recovered `IDLE`/`LEASED` GPU back to `EXTERNAL_BUSY`.
- **Recommended fix:** Re-check live `state.leases` (`clean_vram`, `max_gpus`) inside `_resize()`, enforce per-UUID optimistic CAS in `_publish()` (never overwriting `uuid in leased_uuids` with `EXTERNAL_BUSY`), and re-snapshot after `_probe()`.

### C2. Out-of-order concurrent `_resize(512MiB)` vs `_resize(0)` leaks `cuMemCreate` handles onto `FENCED` / `EXTERNAL_BUSY` GPUs
- **Locations:** `src/canhazgpu/pools.py:732-757, 784-795`; `src/canhazgpu/vram.py:225-239`; `src/canhazgpu/reservations.py:2104, 2235`.
- **Failure trace:** `reconcile()` passes `_resize()` checks for `IDLE` GPU 0 and releases `_publish_lock`/`_lock` at line 748 before calling `self._manager.resize(*key, 512MiB)`. Concurrently, `fence()` (or `report_contention()`) commits `FENCED` and calls `release_device()`. `SignalManager.resize(..., 0)` sees `self._allocations.get(key) is None` (`vram.py:228`) and returns `0` immediately without locking. `reconcile()` then calls `cuMemCreate` onto the fenced GPU, and `_publish()` (which does not guard `state.signals` against `FENCED`) publishes `ready=True, actual_bytes=512MiB`.
- **Recommended fix:** Serialize per-key native ops with a monotonic per-device epoch validated inside `SignalManager` `allocation.lock` before `cuMemCreate`, and block nonzero/ready signal publication for `FENCED` GPUs in `_publish()`.

### C3. `RedisStore._load()` / `_save()` hardcodes `range(state.pool.count)`, silently dropping leases on GPU indices `>= pool.count`
- **Locations:** `src/canhazgpu/redis_store.py:222-232, 314-324`; `src/canhazgpu/reservations.py:1314-1386, 1529-1538`.
- **Failure trace:** On an 8-GPU host with `pool_create(gpus=2, eligible_gpus=["GPU-5", "GPU-7"])` or `pool_set(eligible_gpus=[5, 7])`, `state.pool.count` is `2`. `_save()` writes `canhazgpu:gpu:5`, but `_load()` only reads `range(state.pool.count)` (`0, 1`). Next transaction sees `state.leases == {}`, causing double GPU allocation, `verify_grant` failure, Watchdog `fence()` reporting `lease_active: false` on a live GPU, and deletion of `last_released` keys (`index < after.pool.count`).
- **Recommended fix:** Persist and scan all `canhazgpu:gpu:*` and `canhazgpu:last_released:*` keys in Redis instead of assuming `range(pool.count)`.

### C4. Priority-queue partial-hold deadlocks block the entire host queue
- **Locations:** `src/canhazgpu/reservations.py:1136-1204, 2091-2094`.
- **Failure trace:**
  1. **Cross-priority hold-and-wait:** `Agent` (`priority=50, count=2`) holds partial GPU 0; `Judge` (`priority=100, count=2`) cuts ahead to `_head(state)` and takes partial GPU 1 on a 2-GPU pool -> permanent deadlock blocking the host queue.
  2. **Invalidated partial hold:** If a waiter's partial GPU becomes `FENCED`, `EXTERNAL_BUSY`, excluded, or pinned away, `_advance()` (lines 1145–1161) returns `None` without releasing the unusable partial lease -> permanent queue deadlock and `fence()` reporting `lease_active: true` forever (hanging Watchdog maintenance).
- **Recommended fix:** Release invalidated `partial=True` leases across all waiters before advancing, and allow partial holds only for `_head(state)` (yielding lower-priority ungranted partials when a higher-priority waiter takes `_head`).

### C5. Cross-PID-namespace contention tracking corruption & `nvidia-smi`/`/proc` race
- **Locations:** `src/canhazgpu/supervisor.py:134-175, 499-515, 578-582`; `src/canhazgpu/reservations.py:542-572, 2403-2460`.
- **Failure trace:** `supervisor.py` collects PIDs inside the container PID namespace into a monotonically growing `seen_owned_pids` set (never pruned) and passes them as `known_pids`. The host daemon runs `nvidia-smi` (host PIDs) before `_host_descendants(leases[0].owner.pid)` and blindly unions `known_pids | _host_descendants(...)`:
  - Container PIDs numerically collide with foreign host PIDs (false negatives), and unprivileged `client_socket` callers can pass arbitrary `known_pids`.
  - Short-lived workload subprocesses exiting between `nvidia-smi` (line 2426) and `_host_descendants` (line 2430), or reparented grandchildren during final poll (`supervisor.py:581`), are missing from host `_host_descendants` -> spurious `"degraded"` quarantine and retries.
  - `reservations.py:2447-2456` exposes raw host `processes` (`pid, name, user, memory_mib`) and `foreign_pids` over `client_socket`.
- **Recommended fix:** Check `/proc/<peer.pid>/ns/pid` before trusting `known_pids` (translate via `NSpid:` when needed), bracket `nvidia-smi` with pre/post `_host_descendants` plus daemon-tracked `(host_pid, start_ticks)` per grant, and redact raw host PIDs/usernames on `client_socket`.

### C6. Global `dispatch_lock` + unthrottled main-thread `engine.tick()` starves `admin_socket` and leaks grants on timeout
- **Locations:** `src/canhazgpu/service.py:49, 321, 384, 405-410, 487-492, 560-582`; `src/canhazgpu/reservations.py:1030, 1206-1248, 1611-1823`.
- **Failure trace:** `service.py:563-572` runs `with dispatch_lock: engine.tick()` synchronously on the main `selector` accept thread after every accepted connection with no throttle. Meanwhile `dispatch_lock` wraps blocking `nvidia-smi` calls (up to 16s) and `clean_vram_handoff` sleep loops (up to `2s * 10 = 20s` in `_claim`, reachable from `client_socket` via `clean_vram=True`). Fleet traffic stalls `dispatch_lock` past client timeouts (3s/5s/12s), freezes `health`/`pool_status`/accepts, lets `client_socket` DoS `admin_socket`, and leaks grants when timed-out clients disconnect before the response write (swallowing `OSError` at line 491).
- **Recommended fix:** Move telemetry probing and `clean_vram_handoff` waits outside `dispatch_lock`, run throttled `engine.tick()` off the accept thread, bound handler concurrency and socket I/O timeouts, and abort unacknowledged claim grants on write failure.

---

## HIGH Issues (H1–H9)

- **H1.** Single-socket `--group` auth bypass (`socket_scope="admin"` for non-operators) & unprivileged `client_socket` `report_contention` DoS on unowned, owner-pinned, or partial-judge-held GPUs (`not lease.partial` bug): `src/canhazgpu/service.py:439-476, 506, 513`; `src/canhazgpu/reservations.py:2169-2254, 2414-2420`.
- **H2.** `os.umask(0o077)` creates fresh socket parent directories as `0700`, breaking `--client-group`/`--group` traversal: `src/canhazgpu/service.py:269-275, 300-305, 324, 496-498`.
- **H3.** Shutdown unlinks sockets before handler threads join and before closing `\0canhazgpu.allocator.v1` guard, causing `stop`/`restart` races and Slowloris shutdown hangs: `src/canhazgpu/service.py:225-266, 325-332, 384, 502-599`.
- **H4.** `supervisor.py` signals only `child.pid` on `--timeout`/`SIGTERM`, leaking GPU grandchildren, leaks grants/children on unguarded exceptions, and skips verifying initial `heartbeat`: `src/canhazgpu/supervisor.py:473-493, 517-586, 609-615`.
- **H5.** `find_another_gpu` deadlocks forever & head-of-line blocks host queue when `exclude_uuids` exhausts all eligible GPUs: `src/canhazgpu/supervisor.py:804-816`; `src/canhazgpu/reservations.py:905-1083, 1681-1735`.
- **H6.** Priority inversion and queue-jumping in `_claim()` (incoming agent steals last `max_gpus` slot from queued judge; new `low` jumps over queued `agent` when `_head` is blocked on disjoint `eligible_uuids`): `src/canhazgpu/reservations.py:1137-1204, 1684-1719`.
- **H7.** Queued count-based `clean_vram=True` waiters permanently fail to fail over to clean GPU 1 because `failed_clean_waiters` adds `queued_id` unconditionally: `src/canhazgpu/reservations.py:1138-1140, 1758-1759`.
- **H8.** Uncaught `SignalError` in `_fence()` and `_report_contention()` breaks Watchdog drain polling on Xid/faulted GPUs and drops `EXTERNAL_BUSY` quarantine: `src/canhazgpu/reservations.py:2103-2106, 2231-2241`.
- **H9.** Missing-GPU fallback in `eligible_uuids` pools uses list `pos` as host GPU index, clobbering healthy GPUs' `state.signals` and blocking allocations: `src/canhazgpu/pools.py:278-287, 1103-1106`; `src/canhazgpu/reservations.py:594-621`.

---

## MEDIUM Issues (M1–M6)

- **M1.** `RedisStore.snapshot()` lacks `WatchError` retry (`src/canhazgpu/redis_store.py:379-392`).
- **M2.** `parse_nvidia()` silently drops GPUs on `[N/A]` utilization (`src/canhazgpu/providers.py:220-230`).
- **M3.** `_claim()` post-loop fallback skips `pool.desired_state` check (`src/canhazgpu/reservations.py:1824-1836`).
- **M4.** `wait_for_idle`/`_report_exit` swallow permanent `ServiceError` while `report_contention` has zero retry on `ServiceUnavailable` (`src/canhazgpu/supervisor.py:406-416, 446-455, 599-607`).
- **M5.** `FENCED` renders as `UNKNOWN` in `src/canhazgpu/presentation.py:57-62`.
- **M6.** CLI validation edge cases: conflicting positional + `--gpu`, `--nonblock` + `--wait`, and empty `--group ""`, `--client-group ""`, `--receipt-path ""`, or `XDG_STATE_HOME=""` (`src/canhazgpu/cli.py`, `src/canhazgpu/config.py`).
