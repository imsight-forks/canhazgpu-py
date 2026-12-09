# Tasks

## 1. Signal Reconciliation, Epoch-Guarded VRAM Signaling, and Fault-Tolerant Fencing

- [x] 1.1 Add monotonic per-device epochs and keyed per-device locks in `src/canhazgpu/vram.py` and `src/canhazgpu/pools.py` so `SignalManager.resize(..., target_bytes, expected_epoch=...)` aborts stale allocations inside `allocation.lock`, and verify with a concurrency unit test racing `_resize(512MiB)` against `release_device()` / `fence()` that zero VRAM is allocated on a fenced or externally busy GPU.
- [x] 1.2 Enforce live lease/fence/`max_gpus` re-checks in `PoolSignals._resize()`, per-UUID optimistic CAS in `PoolSignals._publish()` (never overwriting `leased_uuids` with `EXTERNAL_BUSY`, never regressing recovered GPUs from stale scans, never publishing `ready=True` on `FENCED` GPUs), and non-positional UUID-only missing-GPU tracking (eliminating `pos` host-index fallback), and verify with unit tests covering concurrent judge claims (`clean_vram=True`), `max_gpus` enforcement, and missing non-contiguous `eligible_uuids`.
- [x] 1.3 Catch and record `SignalError` inside `_fence()` and `_report_contention()` in `src/canhazgpu/reservations.py` without rolling back `FENCED` / `EXTERNAL_BUSY` commits or failing `lease_active` reporting, and verify with unit tests simulating driver `SignalError` on a fenced GPU.

## 2. Redis Non-Contiguous Persistence and NVIDIA Telemetry Parsing

- [x] 2.1 Update `RedisStore._load()` and `_save()` in `src/canhazgpu/redis_store.py` to discover, persist, and clean up arbitrary `canhazgpu:gpu:*` and `canhazgpu:last_released:*` indices (including indices `>= pool.count`) while preserving Go-compatible keys, add bounded `WatchError` retries to `RedisStore.snapshot()`, and verify with Redis unit tests covering non-contiguous `eligible_gpus=[5, 7]` (`pool.count=2`) leases, `verify_grant`, `fence`, and concurrent `snapshot()` mutation.
- [x] 2.2 Update `parse_nvidia()` in `src/canhazgpu/providers.py` to tolerate `[N/A]` utilization values without dropping valid GPU rows (and treat missing utilization conservatively in `strict` idle checks), and verify with provider unit tests on `[N/A]` CSV fixtures.

## 3. Priority Queueing, Deadlock Prevention, and Fair Claim Admission

- [x] 3.1 Update `_advance()` in `src/canhazgpu/reservations.py` to release invalidated `partial=True` leases (`FENCED`, `EXTERNAL_BUSY`, excluded, pinned away, or outside `eligible_uuids`) across all waiters before advancing and to yield lower-priority ungranted partial holds whenever a higher-priority waiter takes `_head(state)`, and verify with regression tests reproducing the 2-GPU `agent`-vs-`judge` partial-hold deadlock and the fenced-partial-GPU deadlock (`fence()` returning `lease_active=False`).
- [x] 3.2 Fix `_claim()` in `src/canhazgpu/reservations.py` to prevent lower-priority immediate claims from consuming `max_gpus` slots needed by higher-priority queued waiters or bypassing higher-priority waiters on disjoint `eligible_uuids`, scope `clean_vram=True` failover tracking per `(queued_id, uuid)` so count-based queued waiters fail over to another clean GPU, check `pool.desired_state` in the post-loop fallback, and reject unsatisfiable `exclude_uuids` claims immediately without enqueueing; verify with targeted unit tests for each scenario.

## 4. PID-Namespace-Safe Contention Tracking and Client Redaction

- [x] 4.1 Update `check_contention` in `src/canhazgpu/reservations.py` to verify peer PID namespaces (`/proc/<pid>/ns/pid` and `NSpid:`), disallow unverified caller `known_pids` masking, maintain daemon-tracked `(host_pid, start_ticks)` ownership bracketed before and after `nvidia-smi` (eliminating short-lived and reparented subprocess false positives), and redact raw host `foreign_pids` and per-process `pid`/`user`/`name` on `client_socket`; verify with unit tests covering container PID collision, spoofed `known_pids`, transient subprocess exit races, and client-socket redaction.

## 5. Socket Authorization, Lock Decomposition, and Ordered Service Lifecycle

- [x] 5.1 Harden socket authorization in `src/canhazgpu/service.py` and `src/canhazgpu/reservations.py`: restrict single-socket `--group` non-operator peers to `socket_scope="client"`, require active authenticated lease ownership on `client_socket` `report_contention` (including checking partial leases by removing the `not lease.partial` exemption and clamping client cooldown), and create parent directories for `--group` / `--client-group` sockets with `0o750` and target group ownership; verify with unit/integration tests covering non-operator `--group` rejection, partial-judge-GPU protection, and `0750` parent directory permissions.
- [x] 5.2 Refactor `src/canhazgpu/service.py` and `src/canhazgpu/reservations.py` to move blocking `provider.observe()` (with short-TTL coalesced cache bypassed on `strict`/`clean_vram` re-checks) and `clean_vram_handoff` sleep polling outside `dispatch_lock`, move throttled `engine.tick()` onto a background timer thread, bound handler concurrency and per-connection I/O timeouts, immediately abort unacknowledged `claim` grants on `OSError`/`BrokenPipeError` response writes, and drain/join handler threads before unlinking sockets and releasing the `\0canhazgpu.allocator.v1` guard; verify with concurrency tests showing `admin_socket` stays responsive during slow `client_socket` handoffs, broken-pipe claims do not leak grants, and `service restart` completes cleanly with an idle peer connected.

## 6. Supervisor Teardown, Retry Discipline, CLI Validation, and Presentation

- [x] 6.1 Harden `src/canhazgpu/supervisor.py`: verify initial `heartbeat` before spawning the workload, terminate verified process-tree descendants on `--timeout`/`SIGTERM` (using `start_new_session=True` + `killpg` for non-TTY runs and verified `/proc` descendant signaling while keeping controlling TTY for interactive runs), guard all execution paths with `try ... finally` to prevent grant/child leaks, fail fast cleanly on unsatisfiable `find_another_gpu` exclusions, retry transient `ServiceUnavailable` on `report_contention`, and surface permanent `ServiceError` on `wait_for_idle`/`_report_exit`; verify with supervisor unit/integration tests including forked grandchild cleanup and exhausted `find_another_gpu`.
- [x] 6.2 Add explicit `FENCED` status rendering to `src/canhazgpu/presentation.py` and reject conflicting/empty CLI inputs (`positional + --gpu`, `--nonblock + --wait`, empty `--group`, `--client-group`, `--receipt-path`, `XDG_STATE_HOME`) in `src/canhazgpu/cli.py` and `src/canhazgpu/config.py`; verify with CLI and presentation unit tests.

## 7. Full-Suite Validation

- [x] 7.1 Run `pixi run --locked ruff check .`, `pixi run --locked mypy src`, and `pixi run --locked test` in `extern/tracked/canhazgpu-py` and confirm zero lint, type, or test failures.
