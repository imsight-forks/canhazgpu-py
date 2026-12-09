# Design

## Context

See `proposal.md` for motivation and `specs/canhazgpu-arbiter/spec.md` and `specs/canhazgpu-contention/spec.md` for behavioral contracts.

Current `canhazgpu-py` (`v1.3.0`) constraints that shape this design:

- `state.py` persists `Pool(count, provider, generation, revision, desired_state, signal_bytes)` and assumes GPU membership is `range(pool.count)` (`0..N-1`), keying `leases`, `signals`, and `last_released` by integer index.
- `providers.py` queries `nvidia-smi --query-gpu=index,gpu_uuid,name,memory.used` and `--query-compute-apps=pid,process_name,gpu_uuid,used_memory`, omitting `utilization.gpu`, and `GPUObservation.is_busy(threshold)` only checks `self.memory - self.signal_mib > threshold` (`1024 MiB` default).
- `pools.py` + `vram.py` hold `cuMemCreate` VRAM handles continuously across all `pool.count` devices, never pausing handles for clean-memory grants and never yielding handles when external processes occupy a card.
- `service.py` exposes one Unix socket (`control.sock`) with `SO_PEERCRED` UID authentication and no role-scoped socket separation.
- `reservations.py` orders waiters strictly FIFO by `(enqueued, request_id)` with no priority classes, pins, `EXTERNAL_BUSY` cooldown, or `FENCED` state.
- `supervisor.py` spawns a detached heartbeat helper and calls `os.execvpe(argv[0], argv, env)` to replace the CLI process. Once replaced, the CLI cannot run post-exit actions (`wait_idle`, `wait_and_retry`, `find_another_gpu`) or emit a structured post-run receipt.

## Goals / Non-Goals

**Goals:**

- Turn `canhazgpu-py` into a domain-agnostic, UUID-first shared-host GPU arbiter supporting chaotic (`standby_gpus=0, signal_vram=0`), dynamic VRAM-signaled (`standby_gpus=K, signal_vram>0` with external-takeover migration), and statically pinned (`pins`) policies in one unified engine.
- Enforce role separation (`admin.sock` vs `client.sock`) and non-preemptive head-of-line priority queueing (`judge` > `agent` > `low`) without killing active leases.
- Provide non-interrupting mid-run foreign contention observation (`good` vs `degraded`) and four bounded post-run anti-contention policies (`ignore`, `wait_idle`, `wait_and_retry`, `find_another_gpu`).
- Maintain backward compatibility with existing `canhazgpu-py` CLI commands (`admin --gpus N`, `pool create/start/stop/set`, `run`, `reserve`, `release`, `status`, `queue`, `report`).

**Non-Goals:**

- Coupling `canhazgpu-py` to KernelBot, SOL-ExecBench, or multi-host scheduling (multi-host dispatch remains in consumers such as KernelBot).
- Preempting/killing running workloads on higher-priority arrival or on mid-run external contention.
- Adding a fake CUDA compute context process for VRAM signaling (contextless `cuMemCreate` VRAM usage is sufficient).

## Decisions

### 1. UUID-first device table with host-index alias mapping

- Store canonical device identities (`gpu_uuid`, e.g., `GPU-...` or `fake:0`) in `Pool` policy fields (`eligible_uuids: tuple[str, ...] | None` where `None` means `"all"`, `excluded_uuids: tuple[str, ...]`, `max_gpus: int | None`, `standby_gpus: int`, `pins: dict[str, DevicePin]`) and in per-device operational records (`DeviceStateRecord` tracking `status`, `external_busy_until`, `fence_reason`, `fenced_at`, `fenced_by`).
- Resolve host integer indices dynamically from each live `observe()` snapshot so legacy `--gpu-ids 0,2` CLI flags and `CUDA_VISIBLE_DEVICES` formatting continue working while all internal state, pins, fences, and signals remain immune to index remapping.
- Legacy `pool create --gpus N` / `admin --gpus N` maps cleanly to `eligible_indices=(0..N-1)` and `standby_gpus=N` when `signal_bytes > 0`, preserving existing behavior.
- **Alternative considered:** Keeping integer index keys and adding an offset/allowlist. Rejected because container device mappings and GPU hot-removals/exclusions make integer indices ambiguous across host vs container boundaries.

### 2. Dual-socket role enforcement and non-preemptive priority queue

- Extend `service.py` to listen on `socket` (admin socket, default `0600` operator-only) and optional `--client-socket` (e.g., `agent.sock`, `0660` shared with container group).
- Tag each incoming connection with `socket_scope: Literal["admin", "client"]`:
  - `admin` scope permits `role` in `{"judge", "agent", "low"}` (default `priority`: `judge=100`, `agent=50`, `low=10`), `clean_vram=True`, `pool_*` / `pin_*` / `admin` / `fence` / `unfence`, and cross-role inspection/release.
  - `client` scope hard-caps `role` to `{"agent", "low"}` (max priority `50`), blocks `pool_*`/`pin_*`/`fence`/`unfence`, and restricts `release` to matching account + non-judge leases.
- Per-GPU `DevicePin(role: str | None, owner: str | None)`:
  - When `role` is set, only requests with matching `role` may claim that GPU.
  - When `owner` is set, only requests whose verified account or cooperative `--user` label matches `owner` may claim that GPU (fitting single-OS-account shared fleet containers where each agent sets its own label in `.canhazgpu-py.yaml`).
- Update `_head(state)` and queue ordering in `reservations.py` to `(-waiter.request.priority, waiter.enqueued, waiter.request_id)`. When a higher-priority waiter enters the queue, running leases continue undisturbed; any partial holds owned by lower-priority waiters are NOT stolen mid-grant unless released, and all newly freed GPUs go first to the highest-priority waiter.
- **Alternative considered:** Per-request bearer tokens over one socket. Rejected as primary mechanism because Linux Unix socket filesystem permissions + container mount isolation (`mount agent.sock`, never mount `admin.sock`) prevent credential leakage inside shared agent containers with zero secret rotation burden.

### 3. Full-telemetry idle profiles and lifecycle-aware VRAM signaling

- Extend `providers.py` NVIDIA query to `--query-gpu=index,gpu_uuid,name,utilization.gpu,memory.used` and record `utilization: int` on `GPUObservation`.
- Define two idle check helpers on `GPUObservation`:
  - `is_strict_idle(own_signal_mib)`: `not self.processes and self.utilization == 0 and (self.memory - own_signal_mib) <= 4`.
  - `is_normal_idle(own_signal_mib, memory_threshold, util_threshold=10)`: `not self.processes and self.utilization <= util_threshold and (self.memory - own_signal_mib) <= memory_threshold`.
- Per-GPU operational states in `pools.py` / `reservations.py`:
  - `IDLE` -> `STANDBY`: reconciler picks up to `min(standby_gpus, max_gpus_remaining)` clean idle eligible GPUs (preferring role-pinned GPUs first if configured, avoiding `FENCED` and `EXTERNAL_BUSY` cards) and establishes `cuMemCreate` `signal_bytes`.
  - `STANDBY` -> `LEASED` with `clean_vram=True`: before committing the grant, `PoolSignals.pause_signal(provider, uuid)` releases the `cuMemCreate` handle and polls telemetry (up to a short bounded window, e.g., 2s) to confirm `memory.used <= 4 MiB` and `0` compute PIDs. On clean lease release, the reconciler restores the signal if the GPU stays in the standby set.
  - `STANDBY` -> `EXTERNAL_BUSY`: if reconciler observes foreign compute PIDs, utilization above threshold, or net memory above threshold on a `STANDBY` GPU, it immediately releases the daemon's `cuMemCreate` handle on that GPU (so we never fight the external user for VRAM), sets `external_busy_until = now + cooldown_s`, and promotes another `IDLE` eligible GPU into `STANDBY`.
  - `EXTERNAL_BUSY` -> `IDLE`: once `now >= external_busy_until` AND the GPU observes clean idle telemetry across two consecutive scans (stability check), it returns to `IDLE`.
  - `FENCED`: set via admin `fence(uuid, reason)`; drops any standby signal, blocks all grants and standby promotion until admin `unfence(uuid)`.

### 4. Non-interrupting mid-run contention observation and supervised child execution

- In `supervisor.py`, support a **supervised child-process mode** (spawning the workload in a child process group with inherited stdin/stdout/stderr and forwarding `SIGINT`/`SIGTERM`) whenever `--on-contention` is active or `--receipt-path` is specified (and as the clean default for contention-monitored runs).
- While the child runs, a lightweight monitor thread/loop polls local telemetry every `contention_poll_s` (default `1.0s`) for the granted GPU UUID(s):
  - Collects the workload's owned PIDs (walking `/proc` descendants of the child PID / process group) and compares against live `--query-compute-apps=pid` on the leased GPU UUID(s), plus checks for unexpected memory spikes when no workload PID exists.
  - **Never sends a signal to the workload due to contention** (only `--timeout` sends `SIGINT`/`SIGKILL`).
  - Records `ContentionEvent(observed_at, foreign_pid_count, memory_used_mib, utilization_pct)` and sets attempt quality to `"degraded"` if any foreign contention occurred, else `"good"`.
- After the child exits and the lease completes:
  - Send `complete(grant, quality=..., contention=...)` to the daemon so `History` stores `quality` (`"good"` | `"degraded"`).
  - If `quality == "degraded"`, call `report_contention(uuids, cooldown_s)` so the arbiter transitions externally busy cards to `EXTERNAL_BUSY`.
  - Execute the configured post-run policy (bounded by `--max-retries`, default `1` for retry policies, and `--wait`):
    - `ignore`: write optional receipt, return workload exit code immediately.
    - `wait_idle`: poll daemon `wait_idle` (waiting until either the contested GPU or any eligible GPU in the pool is clean idle, bounded by `--wait`), write receipt, return original workload exit code without re-running.
    - `wait_and_retry`: wait until clean idle capacity is available (bounded by `--wait`), acquire a new clean lease, and re-run up to `--max-retries`.
    - `find_another_gpu`: pass `exclude_uuids=contested_uuids` to the next `claim` request so the arbiter selects a different clean idle eligible GPU, and re-run up to `--max-retries`.
- **Alternative considered:** Keeping `os.execvpe` and relying solely on the detached supervisor helper. Rejected because `os.execvpe` eliminates the parent CLI process, making post-run `wait_idle`, `wait_and_retry`, `find_another_gpu`, and final exit-code/receipt return impossible.

## Risks / Trade-offs

- **[Risk] Descendant PID tracking inside a container PID namespace vs host `nvidia-smi` PIDs** → Mitigation: In a container with private PID namespace, host `nvidia-smi` reports host PIDs while `/proc` inside the container shows container PIDs. The daemon runs on the host PID namespace and can expose a `check_contention(grant)` RPC (or compare against container-mapped PIDs / `nvidia-smi` PIDs visible in the workload's namespace when `--pid=host` is used, and fall back to memory/count heuristics when PID namespaces differ); document clearly and verify in integration tests.
- **[Risk] `clean_vram` handoff adds ~50–200 ms latency before granting a `judge` lease** → Mitigation: Releasing a `cuMemCreate` handle is synchronous and fast; bounding verification polling to 2s with 50 ms intervals keeps latency negligible compared to multi-second benchmark runs.
- **[Risk] SQLite schema migration from v1.3.0 state files** → Mitigation: Store new fields (`eligible_uuids`, `excluded_uuids`, `max_gpus`, `standby_gpus`, `pins`, `device_states`, `History.quality`) with backward-compatible JSON defaults so existing v1.3.0 SQLite databases load seamlessly without reset.
- **[Risk] Coexistence with pending unarchived changes (`add-pool-lifecycle-and-vram-signals`, `rename-python-cli-for-coexistence`)** → Mitigation: This change uses dedicated new spec capabilities (`canhazgpu-arbiter`, `canhazgpu-contention`) and builds directly on the already-implemented `v1.3.0` codebase (`8aaa83d`).

## Migration Plan

1. Implement UUID-first policy, dual-socket ACLs, priority queue, telemetry profiles, `clean_vram` handoff, and `EXTERNAL_BUSY`/`FENCED` transitions on `extern/tracked/canhazgpu-py` `main`, preserving backward compatibility with `v1.3.0` CLI flags and SQLite records.
2. Add non-interrupting mid-run contention tracking and the four post-run anti-contention policies (`ignore`, `wait_idle`, `wait_and_retry`, `find_another_gpu`) with `--receipt-path` JSON output.
3. Validate with full unit, integration, and manual NVIDIA multi-GPU tests (`pixi run --locked test`), tag release `python-v1.4.0`, and advance the submodule pin in `rsi-kernel-study` for Changes 2 and 3.
