# Proposal

## Why

Multi-agent fleets and high-priority evaluators sharing an unmanaged multi-GPU server face both uncoordinated external users (who can probe or occupy GPUs before or during a run without notice) and internal self-competition when separate tools track different GPU slices. Today `canhazgpu-py` assumes fixed `0..N-1` indices, uses strict FIFO queueing without priority classes, detects busyness only via memory above 1,024 MiB, holds VRAM signals continuously even during clean-memory benchmarks or external takeovers, and lacks non-interrupting contention recording with post-run recovery policies. Upgrading `canhazgpu-py` into a general-purpose shared-host GPU arbiter lets all team workloads share one coherent host authority across chaotic, dynamically signaled, and statically pinned policies.

## What Changes

- Add UUID-first flexible host pool membership (`eligible_gpus` supporting `"all"` or explicit UUIDs/indices, `excluded_gpus`, optional `max_gpus` team cap, and `standby_gpus` warm-reserved count) alongside legacy `--gpus N` compatibility.
- Add optional static GPU pinning (`pins`) binding specific physical GPUs to a `role` (such as `judge` or `agent`) or `owner` label while keeping unpinned eligible GPUs dynamically shared.
- Add dual-socket trust boundaries (`admin.sock` for operator/high-priority roles and fencing; `client.sock`/`agent.sock` capped to standard client privileges) and non-preemptive head-of-line priority queueing so higher-priority roles jump ahead of waiting normal callers without killing running jobs.
- Upgrade provider telemetry and busy detection to evaluate compute PIDs, GPU utilization, and net memory (excluding verified daemon-owned VRAM signals), supporting both `strict` (`0` PIDs, `0%` utilization, `<= 4 MiB`) and `normal` idle profiles.
- Add per-GPU operational states (`IDLE`, `STANDBY`, `LEASED`, `EXTERNAL_BUSY`, `FENCED`), atomic `clean_vram` signal pause-on-grant / restore-on-release handoff, automatic VRAM signal yield and standby migration when an external user occupies a signaled GPU, and `report_contention` / `fence` / `unfence` service RPCs.
- Add non-interrupting mid-run foreign contention observation to `canhazgpu-py run` that lets workloads run to completion, records run quality as `"good"` vs `"degraded"` in receipts and usage history, and executes one of four configurable post-run anti-contention policies (`wait_and_retry`, `wait_idle`, `find_another_gpu`, `ignore`).

## Capabilities

### New Capabilities
- `canhazgpu-arbiter`: UUID-first host GPU arbitration covering flexible eligible/excluded/standby pools, static role/owner pins, non-preemptive priority queueing, dual-socket role boundaries, strict/normal idle telemetry, lifecycle-aware VRAM signaling with clean handoff and external-takeover migration, and explicit `EXTERNAL_BUSY`/`FENCED` device states.
- `canhazgpu-contention`: Non-interrupting mid-run foreign contention observation (`good` vs `degraded` quality classification) and bounded post-run anti-contention policy execution (`wait_and_retry`, `wait_idle`, `find_another_gpu`, `ignore`) for supervised runs.

### Modified Capabilities
<!-- None: new arbiter and contention capabilities layer cleanly alongside existing specs and pending pool/CLI changes without conflicting delta merges. -->

## Impact

- Affected code in `extern/tracked/canhazgpu-py`: `src/canhazgpu/{state,pools,vram,providers,reservations,service,supervisor,cli,config,projections,dashboard}.py` and unit/integration/manual tests under `tests/`.
- Downstream consumers (addressed in separate follow-up changes in `rsi-kernel-study`): KernelBot `CanhazgpuLeaseBackend`, `rsi-eval` `canhazgpu` lease provider, and host watchdog fencing integration.
- No new runtime dependencies; remains pure Python 3.12+ with SQLite default storage and `libcuda.so.1` `cuMemCreate` VRAM signaling.
