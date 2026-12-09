# Tasks

## 1. UUID-First State Model and Full-Telemetry Provider Checks

- [ ] 1.1 Extend `src/canhazgpu/state.py` with backward-compatible UUID-first `Pool` fields (`eligible_uuids`, `excluded_uuids`, `max_gpus`, `standby_gpus`, `pins`), `DevicePin`, `DeviceStateRecord` (`IDLE`, `STANDBY`, `LEASED`, `EXTERNAL_BUSY`, `FENCED`), priority/role/clean_vram/idle_profile fields on `Request` and `Lease`, and `quality` (`"good"` | `"degraded"`) + contention metadata on `History`; verify existing SQLite state migration and unit tests pass (`pixi run --locked pytest tests/unit/test_pool_state.py`).
- [ ] 1.2 Extend `src/canhazgpu/providers.py` to collect `utilization.gpu` alongside `memory.used` and compute PIDs, and add `is_strict_idle()` (`0` PIDs, `0%` util, `<= 4 MiB` net memory) and `is_normal_idle()` checks on `GPUObservation`; add unit tests in `tests/unit/test_reservations.py` verifying low-VRAM high-utilization external processes are detected as busy and verify `pixi run --locked pytest tests/unit/test_reservations.py` passes.

## 2. Priority Queue, Pins, Clean-VRAM Handoff, and External-Takeover Migration

- [ ] 2.1 Update `src/canhazgpu/pools.py` and `src/canhazgpu/vram.py` to support UUID-addressed standby selection (`standby_gpus`), atomic `clean_vram` signal pause-on-grant with `<= 4 MiB` telemetry verification and restore-on-release, and automatic signal yield + `EXTERNAL_BUSY` transition + standby migration onto another `IDLE` GPU when an external process takes a standby GPU; add unit tests in `tests/unit/test_pool_lifecycle.py` and `tests/unit/test_vram.py` and verify they pass.
- [ ] 2.2 Update `src/canhazgpu/reservations.py` to enforce `eligible_uuids`/`excluded_uuids`/`max_gpus`, `DevicePin` (`role` and `owner`), non-preemptive head-of-line priority ordering `(-priority, enqueued, request_id)`, `strict` vs `normal` idle profile checks, `exclude_uuids` hints for failover retries, `report_contention` (`EXTERNAL_BUSY` + cooldown + stability recovery), `wait_idle`, and admin-only `fence`/`unfence` (`FENCED`) RPCs; add unit tests covering all transitions and verify `pixi run --locked pytest tests/unit/test_reservations.py` passes.

## 3. Dual-Socket Trust Boundary and Arbiter CLI/Config Surface

- [ ] 3.1 Extend `src/canhazgpu/config.py` and `src/canhazgpu/service.py` to support an optional `--client-socket` alongside the operator admin socket, tagging connections with `admin` vs `client` scope so `client` callers are capped to standard `agent` priority/role and rejected on elevated role claims, judge lease releases, pool/pin mutations, and `fence`/`unfence`; add integration tests in `tests/integration/test_service.py` and verify they pass.
- [ ] 3.2 Update `src/canhazgpu/cli.py`, `src/canhazgpu/projections.py`, and `src/canhazgpu/dashboard.py` with CLI commands and options for `eligible`/`excluded`/`max-gpus`/`standby-gpus`, `pool pin`/`unpin`, `fence`/`unfence`, `--role`, `--priority`, `--clean-vram`, `--idle-profile`, and JSON status/history `quality` projections; update `docs/commands.md` and `docs/configuration.md` and add unit tests in `tests/unit/test_cli.py` and `tests/unit/test_pool_cli.py` verifying all new flags and outputs pass.

## 4. Non-Interrupting Contention Observation and Post-Run Policies

- [ ] 4.1 Update `src/canhazgpu/supervisor.py` to add supervised child-process execution with periodic non-interrupting mid-run foreign contention observation (recording `"good"` vs `"degraded"` and sanitized contention events without signaling the running workload) and bounded post-run execution of `--on-contention` (`ignore`, `wait_idle`, `wait_and_retry`, `find_another_gpu`) with `--max-retries`, `--wait`, and `--receipt-path` JSON output; add unit and integration tests in `tests/unit/test_supervisor.py` and `tests/integration/test_workload_cli.py` covering all four post-run policies and verifying zero mid-run interruption.

## 5. Full Verification and Multi-GPU Qualification

- [ ] 5.1 Run full `pixi run --locked ruff check .`, `pixi run --locked mypy src`, and `pixi run --locked test` across `extern/tracked/canhazgpu-py` and verify zero errors or regressions.
- [ ] 5.2 Add manual live NVIDIA multi-GPU qualification checks in `tests/manual/nvidia_arbiter.py` verifying UUID-first standby signaling, `clean_vram` handoff (`<= 4 MiB`), external takeover signal yield + migration, non-interrupting `"degraded"` recording, and `find_another_gpu` retry on idle B200 GPUs.
