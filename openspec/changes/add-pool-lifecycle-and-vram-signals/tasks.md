# Tasks

## 1. Durable pool intent and observations

- [x] 1.1 Extend the typed pool and observation models in `src/canhazgpu/state.py` with lifecycle intent, generation/revision, desired signal bytes, and per-device observations; add public API docstrings and verify validation and round-trip unit tests.
- [x] 1.2 Extend SQLite persistence and legacy defaults without losing leases, queue entries, or history; verify migration, rollback, stable generation, stopped-state recovery, and delete/recreate tests in `tests/unit/`.
- [x] 1.3 Extend `redis_store.py` with Python-owned lifecycle/observation metadata and correct pool-key deletion; verify legacy decoding, new-state round trips, and persistent deletion in Redis integration tests, and document upgrade/downgrade constraints in `docs/redis-compatibility.md`.

## 2. Service-owned VRAM allocation

- [x] 2.1 Add a typed signal-manager abstraction and deterministic fake under `src/canhazgpu/`; verify per-device desired/actual state, generation handling, and simulated allocation failures without a GPU.
- [x] 2.2 Implement a lazily loaded NVIDIA driver manager with explicit ctypes signatures, physical UUID matching, granularity-sized owned segments, and checked cleanup; verify driver-fake tests for UUID mismatch, rounding, unavailable capabilities, and allocation failures without adding PyTorch or KernelBot dependencies.
- [x] 2.3 Implement grow, shrink, disable, and superseded-update handling while preserving the old allocation on failed growth; verify repeated resize and failure-injection tests leave no untracked handles or gaps in a retained nonzero signal.
- [x] 2.4 Verify cleanup touches only service-owned handles while independent client allocations remain, including a zero-signal path that never loads CUDA; document driver requirements and signal ownership in `docs/service.md`.

## 3. Pool lifecycle controller

- [x] 3.1 Implement create/start/set/stop/delete/status operations with durable intent and observable phases; verify stopped creation, idempotent operations, absent status, invalid transitions, and deletion guards using the fake signal manager.
- [x] 3.2 Implement graceful draining that closes admission, cancels waiters and partial holds, preserves full grants and manual expiries, and releases only pool signals after settlement; verify running-work, manual-hold, and external-client-memory cases in unit tests.
- [x] 3.3 Add per-GPU reconciliation with revision guards and bounded retry backoff outside store transactions and request locks; verify partial convergence, updates during allocation, no-client maintenance, and responsive status during a blocked fake allocation.
- [x] 3.4 Retain `admin` initialization/reset behavior, default legacy pools to active with zero signal, and preserve an existing signal policy during supported resets; verify existing admin cases plus incompatible-provider rejection, and update `docs/reservations.md` with lifecycle and reset semantics.

## 4. Allocator and service integration

- [x] 4.1 Connect current signal ownership to allocation, queue advancement, status, and run cleanup in `reservations.py`; verify a signal larger than the memory threshold does not block its own pool and equally sized client-owned memory is never deducted.
- [x] 4.2 Gate new claims on lifecycle and current per-GPU signal readiness without weakening force, lease ownership, or terminal accounting rules; verify stopped/draining rejection, partial readiness, queue behavior, and completion with a persistent signal.
- [x] 4.3 Integrate the controller into the existing daemon and authorize pool mutations with the existing operator check; verify permitted status, rejected unauthorized mutation, and concurrent request serialization in real Unix-socket integration tests.
- [x] 4.4 Release owned signals at service shutdown and restore active or draining intent after restart without touching client workloads; verify clean restart, crash recovery, stale observations, and recovery during resize in service integration tests, and document the accepted restart gap in `docs/service.md`.

## 5. CLI, configuration, and user documentation

- [x] 5.1 Add byte-size parsing for explicit decimal/binary units, fractional values, zero, and bounded integer conversion; verify malformed, negative, nonfinite, rounding, and equivalent-size cases in unit tests.
- [x] 5.2 Add nested `pool` commands to both executable names and configuration resolution for flags, environment, and optional files; verify option placement, precedence, supplied-only updates, explicit zero, empty-update errors, and existing workload argument forwarding.
- [x] 5.3 Implement human-readable and JSON pool snapshots that distinguish acceptance, readiness, actual bytes, and failures; verify pending, degraded, stopped, absent, and successful states in CLI/service tests without changing existing status/report formats.
- [x] 5.4 Update `README.md`, `docs/commands.md`, `docs/configuration.md`, and `docs/reservations.md` with create/start/set/status/stop/delete examples, service-versus-pool lifecycle, client ownership, and flag-only setup; verify the documented workflow against the fake provider.

## 6. Read-only dashboard observations

- [x] 6.1 Add `GET /api/pool` and local lifecycle/signal presentation using the same service snapshot as the CLI; verify pending and partially failed updates, stopped/absent pools, and unavailable-service responses in dashboard integration tests.
- [x] 6.2 Preserve existing API payloads, remote-only behavior, and correct local-versus-remote labeling; verify existing dashboard tests and new demo cases, and update `docs/dashboard.md` with the local pool view.

## 7. Integrated qualification

- [x] 7.1 Run `pixi run test` and the relevant Redis environment tests, `pixi run ruff check src tests`, `pixi run ruff format --check src tests`, and `pixi run mypy src`; resolve failures and record the commands and results.
- [x] 7.2 Build the sdist and wheel with `pixi run build` and verify an installed wheel's version/help plus the fake-provider lifecycle and live-resize workflow in an isolated Pixi environment; confirm the base installation needs no extra allocation package or daemon.
- [x] 7.3 Extend `tests/manual/nvidia_multigpu.py` or add a focused companion under `tests/manual/` for two explicitly selected idle NVIDIA devices on an operator-approved test host; record actual 512 MiB signals, live grow/shrink, failed growth, client-memory preservation, pool draining, service restart, and final owned-resource cleanup. Run only where an isolated host service can be used without stopping another pool, and record driver/architecture details and any hardware limitations.

## Verification results

- The locked default test suite passed 96 tests. Its Redis suite was run separately in the locked Redis environment, where all four tests passed, including the Go cutover check.
- Ruff lint and formatting checks and mypy passed. The sdist and wheel built with the locked Pixi environment. A separate Pixi installation of the wheel passed the fake provider workflow using both executable names, including resize, workload execution, and Unix socket authorization from a second UID.
- Physical NVIDIA qualification passed on two RTX 3090 devices. The [manual verification record](../../../tests/manual/README.md#nvidia-pool-signal-qualification) records the driver, actual allocations, and cleanup.
