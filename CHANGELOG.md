# Changelog

## 1.4.1 (2026-12-09)

### Fixed

- Guard standby VRAM growth against concurrent grants, fencing, external contention, and pool capacity changes. Preserve quarantine state when driver cleanup fails and track missing GPUs by UUID.
- Preserve leases and release history for non-contiguous Redis GPU indices, retry conflicting snapshots, and retain NVIDIA devices with unavailable utilization telemetry while treating them as busy.
- Apply priority ordering to every claim, release invalid or lower-priority partial holds, try alternative clean GPUs, and reject unsatisfiable exclusions immediately.
- Keep admin requests responsive during telemetry and clean-VRAM checks, bound client handlers, cancel unacknowledged claims, and drain handlers before service restart.
- Validate the initial heartbeat before workload launch, clean up descendants on exit or failure, retry transient service errors, and retain completed receipts when alternate GPUs are exhausted.
- Render fenced devices explicitly and reject conflicting or empty command options.

### Security

- Enforce client permissions for non-operator accounts on group-shared sockets, require an active owned lease for client contention reports, and protect partial judge leases.
- Verify host process identities across PID namespaces and redact host process details from client contention responses.

### Upgrade

Stop the Python service before replacing its environment, then restart with the same service account, launch record, and state database. Group-shared socket access now grants client permissions to non-operator accounts; use the operator account and admin socket for judge workloads and pool management. Lower-priority claims wait behind the queue head even when they request different GPUs. See the [socket setup](docs/commands.md#dual-socket-role-boundaries) and [reservation rules](docs/reservations.md).

## 1.4.0 (2026-12-09)

### Added

- Separate admin and client Unix sockets, with client access limited to agent and low-priority roles.
- UUID-based pool membership, exclusions, capacity limits, standby GPU budgets, and role or owner pins through `pool create`, `pool set`, `pool pin`, and `pool unpin`.
- Judge-priority queueing, strict idle checks, and clean VRAM handoff for evaluation workloads.
- Owner-scoped `fence` and `unfence` commands to withhold a GPU from new grants and standby signals. Fencing reports whether an existing lease still needs to drain.
- Admin `verify_grant` requests for confirming the GPU, process identity, and strict clean judge lease before starting a supervised evaluation.
- Contention observations during `run`, JSON receipts, good or degraded run quality, and bounded post-run policies through `--on-contention` and `--max-retries`.

### Changed

- Standby VRAM signals yield to external GPU activity and migrate to another eligible idle GPU when available.
- Pool status, dashboard views, and JSON usage reports include membership, pins, fences, and run-quality evidence.

### Upgrade

Stop the Python service before replacing its environment, then restart with the same service account, launch record, and state database. For shared fleets, expose only the client socket to agents and keep the admin socket with trusted host processes. Resolve active owner-scoped fences before rolling a Redis-backed pool back to the Go service. See the [socket setup](docs/commands.md#dual-socket-role-boundaries) and [Redis cutover instructions](docs/redis-compatibility.md).

## 1.3.0 (2026-12-09)

### Breaking changes

- Rename the Python commands from `canhazgpu` and `chg` to `canhazgpu-py` and `chg-py`, with separate Bash completion for coexistence with the Go CLI.
- The Python CLI discovers `.canhazgpu-py` config files and reads settings from `CANHAZGPU_PY_*`. An existing config file can be selected by path with `--config` or `CANHAZGPU_PY_CONFIG`.

### Changed

- Remote status and report queries prefer `canhazgpu-py` on the SSH session's PATH. They use `canhazgpu` only if the Python command is absent.

### Upgrade

Stop the Python service before replacing its tool environment. For a `uv` installation, run `uv tool uninstall canhazgpu-py` followed by `uv tool install canhazgpu-py`, then update command invocations, completion, and environment variables to the Python names. Rename automatically discovered configuration files to `.canhazgpu-py.*`, or select the existing file with `--config` or `CANHAZGPU_PY_CONFIG`. Restart with the same service account and launch record to retain the pool, SQLite reservations, and usage history. See the [upgrade instructions](README.md#upgrade-from-python-120-or-earlier).

## 1.2.0 (2026-12-09)

### Added

- Manage the host GPU pool with `canhazgpu pool create`, `start`, `stop`, `delete`, `set`, and `status`. Stopping the pool drains existing reservations while the service stays available.
- Hold a configurable VRAM marker on each active NVIDIA pool member. Resize it live with `canhazgpu pool set --signal-vram 512MiB`. The service preserves client allocations and restores the pool's markers on restart.
- Inspect desired and actual marker sizes, device readiness, and allocation errors in `pool status --json` and the local dashboard.

### Upgrade

Existing pools retain their configuration and reservation history and start with markers disabled. The fake provider simulates markers for testing. AMD pools continue to support GPU reservations with markers disabled.

## 1.1.3 (2026-12-08)

First Python release, using the same version number as [upstream canhazgpu v1.1.3](https://github.com/russellb/canhazgpu/releases/tag/v1.1.3).

### Added

- The `canhazgpu` and `chg` commands for GPU-scoped workloads, timed holds, queue inspection, and usage reports.
- A bundled Linux host service with persistent SQLite state, configurable Unix socket access, and NVIDIA, AMD, and simulated GPU providers.
- A web dashboard with local status, SSH-based monitoring of other hosts, and a simulated demo.
- Optional Redis support for reusing a Go deployment's GPU pool and usage history. Drain active and waiting requests before handing the pool over to the Python service.
