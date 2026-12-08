# Design

## Context

The Python project ships a Hatchling-built package with a help and version entry point and a Pixi lock for Linux on ARM64 and x86-64. The Go reference at `38ec623526ee4269847c55837ec5aa097c4e0270` uses local driver commands and Redis, starts a same-user supervisor for each run, and serves its dashboard from the executable. Its status JSON representations vary by entry point. [Proposal](proposal.md) · [Go reference tree](https://github.com/imsight-forks/canhazgpu-py/tree/38ec623526ee4269847c55837ec5aa097c4e0270)

## Goals / Non-Goals

**Goals**

- Keep the commands and data contracts usable from existing scripts and observers after a documented host setup.
- Keep GPU ownership consistent through concurrent requests, interruption, and service recovery.

**Non-Goals**

- The allocation scope is one cooperative host pool. Cross-host operations cover the existing status and report reads over SSH.
- Redis interoperability covers an orderly cutover and rollback with one allocation authority on a host at a time. Linux host users continue to manage their own workload processes.

## Decisions

### Keep the packaged interfaces thin

Use Click for both console entry points. Package the private service and run supervisor as entry modules invoked with the installing interpreter. Put typed settings, allocation requests, leases, and snapshots in the Python package and share them across the command and dashboard clients. Keep Python 3.12 as the minimum and use the existing Pixi development workspace and Hatchling artifacts. Install Click, PyYAML, Flask, and Waitress from the base wheel. Publish `redis` as the optional Redis client extra and keep verification tooling in Pixi. The installed wheel includes completion and dashboard assets.

Use system `nvidia-smi` and `amd-smi` for the native adapters and a deterministic fake provider for development. System commands keep driver discovery and process reporting in the same environment as the Go reference. Use integer GPU IDs on the public interfaces, associate them with observed device identity when available, and carry explicit observation errors into placement. Use the reference process and model detection rules when observations are available. [Go providers](https://github.com/imsight-forks/canhazgpu-py/tree/38ec623526ee4269847c55837ec5aa097c4e0270/internal/gpu)

### Resolve configuration once per command

Define a shared typed option registry with a CLI option and an environment spelling for each setting. Use safe YAML loading and standard library JSON and TOML parsing. Honor an explicit file, then home and working-directory discovery. Resolve explicit flags, environment, optional file, and defaults in that order. Accept documented underscore environment names and the historical spellings used by the reference. Use Click's parameter-source information so a supplied false, zero, empty list, or default-valued flag remains explicit. Repeatable `--remote-host` replaces a configured list, and `--no-remote-hosts` clears it. Apply a caller's explicit memory threshold to the eligible request while startup values provide the service defaults.

Expose shared options before or after the subcommand and track the literal `--` boundary for `run` before Click parses its options. Normalize supported pflag boolean forms and comma-separated or repeated GPU indices. Package the Bash completion behavior that delegates workload completion after `--`. Adapt Click usage failures to the reference exit status. Keep legacy display text and field shapes under differential tests. When stdout is a machine-readable result, queue progress and warnings go to stderr. [Go flag setup](https://github.com/imsight-forks/canhazgpu-py/blob/38ec623526ee4269847c55837ec5aa097c4e0270/internal/cli/root.go) · [Click parameter sources](https://click.palletsprojects.com/en/stable/commands-and-groups/#detecting-the-source-of-a-parameter)

### Give the host one service endpoint

Run a foreground or detached Python daemon from the installed wheel. Dispatch a small versioned request protocol over a Unix-domain socket. A host-level singleton guard prevents competing local allocators for the same pool, including a duplicate launch with a different socket path. The server acknowledges readiness after opening the configured store, recovering pool state, and accepting a health request. Persist an operator-owned launch record at the service's stable host location, including the socket, backend, and effective startup settings. Verify the instance and owner before replacing a stale socket or sending a lifecycle request. A plain restart replays that record. Explicit restart flags override its values, and an explicitly selected restart file uses normal precedence with recorded settings as defaults.

The operator can set the socket, database path, group, backend, and policy with flags. Host-level defaults provide a standard connection point for independently installed clients. Give authorized users group access to the socket and keep the state and launch files writable by the service account. Use Linux peer credentials for ownership and operator checks, and retain `--user` as a display label. A request can tune its compatible operation settings or select the installed service endpoint. The running service fixes the storage authority for the pool. Direct database access from every client was considered. It would grant write access to every caller and distribute expiry, repair, and authorization across command processes.

### Make SQLite the default and preserve Redis records

Model the initialized pool, GPU grants, queued requests, and usage records as typed rows. Use short SQLite write transactions for a complete immediate grant, a provisional queue advance, release and history append, and reset. Sample drivers outside database transactions and recheck grant and queue eligibility against the current state before committing. Store explicit ownership and request generations. Make a late cancellation, heartbeat, or release conditional on the generation it received. Reuse a request ID after a lost reply and return the existing outcome. Limit expiry and reconnect retries by the applicable deadlines.

Preserve the immediate attempt ahead of queue entry. The count path applies the reference per-user preference over recent history and global least-recently-used fallback. The queued head can collect partial allocations until it can grant the whole request. Exact IDs constrain each claim. Final acceptance sets the full manual duration, and cancellation retires only the matching partial grants. Keep the reference heartbeat windows and history retention semantics where exposed. [Go allocation logic](https://github.com/imsight-forks/canhazgpu-py/blob/38ec623526ee4269847c55837ec5aa097c4e0270/internal/gpu/allocation.go)

For `service start --backend redis`, resolve the existing `--redis-host`, `--redis-port`, and `--redis-db` settings with the Go defaults of localhost, 6379, and 0. Legacy connection options remain accepted by compatible invocations. Values supplied by callers must agree with the Redis-backed service they selected. Read the `canhazgpu:gpu_count`, `provider`, `gpu:<id>`, `queue`, `queue:entry:<id>`, and usage-history keys in the upstream namespace. Preserve JSON field conventions and sorted-set score units. Accept numeric and RFC3339 timestamps, support the legacy usage-history keys, and keep written records readable by Go. Use Redis scripting or transactions for the equivalent generation-checked commits. Bundling a Redis executable would add a native binary on both target architectures and a second managed process. Embedded SQLite provides a service-owned durable store in the base installation. [Go Redis formats and scripts](https://github.com/imsight-forks/canhazgpu-py/blob/38ec623526ee4269847c55837ec5aa097c4e0270/internal/redis_client/client.go)

### Supervise foreground jobs under the caller

Have `run` acquire a grant, start its same-user supervisor, and wait for a positive setup acknowledgement. Use `os.execvpe` for the caller's workload, with its terminal and original argument vector and with `CUDA_VISIBLE_DEVICES` set from the grant. The helper tracks the specific PID and start identity, renews the grant through the service, applies the execution timeout, and reports exit. Use a PID file descriptor when available and verify boot and start identity when opening or reconciling an existing PID. Observe the Go supervisor's actual single-PID timeout behavior and 30-second grace period. A failed setup or exec returns a grant-scoped cleanup request. After an ambiguous interruption, ownership and device evidence determine when the card can return to the pool. [Go run launcher](https://github.com/imsight-forks/canhazgpu-py/blob/38ec623526ee4269847c55837ec5aa097c4e0270/internal/cli/run.go) · [Go supervisor](https://github.com/imsight-forks/canhazgpu-py/blob/38ec623526ee4269847c55837ec5aa097c4e0270/internal/cli/supervisor.go)

A controlled stop closes admission and settles pending waits with a diagnostic and grant-scoped cleanup. Persist manual and live run grants and keep same-user supervision across downtime. On crash recovery, let a verified live waiter reconnect with the same request ID and original wait deadline. Release only when ownership and relevant GPU evidence are resolved. Administrative reset requires settled managed work. An explicit release of a run reservation may end its accounting while the live workload still withholds that GPU from new claims.

### Preserve frontend-specific projections

Use Flask routing and Waitress for the dashboard. Serve the reference UI and assets from the package with upstream attribution, keeping the reference route paths and query forms. The web command uses the same local service client as the CLI. Demo mode uses local fixtures, and SSH remote monitoring uses the remote executable's reference JSON. Use the configured alias set for dashboard host selection, fixed read commands for SSH, and bounded subprocess waits. Local service failure preserves the remote-only view when remote hosts are available. [Go HTTP handlers](https://github.com/imsight-forks/canhazgpu-py/blob/38ec623526ee4269847c55837ec5aa097c4e0270/internal/cli/web.go)

Encode the single-host CLI, multi-host CLI, and HTTP status shapes explicitly. The single-host CLI formats duration and uppercases `type`. The multi-host CLI uses Go field names and raw durations. The HTTP view uses snake case, nanoseconds, and lowercase `reservation_type`. Preserve the separate CLI and HTTP queue views and report behavior, including active-run accounting differences in the reference. Snapshot tests should check units, optional fields, and empty results. A generic serializer would change existing payloads. [Go CLI status](https://github.com/imsight-forks/canhazgpu-py/blob/38ec623526ee4269847c55837ec5aa097c4e0270/internal/cli/status.go) · [Go CLI reporting](https://github.com/imsight-forks/canhazgpu-py/blob/38ec623526ee4269847c55837ec5aa097c4e0270/internal/cli/report.go)

## Risks / Trade-offs

| Risk | Mitigation |
| --- | --- |
| An expired grant's helper or a lost reply arrives after a replacement grant | Check grant and request identity on each transition. Reconcile uncertain workload identity and GPU activity before reissuing a card. |
| Clients select different endpoints or a store becomes unavailable | Persist the pool's configured backend and endpoint. Validate conflicting settings and return an actionable error for unavailable authority. |
| Reference text, configuration, and Go behavior disagree | Freeze compatibility at the pinned executable and document deliberate exceptions for service startup, safe cleanup and authorization, and clean machine-readable output. |
| A legacy Go observer can also perform cleanup writes | Drain Go-managed runs and waiters and switch the local Go writers and observers together on each host. |

## Migration Plan

For a fresh pool, install the wheel, start the bundled service, and initialize the device count and provider with `admin`. Use CLI options alone or select a config file. The host operator provisions writable state and runtime paths and grants pool members access to the socket when sharing across Linux accounts.

For an existing pool, drain Go-managed runs and queued requests, stop local Go clients and observers that can mutate Redis, and start the Python service with the Redis extra and the same endpoint. Verify manual holds, provider and count, and recent usage before reopening admissions. To roll back, drain Python runs and waiters, stop its allocator, and restore the Go executable against that same persisted Redis state.

## Verification Scope

Use CPU-only fake providers for multiprocess, process lifetime, CLI, and dashboard tests. Use NVIDIA telemetry fixtures and NVIDIA hardware for GPU-specific verification. Keep the AMD provider in the command contract. Build a Go comparison executable from the pinned public revision in a separate verification setup or supply it explicitly, so regular builds and tests run without a checkout in `extern/orphan`. Test both the default wheel flow and the Redis compatibility cutover with an isolated Redis instance. Validate the PyPI artifacts in a clean tool environment and check the Pixi lock for both target platforms.
