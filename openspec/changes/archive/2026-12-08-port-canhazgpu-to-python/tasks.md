# Tasks

## 1. Package and configuration

- [x] 1.1 Declare Click, PyYAML, Flask, and Waitress as base dependencies and the Redis client as an extra. Lock both Linux targets in Pixi and verify that the base and Redis verification environments resolve.
- [x] 1.2 Replace the scaffold parser with Click, expose both executable names, and add the reference help, version, inherited options, and workload-aware Bash completion. Verify aliases, successful help and version, usage exit status, boolean forms, and completion after `run --`.
- [x] 1.3 Build the typed settings resolver and document all options, environment keys, and optional file keys. Verify table-driven precedence for YAML, TOML, JSON, and CLI-only invocation, including explicit default-valued flags, false and zero values, list replacement and clearing, and flags on either side of a subcommand.

## 2. Device evidence and reservations

- [x] 2.1 Implement NVIDIA, AMD, and fake provider adapters and the shared status observations. Run parser and threshold tests with NVIDIA telemetry fixtures and verify fake discovery and provider errors on a CPU-only host.
- [x] 2.2 Implement the SQLite pool, grant, queue, and history storage with atomic transitions and explicit ownership. Verify that independent connections observe committed grants, that restart retains each record type, and that a late or repeated terminal update cannot release a newer grant or duplicate history.
- [x] 2.3 Implement immediate count and exact-ID allocation, including reference per-user MRU and global LRU placement, threshold handling, and the manual force override. Test all-or-nothing claims, busy outcomes under contention, and force behavior with the fake provider.
- [x] 2.4 Implement queue admission, deadlines, heartbeat expiry, and partial grants, including the reference immediate attempt before queueing. Verify head-of-queue accumulation, full duration on final grant, nonblocking bypass, and cancellation and expiry of matching partial allocations.
- [x] 2.5 Implement pool initialization and reset, owner-authorized releases, and current and historical accounting. Verify existing manual and custom-label holds, explicit run releases with live occupancy, reset with an active workload, and expiry of manual holds. Document the allocation and reset behaviors.

## 3. Host service and recovery

- [x] 3.1 Implement the Unix socket protocol and client, peer account checks, and operator authorization. Verify that independent local clients share pool state and that ownership, operator commands, and failed connections behave as specified.
- [x] 3.2 Implement foreground and detached startup, readiness checks, the host singleton, and lifecycle commands. Verify a second launch with another socket cannot compete for the same pool, stale endpoint recovery uses identity checks, and startup failures return an error.
- [x] 3.3 Persist effective startup settings and restore them on restart with explicit overrides. Verify a flag-only start and restart, a selected file with flag overrides, and rejection of incompatible backend or pool identity changes.
- [x] 3.4 Implement controlled stop, durable ownership recovery, and resumption of eligible waiters after an interruption. Verify a persisted manual hold, a live workload, an expired waiter holding partial allocations, and a reused PID in recovery tests. Document setup paths, socket group access, failure handling, and service lifecycle commands.

## 4. Local commands and workload execution

- [x] 4.1 Wire `admin`, `reserve`, `release`, `status`, `queue`, and `report` to the local service. Verify command defaults, short flags, machine-readable stdout, stderr progress, reservation identities, and JSON and table output on a fake pool. Document flag-only startup and everyday commands.
- [x] 4.2 Implement the required workload delimiter and same-user supervisor handshake with foreground execution and grant-scoped failure cleanup. Verify original arguments and environment values, terminal access, Ctrl-C and nonzero exit, timeout escalation, and missing executable cleanup with real subprocesses and a fake GPU pool.
- [x] 4.3 Connect supervisor heartbeats and exit replay to service recovery. Verify that a live workload retains its grant across a daemon restart, late completion preserves a replacement grant, and incomplete GPU evidence withholds a device. Document timeout and stop/restart effects for callers.

## 5. Redis compatibility

- [x] 5.1 Implement the optional Redis store with the legacy connection settings, reference namespace and record codecs, and atomic grant and history updates. Verify against an isolated Redis instance populated with the pinned Go record formats, including both timestamp forms, the legacy history layout, and a pool that predates the provider key.
- [x] 5.2 Document and rehearse the drained Go-to-Python cutover and rollback with the same Redis database. Verify manual holds and history in both directions, and verify that a missing extra, unavailable Redis endpoint, or conflicting client settings produce actionable errors.

## 6. Remote monitoring and dashboard

- [x] 6.1 Implement SSH status and report queries and the single-host and aggregate CLI projections. Verify Go-compatible remote JSON, configured host aliases, per-host failures, and remote-only operation with a stub transport or isolated SSH fixture.
- [x] 6.2 Package the dashboard UI, assets, demo data, and HTTP handlers. Verify every reference GET route, optional query parameters, field casing and units, null and omitted fields, and local HTTP 503 responses in remote-only mode. Document the listen and demo flags and the HTTP response forms.

## 7. Integrated qualification

- [x] 7.1 Install the built base wheel in isolated tool environments and run a complete fake-pool lifecycle from flags alone. Verify both executable names, loaded packaged assets, durable service restart, and CLI and HTTP reads without a Redis server.
- [x] 7.2 Compare the installed wheel against the pinned Go executable using isolated fixtures. Record matches and the documented differences in configuration, authorization, cleanup, and machine-readable diagnostics. Build or supply the reference separately from the local orphan checkout.
- [x] 7.3 Run the physical GPU checks on NVIDIA cards. Verify native provider detection, real device occupancy, the allocated CUDA visibility, and lease cleanup after workload exit. Record the GPU and driver used and the checks actually run.
- [x] 7.4 Verify the Linux ARM64 and x86-64 Pixi lock, build the source distribution and wheel, and smoke-test the installed package on Python 3.12 or newer. Run the configured lint and type checks and record platform coverage.
