# canhazgpu-reservations Specification

## Purpose

Keep shared-host GPU allocation, queueing, and accounting consistent across independent callers and preserve the data needed for an orderly Go-to-Python cutover.

## Requirements

### Requirement: Operators initialize a known GPU pool

The service SHALL support `admin --gpus N` with a positive count and a provider selected from NVIDIA, AMD, or fake. It SHALL persist pool settings and require an authorized, explicit `--force` to reset an initialized pool.

#### Scenario: Use a fake pool

- **WHEN** an operator initializes the service with `admin --gpus 4 --provider fake` on a host without GPU driver tools
- **THEN** commands can allocate, release, and report on simulated GPU indices 0 through 3

#### Scenario: Detect a native provider

- **WHEN** an operator omits `--provider`
- **THEN** initialization selects the sole available native provider or returns an actionable error when it needs an explicit selection

#### Scenario: Reset an existing pool

- **WHEN** an authorized operator requests `admin --force` after the pool has settled its running work
- **THEN** the service clears the old reservation and queue state and publishes the new count and provider while preserving usage history
- **AND** ordinary initialization of an existing pool or reset while managed work is active returns an error without changing assignments

### Requirement: Allocation uses current device evidence

The service SHALL observe the configured provider before granting a lease and use the reference memory threshold and GPU availability states. A valid manual `--force` request SHALL bypass the unreserved-memory check. Existing leases and work whose cleanup is unresolved SHALL retain ownership priority.

#### Scenario: Respect foreign usage and the threshold

- **WHEN** a GPU with no lease has measured memory usage above the effective threshold, which defaults to 1,024 MiB
- **THEN** it appears as `UNRESERVED` and normal allocation excludes it
- **AND** a manual forced request can reserve an otherwise eligible GPU in that state

#### Scenario: Surface detection errors and model information

- **WHEN** a native device is probed
- **THEN** status uses the provider's process ownership, memory, detected model, and hardware model information where available
- **AND** failed or incomplete evidence for a requested GPU prevents a new claim while that evidence is required

### Requirement: Immediate claims preserve reference selection

The service SHALL commit an immediate grant for the entire valid request in one observable operation. Count requests SHALL use the pinned per-user most-recently-used preference and global least-recently-used fallback. Exact-ID requests SHALL take the requested indices as a set.

#### Scenario: Competing callers claim one remaining GPU

- **WHEN** two independent nonblocking requests contend for the last eligible card
- **THEN** at most one request is granted it and the other returns a busy result without joining the queue

#### Scenario: Prefer a previously used card

- **WHEN** more eligible GPUs are available than requested and recent reference-format history identifies a card previously used by the requester's label
- **THEN** the count allocator prefers the most recently used eligible card for that label and uses global release history for the remaining candidates

### Requirement: The queue preserves reference waiting behavior

The service SHALL try an immediate grant first and enqueue blocking requests when eligible capacity is busy. Among queued requests the head alone SHALL accumulate eligible partial allocations. A queued workload SHALL receive its grant only after the entire request can be fulfilled.

#### Scenario: Fulfill the queue head incrementally

- **WHEN** a two-GPU request reaches the head and one eligible GPU becomes free
- **THEN** the head can hold that GPU while waiting for the remaining GPU
- **AND** a queued manual reservation's requested duration starts when its grant is complete

#### Scenario: A fresh request can take immediately available capacity

- **WHEN** a new request can be fulfilled immediately while a queued request remains unable to complete
- **THEN** the new request can claim available cards that are free of partial allocations

#### Scenario: Clean up a cancelled or expired entry

- **WHEN** a waiter cancels, exceeds its wait deadline, or loses its queue heartbeat for the applicable reference window
- **THEN** its entry and matching partial allocations are retired together
- **AND** any subsequently assigned lease remains intact

### Requirement: Reservations and usage survive individual commands

The service SHALL retain manual reservations, running claims, queue records, and usage history across CLI exits and durable service recovery. A manual hold SHALL expire at its recorded time. A run SHALL remain bound to its grant and ownership evidence through heartbeat, completion, and release.

#### Scenario: Release explicit IDs or manual holds

- **WHEN** a caller runs `release` without GPU IDs
- **THEN** the service releases that caller's manual holds, including holds with a custom display label
- **AND** `release --gpu-ids` can release a selected manual or run reservation held by that account, with any still-live workload considered when verifying availability

#### Scenario: Retry a terminal update

- **WHEN** a valid release or expiry is observed repeatedly or a previous grant sends a late heartbeat
- **THEN** the service applies the terminal usage record once per GPU and grant and preserves any later grant on that GPU

#### Scenario: Report recorded and in-progress usage

- **WHEN** a user requests a status, queue, or usage snapshot while reservations are active
- **THEN** it reports the appropriate live state, reservation notes and ownership labels, waiting allocations, and usage history for the selected time window

### Requirement: The host selects a durable backend

New pools SHALL default to a local database shipped with the base package. An operator SHALL be able to select the Redis compatibility backend explicitly. The configured service SHALL fail when its selected store is unavailable and preserve the identity of its configured pool.

#### Scenario: Use the base installation without Redis

- **WHEN** the operator starts and initializes a new default pool on a host with no Redis package or server
- **THEN** command, queue, history, and dashboard operations use the host's durable local state

#### Scenario: Start a Redis-backed pool

- **WHEN** an operator selects Redis compatibility and supplies the legacy host, port, and database values through flags, environment, or config
- **THEN** the service connects to that endpoint and uses it as the pool store
- **AND** if the extra or server is unavailable the CLI reports the missing dependency or endpoint

### Requirement: Redis deployments reuse Go pool data

The Redis compatibility backend SHALL read and write records consumable by the pinned Go reference. It SHALL support legacy and current history and timestamp representations. Supported cutover SHALL occur after Go-managed running jobs and queued requests have drained.

#### Scenario: Use existing manual holds and history

- **WHEN** the Python service starts against the Redis dataset from a quiesced Go deployment with active manual holds and usage history
- **THEN** it preserves the pool count, provider, manual reservation ownership and expiry, and reporting history without an administrative reset
- **AND** a data set that predates the provider key retains the reference NVIDIA default

#### Scenario: Read Python-written records with Go

- **WHEN** the operator performs the documented rollback after Python queues and runs drain
- **THEN** the pinned Go executable can read manual holds, pool data, and usage history written by the Python compatibility backend
