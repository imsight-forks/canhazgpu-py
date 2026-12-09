# canhazgpu-arbiter Specification

## Purpose

Provide a unified, UUID-first host GPU arbiter with flexible eligible/standby pools, static role or owner pins, non-preemptive priority queueing, dual-socket role boundaries, full-telemetry idle checks, lifecycle-aware VRAM signaling, and external-takeover recovery.

## Requirements

### Requirement: Configure UUID-first eligible, excluded, and standby GPU membership

The arbiter SHALL identify physical GPUs by canonical device UUID (accepting host indices as aliases) and support configuring `eligible_gpus` (`"all"` or explicit UUID/index list), `excluded_gpus`, optional `max_gpus` concurrency cap, and `standby_gpus` warm-reserved count without requiring contiguous `0..N-1` indices.

#### Scenario: Select non-contiguous GPUs and exclude a serving card

- **GIVEN** an 8-GPU host where GPU 7 hosts a model server and GPUs 0 through 6 are eligible
- **WHEN** an operator configures `eligible_gpus: all`, `excluded_gpus: [7]`, and `max_gpus: 5`
- **THEN** the arbiter never allocates or signals GPU 7
- **AND** at most 5 cards across GPUs 0 through 6 are simultaneously held by the team

#### Scenario: Operate in chaotic opportunistic mode with zero standby

- **GIVEN** a pool configured with `eligible_gpus: all`, `standby_gpus: 0`, and `signal_vram: 0`
- **WHEN** no team workload is running
- **THEN** the arbiter holds zero VRAM signals on host GPUs and dynamically selects any clean idle eligible GPU at claim time

### Requirement: Support static GPU pinning alongside floating shared GPUs

The arbiter SHALL support optional per-GPU `pins` binding a physical GPU UUID or host index to a `role` (such as `judge` or `agent`) or an `owner` label, while leaving unpinned eligible GPUs dynamically shared across callers.

#### Scenario: Role-pinned GPU rejects unauthorized roles while floating GPUs stay shared

- **GIVEN** GPU 5 is pinned to `role: judge` and GPUs 0 through 4 are unpinned
- **WHEN** an `agent` requests any GPU or explicitly requests GPU 5
- **THEN** the arbiter never grants GPU 5 to the agent and grants an available floating GPU when count-based allocation is used
- **AND** a `judge` request can claim GPU 5 or overflow onto available floating GPUs

#### Scenario: Owner-pinned GPU serves only the matching label

- **GIVEN** GPU 1 is pinned to `owner: agent-t01`
- **WHEN** `agent-t02` requests a GPU and `agent-t01` requests a GPU
- **THEN** GPU 1 is excluded from `agent-t02` candidates and remains selectable by `agent-t01`

### Requirement: Enforce dual-socket role boundaries and non-preemptive priority queueing

The service SHALL support an operator-only admin socket and an optional unprivileged client socket. Callers on the client socket SHALL be capped to standard agent privileges and SHALL NOT claim elevated roles, release another role's leases, modify pool pins, or unfence devices. Queued requests SHALL be ordered by descending priority then enqueue time without preempting running leases.

#### Scenario: Judge cuts to the front of a busy queue without interrupting running agents

- **GIVEN** all eligible GPUs are leased to running `agent` workloads and two `agent` requests are already waiting in the queue
- **WHEN** a `judge` request arrives over the admin socket
- **THEN** running agent workloads continue uninterrupted
- **AND** the `judge` request moves ahead of waiting agents and receives the very next eligible GPU that becomes free

#### Scenario: Client socket cannot spoof elevated role or unfence devices

- **GIVEN** an unprivileged client connects over the client socket
- **WHEN** the client attempts to request `role=judge`, release a judge lease, or invoke `unfence`
- **THEN** the service rejects the request with an authorization error without mutating state

### Requirement: Evaluate full host telemetry with strict and normal idle profiles

Before granting a GPU, the arbiter SHALL evaluate live compute PIDs, GPU utilization, and net memory usage (excluding only verified daemon-owned VRAM signals). Claims SHALL support `strict` idle checks (`0` compute PIDs, `0%` utilization, `<= 4 MiB` net memory) and `normal` idle checks (`0` foreign compute PIDs plus configurable utilization and net-memory thresholds).

#### Scenario: Low-VRAM active external kernel is detected as busy

- **GIVEN** an unleased GPU runs an external compute PID using 120 MiB VRAM and 85% SM utilization
- **WHEN** a caller claims a GPU under either `strict` or `normal` idle profile
- **THEN** the arbiter classifies the card as externally occupied and excludes it from allocation

### Requirement: Manage per-GPU standby VRAM signals with clean handoff

The arbiter SHALL track each eligible GPU across `IDLE`, `STANDBY`, `LEASED`, `EXTERNAL_BUSY`, and `FENCED` states. When `clean_vram=true` is requested on a signaled GPU, the arbiter SHALL release its `cuMemCreate` handle and verify net memory `<= 4 MiB` before returning the grant, restoring the signal on clean release when retained in standby.

#### Scenario: Strict judge claim receives clean VRAM and restores signal afterward

- **GIVEN** GPU 3 is in `STANDBY` holding a 512 MiB `cuMemCreate` signal
- **WHEN** a `judge` claim requests `clean_vram=true` on GPU 3
- **THEN** the arbiter releases the 512 MiB signal and verifies `memory.used <= 4 MiB` before issuing the grant
- **AND** after the judge cleanly releases GPU 3, the arbiter re-establishes the standby signal

### Requirement: Yield standby signals and migrate on external takeover

When an external process occupies a `STANDBY` GPU, the arbiter SHALL release its `cuMemCreate` VRAM signal on that GPU, mark it `EXTERNAL_BUSY`, and promote another `IDLE` eligible GPU into `STANDBY` if available.

#### Scenario: External takeover on a standby GPU triggers signal yield and migration

- **GIVEN** `standby_gpus: 2` holds signals on GPUs 0 and 1 while GPU 2 is `IDLE`
- **WHEN** an external process occupies GPU 1 despite the signal
- **THEN** the arbiter releases its signal on GPU 1, marks GPU 1 `EXTERNAL_BUSY`, and promotes GPU 2 to `STANDBY` with a signal

### Requirement: Support external contention quarantine and operator fencing RPCs

The arbiter SHALL expose `report_contention`, marking a GPU `EXTERNAL_BUSY` until its cooldown and clean telemetry checks finish. Admin-only `fence` and `unfence` operations SHALL add or remove an independent fence for an owner on a physical GPU. An omitted owner or a legacy fence uses the `operator` owner. A GPU with any remaining fences SHALL stay `FENCED` and be excluded from grants and standby signaling.

#### Scenario: Fenced GPU stays excluded until explicitly cleared

- **GIVEN** an evaluator or watchdog reports uncertain cleanup via `fence(gpu_uuid, reason)` over the admin socket
- **WHEN** agents or judges request GPUs or the standby reconciler runs
- **THEN** the fenced GPU is never granted or signaled until its final fence is cleared

#### Scenario: Verified watchdog recovery preserves an operator fence

- **GIVEN** both `operator` and `watchdog` have fenced a GPU
- **WHEN** Watchdog clears its fence with `unfence(gpu_uuid, owner="watchdog")`
- **THEN** the GPU stays `FENCED` and status lists `operator` as the remaining owner

### Requirement: Report unsettled leases when fencing an occupied device

The arbiter SHALL preserve existing leases when adding a fence and report whether any lease for the device is still unsettled at the point where the fence takes effect.

#### Scenario: The repair caller observes the prior lease drain

- **GIVEN** an agent has a running lease when Watchdog fences the GPU
- **WHEN** the agent later releases the lease and Watchdog repeats its fence request
- **THEN** the first response reports an unsettled lease and the later response confirms that it has drained while the device remains fenced

### Requirement: Verify a strict judge grant with the live process identity

The read-only `verify_grant` operation SHALL be admin-only and return just a `verified` boolean. A true result requires a matching grant ID, GPU UUID, PID, process start tick, and boot ID for a live process holding an active, unreleased, nonpartial judge run lease with `clean_vram=true` and `idle_profile="strict"`. Expired leases and fenced or quarantined GPUs SHALL fail verification.

#### Scenario: Host worker verifies a judge grant before evaluation

- **GIVEN** a live KernelBot executor holds a strict clean judge run grant
- **WHEN** a trusted host worker supplies its grant ID, GPU UUID, and recorded Linux process identity on the admin socket
- **THEN** the arbiter returns `{"verified": true}`
- **AND** verification of a different GPU or process identity returns `{"verified": false}` without changing the lease

### Requirement: Restrict count-based claims to a per-request candidate allowlist

A count-based claim MAY supply a non-empty `eligible_uuids` list of physical GPU UUIDs. The arbiter SHALL apply it in addition to pool membership, exclusions, pins, and health checks during immediate claims, queued placement, and clean VRAM handoff. A queued request SHALL retain its original candidate restriction. The `eligible_uuids` list SHALL be distinct from mutually exclusive exact GPU selections `ids` and `uuids`.

#### Scenario: Judge can only claim within its admitted UUIDs

- **GIVEN** the scheduler admits two UUIDs for a one-GPU judge evaluation, one UUID is pinned to another role, and the other UUID is busy
- **WHEN** the judge requests one GPU with those UUIDs in `eligible_uuids`
- **THEN** the arbiter grants neither UUID while unavailable and never falls back to a different GPU outside the admitted list
