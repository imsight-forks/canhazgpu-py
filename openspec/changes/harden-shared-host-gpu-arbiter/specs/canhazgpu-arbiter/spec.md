# Spec Delta

## MODIFIED Requirements

### Requirement: Configure UUID-first eligible, excluded, and standby GPU membership

The arbiter SHALL identify physical GPUs by canonical device UUID (accepting host indices as aliases) and support `eligible_gpus` (`"all"` or explicit UUID/index list), `excluded_gpus`, optional `max_gpus`, and `standby_gpus` without requiring contiguous `0..N-1` indices. Missing configured UUIDs SHALL be tracked unavailable by UUID without mapping to positional host indices.

#### Scenario: Select non-contiguous GPUs and exclude a serving card

- **GIVEN** an 8-GPU host where GPU 7 hosts a model server and GPUs 0 through 6 are eligible
- **WHEN** an operator configures `eligible_gpus: all`, `excluded_gpus: [7]`, and `max_gpus: 5`
- **THEN** the arbiter never allocates or signals GPU 7
- **AND** at most 5 cards across GPUs 0 through 6 are simultaneously held by the team

#### Scenario: Operate in chaotic opportunistic mode with zero standby

- **GIVEN** a pool configured with `eligible_gpus: all`, `standby_gpus: 0`, and `signal_vram: 0`
- **WHEN** no team workload is running
- **THEN** the arbiter holds zero VRAM signals on host GPUs and dynamically selects any clean idle eligible GPU at claim time

#### Scenario: Missing eligible GPU never clobbers another device

- **GIVEN** a pool configured with explicit `eligible_gpus` containing two non-contiguous UUIDs where the first UUID temporarily disappears from host telemetry
- **WHEN** the standby reconciler or status query evaluates the pool
- **THEN** the missing UUID is reported unavailable without modifying the signal state or blocking claims on healthy GPUs at host index 0 or any other index

### Requirement: Enforce dual-socket role boundaries and non-preemptive priority queueing

The service SHALL support an admin socket and an optional client socket; on a group-shared single socket, non-operator members SHALL receive client scope. Client-scoped callers SHALL be capped to agent privileges and SHALL NOT claim elevated roles, set judge priority, pass admin cooldowns, modify pins, unfence, or quarantine GPUs they do not actively lease (including partial-judge GPUs). Queued requests SHALL follow non-preemptive descending priority then enqueue order.

#### Scenario: Judge cuts to the front of a busy queue without interrupting running agents

- **GIVEN** all eligible GPUs are leased to running `agent` workloads and two `agent` requests are already waiting in the queue
- **WHEN** a `judge` request arrives over the admin socket
- **THEN** running agent workloads continue uninterrupted
- **AND** the `judge` request moves ahead of waiting agents and receives the very next eligible GPU that becomes free

#### Scenario: Client socket cannot spoof elevated role or unfence devices

- **GIVEN** an unprivileged client connects over the client socket
- **WHEN** the client attempts to request `role=judge`, release a judge lease, or invoke `unfence`
- **THEN** the service rejects the request with an authorization error without mutating state

#### Scenario: Non-operator on a group-shared single socket receives client scope

- **GIVEN** the service runs with a single socket configured with `--group` for a shared Unix group
- **WHEN** a non-operator member of that group connects and attempts to claim `role=judge`, set judge priority, or pass an administrative cooldown to `report_contention`
- **THEN** the service enforces client scope and rejects the privileged operation with an authorization error

#### Scenario: Unprivileged caller cannot quarantine another owner's or partial judge GPU

- **GIVEN** GPU 2 is either unleased, pinned to another owner, or held as a partial allocation for a queued judge
- **WHEN** an unprivileged agent calls `report_contention` for GPU 2 over the client socket without holding an active lease on GPU 2
- **THEN** the service rejects the request with an authorization error and leaves GPU 2's standby signal and lease state intact

### Requirement: Manage per-GPU standby VRAM signals with clean handoff

The arbiter SHALL track eligible GPUs across `IDLE`, `STANDBY`, `LEASED`, `EXTERNAL_BUSY`, and `FENCED`. Signal reconciliation SHALL validate live lease, fence, and `max_gpus` state atomically and serialize native VRAM ops per device so stale scans never overwrite active leases or allocate VRAM onto `LEASED` (`clean_vram=true`) or `FENCED` GPUs. Clean claims SHALL verify `<= 4 MiB` before grant and restore standby on clean release.

#### Scenario: Strict judge claim receives clean VRAM and restores signal afterward

- **GIVEN** GPU 3 is in `STANDBY` holding a 512 MiB `cuMemCreate` signal
- **WHEN** a `judge` claim requests `clean_vram=true` on GPU 3
- **THEN** the arbiter releases the 512 MiB signal and verifies `memory.used <= 4 MiB` before issuing the grant
- **AND** after the judge cleanly releases GPU 3, the arbiter re-establishes the standby signal

#### Scenario: Concurrent judge claim during standby reconciliation is never corrupted

- **GIVEN** background reconciliation begins probing an `IDLE` GPU while a judge concurrently claims that GPU with `clean_vram=true` and starts a CUDA process
- **WHEN** the stale reconciliation cycle finishes probing and attempts to resize or publish device status
- **THEN** the arbiter preserves the GPU's `LEASED` state, allocates zero standby VRAM onto the GPU, and `verify_grant` continues returning `{"verified": true}`

#### Scenario: Concurrent fence prevents in-flight standby signal allocation from leaking VRAM

- **GIVEN** background reconciliation decides to allocate a standby VRAM signal on GPU 0 while an admin `fence` request concurrently fences GPU 0
- **WHEN** both operations race to execute native VRAM calls and publish signal status
- **THEN** GPU 0 finishes in `FENCED` state with `0` bytes of daemon VRAM allocated and `ready: false`

### Requirement: Support external contention quarantine and operator fencing RPCs

The arbiter SHALL expose `report_contention` (marking `EXTERNAL_BUSY` until cooldown and clean telemetry pass) and admin-only per-owner `fence`/`unfence` (defaulting omitted or legacy owners to `operator`). A GPU with remaining fences SHALL stay `FENCED` and excluded from grants and signaling. Native signal release errors during `fence` or `report_contention` SHALL be recorded without aborting the state transition or `lease_active` reporting.

#### Scenario: Fenced GPU stays excluded until explicitly cleared

- **GIVEN** an evaluator or watchdog reports uncertain cleanup via `fence(gpu_uuid, reason)` over the admin socket
- **WHEN** agents or judges request GPUs or the standby reconciler runs
- **THEN** the fenced GPU is never granted or signaled until its final fence is cleared

#### Scenario: Verified watchdog recovery preserves an operator fence

- **GIVEN** both `operator` and `watchdog` have fenced a GPU
- **WHEN** Watchdog clears its fence with `unfence(gpu_uuid, owner="watchdog")`
- **THEN** the GPU stays `FENCED` and status lists `operator` as the remaining owner

#### Scenario: Fencing a wedged GPU commits fence even if VRAM release errors

- **GIVEN** GPU 4 holds a standby signal and its CUDA driver encounters a fault causing signal release to fail
- **WHEN** Watchdog invokes `fence(gpu_uuid)` on GPU 4
- **THEN** the arbiter commits the `FENCED` state for owner `watchdog`, returns the current `lease_active` status without raising an unhandled error, and records the failed signal teardown

## ADDED Requirements

### Requirement: Prevent priority-queue partial-hold deadlocks

At most one queued waiter (the queue head) SHALL hold partial allocations; higher-priority preemption of the head SHALL yield lower-priority ungranted partials, and invalidated partials (`FENCED`, `EXTERNAL_BUSY`, excluded, or repinned) SHALL be released before advancing.

#### Scenario: Higher-priority multi-GPU judge does not deadlock with lower-priority partial holder

- **GIVEN** a 2-GPU pool where a waiting `agent` requesting 2 GPUs holds a partial allocation on GPU 0 and GPU 1 is busy
- **WHEN** a `judge` requesting 2 GPUs joins the queue ahead of the agent and GPU 1 becomes free
- **THEN** the agent's partial hold on GPU 0 is yielded so the judge acquires both GPUs and completes without deadlocking

#### Scenario: Invalidated partial hold is released immediately

- **GIVEN** a waiting 2-GPU request holds a partial allocation on GPU 0
- **WHEN** GPU 0 is fenced by Watchdog or marked `EXTERNAL_BUSY`
- **THEN** the arbiter releases the invalidated partial allocation on GPU 0, `fence` subsequently reports `lease_active: false`, and other eligible requests can advance

### Requirement: Preserve queue priority, clean-VRAM failover, and stopping-pool checks

Immediate claims SHALL NOT consume `max_gpus` slots or GPUs needed by higher-priority queued waiters or bypass higher-priority waiters blocked on disjoint `eligible_uuids`. Count-based queued `clean_vram=true` waiters SHALL fail over across candidate GPUs, and all claim paths SHALL reject grants while the pool is stopping.

#### Scenario: Incoming agent cannot steal the last max_gpus slot from a queued judge

- **GIVEN** a pool with `max_gpus: 2`, one active lease, and a queued `judge` waiting for capacity
- **WHEN** an `agent` submits an immediate claim while an unpinned GPU is otherwise idle
- **THEN** the agent does not bypass the higher-priority queued judge to take the last `max_gpus` slot

#### Scenario: Count-based clean_vram waiter fails over to another clean GPU

- **GIVEN** a queued count-based `clean_vram=true` claim with two eligible candidate GPUs where GPU 0 fails clean-VRAM verification while GPU 1 is clean idle
- **WHEN** the arbiter advances the queue
- **THEN** the waiter skips GPU 0 for that cycle and succeeds on clean GPU 1

### Requirement: Keep administrative arbitration responsive during probes and handoffs

The arbiter SHALL run blocking telemetry probes and `clean_vram` handoff waits outside the global mutation lock and run maintenance ticks off the socket accept loop. Claims whose callers disconnect before receiving the grant response SHALL be aborted immediately rather than leaking active leases.

#### Scenario: Client clean-VRAM wait does not block admin verification or fencing

- **GIVEN** a client claim is polling for VRAM cleanup or telemetry probing is in progress
- **WHEN** Host Watchdog sends `verify_grant` or `fence` on the admin socket
- **THEN** the admin RPC completes within normal service latency without waiting behind blocking telemetry probes or handoff sleeps

#### Scenario: Disconnected claim caller does not leak a committed lease

- **GIVEN** a caller sends a claim request and closes its socket before the grant response can be written
- **WHEN** the service detects the broken connection while returning the claim response
- **THEN** the service immediately cancels or aborts the unacknowledged grant so the GPU returns to the pool
