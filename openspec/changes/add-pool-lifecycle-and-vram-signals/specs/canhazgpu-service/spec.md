# Spec Delta

## MODIFIED Requirements

### Requirement: Local commands share one authority

Local operations on an initialized pool SHALL use its established host service. The service SHALL use local connection credentials to determine the caller's account. Socket access grants ordinary pool operations and pool status. Host administration, pool creation, lifecycle and policy changes, and service control SHALL require operator authorization.

#### Scenario: Independently installed clients use one pool

- **WHEN** two permitted local users invoke commands against the same service socket from separate Python environments
- **THEN** they see the same reservations and queue
- **AND** a custom `--user` label does not change their authorized account

#### Scenario: The local service is unavailable

- **WHEN** a caller sends a local allocation or mutation request while its configured service cannot be reached
- **THEN** the command fails with a diagnostic naming the endpoint and service startup command before mutating any pool state

#### Scenario: Ordinary members cannot change the pool

- **WHEN** a permitted member without operator authority attempts to create, start, stop, delete, or resize the pool
- **THEN** the service rejects the operation without changing pool state or allocations
- **AND** that member can still inspect pool status and use permitted reservation operations

### Requirement: Service transitions preserve resource ownership

The service SHALL durably record ownership before acknowledging a grant. A controlled shutdown SHALL stop admitting requests and settle pending work before closing the listener. Following any restart, the service SHALL reconcile outstanding grants and provisional allocations before granting their GPUs again. Recovery SHALL also respect persisted pool lifecycle intent.

#### Scenario: Stop and recover a live reservation

- **WHEN** an operator stops and restarts the daemon while a managed workload is running
- **THEN** the workload remains under its same-user supervision and the daemon recovers or withholds the corresponding grant based on verified process identity and telemetry
- **AND** valid manual reservations and recorded usage remain available after restart

#### Scenario: Reconcile an interrupted queue

- **WHEN** a daemon crash interrupts a queued request that holds partial allocations
- **THEN** a still-live caller can resume the same request and deadline after reconnecting
- **AND** an expired or abandoned request releases only allocations still attributed to that request

#### Scenario: Process identity is uncertain

- **WHEN** recovery observes a reused PID, an unverifiable owner, or incomplete device telemetry for a recorded run
- **THEN** the service withholds the GPU until it can establish safe availability
- **AND** the supervisor signals only a verified owned workload

#### Scenario: Recover a stopped pool

- **WHEN** the service restarts with a persisted stopped pool
- **THEN** the pool stays stopped with no signal allocations
- **AND** new reservations remain rejected until an operator starts the pool

## ADDED Requirements

### Requirement: The existing service manages pool signal resources

Pool signals SHALL be managed through the installed host service without another user-managed daemon. Service shutdown SHALL release only its own signal resources and preserve pool configuration and existing client ownership. A release-and-recreate gap during service restart is permitted. Readiness SHALL distinguish a reachable service from a pool whose signals are established.

#### Scenario: Restart an active signaled pool

- **WHEN** the service stops and restarts with an active pool and nonzero signal policy
- **THEN** the old service releases its signal resources and the replacement reconciles the saved policy
- **AND** new grants use a device only after current-instance signal readiness is established
- **AND** any client workload and its own VRAM remain untouched

#### Scenario: Restart after an unclean service exit

- **WHEN** a replacement daemon reads signal observations left by a crashed instance
- **THEN** it treats them as stale rather than as proof of a current allocation
- **AND** it establishes and observes its own resources before deducting their bytes or declaring them ready

### Requirement: Pool reconciliation operates without client activity

The service SHALL reconcile active or draining pool signals even when no user reservations or waiters exist. Accepted configuration changes SHALL be durable before the response. Status and recovery SHALL distinguish desired settings from verified current allocations, including per-device failures and their observation freshness.

#### Scenario: Maintain signals on an unused pool

- **WHEN** an active pool has no reservations or queued requests
- **THEN** the service still establishes and observes its configured signals
- **AND** allocation failures remain visible and can be retried without a client creating work

#### Scenario: Recover a partially applied update

- **WHEN** the daemon exits after persisting a new signal policy but before applying it to all GPUs
- **THEN** its replacement restores the latest desired policy and reconciles every member
- **AND** an older in-flight update cannot overwrite observations for a newer policy

### Requirement: Pool lifecycle state survives either supported backend

SQLite and Redis deployments SHALL persist pool lifecycle intent and signal policy with existing reservations and history. Legacy pool records without these fields SHALL recover as active pools with signaling disabled. Deleting a stopped pool SHALL remove its definition from the selected backend so it cannot reappear after restart.

#### Scenario: Upgrade an existing pool

- **WHEN** the service reads a previously supported SQLite or Redis pool with no lifecycle or signal fields
- **THEN** it preserves the pool's count, provider, leases, queue, and history
- **AND** it defaults to active with zero signal bytes without requiring an administrative reset

#### Scenario: Persist a deletion

- **WHEN** an operator deletes a stopped pool and restarts the service using the same backend
- **THEN** the pool remains absent and its former signal settings are not reactivated
- **AND** existing usage history is preserved
