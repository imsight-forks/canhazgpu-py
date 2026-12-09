# Spec Delta

## MODIFIED Requirements

### Requirement: Operators initialize a known GPU pool

The service SHALL support `admin --gpus N` with a positive count and a provider selected from NVIDIA, AMD, or fake. It SHALL persist pool settings and require an authorized, explicit `--force` to reset an initialized pool. Legacy initialization SHALL create an active pool with signaling disabled. An authorized reset SHALL retain an existing signal policy and reconcile it against the new membership.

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

#### Scenario: Reset a pool with signals enabled

- **WHEN** an authorized settled-pool reset changes the count while retaining a supported provider
- **THEN** the existing signal size remains configured and is reconciled for the resulting members
- **AND** a provider change that cannot support the retained signal is rejected before mutation

### Requirement: Allocation uses current device evidence

The service SHALL observe the configured provider before granting a lease and use the reference memory threshold and GPU availability states. It SHALL subtract only its verified actual signal bytes when evaluating usage. A valid manual `--force` request SHALL bypass only the unreserved-memory check. Existing leases and work whose cleanup is unresolved SHALL retain ownership priority.

#### Scenario: Respect foreign usage and the threshold

- **WHEN** a GPU with no lease has measured memory usage above the effective threshold after excluding the service-owned signal, with the threshold defaulting to 1,024 MiB
- **THEN** it appears as `UNRESERVED` and normal allocation excludes it
- **AND** a manual forced request can reserve an otherwise eligible GPU in that state

#### Scenario: Surface detection errors and model information

- **WHEN** a native device is probed
- **THEN** status uses the provider's process ownership, memory, detected model, and hardware model information where available
- **AND** failed or incomplete evidence for a requested GPU prevents a new claim while that evidence is required

#### Scenario: Ignore only the service's own allocation

- **WHEN** an otherwise idle member holds a verified 2 GiB canhazgpu signal and the threshold is 1 GiB
- **THEN** that signal alone does not mark the GPU as externally occupied or block allocation
- **AND** a separate client's allocation remains part of measured usage even if its size or owner account matches the signal

#### Scenario: Reject stale signal deductions

- **WHEN** persisted signal evidence belongs to an earlier service instance or a different physical GPU
- **THEN** the service does not subtract those bytes as a live owned allocation
- **AND** it withholds a new grant when current marker ownership or device evidence is unresolved

## ADDED Requirements

### Requirement: Pool lifecycle gates all new reservations

New manual and run reservations SHALL require an active pool and a member with a signal ready for the current policy, or an explicitly disabled signal. A stopped or draining pool SHALL reject new requests before enqueueing them. Neither a manual force flag nor free telemetry SHALL bypass lifecycle or signal-readiness checks.

#### Scenario: Request work from a stopped or draining pool

- **WHEN** a caller requests a manual or run reservation while the pool is stopped or draining
- **THEN** it receives a pool-state diagnostic without a new lease or queue entry
- **AND** existing owners can still release or complete their grants

#### Scenario: Some active members have unresolved signals

- **WHEN** the pool is active and only a subset of members has converged to the current signal policy
- **THEN** count-based allocation can use eligible ready members
- **AND** an exact-ID request cannot obtain an unresolved member, including with `--force`

### Requirement: Signals do not become user reservations or usage

Pool signals SHALL remain separate from manual and run grants, queue positions, user accounting, and client-owned VRAM reservations. Lease expiry, cancellation, and normal cleanup SHALL evaluate occupancy without the verified pool signal, while retaining unrelated client usage as evidence.

#### Scenario: Finish a workload while the pool signal remains

- **WHEN** a managed workload exits and its own GPU usage is gone but the pool's signal remains
- **THEN** normal cleanup can release the grant
- **AND** the signal does not count as continuing user activity or create a usage-history entry

#### Scenario: Client-owned memory remains after completion

- **WHEN** cleanup observes a separate client allocation that cannot be attributed to the service-owned signal
- **THEN** it retains that evidence when determining availability or uncertain cleanup
- **AND** it does not free the allocation or relabel it as the pool's signal
