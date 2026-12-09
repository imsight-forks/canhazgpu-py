# Spec Delta

## Purpose

Let operators control a host's GPU pool independently of the service process and maintain a visible VRAM signal without taking ownership of clients' reservations or allocations.

## ADDED Requirements

### Requirement: Operators control a persistent pool lifecycle

The service SHALL maintain one host-local pool with a positive GPU count, provider, desired lifecycle state, and signal size. Creating a pool SHALL leave it stopped. Starting, stopping, updating, and deleting a pool SHALL require operator authorization. Starting an active pool and stopping a stopped pool SHALL be idempotent.

#### Scenario: Create and activate a pool

- **WHEN** an operator creates a four-GPU NVIDIA pool with a 512 MiB signal
- **THEN** its definition persists without allocating VRAM or admitting reservations
- **AND** starting it establishes the configured signals before the corresponding devices become eligible for new reservations

#### Scenario: Retain existing membership semantics

- **WHEN** an operator creates a pool with count N
- **THEN** its members are host GPU indices 0 through N minus one
- **AND** the pool rejects duplicate creation until the existing definition is deleted

#### Scenario: Delete a stopped pool

- **WHEN** an operator deletes a stopped pool with no unsettled reservations or owned signal allocations
- **THEN** the service removes its definition while preserving usage history
- **AND** deletion of an active or draining pool fails without changing it

### Requirement: Pool stop drains existing reservations

A stop request SHALL immediately close admission and retire queued requests and their partial holds. Existing completed grants SHALL remain owned until release, expiry, or verified workload cleanup. The pool SHALL retain its signals while draining and become stopped only after its reservations settle and its own signals are released.

#### Scenario: Stop while a workload and waiter exist

- **WHEN** an operator stops a pool with one running workload and one queued request
- **THEN** the waiter receives a pool-stopping outcome and its partial holds are retired
- **AND** the workload continues with its existing grant while new reservations are rejected
- **AND** the pool releases its signals and reports stopped after the workload has settled

#### Scenario: Drain a manual hold

- **WHEN** a manual reservation exists at pool stop
- **THEN** the pool remains draining until that reservation is released or expires
- **AND** repeated stop requests do not extend its expiry or terminate client processes

#### Scenario: Service restart during draining

- **WHEN** the service restarts before a pool has finished stopping
- **THEN** it resumes draining and keeps admission closed
- **AND** it does not reactivate the pool because the service has restarted

### Requirement: Active pool members retain their signal allocations

A nonzero signal policy SHALL hold the requested VRAM on every ready active pool member independently of individual grants. Creating, releasing, or expiring a client reservation SHALL NOT remove the signal. Actual allocations SHALL be reported in bytes, including any driver-required rounding.

#### Scenario: Idle and leased members remain signaled

- **WHEN** a GPU with an established pool signal is reserved, used, and released by a client
- **THEN** its signal remains allocated throughout those transitions
- **AND** its physical VRAM usage remains visibly higher by the signal allocation while the service owns it

#### Scenario: Allocation has not succeeded

- **WHEN** the service cannot establish a member's requested signal
- **THEN** that member is not eligible for a new grant
- **AND** pool status reports its pending or failed allocation without presenting it as ready

### Requirement: Operators can resize signals without restarting the pool

The service SHALL persist signal-size updates for stopped and active pools. A live update SHALL preserve existing client grants and maintain the existing signal while attempting nonzero replacement or growth. It SHALL expose the desired size, actual size, and convergence outcome for each member. Zero SHALL disable only the pool's signal allocations.

#### Scenario: Increase signal size while a client runs

- **WHEN** an operator changes an active pool's signal from 512 MiB to 1 GiB
- **THEN** the service attempts the update without stopping the client's workload or releasing its grant
- **AND** new grants use only members whose signals satisfy the current policy

#### Scenario: Growth fails or succeeds on only some members

- **WHEN** available VRAM is insufficient for a requested increase on one member
- **THEN** the previous allocation on that member remains owned and visible
- **AND** status distinguishes the new desired size from each member's actual allocation and reports the failed member
- **AND** successful members retain their new allocations and reconciliation can retry the remaining member

#### Scenario: Reduce or disable the signal

- **WHEN** an operator reduces a live signal to a smaller nonzero size or zero
- **THEN** the service releases only its excess or complete signal allocation respectively
- **AND** clients' allocations, grants, and processes remain unchanged

#### Scenario: Update a stopped pool

- **WHEN** an operator changes the signal size of a stopped pool
- **THEN** the new setting persists without allocating VRAM until the pool starts

### Requirement: Pool signals and client allocations have separate ownership

The service SHALL own only its signal allocations. Client-managed VRAM reservations, including KernelBot allocations, SHALL remain owned by those clients. Pool updates, stop, deletion, and service shutdown SHALL NOT free, resize, adopt, or signal a client allocation or process as part of signal management.

#### Scenario: KernelBot retains its own VRAM reservation

- **WHEN** KernelBot holds a separate allocation on a pool member and the operator resizes the pool signal
- **THEN** only canhazgpu's signal changes
- **AND** KernelBot retains its allocation and its own reservation lifecycle

#### Scenario: Stop with external allocations still present

- **WHEN** tracked pool reservations have settled and the service releases its own signals, while an external client's VRAM remains allocated
- **THEN** pool stop can complete after verifying its own cleanup
- **AND** it does not require total device memory usage to fall to zero or terminate that external client

### Requirement: Signal support is explicit for each provider

Signals SHALL default to zero. A nonzero NVIDIA signal SHALL use the installed driver without requiring PyTorch, a CUDA toolkit, or another service. The fake provider SHALL simulate signal state for functional checks. A nonzero signal for AMD SHALL be rejected before changing the desired policy until that provider supports it.

#### Scenario: Enable signaling with the base NVIDIA installation

- **WHEN** a working NVIDIA driver provides the required allocation capability
- **THEN** the base package can establish and release pool signals
- **AND** missing capability produces an actionable error without falsely reporting allocation success

#### Scenario: Use AMD without signals

- **WHEN** an operator uses an AMD pool with a zero signal and later requests a nonzero signal
- **THEN** ordinary pool operation remains supported
- **AND** the unsupported update is rejected without altering the previous policy
