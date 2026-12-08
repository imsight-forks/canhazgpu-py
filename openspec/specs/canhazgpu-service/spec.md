# canhazgpu-service Specification

## Purpose

Coordinate local commands and job supervisors through one host allocator with an operator-managed lifecycle and durable ownership records.

## Requirements

### Requirement: The installed CLI manages the host service

The base installation SHALL provide `service start`, `service status`, `service stop`, and `service restart`. It SHALL run the service in the background by default and offer a foreground mode. Start SHALL report success only when the selected local endpoint can serve requests.

#### Scenario: Start and inspect a service from the installed wheel

- **WHEN** the operator starts a service from a clean base installation
- **THEN** the CLI reports readiness once the service can answer a status request on its socket
- **AND** `service status` reports whether the service is running, the active backend and socket, and whether the pool is initialized

#### Scenario: Detect a conflicting start

- **WHEN** an operator starts a second service for a pool with a live allocator
- **THEN** the command identifies the existing service or reports a configuration conflict and leaves that service in charge of the pool

#### Scenario: Restart a service started with flags

- **WHEN** an operator restarts the selected service without a config file after starting it with CLI settings
- **THEN** the service uses its recorded effective startup values and applies any explicit restart overrides
- **AND** it identifies incompatible reuse of an existing pool and reports the conflict before admitting work

### Requirement: Local commands share one authority

Local operations on an initialized pool SHALL use its established host service. The service SHALL use local connection credentials to determine the caller's account. Socket access grants ordinary pool operations. Host administration and service control SHALL require operator authorization.

#### Scenario: Independently installed clients use one pool

- **WHEN** two permitted local users invoke commands against the same service socket from separate Python environments
- **THEN** they see the same reservations and queue
- **AND** a custom `--user` label does not change their authorized account

#### Scenario: The local service is unavailable

- **WHEN** a caller sends a local allocation or mutation request while its configured service cannot be reached
- **THEN** the command fails with a diagnostic naming the endpoint and service startup command before mutating any pool state

### Requirement: A run executes in the caller's environment

After an admitted `run` secures a lease, the tool SHALL launch the workload with the caller's account, terminal, working directory, and environment with sorted allocated indices in `CUDA_VISIBLE_DEVICES`. The service SHALL associate the lease with the verified workload and its supervisor until completion or reconciliation.

#### Scenario: Run an interactive workload

- **WHEN** the caller receives a lease and runs an interactive program
- **THEN** the program retains the foreground terminal and its usual signal and exit behavior
- **AND** the reservation remains valid while supervision confirms ownership

#### Scenario: Workload launch fails

- **WHEN** the supervisor cannot start or the workload cannot be executed after a claim
- **THEN** the command returns a failure and the service releases that claim when launch failure is confirmed
- **AND** a repeated cleanup message cannot release a subsequent grant

#### Scenario: A timed run reaches its deadline

- **WHEN** the execution timeout expires for a verified running workload
- **THEN** the supervisor sends SIGINT to the workload PID and applies SIGKILL after the 30-second grace period if that same workload is still present
- **AND** the service releases its GPU after observing the exit and meeting the availability checks

### Requirement: Service transitions preserve resource ownership

The service SHALL durably record ownership before acknowledging a grant. A controlled shutdown SHALL stop admitting requests and settle pending work before closing the listener. Following any restart, the service SHALL reconcile outstanding grants and provisional allocations before granting their GPUs again.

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
