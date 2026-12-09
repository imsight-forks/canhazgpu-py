# Spec Delta

## MODIFIED Requirements

### Requirement: Local commands share one authority

Local operations on an initialized pool SHALL use its established host service, authenticate callers via local connection credentials, grant ordinary operations by socket access, and require operator authorization for administration. Parent directories created for group-shared sockets (`--group` or `--client-group`) SHALL be granted group traversal permissions (`0750`) rather than `0700`.

#### Scenario: Independently installed clients use one pool

- **WHEN** two permitted local users invoke commands against the same service socket from separate Python environments
- **THEN** they see the same reservations and queue
- **AND** a custom `--user` label does not change their authorized account

#### Scenario: Group-shared client socket is traversable by group members

- **WHEN** the operator starts the service with `--client-socket /run/canhazgpu-new/agent.sock --client-group gpu-agents` where the parent directory does not yet exist
- **THEN** the newly created directory has group-traversable permissions so members of `gpu-agents` can connect to `agent.sock`

#### Scenario: The local service is unavailable

- **WHEN** a caller sends a local allocation or mutation request while its configured service cannot be reached
- **THEN** the command fails with a diagnostic naming the endpoint and service startup command before mutating any pool state

### Requirement: A run executes in the caller's environment

After securing a lease, `run` SHALL verify an initial heartbeat before launching the workload with the caller's account, terminal, working directory, and sorted `CUDA_VISIBLE_DEVICES`. On timeout or `SIGTERM`, the supervisor SHALL signal verified workload descendants while preserving interactive TTY behavior, and unexpected supervisor exceptions SHALL clean up both child processes and the grant.

#### Scenario: Run an interactive workload

- **WHEN** the caller receives a lease and runs an interactive program
- **THEN** the program retains the foreground terminal and its usual signal and exit behavior
- **AND** the reservation remains valid while supervision confirms ownership

#### Scenario: Workload launch fails

- **WHEN** the supervisor cannot start, the initial lease heartbeat fails, or the workload cannot be executed after a claim
- **THEN** the command returns a failure and the service releases that claim when launch failure is confirmed
- **AND** a repeated cleanup message cannot release a subsequent grant

#### Scenario: A timed run reaches its deadline

- **WHEN** the execution timeout expires or `SIGTERM` arrives for a verified running workload (including one that forked GPU grandchildren)
- **THEN** the supervisor signals the verified workload and its verified descendants and applies SIGKILL after the grace period if verified survivors remain
- **AND** the service releases its GPU after observing exit and meeting availability checks

### Requirement: Service transitions preserve resource ownership

The service SHALL durably record ownership before acknowledging a grant. Controlled shutdown SHALL stop accepting connections, enforce bounded client I/O timeouts, join active handler threads within a bounded drain window, and only then unlink sockets and release the single-instance guard. After any restart, the service SHALL reconcile outstanding grants and partial allocations before re-granting GPUs.

#### Scenario: Stop and recover a live reservation

- **WHEN** an operator stops and restarts the daemon while a managed workload is running
- **THEN** the workload remains under its same-user supervision and the daemon recovers or withholds the corresponding grant based on verified process identity and telemetry
- **AND** valid manual reservations and recorded usage remain available after restart

#### Scenario: Restart does not race with exiting shutdown or stall on idle peers

- **WHEN** an operator invokes `service restart` while an idle client holds an open connection and an in-flight RPC is completing
- **THEN** the exiting daemon bounds the idle peer wait, finishes joining handlers before unlinking sockets and releasing the single-instance guard, and the replacement daemon binds cleanly without socket-unlink races

#### Scenario: Reconcile an interrupted queue

- **WHEN** a daemon crash interrupts a queued request that holds partial allocations
- **THEN** a still-live caller can resume the same request and deadline after reconnecting
- **AND** an expired or abandoned request releases only allocations still attributed to that request

#### Scenario: Process identity is uncertain

- **WHEN** recovery observes a reused PID, an unverifiable owner, or incomplete device telemetry for a recorded run
- **THEN** the service withholds the GPU until it can establish safe availability
- **AND** the supervisor signals only a verified owned workload
