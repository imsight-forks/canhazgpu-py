# Spec Delta

## MODIFIED Requirements

### Requirement: Allocation uses current device evidence

The service SHALL observe the configured provider before granting a lease using the reference memory threshold and GPU availability states. Manual `--force` SHALL bypass the unreserved-memory check, while existing leases and unresolved cleanup retain ownership priority. NVIDIA devices reporting `[N/A]` utilization with valid index, UUID, and memory SHALL be retained rather than dropped.

#### Scenario: Respect foreign usage and the threshold

- **WHEN** a GPU with no lease has measured memory usage above the effective threshold, which defaults to 1,024 MiB
- **THEN** it appears as `UNRESERVED` and normal allocation excludes it
- **AND** a manual forced request can reserve an otherwise eligible GPU in that state

#### Scenario: Surface detection errors and model information

- **WHEN** a native device is probed
- **THEN** status uses the provider's process ownership, memory, detected model, and hardware model information where available
- **AND** failed or incomplete evidence for a requested GPU prevents a new claim while that evidence is required

#### Scenario: Retain NVIDIA device when utilization reads N/A

- **WHEN** `nvidia-smi` reports valid index, UUID, name, and memory usage alongside `[N/A]` for `utilization.gpu`
- **THEN** the provider retains that GPU observation with conservative/missing utilization handling instead of dropping the GPU from inventory

### Requirement: Redis deployments reuse Go pool data

The Redis compatibility backend SHALL read and write Go-consumable records, support legacy history/timestamp formats, persist and load leases and release timestamps for arbitrary non-contiguous GPU indices (including indices `>= pool.count`), and retry consistent read snapshots on `WatchError`. Supported cutover SHALL occur after Go-managed runs and queues drain.

#### Scenario: Use existing manual holds and history

- **WHEN** the Python service starts against the Redis dataset from a quiesced Go deployment with active manual holds and usage history
- **THEN** it preserves the pool count, provider, manual reservation ownership and expiry, and reporting history without an administrative reset
- **AND** a data set that predates the provider key retains the reference NVIDIA default

#### Scenario: Read Python-written records with Go

- **WHEN** the operator performs the documented rollback after Python queues and runs drain
- **THEN** the pinned Go executable can read manual holds, pool data, and usage history written by the Python compatibility backend

#### Scenario: Persist non-contiguous eligible GPU leases in Redis

- **GIVEN** a Redis-backed pool configured with 2 eligible GPUs at physical indices 5 and 7 on an 8-GPU host
- **WHEN** a caller leases GPU 5 and subsequent transactions read state, run `verify_grant`, or call `fence`
- **THEN** Redis reloads the active lease and `last_released` metadata for indices 5 and 7 without dropping leases at indices `>= pool.count`
- **AND** a concurrent mutation during `snapshot()` triggers a bounded retry instead of failing immediately with a store error
