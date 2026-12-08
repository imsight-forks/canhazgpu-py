# Proposal

## Why

The Python fork needs to serve the same shared-host GPU workflows as the Go tool and install as a single PyPI package. A bundled allocator with durable local state lets users share a GPU pool after one host setup without provisioning Redis for a new deployment.

## What Changes

- Implement the Go command surface with Click and expose both `canhazgpu` and `chg`. Preserve command arguments, shell completion, script output, exit behavior, and dashboard APIs from the pinned Go reference.
- Bundle a host-local service with `service start`, `status`, `stop`, and `restart`. Use SQLite to persist reservations, queued requests, and usage history for new pools. Existing Go deployments can select a Redis backend and reuse their existing pool data.
- Let operators and users supply every setting with CLI options. Accept optional configuration files and environment variables, with explicit options taking precedence.
- **BREAKING** for Go deployments, the cutover requires starting the bundled service on the GPU host. A Redis-backed cutover retains manual reservations and history after Go run supervisors and queued requests have drained.

## Capabilities

### New Capabilities

- `canhazgpu-cli` covers the installed CLI, configuration precedence, and command and output compatibility.
- `canhazgpu-service` covers host-local service lifecycle, shared access, and supervised foreground jobs.
- `canhazgpu-reservations` covers GPU discovery, durable leases, allocation and queue behavior, and Redis interoperability.
- `canhazgpu-dashboard` covers the web application, status and reporting APIs, and remote read operations.

### Modified Capabilities

## Impact

The installable package gains the CLI, host service, storage backends, and dashboard assets. The base wheel depends on Click, PyYAML, Flask, and Waitress. The Redis Python client is a compatibility extra. Host prerequisites are the applicable GPU management tool and OpenSSH for remote monitoring. Release verification covers Python 3.12 or later and locked Pixi environments for Linux on ARM64 and x86-64. Use NVIDIA for GPU-specific tests and the fake provider for CPU-only integration. [Pinned Go reference](https://github.com/imsight-forks/canhazgpu-py/tree/38ec623526ee4269847c55837ec5aa097c4e0270)
