# Proposal

## Why

Other users of a shared GPU host cannot see canhazgpu's logical reservations in GPU memory telemetry. Operators need a visible, configurable VRAM allocation on each active pool member, with a pool lifecycle that they can control independently of the service and individual clients' reservations.

## What Changes

- Add operator-only `pool create`, `start`, `stop`, `delete`, and `set` commands, plus a read-only `pool status` command, for the existing single host-local pool. Creation saves a stopped pool; stopping drains its reservations before releasing its signal allocations.
- Add a persistent `signal-vram` policy with explicit memory units. Allocate that amount on every active pool member, including while the member is idle or running client work. Changing or releasing an individual reservation does not remove the pool signal.
- Keep the signal allocations in the existing service process. A service restart may briefly release and recreate them, as confirmed during exploration, while preserving the pool's desired state.
- Permit live changes to signal size. Report desired and actual allocation per device, preserve the existing allocation when growth fails, and allow zero to disable signaling.
- Keep service-owned signal allocations distinct from client-owned reservations and VRAM, including KernelBot's own allocations. Only verified canhazgpu signal bytes are excluded from its availability calculation; signal cleanup never frees client allocations.
- Expose pool lifecycle, marker readiness, and resize failures in CLI and local dashboard observations. Retain existing reservation commands and wire formats, including the `admin` initialization entry point.
- Support real signal allocation on NVIDIA and simulated allocation with the fake provider. AMD pools continue to work with signaling disabled; enabling a nonzero signal there reports an unsupported capability.

## Capabilities

### New Capabilities

- `canhazgpu-pools`: Operator-controlled pool lifecycle, continuously held service-owned VRAM signals, live resizing, and ownership boundaries.

### Modified Capabilities

- `canhazgpu-cli`: Pool commands, memory-size parsing, optional file/environment configuration, and desired-versus-observed status.
- `canhazgpu-reservations`: Admission follows pool state and excludes only verified signal allocations from memory pressure; existing reservations retain their ownership during draining.
- `canhazgpu-service`: The existing daemon manages signal allocations and reconciles persistent pool intent across service transitions.
- `canhazgpu-dashboard`: Read-only local pool lifecycle and signal visibility without changing the existing GPU, queue, and report payloads.

## Impact

Changes target `src/canhazgpu/` configuration, CLI, pool state and both storage backends, reservation admission, service reconciliation, and dashboard presentation. Add self-contained NVIDIA allocation code using the standard library and installed CUDA driver, without a KernelBot, PyTorch, CUDA toolkit, or additional service dependency. Extend unit and service integration tests, Redis compatibility checks, documentation, and explicit NVIDIA hardware qualification. Named or multiple pools, arbitrary new membership selectors, client VRAM management, forced workload termination, and uninterrupted allocations across daemon restarts are outside this change.
