# Run the host service

Start one service for the GPU pool. The base package includes the service, SQLite, and the dashboard. The operator runs the service, initializes the pool, and grants its members access to the socket.

```bash
canhazgpu-py service start
canhazgpu-py admin --gpus 8 --provider nvidia
canhazgpu-py service status
canhazgpu-py status --summary
```

Use the host's device count. Without `--provider`, setup detects an available system GPU tool. With `--provider fake`, it initializes a simulated pool for CPU-only verification.

The default socket is `/run/canhazgpu/control.sock`. The default database is `/var/lib/canhazgpu/state.sqlite3`. Provision their directories so the service account can write them. For a shared socket, provide a protected operator-owned runtime directory and grant the configured socket group permission to traverse it. The service sets the socket mode to `0660` when a group is specified. Each caller uses the same endpoint. The service authenticates callers from the Unix connection and uses `--user` as a display label.

An operator can choose paths with flags. The following example creates a private pool endpoint under a writable directory. Use `--group` and appropriate directory permissions for a shared endpoint.

```bash
mkdir -p "$HOME/.local/state/canhazgpu"
canhazgpu-py service start \
  --socket "$HOME/.local/state/canhazgpu/control.sock" \
  --db-path "$HOME/.local/state/canhazgpu/state.sqlite3"
canhazgpu-py admin --gpus 4 --provider fake
canhazgpu-py reserve --gpus 2 --duration 30m
canhazgpu-py release
```

The operator's default launch record is `$XDG_STATE_HOME/canhazgpu/launch.json`, with `$HOME/.local/state` as the fallback. Set `--launch-path` to choose another record. Independently installed clients can select a custom shared endpoint with `--socket`, `CANHAZGPU_PY_SOCKET`, or the optional configuration file. Explicit flags override values from those other sources.

`service start` starts a detached process and checks readiness. Add `--foreground` to run under a process manager, or set `--log-path` to capture detached service output. `service stop` settles waiting requests and preserves durable reservations, usage history, and workload ownership. The caller's per-run supervisor continues monitoring the workload. `service restart` replays the recorded flags. Apply explicit overrides on restart to adjust settings for that pool.

A failed connection reports the configured endpoint. Restore that service to resume allocation. When the service restarts, it reconciles surviving jobs and uses device evidence before releasing uncertain ownership.

## Host integration socket operations

These operations use the service's newline-delimited JSON protocol. Send an envelope with `version: 1`, `operation`, and `params`.

- Supply `eligible_uuids` with `count` in a `claim` request to select from a non-empty list of physical GPU UUIDs. The service still applies pool membership, exclusions, pins, and clean VRAM checks. Leave out exact selections `ids` and `uuids` when using this list. A pending request retains its original candidate list.
- Use the admin socket for `verify_grant` with `grant`, `gpu_uuid`, `pid`, `start_ticks`, and `boot_id`. The operation returns only `{"verified": true}` or `{"verified": false}`. A successful verification confirms that the exact live process owns an active judge run lease obtained with strict idle checks and a clean VRAM handoff. The operation reads state without extending the lease.
- Use the admin socket for `fence` and `unfence` with `gpu_uuid` and an optional `owner` label, plus `reason` when fencing. Use a stable separate owner label for each coordinating subsystem, such as `watchdog`. Omitting it uses `operator`. Removing an owner's fence leaves other owners' fences in force. The `fence_owners` list in status identifies the remaining owners.
- The `fence` response includes `lease_active`, sampled when the fence is committed. A true value means a prior lease remains unsettled. The fence prevents new claims but does not terminate existing owners. Repeat the same owner-scoped fence to confirm the old lease has drained before starting physical maintenance.

## VRAM signal driver and ownership

An NVIDIA pool with a nonzero signal needs the installed NVIDIA driver and access to the pool's physical GPU UUIDs through `libcuda.so.1`. Each device must support CUDA virtual memory management. The service loads the library when it first allocates a signal, matches the physical UUID to a visible CUDA device, and uses `cuMemCreate` to hold local VRAM in driver-granularity segments. The allocation needs no CUDA context, CUDA toolkit, PyTorch, or companion service. The fake provider simulates the requested byte count, and a disabled signal needs no CUDA library. AMD pools support only a disabled signal. [CUDA Driver API virtual memory management](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__VA.html)

Signal handles live in the service process. Growth adds segments to the existing signal and shrink releases its excess segments. A failed growth keeps the previous signal and attempts to release newly acquired segments. If the driver rejects a release, the service tracks the outstanding handle for retry. Signal cleanup releases only these handles, leaving allocations owned by clients in place. A service restart can briefly drop the signal while the replacement service establishes its own allocations.

`service status` reports daemon availability. Use `pool status` to verify that the configured signals are ready. The daemon restores the active or draining pool intent after restart and keeps a deliberately stopped pool stopped. Use `pool stop` to drain work and free the signals while keeping the service available.
