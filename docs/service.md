# Run the host service

Start one service for the GPU pool. The base package includes the service, SQLite, and the dashboard. The operator runs the service, initializes the pool, and grants its members access to the socket.

```bash
canhazgpu service start
canhazgpu admin --gpus 8 --provider nvidia
canhazgpu service status
canhazgpu status --summary
```

Use the host's device count. Without `--provider`, setup detects an available system GPU tool. With `--provider fake`, it initializes a simulated pool for CPU-only verification.

The default socket is `/run/canhazgpu/control.sock`. The default database is `/var/lib/canhazgpu/state.sqlite3`. Provision their directories so the service account can write them. For a shared socket, provide a protected operator-owned runtime directory and grant the configured socket group permission to traverse it. The service sets the socket mode to `0660` when a group is specified. Each caller uses the same endpoint. The service authenticates callers from the Unix connection and uses `--user` as a display label.

An operator can choose paths with flags. The following example creates a private pool endpoint under a writable directory. Use `--group` and appropriate directory permissions for a shared endpoint.

```bash
mkdir -p "$HOME/.local/state/canhazgpu"
canhazgpu service start \
  --socket "$HOME/.local/state/canhazgpu/control.sock" \
  --db-path "$HOME/.local/state/canhazgpu/state.sqlite3"
canhazgpu admin --gpus 4 --provider fake
canhazgpu reserve --gpus 2 --duration 30m
canhazgpu release
```

The operator's default launch record is `$XDG_STATE_HOME/canhazgpu/launch.json`, with `$HOME/.local/state` as the fallback. Set `--launch-path` to choose another record. Independently installed clients can select a custom shared endpoint with `--socket`, `CANHAZGPU_SOCKET`, or the optional configuration file. Explicit flags override values from those other sources.

`service start` starts a detached process and checks readiness. Add `--foreground` to run under a process manager, or set `--log-path` to capture detached service output. `service stop` settles waiting requests and preserves durable reservations, usage history, and workload ownership. The caller's per-run supervisor continues monitoring the workload. `service restart` replays the recorded flags. Apply explicit overrides on restart to adjust settings for that pool.

A failed connection reports the configured endpoint. Restore that service to resume allocation. When the service restarts, it reconciles surviving jobs and uses device evidence before releasing uncertain ownership.
