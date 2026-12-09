# Configuration

The CLI works with flags alone. For each option, resolution uses a supplied flag first, then a `CANHAZGPU_PY_*` environment variable, then a file value, then the built-in default. Explicit zero, false, and default-valued options count as supplied. Global flags work on either side of the subcommand. In `run`, the literal `--` ends CLI flag parsing.

Use `--config PATH` or `CANHAZGPU_PY_CONFIG` to select a YAML, JSON, or TOML file. The flag takes precedence over the environment variable. Automatic discovery checks `.canhazgpu-py.yaml`, `.canhazgpu-py.yml`, `.canhazgpu-py.json`, and `.canhazgpu-py.toml` in the home directory, then the working directory. A flag on `service restart` updates the saved startup settings. A plain restart replays the saved settings.

## Upgrade an existing Python configuration

Apply the new prefix to environment settings used by Python, for example `CANHAZGPU_SOCKET` becomes `CANHAZGPU_PY_SOCKET` and `CANHAZGPU_CONFIG` becomes `CANHAZGPU_PY_CONFIG`. For automatic discovery, copy your Python file to a `.canhazgpu-py` filename with the same extension. You can also select the existing file by path with either command.

```bash
canhazgpu-py --config "$HOME/.canhazgpu.yaml" status
CANHAZGPU_PY_CONFIG="$HOME/.canhazgpu.yaml" chg-py status
```

Reuse the same socket, database, and launch record settings to access the existing pool. Switching commands and config lookup requires no data conversion.

## Global settings

| Flag | Environment | File key | Default |
| --- | --- | --- | --- |
| `--socket` | `CANHAZGPU_PY_SOCKET` | `socket` | `/run/canhazgpu/control.sock` |
| `--client-socket` | `CANHAZGPU_PY_CLIENT_SOCKET` | `client-socket` | Disabled |
| `--db-path` | `CANHAZGPU_PY_DB_PATH` | `db-path` | `/var/lib/canhazgpu/state.sqlite3` |
| `--group` | `CANHAZGPU_PY_GROUP` | `group` | Owner-only socket |
| `--client-group` | `CANHAZGPU_PY_CLIENT_GROUP` | `client-group` | Falls back to `--group` |
| `--backend` | `CANHAZGPU_PY_BACKEND` | `backend` | `sqlite` |
| `--launch-path` | `CANHAZGPU_PY_LAUNCH_PATH` | `launch-path` | `${XDG_STATE_HOME:-~/.local/state}/canhazgpu/launch.json` |
| `--log-path` | `CANHAZGPU_PY_LOG_PATH` | `log-path` | Service default |
| `--foreground` | `CANHAZGPU_PY_FOREGROUND` | `foreground` | False |
| `--memory-threshold` | `CANHAZGPU_PY_MEMORY_THRESHOLD` | `memory.threshold` | 1024 MiB |
| `--redis-host` | `CANHAZGPU_PY_REDIS_HOST` | `redis.host` | `localhost` |
| `--redis-port` | `CANHAZGPU_PY_REDIS_PORT` | `redis.port` | 6379 |
| `--redis-db` | `CANHAZGPU_PY_REDIS_DB` | `redis.db` | 0 |
| `--remote-host` | `CANHAZGPU_PY_REMOTE_HOSTS` | `remote_hosts` | Empty |

The file also accepts a `service` section for these settings. Dotted environment names such as `CANHAZGPU_PY_REDIS.HOST` work as aliases. Repeat `--remote-host` to supply a list, or use `--no-remote-hosts` to clear it. When `--client-socket` is configured, `--socket` remains operator-only (`0600`) while `--client-socket` receives `0660` permissions for `--client-group` (or `--group` when `--client-group` is omitted). A caller's explicit Redis host, port, and database must agree with the selected Redis-backed allocator. An explicit memory threshold applies to that invocation.

## Command settings

Use the keys below under the named command in the file. For environment variables, join the command and key with an underscore, uppercase the result, replace dots and hyphens with underscores, and prepend `CANHAZGPU_PY_`. For example, `reserve.gpu-ids` uses `CANHAZGPU_PY_RESERVE_GPU_IDS`. The `CANHAZGPU_PY_RESERVE.GPU-IDS` spelling works too. Use the corresponding long flag without the command prefix on the CLI.

| Command | Keys |
| --- | --- |
| `admin` | `gpus`, `provider`, `force` |
| `pool.create` | `gpus`, `provider`, `signal-vram`, `eligible-gpus`, `excluded-gpus`, `max-gpus`, `standby-gpus` |
| `pool.set` | `signal-vram`, `eligible-gpus`, `excluded-gpus`, `max-gpus`, `standby-gpus` |
| `pool.pin` | `gpu`, `role`, `owner`, `json` |
| `pool.unpin` | `gpu`, `json` |
| `pool.status` | `json` |
| `fence` | `gpu`, `owner`, `reason`, `json` |
| `unfence` | `gpu`, `owner`, `json` |
| `run` | `gpus`, `gpu-ids`, `timeout`, `note`, `user`, `nonblock`, `wait`, `role`, `priority`, `clean-vram`, `idle-profile`, `on-contention`, `max-retries`, `receipt-path` |
| `reserve` | `gpus`, `gpu-ids`, `duration`, `note`, `user`, `nonblock`, `wait`, `role`, `priority`, `clean-vram`, `idle-profile`, `force`, `short` |
| `release` | `gpu-ids` |
| `status` | `json`, `summary`, `no-color`, `remote`, `all` |
| `queue` | `json` |
| `report` | `days`, `json` |
| `web` | `host`, `port`, `demo` |

Boolean flags accept values such as `--json=false` and their paired switches such as `--no-json` or `--no-clean-vram`. Use comma-separated IDs or repeat `--gpu-ids` to form a list. The file also accepts a sequence of integer IDs.

```bash
canhazgpu-py service start --socket /run/canhazgpu/admin.sock --client-socket /run/canhazgpu/client.sock --memory-threshold 512
canhazgpu-py --config ./pool.yaml reserve --gpu-ids 0,1 --role judge --clean-vram --idle-profile strict --duration 30m --short
```

## Pool settings

Each row applies to a single pool operation. `--eligible` and `--excluded` are accepted as CLI and config aliases for `--eligible-gpus` and `--excluded-gpus`.

| Flag | Environment | File key | Default |
| --- | --- | --- | --- |
| `--gpus` | `CANHAZGPU_PY_POOL_CREATE_GPUS` | `pool.create.gpus` | Required unless `--eligible-gpus` is set |
| `--provider` | `CANHAZGPU_PY_POOL_CREATE_PROVIDER` | `pool.create.provider` | Auto-detected |
| `--signal-vram` | `CANHAZGPU_PY_POOL_CREATE_SIGNAL_VRAM` | `pool.create.signal-vram` | 0 bytes |
| `--eligible-gpus` | `CANHAZGPU_PY_POOL_CREATE_ELIGIBLE_GPUS` | `pool.create.eligible-gpus` | Legacy `0..gpus-1` |
| `--excluded-gpus` | `CANHAZGPU_PY_POOL_CREATE_EXCLUDED_GPUS` | `pool.create.excluded-gpus` | Empty |
| `--max-gpus` | `CANHAZGPU_PY_POOL_CREATE_MAX_GPUS` | `pool.create.max-gpus` | Unlimited |
| `--standby-gpus` | `CANHAZGPU_PY_POOL_CREATE_STANDBY_GPUS` | `pool.create.standby-gpus` | All eligible when signaled |
| `--signal-vram` | `CANHAZGPU_PY_POOL_SET_SIGNAL_VRAM` | `pool.set.signal-vram` | No update value |
| `--eligible-gpus` | `CANHAZGPU_PY_POOL_SET_ELIGIBLE_GPUS` | `pool.set.eligible-gpus` | No update value |
| `--excluded-gpus` | `CANHAZGPU_PY_POOL_SET_EXCLUDED_GPUS` | `pool.set.excluded-gpus` | No update value |
| `--max-gpus` | `CANHAZGPU_PY_POOL_SET_MAX_GPUS` | `pool.set.max-gpus` | No update value (`none` clears) |
| `--standby-gpus` | `CANHAZGPU_PY_POOL_SET_STANDBY_GPUS` | `pool.set.standby-gpus` | No update value |
| `--json` | `CANHAZGPU_PY_POOL_STATUS_JSON` | `pool.status.json` | False |

Write a signal size as a byte count or use an explicit unit such as `MB`, `GB`, `MiB`, or `GiB`. For example, `0.5GiB` and `512MiB` both request 536870912 bytes, while `1GB` requests 1000000000 bytes. Fractional bytes round up. Use `0` to disable signals. A nonzero policy requires NVIDIA with compatible driver support, or the fake provider for simulation.

The settings under `pool.create` apply only at creation. `pool set` reads only its own pool settings. Calling `pool set` with no supplied update returns an error. An explicit zero counts as an update for `--signal-vram` and `--standby-gpus`, and `--max-gpus none` clears an active cap.

```yaml
pool:
  create:
    provider: nvidia
    eligible-gpus: all
    excluded-gpus: [7]
    max-gpus: 5
    standby-gpus: 2
    signal-vram: 512MiB
  status:
    json: true
```

With this file, the following command overrides the signal size while taking membership and standby settings from the file. The explicit update value disables the signal.

```bash
canhazgpu-py --config ./pool.yaml pool create --signal-vram 1GiB
canhazgpu-py pool set --signal-vram 0
```
