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
| `--db-path` | `CANHAZGPU_PY_DB_PATH` | `db-path` | `/var/lib/canhazgpu/state.sqlite3` |
| `--group` | `CANHAZGPU_PY_GROUP` | `group` | Owner-only socket |
| `--backend` | `CANHAZGPU_PY_BACKEND` | `backend` | `sqlite` |
| `--launch-path` | `CANHAZGPU_PY_LAUNCH_PATH` | `launch-path` | `${XDG_STATE_HOME:-~/.local/state}/canhazgpu/launch.json` |
| `--log-path` | `CANHAZGPU_PY_LOG_PATH` | `log-path` | Service default |
| `--foreground` | `CANHAZGPU_PY_FOREGROUND` | `foreground` | False |
| `--memory-threshold` | `CANHAZGPU_PY_MEMORY_THRESHOLD` | `memory.threshold` | 1024 MiB |
| `--redis-host` | `CANHAZGPU_PY_REDIS_HOST` | `redis.host` | `localhost` |
| `--redis-port` | `CANHAZGPU_PY_REDIS_PORT` | `redis.port` | 6379 |
| `--redis-db` | `CANHAZGPU_PY_REDIS_DB` | `redis.db` | 0 |
| `--remote-host` | `CANHAZGPU_PY_REMOTE_HOSTS` | `remote_hosts` | Empty |

The file also accepts a `service` section for these settings. Dotted environment names such as `CANHAZGPU_PY_REDIS.HOST` work as aliases. Repeat `--remote-host` to supply a list, or use `--no-remote-hosts` to clear it. A caller's explicit Redis host, port, and database must agree with the selected Redis-backed allocator. An explicit memory threshold applies to that invocation.

## Command settings

Use the keys below under the named command in the file. For environment variables, join the command and key with an underscore, uppercase the result, replace dots and hyphens with underscores, and prepend `CANHAZGPU_PY_`. For example, `reserve.gpu-ids` uses `CANHAZGPU_PY_RESERVE_GPU_IDS`. The `CANHAZGPU_PY_RESERVE.GPU-IDS` spelling works too. Use the corresponding long flag without the command prefix on the CLI.

| Command | Keys |
| --- | --- |
| `admin` | `gpus`, `provider`, `force` |
| `pool.create` | `gpus`, `provider`, `signal-vram` |
| `pool.set` | `signal-vram` |
| `pool.status` | `json` |
| `run` | `gpus`, `gpu-ids`, `timeout`, `note`, `user`, `nonblock`, `wait` |
| `reserve` | `gpus`, `gpu-ids`, `duration`, `note`, `user`, `nonblock`, `wait`, `force`, `short` |
| `release` | `gpu-ids` |
| `status` | `json`, `summary`, `no-color`, `remote`, `all` |
| `queue` | `json` |
| `report` | `days`, `json` |
| `web` | `host`, `port`, `demo` |

Boolean flags accept values such as `--json=false` and their paired switches such as `--no-json`. Use comma-separated IDs or repeat `--gpu-ids` to form a list. The file also accepts a sequence of integer IDs.

```bash
canhazgpu-py service start --socket /run/canhazgpu/control.sock --memory-threshold 512
canhazgpu-py --config ./pool.yaml reserve --gpu-ids 0,1 --duration 30m --short
```

## Pool settings

Each row applies to a single pool operation.

| Flag | Environment | File key | Default |
| --- | --- | --- | --- |
| `--gpus` | `CANHAZGPU_PY_POOL_CREATE_GPUS` | `pool.create.gpus` | Required |
| `--provider` | `CANHAZGPU_PY_POOL_CREATE_PROVIDER` | `pool.create.provider` | Auto-detected |
| `--signal-vram` | `CANHAZGPU_PY_POOL_CREATE_SIGNAL_VRAM` | `pool.create.signal-vram` | 0 bytes |
| `--signal-vram` | `CANHAZGPU_PY_POOL_SET_SIGNAL_VRAM` | `pool.set.signal-vram` | No update value |
| `--json` | `CANHAZGPU_PY_POOL_STATUS_JSON` | `pool.status.json` | False |

Write a signal size as a byte count or use an explicit unit such as `MB`, `GB`, `MiB`, or `GiB`. For example, `0.5GiB` and `512MiB` both request 536870912 bytes, while `1GB` requests 1000000000 bytes. Fractional bytes round up. Use `0` to disable signals. A nonzero policy requires NVIDIA with compatible driver support, or the fake provider for simulation.

The settings under `pool.create` apply only at creation. Set reads only its own pool settings. Calling `pool set` with no supplied update returns an error. An explicit zero counts as an update.

```yaml
pool:
  create:
    gpus: 4
    provider: fake
    signal-vram: 512MiB
  status:
    json: true
```

With this file, the following command overrides the signal size while taking the GPU count and provider from the file. The explicit update value disables the signal.

```bash
canhazgpu-py --config ./pool.yaml pool create --signal-vram 1GiB
canhazgpu-py pool set --signal-vram 0
```
