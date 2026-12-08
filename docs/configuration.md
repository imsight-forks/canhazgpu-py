# Configuration

The CLI works with flags alone. For each option, resolution uses a supplied flag first, then an environment variable, then a file value, then the built-in default. Explicit zero, false, and default-valued options count as supplied. Global flags work on either side of the subcommand. In `run`, the literal `--` ends canhazgpu flag parsing.

Use `--config PATH` or `CANHAZGPU_CONFIG` to select a YAML, JSON, or TOML file. With neither, canhazgpu looks for `.canhazgpu.yaml`, `.canhazgpu.yml`, `.canhazgpu.json`, and `.canhazgpu.toml` in the home directory, then the working directory. A flag on `service restart` updates the saved startup settings. A plain restart replays the saved settings.

## Global settings

| Flag | Environment | File key | Default |
| --- | --- | --- | --- |
| `--socket` | `CANHAZGPU_SOCKET` | `socket` | `/run/canhazgpu/control.sock` |
| `--db-path` | `CANHAZGPU_DB_PATH` | `db-path` | `/var/lib/canhazgpu/state.sqlite3` |
| `--group` | `CANHAZGPU_GROUP` | `group` | Owner-only socket |
| `--backend` | `CANHAZGPU_BACKEND` | `backend` | `sqlite` |
| `--launch-path` | `CANHAZGPU_LAUNCH_PATH` | `launch-path` | `${XDG_STATE_HOME:-~/.local/state}/canhazgpu/launch.json` |
| `--log-path` | `CANHAZGPU_LOG_PATH` | `log-path` | Service default |
| `--foreground` | `CANHAZGPU_FOREGROUND` | `foreground` | False |
| `--memory-threshold` | `CANHAZGPU_MEMORY_THRESHOLD` | `memory.threshold` | 1024 MiB |
| `--redis-host` | `CANHAZGPU_REDIS_HOST` | `redis.host` | `localhost` |
| `--redis-port` | `CANHAZGPU_REDIS_PORT` | `redis.port` | 6379 |
| `--redis-db` | `CANHAZGPU_REDIS_DB` | `redis.db` | 0 |
| `--remote-host` | `CANHAZGPU_REMOTE_HOSTS` | `remote_hosts` | Empty |

The file also accepts a `service` section for these settings. Legacy dotted environment names such as `CANHAZGPU_REDIS.HOST` work as aliases. Repeat `--remote-host` to supply a list, or use `--no-remote-hosts` to clear it. A caller's explicit Redis host, port, and database must agree with the selected Redis-backed allocator. An explicit memory threshold applies to that invocation.

## Command settings

Use the keys below under the named command in the file. For environment variables, join the command and key with an underscore, uppercase the result, replace hyphens with underscores, and prepend `CANHAZGPU_`. For example, `reserve.gpu-ids` uses `CANHAZGPU_RESERVE_GPU_IDS`. The legacy `CANHAZGPU_RESERVE.GPU-IDS` spelling works too. Use the corresponding long flag without the command prefix on the CLI.

| Command | Keys |
| --- | --- |
| `admin` | `gpus`, `provider`, `force` |
| `run` | `gpus`, `gpu-ids`, `timeout`, `note`, `user`, `nonblock`, `wait` |
| `reserve` | `gpus`, `gpu-ids`, `duration`, `note`, `user`, `nonblock`, `wait`, `force`, `short` |
| `release` | `gpu-ids` |
| `status` | `json`, `summary`, `no-color`, `remote`, `all` |
| `queue` | `json` |
| `report` | `days`, `json` |
| `web` | `host`, `port`, `demo` |

Boolean flags accept values such as `--json=false` and their paired switches such as `--no-json`. Use comma-separated IDs or repeat `--gpu-ids` to form a list. The file also accepts a sequence of integer IDs.

```bash
canhazgpu service start --socket /run/canhazgpu/control.sock --memory-threshold 512
canhazgpu --config ./pool.yaml reserve --gpu-ids 0,1 --duration 30m --short
```
