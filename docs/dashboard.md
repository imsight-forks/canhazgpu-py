# Dashboard and remote monitoring

Run `canhazgpu-py web` to view the local pool. The default listen address is `0.0.0.0:8080`. Set `--host` or `--port` to choose another address, or use `--demo` for simulated GPUs, pool signals, reservations, and queue data.

Use `canhazgpu-py status --remote HOST` to read a peer and `canhazgpu-py status --all --remote-host HOST` to include a peer in the aggregate view. Repeat `--remote-host` for additional peers, or supply the `remote_hosts` list in configuration. The same aliases appear in the dashboard when passed to `web`.

Status and report queries use SSH with the configured local identity. Each query selects `canhazgpu-py` on the noninteractive SSH PATH, or `canhazgpu` if the Python command is absent. Use `ssh HOST 'command -v canhazgpu-py || command -v canhazgpu'` to check which command the SSH session can find. Errors from the selected command appear for that peer. The dashboard opens in remote-only mode when the local service is unreachable and remote hosts are configured.

## Local pool view

With remote hosts configured, select `localhost` to see its Local Pool panel. The panel shows the desired lifecycle state, current phase, policy revision, and requested signal size per GPU. Each device row shows the actual signal allocation, readiness, observation time, and any allocation error. A device that failed to grow can show a smaller actual allocation while other devices are ready. Unknown observations appear separately from confirmed zero allocations. When the pool is draining, the panel shows how many reservations must settle.

An absent pool appears as unconfigured. A stopped pool shows its configured policy and zero service-owned signal bytes once cleanup finishes. The panel is read-only. Use the [pool CLI commands](commands.md) to change a local pool. In demo mode the panel and its API data are marked as simulated.

## HTTP endpoints

| GET route | Response |
| --- | --- |
| `/` | Dashboard HTML with stylesheet and script assets under `/static/`. |
| `/api/status` | Local GPUs as an array with `gpu_id`, status, and optional reservation, ownership, model, and validation fields. |
| `/api/pool` | The local `pool status --json` snapshot with `phase`, `desired_state`, `revision`, `requested_signal_bytes`, `gpus`, `provider`, `draining_reservations`, and `devices`. Demo snapshots include `simulated: true`. A non-local `host` parameter returns HTTP 400. |
| `/api/hosts` | Available host names and their `is_local` indicators. |
| `/api/hosts/status` | An array of host results with summaries and optional device arrays. Pass `?host=HOST` for one host's detail object. A host-specific failure appears as an `error` field. |
| `/api/report` | GPU hours, date range, counts, and breakdown by user. Pass `?days=N` to select a positive day count or `?host=HOST` to read a configured peer. The default period is 30 days. |
| `/api/queue` | Local queue counts and entries with allocated counts, formatted wait time, and wait time in seconds. |

Direct requests for local pool, status, report, or queue data return HTTP 503 while the local service is unavailable. A reachable service with no pool returns HTTP 200 from `/api/pool` with `phase: absent`. Pool device rows use `gpu_id`, `uuid`, `actual_signal_bytes`, `ready`, `observed_at`, and `error`. Unknown actual bytes and observation times use JSON `null`. The detail and aggregate host views preserve per-host errors.

The HTTP GPU format uses lowercase `reservation_type` and reports `duration` in nanoseconds. The single-host CLI JSON uses uppercase `type` and a formatted elapsed duration. Aggregate CLI JSON retains Go-style fields such as `GPUID` and integer `Duration`. An empty HTTP queue has an empty `entries` array. The corresponding raw CLI queue follows the Go null convention.

The bundled dashboard markup, stylesheet, and script derive from Russell Bryant's canhazgpu under Apache-2.0. [Pinned upstream dashboard](https://github.com/imsight-forks/canhazgpu-py/blob/38ec623526ee4269847c55837ec5aa097c4e0270/internal/cli/web.go)
