# Local GPU commands

Start the bundled service once on the host as the pool operator. Use the same socket on clients and service commands. For a flag-only setup owned by your Linux account, create an operator-owned directory and run these commands. Replace `fake` and the count with your host's provider and GPU count for a native pool.

```bash
canhazgpu_state="${XDG_STATE_HOME:-$HOME/.local/state}/canhazgpu"
install -d -m 700 "$canhazgpu_state"
canhazgpu-py service start --socket "$canhazgpu_state/control.sock" --db-path "$canhazgpu_state/state.sqlite3"
canhazgpu-py pool create --gpus 4 --provider fake --signal-vram 512MiB
canhazgpu-py pool start
canhazgpu-py pool status --json
```

The operator's default launch record supplies the socket when subsequent commands omit it. Other Linux accounts use `--socket`, `CANHAZGPU_PY_SOCKET`, or their config file to select the shared socket. The operator can configure an allowed socket group with `--group`. The same commands also work through `chg-py`.

## Dual-socket role boundaries

To separate privileged operators and evaluators from unprivileged agent fleets, start the service with both an operator-only admin socket (`--socket`, kept `0600`) and a client socket (`--client-socket`, granted `--client-group` or `--group` `0660` permissions when configured). Mount only the client socket into agent containers.

```bash
canhazgpu-py service start \
  --socket "$canhazgpu_state/admin.sock" \
  --client-socket "$canhazgpu_state/client.sock" \
  --client-group gpu-agents \
  --db-path "$canhazgpu_state/state.sqlite3"
```

Callers connected over `--client-socket` are capped to `agent` and `low` roles (maximum priority `50`) and are rejected if they request `role=judge`, attempt to release or manage a `judge` lease, mutate pool configuration or pins, invoke `fence` or `unfence`, or stop the service. The same restrictions apply to non-operator accounts using a single socket shared through `--group`. Client contention reports require an active owned agent or low-priority lease, and client responses omit host process identifiers, names, and users.

## Flexible membership, standby signals, pins, and fencing

`pool create` saves a stopped definition and supports both legacy `--gpus N` and UUID-first membership controls (`--eligible-gpus`/`--eligible`, `--excluded-gpus`/`--excluded`, `--max-gpus`, and `--standby-gpus`). Use `pool set` to adjust any subset of these settings or `--signal-vram` later.

```bash
canhazgpu-py pool create --provider nvidia --eligible-gpus all --excluded-gpus 7 --max-gpus 5 --standby-gpus 2 --signal-vram 512MiB
canhazgpu-py pool pin 5 --role judge
canhazgpu-py pool pin 1 --owner agent-t01
canhazgpu-py pool start
canhazgpu-py pool status --json
```

Use `pool pin <gpu> [--role judge|agent|low] [--owner <label>]` (or `--gpu <uuid-or-id>`) to statically bind a physical GPU UUID or host index to a role or label while leaving unpinned eligible GPUs dynamically shared. Use `pool unpin <gpu>` to return a pinned GPU to the floating pool.

`pool start` opens admission as members become ready. Check `pool status` for the desired state, current phase, revision, requested bytes, membership policy, pins, and each member's operational state (`IDLE`, `STANDBY`, `LEASED`, `EXTERNAL_BUSY`, or `FENCED`), actual bytes, readiness, observation time, and errors. An `active` pool has finished applying its current policy. A `degraded` pool shows errors for members that failed to apply the current policy.

Operators and watchdogs can quarantine an uncertain card over the admin socket with `fence`. Each owner holds an independent fence, and `unfence` clears only the selected owner's fence. Both commands default to the `operator` owner. The GPU remains withheld from grants and standby signaling until its last fence is cleared. `status --json` includes the remaining `fence_owners`.

```bash
canhazgpu-py fence 3 --reason "unclean CUDA teardown"
canhazgpu-py unfence 3
canhazgpu-py fence 3 --owner watchdog --reason "unresolved maintenance"
canhazgpu-py unfence 3 --owner watchdog
```

## Client commands

With the pool running, inspect availability and request GPUs.

```bash
canhazgpu-py status --json
canhazgpu-py reserve --gpu-ids 1,3 --duration 30m --short
canhazgpu-py reserve --gpus 1 --role judge --clean-vram --idle-profile strict --duration 15m
canhazgpu-py queue
canhazgpu-py report --days 7 --json
canhazgpu-py release --gpu-ids 1,3
canhazgpu-py run --gpus 1 --timeout 1h -- /bin/sh -c 'printenv CUDA_VISIBLE_DEVICES'
```

`run` and `reserve` wait for capacity by default and order queued requests by descending `--priority` (defaulting to `judge=100`, `agent=50`, `low=10`) then enqueue time without preempting running leases. `--nonblock` returns immediately when the request cannot be filled. `--wait 30s` bounds waiting and `--timeout` bounds workload execution. Duration values support `s`, `m`, `h`, and `d`. Hours and days also support fractional forms such as `0.5h`. Pass `--idle-profile strict` to require zero compute PIDs, `0%` GPU utilization, and at most `4 MiB` net memory before granting, and `--clean-vram` to pause any standby VRAM signal and verify `<= 4 MiB` net memory before returning the grant. For `reserve --short`, stdout contains only the sorted comma-separated GPU IDs and queue messages go to stderr.

## Supervised contention observation and post-run policies

`run` preserves the original argument vector, working directory, terminal, and exit status. It sets `CUDA_VISIBLE_DEVICES` to the granted indices and supervises the child process until completion. On `--timeout`, the supervisor sends SIGINT to the workload and escalates to SIGKILL after 30 seconds if it is still running. A controlled service stop cancels pending waits and preserves running and manual grants. Supervisors retry exit reporting across a service restart, and the service reconciles ownership before returning a GPU to the pool.

During a supervised `run`, the supervisor periodically inspects telemetry on the leased GPU(s) for foreign compute PIDs outside the workload's process tree and unexpected external memory usage. Observed contention never interrupts or signals the running workload; instead, the workload finishes normally, records `quality: "degraded"` (or `"good"` when clean) with sanitized contention evidence in usage history and any `--receipt-path` JSON file, reports contested GPUs to the arbiter as `EXTERNAL_BUSY`, and executes the configured `--on-contention` policy:

- `ignore` (default): record `"degraded"`, report contention to the arbiter, and return the workload exit status immediately without waiting or retrying.
- `wait_idle`: do not re-execute the command; wait up to `--wait` until the contested GPU or another eligible GPU in the pool is clean idle, then return the original exit status.
- `wait_and_retry`: wait up to `--wait` until clean idle capacity returns, acquire a fresh clean lease, and re-execute the command up to `--max-retries` retries.
- `find_another_gpu`: exclude the contested GPU UUID(s) on the next claim to migrate onto another clean idle eligible GPU and re-execute up to `--max-retries` retries.

```bash
canhazgpu-py run --gpus 1 --on-contention find_another_gpu --max-retries 1 --wait 60s --receipt-path /tmp/run-receipt.json -- python bench.py
```

`report --json` includes per-run `quality` (`"good"` or `"degraded"`) and sanitized contention counters in recorded `history` alongside aggregate `good_runs` and `degraded_runs` counts.

`release` without IDs releases the caller's manual holds. `release --gpu-ids` can also end accounting for a selected run. A live run still withholds its GPU until the service verifies availability. `admin --force` resets a settled pool and preserves usage history. Its admin authorization is based on the caller's Linux account, and `--user` supplies a display label.

## Resize, stop, and delete a pool

```bash
canhazgpu-py pool set --signal-vram 1GiB --standby-gpus 2
canhazgpu-py pool status
```

`pool set` updates pool policy independently of client reservation ownership. A nonzero `--signal-vram` size requests a VRAM allocation held by the service on standby GPUs (up to `--standby-gpus`, or all eligible GPUs when `--standby-gpus` is unset). When an external process occupies a standby GPU, the service yields its VRAM signal on that card, marks it `EXTERNAL_BUSY`, and promotes another idle eligible GPU into `STANDBY` if available. Workload memory remains independently owned, including client-managed CUDA allocations such as KernelBot. A size of `0` releases service-owned signals while leaving a running pool available. The fake provider simulates signals for testing. For a native AMD pool, leave signaling disabled.

```bash
canhazgpu-py pool stop
canhazgpu-py pool status
```

A stop closes admission, cancels waiting requests, and gives live jobs and manual holds time to finish. The service releases its signals when draining finishes. After `pool status` reports `stopped`, remove the pool definition and then stop the daemon if you are finished with it.

```bash
canhazgpu-py pool delete
canhazgpu-py service stop
```

`pool delete` preserves usage history. A service restart preserves pool intent and restores service-owned signals, with a gap while the daemon restarts and reallocates. Use `pool stop` when you want the pool to stay stopped after the service restarts.

## Bash completion

Enable Bash completion for both `canhazgpu-py` and `chg-py` with the packaged script. You can source it alongside the Go completion script in either order. Completion after `run --` uses the workload command's own completion handler when available.

```bash
source <(canhazgpu-py completion bash)
```

See the settings and precedence for this command surface. [Configuration](configuration.md)
