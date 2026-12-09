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

`pool create` saves a stopped definition. `pool start` opens admission as members become ready. Check `pool status` for the desired state, current phase, revision, requested bytes, and each member's actual bytes, readiness, observation time, and errors. An `active` pool has finished applying its current policy to all members. A `degraded` pool shows errors for members that failed to apply the current policy.

## Client commands

With the pool running, inspect availability and request GPUs.

```bash
canhazgpu-py status --json
canhazgpu-py reserve --gpu-ids 1,3 --duration 30m --short
canhazgpu-py queue
canhazgpu-py report --days 7
canhazgpu-py release --gpu-ids 1,3
canhazgpu-py run --gpus 1 --timeout 1h -- /bin/sh -c 'printenv CUDA_VISIBLE_DEVICES'
```

`run` and `reserve` wait for capacity by default. `--nonblock` returns immediately when the request cannot be filled. `--wait 30s` bounds waiting and `--timeout` bounds workload execution. Duration values support `s`, `m`, `h`, and `d`. Hours and days also support fractional forms such as `0.5h`. For `reserve --short`, stdout contains only the sorted comma-separated GPU IDs and queue messages go to stderr.

`run` preserves the original argument vector, working directory, terminal, and exit status. It sets `CUDA_VISIBLE_DEVICES` to the granted indices. Its same-user supervisor holds the grant through completion. On timeout the supervisor sends SIGINT to the verified workload PID, then SIGKILL after 30 seconds if that workload is still running. A controlled service stop cancels pending waits and preserves running and manual grants. Supervisors can report exit after a restart, and the service reconciles ownership before returning a GPU to the pool.

`release` without IDs releases the caller's manual holds. `release --gpu-ids` can also end accounting for a selected run. A live run still withholds its GPU until the service verifies availability. `admin --force` resets a settled pool and preserves usage history. Its admin authorization is based on the caller's Linux account, and `--user` supplies a display label.

## Resize, stop, and delete a pool

```bash
canhazgpu-py pool set --signal-vram 1GiB
canhazgpu-py pool status
```

`pool set` updates the requested signal independently of client reservation ownership. A nonzero size requests a VRAM allocation held by the service on every ready GPU. Workload memory remains independently owned, including client-managed CUDA allocations such as KernelBot. A size of `0` releases the service-owned signals while leaving a running pool available. The fake provider simulates signals for testing. For a native AMD pool, leave signaling disabled.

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
