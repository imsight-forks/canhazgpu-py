# Local GPU commands

Start the bundled service once on the host as the pool operator. Use the same socket on clients and service commands. For a flag-only setup owned by your Linux account, create an operator-owned directory and run these commands. Replace `fake` and the count with your host's provider and GPU count for a native pool.

```bash
canhazgpu_state="${XDG_STATE_HOME:-$HOME/.local/state}/canhazgpu"
install -d -m 700 "$canhazgpu_state"
canhazgpu service start --socket "$canhazgpu_state/control.sock" --db-path "$canhazgpu_state/state.sqlite3"
canhazgpu admin --gpus 4 --provider fake
canhazgpu status --json
canhazgpu reserve --gpu-ids 1,3 --duration 30m --short
canhazgpu queue
canhazgpu report --days 7
canhazgpu release --gpu-ids 1,3
canhazgpu run --gpus 1 --timeout 1h -- python train.py
```

The operator's default launch record supplies the socket when subsequent commands omit it. Other Linux accounts use `--socket`, `CANHAZGPU_SOCKET`, or their config file to select the shared socket. The operator can configure an allowed socket group with `--group`.

`run` and `reserve` wait for capacity by default. `--nonblock` returns immediately when the request cannot be filled. `--wait 30s` bounds waiting and `--timeout` bounds workload execution. Duration values support `s`, `m`, `h`, and `d`. Hours and days also support fractional forms such as `0.5h`. For `reserve --short`, stdout contains only the sorted comma-separated GPU IDs and queue messages go to stderr.

`run` preserves the original argument vector, working directory, terminal, and exit status. It sets `CUDA_VISIBLE_DEVICES` to the granted indices. Its same-user supervisor holds the grant through completion. On timeout the supervisor sends SIGINT to the verified workload PID, then SIGKILL after 30 seconds if that workload is still running. A controlled service stop cancels pending waits and preserves running and manual grants. Supervisors can report exit after a restart, and the service reconciles ownership before returning a GPU to the pool.

`release` without IDs releases the caller's manual holds. `release --gpu-ids` can also end accounting for a selected run. A live run still withholds its GPU until the service verifies availability. `admin --force` resets a settled pool and preserves usage history. Its admin authorization is based on the caller's Linux account, and `--user` supplies a display label.

Enable Bash completion for both `canhazgpu` and `chg` with the packaged script. Completion after `run --` uses the workload command's own completion handler when available.

```bash
source <(canhazgpu completion bash)
```

See the settings and precedence for this command surface. [Configuration](configuration.md)
