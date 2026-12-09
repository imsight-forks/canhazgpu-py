# canhazgpu-py

Reserve GPUs on a shared Linux host, run commands with the granted devices, and inspect availability and usage from the terminal or a web dashboard. The Python package provides `canhazgpu-py` and `chg-py`. You can install it alongside the Go distribution, which provides `canhazgpu` and `chg`.

## Install and start a pool

Install from PyPI on Linux with Python 3.12 or newer. For an NVIDIA pool, the host needs working drivers and `nvidia-smi` on PATH. AMD hosts use `amd-smi` with `--provider amd`. For a CPU-only trial, use `--provider fake`.

```bash
uv tool install canhazgpu-py
canhazgpu-py --version
```

Start the bundled service under the operator's account. This example defines a two-GPU pool in a writable directory and requests a 512 MiB VRAM signal on each GPU. Use `--provider fake` to simulate two GPUs and their signals on a CPU-only host.

```bash
state_dir="${XDG_STATE_HOME:-$HOME/.local/state}/canhazgpu"
install -d -m 700 "$state_dir"
canhazgpu-py service start \
  --socket "$state_dir/control.sock" \
  --db-path "$state_dir/state.sqlite3"
canhazgpu-py pool create --gpus 2 --provider nvidia --signal-vram 512MiB
canhazgpu-py pool start
canhazgpu-py pool status --json
```

Creation saves a stopped pool. Starting it requests activation, and `pool status` shows each device's readiness and actual signal bytes. Wait for `active` to confirm all members are ready. Omit `--signal-vram` at creation to start with signals disabled. The service owns the signal allocations independently of client workloads.

Use `pool set --signal-vram 1GiB` to change the signal size or `pool set --signal-vram 0` to disable it. Use `pool stop` to close admission and drain existing reservations. Once `pool status` reports `stopped`, `pool delete` removes the definition and preserves usage history.

The service uses SQLite by default and saves its startup settings. The same account can run client commands without repeating the socket flag. Use `canhazgpu-py service status`, `canhazgpu-py service restart`, and `canhazgpu-py service stop` to manage the daemon separately from the pool. Pool configuration, reservations, and usage history persist across restarts. A running pool's service-owned signals are reestablished after a restart.

## Run workloads and reserve GPUs

Run your workload with a GPU granted by the service. `run` sets `CUDA_VISIBLE_DEVICES`, keeps the reservation until the command exits, and returns the command's exit status. The example waits up to 30 seconds for a GPU and limits the workload to one hour.

```bash
canhazgpu-py run --gpus 1 --wait 30s --timeout 1h -- python train.py
```

Use `reserve` for a timed hold while you run commands independently. Set `CUDA_VISIBLE_DEVICES` when launching a workload against a manual hold.

```bash
canhazgpu-py reserve --gpu-ids 0 --duration 30m
canhazgpu-py release --gpu-ids 0
canhazgpu-py queue
canhazgpu-py report --days 7
```

Both `run` and `reserve` accept `--gpus N` or `--gpu-ids 0,1` and wait for capacity by default. Pass `--nonblock` to fail immediately when the requested GPUs are busy. Use `canhazgpu-py --help` or a subcommand's `--help` for the full options. [Command reference](https://github.com/imsight-forks/canhazgpu-py/blob/main/docs/commands.md)

## View the dashboard

Run the dashboard in another terminal, then open <http://127.0.0.1:8080>. Add `--demo` to see simulated data without starting a pool.

```bash
canhazgpu-py web --host 127.0.0.1 --port 8080
```

To view a remote peer, run `canhazgpu-py status --remote gpu-host`. Add `--remote-host gpu-host` to the `web` command to include that peer in the dashboard. Each peer uses `canhazgpu-py` if available on its noninteractive SSH PATH, or `canhazgpu` if the Python command is absent. [Dashboard and remote monitoring](https://github.com/imsight-forks/canhazgpu-py/blob/main/docs/dashboard.md)

## Share a pool

For a team, have a designated operator start the service with `--socket` pointing to a shared path and `--group` set to the team’s Linux group. The service account needs write access to the socket directory and the database directory. Group members need permission to traverse the socket directory. Each caller can select the pool with `--socket` or set `CANHAZGPU_PY_SOCKET` to its path.

Flags take precedence over `CANHAZGPU_PY_*` environment variables, then optional YAML, TOML, or JSON configuration, then built-in defaults. Select a file with `--config PATH` or `CANHAZGPU_PY_CONFIG`, or use a `.canhazgpu-py` config file for automatic discovery. [Service setup](https://github.com/imsight-forks/canhazgpu-py/blob/main/docs/service.md) · [Configuration reference](https://github.com/imsight-forks/canhazgpu-py/blob/main/docs/configuration.md)

To migrate a Go deployment that already uses Redis, install with `uv tool install 'canhazgpu-py[redis]'`. Drain Go workloads and waiters, then stop Go clients and observers for the pool. Start the Python service with `--backend redis --redis-host HOST --redis-port PORT --redis-db DB` and your socket settings. Verify the existing pool with `canhazgpu-py status` and `canhazgpu-py report` before resuming workloads. [Redis cutover and rollback](https://github.com/imsight-forks/canhazgpu-py/blob/main/docs/redis-compatibility.md)

## Upgrade from Python 1.2.0 or earlier

If this tool installation runs the Python service, stop it with its current Python command before replacing the tool environment. For an installation managed by `uv`, uninstall and reinstall to retire the original Python wrappers.

```bash
uv tool uninstall canhazgpu-py
uv tool install canhazgpu-py
```

If the pool uses Redis, reinstall with `uv tool install 'canhazgpu-py[redis]'`. Open a fresh shell and check `type -a canhazgpu-py chg-py`. If Go is installed too, check that `type -a canhazgpu chg` points to the Go install. If the old Python install had overwritten a Go entry point in the same directory, restore it through the Go installer.

Update Python command invocations, shell completion, and configuration lookup in fleet and service scripts. Under the original service account, restart with `canhazgpu-py service restart` and select the same launch record used before the upgrade. [Configuration guide](https://github.com/imsight-forks/canhazgpu-py/blob/main/docs/configuration.md)

## Build from source

The locked Pixi environment uses Python 3.14 on x86-64 and ARM64 Linux.

```bash
git clone https://github.com/imsight-forks/canhazgpu-py.git
cd canhazgpu-py
pixi install --locked
pixi run --locked canhazgpu-py --version
pixi run --locked test
pixi run --locked build
```

The build writes a source distribution and a wheel to `dist/`. A published GitHub Release with a `python-v<version>` tag builds from the tagged commit and uploads both files to PyPI. The tag version must match `pyproject.toml`. The PyPI Trusted Publisher uses the `publish.yml` workflow in this repository and the `pypi` GitHub environment. [Changelog](https://github.com/imsight-forks/canhazgpu-py/blob/main/CHANGELOG.md)

## Origin

The Python port builds on the design of Russell Bryant's canhazgpu and uses the Apache 2.0 license. The Go implementation is available on `org/main`. [Upstream project](https://github.com/russellb/canhazgpu) · [Go implementation](https://github.com/imsight-forks/canhazgpu-py/tree/org/main) · [License](https://github.com/imsight-forks/canhazgpu-py/blob/main/LICENSE)
