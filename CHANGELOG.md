# Changelog

## 1.3.0 (2026-12-09)

### Breaking changes

- Rename the Python commands from `canhazgpu` and `chg` to `canhazgpu-py` and `chg-py`, with separate Bash completion for coexistence with the Go CLI.
- The Python CLI discovers `.canhazgpu-py` config files and reads settings from `CANHAZGPU_PY_*`. An existing config file can be selected by path with `--config` or `CANHAZGPU_PY_CONFIG`.

### Changed

- Remote status and report queries prefer `canhazgpu-py` on the SSH session's PATH. They use `canhazgpu` only if the Python command is absent.

### Upgrade

Stop the Python service before replacing its tool environment. For a `uv` installation, run `uv tool uninstall canhazgpu-py` followed by `uv tool install canhazgpu-py`, then update command invocations, completion, and environment variables to the Python names. Rename automatically discovered configuration files to `.canhazgpu-py.*`, or select the existing file with `--config` or `CANHAZGPU_PY_CONFIG`. Restart with the same service account and launch record to retain the pool, SQLite reservations, and usage history. See the [upgrade instructions](README.md#upgrade-from-python-120-or-earlier).

## 1.2.0 (2026-12-09)

### Added

- Manage the host GPU pool with `canhazgpu pool create`, `start`, `stop`, `delete`, `set`, and `status`. Stopping the pool drains existing reservations while the service stays available.
- Hold a configurable VRAM marker on each active NVIDIA pool member. Resize it live with `canhazgpu pool set --signal-vram 512MiB`. The service preserves client allocations and restores the pool's markers on restart.
- Inspect desired and actual marker sizes, device readiness, and allocation errors in `pool status --json` and the local dashboard.

### Upgrade

Existing pools retain their configuration and reservation history and start with markers disabled. The fake provider simulates markers for testing. AMD pools continue to support GPU reservations with markers disabled.

## 1.1.3 (2026-12-08)

First Python release, using the same version number as [upstream canhazgpu v1.1.3](https://github.com/russellb/canhazgpu/releases/tag/v1.1.3).

### Added

- The `canhazgpu` and `chg` commands for GPU-scoped workloads, timed holds, queue inspection, and usage reports.
- A bundled Linux host service with persistent SQLite state, configurable Unix socket access, and NVIDIA, AMD, and simulated GPU providers.
- A web dashboard with local status, SSH-based monitoring of other hosts, and a simulated demo.
- Optional Redis support for reusing a Go deployment's GPU pool and usage history. Drain active and waiting requests before handing the pool over to the Python service.
