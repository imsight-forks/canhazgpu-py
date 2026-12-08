# canhazgpu-py

A Python CLI and host service for cooperative GPU reservations on shared development hosts. Keep a card for a fixed duration, run an interactive job with selected GPUs, or inspect the pool from the terminal or dashboard.

The package targets PyPI and requires Python 3.12 or newer. The development environment uses Pixi with Python 3.14 on x86-64 and ARM64 Linux.

## Install and start

Install the published distribution with `uv tool install canhazgpu-py`. It provides both `canhazgpu` and `chg`, along with the host service and dashboard.

```bash
canhazgpu service start
canhazgpu admin --gpus 8 --provider nvidia
canhazgpu status
canhazgpu run --gpus 1 -- python my_workload.py
```

Use the host's device count and provision the state and socket directories for the service account. The service uses SQLite by default. Operators can set up a pool entirely with command options. Existing Go deployments can start the service against their Redis database after draining running and queued jobs. [Service setup](docs/service.md) · [Configuration](docs/configuration.md) · [Redis cutover](docs/redis-compatibility.md)

Use `canhazgpu queue` to inspect waiters, `canhazgpu report` for usage, and `canhazgpu web` for the dashboard. [Reservation behavior](docs/reservations.md) · [Dashboard and remote monitoring](docs/dashboard.md)

## Develop and build

```bash
pixi install --locked
pixi run canhazgpu --help
pixi run canhazgpu --version
pixi run test
pixi run build
```

The build writes a source distribution and a wheel to `dist/`.

## Origin

The project builds on the design of Russell Bryant's canhazgpu and uses the Apache 2.0 license. The Go implementation is preserved on `org/main`. [Upstream project](https://github.com/russellb/canhazgpu) · [Go implementation](https://github.com/imsight-forks/canhazgpu-py/tree/org/main) · [License](LICENSE)
