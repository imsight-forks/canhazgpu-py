# Changelog

## 1.1.3 (2026-12-08)

First Python release, using the same version number as [upstream canhazgpu v1.1.3](https://github.com/russellb/canhazgpu/releases/tag/v1.1.3).

### Added

- The `canhazgpu` and `chg` commands for GPU-scoped workloads, timed holds, queue inspection, and usage reports.
- A bundled Linux host service with persistent SQLite state, configurable Unix socket access, and NVIDIA, AMD, and simulated GPU providers.
- A web dashboard with local status, SSH-based monitoring of other hosts, and a simulated demo.
- Optional Redis support for reusing a Go deployment's GPU pool and usage history. Drain active and waiting requests before handing the pool over to the Python service.
