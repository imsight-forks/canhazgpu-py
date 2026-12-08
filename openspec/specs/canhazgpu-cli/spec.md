# canhazgpu-cli Specification

## Purpose

Provide a Python CLI that existing canhazgpu users, scripts, and shell tooling can invoke with the established command surface on a shared GPU host.

## Requirements

### Requirement: The wheel exposes both executable names

The base `canhazgpu-py` wheel SHALL provide `canhazgpu` and `chg` on supported Linux systems with Python 3.12 or newer. Both names SHALL expose the same commands and accept help and version requests without a running host service.

#### Scenario: Inspect a clean installation

- **WHEN** a user installs the base wheel into an isolated tool environment and invokes either executable with `--version` or requests command help
- **THEN** the executable reports the installed version or requested help and exits successfully without connecting to a service

#### Scenario: Complete a workload command

- **WHEN** the user enables the packaged Bash completion for either executable and completes arguments following `run --`
- **THEN** completion uses the workload command and its arguments as the completion context

### Requirement: Commands accept the Go option surface

The CLI SHALL support `admin`, `run`, `reserve`, `release`, `status`, `queue`, `report`, and `web` with the option names, short aliases, defaults, and accepted argument forms of the pinned Go reference. Document the bundled service startup as a prerequisite for local pool operations.

#### Scenario: Select cards by count or by ID

- **WHEN** a user invokes `run` or `reserve` with `-g` or `--gpus`, or with comma-separated or repeated `-G` or `--gpu-ids`
- **THEN** the CLI builds the corresponding count or exact-ID request and preserves the reference rules for a count of one or a count matching the ID list
- **AND** it returns a usage error for duplicate, invalid, or conflicting device selections

#### Scenario: Use the reference reservation defaults and controls

- **WHEN** a user invokes `reserve` without a selection or duration
- **THEN** it requests one GPU for 30 minutes
- **AND** the CLI supports `--duration`, `--force`, `--short`, `--note`, and `--user` on the same commands as the reference, including their short aliases

#### Scenario: Set wait and execution budgets

- **WHEN** a user supplies `--nonblock`, `--wait`, or the `run` option `--timeout`
- **THEN** the CLI applies the matching immediate, queued, or execution behavior with the reference duration forms, including integer seconds, minutes, hours, and days and fractional hours and days

#### Scenario: Inspect and release resources with existing options

- **WHEN** the caller uses `release --gpu-ids`, `status --json`, `status --summary`, `status --no-color`, `status --remote`, `status --all`, `queue --json`, or `report --json --days`
- **THEN** the CLI accepts the same options and short aliases and returns the corresponding reference data or release result
- **AND** `report` defaults to 30 days

### Requirement: Every configurable setting has an explicit option

The CLI SHALL allow setup and operation with options and defaults alone. For each setting with multiple sources, it SHALL resolve explicit CLI options first, `CANHAZGPU_*` environment variables second, the selected or discovered file third, and built-in defaults fourth.

#### Scenario: Configure a fresh pool with options alone

- **WHEN** an operator starts the service with explicit socket, state path, and pool policy options and initializes it using `admin --gpus` and `--provider` in an environment with no config file
- **THEN** the CLI starts and configures the selected pool with those values
- **AND** subsequent commands can select the same socket with a CLI option

#### Scenario: Override individual file values

- **WHEN** a YAML, JSON, or TOML config conflicts with an environment setting or an explicit option
- **THEN** the CLI applies the highest-priority value, including explicit zero, false, or a value equal to its built-in default
- **AND** a CLI-supplied list replaces the file list and can explicitly clear it

#### Scenario: Load an existing config and use inherited options

- **WHEN** an invocation uses `--config` or an existing `.canhazgpu` config and sets a global option before or after the subcommand
- **THEN** the CLI accepts both option positions and resolves the same effective configuration before the workload separator
- **AND** a supplied config path takes precedence over home-directory and working-directory discovery in that order

### Requirement: Run accepts an opaque workload argument vector

The CLI SHALL require the literal `--` delimiter for workload invocation and forward every subsequent argument to the workload in order. Tool argument parsing SHALL finish before the delimiter.

#### Scenario: Pass workload flags unchanged

- **WHEN** a user invokes `canhazgpu run --gpus 1 -- program --help --redis-port 9000`
- **THEN** the GPU request uses the first `--gpus` option and the workload receives `--help`, `--redis-port`, and `9000` in order

#### Scenario: Omit the workload delimiter

- **WHEN** a user requests a workload without `--` or supplies an empty workload after `--`
- **THEN** the CLI reports a usage error before admission

### Requirement: Script output and exits are compatible

Machine-readable output SHALL retain the baseline field names, values, units, and empty-value conventions. The CLI SHALL send progress and diagnostics to stderr in machine-readable modes, return a nonzero status for failures, and preserve the workload exit status for a successfully launched `run`.

#### Scenario: Parse a waited short reservation

- **WHEN** a queued `reserve --short` request succeeds for GPU IDs 3 and 1
- **THEN** stdout is exactly `1,3`, including when the request waited
- **AND** any queue progress is written to stderr

#### Scenario: Distinguish CLI status modes

- **WHEN** the caller requests single-host `status --json`
- **THEN** it receives the reference array format with `gpu_id`, formatted `duration`, and uppercase `type` when present
- **AND** `status --all --json` yields the reference host-keyed object with Go status fields such as `GPUID`, integer `Duration` in nanoseconds, and an `error` object for failed hosts

#### Scenario: Decode queue and report JSON

- **WHEN** a user invokes `queue --json` or `report --json`
- **THEN** queue output contains the raw entry records and counts and report output contains the dates, GPU hours, reservation totals, and per-user figures
- **AND** the payload follows the pinned command's field units and null or omitted field conventions

#### Scenario: Observe failures from scripts

- **WHEN** command validation or service communication fails before a workload starts
- **THEN** the CLI returns exit status 1 with a diagnostic on stderr
- **AND** once the workload is running its exit status and signal behavior are visible to the calling shell
