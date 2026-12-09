# Spec Delta

## MODIFIED Requirements

### Requirement: Commands accept the Go option surface

The CLI SHALL support `admin`, `run`, `reserve`, `release`, `status`, `queue`, `report`, and `web` with the reference option names, aliases, defaults, and argument forms, documenting service startup as a prerequisite. It SHALL reject conflicting or empty options (positional GPU with `--gpu`, `--nonblock` with `--wait`, or empty `--group`, `--client-group`, `--receipt-path`, or `XDG_STATE_HOME`).

#### Scenario: Select cards by count or by ID

- **WHEN** a user invokes `run` or `reserve` with `-g` or `--gpus`, or with comma-separated or repeated `-G` or `--gpu-ids`
- **THEN** the CLI builds the corresponding count or exact-ID request and preserves the reference rules for a count of one or a count matching the ID list
- **AND** it returns a usage error for duplicate, invalid, or conflicting device selections

#### Scenario: Reject conflicting or empty options

- **WHEN** a caller supplies both a positional GPU argument and `--gpu`, supplies both `--nonblock` and `--wait`, or passes `--group ""` or `--receipt-path ""`
- **THEN** the CLI exits with a usage error before contacting the service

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

### Requirement: Script output and exits are compatible

Machine-readable output SHALL retain the baseline field names, values, units, and empty-value conventions. Human-readable `status` output SHALL render `FENCED` GPUs explicitly as `FENCED` (distinct from `UNKNOWN` or `ERROR`). The CLI SHALL send progress and diagnostics to stderr in machine-readable modes, return a nonzero status for failures, and preserve the workload exit status for a successfully launched `run`.

#### Scenario: Display fenced GPUs explicitly in status output

- **WHEN** a GPU is fenced and a caller invokes `canhazgpu-py status`
- **THEN** the rendered table labels the GPU `FENCED` rather than `UNKNOWN`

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
