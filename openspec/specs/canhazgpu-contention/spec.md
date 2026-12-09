# canhazgpu-contention Specification

## Purpose

Observe external GPU contention during supervised workload runs without interrupting the running workload, record each run's quality as `good` or `degraded`, and execute policy-driven post-run anti-contention actions.

## Requirements

### Requirement: Observe mid-run foreign contention without interrupting the workload

During a supervised `canhazgpu-py run`, the supervisor SHALL periodically inspect host GPU telemetry for foreign compute PIDs (excluding the supervised workload's process tree) and unexpected external memory usage on the leased GPU(s). Observed contention SHALL NEVER interrupt or signal the running workload; instead, the run SHALL finish normally and record structured contention evidence with quality `"degraded"` (or `"good"` when no foreign contention occurred).

#### Scenario: External probe or job mid-run finishes as degraded without interruption

- **GIVEN** an agent executes a workload via `canhazgpu-py run` on leased GPU 2
- **WHEN** an unrelated host compute process runs on GPU 2 while the workload is executing
- **THEN** the supervisor sends no termination signal to the agent workload
- **AND** once the workload exits, the run receipt and usage history record `quality: "degraded"` along with sanitized contention timestamps and peak foreign usage

#### Scenario: Clean run records good quality

- **GIVEN** a workload executes via `canhazgpu-py run` with no foreign compute PIDs or unexpected memory on its leased GPU
- **WHEN** the workload exits
- **THEN** the run receipt and usage history record `quality: "good"` and zero contention events

### Requirement: Execute post-run anti-contention policies for degraded runs

`canhazgpu-py run` SHALL support four explicit post-run anti-contention policies (`--on-contention`): `ignore`, `wait_idle`, `wait_and_retry`, and `find_another_gpu`, bounded by `--max-retries` and `--wait`. Policies SHALL trigger only after a run exits with `quality: "degraded"` and SHALL report contention on the affected GPU(s) to the arbiter so contested cards enter `EXTERNAL_BUSY` cooldown.

#### Scenario: Ignore policy records degraded and exits immediately

- **GIVEN** a caller runs `canhazgpu-py run --on-contention ignore -- <cmd>`
- **WHEN** the command completes with `quality: "degraded"`
- **THEN** the supervisor records `"degraded"`, reports contention to the arbiter, and returns the workload's exit status immediately without waiting or retrying

#### Scenario: Wait-idle policy waits for clean idle capacity without rerunning

- **GIVEN** a caller runs `canhazgpu-py run --on-contention wait_idle --wait 60s -- <cmd>`
- **WHEN** the command completes with `quality: "degraded"`
- **THEN** the command is NOT re-executed
- **AND** `canhazgpu-py run` waits up to 60 seconds until the leased GPU or another eligible GPU in the pool is clean idle before returning the original exit status

#### Scenario: Wait-and-retry policy reruns after clean idle recovery

- **GIVEN** a caller runs `canhazgpu-py run --on-contention wait_and_retry --max-retries 2 --wait 60s -- <cmd>`
- **WHEN** attempt 1 finishes as `"degraded"` and clean idle capacity returns within the wait budget
- **THEN** `canhazgpu-py run` acquires a fresh clean lease and re-executes `<cmd>` up to the retry bound, emitting the final attempt's quality (`"good"` or `"degraded"`) and exit status

#### Scenario: Find-another-gpu policy migrates retry off the contested card

- **GIVEN** GPU 0 and GPU 1 are eligible, GPU 0 experiences external contention during attempt 1, and GPU 1 is clean idle
- **WHEN** a caller runs `canhazgpu-py run --on-contention find_another_gpu --max-retries 1 -- <cmd>`
- **THEN** after attempt 1 finishes as `"degraded"`, GPU 0 is reported as `EXTERNAL_BUSY`, a fresh lease is acquired on GPU 1, and attempt 2 runs on GPU 1
- **AND** the run receipt records both attempts and the final `"good"` quality on GPU 1

### Requirement: Emit machine-readable run quality receipts and history quality fields

`canhazgpu-py run` SHALL support `--receipt-path <path>` to write a JSON summary of attempts, assigned GPU UUIDs/indices, `quality` (`"good"` or `"degraded"`), contention evidence, post-run action taken, and final exit status. Usage history and `report --json` SHALL include `quality` for recorded runs.

#### Scenario: Write a structured receipt for a degraded-then-migrated run

- **GIVEN** a caller supplies `--receipt-path /tmp/run-receipt.json --on-contention find_another_gpu`
- **WHEN** attempt 1 finishes `"degraded"` on GPU 0 and attempt 2 finishes `"good"` on GPU 1
- **THEN** `/tmp/run-receipt.json` contains both attempt records, the final `quality: "good"`, `post_action: "find_another_gpu"`, and the workload's final exit code
