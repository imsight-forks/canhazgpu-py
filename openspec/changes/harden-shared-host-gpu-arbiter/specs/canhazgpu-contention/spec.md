# Spec Delta

## MODIFIED Requirements

### Requirement: Observe mid-run foreign contention without interrupting the workload

During `canhazgpu-py run`, the supervisor SHALL periodically inspect host GPU telemetry for foreign compute PIDs (excluding only verified host-namespace descendants of the workload) and unexpected memory usage. Observed contention SHALL NEVER interrupt the running workload; the run SHALL finish and record `"degraded"` or `"good"` quality. Client-socket responses SHALL redact foreign host PIDs and usernames.

#### Scenario: External probe or job mid-run finishes as degraded without interruption

- **GIVEN** an agent executes a workload via `canhazgpu-py run` on leased GPU 2
- **WHEN** an unrelated host compute process runs on GPU 2 while the workload is executing
- **THEN** the supervisor sends no termination signal to the agent workload
- **AND** once the workload exits, the run receipt and usage history record `quality: "degraded"` along with sanitized contention timestamps and peak foreign usage without exposing foreign host PIDs or usernames over the client socket

#### Scenario: Containerized workload does not collide with foreign host PIDs or self-trigger contention

- **GIVEN** an agent runs a supervised workload inside a PID-namespaced container whose child PIDs numerically match unrelated host PIDs and spawns short-lived CUDA helper subprocesses
- **WHEN** the supervisor polls contention during and at exit of the workload
- **THEN** unrelated foreign host processes with matching numeric PIDs are still detected as contention
- **AND** short-lived or reparented helper processes owned by the supervised workload do not falsely trigger `"degraded"` quality

#### Scenario: Clean run records good quality

- **GIVEN** a workload executes via `canhazgpu-py run` with no foreign compute PIDs or unexpected memory on its leased GPU
- **WHEN** the workload exits
- **THEN** the run receipt and usage history record `quality: "good"` and zero contention events

### Requirement: Execute post-run anti-contention policies for degraded runs

`canhazgpu-py run` SHALL support `--on-contention` policies `ignore`, `wait_idle`, `wait_and_retry`, and `find_another_gpu` bounded by `--max-retries` and `--wait`. Policies SHALL trigger only after `"degraded"` runs, reporting contention with transient unavailability retry. Exhausted `find_another_gpu` exclusions SHALL fail fast without queueing, and permanent service errors in `wait_for_idle` or exit reporting SHALL surface explicitly.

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

#### Scenario: Find-another-gpu fails fast when no alternate eligible GPUs remain

- **GIVEN** a 1-GPU eligible pool (or a pool where all eligible GPUs have already been excluded across retries)
- **WHEN** attempt 1 finishes as `"degraded"` under `--on-contention find_another_gpu --max-retries 2`
- **THEN** the arbiter rejects the empty-candidate retry claim immediately without enqueueing a head-of-line waiter
- **AND** the supervisor writes the degraded receipt and returns attempt 1's exit status without hanging
