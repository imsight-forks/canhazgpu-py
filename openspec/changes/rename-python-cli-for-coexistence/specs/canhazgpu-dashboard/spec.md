# Spec Delta

## MODIFIED Requirements

### Requirement: The installed web command serves the dashboard

The base wheel SHALL support `canhazgpu-py web` with the reference `--host`, `--port`, and `--demo` options and default bind of `0.0.0.0:8080`. It SHALL serve the dashboard at `/` with its packaged assets on `/static/`.

#### Scenario: Browse a live pool

- **WHEN** an operator runs `canhazgpu-py web` with a healthy local service
- **THEN** the dashboard displays live GPU status, the reservation queue, and usage reports from the same pool used by the CLI

#### Scenario: Browse the demo

- **WHEN** a user runs `canhazgpu-py web --demo` without a local service, Redis, or GPU utilities
- **THEN** the dashboard and its API routes return simulated status, queue, and report data

### Requirement: Remote observers use existing SSH and CLI interfaces

Remote reads SHALL use system SSH and consume Go-compatible status and report JSON. On each remote host they SHALL select `canhazgpu-py` if available on the SSH session's PATH and select `canhazgpu` only when `canhazgpu-py` is absent. Failures from the selected command SHALL be reported for that host. Dashboard host selections SHALL use configured aliases. Local service failure SHALL preserve the reference remote-only view when remote hosts are configured.

#### Scenario: Read a remote Go or Python host

- **WHEN** a user selects a reachable remote host with a compatible Go or Python CLI
- **THEN** `status --remote`, `status --all`, and the applicable dashboard requests display data from that host
- **AND** an unreachable peer is reported independently of healthy peers

#### Scenario: Query a host with both distributions installed

- **WHEN** the remote SSH session resolves both `canhazgpu-py` and `canhazgpu`
- **THEN** status and report queries invoke `canhazgpu-py` for that host

#### Scenario: Query a host with only the original command name

- **WHEN** a remote host has `canhazgpu` from Go or an earlier Python release and `canhazgpu-py` is absent from the SSH session's PATH
- **THEN** status and report queries use `canhazgpu` and read its compatible JSON

#### Scenario: Report failure from the selected command

- **WHEN** the selected remote command exits with an error or returns invalid JSON
- **THEN** the CLI or dashboard reports a host-specific failure after a single command attempt

#### Scenario: Report an unavailable remote CLI

- **WHEN** the SSH session can resolve neither executable
- **THEN** the CLI or dashboard returns a diagnostic for that host naming both expected commands

#### Scenario: Use the dashboard with only remote hosts

- **WHEN** the dashboard starts with remote hosts configured while the local service is unavailable
- **THEN** the host list and aggregate view remain available for the remote hosts
- **AND** direct local status, queue, and report API requests return HTTP 503
