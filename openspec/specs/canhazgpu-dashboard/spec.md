# canhazgpu-dashboard Specification

## Purpose

Keep the established dashboard, HTTP response contracts, and SSH monitoring workflows usable with the Python distribution and its host-local service.

## Requirements

### Requirement: The installed web command serves the dashboard

The base wheel SHALL support `canhazgpu web` with the reference `--host`, `--port`, and `--demo` options and default bind of `0.0.0.0:8080`. It SHALL serve the dashboard at `/` with its packaged assets on `/static/`.

#### Scenario: Browse a live pool

- **WHEN** an operator runs `web` with a healthy local service
- **THEN** the dashboard displays live GPU status, the reservation queue, and usage reports from the same pool used by the CLI

#### Scenario: Browse the demo

- **WHEN** a user runs `web --demo` without a local service, Redis, or GPU utilities
- **THEN** the dashboard and its API routes return simulated status, queue, and report data

### Requirement: HTTP observers receive the reference payloads

The dashboard SHALL serve the reference representations and status codes for GET requests to `/api/status`, `/api/hosts`, `/api/hosts/status`, `/api/report`, and `/api/queue`. Responders SHALL preserve field names, units, status values, and null or omitted field conventions for the corresponding HTTP route.

#### Scenario: Fetch GPU status and queue projections

- **WHEN** a caller requests `/api/status` and `/api/queue`
- **THEN** GPU records include `gpu_id` and the applicable lowercase `reservation_type`, nanosecond `duration`, and provider and model fields
- **AND** queue records include the applicable allocated counts, formatted wait time, and wait time in seconds

#### Scenario: Discover hosts and switch the status view

- **WHEN** the caller requests `/api/hosts`, then requests `/api/hosts/status` with and without the `host` query parameter
- **THEN** the response lists available host names with the local indicator, returns a list with summaries and statuses in the aggregate view, and returns a status object for the selected host in the detail view
- **AND** host failures use the reference per-host error representation

#### Scenario: Request a utilization report

- **WHEN** a caller requests `/api/report` with the optional `days` and `host` parameters
- **THEN** the report uses the selected host and positive day count or the reference 30-day default
- **AND** it returns dates, total GPU hours, counts, and per-user usage in the reference shape

### Requirement: Remote observers use existing SSH and CLI interfaces

Remote read operations SHALL use system SSH and consume the pinned Go-compatible status and report JSON from the remote `canhazgpu` executable. Dashboard host selections SHALL use configured host aliases. Local service failure SHALL preserve the reference remote-only view when remote hosts are configured.

#### Scenario: Read a remote Go or Python host

- **WHEN** a user selects a reachable remote host with a compatible Go or Python CLI
- **THEN** `status --remote`, `status --all`, and the applicable dashboard requests display data from that host
- **AND** an unreachable peer is reported independently of healthy peers

#### Scenario: Use the dashboard with only remote hosts

- **WHEN** the dashboard starts with remote hosts configured while the local service is unavailable
- **THEN** the host list and aggregate view remain available for the remote hosts
- **AND** direct local status, queue, and report API requests return HTTP 503
