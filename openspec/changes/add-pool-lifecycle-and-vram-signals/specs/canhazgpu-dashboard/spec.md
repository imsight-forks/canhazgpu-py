# Spec Delta

## ADDED Requirements

### Requirement: Local observers can distinguish pool intent and signal readiness

The dashboard SHALL provide a read-only local pool view and `GET /api/pool` containing lifecycle intent and phase, policy revision, requested signal bytes, and per-device actual signal bytes, readiness, observation time, and errors. An absent pool SHALL be distinguishable from an unavailable service. Existing GPU, queue, report, and remote-host payload contracts SHALL remain unchanged.

#### Scenario: Inspect a partial resize

- **WHEN** some members have reached a new signal size and another member failed to grow
- **THEN** the local pool view shows the desired size and each member's actual allocation and error
- **AND** it does not report the entire update as complete

#### Scenario: Inspect stopped and absent pools

- **WHEN** the service is reachable and its pool is stopped or absent
- **THEN** the endpoint identifies that state without claiming a service connection failure
- **AND** a stopped pool shows no live service-owned signal allocations after cleanup completes

#### Scenario: Service is unavailable

- **WHEN** the local service cannot be reached
- **THEN** the pool endpoint returns HTTP 503
- **AND** the existing remote-only dashboard behavior remains available

#### Scenario: Preserve remote and demo views

- **WHEN** the user selects a remote host through the existing dashboard or uses demo mode
- **THEN** the dashboard does not present local pool signal values as observations of that remote host
- **AND** existing remote views remain usable and demo pool observations are explicitly simulated
