# Spec Delta

## ADDED Requirements

### Requirement: The CLI exposes pool lifecycle operations

Both executable names SHALL provide `pool create`, `pool start`, `pool stop`, `pool delete`, `pool set`, and `pool status`. Create SHALL accept `--gpus`, `--provider`, and `--signal-vram`; set SHALL accept `--signal-vram`. Status SHALL support human-readable and `--json` output. Lifecycle commands SHALL distinguish acceptance from completed reconciliation.

#### Scenario: Configure a pool using flags alone

- **WHEN** an operator invokes `pool create --gpus 4 --provider nvidia --signal-vram 512MiB` without a config file
- **THEN** the CLI creates a stopped pool with those settings
- **AND** subsequent start, status, stop, and delete commands address that pool through the selected service socket

#### Scenario: Inspect a change that is still applying

- **WHEN** a start, stop, or size update has been accepted but is still applying
- **THEN** command output identifies the requested state separately from observed progress
- **AND** `pool status --json` reports the current revision, lifecycle, and per-device signal evidence

#### Scenario: Preserve the established commands

- **WHEN** a caller uses the existing `admin`, reservation, reporting, service, or workload commands
- **THEN** their names, arguments, and output formats remain supported
- **AND** pool settings do not change as a side effect of an ordinary client command

### Requirement: Signal sizes use explicit memory units

Signal-size parsing SHALL accept nonnegative byte amounts and explicit decimal or binary memory units, including `B`, `MB`, `GB`, `MiB`, and `GiB`. It SHALL accept fractional unit amounts and normalize them to whole bytes rounded upward. Zero SHALL disable signaling. Negative, nonfinite, malformed, and unrepresentable sizes SHALL fail before mutation.

#### Scenario: Interpret binary and decimal sizes

- **WHEN** an operator specifies `512MiB`, `0.5GiB`, or `1GB`
- **THEN** the first two denote 536870912 requested bytes and the third denotes 1000000000 requested bytes
- **AND** status retains requested bytes separately from any additional driver allocation rounding

#### Scenario: Reject invalid sizes without altering a pool

- **WHEN** an update supplies a negative value, an unknown suffix, infinity, or an amount outside the supported byte range
- **THEN** it returns a nonzero exit status with an actionable diagnostic
- **AND** the previous desired policy and owned allocations remain unchanged

### Requirement: Pool configuration supports independent partial updates

Pool settings SHALL work through flags, environment variables, and optional configuration files with the existing precedence. Omitted update settings SHALL retain their persisted values rather than adopting CLI defaults. Explicit zero SHALL count as supplied. Creation SHALL default to a zero signal when no source specifies one.

#### Scenario: Override one configured setting

- **WHEN** a file supplies the create-time GPU count and signal size and the operator supplies a different signal size as a flag
- **THEN** the CLI uses the flag for the signal and the file for the count
- **AND** no file is required for an equivalent flag-only invocation

#### Scenario: Disable only the signal

- **WHEN** an operator invokes `pool set --signal-vram 0`
- **THEN** the signal policy becomes zero
- **AND** the pool's membership, provider, lifecycle intent, and existing client reservations are preserved

#### Scenario: Reject an empty update

- **WHEN** `pool set` has no supported setting supplied by any selected source
- **THEN** it reports that no setting was provided
- **AND** it does not reset the signal to its creation default
