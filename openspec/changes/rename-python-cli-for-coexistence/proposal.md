# Proposal

## Why

The Go and Python distributions both install `canhazgpu` and `chg`, so command resolution can select the wrong implementation when both are installed. The Python distribution needs its own command and configuration names as its GPU pool features diverge from upstream.

## What Changes

- **BREAKING** Export only `canhazgpu-py` and `chg-py` from the Python wheel. Give both names Python-specific Bash completion so the upstream and Python scripts can be sourced together.
- **BREAKING** Discover `.canhazgpu-py` configuration files and read settings from `CANHAZGPU_PY_*` variables. Existing configuration files remain usable by explicit path.
- Have SSH status and dashboard queries select `canhazgpu-py` when available and use `canhazgpu` when the Python command is absent. Preserve the existing JSON formats and surface errors from the selected command.
- Document the upgrade for existing Python installs, including scripts, fleet configurations, and shell completion.

## Capabilities

### New Capabilities

### Modified Capabilities

- `canhazgpu-cli` covers installed command names, Bash completion, and Python-specific configuration discovery.
- `canhazgpu-dashboard` covers the installed web command and remote command selection shared by CLI and dashboard queries.

## Impact

This change affects wheel entry points, command help and diagnostics, Bash completion, configuration resolution, SSH monitoring, tests, and operator documentation. Existing Python service launch records, databases, and sockets remain usable. Fleet consumers need to migrate their Python command invocations and configuration when adopting the new release.
