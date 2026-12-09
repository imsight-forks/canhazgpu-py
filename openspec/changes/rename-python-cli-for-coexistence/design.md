# Design

## Context

The name collision is described in the [proposal](proposal.md). The release already uses the `canhazgpu-py` distribution name and the `canhazgpu` Python import path. Click dispatches both console scripts, and the packaged Bash script delegates completion after `run --`. The CLI and dashboard share the same SSH status and report readers.

## Goals and Boundaries

Keep both distributions usable from the same shell and let operators upgrade individual monitored hosts independently. Continue to use the existing service guard and Redis cutover procedure when switching which allocator owns a pool. [Redis cutover](../../../docs/redis-compatibility.md)

## Decisions

### Register the Python commands at packaging time

Point both console scripts at the existing Click entry point. Use `canhazgpu-py` in the version banner and in service and pool setup instructions, and let help show the invoked name. Keep internal module entry points for the daemon and supervisor so a package import rename is unnecessary.

Register the two suffixed names with `_canhazgpu_py_complete`. Update the workload delegation guard to use the renamed handler and use Click's `_CANHAZGPU_PY_COMPLETE` and `_CHG_PY_COMPLETE` variables for tool completion. Retaining the original console scripts as aliases would retain the collision. Changing only the completion registrations would leave the function definition shared with the Go script.

### Give automatic configuration lookup its own namespace

Update the file discovery and environment lookup in the shared resolver, including `CANHAZGPU_PY_CONFIG`. Keep the existing precedence, value conversions, config keys, and home-before-working-directory discovery order. An explicit config path lets an operator reuse a Python configuration under its old filename. Automatic fallback to the Go basename or prefix could select an upstream Redis endpoint or other Go settings.

Continue resolving the same socket, database, and launch record paths for an equivalent configuration so the installed command can manage an existing service. Retain the service settings format, local RPC contract, and Redis keys so a CLI upgrade requires no conversion. [CLI requirements](specs/canhazgpu-cli/spec.md)

### Select the remote command inside the SSH session

Route both remote JSON readers through a shared call on the existing SSH transport. Pass a fixed POSIX shell command and the query arguments separately through the existing quoting boundary. The shell checks for `canhazgpu-py` with `command -v`, then checks for `canhazgpu` only if the first command is absent. It executes the selected command with the original argument vector and emits a diagnostic to stderr if both are missing.

Keep the existing timeouts, host validation, JSON validation, and per-host error handling. Preserve the diagnostic for an older remote command that lacks report JSON. A separate SSH availability probe adds a connection and can observe a different PATH. Retrying after an execution or JSON error can hide a failed service behind a healthy response from another allocator. [Dashboard requirements](specs/canhazgpu-dashboard/spec.md)

## Risks and Trade-offs

- Old wrappers or an existing shell registration can shadow the Go command after an upgrade. Verify command and completion resolution in a fresh shell and document the installer-managed cleanup for old Python entry points.
- A script using the old Python name can silently invoke Go. Update Python command invocations, completion sourcing, and setting variables before returning automation to service.
- A remote install may be available in a login shell only. Document how to verify the command on the noninteractive SSH PATH and include the host in query diagnostics.

## Migration Plan

1. Record the existing tool installation and config path. Switch scripts and services that invoke Python to `canhazgpu-py` or `chg-py`. Move Python setting variables to `CANHAZGPU_PY_*` and select the existing config with `--config` or `CANHAZGPU_PY_CONFIG`. For automatic discovery, copy the Python settings to a `.canhazgpu-py` file.
2. Upgrade the Python distribution through its tool manager. Verify the resolved paths and versions of all installed command names. If a legacy Python wrapper remains, refresh the Python install through its manager and restore any overlapping Go entry points with the Go installer. Source the new Bash completion in a fresh shell.
3. Verify status against the configured socket and report from the existing backend. If restarting the service during the upgrade, use the existing launch record and the normal service restart procedure.
4. As downstream fleets adopt the release, update their tool pins, Python command invocations, and config setup together. Host-by-host upgrades are supported by the SSH command selection.

For rollback to a Python release that uses the original names, restore the previous launch command, configuration selection, and environment bindings. Verify command resolution in the rollback environment, especially when it also has Go installed.
