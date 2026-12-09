# Tasks

## 1. Installed commands and Bash completion

- [x] 1.1 Replace the Python console scripts, update the version banner and Python CLI diagnostics, and migrate command invocations in the README, command and service docs, development instructions, and manual checks. Verify that both entry points expose the same command tree and that service and pool setup diagnostics name `canhazgpu-py`.
- [x] 1.2 Update the packaged Bash completion and its setup instructions. Verify that sourcing both distributions' scripts in either order preserves their handlers and that both Python names complete tool options and delegate completion after `run --`.
- [x] 1.3 Build the wheel with `pixi run --locked build` and install it into an isolated tool directory. Check the wheel entry points and verify help and version for both Python commands with the pinned Go commands on the same PATH. Exercise upgrading from Python 1.2.0 through `uv tool` in isolation and document the tested steps for retiring Python-owned wrappers and verifying Go command resolution.

## 2. Configuration and service upgrade

- [x] 2.1 Switch automatic config and environment lookup to the Python namespace and update the configuration guide, examples, and upgrade notes. Verify each supported file extension, home-before-working-directory lookup, and option and environment precedence including zero, false, and list replacement. Test with Go files and setting variables present.
- [x] 2.2 Verify that both renamed commands accept an explicitly selected old config file and that equivalent settings still reach a service using the prior socket, database, and launch record. Include `--config` and `CANHAZGPU_PY_CONFIG` examples in the migration instructions.

## 3. Remote queries and dashboard

- [x] 3.1 Share the remote CLI selection between status and report, using the existing SSH transport. Verify Python-only, Go-only or old Python, both-installed, and missing-command cases. Check that errors and invalid JSON from the selected command surface without a second invocation, and that mixed-host and older Go report errors stay isolated to their host.
- [x] 3.2 Update the dashboard and SSH operator examples for the new web command and describe remote PATH lookup. Verify `canhazgpu-py web --demo`, the existing dashboard JSON routes, and remote-only behavior with the dashboard integration tests and installed CLI.

## 4. Integration verification

- [x] 4.1 Run `pixi run --locked test` and the Redis environment suite with the pinned Go reference as described in `tests/README.md`. Check the combined migration with the installed wheel, a prior Python configuration and service state, and a mixed set of remote command names.

## Workflow follow-up

- When the renamed CLI is released, update downstream fleet guides, tool pins, workspace setup, and service invocations together with their Python configuration. Review upstream Go examples independently.
