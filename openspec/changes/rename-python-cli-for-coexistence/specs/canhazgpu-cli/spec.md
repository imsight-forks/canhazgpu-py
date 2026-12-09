# Spec Delta

## MODIFIED Requirements

### Requirement: The wheel exposes both executable names

The base `canhazgpu-py` wheel SHALL provide `canhazgpu-py` and `chg-py` as its only command entry points on supported Linux systems with Python 3.12 or newer. Both names SHALL expose the same commands and accept help and version requests without a running host service. Packaged Bash completion SHALL register a Python-specific handler for both names.

#### Scenario: Inspect a clean installation

- **WHEN** a user installs the base wheel into an isolated tool environment and invokes either executable with `--version` or requests command help
- **THEN** the executable reports the installed Python distribution version or requested help and exits successfully without connecting to a service

#### Scenario: Install the Go and Python CLIs together

- **WHEN** the user installs the Go CLI and the Python wheel and puts both installations on the same PATH
- **THEN** `canhazgpu` and `chg` invoke Go, and `canhazgpu-py` and `chg-py` invoke Python

#### Scenario: Load both Bash completion scripts

- **WHEN** the user sources the Go and Python completion scripts in either order
- **THEN** Bash completes each pair of executables using its distribution's handler

#### Scenario: Complete a workload command

- **WHEN** the user enables the packaged Bash completion for either executable and completes arguments following `run --`
- **THEN** completion uses the workload command and its arguments as the completion context

### Requirement: Every configurable setting has an explicit option

The CLI SHALL allow setup and operation with options and defaults alone. For each setting with multiple sources, it SHALL resolve explicit CLI options first, `CANHAZGPU_PY_*` environment variables second, the selected or discovered file third, and built-in defaults fourth. Automatic file discovery SHALL use the `.canhazgpu-py` basename with a supported extension.

#### Scenario: Configure a fresh pool with options alone

- **WHEN** an operator starts the service with explicit socket, state path, and pool policy options and initializes it using `admin --gpus` and `--provider` in an environment with no config file
- **THEN** the CLI starts and configures the selected pool with those values
- **AND** subsequent commands can select the same socket with a CLI option

#### Scenario: Override individual file values

- **WHEN** a YAML, JSON, or TOML config conflicts with a Python environment setting or an explicit option
- **THEN** the CLI applies the highest-priority value, including explicit zero, false, or a value equal to its built-in default
- **AND** a CLI-supplied list replaces the file list and can explicitly clear it

#### Scenario: Load an existing config and use inherited options

- **WHEN** an invocation selects an existing config, including a previously used `.canhazgpu.yaml`, with `--config` or `CANHAZGPU_PY_CONFIG` and sets a global option before or after the subcommand
- **THEN** the CLI reads the file using the existing configuration keys and resolves the same effective configuration in either option position before the workload separator
- **AND** `--config` takes precedence over `CANHAZGPU_PY_CONFIG`, and both take precedence over home-directory and working-directory discovery in that order

#### Scenario: Resolve config alongside an upstream installation

- **WHEN** the environment contains `CANHAZGPU_CONFIG` or other `CANHAZGPU_*` setting variables and the filesystem contains a `.canhazgpu` config
- **THEN** automatic lookup is limited to the Python environment variables and `.canhazgpu-py.yaml`, `.canhazgpu-py.yml`, `.canhazgpu-py.json`, and `.canhazgpu-py.toml`
- **AND** absent Python settings use the built-in defaults

### Requirement: Run accepts an opaque workload argument vector

The CLI SHALL require the literal `--` delimiter for workload invocation and forward every subsequent argument to the workload in order. Tool argument parsing SHALL finish before the delimiter.

#### Scenario: Pass workload flags unchanged

- **WHEN** a user invokes `canhazgpu-py run --gpus 1 -- program --help --redis-port 9000`
- **THEN** the GPU request uses the first `--gpus` option and the workload receives `--help`, `--redis-port`, and `9000` in order

#### Scenario: Omit the workload delimiter

- **WHEN** a user requests a workload without `--` or supplies an empty workload after `--`
- **THEN** the CLI reports a usage error before admission
