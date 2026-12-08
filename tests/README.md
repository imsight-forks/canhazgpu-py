# Verification

Keep focused checks in `unit/` and cross-component checks in `integration/`. Run acceptance, manual, and instructional checks explicitly with their documented prerequisites.

Run the default automated suite with `pixi run --locked test`. To include the Redis cutover and rollback, build the reference executable from `org/main` at `38ec623526ee4269847c55837ec5aa097c4e0270` in a separate directory and supply its path.

```bash
CANHAZGPU_GO_REFERENCE=/path/to/canhazgpu-go pixi run --locked -e redis test
```

The 2026-12-08 qualification ran the 39-test suite, Ruff, mypy, and an isolated tool install of the built wheel on Linux ARM64 with Python 3.14. The Pixi lock covers Linux ARM64 and x86-64. The installed wheel also passed the physical NVIDIA check on Linux x86-64 with Python 3.12. [NVIDIA qualification](manual/README.md)
