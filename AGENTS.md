# Project Guidelines

- Keep the distributable Python package in `src/canhazgpu/` and functional checks in `tests/`.
- Use the locked Pixi environment from this checkout. It supports Linux on x86-64 and ARM64. Keep the PyPI dependency metadata and Pixi lockfile in sync.
- Keep product dependencies in `[project]` and development dependencies in the Pixi configuration.
- Use type annotations and NumPy-style docstrings for public Python APIs.
- Run `pixi run build` to build the source distribution and wheel. Check the installed entry point with `pixi run canhazgpu-py --version`.
