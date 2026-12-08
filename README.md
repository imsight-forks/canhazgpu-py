# canhazgpu-py

A Python project for cooperative GPU reservations on shared development hosts. The initial package provides the `canhazgpu` command with help and version output.

The package targets PyPI and requires Python 3.12 or newer. The development environment uses Pixi with Python 3.14 on x86-64 and ARM64 Linux.

## Develop and build

```bash
pixi install --locked
pixi run canhazgpu --help
pixi run canhazgpu --version
pixi run build
```

The build writes a source distribution and a wheel to `dist/`.

## Origin

The project builds on the design of Russell Bryant's canhazgpu and uses the Apache 2.0 license. The Go implementation is preserved on `org/main`. [Upstream project](https://github.com/russellb/canhazgpu) · [Go implementation](https://github.com/imsight-forks/canhazgpu-py/tree/org/main) · [License](LICENSE)
