# Manual verification

## NVIDIA multi-GPU qualification

Install the built wheel into an isolated environment with Python 3.12 or newer. Run the check on a host with two idle NVIDIA GPUs, `nvidia-smi`, and the CUDA driver library `libcuda.so.1`. Choose two idle indices from the host inventory and run the check while the host's canhazgpu allocator is stopped.

```bash
python tests/manual/nvidia_multigpu.py --gpu-ids 3 4
```

The script uses temporary service paths and validates both physical CUDA device UUIDs and GPU process usage. It checks the two cards transition from `IN_USE` during the workload to `AVAILABLE` after exit, then stops the test service. The JSON receipt records the card models, driver version, visible indices, and measured process memory.

### Qualification result

On 2026-12-08, the installed wheel passed on x86-64 Linux with Python 3.12.16 and NVIDIA driver 580.95.05. The workload saw only RTX 3090 indices 3 and 4 and matched both physical device UUIDs. The driver reported 272 MiB of process memory on each card. Both leases moved from `IN_USE` to `AVAILABLE` after exit and both cards returned to their 1 MiB idle baseline. The test service stopped successfully.

Wheel SHA-256 `c3f830d61d79e9c095ec94a72b2ca47ddc5e5a8e0fcf7681431d86ee7ad4fe4b`.

## NVIDIA pool signal qualification

With the built wheel installed, choose two explicitly approved idle physical NVIDIA GPUs. Use a host where the private test service can run without stopping another allocator. Run both scripts from the same directory, or leave them in `tests/manual/` as in this example.

```bash
python tests/manual/nvidia_pool_signals.py --gpu-ids 3 4 > nvidia-pool-signals.json
```

The script checks idle telemetry for both cards before pool activation and maps the selected physical UUIDs to test pool indices 0 and 1. The service and the independent CUDA worker see only those two devices. The script uses a temporary SQLite database and socket. The host-wide service lock rejects startup if another allocator is running.

The check measures 512 MiB signals, growth to 768 MiB, and shrink to 256 MiB. It records the result of a request above both devices' reported capacity, verifying that the existing allocations survive the rejection. An independent CUDA worker holds memory across the resize, service stop and restart, and pool drain. A manual two-GPU reservation keeps the pool draining until it is released. The test then verifies zero service-owned signal bytes, retained worker memory, and the return to the idle baseline after the worker exits. Progress goes to stderr. The JSON receipt includes the GPU models and UUIDs, driver version, host architecture, pool snapshots, and physical VRAM measurements.

On 2026-12-09, the installed wheel passed on two RTX 3090 GPUs with driver 580.95.05, Python 3.12.16, and x86-64 Linux. The service reported 512 MiB on each GPU, then 768 MiB after growth and 256 MiB after shrink. A 25 GiB request was rejected on both GPUs and preserved the 256 MiB signals. Stopping the service freed those signals and restarting it restored them. The independent client retained 272 MiB of reported process memory per GPU through resizing, restart, and pool drain. After the client exited, both GPUs returned to their 1 MiB baseline and the test service was stopped.

Wheel SHA-256 `397abb218c519c28dff5549ba03ccbe9665a76c4ee299eb35b9055ed0b019652`.

## Shared-host arbiter qualification

Use two idle, unbooked NVIDIA GPUs with no other host allocator running. The script checks strict idle telemetry before starting and limits the temporary pool to the two selected physical UUIDs. It writes the qualification receipt to stdout.

```bash
pixi run --locked python tests/manual/nvidia_arbiter.py --gpu-ids 4 5 > nvidia-arbiter.json
```

On 2026-12-09, all five checks passed on two NVIDIA B200s with driver 615.71.10 and Python 3.14.10 on x86-64 Linux. The standby signal raised visible memory from 4 MiB to 516 MiB. A strict judge grant received 4 MiB with no compute processes, and the signal returned on release. A separate CUDA process triggered signal release and migration to the other GPU. Contended workloads exited normally and recorded degraded results, and `find_another_gpu` retried successfully on the other physical UUID. After the test service stopped, both GPUs reported 4 MiB, 0% utilization, and zero compute processes.
