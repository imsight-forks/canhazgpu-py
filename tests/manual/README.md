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
