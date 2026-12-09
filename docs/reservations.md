# GPU reservations

Initialize a pool once with `canhazgpu-py admin --gpus N`. The operator can select `--provider nvidia`, `--provider amd`, or `--provider fake`. With automatic selection, one native management tool must be available. The fake provider lets a CPU-only host exercise the same claims and queue transitions.

Select GPUs with `--gpus N` or `--gpu-ids IDX,IDX`. A count request prefers devices the displayed user has used recently and falls back to the least recently released devices. Immediate claims acquire the whole request. A blocking request that cannot start immediately waits in the queue. The head of the queue can hold some cards while waiting for the rest. A new request can still take free capacity when it can start immediately.

A manual hold defaults to 30 minutes, measured from the completed claim. `--wait` bounds the time spent waiting. `--nonblock` returns a busy error when the whole request cannot be satisfied immediately. Cancelling or expiring a request releases its partial holds. The service uses fresh GPU telemetry and treats memory above the effective threshold as unreserved usage. A manual `--force` request can bypass that measurement check for an otherwise eligible card.

`canhazgpu-py release` releases your manual holds, including custom display labels. `canhazgpu-py release --gpu-ids IDX` also accepts your run holds. A released run continues to withhold its cards while the workload owns them or cleanup is uncertain. The service records usage once per GPU in each settled grant.

An authorized operator can reinitialize a settled pool with `canhazgpu-py admin --gpus N --force`. This clears holds and queued requests and keeps usage history. Settle running work before resetting the pool.

For an explicit pool lifecycle, create a stopped definition with `canhazgpu-py pool create --gpus N --provider nvidia --signal-vram 512MiB`, then use `pool start` to admit clients. Check progress with `pool status`. `pool stop` closes admission, cancels queued requests, and lets existing grants settle. It releases the pool's signals after the drain. Use `pool delete` after the pool reports stopped. The service can remain available throughout.

Use `pool set --signal-vram 1GiB` to resize the allocation on each member or `pool set --signal-vram 0` to turn it off. The signal stays on each active member across client claims and releases. The service accounts for only its own verified signal when checking occupancy. Clients such as KernelBot control their own VRAM allocations and reservations independently. A legacy `admin` initialization starts an active pool with the signal disabled. A settled reset preserves its existing signal policy and rejects a provider that cannot support it.
