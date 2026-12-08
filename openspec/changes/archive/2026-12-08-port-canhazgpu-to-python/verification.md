# Installed wheel comparison with Go

The Linux ARM64 comparison used `canhazgpu_py-0.1.0-py3-none-any.whl` (SHA-256 `c3f830d61d79e9c095ec94a72b2ca47ddc5e5a8e0fcf7681431d86ee7ad4fe4b`) installed into an isolated Pixi environment with Python 3.12.16. The Go executable was built from an archive of `org/main` at `38ec623526ee4269847c55837ec5aa097c4e0270`. The two executables used separate four-GPU fake pools. Go used a private Redis process and the Python wheel used its default SQLite service. An SSH stub served status and report JSON captured from the Go executable. The HTTP servers listened on separate loopback ports.

| Check | Observed result |
| --- | --- |
| CLI surface | Both help outputs advertised all eight legacy commands. Unknown commands exited with status `1`. Both initialized a four-GPU fake pool. |
| CLI JSON | Idle status, empty queue, empty-history report, SSH single-host status, and SSH aggregate status matched as parsed JSON. Manual status fields matched after excluding dynamic times, elapsed duration, and display details. |
| Dashboard HTTP | Idle JSON matched for all five API routes, including host detail, remote report, and the default reporting period for an invalid day count. Both served the dashboard page. The wheel also served its packaged JavaScript and CSS. |
| Reservations and queue | Immediate `reserve --short` returned exactly `1,3`. A waiting four-GPU request held the same available subset in both pools, with matching raw and HTTP queue field sets. Both granted `0,1,2,3` when the remaining cards were released. |
| Managed workload | Both exposed sorted `CUDA_VISIBLE_DEVICES=0,1`, propagated the payload exit code `23`, and made the cards available after the payload exited. |

## Observed differences

- The Python CLI required a running local service for pool reads. The base wheel started the service using flags and SQLite. The Go CLI connected directly to Redis. With Python's optional configuration file setting `reserve.gpus: 3`, explicitly passing `--gpus 1` produced a one-card reservation.
- The Python service let the caller release its own manual reservation created under a custom display label. The Go fixture's `release` left the reservation held when the label differed from the caller's account name.
- Python rejected `admin --force` while a managed workload still owned a card and preserved the `RUN` reservation. Go accepted the reset with an active workload.
- A queued Python `reserve --short` wrote only the GPU list to stdout and sent progress to stderr. The Go output included progress before the list on stdout.

The fake provider and SSH stub exercised software compatibility on one host. Physical NVIDIA qualification is tracked separately.
