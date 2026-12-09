# Design

## Context

See [proposal.md](proposal.md) for the motivation and [the pool specification](specs/canhazgpu-pools/spec.md) for the lifecycle contract.

The service in `src/canhazgpu/service.py` already provides one host-local authority, authenticated Unix-socket operations, a periodic reconciliation loop, and durable SQLite or Redis state. `state.Pool` currently contains only a count and provider. `reservations.Engine` treats an initialized pool as usable, and its tick returns early when there are no leases or waiters. Availability and run cleanup use total observed memory and process evidence. These paths would otherwise mistake a pool signal for external occupancy or continuing workload activity.

`config.py` and `cli.py` preserve the Go command surface and configuration precedence. `admin` initializes the first N host indices and supports an explicit reset. The Redis codec stores the Go count/provider keys and Python extension data; it currently does not remove the pool keys when a pool definition disappears. `dashboard.py` exposes reference payloads whose formats must remain usable.

The tracked KernelBot project demonstrates driver-only physical VRAM allocation. Its complete holder is unsuitable for direct reuse: it starts a separate process and considers other device usage when confirming cleanup. Here, unrelated clients such as KernelBot can legitimately retain their own memory during canhazgpu signal changes. No production dependency on KernelBot will be introduced.

The user confirmed that signals stay allocated during managed work and accepted a release/recreate gap across service restarts. The implementation therefore uses allocations owned by the existing daemon process.

## Goals / Non-Goals

**Goals:**

- Give the existing pool a persisted desired lifecycle independent of daemon uptime and per-user grants.
- Keep service-owned signal handles separate from both lease records and client-owned memory.
- Make live size changes convergent, observable, and non-disruptive to clients, including when some devices cannot grow.
- Preserve allocator ordering, terminal accounting, existing CLI formats, and supported backend recovery.

**Non-Goals:**

- Multiple named pools, new arbitrary device-selection syntax, MIG partitioning, or cross-host pool mutation.
- Allocation or cleanup of consumer memory, integration with KernelBot's private booking database, or force-stopping client workloads.
- AMD signal allocation, a separate holder daemon, or uninterrupted signals during daemon restart.
- Resizing the membership or changing the provider of a live pool through `pool set`; that command changes signal policy only.

## Decisions

### 1. Separate pool intent, observed readiness, and client reservations

Extend the pool record with a stable generation, configuration revision, desired state (`active` or `stopped`), and requested signal bytes. Keep current count-based membership and provider semantics. Store observed per-device signal state separately from leases: physical UUID, desired revision, actual owned bytes, readiness/error, observation time, and observing service incarnation. Native handles remain process-local and are never deserialized from the database.

Use phases `stopped`, `starting`, `active`, `degraded`, and `draining` in the pool snapshot. An active intent can have ready and failed members at the same time. The allocator can use ready members even while another member is degraded. An absent pool has its own explicit snapshot state.

This avoids creating synthetic user leases for signals. Synthetic leases would consume the same availability and accounting machinery that actual clients need and could expire or be released by the wrong lifecycle.

### 2. Run a signal manager inside the existing service

Add a focused product module under `src/canhazgpu/`, such as `vram.py`, with a typed signal-manager interface, an NVIDIA driver implementation, and a deterministic fake. A small pool controller coordinates this manager with persistent intent and reservations. The service constructs these components once and owns their lifetime.

For NVIDIA, use `ctypes` with explicit function signatures and checked CUDA return values. Enumerate and match physical UUIDs before allocating; do not mutate the daemon's `CUDA_VISIBLE_DEVICES` per request or assume CUDA ordinals equal `nvidia-smi` indices. Use driver allocation granularity and process-owned physical allocation handles, following the `cuMemCreate` approach already demonstrated by KernelBot. Loading the driver is lazy: zero-signal and fake pools require no CUDA library.

Serialize native changes per GPU and perform slow driver/probe work outside SQLite transactions and the socket dispatch lock. A blocked allocation must not block health or status reads. Publish observations through the controller with generation/revision checks. Lifecycle requests persist intent and return an accepted snapshot; `pool status` distinguishes pending work from completion.

A separate subprocess per GPU was considered but is unnecessary given the accepted daemon-restart gap. Keeping ownership in the daemon reduces orphan-process reconciliation. Importing KernelBot or adding PyTorch would introduce unrelated product dependencies.

### 3. Treat pool stop and service stop as different operations

The lifecycle is:

```text
absent --create--> stopped --start--> starting --> active
                     ^                 |           |
                     |                 v           v
                     +-- drain done -- draining <-- stop

active intent + member failures --> degraded
stopped --delete--> absent
```

`pool stop` persists stopped intent before closing admission, cancels queued requests and partial holds, and leaves existing full grants under their current ownership. Manual grants keep their existing expiry; managed runs retain their current supervisor and cleanup checks. Completion, heartbeat, and release operations remain available during draining. Once grants settle, release only the service-owned signal handles and mark stopped. No force-stop mode is added. Start during draining reports that stop is still in progress; repeated start on active intent and repeated stop are idempotent.

`service stop` ends the daemon rather than changing pool intent. It keeps existing client-supervision behavior, releases the daemon's signal handles, and leaves desired state durable. Restart recreates signals for active intent, continues draining for stopped intent with unsettled grants, and leaves a fully stopped pool inactive. No new allocation is admitted until the replacement has current ownership and telemetry evidence.

### 4. Resize owned handles without dropping a live signal

Represent the owned size as a set of driver-granularity allocation segments so growth can add only the difference and shrink can release excess segments. The initial implementation favors granularity-sized segments for exact incremental release; the size parser enforces representable byte counts. Actual bytes are the sum of live handles, rounded up to the device's granularity.

For growth, acquire additional segments while retaining the old set. If any acquisition fails, free only segments acquired by that attempt, keep the former allocation, and publish the failure against the new desired revision. Shrinking frees only owned excess segments and never clears the retained allocation first. Zero explicitly releases the complete service-owned signal.

Each device can converge independently. A newer update supersedes an older desired revision; the controller always owns and reconciles every handle even if its original request is superseded. A member with an unapplied target remains unavailable for new grants, while existing clients continue. Reconciliation retries failed members with bounded backoff instead of allocating in every short service tick.

An allocate-new/full-buffer-then-free-old strategy was rejected because it creates unnecessary peak memory demand. Free-old-before-allocate was rejected because it drops the signal and can leave no allocation after failure.

### 5. Deduct only current service-owned signal memory

Keep the raw observed device memory for reporting. Build an allocation view using the actual bytes held by the current signal manager on the same physical UUID. Persisted amounts from previous service incarnations and client allocations are never deduction authority. Unexpectedly stale or insufficient telemetry keeps the device unavailable until reconciled.

Use the adjusted view consistently in immediate allocation, queue advancement, cleanup after workload exit, and availability status. Keep the raw process list: an unrelated client process remains evidence even if memory totals happen to match the signal size. The signal does not appear in user usage history or reserve a queue position.

Signal release verifies the manager's own handles and result codes. It must not require total GPU memory or utilization to become zero, because consumer-owned allocations can remain. This differs deliberately from KernelBot's more exclusive idle-holder checks.

### 6. Extend the existing stores without changing the reference wire formats

Persist pool intent and revisions in both backends. SQLite can extend the existing JSON pool record and add a separate observation bucket. Redis should use a Python-owned extension key for lifecycle, generation, and signal metadata while retaining the existing Go count/provider and lease/history keys. Loaders treat missing extension fields as an active, zero-signal legacy pool. Initial migration assigns a stable generation once inside the store transaction.

Deletion removes the definition and extension data in both stores, including the Redis count/provider keys. It requires stopped state, settled reservations, and no owned signal handles. Preserve usage history. Observation records are informational across daemon restarts until the current manager revalidates resources.

Retain `admin --gpus N` as legacy create-and-start with zero signaling for a new pool. Retain its existing `--force` authorization, reset behavior, and managed-work guard; a settled reset preserves an existing signal setting and reconciles the new membership. Reject an incompatible provider switch before committing. Ordinary `pool create` creates stopped state and does not reset an existing pool.

Downgrading to the Go implementation requires an active zero-signal pool with Python work drained, as documented in the migration procedure. Go cannot enforce newly introduced stopped/draining intent.

### 7. Keep configuration and observation explicit

Add a `pool` Click group using the existing command and global-option machinery. Scope command-file keys as `pool.create.gpus`, `pool.create.provider`, `pool.create.signal-vram`, and `pool.set.signal-vram`; use corresponding `CANHAZGPU_POOL_CREATE_*` and `CANHAZGPU_POOL_SET_*` environment keys. Preserve flags > environment > file > default precedence, including options before or after nested subcommands.

Parse sizes with decimal arithmetic into nonnegative integer bytes, rounding fractional bytes upward. Support explicit decimal/binary units and unsuffixed bytes; reject ambiguous suffixes and nonfinite or unrepresentable values. Creation defaults to zero. An update merges only supplied fields and rejects an empty update instead of applying defaults.

`pool status --json` and a dedicated service snapshot carry desired state, phase, revision, requested bytes, and each member's actual allocation, readiness, error, and freshness. Mutations return this snapshot without claiming that an asynchronous operation is finished. Add read-only `GET /api/pool` and a local dashboard summary with per-device details. Do not add pool mutation HTTP routes.

Keep existing GPU status row formats and labels. Unleased devices blocked by pool lifecycle or signal readiness use the existing `ERROR` state with a pool-specific diagnostic; current leases remain `IN_USE`. Detailed pool phases belong to the new snapshot. Existing remote views remain supported without attempting new pool operations on Go peers or showing local metadata for a remote host.

## Risks / Trade-offs

- Additional VRAM can make a nearly-full workload unable to grow its pool signal. Preserve the old allocation, report actual versus desired size, and defer new grants on that member until reconciliation succeeds.
- Fine allocation granularity can mean many native handles for a large signal. Keep handle operations batched within the manager, test repeated grow/shrink cycles, and report actual rounded size; avoid changing this into a full replacement that loses continuity.
- Driver calls and telemetry can lag or fail. Keep them outside the request/transaction critical sections, report stale observations, and withhold uncertain members rather than ignoring external usage.
- A daemon restart drops signals briefly. This is an accepted behavior; recreate them from durable intent before reopening corresponding capacity.
- Manual reservations can delay pool stop until their existing expiry. Report the remaining owners while draining; do not silently revoke their holds or kill their processes.
- Persisted allocation numbers can outlive the process that owned them. Bind observations to a service incarnation and physical UUID and trust only live manager handles for deductions.

## Migration Plan

1. Extend both stores with defaults for legacy active zero-signal pools and verify reservation/history preservation before enabling new behavior.
2. Ship the pool commands, controller, fake manager, and NVIDIA manager together. Update the README and command/service/configuration docs to separate service uptime, pool activation, client reservations, and signal allocation.
3. Run the existing automated suites, add the new lifecycle/ownership/resize cases, and build and exercise an installed wheel from the locked Pixi environment.
4. Qualify on explicitly selected idle NVIDIA devices with an isolated service and restore owned resources afterward. Check 512 MiB signaling, live resize, foreign/client allocation preservation, drain, daemon restart, and cleanup. Do not claim AMD allocation support.
5. For rollback, set the signal to zero, verify owned allocations are gone, drain Python work, and use the documented backend cutover. Preserve a private state backup before a downgrade.
