"""Click entry points and local service commands."""

from __future__ import annotations

import json
import time
import uuid
from collections.abc import Callable
from contextlib import suppress
from dataclasses import fields, replace
from importlib import metadata, resources
from typing import TYPE_CHECKING, Any

import click
from click.core import ParameterSource

from . import service
from .config import (
    COMMANDS,
    COMMON,
    Option,
    Resolved,
    Settings,
    duration_seconds,
    resolve,
)

if TYPE_CHECKING:
    from .pools import PoolStatus

type Fetch = Callable[..., Any]

_POOL_OPTIONS = (*COMMANDS["pool.create"], *COMMANDS["pool.status"])


def _flag_value(option: click.Option, word: str, value: str) -> str:
    if value.lower() in {"1", "t", "true"}:
        enabled = True
    elif value.lower() in {"0", "f", "false"}:
        enabled = False
    else:
        raise click.BadParameter(f"invalid boolean {value!r}", param_hint=word)
    if word in option.secondary_opts:
        enabled = not enabled
    return option.opts[0] if enabled else option.secondary_opts[0]


def _arguments(
    command: click.Command, args: list[str]
) -> tuple[list[str], tuple[str, ...] | None]:
    flags = {
        flag: param
        for param in command.params
        if isinstance(param, click.Option)
        for flag in (*param.opts, *param.secondary_opts)
    }
    parsed: list[str] = []
    expecting_value = False
    for index, argument in enumerate(args):
        if expecting_value:
            parsed.append(argument)
            expecting_value = False
            continue
        if argument == "--" and command.name == "run":
            return parsed, tuple(args[index + 1 :])
        if argument == "--" or (
            isinstance(command, click.Group) and not argument.startswith("-")
        ):
            parsed.extend(args[index:])
            break
        key, equal, value = argument.partition("=")
        option = flags.get(key)
        if argument == "--no-remote-hosts":
            parsed.extend(("--remote-host", ""))
        elif (
            equal
            and option is not None
            and option.is_bool_flag
            and option.secondary_opts
        ):
            parsed.append(_flag_value(option, key, value))
        else:
            parsed.append(argument)
            expecting_value = option is not None and not option.is_flag and not equal
    return parsed, None


class _Command(click.Command):
    def parse_args(self, ctx: click.Context, args: list[str]) -> list[str]:
        options, workload = _arguments(self, args)
        if self.name == "run":
            ctx.meta["canhazgpu.workload"] = workload
        return super().parse_args(ctx, options)


class _Group(click.Group):
    command_class = _Command

    def parse_args(self, ctx: click.Context, args: list[str]) -> list[str]:
        options, _ = _arguments(self, args)
        return super().parse_args(ctx, options)


def _options(*specs: Option) -> Callable[[Any], Any]:
    def decorate(function: Any) -> Any:
        for spec in reversed(specs):
            flags = spec.flags
            if spec.kind is bool:
                long = flags[0]
                opposite = "--" + (
                    long[5:] if long.startswith("--no-") else "no-" + long[2:]
                )
                function = click.option(
                    f"{long}/{opposite}",
                    *flags[1:],
                    spec.name,
                    default=spec.default,
                    help=spec.help,
                )(function)
            else:
                repeated = spec.kind in {"ids", "hosts"}
                function = click.option(
                    *flags,
                    spec.name,
                    type=int if spec.kind is int else str,
                    default=() if repeated else spec.default,
                    multiple=repeated,
                    help=spec.help,
                )(function)
        return function

    return decorate


def _globals(function: Any) -> Any:
    function = _options(*COMMON)(function)
    return click.option(
        "--no-remote-hosts",
        is_flag=True,
        expose_value=False,
        help="Clear the SSH host list.",
    )(function)


def _resolve(ctx: click.Context, command: str) -> Resolved:
    contexts = [ctx]
    while contexts[-1].parent is not None:
        parent = contexts[-1].parent
        assert parent is not None
        contexts.append(parent)
    explicit: dict[str, Any] = {}
    for source in reversed(contexts):
        for name, value in source.params.items():
            if source.get_parameter_source(name) != ParameterSource.COMMANDLINE:
                continue
            if name == "remote_hosts":
                value = (*explicit.get(name, ()), *value)
            explicit[name] = value
    if command.startswith("pool."):
        supported = {option.name for option in (*COMMON, *COMMANDS.get(command, ()))}
        if unused := explicit.keys() - supported:
            flags = {option.name: option.long_flag for option in _POOL_OPTIONS}
            options = ", ".join(flags[name] for name in sorted(unused))
            raise click.UsageError(
                f"{options} cannot be used with {command.replace('.', ' ')}"
            )
    return resolve(command, explicit)


@click.group(
    cls=_Group,
    context_settings={"help_option_names": ["--help", "-h"]},
    invoke_without_command=True,
)
@click.version_option(
    metadata.version("canhazgpu-py"),
    "--version",
    "-v",
    message="canhazgpu-py version %(version)s",
)
@_globals
@click.pass_context
def cli(ctx: click.Context, **_: Any) -> None:
    """Coordinate GPU reservations on shared Linux hosts."""
    if ctx.invoked_subcommand is None:
        click.echo(ctx.get_help())


@cli.command("help", hidden=True)
@click.argument("commands", nargs=-1)
@click.pass_context
def _help(ctx: click.Context, commands: tuple[str, ...]) -> None:
    parent = ctx.find_root()
    for name in commands:
        group = parent.command
        command = (
            group.get_command(parent, name) if isinstance(group, click.Group) else None
        )
        if command is None:
            raise click.UsageError(f"unknown command {name!r}")
        parent = click.Context(
            command, parent=parent, info_name=name, color=parent.color
        )
    click.echo(parent.get_help())


@cli.command("completion", hidden=True)
@click.argument("shell", type=click.Choice(["bash"]))
def _completion(shell: str) -> None:
    click.echo(
        resources.files("canhazgpu")
        .joinpath("completion.bash")
        .read_text(encoding="utf-8"),
        nl=False,
    )


def _endpoint(resolved: Resolved) -> str:
    if "socket" in resolved.supplied:
        return resolved.settings.socket
    return service.selected_socket(resolved.settings)


def _fetch(resolved: Resolved, socket_path: str | None = None) -> Fetch:
    endpoint = socket_path or _endpoint(resolved)
    configured = {
        key: resolved.supplied[key]
        for key in ("redis_host", "redis_port", "redis_db")
        if key in resolved.supplied
    }

    def fetch(operation: str, **params: Any) -> Any:
        if configured:
            health = service.call(endpoint, "health")
            if health.get("backend") != "redis" or any(
                health.get(key) != value for key, value in configured.items()
            ):
                raise service.ServiceError(
                    "Configured Redis options disagree with the selected service"
                )
        return service.call(endpoint, operation, **params)

    return fetch


def _threshold(resolved: Resolved) -> int | None:
    return (
        resolved.settings.memory_threshold
        if "memory_threshold" in resolved.supplied
        else None
    )


@cli.group("service", cls=_Group)
@_globals
def _service(**_: Any) -> None:
    """Manage the allocator for this host."""


def _service_output(result: dict[str, Any]) -> None:
    click.echo(json.dumps(result, ensure_ascii=False))


@_service.command("start")
@_globals
@click.pass_context
def _start(ctx: click.Context, **_: Any) -> None:
    """Start the local service and wait until it is ready."""
    _service_output(service.start(_resolve(ctx, "start").settings))


@_service.command("status")
@_globals
@click.pass_context
def _state(ctx: click.Context, **_: Any) -> None:
    """Show the selected service's health."""
    resolved = _resolve(ctx, "service-status")
    _service_output(
        service.status(resolved.settings, socket_explicit="socket" in resolved.supplied)
    )


@_service.command("stop")
@_globals
@click.pass_context
def _stop(ctx: click.Context, **_: Any) -> None:
    """Stop the selected local service."""
    resolved = _resolve(ctx, "service-stop")
    _service_output(
        service.stop(resolved.settings, socket_explicit="socket" in resolved.supplied)
    )


@_service.command("restart")
@_globals
@click.pass_context
def _restart(ctx: click.Context, **_: Any) -> None:
    """Restart using recorded settings and any supplied overrides."""
    resolved = _resolve(ctx, "restart")
    selected_file = "config" in resolved.cli
    source = resolved.supplied if selected_file else resolved.cli
    setting_names = {field.name for field in fields(Settings)}
    overrides = {
        key: value
        for key, value in source.items()
        if key in setting_names and key not in {"config", "launch_path"}
    }
    _service_output(
        service.restart(resolved.settings, overrides, config_explicit=selected_file)
    )


@cli.group("pool", cls=_Group)
@_globals
@_options(*_POOL_OPTIONS)
def _pool(**_: Any) -> None:
    """Configure, activate, and inspect the host GPU pool."""


def _echo_pool(snapshot: PoolStatus) -> None:
    click.echo(f"Pool phase: {snapshot['phase']}")
    if snapshot["desired_state"] is None:
        return
    click.echo(f"Desired state: {snapshot['desired_state']}")
    click.echo(f"Revision: {snapshot['revision']}")
    click.echo(f"Members: {snapshot['gpus']} ({snapshot['provider']})")
    click.echo(f"Requested signal per GPU: {snapshot['requested_signal_bytes']} B")
    click.echo(f"Draining reservations: {snapshot['draining_reservations']}")
    for device in snapshot["devices"]:
        identity = f" ({device['uuid']})" if device["uuid"] else ""
        actual = device["actual_signal_bytes"]
        size = "unknown" if actual is None else f"{actual} B"
        readiness = "ready" if device["ready"] else "not ready"
        if not device["ready"] and snapshot["desired_state"] == "active":
            readiness = "pending"
        if device["error"]:
            readiness = f"error: {device['error']}"
        observed = device["observed_at"] or "unobserved"
        click.echo(
            f"GPU {device['gpu_id']}{identity}: {size}, {readiness} [{observed}]"
        )
    for error in snapshot["cleanup_errors"]:
        click.echo(f"Signal cleanup error: {error}")


def _pool_command(ctx: click.Context, **_: Any) -> None:
    operation = ctx.info_name
    assert operation is not None
    resolved = _resolve(ctx, f"pool.{operation}")
    params = resolved.params.copy()
    json_output = params.pop("json_output", False)
    if operation == "create" and params["gpus"] <= 0:
        raise click.UsageError("GPU count must be greater than 0")
    if operation == "set" and "signal_bytes" not in resolved.supplied:
        raise click.UsageError(
            "No pool setting provided. Specify --signal-vram or configure pool.set.signal-vram."
        )
    snapshot: PoolStatus = _fetch(resolved)(f"pool_{operation}", **params)
    if json_output:
        _service_output(dict(snapshot))
        return
    if operation != "status":
        click.echo(f"Pool {operation} accepted.")
    _echo_pool(snapshot)


for _operation, _description in (
    ("create", "Save a stopped pool definition."),
    ("start", "Activate the configured pool."),
    ("set", "Update the requested VRAM signal."),
    ("status", "Show desired and observed pool state."),
    ("stop", "Drain reservations and release pool signals."),
    ("delete", "Delete the stopped pool definition."),
):
    _pool.command(_operation, help=_description)(
        _globals(
            _options(*COMMANDS.get(f"pool.{_operation}", ()))(
                click.pass_context(_pool_command)
            )
        )
    )


@cli.command("admin")
@_globals
@_options(*COMMANDS["admin"])
@click.pass_context
def _admin(ctx: click.Context, **_: Any) -> None:
    """Initialize the local GPU pool."""
    resolved = _resolve(ctx, "admin")
    options = resolved.params
    if options["gpus"] <= 0:
        raise click.UsageError("GPU count must be greater than 0")
    result = _fetch(resolved)(
        "admin",
        gpus=options["gpus"],
        force=options["force"],
        provider=options["provider"],
    )
    count = result["gpus"]
    label = "Reinitialized" if options["force"] else "Initialized"
    click.echo(f"{label} {count} GPUs (IDs 0 to {count - 1})")


def _acquire(
    resolved: Resolved,
    *,
    kind: str,
    duration: float | None,
    socket_path: str | None = None,
) -> tuple[str, list[int]]:
    options = resolved.params
    ids, count = options["gpu_ids"], options["gpus"]
    if count <= 0 or (ids and count not in (1, len(ids))):
        raise click.UsageError(
            "GPU count must be positive and match the requested GPU IDs when both are supplied"
        )
    wait = duration_seconds(options["wait"])
    deadline = time.monotonic() + wait if wait is not None else float("inf")
    nonblock = options["nonblock"]
    request_id = uuid.uuid4().hex
    request = {
        "request_id": request_id,
        "kind": kind,
        "count": count,
        "ids": list(ids),
        "duration": duration,
        "wait": wait,
        "nonblock": nonblock,
        "force": options.get("force", False),
        "label": options["user"],
        "note": options["note"],
        "threshold": _threshold(resolved),
    }
    fetch = _fetch(resolved, socket_path)
    position: int | None = None
    reconnect_until: float | None = None
    has_waited = False
    attempts = 0
    try:
        while True:
            attempts += 1
            try:
                result = fetch("acquire", **request)
                reconnect_until = None
            except service.ServiceUnavailable:
                now = time.monotonic()
                if reconnect_until is None:
                    reconnect_until = min(deadline, now + (120 if has_waited else 0.5))
                if now >= reconnect_until:
                    raise
                time.sleep(min(0.2, reconnect_until - now))
                continue
            state = result["state"]
            if state == "granted":
                return result["grant"], sorted(result["ids"])
            if state != "waiting":
                messages = {
                    "busy": "Not enough GPUs available",
                    "expired": "Wait timeout exceeded",
                    "cancelled": "GPU request was cancelled",
                }
                raise service.ServiceError(
                    result.get("error") or messages.get(state, f"GPU request {state}")
                )
            if not has_waited or result.get("position") != position:
                position = result.get("position")
                queue_status = (
                    f" (queue position: {position})" if position is not None else ""
                )
                click.echo(f"Waiting for GPUs...{queue_status}", err=True)
                has_waited = True
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise service.ServiceError("Wait timeout exceeded")
            time.sleep(min(0.2, remaining))
    except (KeyboardInterrupt, service.ServiceError) as exc:
        if has_waited or attempts > 1 or isinstance(exc, KeyboardInterrupt):
            with suppress(service.ServiceError):
                fetch("cancel", request_id=request_id)
        raise


def _format_ids(ids: list[int]) -> str:
    return f"[{' '.join(map(str, ids))}]"


@cli.command("reserve")
@_globals
@_options(*COMMANDS["reserve"])
@click.pass_context
def _reserve(ctx: click.Context, **_: Any) -> None:
    """Reserve GPUs for a duration."""
    from .projections import format_duration

    resolved = _resolve(ctx, "reserve")
    duration = duration_seconds(resolved.params["duration"], empty=8 * 3600)
    assert duration is not None
    _grant, ids = _acquire(resolved, kind="manual", duration=duration)
    visible = ",".join(map(str, ids))
    if resolved.params["short"]:
        click.echo(visible, nl=False)
    else:
        click.echo(
            f"Reserved {len(ids)} GPU(s): {_format_ids(ids)} for {format_duration(duration)}"
        )
        click.echo(
            f"\nRun the following command to run only on these GPUs:\nexport CUDA_VISIBLE_DEVICES={visible}"
        )


@cli.command("run")
@_globals
@_options(*COMMANDS["run"])
@click.pass_context
def _run(ctx: click.Context, **_: Any) -> None:
    """Reserve GPUs and run a command after the -- delimiter."""
    from .supervisor import run_workload

    workload = ctx.meta.get("canhazgpu.workload")
    if not workload:
        raise click.UsageError("provide a command after the literal -- separator")
    resolved = _resolve(ctx, "run")
    timeout = duration_seconds(resolved.params["timeout"])
    socket_path = _endpoint(resolved)
    server = replace(resolved.settings, socket=socket_path)
    grant, ids = _acquire(resolved, kind="run", duration=None, socket_path=socket_path)
    run_workload(server, grant, ids, workload, timeout)


@cli.command("release")
@_globals
@_options(*COMMANDS["release"])
@click.pass_context
def _release(ctx: click.Context, **_: Any) -> None:
    """Release reservations for the caller."""
    resolved = _resolve(ctx, "release")
    selected = list(resolved.params["gpu_ids"])
    released = _fetch(resolved)("release", ids=selected)["ids"]
    if released:
        click.echo(f"Released {len(released)} GPU(s): {_format_ids(released)}")
    elif selected:
        click.echo(
            f"No reservations found for current user on GPU(s): {_format_ids(selected)}"
        )
    else:
        click.echo("No manually reserved GPUs found for current user")


@cli.command("status")
@_globals
@_options(*COMMANDS["status"])
@click.pass_context
def _status(ctx: click.Context, **_: Any) -> None:
    """Show current GPU allocation status."""
    from .presentation import status_output

    resolved = _resolve(ctx, "status")
    output = status_output(
        _fetch(resolved),
        remote_hosts=resolved.settings.remote_hosts,
        threshold=_threshold(resolved),
        **resolved.params,
    )
    click.echo(
        output,
        nl=not output.endswith("\n"),
        color=False if resolved.params["no_color"] else None,
    )


@cli.command("queue")
@_globals
@_options(*COMMANDS["queue"])
@click.pass_context
def _queue(ctx: click.Context, **_: Any) -> None:
    """Show the GPU reservation queue."""
    from .presentation import queue_output

    resolved = _resolve(ctx, "queue")
    output = queue_output(
        _fetch(resolved)("queue"), json_output=resolved.params["json_output"]
    )
    click.echo(output, nl=not output.endswith("\n"))


@cli.command("report")
@_globals
@_options(*COMMANDS["report"])
@click.pass_context
def _report(ctx: click.Context, **_: Any) -> None:
    """Generate GPU usage reports."""
    from .presentation import report_output

    resolved = _resolve(ctx, "report")
    days = resolved.params["days"]
    if days <= 0:
        raise click.UsageError("day count must be positive")
    result = _fetch(resolved)("report", days=days, threshold=_threshold(resolved))
    output = report_output(result, json_output=resolved.params["json_output"])
    click.echo(output, nl=not output.endswith("\n"))


@cli.command("web")
@_globals
@_options(*COMMANDS["web"])
@click.pass_context
def _web(ctx: click.Context, **_: Any) -> None:
    """Start the GPU monitoring dashboard."""
    from .dashboard import serve

    resolved = _resolve(ctx, "web")
    serve(
        _fetch(resolved),
        remote_hosts=resolved.settings.remote_hosts,
        threshold=_threshold(resolved),
        **resolved.params,
    )


def main() -> None:
    """Run a console entry point with reference error status."""
    try:
        cli(standalone_mode=False)
    except click.ClickException as exc:
        exc.show()
        raise SystemExit(1) from None
    except click.Abort:
        click.echo("Error: interrupted", err=True)
        raise SystemExit(1) from None
    except (OSError, RuntimeError, ValueError) as exc:
        click.echo(f"Error: {exc}", err=True)
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
