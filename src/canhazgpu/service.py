"""Local client and lifecycle management for the GPU allocator."""

from __future__ import annotations

import grp
import json
import os
import pwd
import selectors
import signal
import socket
import socketserver
import sqlite3
import stat
import struct
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from contextlib import ExitStack
from dataclasses import asdict, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from .config import Settings
    from .state import SocketScope

DEFAULT_SOCKET = "/run/canhazgpu/control.sock"
_PROTOCOL = 1
_FRAME_LIMIT = 16 * 1024 * 1024
_STARTUP_TIMEOUT = 20.0
_HANDLER_LIMIT = 32
_DRAIN_TIMEOUT_S = 5.0


class ServiceError(RuntimeError):
    """Report a rejected or invalid service operation."""


class ServiceUnavailable(ServiceError):
    """Report that the configured allocator cannot be reached."""


def call(socket_path: str, operation: str, **params: Any) -> Any:
    """Send one request to the host allocator and return the JSON result."""
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
            connection.settimeout(12)
            connection.connect(socket_path)
            envelope = {"version": _PROTOCOL, "operation": operation, "params": params}
            connection.sendall(json.dumps(envelope, allow_nan=False).encode() + b"\n")
            with connection.makefile("rb") as reader:
                line = reader.readline(_FRAME_LIMIT + 1)
    except OSError as exc:
        raise ServiceUnavailable(
            f"Cannot reach canhazgpu-py service at {socket_path}. "
            "Start it with 'canhazgpu-py service start'."
        ) from exc
    if not line:
        raise ServiceUnavailable(
            f"Connection to canhazgpu-py service at {socket_path} closed"
        )
    if len(line) > _FRAME_LIMIT:
        raise ServiceError("Service response exceeded the frame limit")
    try:
        reply = json.loads(line)
        if reply["version"] != _PROTOCOL or not isinstance(reply["ok"], bool):
            raise ValueError("Incompatible service response")
        if not reply["ok"]:
            raise ServiceError(reply["error"])
        return reply["result"]
    except (KeyError, TypeError, ValueError) as exc:
        raise ServiceError("Invalid response from canhazgpu-py service") from exc


def _read_launch(settings: Settings) -> Settings | None:
    from .config import Settings as SettingsModel

    path = Path(settings.launch_path)
    try:
        info = path.lstat()
        if (
            not stat.S_ISREG(info.st_mode)
            or info.st_uid != os.geteuid()
            or info.st_mode & 0o077
        ):
            raise ServiceError(
                f"Launch record must be a private operator-owned file: {path}"
            )
        return SettingsModel(**json.loads(path.read_text()))
    except FileNotFoundError:
        return None
    except (OSError, TypeError, ValueError) as exc:
        raise ServiceError(f"Cannot read service launch record {path}: {exc}") from exc


def _save_launch(settings: Settings) -> None:
    path = Path(settings.launch_path)
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    info = path.parent.stat()
    if info.st_uid != os.geteuid() or info.st_mode & 0o022:
        raise ServiceError(
            f"Launch directory must be operator-owned and protected: {path.parent}"
        )
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as writer:
        staged = Path(writer.name)
        try:
            json.dump(asdict(settings), writer)
            writer.flush()
            os.fsync(writer.fileno())
            os.replace(staged, path)
        finally:
            staged.unlink(missing_ok=True)


def _authority(settings: Settings) -> tuple[object, ...]:
    if settings.backend == "redis":
        return (
            settings.backend,
            settings.redis_host,
            settings.redis_port,
            settings.redis_db,
        )
    return settings.backend, Path(settings.db_path).resolve()


def selected_socket(settings: Settings) -> str:
    """Locate the operator's recorded socket for a default invocation."""
    if settings.socket != DEFAULT_SOCKET:
        return settings.socket
    try:
        saved = _read_launch(settings)
    except ServiceError:
        saved = None
    return saved.socket if saved is not None else settings.socket


def status(settings: Settings, *, socket_explicit: bool = False) -> dict[str, Any]:
    """Report allocator readiness and the selected endpoint."""
    path = settings.socket if socket_explicit else selected_socket(settings)
    try:
        return dict(call(path, "health"))
    except ServiceUnavailable:
        return {"running": False, "socket": path, "initialized": False}


def start(settings: Settings) -> dict[str, Any]:
    """Start the installed service and wait for it to serve requests."""
    settings = replace(
        settings,
        socket=str(Path(settings.socket).absolute()),
        client_socket=(
            str(Path(settings.client_socket).absolute())
            if settings.client_socket
            else None
        ),
        db_path=str(Path(settings.db_path).absolute()),
        launch_path=str(Path(settings.launch_path).absolute()),
        log_path=str(Path(settings.log_path).absolute()) if settings.log_path else None,
    )
    if (
        settings.client_socket is not None
        and Path(settings.client_socket).resolve() == Path(settings.socket).resolve()
    ):
        raise ServiceError("Client socket must be distinct from the admin socket")
    recorded = _read_launch(settings)
    if recorded is not None and _authority(recorded) != _authority(settings):
        raise ServiceError("The launch record belongs to a different backend or pool")
    if settings.foreground:
        return _serve(settings, uuid.uuid4().hex, foreground=True)
    instance = uuid.uuid4().hex
    with (
        Path(settings.log_path).open("a+b")
        if settings.log_path
        else tempfile.TemporaryFile(mode="w+b")
    ) as log:
        log.seek(0, os.SEEK_END)
        log_start = log.tell()
        process = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "canhazgpu.service",
                json.dumps(asdict(settings)),
                instance,
            ],
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=log,
            start_new_session=True,
        )
        try:
            deadline = time.monotonic() + _STARTUP_TIMEOUT
            while time.monotonic() < deadline and process.poll() is None:
                try:
                    health = call(settings.socket, "health")
                    if settings.client_socket is not None:
                        client_health = call(settings.client_socket, "health")
                        if client_health.get("instance") != instance:
                            time.sleep(0.05)
                            continue
                except ServiceError:
                    time.sleep(0.05)
                    continue
                if health.get("instance") == instance:
                    return dict(health)
                time.sleep(0.05)
            log.seek(log_start)
            detail = log.read(4096).decode(errors="replace").strip()
            raise ServiceError(
                detail or f"Service did not become ready at {settings.socket}"
            )
        except BaseException:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            raise


def stop(settings: Settings, *, socket_explicit: bool = False) -> dict[str, Any]:
    """Request shutdown of the selected operator-owned service."""
    path = settings.socket if socket_explicit else selected_socket(settings)
    endpoint = Path(path)
    health = call(path, "health")
    before = endpoint.stat()
    call(path, "stop", instance=health["instance"])
    deadline = time.monotonic() + _STARTUP_TIMEOUT
    while time.monotonic() < deadline:
        try:
            current = endpoint.stat()
        except FileNotFoundError:
            return {"running": False, "socket": path}
        if (current.st_dev, current.st_ino) != (before.st_dev, before.st_ino):
            raise ServiceError("A new service appeared during shutdown")
        time.sleep(0.1)
    raise ServiceError(f"Service did not stop at {path}")


def restart(
    settings: Settings, overrides: dict[str, Any], config_explicit: bool = False
) -> dict[str, Any]:
    """Replay recorded startup settings with the supplied overrides."""
    recorded = _read_launch(settings)
    if recorded is None:
        raise ServiceError(f"No recorded service settings at {settings.launch_path}")
    effective = replace(recorded, **overrides)
    if config_explicit:
        effective = replace(effective, config=settings.config)
    if _authority(recorded) != _authority(effective):
        raise ServiceError("Restart would switch the configured backend or pool")
    if status(recorded, socket_explicit=True)["running"]:
        stop(recorded, socket_explicit=True)
    # The listener can disappear just before the old service releases its guard.
    deadline = time.monotonic() + 2
    while True:
        try:
            return start(effective)
        except ServiceError as exc:
            if "already manages" not in str(exc) or time.monotonic() >= deadline:
                raise
            time.sleep(0.1)


def _prepare_endpoint(endpoint: Path, group: str | None = None) -> None:
    missing = []
    parent_path = endpoint.parent
    while not parent_path.exists():
        missing.append(parent_path)
        parent_path = parent_path.parent
    endpoint.parent.mkdir(parents=True, exist_ok=True, mode=0o750)
    parent = endpoint.parent.stat()
    if parent.st_uid not in {0, os.geteuid()} or parent.st_mode & 0o022:
        raise ServiceError(
            f"Socket directory must be protected from other writers: {endpoint.parent}"
        )
    if group is not None:
        gid = int(group) if group.isdecimal() else grp.getgrnam(group).gr_gid
        directories = missing or (
            [endpoint.parent]
            if parent.st_uid == os.geteuid() and not parent.st_mode & 0o010
            else []
        )
        for directory in directories:
            os.chown(directory, -1, gid)
            directory.chmod(0o750)
    try:
        info = endpoint.lstat()
    except FileNotFoundError:
        return
    if not stat.S_ISSOCK(info.st_mode) or info.st_uid != os.geteuid():
        raise ServiceError(
            f"Refusing to replace a socket path owned elsewhere: {endpoint}"
        )
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as probe:
        probe.settimeout(1)
        try:
            probe.connect(str(endpoint))
        except ConnectionRefusedError:
            endpoint.unlink()
        except OSError as exc:
            raise ServiceError(
                f"Cannot verify socket ownership at {endpoint}: {exc}"
            ) from exc
        else:
            raise ServiceError(
                f"A live service already manages the socket at {endpoint}"
            )


def _apply_socket_permissions(endpoint: Path, group: str | None) -> None:
    if group is not None:
        gid = int(group) if group.isdecimal() else grp.getgrnam(group).gr_gid
        os.chown(endpoint, -1, gid)
    endpoint.chmod(0o660 if group is not None else 0o600)


def _peer_scope(socket_scope: SocketScope, uid: int, owner_uid: int) -> SocketScope:
    return (
        "client" if socket_scope == "client" or uid not in {0, owner_uid} else "admin"
    )


class _BoundedUnixServer(socketserver.ThreadingUnixStreamServer):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self._slots = threading.BoundedSemaphore(_HANDLER_LIMIT)
        self._clients: set[socket.socket] = set()
        self._clients_changed = threading.Condition()
        super().__init__(*args, **kwargs)

    def process_request(
        self, request: socket.socket | tuple[bytes, socket.socket], client_address: Any
    ) -> None:
        if not isinstance(request, socket.socket):
            raise TypeError("Stream socket expected")
        if not self._slots.acquire(blocking=False):
            self.shutdown_request(request)
            return
        with self._clients_changed:
            self._clients.add(request)
        try:
            super().process_request(request, client_address)
        except BaseException:
            self._finished(request)
            raise

    def _finished(self, request: socket.socket) -> None:
        with self._clients_changed:
            self._clients.discard(request)
            self._slots.release()
            self._clients_changed.notify_all()

    def process_request_thread(
        self, request: socket.socket | tuple[bytes, socket.socket], client_address: Any
    ) -> None:
        if not isinstance(request, socket.socket):
            raise TypeError("Stream socket expected")
        try:
            super().process_request_thread(request, client_address)
        finally:
            self._finished(request)

    def drain(self) -> None:
        deadline = time.monotonic() + _DRAIN_TIMEOUT_S
        with self._clients_changed:
            while self._clients and (remaining := deadline - time.monotonic()) > 0:
                self._clients_changed.wait(remaining)
            for connection in self._clients:
                try:
                    connection.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
        self.server_close()


def _serve(
    settings: Settings, instance: str, *, foreground: bool = False
) -> dict[str, Any]:
    from .pools import PoolSignals
    from .reservations import Engine
    from .state import Peer, SQLiteStore, Store, boot_id, proc_start

    endpoint = Path(settings.socket)
    client_endpoint = (
        Path(settings.client_socket) if settings.client_socket is not None else None
    )
    if client_endpoint is not None and client_endpoint.resolve() == endpoint.resolve():
        raise ServiceError("Client socket must be distinct from the admin socket")
    stopping = threading.Event()
    dispatch_lock = threading.RLock()
    owner_uid = os.geteuid()
    boot = boot_id()
    os.umask(0o077)
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as guard:
        try:
            # A distinct pathname and database still belong to the same host allocator.
            guard.bind("\0canhazgpu.allocator.v1")
        except OSError as exc:
            raise ServiceError(
                "A live canhazgpu-py service already manages this host"
            ) from exc
        store: Store
        if settings.backend == "redis":
            try:
                from .redis_store import RedisStore
            except ModuleNotFoundError as exc:
                if exc.name != "redis":
                    raise
                raise ServiceError(
                    "Install the canhazgpu-py[redis] extra for the Redis backend"
                ) from exc

            store = RedisStore(
                settings.redis_host, settings.redis_port, settings.redis_db
            )
        else:
            database = Path(settings.db_path)
            database.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            if database.is_symlink():
                raise ServiceError(f"Database path must be a regular file: {database}")
            store = SQLiteStore(database)
        signals = PoolSignals(
            store,
            instance=instance,
            publish_lock=dispatch_lock,
            memory_threshold=settings.memory_threshold,
            observation_ttl_s=0.25,
        )
        engine = Engine(store, settings.memory_threshold, signals=signals)
        engine.tick()

        def reconcile_pool() -> None:
            last_error = None
            while not stopping.is_set():
                try:
                    engine.tick()
                    if not stopping.is_set():
                        signals.reconcile(stopping.is_set)
                except (RuntimeError, OSError, sqlite3.Error) as exc:
                    if str(exc) != last_error:
                        last_error = str(exc)
                        print(
                            f"Pool reconciliation: {exc}", file=sys.stderr, flush=True
                        )
                else:
                    last_error = None
                stopping.wait(0.25)

        def _make_handler(
            socket_scope: SocketScope,
        ) -> type[socketserver.StreamRequestHandler]:
            class Handler(socketserver.StreamRequestHandler):
                """Read a bounded request with kernel-supplied caller credentials."""

                def handle(self) -> None:
                    self.connection.settimeout(2)
                    method = ""
                    params: dict[str, Any] = {}
                    peer: Peer | None = None
                    try:
                        line = self.rfile.readline(_FRAME_LIMIT + 1)
                        if not line:
                            return
                        if len(line) > _FRAME_LIMIT:
                            raise ServiceError("Request exceeded the frame limit")
                        pid, uid, _ = struct.unpack(
                            "3i",
                            self.connection.getsockopt(
                                socket.SOL_SOCKET, socket.SO_PEERCRED, 12
                            ),
                        )
                        peer_scope = _peer_scope(socket_scope, uid, owner_uid)
                        envelope = json.loads(line)
                        method, params = envelope["operation"], envelope["params"]
                        if (
                            envelope["version"] != _PROTOCOL
                            or not isinstance(method, str)
                            or not isinstance(params, dict)
                        ):
                            raise ServiceError("Invalid request or protocol version")
                        if method == "health":
                            result: Any = {
                                "running": True,
                                "initialized": store.snapshot().pool is not None,
                                "socket": settings.socket,
                                "client_socket": settings.client_socket,
                                "socket_scope": peer_scope,
                                "backend": settings.backend,
                                "redis_host": settings.redis_host,
                                "redis_port": settings.redis_port,
                                "redis_db": settings.redis_db,
                                "instance": instance,
                            }
                        elif method == "stop":
                            if (
                                peer_scope != "admin"
                                or uid not in {0, owner_uid}
                                or params.get("instance") != instance
                            ):
                                raise ServiceError(
                                    "Operator authorization and matching instance required"
                                )
                            engine.shutdown()
                            stopping.set()
                            result = {"stopping": True}
                        elif stopping.is_set():
                            raise ServiceError("Service is stopping")
                        else:
                            operator_operation = method in {
                                "admin",
                                "pool_create",
                                "pool_start",
                                "pool_set",
                                "pool_stop",
                                "pool_delete",
                                "pool_pin",
                                "pool_unpin",
                                "fence",
                                "unfence",
                                "verify_grant",
                            }
                            if (
                                peer_scope == "admin"
                                and operator_operation
                                and uid not in {0, owner_uid}
                            ):
                                raise ServiceError(
                                    f"Operator authorization required for {method}"
                                )
                            process_start = proc_start(pid)
                            if process_start is None:
                                raise ServiceError(
                                    "Cannot establish caller process identity"
                                )
                            try:
                                user = pwd.getpwuid(uid).pw_name
                            except KeyError:
                                user = str(uid)
                            if method == "acquire":
                                method = "claim"
                            peer = Peer(uid, pid, process_start, boot, user)
                            result = engine.dispatch(
                                method,
                                params,
                                peer,
                                socket_scope=peer_scope,
                            )
                            if method == "claim" and stopping.is_set():
                                engine.dispatch(
                                    "cancel",
                                    {"request_id": params.get("request_id")},
                                    peer,
                                )
                                result = {
                                    "state": "stopping",
                                    "ids": [],
                                    "uuids": [],
                                    "grant": "",
                                }
                        reply = {"version": _PROTOCOL, "ok": True, "result": result}
                    except (
                        RuntimeError,
                        ValueError,
                        TypeError,
                        KeyError,
                        OSError,
                        sqlite3.Error,
                    ) as exc:
                        reply = {"version": _PROTOCOL, "ok": False, "error": str(exc)}
                    try:
                        self.wfile.write(
                            json.dumps(reply, allow_nan=False).encode() + b"\n"
                        )
                    except OSError:
                        if method == "claim" and peer is not None:
                            try:
                                engine.dispatch(
                                    "cancel",
                                    {"request_id": params.get("request_id")},
                                    peer,
                                )
                            except (RuntimeError, OSError) as exc:
                                print(
                                    f"Unacknowledged claim cleanup failed: {exc}",
                                    file=sys.stderr,
                                    flush=True,
                                )

            return Handler

        admin_group = None if client_endpoint is not None else settings.group
        _prepare_endpoint(endpoint, admin_group)
        if client_endpoint is not None:
            _prepare_endpoint(client_endpoint, settings.client_group or settings.group)

        bound_sockets: list[tuple[Path, int]] = []
        maintenance: threading.Thread | None = None
        servers: list[_BoundedUnixServer] = []
        with ExitStack() as stack:
            try:
                admin_server = stack.enter_context(
                    _BoundedUnixServer(
                        str(endpoint), _make_handler("admin"), bind_and_activate=False
                    )
                )
                admin_server.server_bind()
                bound_sockets.append((endpoint, endpoint.lstat().st_ino))
                # In dual-socket mode the admin socket remains operator-only (0600)
                # while --group / --client-group grants group access to the client socket.
                admin_group = None if client_endpoint is not None else settings.group
                _apply_socket_permissions(endpoint, admin_group)

                servers = [admin_server]
                if client_endpoint is not None:
                    client_server = stack.enter_context(
                        _BoundedUnixServer(
                            str(client_endpoint),
                            _make_handler("client"),
                            bind_and_activate=False,
                        )
                    )
                    client_server.server_bind()
                    bound_sockets.append(
                        (client_endpoint, client_endpoint.lstat().st_ino)
                    )
                    effective_client_group = (
                        settings.client_group
                        if settings.client_group is not None
                        else settings.group
                    )
                    _apply_socket_permissions(client_endpoint, effective_client_group)
                    servers.append(client_server)

                _save_launch(settings)
                for server in servers:
                    server.server_activate()
                    server.timeout = 0.0

                def request_shutdown(_number: int, _frame: object) -> None:
                    stopping.set()

                signal.signal(signal.SIGTERM, request_shutdown)
                signal.signal(signal.SIGINT, request_shutdown)
                maintenance = threading.Thread(
                    target=reconcile_pool, name="pool-signals"
                )
                maintenance.start()
                if foreground:
                    endpoints_desc = settings.socket
                    if settings.client_socket is not None:
                        endpoints_desc += f" (client: {settings.client_socket})"
                    print(
                        f"canhazgpu-py service listening on {endpoints_desc}",
                        flush=True,
                    )
                with selectors.DefaultSelector() as selector:
                    for server in servers:
                        selector.register(server, selectors.EVENT_READ)
                    while not stopping.is_set():
                        for key, _ in selector.select(timeout=0.25):
                            ready_server = cast(
                                socketserver.ThreadingUnixStreamServer, key.fileobj
                            )
                            ready_server.handle_request()
                with dispatch_lock:
                    engine.shutdown()
            finally:
                try:
                    stopping.set()
                    for server in servers:
                        server.drain()
                    if maintenance is not None:
                        maintenance.join()
                    signals.close()
                finally:
                    # Unlink the client socket before the admin socket so stop()
                    # observing the admin socket disappear knows both are gone.
                    for path, expected_ino in reversed(bound_sockets):
                        try:
                            if path.lstat().st_ino == expected_ino:
                                path.unlink()
                        except FileNotFoundError:
                            pass
    return {"running": False, "socket": settings.socket}


if __name__ == "__main__":
    from .config import Settings

    try:
        _serve(Settings(**json.loads(sys.argv[1])), sys.argv[2])
    except (
        RuntimeError,
        OSError,
        ValueError,
        TypeError,
        KeyError,
        sqlite3.Error,
    ) as error:
        sys.exit(str(error))
