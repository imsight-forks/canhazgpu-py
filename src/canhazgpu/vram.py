"""Own the per-device VRAM handles used to signal reservation availability."""

from __future__ import annotations

import ctypes
from collections.abc import Callable
from dataclasses import dataclass, field
from threading import Lock
from typing import Protocol
from uuid import UUID

from .state import MAX_SIGNAL_BYTES

_PINNED_MEMORY = 1
_DEVICE_MEMORY = 1
_MINIMUM_GRANULARITY = 0
_CUDA_LIBRARY = "libcuda.so.1"


class SignalError(RuntimeError):
    """The signal could not be resized to the requested byte count."""


class SignalAllocator(Protocol):
    """Adjust and inspect the live allocations owned by the service."""

    def resize(
        self,
        provider: str,
        identity: str,
        requested_bytes: int,
        *,
        expected_epoch: int | None = None,
    ) -> int:
        """Resize an allocation and return the resulting owned bytes."""
        ...

    def epoch(self, provider: str, identity: str) -> int:
        """Return the current mutation generation for a physical device."""
        ...

    def invalidate(self, provider: str, identity: str) -> int:
        """Invalidate queued growth and return the new mutation generation."""
        ...

    def actual(self, provider: str, identity: str) -> int:
        """Return tracked bytes for one device without waiting for driver I/O."""
        ...

    def owned(self) -> dict[tuple[str, str], int]:
        """Return the positive owned byte count for each device."""
        ...


class _MemoryLocation(ctypes.Structure):
    _fields_ = [("type", ctypes.c_int), ("id", ctypes.c_int)]


class _AllocationProperties(ctypes.Structure):
    _fields_ = [
        ("type", ctypes.c_int),
        ("requested_handle_types", ctypes.c_int),
        ("location", _MemoryLocation),
        ("win32_handle_metadata", ctypes.c_void_p),
        ("flags", ctypes.c_ubyte * 8),
    ]


_DeviceUUID = ctypes.c_ubyte * 16


def _check(result: int, operation: str) -> None:
    if result:
        raise SignalError(f"CUDA {operation} failed with driver error {result}")


@dataclass(frozen=True)
class _NvidiaDevice:
    driver: _NvidiaDriver
    properties: _AllocationProperties
    granularity: int
    capacity: int

    def allocate(self) -> int:
        handle = ctypes.c_uint64()
        _check(
            self.driver.create(
                ctypes.byref(handle), self.granularity, ctypes.byref(self.properties), 0
            ),
            "cuMemCreate",
        )
        return handle.value

    def release(self, handle: int) -> None:
        _check(self.driver.release(handle), "cuMemRelease")


class _NvidiaDriver:
    def __init__(self) -> None:
        try:
            self._library = ctypes.CDLL(_CUDA_LIBRARY)
        except OSError as exc:
            raise SignalError(
                f"CUDA driver library {_CUDA_LIBRARY} unavailable: {exc}"
            ) from exc

        initialize = self._bind("cuInit", ctypes.c_uint)
        self.device_count = self._bind("cuDeviceGetCount", ctypes.POINTER(ctypes.c_int))
        self.get_device = self._bind(
            "cuDeviceGet", ctypes.POINTER(ctypes.c_int), ctypes.c_int
        )
        self.uuid = self._bind(
            "cuDeviceGetUuid_v2", ctypes.POINTER(_DeviceUUID), ctypes.c_int
        )
        self.total_memory = self._bind(
            "cuDeviceTotalMem_v2", ctypes.POINTER(ctypes.c_size_t), ctypes.c_int
        )
        self.granularity = self._bind(
            "cuMemGetAllocationGranularity",
            ctypes.POINTER(ctypes.c_size_t),
            ctypes.POINTER(_AllocationProperties),
            ctypes.c_int,
        )
        self.create = self._bind(
            "cuMemCreate",
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.c_size_t,
            ctypes.POINTER(_AllocationProperties),
            ctypes.c_ulonglong,
        )
        self.release = self._bind("cuMemRelease", ctypes.c_uint64)
        _check(initialize(0), "cuInit")

    def _bind(self, name: str, *arguments: type) -> Callable[..., int]:
        try:
            function = self._library[name]
        except AttributeError as exc:
            raise SignalError(f"Installed CUDA driver does not provide {name}") from exc
        function.argtypes = list(arguments)
        function.restype = ctypes.c_int
        return function

    def device(self, identity: str) -> _NvidiaDevice:
        try:
            expected = UUID(identity.removeprefix("GPU-")).bytes
        except ValueError as exc:
            raise SignalError(f"Invalid physical NVIDIA GPU UUID {identity!r}") from exc
        count = ctypes.c_int()
        _check(self.device_count(ctypes.byref(count)), "cuDeviceGetCount")
        for ordinal in range(count.value):
            device = ctypes.c_int()
            _check(self.get_device(ctypes.byref(device), ordinal), "cuDeviceGet")
            actual = _DeviceUUID()
            _check(self.uuid(ctypes.byref(actual), device.value), "cuDeviceGetUuid_v2")
            if bytes(actual) == expected:
                return self._get_properties(device.value)
        raise SignalError(
            f"Physical NVIDIA GPU {identity} is missing from CUDA visibility"
        )

    def _get_properties(self, device: int) -> _NvidiaDevice:
        properties = _AllocationProperties(
            type=_PINNED_MEMORY, location=_MemoryLocation(_DEVICE_MEMORY, device)
        )
        granularity = ctypes.c_size_t()
        _check(
            self.granularity(
                ctypes.byref(granularity),
                ctypes.byref(properties),
                _MINIMUM_GRANULARITY,
            ),
            "cuMemGetAllocationGranularity",
        )
        if granularity.value <= 0:
            raise SignalError("CUDA returned an invalid allocation granularity")
        capacity = ctypes.c_size_t()
        _check(self.total_memory(ctypes.byref(capacity), device), "cuDeviceTotalMem_v2")
        return _NvidiaDevice(self, properties, granularity.value, capacity.value)


@dataclass
class _OwnedAllocation:
    lock: Lock = field(default_factory=Lock)
    device: _NvidiaDevice | None = None
    handles: list[int] = field(default_factory=list)
    size: int = 0
    epoch: int = 0


class SignalManager:
    """Track process-local VRAM allocations by provider and physical identity.

    NVIDIA uses the CUDA driver lazily. The fake provider keeps an in-memory
    count that matches the requested bytes. Calls for one identity are
    serialized and can run concurrently with calls for other identities.
    """

    def __init__(self) -> None:
        self._driver: _NvidiaDriver | None = None
        self._driver_lock = Lock()
        self._state_lock = Lock()
        self._allocations: dict[tuple[str, str], _OwnedAllocation] = {}

    def epoch(self, provider: str, identity: str) -> int:
        """Return the device generation without waiting for native operations.

        Parameters
        ----------
        provider, identity
            Provider and physical device identity.

        Returns
        -------
        int
            Current generation, initially zero.
        """
        with self._state_lock:
            allocation = self._allocations.setdefault(
                (provider, identity), _OwnedAllocation()
            )
            return allocation.epoch

    def invalidate(self, provider: str, identity: str) -> int:
        """Invalidate pending growth without waiting for native operations.

        Parameters
        ----------
        provider, identity
            Provider and physical device identity.

        Returns
        -------
        int
            New monotonically increasing generation.
        """
        with self._state_lock:
            allocation = self._allocations.setdefault(
                (provider, identity), _OwnedAllocation()
            )
            allocation.epoch += 1
            return allocation.epoch

    def resize(
        self,
        provider: str,
        identity: str,
        requested_bytes: int,
        *,
        expected_epoch: int | None = None,
    ) -> int:
        """Adjust the owned allocation for one physical GPU.

        Parameters
        ----------
        provider : str
            GPU provider name.
        identity : str
            Stable physical device identifier supplied by the provider.
        requested_bytes : int
            Minimum signal size in bytes. Zero releases the owned allocation.
        expected_epoch : int | None
            Only grow if this device generation is still current.

        Returns
        -------
        int
            Bytes held after the operation, rounded up to the device's
            allocation granularity when using CUDA.

        Raises
        ------
        SignalError
            The size is unsupported or a driver operation failed. Any
            handles still owned are retained and visible through `actual`.
        """
        if (
            type(requested_bytes) is not int
            or not 0 <= requested_bytes <= MAX_SIGNAL_BYTES
        ):
            raise SignalError("Signal size must be a nonnegative byte count in range")
        if provider not in {"fake", "nvidia"}:
            if requested_bytes:
                raise SignalError(
                    f"VRAM signaling is unsupported for provider {provider!r}"
                )
            return 0

        key = (provider, identity)
        with self._state_lock:
            allocation = self._allocations.get(key)
            if allocation is None:
                allocation = _OwnedAllocation()
                self._allocations[key] = allocation

        with allocation.lock:
            if (
                requested_bytes
                and expected_epoch is not None
                and allocation.epoch != expected_epoch
            ):
                return allocation.size
            if provider == "fake":
                self._set_size(allocation, requested_bytes)
            else:
                self._resize_nvidia(allocation, identity, requested_bytes)
            if (
                requested_bytes
                and expected_epoch is not None
                and allocation.epoch != expected_epoch
            ):
                if provider == "fake":
                    self._set_size(allocation, 0)
                else:
                    self._resize_nvidia(allocation, identity, 0)
            return allocation.size

    def pause(self, provider: str, identity: str) -> int:
        """Release any held signal on one physical GPU and return its prior size.

        Parameters
        ----------
        provider : str
            GPU provider name.
        identity : str
            Canonical physical GPU UUID.

        Returns
        -------
        int
            Bytes previously held on this device before pausing, or ``0`` if no
            signal was active.

        Raises
        ------
        SignalError
            Releasing the underlying CUDA allocation failed.
        """
        key = (provider, identity)
        with self._state_lock:
            allocation = self._allocations.get(key)
            if allocation is None:
                return 0
        with allocation.lock:
            previous = allocation.size
            if previous == 0:
                return 0
            if provider == "fake":
                self._set_size(allocation, 0)
            else:
                self._resize_nvidia(allocation, identity, 0)
            return previous

    def restore(self, provider: str, identity: str, requested_bytes: int) -> int:
        """Re-establish a paused VRAM signal on one physical GPU.

        Parameters
        ----------
        provider : str
            GPU provider name.
        identity : str
            Canonical physical GPU UUID.
        requested_bytes : int
            Target signal size in bytes.

        Returns
        -------
        int
            Bytes held after restoring the signal.
        """
        return self.resize(provider, identity, requested_bytes)

    def actual(self, provider: str, identity: str) -> int:
        """Return the tracked bytes for one device without waiting for CUDA."""
        with self._state_lock:
            allocation = self._allocations.get((provider, identity))
            return allocation.size if allocation is not None else 0

    def owned(self) -> dict[tuple[str, str], int]:
        """Return a snapshot of devices for which the manager holds bytes."""
        with self._state_lock:
            return {
                key: value.size
                for key, value in self._allocations.items()
                if value.size
            }

    def _set_size(self, allocation: _OwnedAllocation, size: int) -> None:
        with self._state_lock:
            allocation.size = size

    def _get_driver(self) -> _NvidiaDriver:
        with self._driver_lock:
            if self._driver is None:
                self._driver = _NvidiaDriver()
            return self._driver

    def _resize_nvidia(
        self, allocation: _OwnedAllocation, identity: str, requested_bytes: int
    ) -> None:
        device = allocation.device
        if device is None:
            if requested_bytes == 0:
                return
            device = self._get_driver().device(identity)
            allocation.device = device

        prior_count = len(allocation.handles)
        target_count = (requested_bytes + device.granularity - 1) // device.granularity
        try:
            if target_count < prior_count:
                self._release_after(allocation, device, target_count)
            elif target_count > prior_count:
                if target_count * device.granularity > min(
                    device.capacity, MAX_SIGNAL_BYTES
                ):
                    raise SignalError(
                        f"Requested signal exceeds the capacity of NVIDIA GPU {identity}"
                    )
                try:
                    for _ in range(prior_count, target_count):
                        allocation.handles.append(device.allocate())
                        self._set_size(
                            allocation, len(allocation.handles) * device.granularity
                        )
                except SignalError as exc:
                    try:
                        self._release_after(allocation, device, prior_count)
                    except SignalError as rollback:
                        raise SignalError(
                            f"{exc}. Signal growth rollback failed: {rollback}"
                        ) from exc
                    raise
        finally:
            if not allocation.handles:
                allocation.device = None

    def _release_after(
        self, allocation: _OwnedAllocation, device: _NvidiaDevice, retain: int
    ) -> None:
        first_failure: SignalError | None = None
        for index in range(len(allocation.handles) - 1, retain - 1, -1):
            try:
                device.release(allocation.handles[index])
            except SignalError as exc:
                if first_failure is None:
                    first_failure = exc
            else:
                allocation.handles.pop(index)
                self._set_size(allocation, len(allocation.handles) * device.granularity)
        if first_failure is not None:
            raise first_failure
