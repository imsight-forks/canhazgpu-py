"""Exercise CUDA signal ownership with a driver that runs on the CPU."""

from __future__ import annotations

import ctypes
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from typing import TYPE_CHECKING
from uuid import UUID

import pytest

from canhazgpu import vram
from canhazgpu.vram import SignalError, SignalManager

if TYPE_CHECKING:
    from _ctypes import _CArgObject

GPU_A = "GPU-44d26150-d5f8-4498-9ead-a3264c3b322a"
GPU_B = "GPU-816c123f-8ffc-411a-aeb5-b7cce457cbec"
GPU_MISSING = "GPU-03f4f835-785c-401f-9d15-094585837605"
SEGMENT = 2 * 1024**2


class DriverFunction:
    def __init__(self, implementation: Callable[..., int]) -> None:
        self.implementation = implementation
        self.argtypes: list[type] | None = None
        self.restype: type | None = None

    def __call__(self, *arguments: object) -> int:
        assert self.argtypes is not None and len(self.argtypes) == len(arguments)
        assert self.restype is ctypes.c_int
        return self.implementation(*arguments)


class FakeDriver:
    def __init__(self) -> None:
        # Distinct CUDA ordinals and CUdevice values, in reverse GPU order.
        self.devices = {42: GPU_B, 17: GPU_A}
        self.capacity = 8 * SEGMENT
        self.handles = {9000: 17}  # Independently owned and never returned by create.
        self.create_devices: list[int] = []
        self.release_attempts: list[int] = []
        self.fail_at_create: int | None = None
        self.fail_release: set[int] = set()
        self.before_create: Callable[[int], None] = lambda device: None
        self.functions = {
            "cuInit": DriverFunction(lambda flags: 0),
            "cuDeviceGetCount": DriverFunction(self.device_count),
            "cuDeviceGet": DriverFunction(self.get_device),
            "cuDeviceGetUuid_v2": DriverFunction(self.get_uuid),
            "cuDeviceTotalMem_v2": DriverFunction(self.total_memory),
            "cuMemGetAllocationGranularity": DriverFunction(self.granularity),
            "cuMemCreate": DriverFunction(self.create),
            "cuMemRelease": DriverFunction(self.release),
        }

    def __getitem__(self, name: str) -> DriverFunction:
        try:
            return self.functions[name]
        except KeyError as exc:
            raise AttributeError(name) from exc

    def device_count(self, output: _CArgObject) -> int:
        ctypes.cast(output, ctypes.POINTER(ctypes.c_int))[0] = len(self.devices)
        return 0

    def get_device(self, output: _CArgObject, ordinal: int) -> int:
        ctypes.cast(output, ctypes.POINTER(ctypes.c_int))[0] = tuple(self.devices)[
            ordinal
        ]
        return 0

    def get_uuid(self, output: _CArgObject, device: int) -> int:
        output_bytes = ctypes.cast(output, ctypes.POINTER(ctypes.c_ubyte))
        uuid_bytes = UUID(self.devices[device].removeprefix("GPU-")).bytes
        for index, byte in enumerate(uuid_bytes):
            output_bytes[index] = byte
        return 0

    def total_memory(self, output: _CArgObject, device: int) -> int:
        assert device in self.devices
        ctypes.cast(output, ctypes.POINTER(ctypes.c_size_t))[0] = self.capacity
        return 0

    def granularity(
        self, output: _CArgObject, properties: _CArgObject, option: int
    ) -> int:
        assert self.device_from_properties(properties) in self.devices
        assert option == 0
        ctypes.cast(output, ctypes.POINTER(ctypes.c_size_t))[0] = SEGMENT
        return 0

    def create(
        self, output: _CArgObject, size: int, properties: _CArgObject, flags: int
    ) -> int:
        assert flags == 0
        assert size == SEGMENT
        device = self.device_from_properties(properties)
        self.before_create(device)
        self.create_devices.append(device)
        handle = len(self.create_devices)
        if handle == self.fail_at_create:
            return 2  # CUDA_ERROR_OUT_OF_MEMORY
        self.handles[handle] = device
        ctypes.cast(output, ctypes.POINTER(ctypes.c_uint64))[0] = handle
        return 0

    def release(self, handle: int) -> int:
        self.release_attempts.append(handle)
        assert handle != 9000
        if handle in self.fail_release:
            return 400  # CUDA_ERROR_INVALID_HANDLE
        del self.handles[handle]
        return 0

    @staticmethod
    def device_from_properties(properties: _CArgObject) -> int:
        props = ctypes.cast(
            properties, ctypes.POINTER(vram._AllocationProperties)
        ).contents
        assert ctypes.sizeof(props) == 32
        assert props.type == props.location.type == 1
        assert not props.requested_handle_types
        assert not props.win32_handle_metadata
        assert bytes(props.flags) == b"\x00" * 8
        return int(props.location.id)


@pytest.fixture
def driver(monkeypatch: pytest.MonkeyPatch) -> FakeDriver:
    fake = FakeDriver()

    def load(path: str) -> FakeDriver:
        assert path == "libcuda.so.1"
        return fake

    monkeypatch.setattr(ctypes, "CDLL", load)
    return fake


def test_zero_signal_and_fake_provider_do_not_load_cuda(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unexpected_load(path: str) -> None:
        pytest.fail(f"Loaded {path} without a nonzero NVIDIA signal")

    monkeypatch.setattr(ctypes, "CDLL", unexpected_load)
    manager = SignalManager()
    assert manager.resize("nvidia", GPU_A, 0) == 0
    assert manager.resize("amd", "amd-0", 0) == 0
    with pytest.raises(SignalError, match="unsupported.*amd"):
        manager.resize("amd", "amd-0", 1)
    assert manager.resize("fake", "fake:0", 17) == 17
    assert manager.resize("fake", "fake:1", 52) == 52
    assert manager.resize("fake", "fake:0", 9) == 9
    assert manager.resize("fake", "fake:1", 0) == 0
    assert manager.actual("fake", "fake:0") == 9
    assert manager.actual("fake", "fake:1") == 0
    assert manager.owned() == {("fake", "fake:0"): 9}


def test_libcuda_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    def missing_library(path: str) -> None:
        raise OSError(f"No such library {path}")

    monkeypatch.setattr(ctypes, "CDLL", missing_library)
    manager = SignalManager()
    with pytest.raises(SignalError, match="CUDA driver library .* unavailable"):
        manager.resize("nvidia", GPU_A, 1)
    assert manager.owned() == {}
    assert manager.resize("nvidia", GPU_A, 0) == 0


def test_virtual_memory_management_unavailable(driver: FakeDriver) -> None:
    del driver.functions["cuMemCreate"]
    manager = SignalManager()
    with pytest.raises(
        SignalError, match="Installed CUDA driver does not provide cuMemCreate"
    ):
        manager.resize("nvidia", GPU_A, 1)
    assert manager.actual("nvidia", GPU_A) == 0


def test_mismatch_never_allocates(driver: FakeDriver) -> None:
    manager = SignalManager()
    with pytest.raises(SignalError, match="missing from CUDA visibility"):
        manager.resize("nvidia", GPU_MISSING, 1)
    assert driver.create_devices == []
    assert manager.owned() == {}


def test_resize_rounds_and_releases_only_owned_handles(driver: FakeDriver) -> None:
    manager = SignalManager()
    assert manager.resize("nvidia", GPU_A, 1) == SEGMENT
    assert manager.resize("nvidia", GPU_B, SEGMENT) == SEGMENT
    assert manager.resize("nvidia", GPU_A, SEGMENT) == SEGMENT
    assert manager.resize("nvidia", GPU_A, 2 * SEGMENT + 1) == 3 * SEGMENT
    assert driver.create_devices == [17, 42, 17, 17]
    assert manager.resize("nvidia", GPU_A, 2 * SEGMENT) == 2 * SEGMENT
    assert driver.release_attempts == [4]
    assert manager.resize("nvidia", GPU_A, 2 * SEGMENT + 1) == 3 * SEGMENT
    assert manager.resize("nvidia", GPU_A, 0) == 0
    assert driver.release_attempts == [4, 5, 3, 1]
    assert driver.handles == {9000: 17, 2: 42}
    assert manager.owned() == {("nvidia", GPU_B): SEGMENT}
    assert manager.resize("nvidia", GPU_B, 0) == 0
    assert driver.handles == {9000: 17}


def test_target_above_device_capacity_preserves_existing_signal(
    driver: FakeDriver,
) -> None:
    manager = SignalManager()
    assert manager.resize("nvidia", GPU_A, 1) == SEGMENT
    with pytest.raises(SignalError, match="exceeds the capacity"):
        manager.resize("nvidia", GPU_A, driver.capacity + 1)
    assert driver.create_devices == [17]
    assert driver.release_attempts == []
    assert manager.actual("nvidia", GPU_A) == SEGMENT


def test_allocation_failure_releases_new_segments_and_retains_previous_signal(
    driver: FakeDriver,
) -> None:
    manager = SignalManager()
    assert manager.resize("nvidia", GPU_A, SEGMENT) == SEGMENT
    driver.fail_at_create = 4
    with pytest.raises(SignalError, match="cuMemCreate failed"):
        manager.resize("nvidia", GPU_A, 4 * SEGMENT)
    assert driver.release_attempts == [3, 2]
    assert driver.handles == {1: 17, 9000: 17}
    assert manager.actual("nvidia", GPU_A) == SEGMENT


def test_rollback_and_disable_failures_keep_handles_for_retry(
    driver: FakeDriver,
) -> None:
    manager = SignalManager()
    assert manager.resize("nvidia", GPU_A, SEGMENT) == SEGMENT
    driver.fail_at_create = 4
    driver.fail_release.add(3)
    with pytest.raises(
        SignalError, match="cuMemCreate failed.*rollback failed.*cuMemRelease"
    ):
        manager.resize("nvidia", GPU_A, 4 * SEGMENT)
    assert driver.release_attempts == [3, 2]
    assert driver.handles == {1: 17, 3: 17, 9000: 17}
    assert manager.actual("nvidia", GPU_A) == 2 * SEGMENT
    with pytest.raises(SignalError, match="cuMemRelease failed"):
        manager.resize("nvidia", GPU_A, 0)
    assert driver.handles == {3: 17, 9000: 17}
    assert manager.owned() == {("nvidia", GPU_A): SEGMENT}
    driver.fail_release.clear()
    assert manager.resize("nvidia", GPU_A, 0) == 0
    assert driver.handles == {9000: 17}


def test_concurrent_resize_serializes_only_same_device(driver: FakeDriver) -> None:
    manager = SignalManager()
    entered = Event()
    unblock = Event()

    def wait_for_signal(device: int) -> None:
        if device == 17 and not entered.is_set():
            entered.set()
            assert unblock.wait(5)

    driver.before_create = wait_for_signal
    same_device_started = Event()

    def supersede() -> int:
        same_device_started.set()
        return manager.resize("nvidia", GPU_A, 0)

    with ThreadPoolExecutor(max_workers=3) as executor:
        growing = executor.submit(manager.resize, "nvidia", GPU_A, SEGMENT)
        try:
            assert entered.wait(2)
            replacement = executor.submit(supersede)
            assert same_device_started.wait(2)
            snapshot = executor.submit(manager.actual, "nvidia", GPU_A)
            assert snapshot.result(timeout=2) == 0
            different = executor.submit(manager.resize, "nvidia", GPU_B, SEGMENT)
            assert different.result(timeout=2) == SEGMENT
            assert not replacement.done()
        finally:
            unblock.set()
        assert growing.result(timeout=2) == SEGMENT
        assert replacement.result(timeout=2) == 0

    assert manager.owned() == {("nvidia", GPU_B): SEGMENT}
    assert manager.resize("nvidia", GPU_B, 0) == 0
    assert driver.handles == {9000: 17}


def test_pause_and_restore_release_and_recreate_cuda_handles(
    driver: FakeDriver,
) -> None:
    manager = SignalManager()
    assert manager.resize("nvidia", GPU_A, 2 * SEGMENT) == 2 * SEGMENT
    assert manager.resize("nvidia", GPU_B, SEGMENT) == SEGMENT
    assert manager.pause("nvidia", GPU_A) == 2 * SEGMENT
    assert manager.actual("nvidia", GPU_A) == 0
    assert manager.actual("nvidia", GPU_B) == SEGMENT
    assert driver.handles == {9000: 17, 3: 42}
    # Pausing an already-paused device is an idempotent no-op.
    assert manager.pause("nvidia", GPU_A) == 0
    # Restore re-allocates GPU_A cleanly.
    assert manager.restore("nvidia", GPU_A, 2 * SEGMENT) == 2 * SEGMENT
    assert manager.actual("nvidia", GPU_A) == 2 * SEGMENT
    assert manager.pause("nvidia", GPU_A) == 2 * SEGMENT
    assert manager.pause("nvidia", GPU_B) == SEGMENT
    assert driver.handles == {9000: 17}


def test_pause_without_allocation_never_loads_cuda(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unexpected_load(path: str) -> None:
        pytest.fail(f"Loaded {path} during pause of unallocated GPU")

    monkeypatch.setattr(ctypes, "CDLL", unexpected_load)
    manager = SignalManager()
    assert manager.pause("nvidia", GPU_A) == 0
    assert manager.restore("fake", "fake:0", 64) == 64
    assert manager.pause("fake", "fake:0") == 64
    assert manager.actual("fake", "fake:0") == 0
