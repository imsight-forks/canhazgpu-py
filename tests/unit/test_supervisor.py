"""Exercise retries when a job exits during allocator shutdown."""

import pytest

from canhazgpu import supervisor
from canhazgpu.service import ServiceError


def test_exit_replays_after_service_shutdown(monkeypatch: pytest.MonkeyPatch) -> None:
    attempts: list[str] = []

    def complete(_socket: str, _operation: str, *, grant: str) -> dict[str, bool]:
        attempts.append(grant)
        if len(attempts) == 1:
            raise ServiceError("Service is stopping")
        return {"active": False}

    monkeypatch.setattr(supervisor, "call", complete)
    monkeypatch.setattr(supervisor, "_RETRY", 0)
    supervisor._report_exit("/unused", "finished")
    assert attempts == ["finished", "finished"]
