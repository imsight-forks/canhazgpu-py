"""Verify the pool command surface, configuration, and readiness output."""

import json
import subprocess
import sys
from pathlib import Path

import pytest
from click.testing import CliRunner

from canhazgpu import cli as command
from canhazgpu.config import parse_signal_bytes
from canhazgpu.pools import PoolStatus
from canhazgpu.state import MAX_SIGNAL_BYTES


@pytest.fixture(autouse=True)
def isolated_settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Resolve configuration only from the fixture's own files and flags."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)


@pytest.fixture
def snapshot() -> PoolStatus:
    """Provide a starting pool waiting for its member's signal."""
    return {
        "phase": "starting",
        "desired_state": "active",
        "revision": 2,
        "requested_signal_bytes": 536870912,
        "gpus": 1,
        "provider": "fake",
        "draining_reservations": 0,
        "cleanup_errors": [],
        "devices": [
            {
                "gpu_id": 0,
                "uuid": "fake-0",
                "actual_signal_bytes": None,
                "ready": False,
                "observed_at": None,
                "error": None,
            }
        ],
    }


@pytest.fixture
def requests(
    monkeypatch: pytest.MonkeyPatch, snapshot: PoolStatus
) -> list[tuple[str, str, dict[str, object]]]:
    """Capture service calls while returning the fixture snapshot."""
    calls: list[tuple[str, str, dict[str, object]]] = []

    def call(socket: str, operation: str, **params: object) -> PoolStatus:
        calls.append((socket, operation, params))
        return snapshot

    monkeypatch.setattr(command.service, "call", call)
    return calls


@pytest.mark.parametrize(
    ("size", "expected"),
    [
        ("512MiB", 536870912),
        ("0.5GiB", 536870912),
        ("536870912", 536870912),
        ("1GB", 1000000000),
        ("1.5 MB", 1500000),
        ("2.5 B", 3),
        (".00000000000000000000000001B", 1),
        ("0", 0),
        ("0.0GiB", 0),
        (str(MAX_SIGNAL_BYTES), MAX_SIGNAL_BYTES),
        (f"{MAX_SIGNAL_BYTES - 1}.00000000000000000000000001B", MAX_SIGNAL_BYTES),
    ],
)
def test_parse_signal_size(size: str, expected: int) -> None:
    assert parse_signal_bytes(size) == expected


@pytest.mark.parametrize(
    "size",
    [
        "",
        "-1MiB",
        "nan",
        "+inf",
        "Infinity",
        "1e9B",
        "1.2.3MiB",
        "1 2GiB",
        "1M",
        "1bytes",
        str(MAX_SIGNAL_BYTES + 1),
        f"{MAX_SIGNAL_BYTES}.00000000000000000000000001B",
    ],
)
def test_reject_malformed_or_unrepresentable_sizes(size: str) -> None:
    with pytest.raises(ValueError, match="signal size"):
        parse_signal_bytes(size)


@pytest.mark.parametrize("executable", ["canhazgpu-py", "chg-py"])
def test_pool_commands_under_both_names(executable: str) -> None:
    runner = CliRunner()
    result = runner.invoke(command.cli, ["pool", "--help"], prog_name=executable)
    assert result.exit_code == 0
    assert f"Usage: {executable} pool " in result.stdout
    for operation in (
        "create",
        "start",
        "set",
        "pin",
        "unpin",
        "status",
        "stop",
        "delete",
    ):
        result = runner.invoke(
            command.cli, ["pool", operation, "--help"], prog_name=executable
        )
        assert result.exit_code == 0


def test_pool_create_options_before_and_after_operation(
    snapshot: PoolStatus, requests: list[tuple[str, str, dict[str, object]]]
) -> None:
    snapshot.update(phase="stopped", desired_state="stopped", revision=1)
    result = CliRunner().invoke(
        command.cli,
        [
            "--socket",
            "/tmp/root.sock",
            "pool",
            "--gpus",
            "4",
            "--signal-vram",
            "512MiB",
            "create",
            "--socket",
            "/tmp/leaf.sock",
            "--provider",
            "fake",
        ],
    )
    assert result.exit_code == 0, result.exception
    assert requests == [
        (
            "/tmp/leaf.sock",
            "pool_create",
            {"gpus": 4, "provider": "fake", "signal_bytes": 536870912},
        )
    ]
    assert "Pool create accepted." in result.stdout
    assert "Pool phase: stopped" in result.stdout
    assert "Desired state: stopped" in result.stdout
    assert "not ready" in result.stdout


def test_pool_config_precedence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    requests: list[tuple[str, str, dict[str, object]]],
) -> None:
    path = tmp_path / "pool.yaml"
    path.write_text(
        "pool:\n  create: {gpus: 3, provider: fake, signal-vram: 1GiB}\n"
        "  set: {signal_vram: 0.5}\n"
    )
    runner = CliRunner()
    monkeypatch.setenv("CANHAZGPU_PY_SOCKET", "/tmp/pool.sock")
    create = ["pool", "--config", str(path), "create"]
    result = runner.invoke(command.cli, create)
    assert result.exit_code == 0, result.exception
    monkeypatch.setenv("CANHAZGPU_PY_POOL_CREATE_SIGNAL_VRAM", "2MiB")
    result = runner.invoke(command.cli, create)
    assert result.exit_code == 0, result.exception
    result = runner.invoke(command.cli, [*create, "--signal-vram", "0"])
    assert result.exit_code == 0, result.exception
    for request, size in zip(requests, (1073741824, 2097152, 0), strict=True):
        assert request == (
            "/tmp/pool.sock",
            "pool_create",
            {"gpus": 3, "provider": "fake", "signal_bytes": size},
        )
    result = runner.invoke(command.cli, ["pool", "set", "--config", str(path)])
    assert result.exit_code == 0, result.exception
    assert requests[-1] == ("/tmp/pool.sock", "pool_set", {"signal_bytes": 1})


def test_pool_status_format_precedence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    snapshot: PoolStatus,
    requests: list[tuple[str, str, dict[str, object]]],
) -> None:
    path = tmp_path / "pool.toml"
    path.write_text("[pool.status]\njson = true\n")
    runner = CliRunner()
    args = ["pool", "--socket", "/tmp/pool.sock", "status", "--config", str(path)]
    result = runner.invoke(command.cli, args)
    assert result.exit_code == 0, result.exception
    assert json.loads(result.stdout) == snapshot
    monkeypatch.setenv("CANHAZGPU_PY_POOL_STATUS_JSON", "false")
    result = runner.invoke(command.cli, args)
    assert result.exit_code == 0, result.exception
    assert result.stdout.startswith("Pool phase: starting\n")
    result = runner.invoke(command.cli, [*args, "--json"])
    assert result.exit_code == 0, result.exception
    assert json.loads(result.stdout) == snapshot
    assert requests == [("/tmp/pool.sock", "pool_status", {})] * 3


def test_creation_defaults_and_supplied_only_updates(
    monkeypatch: pytest.MonkeyPatch,
    requests: list[tuple[str, str, dict[str, object]]],
) -> None:
    runner = CliRunner()
    base = ["pool", "--socket", "/tmp/pool.sock"]
    result = runner.invoke(command.cli, [*base, "create", "--gpus", "1"])
    assert result.exit_code == 0, result.exception
    assert requests.pop() == (
        "/tmp/pool.sock",
        "pool_create",
        {"gpus": 1, "provider": "", "signal_bytes": 0},
    )
    monkeypatch.setenv("CANHAZGPU_PY_POOL_CREATE_SIGNAL_VRAM", "2GiB")
    result = runner.invoke(command.cli, [*base, "set"])
    assert result.exit_code != 0
    assert "No pool setting provided" in result.stderr
    result = runner.invoke(command.cli, [*base, "--gpus", "2", "set"])
    assert result.exit_code != 0
    assert "--gpus cannot be used with pool set" in result.stderr
    assert requests == []
    monkeypatch.setenv("CANHAZGPU_PY_POOL_SET_SIGNAL_VRAM", "1GiB")
    result = runner.invoke(command.cli, [*base, "set"])
    assert result.exit_code == 0, result.exception
    assert requests.pop() == (
        "/tmp/pool.sock",
        "pool_set",
        {"signal_bytes": 1073741824},
    )
    result = runner.invoke(command.cli, [*base, "set", "--signal-vram", "0"])
    assert result.exit_code == 0, result.exception
    assert requests.pop() == ("/tmp/pool.sock", "pool_set", {"signal_bytes": 0})


def test_invalid_size_prints_diagnostic_before_connecting() -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "canhazgpu.cli",
            "pool",
            "set",
            "--signal-vram",
            "-3MiB",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    assert "invalid signal size '-3MiB'" in result.stderr


@pytest.mark.parametrize(
    ("operation", "phase", "intent"),
    [
        ("start", "starting", "active"),
        ("stop", "draining", "stopped"),
        ("delete", "absent", None),
    ],
)
def test_lifecycle_mutation_output(
    operation: str,
    phase: str,
    intent: str | None,
    snapshot: PoolStatus,
    requests: list[tuple[str, str, dict[str, object]]],
) -> None:
    snapshot["phase"] = phase
    snapshot["desired_state"] = intent
    snapshot["draining_reservations"] = int(phase == "draining")
    result = CliRunner().invoke(
        command.cli, ["pool", operation, "--socket", "/tmp/pool.sock"]
    )
    assert result.exit_code == 0, result.exception
    assert requests == [("/tmp/pool.sock", f"pool_{operation}", {})]
    assert result.stdout.startswith(
        f"Pool {operation} accepted.\nPool phase: {phase}\n"
    )
    if phase == "starting":
        assert "unknown, pending [unobserved]" in result.stdout
    elif phase == "draining":
        assert "Draining reservations: 1" in result.stdout


@pytest.mark.parametrize(
    "phase", ["absent", "stopped", "starting", "degraded", "active"]
)
def test_status_reports_observations_and_preserves_json(
    phase: str,
    snapshot: PoolStatus,
    requests: list[tuple[str, str, dict[str, object]]],
) -> None:
    snapshot["phase"] = phase
    observed_at = "2026-12-03T04:05:06+00:00"
    if phase == "absent":
        snapshot.update(
            desired_state=None,
            revision=None,
            provider=None,
            gpus=0,
            requested_signal_bytes=0,
            devices=[],
        )
        detail = ""
    else:
        device = snapshot["devices"][0]
        if phase == "stopped":
            snapshot["desired_state"] = "stopped"
            device["actual_signal_bytes"] = 0
            detail = "0 B, not ready"
        elif phase == "degraded":
            device.update(
                actual_signal_bytes=268435456,
                observed_at=observed_at,
                error="allocation failed",
            )
            snapshot["cleanup_errors"] = ["Could not release GPU signal"]
            detail = f"268435456 B, error: allocation failed [{observed_at}]"
        elif phase == "active":
            device.update(
                actual_signal_bytes=536870912, ready=True, observed_at=observed_at
            )
            detail = f"536870912 B, ready [{observed_at}]"
        else:
            detail = "unknown, pending [unobserved]"
    runner = CliRunner()
    args = ["pool", "--socket", "/tmp/pool.sock"]
    human = runner.invoke(command.cli, [*args, "status"])
    assert human.exit_code == 0, human.exception
    assert human.stdout.startswith(f"Pool phase: {phase}\n")
    assert detail in human.stdout
    if phase != "absent":
        assert "Requested signal per GPU: 536870912 B" in human.stdout
    if phase == "degraded":
        assert "Signal cleanup error: Could not release GPU signal" in human.stdout
    data = runner.invoke(command.cli, [*args, "--json", "status"])
    assert data.exit_code == 0, data.exception
    assert json.loads(data.stdout) == snapshot
    assert requests == [("/tmp/pool.sock", "pool_status", {})] * 2


def test_pool_membership_standby_and_pin_cli_options(
    tmp_path: Path,
    snapshot: PoolStatus,
    requests: list[tuple[str, str, dict[str, object]]],
) -> None:
    snapshot.update(
        phase="active",
        desired_state="active",
        eligible_all=True,
        excluded_uuids=["GPU-7"],
        max_gpus=5,
        standby_gpus=2,
        pins={"GPU-5": {"role": "judge", "owner": None}},
    )
    snapshot["devices"][0].update(
        device_state="STANDBY",
        pin={"role": "judge", "owner": None},
    )
    runner = CliRunner()
    base = ["pool", "--socket", "/tmp/pool.sock"]

    created = runner.invoke(
        command.cli,
        [
            *base,
            "create",
            "--provider",
            "nvidia",
            "--eligible-gpus",
            "all",
            "--excluded-gpus",
            "7",
            "--max-gpus",
            "5",
            "--standby-gpus",
            "2",
            "--signal-vram",
            "512MiB",
        ],
    )
    assert created.exit_code == 0, created.exception
    assert requests.pop() == (
        "/tmp/pool.sock",
        "pool_create",
        {
            "provider": "nvidia",
            "signal_bytes": 536870912,
            "eligible_gpus": "all",
            "excluded_gpus": ["7"],
            "max_gpus": 5,
            "standby_gpus": 2,
        },
    )
    assert "Eligible GPUs: all" in created.stdout
    assert "Excluded GPUs: GPU-7" in created.stdout
    assert "Max GPUs: 5" in created.stdout
    assert "Standby GPUs: 2" in created.stdout
    assert "Pins: GPU-5 (role=judge)" in created.stdout
    assert "state=STANDBY" in created.stdout

    # Chaotic opportunistic mode with --eligible alias and --standby-gpus 0.
    chaotic = runner.invoke(
        command.cli,
        [
            *base,
            "create",
            "--eligible",
            "0,2",
            "--excluded",
            "7",
            "--standby-gpus",
            "0",
        ],
    )
    assert chaotic.exit_code == 0, chaotic.exception
    assert requests.pop() == (
        "/tmp/pool.sock",
        "pool_create",
        {
            "provider": "",
            "signal_bytes": 0,
            "eligible_gpus": ["0", "2"],
            "excluded_gpus": ["7"],
            "standby_gpus": 0,
        },
    )

    # pool set updates only supplied arbiter fields and supports clearing max_gpus.
    updated = runner.invoke(
        command.cli,
        [*base, "set", "--max-gpus", "none", "--standby-gpus", "0"],
    )
    assert updated.exit_code == 0, updated.exception
    assert requests.pop() == (
        "/tmp/pool.sock",
        "pool_set",
        {"max_gpus": None, "standby_gpus": 0},
    )

    # pool pin / unpin support positional and --gpu syntax.
    pinned = runner.invoke(
        command.cli, [*base, "pin", "5", "--role", "judge", "--owner", "eval-1"]
    )
    assert pinned.exit_code == 0, pinned.exception
    assert requests.pop() == (
        "/tmp/pool.sock",
        "pool_pin",
        {"gpu": "5", "role": "judge", "owner": "eval-1"},
    )
    pinned_flag = runner.invoke(
        command.cli, [*base, "pin", "--gpu", "GPU-1", "--owner", "agent-t01", "--json"]
    )
    assert pinned_flag.exit_code == 0, pinned_flag.exception
    assert json.loads(pinned_flag.stdout) == snapshot
    assert requests.pop() == (
        "/tmp/pool.sock",
        "pool_pin",
        {"gpu": "GPU-1", "role": None, "owner": "agent-t01"},
    )
    unpinned = runner.invoke(command.cli, [*base, "unpin", "5"])
    assert unpinned.exit_code == 0, unpinned.exception
    assert requests.pop() == ("/tmp/pool.sock", "pool_unpin", {"gpu": "5"})

    missing_pin_target = runner.invoke(command.cli, [*base, "pin", "5"])
    assert missing_pin_target.exit_code != 0
    assert "Specify --role, --owner" in missing_pin_target.stderr

    # YAML config file aliases (`eligible`, `excluded`, `max-gpus`, `standby-gpus`).
    cfg = tmp_path / "arbiter.yaml"
    cfg.write_text(
        "pool:\n"
        "  create:\n"
        "    provider: fake\n"
        "    gpus: 4\n"
        "    eligible: all\n"
        "    excluded: [3]\n"
        "    max-gpus: 3\n"
        "    standby-gpus: 1\n"
    )
    from_file = runner.invoke(command.cli, [*base, "create", "--config", str(cfg)])
    assert from_file.exit_code == 0, from_file.exception
    assert requests.pop() == (
        "/tmp/pool.sock",
        "pool_create",
        {
            "provider": "fake",
            "signal_bytes": 0,
            "gpus": 4,
            "eligible_gpus": "all",
            "excluded_gpus": ["3"],
            "max_gpus": 3,
            "standby_gpus": 1,
        },
    )
