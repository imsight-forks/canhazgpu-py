"""Check the installed command surface and shared configuration registry."""

import json
import os
import subprocess
import sys
from importlib import metadata
from pathlib import Path
from typing import Any

import pytest
from click.testing import CliRunner

from canhazgpu import cli as command
from canhazgpu.config import duration_seconds, resolve
from canhazgpu.projections import (
    DeviceStatus,
    QueueSnapshot,
    ReportSnapshot,
    cli_device,
    http_device,
    http_queue,
    requested_count,
    usage_report,
)


@pytest.fixture(autouse=True)
def isolated_settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep configuration discovery inside the fixture."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)


@pytest.mark.parametrize(
    ("extension", "source"),
    [
        (
            "yaml",
            "reserve: {duration: 2h, gpus: 2, force: true}\nredis: {db: 3}\nremote_hosts: [one, two]",
        ),
        (
            "yml",
            "reserve: {duration: 2h, gpus: 2, force: true}\nredis: {db: 3}\nremote_hosts: [one, two]",
        ),
        (
            "json",
            '{"reserve": {"duration": "2h", "gpus": 2, "force": true}, "redis": {"db": 3}, "remote_hosts": ["one", "two"]}',
        ),
        (
            "toml",
            'remote_hosts = ["one", "two"]\n[reserve]\nduration = "2h"\ngpus = 2\nforce = true\n[redis]\ndb = 3',
        ),
    ],
)
def test_configuration_precedence(tmp_path: Path, extension: str, source: str) -> None:
    path = tmp_path / f".canhazgpu-py.{extension}"
    path.write_text(source)
    config = resolve(
        "reserve",
        {"gpus": 1, "force": False, "redis_db": 0, "remote_hosts": ("",)},
        {"CANHAZGPU_PY_RESERVE_FORCE": "true", "CANHAZGPU_PY_RESERVE_DURATION": "45m"},
    )
    assert config.settings.redis_db == 0
    assert config.settings.remote_hosts == ()
    assert config.params["gpus"] == 1
    assert config.params["force"] is False
    assert config.params["duration"] == "45m"
    assert resolve("reserve", {}, {}).settings.remote_hosts == ("one", "two")
    assert resolve("reserve", {}, {"CANHAZGPU_PY_REDIS.DB": "4"}).settings.redis_db == 4
    assert resolve(
        "reserve", {"remote_hosts": ("three",)}, {}
    ).settings.remote_hosts == ("three",)


def test_config_lookup_prefers_flag_then_env_then_home_then_cwd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    working = tmp_path / "working"
    working.mkdir()
    monkeypatch.chdir(working)
    home_config = tmp_path / ".canhazgpu-py.yaml"
    home_config.write_text("run: {gpus: 2}")
    (working / ".canhazgpu-py.yaml").write_text("run: {gpus: 3}")
    legacy = tmp_path / ".canhazgpu.yaml"
    legacy.write_text("run: {gpus: 5}")
    explicit = working / "chosen.yml"
    explicit.write_text("run: {gpus: 4}")
    environ = {"CANHAZGPU_PY_CONFIG": "~/.canhazgpu.yaml"}
    assert resolve("run", {"config": str(explicit)}, environ).params["gpus"] == 4
    assert resolve("run", {"config": str(legacy)}, {}).params["gpus"] == 5
    assert resolve("run", {}, environ).params["gpus"] == 5
    assert resolve("run", {}, {}).params["gpus"] == 2
    home_config.unlink()
    assert resolve("run", {}, {}).params["gpus"] == 3


def test_only_python_configuration_is_discovered(tmp_path: Path) -> None:
    (tmp_path / ".canhazgpu.yaml").write_text(
        "backend: redis\nredis: {host: old-go-file, db: 8}"
    )
    go_env = {"CANHAZGPU_CONFIG": "/missing-go-config.yaml", "CANHAZGPU_REDIS_DB": "9"}
    defaults = resolve("status", {}, go_env)
    assert defaults.settings.backend == "sqlite"
    assert defaults.settings.redis_host == "localhost"
    assert defaults.settings.redis_db == 0

    (tmp_path / ".canhazgpu-py.yaml").write_text("redis: {host: python-file, db: 2}")
    config = resolve("status", {}, {**go_env, "CANHAZGPU_PY_REDIS_DB": "3"})
    assert config.settings.redis_host == "python-file"
    assert config.settings.redis_db == 3


def test_aliases_and_usage_errors() -> None:
    distribution = metadata.distribution("canhazgpu-py")
    entrypoints = {
        entry.name: entry.value
        for entry in distribution.entry_points.select(group="console_scripts")
    }
    assert entrypoints == dict.fromkeys(
        ("canhazgpu-py", "chg-py"), "canhazgpu.cli:main"
    )
    runner = CliRunner()
    help_text = []
    for executable in entrypoints:
        version = runner.invoke(command.cli, ["--version"], prog_name=executable)
        assert version.exit_code == 0
        assert version.output == f"canhazgpu-py version {distribution.version}\n"
        help_result = runner.invoke(command.cli, ["--help"], prog_name=executable)
        assert help_result.exit_code == 0
        assert help_result.output.startswith(f"Usage: {executable} ")
        help_text.append(help_result.output.partition("\n")[2])
    assert help_text[0] == help_text[1]
    assert (
        "command after the -- delimiter"
        in runner.invoke(command.cli, ["help", "run"]).output
    )
    missing_payload = subprocess.run(
        [sys.executable, "-m", "canhazgpu.cli", "run", "--"],
        check=False,
        capture_output=True,
        text=True,
    )
    assert missing_payload.returncode == 1
    assert "literal -- separator" in missing_payload.stderr


@pytest.mark.parametrize(
    "args",
    [
        ["fence", "0", "--gpu", "1"],
        ["unfence", "0", "--gpu", "1"],
        ["pool", "pin", "0", "--gpu", "1", "--role", "agent"],
        ["pool", "unpin", "0", "--gpu", "1"],
        ["reserve", "--nonblock", "--wait", "1s"],
        ["service", "start", "--group", ""],
        ["service", "start", "--client-group", ""],
        ["run", "--receipt-path", "", "--", "true"],
    ],
)
def test_invalid_or_conflicting_options_fail_before_service_contact(
    args: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        command.service,
        "call",
        lambda *_, **__: pytest.fail("Invalid command contacted the service"),
    )
    monkeypatch.setattr(
        command.service,
        "start",
        lambda *_, **__: pytest.fail("Invalid command started the service"),
    )
    result = CliRunner().invoke(command.cli, args)
    assert result.exit_code != 0


def test_empty_state_home_is_rejected() -> None:
    with pytest.raises(ValueError, match="XDG_STATE_HOME must not be empty"):
        resolve("status", {}, {"XDG_STATE_HOME": ""})


def test_fenced_device_is_explicit_in_status(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        command.service,
        "call",
        lambda *_, **__: [{"gpu_id": 0, "uuid": "fake:0", "status": "FENCED"}],
    )
    result = CliRunner().invoke(command.cli, ["status", "--no-color"])
    assert result.exit_code == 0
    assert "FENCED" in result.output and "UNKNOWN" not in result.output


def test_inherited_flags_boolean_values_and_waited_stdout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen = []

    def call(socket: str, operation: str, **params: Any) -> Any:
        assert operation == "acquire"
        assert socket == "/tmp/leaf.sock"
        seen.append(params)
        if len(seen) == 1:
            return {"state": "waiting", "position": 1}
        return {"state": "granted", "ids": [3, 1], "grant": "grant"}

    monkeypatch.setattr(command.service, "call", call)
    monkeypatch.setattr(command.time, "sleep", lambda _: None)
    result = CliRunner().invoke(
        command.cli,
        [
            "--socket",
            "/tmp/parent.sock",
            "reserve",
            "--socket",
            "/tmp/leaf.sock",
            "-G",
            "3,1",
            "-d",
            "0.5h",
            "-f=false",
            "--short=true",
            "--memory-threshold",
            "0",
        ],
    )
    assert result.exit_code == 0, result.exception
    assert result.stdout_bytes == b"1,3"
    assert "queue position" in result.stderr
    assert seen[0] == seen[1]
    assert seen[0]["duration"] == 1800
    assert seen[0]["force"] is False
    assert seen[0]["threshold"] == 0


def test_run_passes_opaque_suffix(monkeypatch: pytest.MonkeyPatch) -> None:
    from canhazgpu import supervisor

    captured: dict[str, Any] = {}

    def assert_exec(
        settings: Any,
        grant: str,
        ids: list[int],
        argv: tuple[str, ...],
        timeout: float | None,
        **kwargs: Any,
    ) -> int:
        assert grant == "grant"
        assert ids == [1, 2]
        assert argv == (
            "some-program",
            "--help",
            "--redis-port",
            "9000",
            "--nonblock=false",
            "--",
        )
        assert timeout == 60
        captured.update(kwargs)
        return 0

    acquired = {
        "state": "granted",
        "grant": "grant",
        "ids": [2, 1],
        "uuids": ["fake:1", "fake:2"],
    }
    monkeypatch.setattr(command.service, "call", lambda *args, **kwargs: acquired)
    monkeypatch.setattr(supervisor, "run_workload", assert_exec)
    result = CliRunner().invoke(
        command.cli,
        [
            "run",
            "-G",
            "1",
            "-G",
            "2",
            "-t1m",
            "--",
            "some-program",
            "--help",
            "--redis-port",
            "9000",
            "--nonblock=false",
            "--",
        ],
    )
    assert result.exit_code == 0, result.exception
    assert captured["uuids"] == ["fake:1", "fake:2"]
    assert captured["on_contention"] == "ignore"
    assert captured["max_retries"] == 1
    assert captured["role"] == "agent"
    assert captured["idle_profile"] == "normal"


def test_arbiter_cli_flags_and_config_precedence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from canhazgpu import supervisor

    (tmp_path / ".canhazgpu-py.yaml").write_text(
        "client-socket: ./agent.sock\n"
        "client-group: agents\n"
        "run:\n"
        "  role: agent\n"
        "  priority: 40\n"
        "  clean-vram: true\n"
        "  idle-profile: strict\n"
        "  on-contention: wait_idle\n"
        "  max-retries: 3\n"
    )
    resolved = resolve(
        "run",
        {"on_contention": "find_another_gpu"},
        {"CANHAZGPU_PY_RUN_MAX_RETRIES": "2"},
    )
    assert resolved.settings.client_socket == str((tmp_path / "agent.sock").absolute())
    assert resolved.settings.client_group == "agents"
    assert resolved.params["role"] == "agent"
    assert resolved.params["priority"] == 40
    assert resolved.params["clean_vram"] is True
    assert resolved.params["idle_profile"] == "strict"
    assert resolved.params["on_contention"] == "find_another_gpu"
    assert resolved.params["max_retries"] == 2

    with pytest.raises(ValueError, match="invalid role"):
        resolve("run", {"role": "superuser"}, {})
    with pytest.raises(ValueError, match="invalid idle profile"):
        resolve("run", {"idle_profile": "relaxed"}, {})
    with pytest.raises(ValueError, match="invalid contention policy"):
        resolve("run", {"on_contention": "kill_it"}, {})
    with pytest.raises(ValueError, match="max_retries"):
        resolve("run", {"max_retries": -1}, {})

    seen_calls: list[tuple[str, dict[str, Any]]] = []
    seen_supervisor: dict[str, Any] = {}

    def fake_call(_socket: str, operation: str, **params: Any) -> dict[str, Any]:
        seen_calls.append((operation, params))
        return {
            "state": "granted",
            "grant": "g-judge",
            "ids": [0],
            "uuids": ["fake:0"],
        }

    def fake_run(
        _settings: Any,
        _grant: str,
        _ids: list[int],
        _argv: tuple[str, ...],
        _timeout: float | None,
        **kwargs: Any,
    ) -> int:
        seen_supervisor.update(kwargs)
        return 0

    monkeypatch.setattr(command.service, "call", fake_call)
    monkeypatch.setattr(supervisor, "run_workload", fake_run)
    receipt = str(tmp_path / "receipt.json")
    result = CliRunner().invoke(
        command.cli,
        [
            "run",
            "--socket",
            "/tmp/admin.sock",
            "--role",
            "judge",
            "--priority",
            "120",
            "--clean-vram",
            "--idle-profile",
            "strict",
            "--on-contention",
            "wait_and_retry",
            "--max-retries",
            "2",
            "--wait",
            "45s",
            "--receipt-path",
            receipt,
            "--",
            "echo",
            "ok",
        ],
    )
    assert result.exit_code == 0, result.exception
    assert seen_calls[0][0] == "acquire"
    assert seen_calls[0][1]["role"] == "judge"
    assert seen_calls[0][1]["priority"] == 120
    assert seen_calls[0][1]["clean_vram"] is True
    assert seen_calls[0][1]["idle_profile"] == "strict"
    assert seen_supervisor["on_contention"] == "wait_and_retry"
    assert seen_supervisor["max_retries"] == 2
    assert seen_supervisor["wait"] == 45
    assert seen_supervisor["receipt_path"] == receipt


def test_fence_and_unfence_cli_commands(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[str, str, dict[str, Any]]] = []

    def fake_call(socket: str, operation: str, **params: Any) -> dict[str, Any]:
        calls.append((socket, operation, params))
        if operation == "fence":
            return {
                "gpu_uuid": "GPU-abc",
                "gpu_id": 3,
                "status": "FENCED",
                "reason": params.get("reason", ""),
                "fenced_at": "2026-12-09T15:00:00Z",
                "fenced_by": "ops",
            }
        remaining = ["operator"] if params.get("owner") == "watchdog" else []
        return {
            "gpu_uuid": "GPU-abc",
            "gpu_id": 3,
            "status": "FENCED" if remaining else "IDLE",
            "fence_owners": remaining,
        }

    monkeypatch.setattr(command.service, "call", fake_call)
    runner = CliRunner()

    fenced = runner.invoke(
        command.cli,
        ["fence", "3", "--reason", "ecc error", "--socket", "/tmp/admin.sock"],
    )
    assert fenced.exit_code == 0, fenced.exception
    assert "Fenced GPU 3 (GPU-abc): ecc error" in fenced.stdout

    fenced_json = runner.invoke(
        command.cli,
        ["fence", "--gpu", "GPU-abc", "--json", "--socket", "/tmp/admin.sock"],
    )
    assert fenced_json.exit_code == 0, fenced_json.exception
    assert json.loads(fenced_json.stdout)["status"] == "FENCED"

    unfenced = runner.invoke(
        command.cli, ["unfence", "GPU-abc", "--socket", "/tmp/admin.sock"]
    )
    assert unfenced.exit_code == 0, unfenced.exception
    assert "Unfenced GPU 3 (GPU-abc)" in unfenced.stdout
    retained = runner.invoke(
        command.cli,
        ["unfence", "GPU-abc", "--owner", "watchdog", "--socket", "/tmp/admin.sock"],
    )
    assert retained.exit_code == 0, retained.exception
    assert "remains fenced by operator" in retained.stdout

    missing = runner.invoke(command.cli, ["fence", "--socket", "/tmp/admin.sock"])
    assert missing.exit_code != 0
    assert "Specify a GPU" in missing.stderr

    assert calls == [
        (
            "/tmp/admin.sock",
            "fence",
            {"gpu": "3", "reason": "ecc error", "owner": "operator"},
        ),
        (
            "/tmp/admin.sock",
            "fence",
            {"gpu": "GPU-abc", "reason": "", "owner": "operator"},
        ),
        ("/tmp/admin.sock", "unfence", {"gpu": "GPU-abc", "owner": "operator"}),
        ("/tmp/admin.sock", "unfence", {"gpu": "GPU-abc", "owner": "watchdog"}),
    ]


def test_arbiter_projections_include_device_state_and_report_quality() -> None:
    fenced_dev: DeviceStatus = {
        "gpu_id": 2,
        "uuid": "GPU-2",
        "status": "FENCED",
        "device_state": "FENCED",
        "fence_reason": "watchdog",
        "fenced_at": "2026-12-09T15:00:00Z",
        "fenced_by": "ops",
        "utilization": 0,
        "memory_used_mib": 0,
        "signal_mib": 0,
        "pin": {"role": "judge", "owner": None},
    }
    cli_proj = cli_device(fenced_dev, 1_800_000_000.0)
    assert cli_proj["status"] == "FENCED"
    assert cli_proj["device_state"] == "FENCED"
    assert cli_proj["details"] == "watchdog"
    assert cli_proj["uuid"] == "GPU-2"
    assert cli_proj["utilization"] == 0
    assert cli_proj["pin"] == {"role": "judge", "owner": None}

    http_proj = http_device(fenced_dev)
    assert http_proj["device_state"] == "FENCED"
    assert http_proj["fence_reason"] == "watchdog"
    assert http_proj["utilization"] == 0

    queue_snap: QueueSnapshot = {
        "entries": [
            {
                "id": "q-judge",
                "user": "eval",
                "actual_user": "ops",
                "role": "judge",
                "priority": 100,
                "clean_vram": True,
                "idle_profile": "strict",
                "requested_count": 0,
                "requested_uuids": ["GPU-0", "GPU-2"],
                "allocated_gpus": [],
                "reservation_type": "run",
                "enqueue_time": 1_800_000_000.0,
                "last_heartbeat": 1_800_000_000.0,
            }
        ],
        "total_waiting": 1,
        "total_gpus_requested": 2,
        "total_gpus_allocated": 0,
    }
    assert queue_snap["entries"] is not None
    assert requested_count(queue_snap["entries"][0]) == 2
    projected_queue = http_queue(queue_snap)
    entry = projected_queue["entries"][0]  # type: ignore[index]
    assert entry["role"] == "judge"
    assert entry["priority"] == 100
    assert entry["clean_vram"] is True
    assert entry["idle_profile"] == "strict"
    assert entry["requested_count"] == 2
    assert entry["requested_uuids"] == ["GPU-0", "GPU-2"]

    report_snap: ReportSnapshot = {
        "devices": [],
        "history": [
            {
                "user": "agent-1",
                "gpu_id": 0,
                "gpu_uuid": "fake:0",
                "duration_seconds": 3600,
                "reservation_type": "run",
                "quality": "good",
            },
            {
                "user": "agent-1",
                "gpu_id": 0,
                "gpu_uuid": "fake:0",
                "duration_seconds": 1800,
                "reservation_type": "run",
                "quality": "degraded",
                "contention_count": 2,
                "peak_foreign_memory_mib": 512,
            },
        ],
        "days": 7,
        "now": 1_800_000_000.0,
    }
    report = usage_report(report_snap)
    assert report["good_runs"] == 1
    assert report["degraded_runs"] == 1
    assert len(report["history"]) == 2
    assert [row["quality"] for row in report["history"]] == ["good", "degraded"]
    assert report["users"] is not None
    assert report["users"][0]["good_run_count"] == 1
    assert report["users"][0]["degraded_run_count"] == 1


@pytest.mark.parametrize("python_first", [False, True])
def test_packaged_bash_completion_coexists_and_delegates(python_first: bool) -> None:
    script = CliRunner().invoke(command.cli, ["completion", "bash"])
    assert script.exit_code == 0
    go_completion = """
_canhazgpu_complete() { COMPREPLY=('go-completion'); }
complete -F _canhazgpu_complete canhazgpu chg
"""
    registrations = (
        script.stdout + go_completion if python_first else go_completion + script.stdout
    )
    probe = """
_probe() {
    [[ ${COMP_WORDS[*]} == 'probe --arg ex' && $COMP_CWORD == 2 ]] || return 4
    COMPREPLY=('example')
}
complete -F _probe probe
for executable in canhazgpu chg; do
    [[ $(complete -p "$executable") == *"-F _canhazgpu_complete "* ]] || exit 1
    _canhazgpu_complete
    [[ ${COMPREPLY[*]} == 'go-completion' ]] || exit 2
done
for executable in canhazgpu-py chg-py; do
    [[ $(complete -p "$executable") == *"-F _canhazgpu_py_complete "* ]] || exit 3
    COMP_WORDS=("$executable" pool cr)
    COMP_CWORD=2
    _canhazgpu_py_complete
    [[ ${COMPREPLY[*]} == 'create' ]] || exit 4
    COMP_WORDS=("$executable" run --gpus 1 -- probe --arg ex)
    COMP_CWORD=7
    _canhazgpu_py_complete
    [[ ${COMPREPLY[*]} == 'example' ]] || exit 5
done
"""
    result = subprocess.run(
        ["bash", "-s"],
        check=False,
        input=registrations + probe,
        env={
            **os.environ,
            "PATH": f"{Path(sys.executable).parent}:{os.environ['PATH']}",
        },
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(
    ("text", "seconds"), [("12s", 12), ("5m", 300), ("0.5h", 1800), (".5d", 43200)]
)
def test_duration_seconds(text: str, seconds: int) -> None:
    assert duration_seconds(text) == seconds
