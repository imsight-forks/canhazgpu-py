"""Check the installed command surface and shared configuration registry."""

import subprocess
import sys
from importlib import metadata
from pathlib import Path
from typing import Any

import pytest
from click.testing import CliRunner

from canhazgpu import cli as command
from canhazgpu.config import duration_seconds, resolve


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
    path = tmp_path / f".canhazgpu.{extension}"
    path.write_text(source)
    config = resolve(
        "reserve",
        {"gpus": 1, "force": False, "redis_db": 0, "remote_hosts": ("",)},
        {"CANHAZGPU_RESERVE_FORCE": "true", "CANHAZGPU_RESERVE_DURATION": "45m"},
    )
    assert config.settings.redis_db == 0
    assert config.settings.remote_hosts == ()
    assert config.params["gpus"] == 1
    assert config.params["force"] is False
    assert config.params["duration"] == "45m"
    assert resolve("reserve", {}, {}).settings.remote_hosts == ("one", "two")
    assert resolve("reserve", {}, {"CANHAZGPU_REDIS.DB": "4"}).settings.redis_db == 4


def test_config_lookup_prefers_explicit_then_home(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    working = tmp_path / "working"
    working.mkdir()
    monkeypatch.chdir(working)
    (tmp_path / ".canhazgpu.yaml").write_text("run: {gpus: 2}")
    (working / ".canhazgpu.yaml").write_text("run: {gpus: 3}")
    explicit = working / "chosen.yml"
    explicit.write_text("run: {gpus: 4}")
    assert resolve("run", {"config": str(explicit)}, {}).params["gpus"] == 4
    assert resolve("run", {}, {}).params["gpus"] == 2


def test_aliases_and_usage_errors() -> None:
    entrypoints = {
        entry.name: entry.value
        for entry in metadata.entry_points(group="console_scripts")
    }
    assert entrypoints["canhazgpu"] == entrypoints["chg"] == "canhazgpu.cli:main"
    runner = CliRunner()
    assert runner.invoke(command.cli, ["--version"]).exit_code == 0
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

    def assert_exec(
        settings: Any, grant: str, ids: list[int], argv: tuple[str, ...], timeout: float
    ) -> None:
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

    acquired = {"state": "granted", "grant": "grant", "ids": [2, 1]}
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


def test_packaged_bash_completion_delegates_workload() -> None:
    script = CliRunner().invoke(command.cli, ["completion", "bash"])
    assert script.exit_code == 0
    probe = """
_probe() {
    [[ ${COMP_WORDS[*]} == 'probe --arg ex' && $COMP_CWORD == 2 ]] || return 4
    COMPREPLY=('example')
}
complete -F _probe probe
for executable in canhazgpu chg; do
    COMP_WORDS=("$executable" run --gpus 1 -- probe --arg ex)
    COMP_CWORD=7
    _canhazgpu_complete
    [[ ${COMPREPLY[*]} == 'example' ]] || exit 1
done
"""
    result = subprocess.run(
        ["bash", "-s"],
        check=False,
        input=script.stdout + probe,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(
    ("text", "seconds"), [("12s", 12), ("5m", 300), ("0.5h", 1800), (".5d", 43200)]
)
def test_duration_seconds(text: str, seconds: int) -> None:
    assert duration_seconds(text) == seconds
