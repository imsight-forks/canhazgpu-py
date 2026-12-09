"""Check the installed command surface and shared configuration registry."""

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
