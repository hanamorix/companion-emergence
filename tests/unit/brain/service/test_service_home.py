"""#1091: a service installed with a custom data folder must be told about that folder.

The three real backends generate the config (on every OS); only the service manager and the config folder are replaced.
The Windows task's action is also run, because Task Scheduler has no way to set a variable for a task: the action itself
has to do it.
"""

from __future__ import annotations

import json
import os
import plistlib
import re
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from brain import cli
from brain.service import launchd, systemd, windows_service

# platform -> (backend, its service manager call, its config folder function, its config file, the file's encoding)
BACKENDS = {
    "darwin": (launchd, "run_launchctl", "launch_agents_dir", "plist_path", "utf-8"),
    "linux": (systemd, "run_systemctl", "user_unit_dir", "unit_path", "utf-8"),
    "win32": (windows_service, "run_schtasks", "task_xml_dir", "xml_path", "utf-16"),
}
TASK = "{http://schemas.microsoft.com/windows/2004/02/mit/task}"


def _exec_of(task_xml: str) -> dict[str, str]:
    """The task's ``<Exec>`` children, by name."""
    node = ET.fromstring(task_xml).find(f"{TASK}Actions/{TASK}Exec")
    assert node is not None
    return {child.tag.removeprefix(TASK): child.text or "" for child in node}


def _home_in(platform: str, config: str) -> str | None:
    """The data folder the generated service hands to the brain; None when it hands over none."""
    if platform == "darwin":
        return plistlib.loads(config.encode("utf-8"))["EnvironmentVariables"].get("KINDLED_HOME")
    if platform == "linux":
        found = re.search(r'^Environment="KINDLED_HOME=(.*)"$', config, re.MULTILINE)
    else:
        found = re.search(r'set "KINDLED_HOME=([^"]*)"', _exec_of(config)["Arguments"])
    return found.group(1) if found else None


@pytest.fixture(params=list(BACKENDS))
def platform(request: pytest.FixtureRequest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    backend, runner, folder, _attr, _encoding = BACKENDS[request.param]
    monkeypatch.delenv("KINDLED_HOME", raising=False)
    monkeypatch.delenv("NELLBRAIN_HOME", raising=False)
    if not hasattr(os, "getuid"):  # launchd's domain is gui/<uid>; Windows has no os.getuid
        monkeypatch.setattr(os, "getuid", lambda: 501, raising=False)
    monkeypatch.setattr("brain.service.current_platform", lambda: request.param)
    monkeypatch.setattr(backend, folder, lambda: tmp_path / "config")
    monkeypatch.setattr(backend, runner, lambda args, **_kw: subprocess.CompletedProcess(args, 0, "", ""))
    return request.param


@pytest.fixture
def nell(tmp_path: Path) -> Path:
    path = tmp_path / "nell"
    path.write_text("#!/bin/sh\n", encoding="utf-8")
    path.chmod(0o755)
    return path


def _dry_run(capsys: pytest.CaptureFixture[str], nell: Path, *extra: str) -> str:
    capsys.readouterr()
    assert cli.main(["service", "install", "--persona", "trial", "--nell-path", str(nell), "--dry-run", *extra]) == 0
    return capsys.readouterr().out


@pytest.mark.parametrize(
    ("env", "expected"),
    [
        ({"KINDLED_HOME": "new"}, "new"),
        ({"NELLBRAIN_HOME": "old"}, "old"),
        ({"KINDLED_HOME": "new", "NELLBRAIN_HOME": "old"}, "new"),
        ({"KINDLED_HOME": "", "NELLBRAIN_HOME": "old"}, "old"),
        ({"KINDLED_HOME": ""}, None),
        ({}, None),
    ],
)
def test_the_dry_run_names_the_folder_from_the_environment(
    platform: str,
    nell: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    env: dict[str, str],
    expected: str | None,
) -> None:
    for name, folder in env.items():
        monkeypatch.setenv(name, str(tmp_path / folder) if folder else "")

    home = _home_in(platform, _dry_run(capsys, nell))

    assert home == (str(tmp_path / expected) if expected else None)


def test_the_option_wins_over_the_environment(
    platform: str, nell: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("KINDLED_HOME", str(tmp_path / "from-env"))
    chosen = tmp_path / "chosen"
    assert _home_in(platform, _dry_run(capsys, nell, "--nellbrain-home", str(chosen))) == str(chosen)


def test_the_real_install_writes_what_the_dry_run_shows(
    platform: str, nell: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("KINDLED_HOME", str(tmp_path / "data"))
    shown = _dry_run(capsys, nell)
    backend, _runner, _folder, attr, encoding = BACKENDS[platform]

    assert cli.main(["service", "install", "--persona", "trial", "--nell-path", str(nell)]) == 0

    written = getattr(backend.paths_for_persona("trial"), attr).read_text(encoding=encoding)
    assert written == shown
    assert _home_in(platform, written) == str(tmp_path / "data")


def test_a_relative_folder_becomes_absolute(
    platform: str, nell: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The service starts in another working directory, where a relative folder is a different one."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("KINDLED_HOME", "data")
    assert _home_in(platform, _dry_run(capsys, nell)) == str(tmp_path / "data")


def test_print_plist_names_the_folder_from_the_environment(
    nell: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr("brain.service.current_platform", lambda: "darwin")
    monkeypatch.setenv("KINDLED_HOME", str(tmp_path / "data"))
    assert cli.main(["service", "print-plist", "--persona", "trial", "--nell-path", str(nell)]) == 0
    assert _home_in("darwin", capsys.readouterr().out) == str(tmp_path / "data")


# ---- the Windows task's action ---------------------------------------------------------------------------------


def _bundled_nell(tmp_path: Path) -> Path:
    runtime = tmp_path / "python-runtime"
    (runtime / "Scripts").mkdir(parents=True)
    (runtime / "pythonw.exe").write_text("placeholder", encoding="utf-8")
    nell_bat = runtime / "Scripts" / "nell.bat"
    nell_bat.write_text("@echo off\n", encoding="utf-8")
    return nell_bat


@pytest.mark.parametrize("bundled", [True, False])
def test_the_windows_task_has_only_what_task_scheduler_accepts(tmp_path: Path, nell: Path, bundled: bool) -> None:
    """``execType`` in Task Scheduler's schema has these three children and no others; anything else fails the install."""
    xml = windows_service.build_task_xml(
        persona="trial", nell_path=_bundled_nell(tmp_path) if bundled else nell, nellbrain_home=tmp_path / "data"
    )
    assert set(_exec_of(xml)) <= {"Command", "Arguments", "WorkingDirectory"}


def test_the_bundled_windows_task_sets_the_folder_before_python_looks_for_a_brain_update(tmp_path: Path) -> None:
    """The brain-overlay hook reads the folder while Python sets up its module path. ``sitecustomize`` runs at the end of
    that same step, so it stands in for the hook here."""
    home = tmp_path / "it's 100% $(Arg0) é data"
    action = _exec_of(
        windows_service.build_task_xml(persona="trial", nell_path=_bundled_nell(tmp_path), nellbrain_home=home)
    )
    assert action["Command"] == str(tmp_path / "python-runtime" / "pythonw.exe")
    # Task Scheduler may expand %NAME% and $(Arg0) in arguments, and a task with other than ASCII text is never refreshed.
    assert action["Arguments"].isascii() and not set("%$") & set(action["Arguments"])

    fake = tmp_path / "fake"
    (fake / "brain").mkdir(parents=True)
    (fake / "brain" / "__init__.py").write_text("", encoding="utf-8")
    (fake / "sitecustomize.py").write_text(
        "import os, sys\nsys.home_at_setup = os.environ.get('KINDLED_HOME')\n", encoding="utf-8"
    )
    (fake / "brain" / "cli.py").write_text(
        "import json, os, sys\n"
        "def main():\n"
        "    print(json.dumps([sys.home_at_setup, os.environ.get('KINDLED_HOME'), sys.argv[1:]]))\n"
        "    return 7\n",
        encoding="utf-8",
    )
    if sys.platform == "win32":  # as Task Scheduler does it: one command line
        command: str | list[str] = f'"{sys.executable}" {action["Arguments"]}'
    else:
        parts = re.fullmatch(r'(.*?)-c "([^"]*)" (.*)', action["Arguments"])
        assert parts is not None
        command = [sys.executable, *parts[1].split(), "-c", parts[2], *parts[3].replace('"', "").split()]
    env = {k: v for k, v in os.environ.items() if k not in ("KINDLED_HOME", "NELLBRAIN_HOME")}
    env["PYTHONPATH"] = str(fake)
    ran = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", env=env, cwd=tmp_path)

    assert ran.returncode == 7, ran.stderr
    at_setup, in_brain, args = json.loads(ran.stdout)
    assert (at_setup, in_brain) == (str(home), str(home))
    assert args[:4] == ["supervisor", "run", "--persona", "trial"]


@pytest.mark.skipif(sys.platform != "win32", reason="runs cmd.exe")
def test_any_other_windows_nell_gets_the_folder(tmp_path: Path) -> None:
    folder = tmp_path / "my tools"
    folder.mkdir()
    nell_cmd = folder / "nell.cmd"
    nell_cmd.write_text("@echo off\necho [%KINDLED_HOME%] [%*]\nexit /b 7\n", encoding="ascii")
    home = tmp_path / "my data"
    action = _exec_of(windows_service.build_task_xml(persona="trial", nell_path=nell_cmd, nellbrain_home=home))
    env = {k: v for k, v in os.environ.items() if k != "KINDLED_HOME"}

    ran = subprocess.run(
        f'"{os.path.expandvars(action["Command"])}" {action["Arguments"]}',
        capture_output=True, text=True, encoding="utf-8", errors="replace", env=env,
    )

    assert ran.returncode == 7, ran.stderr
    assert ran.stdout.startswith(f'[{home}] [supervisor run --persona "trial" ')
