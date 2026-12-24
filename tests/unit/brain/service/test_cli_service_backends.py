"""#924: ``nell service`` against the real backend module of each OS.

Only the service manager (``launchctl``/``systemctl``/``schtasks``) and the config folder are replaced, so a parameter
name that differs between the handler and a backend fails here. These run on every OS.
"""

from __future__ import annotations

import ntpath
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from brain import cli
from brain.service import launchd, systemd, windows_service

# platform -> (backend, its service manager call, its config folder function, the path attribute of its paths)
BACKENDS = {
    "darwin": (launchd, "run_launchctl", "launch_agents_dir", "plist_path"),
    "linux": (systemd, "run_systemctl", "user_unit_dir", "unit_path"),
    "win32": (windows_service, "run_schtasks", "task_xml_dir", "xml_path"),
}


def _backend(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, platform: str) -> tuple[Path, list[list[str]]]:
    """Point ``nell service`` at one real backend; returns (config file path, service manager calls)."""
    backend, runner, folder, attr = BACKENDS[platform]
    monkeypatch.setenv("KINDLED_HOME", str(tmp_path / "data"))
    if not hasattr(os, "getuid"):  # launchd's domain is gui/<uid>; Windows has no os.getuid
        monkeypatch.setattr(os, "getuid", lambda: 501, raising=False)
    monkeypatch.setattr("brain.service.current_platform", lambda: platform)
    monkeypatch.setattr(backend, folder, lambda: tmp_path / "config")
    calls: list[list[str]] = []

    def fake(args: list[str], **_kwargs) -> subprocess.CompletedProcess[str]:
        calls.append(args)
        return subprocess.CompletedProcess(args=args, returncode=0, stdout="", stderr="")

    monkeypatch.setattr(backend, runner, fake)
    return getattr(backend.paths_for_persona("nell"), attr), calls


def test_uninstall_runs_on_every_real_backend(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    failures: list[str] = []
    for platform in BACKENDS:
        config, calls = _backend(monkeypatch, tmp_path / platform, platform)
        config.parent.mkdir(parents=True)
        config.write_text("installed", encoding="utf-8")
        # Keep first: the file must still be there for the run that removes it.
        for keep in (True, False):
            calls.clear()
            try:
                rc = cli.main(["service", "uninstall", "--persona", "nell", *(["--keep-plist"] if keep else [])])
            except TypeError as exc:
                failures.append(f"{platform} keep={keep}: {exc}")
                continue
            out = capsys.readouterr().out
            expected = f"config {'kept' if keep else 'removed'} at {config}"
            # calls: the service manager was told to stop or delete the service
            if rc != 0 or not calls or config.exists() is not keep or expected not in out:
                failures.append(f"{platform} keep={keep}: rc={rc} calls={calls} exists={config.exists()} out={out!r}")
    assert not failures, failures


def test_windows_doctor_looks_for_claude_where_the_task_will(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # The task sets no PATH of its own, so it gets the machine's and the user's Path from the registry.
    _backend(monkeypatch, tmp_path, "win32")
    bin_dir = tmp_path / "user-bin"
    bin_dir.mkdir()
    claude = bin_dir / "claude.exe"
    claude.write_text("", encoding="utf-8")
    claude.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path / "shell-only"))
    # As Windows writes it, with a variable to expand. ntpath's expandvars is what runs on Windows.
    monkeypatch.setenv("CE_TEST_ROOT", str(tmp_path))
    monkeypatch.setattr(os.path, "expandvars", ntpath.expandvars)
    paths = {"machine": str(tmp_path / "system"), "user": "%CE_TEST_ROOT%" + os.sep + "user-bin"}

    class Key(str):
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    fake_winreg = SimpleNamespace(
        HKEY_LOCAL_MACHINE="machine",
        HKEY_CURRENT_USER="user",
        OpenKey=lambda root, _sub_key: Key(root),
        QueryValueEx=lambda key, _name: (paths[key], 2),
    )
    monkeypatch.setitem(sys.modules, "winreg", fake_winreg)

    cli.main(["service", "doctor", "--persona", "nell"])

    line = next(ln for ln in capsys.readouterr().out.splitlines() if "claude_cli" in ln)
    assert line.startswith("ok") and str(bin_dir) in line, line


def test_invalid_persona_name_is_one_error_line_for_every_action(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    failures: list[str] = []
    for platform in BACKENDS:
        _config, calls = _backend(monkeypatch, tmp_path / platform, platform)
        nell = tmp_path / platform / "nell"
        nell.parent.mkdir(parents=True, exist_ok=True)
        nell.write_text("#!/bin/sh\n", encoding="utf-8")
        nell.chmod(0o755)
        calls.clear()
        for action in (["install"], ["install", "--dry-run"], ["uninstall"], ["status"]):
            extra = ["--nell-path", str(nell)] if action[0] == "install" else []
            label = f"{platform} {' '.join(action)}"
            try:
                rc = cli.main(["service", *action, "--persona", "bad name!", *extra])
            except ValueError as exc:
                failures.append(f"{label}: traceback {exc}")
                continue
            out, err = capsys.readouterr()
            one_line = err.startswith(f"service {action[0]}: invalid persona name") and err.count("\n") == 1
            if rc != 1 or not one_line or out or calls:
                failures.append(f"{label}: rc={rc} out={out!r} err={err!r} calls={calls}")
    assert not failures, failures


def test_task_path_skips_registry_values_that_are_not_text(monkeypatch: pytest.MonkeyPatch) -> None:
    class Key(str):
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    for odd in (None, ["a", "b"], 7):
        values = {"machine": odd, "user": "user-path"}
        monkeypatch.setitem(
            sys.modules,
            "winreg",
            SimpleNamespace(
                HKEY_LOCAL_MACHINE="machine",
                HKEY_CURRENT_USER="user",
                OpenKey=lambda root, _sub_key: Key(root),
                QueryValueEx=lambda key, _name, values=values: (values[key], 1),
            ),
        )
        assert windows_service.task_path() == "user-path", odd


def test_windows_uninstall_does_not_claim_success_when_the_task_is_still_there(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    listed = '"\\CompanionEmergence-nell","N/A","Ready"\r\n'
    other = '"\\SomethingElse","N/A","Ready"\r\n'
    # case -> (query of the task, listing of all tasks, is it gone?)
    cases = {
        "still registered": ((0, ""), (0, listed), False),
        "its own query finds it, the listing does not": ((0, ""), (0, other), False),
        "listed although its own query fails": ((1, ""), (0, listed), False),
        "cannot be checked": ((1, ""), (1, ""), False),
        "already gone": ((1, ""), (0, other), True),
    }
    failures: list[str] = []
    for case, (query, listing, gone) in cases.items():
        config, _calls = _backend(monkeypatch, tmp_path / case.replace(" ", "-").replace(",", ""), "win32")
        config.parent.mkdir(parents=True)
        config.write_text("installed", encoding="utf-8")

        def schtasks(args: list[str], query=query, listing=listing) -> subprocess.CompletedProcess[str]:
            code, out = (1, "") if args[0] == "/Delete" else query if "/TN" in args else listing
            return subprocess.CompletedProcess(args, code, out, "ERROR: Access is denied." if code else "")

        monkeypatch.setattr(windows_service, "run_schtasks", schtasks)
        rc = cli.main(["service", "uninstall", "--persona", "nell"])
        out, err = capsys.readouterr()
        if gone:
            ok = rc == 0 and not config.exists()
        else:
            ok = rc == 1 and config.exists() and "uninstalled" not in out and "Access is denied" in err
        if not ok:
            failures.append(f"{case}: rc={rc} exists={config.exists()} out={out!r} err={err!r}")
    assert not failures, failures


def test_linux_uninstall_says_when_systemctl_could_not_stop_the_service(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, capsys: pytest.CaptureFixture[str]
) -> None:
    config, _calls = _backend(monkeypatch, tmp_path, "linux")
    config.parent.mkdir(parents=True)
    config.write_text("installed", encoding="utf-8")
    monkeypatch.setattr(
        systemd, "run_systemctl", lambda args: subprocess.CompletedProcess(args, 1, "", "Failed to connect to bus")
    )

    # With the unit file kept, nothing at all would have changed.
    assert cli.main(["service", "uninstall", "--persona", "nell", "--keep-plist"]) == 1
    out, err = capsys.readouterr()
    assert "uninstalled" not in out and "Failed to connect to bus" in err and config.exists()

    assert cli.main(["service", "uninstall", "--persona", "nell"]) == 0

    # A logged warning: the CLI prints it on stderr as one line (brain/cli_logging.py).
    assert "Failed to connect to bus" in caplog.text
    assert "systemctl --user stop companion-emergence-nell.service" in caplog.text
    assert not config.exists()


@pytest.mark.parametrize("platform", ["linux", "win32"])
@pytest.mark.parametrize("command", ["uninstall", "install"])
def test_a_failed_change_says_that_the_brain_was_stopped_for_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], platform: str, command: str
) -> None:
    """The brain is stopped before the service manager is asked; it stopped cleanly, so nothing starts it again."""
    from brain.bridge import daemon
    from brain.service import lifecycle

    config, _calls = _backend(monkeypatch, tmp_path, platform)
    config.parent.mkdir(parents=True)
    config.write_text("installed", encoding="utf-8")
    nell = tmp_path / "nell"
    nell.write_text("#!/bin/sh\n", encoding="utf-8")
    nell.chmod(0o755)
    monkeypatch.setattr(BACKENDS[platform][0], BACKENDS[platform][1], lambda args, **_kw: subprocess.CompletedProcess(args, 1, "", "refused"))
    alive = {"now": True}
    monkeypatch.setattr(lifecycle, "bridge_running", lambda persona: alive["now"])
    monkeypatch.setattr(lifecycle, "_interactive", lambda: True)
    monkeypatch.setattr(daemon, "_stop_before_service_change", lambda persona, timeout: not alive.update(now=False))
    extra = ["--keep-plist"] if command == "uninstall" else ["--nell-path", str(nell)]

    assert cli.main(["service", command, "--persona", "nell", *extra]) == 1
    err = capsys.readouterr().err
    assert "refused" in err
    assert "The brain was stopped for this and is not running. Open the app to start it again." in err
    assert "If that does not work, run: nell service uninstall --persona nell" in err, "a service file left behind"

    alive["now"] = False  # it wasn't running before: nothing to say
    assert cli.main(["service", command, "--persona", "nell", *extra]) == 1
    assert "was stopped" not in capsys.readouterr().err


def test_a_config_file_that_cannot_be_removed_is_one_error_line_and_says_the_brain_was_stopped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from brain.bridge import daemon
    from brain.service import lifecycle

    config, _calls = _backend(monkeypatch, tmp_path, "linux")
    config.mkdir(parents=True)  # unlink() of a folder raises an OSError on every system
    alive = {"now": True}
    monkeypatch.setattr(lifecycle, "bridge_running", lambda persona: alive["now"])
    monkeypatch.setattr(daemon, "_stop_before_service_change", lambda persona, timeout: not alive.update(now=False))
    assert cli.main(["service", "uninstall", "--persona", "nell"]) == 1
    err = capsys.readouterr().err
    assert err.startswith("service uninstall: ") and "The brain was stopped for this" in err


def test_a_brain_still_stopping_comes_with_how_to_start_it_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from brain.bridge import daemon
    from brain.service import lifecycle

    _config, calls = _backend(monkeypatch, tmp_path, "linux")
    monkeypatch.setattr(lifecycle, "bridge_running", lambda persona: True)
    monkeypatch.setattr(daemon, "_stop_before_service_change", lambda persona, timeout: False)
    assert cli.main(["service", "uninstall", "--persona", "nell"]) == 1
    err = capsys.readouterr().err
    assert "still stopping; the service stays installed" in err and "open the app to start it again" in err
    assert calls == []


def test_a_config_file_that_cannot_be_written_is_one_error_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    config, _calls = _backend(monkeypatch, tmp_path, "linux")
    config.mkdir(parents=True)  # a folder where the file goes
    nell = tmp_path / "nell"
    nell.write_text("#!/bin/sh\n", encoding="utf-8")
    nell.chmod(0o755)
    assert cli.main(["service", "install", "--persona", "nell", "--nell-path", str(nell)]) == 1
    assert capsys.readouterr().err.startswith("service install: ")


@pytest.mark.parametrize("change", ["install", "uninstall"])
def test_a_service_manager_that_does_not_answer_is_one_error_line_and_says_the_brain_was_stopped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], change: str
) -> None:
    import subprocess

    from brain.service import lifecycle, systemd

    _backend(monkeypatch, tmp_path, "linux")
    running = iter([True])
    monkeypatch.setattr(lifecycle, "bridge_running", lambda persona: next(running, False))
    monkeypatch.setattr("brain.bridge.daemon._stop_before_service_change", lambda persona, timeout: True)

    def _hangs(**_kwargs: object) -> None:
        raise subprocess.TimeoutExpired(["systemctl", "--user", "daemon-reload"], 30)

    monkeypatch.setattr(systemd, f"{change}_service", _hangs)
    nell = tmp_path / "nell"
    nell.write_text("#!/bin/sh\n", encoding="utf-8")
    nell.chmod(0o755)
    extra = ["--nell-path", str(nell)] if change == "install" else []
    assert cli.main(["service", change, "--persona", "nell", *extra]) == 1
    err = capsys.readouterr().err
    assert err.startswith(f"service {change}: ") and "The brain was stopped for this" in err
