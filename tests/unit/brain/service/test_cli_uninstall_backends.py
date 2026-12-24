"""#924: ``nell service uninstall`` calls the real backend module of each OS.

Only the service manager (``launchctl``/``systemctl``/``schtasks``) and the config folder are replaced, so a parameter
name that differs between the handler and a backend fails here. These run on every OS.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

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
