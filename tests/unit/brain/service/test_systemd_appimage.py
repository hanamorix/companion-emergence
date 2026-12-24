"""#411: the systemd installer refuses a ``nell`` that lives in an AppImage's temporary folder.

The folder exists only while the app runs, so a unit pointing into it fails at the next login. Nothing here talks to
systemd (``run_systemctl`` is replaced), so these run on every OS.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from brain import cli
from brain.service import lifecycle, systemd

OLD_UNIT = "[Service]\nExecStart=/usr/lib/old/nell supervisor run\n"


@pytest.fixture
def linux(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, list[list[str]]]:
    """A Linux-looking ``nell service`` with an installed unit; returns (unit path, systemctl calls)."""
    monkeypatch.setenv("KINDLED_HOME", str(tmp_path / "data"))
    monkeypatch.delenv("APPIMAGE", raising=False)
    monkeypatch.delenv("APPDIR", raising=False)
    monkeypatch.setattr("brain.service.current_platform", lambda: "linux")
    monkeypatch.setattr(lifecycle, "interactive_stop", None)
    monkeypatch.setattr(systemd, "user_unit_dir", lambda: tmp_path / "units")
    calls: list[list[str]] = []

    def fake_systemctl(args: list[str]) -> subprocess.CompletedProcess[str]:
        calls.append(args)
        return subprocess.CompletedProcess(args=args, returncode=0, stdout="", stderr="")

    monkeypatch.setattr(systemd, "run_systemctl", fake_systemctl)
    unit = tmp_path / "units" / "companion-emergence-nell.service"
    unit.parent.mkdir()
    unit.write_text(OLD_UNIT, encoding="utf-8")
    return unit, calls


def _nell(folder: Path) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    nell = folder / "nell"
    nell.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    nell.chmod(0o755)
    return nell


def _symlink(link: Path, target: Path) -> Path:
    try:
        link.symlink_to(target)
    except OSError:
        pytest.skip("this machine cannot create symlinks")
    return link


def _install(*extra: str) -> int:
    return cli.main(["service", "install", "--persona", "nell", *extra])


def _assert_refused(rc: int, stderr: str, unit: Path, calls: list[list[str]]) -> None:
    assert rc == 1
    assert "AppImage" in stderr and ".deb" in stderr
    assert unit.read_text(encoding="utf-8") == OLD_UNIT
    assert calls == []


@pytest.mark.parametrize("mount", [".mount_CompAb12", "appimage_extracted_0f3a"])
def test_install_refuses_nell_in_a_temporary_appimage_folder(
    tmp_path: Path, linux, capsys: pytest.CaptureFixture[str], mount: str
) -> None:
    nell = _nell(tmp_path / mount / "usr" / "bin")

    rc = _install("--nell-path", str(nell))

    _assert_refused(rc, capsys.readouterr().err, *linux)


def test_install_refuses_nell_under_appdir_with_any_folder_name(
    tmp_path: Path, linux, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    appdir = tmp_path / "custom-mount"
    monkeypatch.setenv("APPIMAGE", str(tmp_path / "CE.AppImage"))
    monkeypatch.setenv("APPDIR", str(appdir))
    nell = _nell(appdir / "usr" / "bin")

    rc = _install("--nell-path", str(nell))

    _assert_refused(rc, capsys.readouterr().err, *linux)


def test_install_refuses_before_it_stops_a_running_bridge(
    tmp_path: Path, linux, monkeypatch: pytest.MonkeyPatch
) -> None:
    stops: list[str] = []
    monkeypatch.setattr(lifecycle, "bridge_running", lambda persona: True)
    monkeypatch.setattr(lifecycle, "_interactive", lambda: True)
    monkeypatch.setattr("brain.bridge.daemon._stop_before_service_change", lambda persona, t: stops.append(persona) or True)

    assert _install("--nell-path", str(_nell(tmp_path / ".mount_CompAb12"))) == 1
    assert stops == []


def test_refusal_names_an_installed_unit_that_points_into_a_mount(
    tmp_path: Path, linux, capsys: pytest.CaptureFixture[str]
) -> None:
    unit, calls = linux
    broken = 'ExecStart="/tmp/.mount_CompOld1/usr/bin/nell" supervisor run --persona "nell"\n'
    unit.write_text(broken, encoding="utf-8")

    rc = _install("--nell-path", str(_nell(tmp_path / ".mount_CompAb12")))

    err = capsys.readouterr().err
    assert rc == 1
    # The app starts through the installed unit only, so "the app starts the brain itself" would be false here.
    assert "starts the brain itself" not in err
    assert "may not be able to start the brain" in err
    assert "systemctl --user disable --now companion-emergence-nell.service" in err
    assert f'rm "{unit}"' in err and "systemctl --user daemon-reload" in err
    assert unit.read_text(encoding="utf-8") == broken
    assert calls == []


@pytest.mark.parametrize("installed", [False, True])
def test_refusal_promises_the_app_starts_the_brain_only_with_no_unit(
    tmp_path: Path, linux, capsys: pytest.CaptureFixture[str], installed: bool
) -> None:
    unit, _calls = linux
    if installed:  # stable but gone: the app still starts it only through systemd
        unit.write_text('ExecStart="/usr/lib/Companion Emergence/nell" supervisor run\n', encoding="utf-8")
    else:
        unit.unlink()

    assert _install("--nell-path", str(_nell(tmp_path / ".mount_CompAb12"))) == 1

    err = capsys.readouterr().err
    assert ("starts the brain itself" in err) is not installed
    assert ("The installed service was left as it was" in err) is installed


@pytest.mark.parametrize("by_path_lookup", [False, True])
def test_install_refuses_a_symlink_that_leads_into_a_mount(
    tmp_path: Path, linux, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch, by_path_lookup: bool
) -> None:
    link = _symlink(tmp_path / "nell-link", _nell(tmp_path / ".mount_CompAb12"))
    if by_path_lookup:  # no --nell-path: the `nell` found on PATH
        monkeypatch.setattr(systemd.shutil, "which", lambda name: str(link))
        rc = _install()
    else:
        rc = _install("--nell-path", str(link))

    _assert_refused(rc, capsys.readouterr().err, *linux)


@pytest.mark.no_base_failure(reason="guards against refusing too much; base refuses nothing")
def test_install_accepts_a_stable_nell_while_running_from_an_appimage(
    tmp_path: Path, linux, monkeypatch: pytest.MonkeyPatch
) -> None:
    unit, _calls = linux
    monkeypatch.setenv("APPIMAGE", str(tmp_path / "CE.AppImage"))
    monkeypatch.setenv("APPDIR", str(tmp_path / ".mount_CompAb12"))
    nell = _nell(tmp_path / "stable")

    assert _install("--nell-path", str(nell)) == 0
    assert f'ExecStart="{nell.resolve()}"' in unit.read_text(encoding="utf-8")


@pytest.mark.no_base_failure(reason="guards against refusing too much; base refuses nothing")
def test_appdir_without_appimage_is_not_treated_as_a_mount(
    tmp_path: Path, linux, monkeypatch: pytest.MonkeyPatch
) -> None:
    # APPDIR alone is some other tool's variable: the AppImage runtime always sets APPIMAGE too.
    monkeypatch.setenv("APPDIR", str(tmp_path / "project"))

    assert _install("--nell-path", str(_nell(tmp_path / "project" / "bin"))) == 0


def test_doctor_flags_a_nell_in_a_mount(tmp_path: Path, linux) -> None:
    nell = _nell(tmp_path / ".mount_CompAb12")

    checks = {c.name: c for c in systemd.doctor_checks(persona="nell", nell_path=str(nell))}

    assert checks["nell_path_stable"].ok is False
    assert ".deb" in checks["nell_path_stable"].detail


def test_dry_run_refuses_a_nell_in_a_mount_like_the_real_install(
    tmp_path: Path, linux, capsys: pytest.CaptureFixture[str]
) -> None:
    nell = _nell(tmp_path / ".mount_CompAb12")
    assert _install("--nell-path", str(nell)) == 1
    real = capsys.readouterr().err

    rc = _install("--nell-path", str(nell), "--dry-run")

    out, err = capsys.readouterr()
    _assert_refused(rc, err, *linux)
    assert out == ""
    assert err == real


@pytest.mark.no_base_failure(reason="guards against refusing too much; base refuses nothing")
def test_dry_run_prints_the_unit_for_a_stable_nell(tmp_path: Path, linux, capsys: pytest.CaptureFixture[str]) -> None:
    unit, calls = linux
    nell = _nell(tmp_path / "stable")

    assert _install("--nell-path", str(nell), "--dry-run") == 0

    assert f'ExecStart="{nell.resolve()}"' in capsys.readouterr().out
    assert unit.read_text(encoding="utf-8") == OLD_UNIT and calls == []


def test_refusal_and_doctor_say_the_deb_is_for_debian_or_ubuntu(
    tmp_path: Path, linux, capsys: pytest.CaptureFixture[str]
) -> None:
    nell = _nell(tmp_path / ".mount_CompAb12")

    assert _install("--nell-path", str(nell)) == 1

    err = capsys.readouterr().err
    assert "On Debian or Ubuntu, install the .deb package" in err
    assert "elsewhere there is no tested background service from the AppImage yet" in err
    detail = {c.name: c for c in systemd.doctor_checks(persona="nell", nell_path=str(nell))}["nell_path_stable"].detail
    assert "on Debian or Ubuntu, install the .deb package" in detail
    assert "elsewhere there is no tested background service from the AppImage yet" in detail
