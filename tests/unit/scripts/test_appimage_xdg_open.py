"""The AppImage's own xdg-open hands over to the system's without the AppImage's environment (#938).

AppRun points LD_LIBRARY_PATH, GTK and GIO at the libraries inside the AppImage. A browser started with
those can load the wrong ones and die, and neither tauri-plugin-opener nor the `open` crate cleans them up.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

TAURI = Path(__file__).resolve().parents[3] / "app" / "src-tauri"
URL = "https://example.com/page?x=1&y=a b"

posix_only = pytest.mark.skipif(sys.platform == "win32", reason="sh script; AppImages are Linux only")


def _packed_script() -> Path:
    conf = json.loads((TAURI / "tauri.conf.json").read_text(encoding="utf-8"))
    return TAURI / conf["bundle"]["linux"]["appimage"]["files"]["/usr/bin/xdg-open"]


def _stub(path: Path) -> None:
    """A launcher that prints its name, its arguments and its environment."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        f'#!/bin/sh\necho "RAN {path.parent.name}/{path.name}"\nfor a in "$@"; do echo "ARG $a"; done\n/usr/bin/env\n',
        encoding="utf-8",
    )
    path.chmod(0o755)


def _open(tmp_path: Path, launcher: str, **env: str) -> list[str]:
    """Run the script from a fake AppImage mount, the way the app does, with one system launcher on PATH."""
    mount = tmp_path / "mount"
    script = mount / "usr" / "bin" / "xdg-open"
    script.parent.mkdir(parents=True)
    script.write_bytes(_packed_script().read_bytes())
    script.chmod(0o755)
    system = tmp_path / "system"
    _stub(system / launcher)
    for tool in ("env", "sed"):  # not all of /usr/bin: a Linux host has a real xdg-open there
        (system / tool).symlink_to(shutil.which(tool))
    path = f"{mount}/usr/bin/:{mount}/bin/:{system}"
    done = subprocess.run(
        [str(script), URL],
        env={"HOME": "/home/someone", "PATH": path, **{k: v.replace("{mount}", str(mount)) for k, v in env.items()}},
        capture_output=True,
        encoding="utf-8",
        timeout=20,
        check=True,
    )
    assert str(mount) not in done.stdout
    return done.stdout.splitlines()


@posix_only
def test_system_xdg_open_gets_the_url_and_a_clean_environment(tmp_path: Path) -> None:
    lines = _open(
        tmp_path,
        "xdg-open",
        APPDIR="{mount}",
        APPIMAGE="/home/someone/App.AppImage",
        ARGV0="./App.AppImage",
        OWD="/home/someone",
        LD_LIBRARY_PATH="{mount}/usr/lib/:{mount}/lib/:/opt/own/lib",
        XDG_DATA_DIRS="{mount}/usr/share:/usr/share:/usr/local/share",
        GTK_PATH="{mount}/usr/lib/gtk-3.0",
        GIO_EXTRA_MODULES="{mount}/usr/lib/gio/modules",
        GDK_BACKEND="x11",
        GTK_THEME="Adwaita:dark",
        DISPLAY=":0",
        NOTE="{mount}/x:/usr/*:a b",
    )

    assert lines[:2] == ["RAN system/xdg-open", f"ARG {URL}"]
    env = dict(line.split("=", 1) for line in lines[2:])
    assert env["LD_LIBRARY_PATH"] == "/opt/own/lib"
    assert env["XDG_DATA_DIRS"] == "/usr/share:/usr/local/share"
    assert env["PATH"] == str(tmp_path / "system")
    assert (env["HOME"], env["DISPLAY"], env["NOTE"]) == ("/home/someone", ":0", "/usr/*:a b")
    gone = {"APPDIR", "APPIMAGE", "ARGV0", "OWD", "GTK_PATH", "GIO_EXTRA_MODULES", "GDK_BACKEND", "GTK_THEME"}
    assert not gone & env.keys()


@posix_only
def test_does_not_call_itself_when_appdir_is_missing_or_spelled_differently(tmp_path: Path) -> None:
    assert _open(tmp_path / "missing", "xdg-open")[0] == "RAN system/xdg-open"

    (tmp_path / "alias").symlink_to(tmp_path / "linked" / "mount")
    alias = str(tmp_path / "alias")
    assert _open(tmp_path / "linked", "xdg-open", APPDIR=alias)[0] == "RAN system/xdg-open"


@posix_only
def test_falls_back_to_gio_without_a_system_xdg_open(tmp_path: Path) -> None:
    assert _open(tmp_path, "gio", APPDIR="{mount}")[:3] == ["RAN system/gio", "ARG open", f"ARG {URL}"]


@posix_only
def test_packed_script_is_executable() -> None:
    # The bundler copies the file with its mode; one that can't run is skipped and the links die quietly.
    assert os.access(_packed_script(), os.X_OK)
