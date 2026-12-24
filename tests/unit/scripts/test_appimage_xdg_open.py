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


def _open(tmp_path: Path, launcher: str, *, tools: tuple[str, ...] = ("env", "sed"), **env: str) -> list[str]:
    """Run the script from a fake AppImage mount, the way the app does, with one system launcher on PATH.

    It runs under dash where there is one: that is /bin/sh on Debian and Ubuntu. The time limit catches a
    script that keeps finding and starting itself.
    """
    mount = tmp_path / "mount"
    script = mount / "usr" / "bin" / "xdg-open"
    script.parent.mkdir(parents=True)
    shell = shutil.which("dash") or "/bin/sh"
    script.write_text(
        _packed_script().read_text(encoding="utf-8").replace("#!/bin/sh", f"#!{shell}", 1), encoding="utf-8"
    )
    script.chmod(0o755)
    system = tmp_path / "system"
    _stub(system / launcher)
    for tool in tools:  # not all of /usr/bin: a Linux host has a real xdg-open there
        (system / tool).symlink_to(shutil.which(tool))
    path = f"{mount}/usr/bin/:{mount}/bin/:{system}"
    done = subprocess.run(
        [str(script), URL],
        env={"HOME": "/home/someone", "PATH": path, **{k: v.replace("{mount}", str(mount)) for k, v in env.items()}},
        capture_output=True,
        encoding="utf-8",
        timeout=10,
        check=True,
    )
    return done.stdout.splitlines()


def _env(lines: list[str]) -> dict[str, str]:
    return dict(line.split("=", 1) for line in lines if "=" in line and not line.startswith("ARG "))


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
    assert str(tmp_path / "mount") not in "\n".join(lines)
    env = _env(lines)
    assert env["LD_LIBRARY_PATH"] == "/opt/own/lib"
    assert env["XDG_DATA_DIRS"] == "/usr/share:/usr/local/share"
    assert env["PATH"] == str(tmp_path / "system")
    assert (env["HOME"], env["DISPLAY"], env["NOTE"]) == ("/home/someone", ":0", "/usr/*:a b")
    gone = {"APPDIR", "APPIMAGE", "ARGV0", "OWD", "GTK_PATH", "GIO_EXTRA_MODULES", "GDK_BACKEND", "GTK_THEME"}
    assert not gone & env.keys()


@posix_only
def test_drops_entries_spelled_through_a_link_and_through_the_real_path(tmp_path: Path) -> None:
    # The mount folder can be a link (or lie under one): APPDIR has one spelling, AppRun's own entries the other.
    home = tmp_path.resolve()
    (home / "link").symlink_to(home / "mount")
    both = f"{home}/link/usr/lib:/opt/own/lib:{home}/mount/usr/lib"
    # Without the mount on PATH: the script would find itself there and clean up what the first run missed.
    once = str(home / "system")

    env = _env(_open(home, "xdg-open", APPDIR=f"{home}/link", PATH=once, LD_LIBRARY_PATH=both, GTK_PATH=both))

    assert (env["LD_LIBRARY_PATH"], env["GTK_PATH"]) == ("/opt/own/lib", "/opt/own/lib")


@posix_only
def test_does_not_call_itself_without_appdir(tmp_path: Path) -> None:
    assert _open(tmp_path, "xdg-open")[0] == "RAN system/xdg-open"


@posix_only
def test_does_not_call_itself_when_env_and_sed_are_missing(tmp_path: Path) -> None:
    assert _open(tmp_path, "xdg-open", tools=(), APPDIR="{mount}")[0] == "RAN system/xdg-open"


@posix_only
def test_names_the_user_exports_do_not_upset_the_script(tmp_path: Path) -> None:
    mine = dict.fromkeys(("root", "appdir", "value", "kept", "entry", "name"), "/data")
    inside_another_value = {"NOTE": "first\n" + "\n".join(f"{k}={v}" for k, v in mine.items())}

    for case, extra in {"exported": mine, "inside": inside_another_value}.items():
        lines = _open(tmp_path / case, "xdg-open", APPDIR="{mount}", GTK_PATH="{mount}/lib:/opt/own/lib", **extra)
        env = _env(lines)
        assert (env["PATH"], env["GTK_PATH"]) == (str(tmp_path / case / "system"), "/opt/own/lib"), case
        assert mine.items() <= env.items(), case


@posix_only
def test_falls_back_to_gio_without_a_system_xdg_open(tmp_path: Path) -> None:
    assert _open(tmp_path, "gio", APPDIR="{mount}")[:3] == ["RAN system/gio", "ARG open", f"ARG {URL}"]


@posix_only
def test_packed_script_is_executable() -> None:
    # The bundler copies the file with its mode; one that can't run is skipped and the links die quietly.
    assert os.access(_packed_script(), os.X_OK)
