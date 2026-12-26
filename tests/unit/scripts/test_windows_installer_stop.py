"""setup.exe asks before it stops a running brain, and stops it before it copies files (#967).

The brain runs from the folder setup.exe replaces, and Windows locks running files, so the
installer would stop at an error box. The app stops the brain itself since 0.0.43; an app on
0.0.42 cannot, and neither can someone who runs setup.exe by hand.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

TAURI = Path(__file__).resolve().parents[3] / "app" / "src-tauri"
HOOKS = TAURI / "windows" / "installer-hooks.nsh"
SCRIPT = TAURI / "windows" / "stop-brain.ps1"

windows_only = pytest.mark.skipif(sys.platform != "win32", reason="runs the installer's PowerShell script")


def test_the_installer_uses_the_hooks():
    conf = json.loads((TAURI / "tauri.conf.json").read_text(encoding="utf-8"))
    hooks = TAURI / conf["bundle"]["windows"]["nsis"]["installerHooks"]
    assert hooks == HOOKS and hooks.is_file()


def test_it_asks_before_it_stops_and_no_is_the_silent_answer():
    text = HOOKS.read_text(encoding="utf-8")
    assert "!macro NSIS_HOOK_PREINSTALL" in text  # before any file is copied
    ask = text.index("It has to stop before the update. Stop it now?")
    assert ask < text.index("-Stop")
    # Without a window nobody can say yes, and nothing is stopped without a yes.
    assert "/SD IDNO" in text[ask : ask + 80]


def test_the_old_python_folder_is_cleared_after_the_brain_has_stopped():
    # setup.exe only copies over it. The old version's package record stayed beside the new one,
    # and an updated brain said it was 0.0.42.
    lines = [line.strip() for line in HOOKS.read_text(encoding="utf-8").splitlines()]
    cleared = [i for i, line in enumerate(lines) if line.startswith("RMDir")]
    assert [lines[i] for i in cleared] == ['RMDir /r "$INSTDIR\\python-runtime"']
    assert cleared[0] > max(i for i, line in enumerate(lines) if line == "Quit")


def _powershell(runtime: Path, *args: str) -> int:
    return subprocess.run(
        ["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(SCRIPT),
         "-Runtime", str(runtime), *args],
        stdin=subprocess.DEVNULL, timeout=120, check=False,
    ).returncode


@windows_only
@pytest.mark.no_base_failure(reason="Windows only, and the check runs on Linux, where it is skipped; the script is new")
def test_finds_and_stops_only_what_runs_from_the_runtime_folder(tmp_path):
    ping = Path("C:/Windows/System32/PING.EXE")
    runtime = tmp_path / "Companion Emergence" / "python-runtime"
    beside = tmp_path / "Companion Emergence" / "python-runtime-other"
    procs = []
    for folder in (runtime, beside):
        folder.mkdir(parents=True)
        shutil.copy(ping, folder / "held.exe")
    try:
        assert _powershell(runtime) == 0
        for folder in (runtime, beside):
            procs.append(subprocess.Popen([str(folder / "held.exe"), "-t", "127.0.0.1"], stdout=subprocess.DEVNULL))
        time.sleep(1)
        assert _powershell(runtime) == 10  # a single process counts too
        assert _powershell(runtime, "-Stop") == 0
        assert procs[0].wait(timeout=10) is not None
        assert procs[1].poll() is None
        assert _powershell(runtime) == 0
    finally:
        for p in procs:
            p.kill()
