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


def _macro(name: str) -> list[str]:
    text = HOOKS.read_text(encoding="utf-8")
    body = text[text.index(f"!macro {name}\n") :]
    lines = [line.strip() for line in body[: body.index("!macroend")].splitlines()[1:]]
    return [line for line in lines if line and not line.startswith(";")]


def test_the_old_python_folder_is_cleared_only_after_every_question():
    # Cleared, because setup.exe only copies over it: the old version's package record stayed
    # beside the new one, and an updated brain said it was 0.0.42. Last, because an installer that
    # is cancelled at Tauri's question about the open app must leave a working app.
    assert _macro("NSIS_HOOK_PREINSTALL") == [
        "!insertmacro StopBrain",
        '!insertmacro CheckIfAppIsRunning "${MAINBINARYNAME}.exe" "${PRODUCTNAME}"',
        'RMDir /r "$INSTDIR\\python-runtime"',
    ]


def test_run_by_hand_it_asks_before_the_old_uninstaller_can_run():
    # Its page "Uninstall before installing" (the default) comes right after the welcome page.
    text = HOOKS.read_text(encoding="utf-8")
    leave = "!define MUI_PAGE_CUSTOMFUNCTION_LEAVE StopBrainBeforeUninstall"
    function = text[text.index("Function StopBrainBeforeUninstall") :]
    assert leave in text
    assert "!insertmacro StopBrain\n" in function[: function.index("FunctionEnd")]


def test_clicks_while_it_stops_the_brain_cannot_run_through_the_next_pages():
    # Windows keeps the clicks on a busy window and delivers them afterwards.
    body = _macro("StopBrain")
    stop = body.index('!insertmacro RunStopBrain "-Stop"')
    assert body.index("HideWindow") < stop < body.index("BringToFront")


def test_only_a_clean_answer_from_the_script_lets_the_installer_go_on():
    body = _macro("StopBrain")
    ends = body.index("${If} $R9 != 0")  # not found, not started and a failed check included
    assert "Quit" in body[ends:]
    assert body.index("${EndIf}") < ends  # also when there was nothing to ask


def _powershell(runtime: Path, *args: str) -> int:
    return subprocess.run(
        ["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(SCRIPT),
         "-Runtime", str(runtime), *args],
        stdin=subprocess.DEVNULL, timeout=120, check=False,
    ).returncode


@windows_only
@pytest.mark.no_base_failure(reason="Windows only, and the check runs on Linux, where it is skipped; the script is new")
def test_a_check_that_fails_does_not_say_that_nothing_runs(tmp_path):
    broken = f"function Get-CimInstance {{ Write-Error 'no WMI' }}; & '{SCRIPT}' -Runtime '{tmp_path}'; exit $LASTEXITCODE"
    run = subprocess.run(
        ["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", broken],
        stdin=subprocess.DEVNULL, timeout=120, check=False,
    )
    assert run.returncode not in (0, 10)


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
