"""A brain started from an AppImage keeps the AppImage's files available after the app closes.

The AppImage launcher unmounts its folder when the last process holding the read end of its pipe is gone. The app
inherits that pipe; the brain outlives the app, so it has to hold the pipe too.
"""

from __future__ import annotations

import os
import sys
import time

import pytest

from brain.bridge import daemon

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="AppImages and pass_fds are POSIX only")


@pytest.fixture
def launcher_pipe():
    """The launcher's pipe as the app and `nell` inherit it: the read end is open and inheritable."""
    read, write = os.pipe()
    os.set_inheritable(read, True)
    os.set_blocking(write, False)
    yield read, write
    for fd in (read, write):
        try:
            os.close(fd)
        except OSError:
            pass


def _spawn(tmp_path, monkeypatch):
    monkeypatch.setattr(daemon, "_runner_argv", lambda *a: ["-c", "import time; time.sleep(60)"])
    pid = daemon.spawn_detached(tmp_path, None, "tests", tmp_path / "bridge.log")
    return daemon._spawned_children.pop(pid)


def _mount_would_stay(write: int) -> bool:
    try:
        os.write(write, b"x")
    except BrokenPipeError:
        return False
    return True


def test_the_brain_holds_the_launchers_pipe_after_the_app_is_gone(tmp_path, monkeypatch, launcher_pipe):
    read, write = launcher_pipe
    monkeypatch.setenv("APPIMAGE", "/home/u/CE.AppImage")
    brain = _spawn(tmp_path, monkeypatch)
    try:
        os.close(read)  # the app and `nell supervisor start` are gone
        time.sleep(0.5)
        assert _mount_would_stay(write)
    finally:
        brain.kill()
        brain.wait()
    assert not _mount_would_stay(write), "the files go away with the brain"


@pytest.mark.no_base_failure(reason="guard: outside an AppImage nothing may change, so this passes on the old code too (#1099)")
def test_outside_an_appimage_nothing_is_passed_on(tmp_path, monkeypatch, launcher_pipe):
    read, write = launcher_pipe
    monkeypatch.delenv("APPIMAGE", raising=False)
    brain = _spawn(tmp_path, monkeypatch)
    try:
        os.close(read)
        time.sleep(0.5)
        assert not _mount_would_stay(write)
    finally:
        brain.kill()
        brain.wait()
