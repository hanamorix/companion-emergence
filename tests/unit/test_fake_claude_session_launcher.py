"""The fake `claude` launcher (`tests/fake_claude_session.install`) starts when the interpreter's path contains a space (#872).

A checkout under a folder with a space in its name puts one in the venv's interpreter path. A `#!<interpreter>` line cannot
quote it, so the kernel ran the part before the space and the fake never started.
"""

from __future__ import annotations

import os
import subprocess
import sys

import pytest

from tests.fake_claude_session import install

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="the fake claude is a #! script")


@pytest.mark.no_base_failure(
    reason="test infrastructure: the fix is in tests/fake_claude_session.py, which the check runs from the PR head; on main's launcher this test fails with FileNotFoundError (#872)"
)
def test_the_fake_starts_when_the_interpreter_path_has_a_space(tmp_path, monkeypatch) -> None:
    spaced = tmp_path / "with space"
    spaced.mkdir()
    interpreter = spaced / "python"
    interpreter.symlink_to(os.path.realpath(sys.executable))
    monkeypatch.setattr(sys, "executable", str(interpreter))
    fake = install(tmp_path, monkeypatch)
    launcher = tmp_path / "fake-bin" / "claude"
    done = subprocess.run([str(launcher)], input="hello", capture_output=True, text=True, encoding="utf-8", timeout=60)
    assert done.returncode == 0, done.stderr
    assert [e["prompt"] for e in fake.events("oneshot")] == ["hello"]
