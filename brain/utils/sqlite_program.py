"""Finds SQLite's own command-line program, which the release builds ship beside the bundled Python (#897).

`app/build_python_runtime.sh` puts it there, for Linux x64, macOS arm64 and Windows x64."""

from __future__ import annotations

import sys
from pathlib import Path

_NAME = "sqlite3.exe" if sys.platform == "win32" else "sqlite3"


def bundled_sqlite3() -> Path | None:
    """The `sqlite3` program beside the running interpreter, or None when there is none (a source install, an app built for
    another platform or before #897). Never runs it: one that does not start or gives a bad result is the caller's to handle."""
    if not sys.executable:  # an interpreter that does not know its own path: "beside it" would mean the current folder
        return None
    program = Path(sys.executable).parent / _NAME
    return program if program.is_file() else None
