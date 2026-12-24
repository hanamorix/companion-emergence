"""How much Python memory a call needs at its peak, for tests that something streams instead of loading a whole file."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parents[1]
_CHILD = """
import json, sys, tracemalloc
path, setup, call = sys.argv[1:]
names = {"path": path}
exec(setup, names)
call = compile(call, "<call>", "eval")
tracemalloc.start()
value = eval(call, names)
peak = tracemalloc.get_traced_memory()[1]
print(json.dumps([peak, value]))
"""


def peak_bytes(path: Path, *, setup: str, call: str) -> tuple[int, Any]:
    """The peak of the expression ``call``, evaluated once, and its value (anything JSON can hold).

    It runs in a Python process of its own, after ``setup`` has done the imports; both see ``path`` as a string.
    tracemalloc counts the whole process, so in the test's own a thread another test left behind would be counted too.
    The first call is the one measured, so a cache it fills counts.
    """
    run = subprocess.run(
        [sys.executable, "-c", _CHILD, str(path), setup, call],
        cwd=_ROOT, capture_output=True, text=True, encoding="utf-8",
    )
    assert run.returncode == 0, run.stderr
    peak, value = json.loads(run.stdout.splitlines()[-1])
    return peak, value
