"""#838 step 4: ``brain.health.report`` and ``brain.health.json_io`` import each other (the report at module level, json_io inside the one
function that writes a row), so they load cleanly in a fresh interpreter in any order and the first heal finds the report.

An in-process test cannot see an order-dependent cycle (pytest has already imported everything), so each case runs in its own
interpreter, as ``tests/unit/brain/test_s6_import_order.py`` does.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[4]
_ALONE = (
    "brain.health.report",
    "brain.health.json_io",
    "brain.utils.log_throttle",
    "brain.health.anomaly",
    "brain.engines.heartbeat",
    "brain.cli",
    "brain.memory.pending",  # these two met a cycle through the unreadable pass's imports (#838 step 35)
    "brain.tools",
    "brain.forgetting.tool",  # brain.tools.dispatch imports it, so it imports brain.tools inside its function
)
_NEW_ON_THIS_BRANCH = ("brain.health.report", "brain.forgetting.tool")  # these two did not import on the old code


def _run(code: str, home: Path) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(_REPO_ROOT), env.get("PYTHONPATH", "")]).rstrip(os.pathsep)
    env["KINDLED_HOME"] = str(home)
    return subprocess.run(
        [sys.executable, "-c", code], cwd=_REPO_ROOT, env=env, capture_output=True, text=True, timeout=300, check=False
    )


_LOADS_ON_THE_OLD_CODE = pytest.mark.no_base_failure(
    reason="the module already imported cleanly on the old code; the case guards that a later import does not break it"
)


@pytest.mark.parametrize(
    "module",
    [m if m in _NEW_ON_THIS_BRANCH else pytest.param(m, marks=_LOADS_ON_THE_OLD_CODE) for m in _ALONE],
    ids=lambda m: m.rsplit(".", 1)[1],
)
def test_each_module_imports_alone_in_a_fresh_interpreter(tmp_path, module):
    proc = _run(f"import {module}", tmp_path)
    assert proc.returncode == 0, proc.stderr[-2000:]


@pytest.mark.parametrize(
    "order",
    [("brain.health.report", "brain.health.json_io"), ("brain.health.json_io", "brain.health.report")],
    ids=["report-first", "json_io-first"],
)
def test_the_report_and_json_io_import_in_either_order(tmp_path, order):
    proc = _run("\n".join(f"import {m}" for m in order), tmp_path)
    assert proc.returncode == 0, proc.stderr[-2000:]


def test_the_first_heal_in_a_fresh_interpreter_that_imported_only_json_io_finds_the_report(tmp_path):
    persona = tmp_path / "personas" / "Nell"
    persona.mkdir(parents=True)
    code = (
        "import sys\n"
        "from pathlib import Path\n"
        "from brain.health import json_io\n"
        "assert 'brain.health.report' not in sys.modules\n"
        f"persona = Path({str(persona)!r})\n"
        "f = persona / 's.json'\n"
        "f.write_bytes(b'{nope')\n"
        "r = json_io.read_json_result(f, default=dict, recover=json_io.Recovery.HEAL, persona_dir=persona)\n"
        "assert r.outcome == 'reset'\n"
        "assert 'brain.health.report' in sys.modules\n"
        "rows = (persona / 'heartbeats.log.jsonl').read_text().splitlines()\n"
        "assert len(rows) == 1 and 'reset_to_default' in rows[0], rows\n"
    )
    proc = _run(code, tmp_path)
    assert proc.returncode == 0, proc.stderr[-2000:]
