"""The weekly mutation run (.github/workflows/mutation.yml) gets past mutmut's first pass (#882).

mutmut copies brain/ into mutants/ with every function of the mutated package replaced by a trampoline, then runs the
package's tests twice in one process (a stats pass, then a clean pass) before it mutates anything. A test that reads the
code of brain/ instead of running it cannot pass on that copy; it carries ``reads_source`` and the workflow deselects it.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.conftest import pytest_collection_modifyitems

# These tests read .github/, tests/conftest.py and pyproject.toml, which the new-tests check keeps at the PR head, so
# they cannot fail against the base product code; each failed before #882's change.
_REASON = "checks .github/workflows/mutation.yml and the tests' conftest, which stay at the PR head (#882)"

_WORKFLOW = Path(__file__).resolve().parents[2] / ".github" / "workflows" / "mutation.yml"


def _workflow() -> str:
    return _WORKFLOW.read_text(encoding="utf-8")


@pytest.mark.no_base_failure(reason=_REASON)
def test_the_mutation_run_deselects_the_tests_that_read_source() -> None:
    expr = re.search(r"marker_expr='([^']*)'", _workflow())
    assert expr is not None
    assert "not reads_source" in expr.group(1)


@pytest.mark.no_base_failure(reason=_REASON)
def test_a_failed_clean_pass_is_retried_like_a_failed_stats_pass() -> None:
    """mutmut reports a failure in its second pass as "Failed to run clean test", not "failed to collect stats"."""
    loop_exit = next(line for line in _workflow().splitlines() if 'if [ "$rc" != 1 ]' in line)
    assert "failed to collect stats" in loop_exit
    assert "Failed to run clean test" in loop_exit


@pytest.mark.skipif(sys.platform == "win32", reason="runs the workflow's bash, which only runs on ubuntu")
@pytest.mark.no_base_failure(reason=_REASON)
def test_the_mutation_run_drops_old_mutants_temp_dirs_and_never_reuses_a_test_folder(tmp_path: Path) -> None:
    """mutmut's forked children end with os._exit, so pytest's at-exit cleanup of its numbered temp dirs never runs:
    about 2 GB per 1000 mutants of brain/memory stayed on disk, and that runner died near 5000 (#882).

    pytest's own `tmp_path_retention_policy=failed` is not the fix: the next test case then gets the deleted folder's
    name, and tests of code that caches per path fail on it."""
    workflow = _workflow()
    assert "-o' '    tmp_path_retention_policy" not in workflow
    assert "while sleep 60; do drop_old_temp_dirs; done" in workflow
    function = re.search(r"^ +drop_old_temp_dirs\(\) \{\n.*?^ +\}\n", workflow, re.M | re.S)
    assert function is not None

    root = tmp_path / "pytest-of-runner"
    for name, minutes in {"pytest-1": 60, "pytest-2": 16, "pytest-3": 14, "pytest-4": 0, "other": 60}.items():
        (root / name / "test_x0").mkdir(parents=True)
        then = time.time() - minutes * 60
        os.utime(root / name, (then, then))
    env = {**os.environ, "TMPDIR": str(tmp_path)}
    subprocess.run(["bash", "-ec", function.group(0) + "drop_old_temp_dirs"], env=env, check=True)
    assert sorted(path.name for path in root.iterdir()) == ["other", "pytest-3", "pytest-4"]


def _item(nodeid: str, marks: list[dict]) -> SimpleNamespace:
    own = [SimpleNamespace(name="reads_source", kwargs=m) for m in marks]
    return SimpleNamespace(nodeid=nodeid, own_markers=own, iter_markers=lambda name: own if name == "reads_source" else [])


@pytest.mark.no_base_failure(reason=_REASON)
def test_a_reads_source_mark_needs_a_reason() -> None:
    pytest_collection_modifyitems([_item("t::ok", [{"reason": "walks reranker.py's AST"}])])
    with pytest.raises(pytest.UsageError, match=r"t::bare: @pytest.mark.reads_source needs reason"):
        pytest_collection_modifyitems([_item("t::bare", [{}])])
