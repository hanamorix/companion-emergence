"""The weekly mutation run (.github/workflows/mutation.yml) gets past mutmut's first pass (#882).

mutmut copies brain/ into mutants/ with every function of the mutated package replaced by a trampoline, then runs the
package's tests twice in one process (a stats pass, then a clean pass) before it mutates anything. A test that reads the
code of brain/ instead of running it cannot pass on that copy; it carries ``reads_source`` and the workflow deselects it.
"""

from __future__ import annotations

import re
import subprocess
import sys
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


def _memory_limit() -> str:
    limit = re.search(r"^ +(ulimit -d .*)$", _workflow(), re.M)
    assert limit is not None, "a mutant can take all of the runner's memory"
    return limit.group(1)


@pytest.mark.no_base_failure(reason=_REASON)
def test_the_mutation_run_limits_memory_before_mutmut_starts() -> None:
    """The limit is inherited, so it has to be set in the same shell before mutmut forks its mutants."""
    workflow = _workflow()
    assert workflow.index(_memory_limit()) < workflow.index("-m mutmut run")


@pytest.mark.skipif(sys.platform != "linux", reason="only Linux enforces `ulimit -d`; the workflow runs on ubuntu")
@pytest.mark.no_base_failure(reason=_REASON)
def test_a_mutant_that_never_stops_appending_gets_a_memory_error() -> None:
    """`size /= 2` for `size *= 2` in reranker._batch_sizes appends forever, over 1 GB a second; mutmut's time limit
    (15 s or more) came too late and the runner was lost near mutant 5000 of brain/memory (#882)."""
    grow = "blocks = []\nfor _ in range(8): blocks.append(bytearray(2**29))"  # 4 GB, never written to
    script = f'{_memory_limit()}; "$1" -c "$2"'
    result = subprocess.run(["bash", "-ec", script, "bash", sys.executable, grow], capture_output=True, text=True, encoding="utf-8")
    assert result.returncode == 1
    assert "MemoryError" in result.stderr


def _item(nodeid: str, marks: list[dict]) -> SimpleNamespace:
    own = [SimpleNamespace(name="reads_source", kwargs=m) for m in marks]
    return SimpleNamespace(nodeid=nodeid, own_markers=own, iter_markers=lambda name: own if name == "reads_source" else [])


@pytest.mark.no_base_failure(reason=_REASON)
def test_a_reads_source_mark_needs_a_reason() -> None:
    pytest_collection_modifyitems([_item("t::ok", [{"reason": "walks reranker.py's AST"}])])
    with pytest.raises(pytest.UsageError, match=r"t::bare: @pytest.mark.reads_source needs reason"):
        pytest_collection_modifyitems([_item("t::bare", [{}])])
