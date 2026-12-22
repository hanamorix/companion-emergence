"""The weekly mutation run (.github/workflows/mutation.yml) gets past mutmut's first pass (#882).

mutmut copies brain/ into mutants/ with every function of the mutated package replaced by a trampoline, then runs the
package's tests twice in one process (a stats pass, then a clean pass) before it mutates anything. A test that reads the
code of brain/ instead of running it cannot pass on that copy; it carries ``reads_source`` and the workflow deselects it.
"""

from __future__ import annotations

import re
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


@pytest.mark.no_base_failure(reason=_REASON)
def test_each_mutant_drops_the_temp_dirs_of_its_passing_tests() -> None:
    """mutmut's forked children end with os._exit, so pytest's at-exit cleanup of its numbered temp dirs never runs.

    Under the default retention ("all") every mutant's tmp_path dirs stay on disk: about 2 GB per 1000 mutants of
    brain/memory, whose runner died near 5000 (#882). "failed" deletes a passing test's dir at teardown."""
    workflow = _workflow()
    config = workflow[workflow.index("write_config() {") :]
    config = config[: config.index("\n          }")]
    assert "'    -o' '    tmp_path_retention_policy=failed'" in config


def _item(nodeid: str, marks: list[dict]) -> SimpleNamespace:
    own = [SimpleNamespace(name="reads_source", kwargs=m) for m in marks]
    return SimpleNamespace(nodeid=nodeid, own_markers=own, iter_markers=lambda name: own if name == "reads_source" else [])


@pytest.mark.no_base_failure(reason=_REASON)
def test_a_reads_source_mark_needs_a_reason() -> None:
    pytest_collection_modifyitems([_item("t::ok", [{"reason": "walks reranker.py's AST"}])])
    with pytest.raises(pytest.UsageError, match=r"t::bare: @pytest.mark.reads_source needs reason"):
        pytest_collection_modifyitems([_item("t::bare", [{}])])
