"""`.github/workflows/test.yml` runs the test-growth guard on pull requests, and the guard can block (#746, #856).

These pin what a YAML or pyproject edit could quietly drop: the job exists, it calls the guard with `--enforce` as its
last word, nothing hides a red result, and the `large_grid` marker the guard reads is registered.
"""

from __future__ import annotations

import tomllib
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parents[3]
WF = yaml.safe_load((REPO / ".github" / "workflows" / "test.yml").read_text(encoding="utf-8"))
JOBS = WF["jobs"]

# The base check keeps .github/ and pyproject.toml at the PR head, so a test that reads only those passes there by
# construction; each of these fails against main's files (checked by hand, #746).
_HEAD_ONLY = pytest.mark.no_base_failure(
    reason="reads only test.yml and pyproject.toml, which the base check keeps at the PR head; fails against main's (#746)"
)


def _guard_step():
    (step,) = [s for s in JOBS["test-growth-guard"]["steps"] if "guard_test_growth.py" in s.get("run", "")]
    return step


@_HEAD_ONLY
def test_the_guard_job_exists_and_nothing_in_it_hides_a_red_result():
    job = JOBS["test-growth-guard"]
    assert job["name"] == "test growth guard"
    assert job["if"] == "github.event_name == 'pull_request'"
    assert job["runs-on"] == "ubuntu-latest"
    assert job["timeout-minutes"] == 15
    # A flag, a guard that can't judge and a guard that crashes are all red (#856).
    assert [part.get("name") for part in (job, *job["steps"]) if "continue-on-error" in part] == []


@_HEAD_ONLY
def test_the_guard_step_ends_with_the_enforcing_call():
    assert JOBS["test-growth-guard"]["steps"][0]["with"]["fetch-depth"] == 0
    # The last line is the whole call, so nothing after it (`|| true`) can swallow its exit status.
    assert _guard_step()["run"].strip().splitlines()[-1] == (
        'uv run python scripts/guard_test_growth.py --base "$base" --head HEAD --enforce'
    )


@_HEAD_ONLY
def test_a_branch_without_the_script_gets_a_notice_and_passes():
    first = _guard_step()["run"].lstrip().splitlines()[0]
    assert first == (
        'if [ ! -f scripts/guard_test_growth.py ]; then echo "::notice::this branch predates the test-growth guard;'
        ' merge main to get its report"; exit 0; fi'
    )


@_HEAD_ONLY
def test_the_large_grid_marker_is_registered_with_a_mandatory_reason():
    data = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))
    markers = data["tool"]["pytest"]["ini_options"]["markers"]
    entries = [m for m in markers if m.startswith("large_grid(reason, ids)")]
    assert len(entries) == 1
    assert "ids" in entries[0] and "mandatory" in entries[0]
