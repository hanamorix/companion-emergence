"""`.github/workflows/runtime-build.yml` PR-trigger paths (final-review finding 11).

`nell update`'s CLI plumbing (brain/cli.py's _update_handler, brain/paths.py's
get_home, brain/bridge/state_file.py's pid_is_alive used by the overlay lock) is
load-bearing for the overlay e2e this workflow runs — a PR touching only those
files should still trigger it.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parents[3]
WORKFLOW = REPO / ".github" / "workflows" / "runtime-build.yml"


def test_pr_trigger_paths_include_the_overlay_cli_plumbing():
    data = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    paths = data[True]["pull_request"]["paths"]  # YAML 1.1 parses bare `on:` as boolean True
    for expected in ("brain/cli.py", "brain/paths.py", "brain/bridge/state_file.py"):
        assert expected in paths, f"{expected} missing from {WORKFLOW}'s PR trigger paths"


@pytest.mark.no_base_failure(reason="it reads workflow files, and the base-failure check does not swap .github/ to the base code")
def test_the_macos_app_check_runs_only_when_the_bundle_changes_and_the_sqlite_check_reruns_with_its_code():
    """#897: macOS runners are scarce, so the .app is built only for a change to what goes into it."""
    app_check = yaml.safe_load((WORKFLOW.parent / "macos-app-check.yml").read_text(encoding="utf-8"))
    assert app_check[True]["pull_request"]["paths"] == [
        "app/build_python_runtime.sh",
        "app/src-tauri/tauri.conf.json",
        ".github/workflows/macos-app-check.yml",
        "scripts/check_bundled_sqlite3.py",  # it runs the app's own repair inside the built app (#838)
    ]
    runtime = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    assert {"brain/utils/sqlite_program.py", "scripts/check_bundled_sqlite3.py"} <= set(runtime[True]["pull_request"]["paths"])
