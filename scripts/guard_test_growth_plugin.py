"""pytest plugin for the test-growth guard (#746): record each collected test as a JSON row.

The guard loads this with ``-p guard_test_growth_plugin`` during ``pytest --collect-only`` and reads the rows from
the file named by ``TGG_ROWS_FILE``.
"""

from __future__ import annotations

import json
import os

MARKER = "large_grid"


def _function_marks(item):
    function = getattr(item, "function", None)
    return [m for m in getattr(function, "pytestmark", []) if m.name == MARKER]


def _groups(item, params: dict) -> list[list[str]]:
    """The argnames of each ``parametrize`` mark: one decorator over a written-out table is one axis.

    Params no mark names (a parametrized fixture's, ``pytest_generate_tests``') are left out; the rules count
    each of those as its own axis.
    """
    groups = []
    for mark in item.iter_markers("parametrize"):
        names = mark.args[0] if mark.args else mark.kwargs.get("argnames", ())
        if isinstance(names, str):
            names = names.split(",")
        group = [name.strip() for name in names if name.strip() in params]
        if group:
            groups.append(group)
    return groups


def _valid_ids(value) -> bool:
    """A grant is a whole number of ids, at least one; ``True`` is an int in Python but not a count."""
    return isinstance(value, int) and not isinstance(value, bool) and value >= 1


def _row(item) -> dict:
    from tests.no_base_failure import marker_problems

    callspec = getattr(item, "callspec", None)
    params = {name: repr(value) for name, value in callspec.params.items()} if callspec else {}
    function_marks = _function_marks(item)
    problems = marker_problems([item], MARKER)
    own = [m for m in getattr(item, "own_markers", []) if m.name == MARKER]
    if any(m not in function_marks for m in own):
        problems.append(f"{item.nodeid}: @pytest.mark.{MARKER} is on a pytest.param; mark the test function itself")
    if any(not _valid_ids(m.kwargs.get("ids")) for m in function_marks):
        problems.append(f"{item.nodeid}: @pytest.mark.{MARKER} needs ids=N, the number of ids it is granted for")
    return {
        "nodeid": item.nodeid,
        "params": params,
        "groups": _groups(item, params),
        "large_grid": [m.kwargs["reason"] for m in function_marks if isinstance(m.kwargs.get("reason"), str)],
        "large_grid_ids": [m.kwargs["ids"] for m in function_marks if _valid_ids(m.kwargs.get("ids"))],
        "problems": problems,
    }


def pytest_collection_finish(session):
    path = os.environ.get("TGG_ROWS_FILE")
    if not path:
        return
    with open(path, "w", encoding="utf-8") as handle:
        json.dump([_row(item) for item in session.items], handle)
