"""#618: every ``append_jsonl(..., fsync=<not True>)`` in brain/ must say why with a ``# fsync off:`` comment."""

from __future__ import annotations

import ast
import re
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
MARKER = "# fsync off:"
REASONED = re.compile(r"# fsync off:\s*\S")


def _is_append_jsonl(call: ast.Call) -> bool:
    f = call.func
    return (isinstance(f, ast.Name) and f.id == "append_jsonl") or (
        isinstance(f, ast.Attribute) and f.attr == "append_jsonl"
    )


def find_unreasoned_opt_outs(source: str) -> list[int]:
    """Line numbers of ``append_jsonl`` opt-outs whose nearest comment (call line or the 3 above) has no reason."""
    lines = source.splitlines()
    offending: list[int] = []
    for node in ast.walk(ast.parse(source)):
        if not (isinstance(node, ast.Call) and _is_append_jsonl(node)):
            continue
        for kw in node.keywords:
            if kw.arg == "fsync" and not (isinstance(kw.value, ast.Constant) and kw.value.value is True):
                first = node.lineno
                window = lines[max(first - 4, 0) : first]
                nearest = next((line for line in reversed(window) if "#" in line), "")
                if not REASONED.search(nearest):
                    offending.append(first)
    return sorted(offending)


@pytest.mark.no_base_failure(
    reason="tests the guard's own checker on synthetic source, so swapping brain/ to the old code cannot change it"
)
def test_the_checker_wants_a_reason_on_the_nearest_comment() -> None:
    reasoned = "# fsync off: a rebuildable cache\nappend_jsonl(p, r, fsync=False)\n"
    bare = "# fsync off:\nappend_jsonl(p, r, fsync=False)\n"
    belongs_to_another_call = (
        "# fsync off: for the call above\n"
        "append_jsonl(p, r, fsync=False)\n"
        "x = 1\n"
        "# an ordinary comment\n"
        "append_jsonl(p, r, fsync=False)\n"
    )
    assert find_unreasoned_opt_outs(reasoned) == []
    assert find_unreasoned_opt_outs(bare) == [2]
    assert find_unreasoned_opt_outs(belongs_to_another_call) == [5]


def _scan_brain() -> list[str]:
    missing: list[str] = []
    for path in sorted((REPO / "brain").rglob("*.py")):
        source = path.read_text(encoding="utf-8")
        missing += [f"{path.relative_to(REPO).as_posix()}:{n}" for n in find_unreasoned_opt_outs(source)]
    return missing


@pytest.fixture(scope="module")
def unreasoned_in_brain() -> list[str]:
    """The scan of the real brain/ tree, run once in setup: parsing every file grows with the tree and used 2.1 s of CPU
    on CI, which belongs to no one test (the call-phase budget, as in #665 and #787)."""
    return _scan_brain()


def test_every_fsync_opt_out_states_its_reason(unreasoned_in_brain: list[str]) -> None:
    assert not unreasoned_in_brain, (
        f"append_jsonl fsync opt-outs without a '{MARKER} <reason>' comment: {unreasoned_in_brain}"
    )


@pytest.mark.no_base_failure(
    reason="the change is in this test file, which the base check keeps at the PR head; against main's version of the "
    "file it fails (the test there takes no fixture and scans the tree itself)"
)
def test_the_real_tree_is_scanned_in_setup_not_in_the_budgeted_call(monkeypatch: pytest.MonkeyPatch) -> None:
    """Setup is not budgeted, so the scan belongs in a module fixture; the test itself only checks the result."""
    def scanned_in_the_call() -> list[str]:
        raise AssertionError("the test called _scan_brain() itself, in its budgeted call phase")

    monkeypatch.setattr(sys.modules[__name__], "_scan_brain", scanned_in_the_call)
    test_every_fsync_opt_out_states_its_reason(unreasoned_in_brain=[])
