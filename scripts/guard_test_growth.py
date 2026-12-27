#!/usr/bin/env python3
"""Report how much a pull request grows the test suite, and flag the growth that costs more than it proves (#746).

The guard collects the whole suite at the merge-base and at the head (``pytest --collect-only``, with
``guard_test_growth_plugin`` recording each collected item) and prints a markdown summary: counts for every test file
the PR changes and every other file whose ids changed, then these flags.

* scanner test: its parametrize values are built by scanning the repository (a glob, ``ls-files`` ...);
* cross-product grid: stacked parametrize axes whose ids outnumber the sum of the axis sizes;
* single-axis grid larger than the change: more new ids than changed product lines;
* likely duplicates: new tests whose normalised bodies nearly match a test in the same folder.

A test function that was only renamed or moved is matched by its body and not judged as new. A file that failed to
collect at base is listed as not compared and raises no flag. When the PR changes no file under ``tests/``, the growth
is counted and nothing is flagged.

``@pytest.mark.large_grid(reason="...", ids=N)`` on a test function justifies a flag while the function has at most N
ids. Without ``--enforce`` the exit status is 0; with it, an unjustified scanner or cross-product flag, or a marker
problem, gives 1. The guard returns 1 in both modes when it cannot judge (a collection that failed or disagrees with
itself, a head file that does not parse), and exits 2 on a usage or git error. The summary also goes to
``$GITHUB_STEP_SUMMARY`` when that is set.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_PLUGIN = "guard_test_growth_plugin"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, _HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # before exec_module: dataclasses look the module up
    spec.loader.exec_module(module)
    return module


ntf = _load("new_tests_fail_on_base")
rules = _load("guard_test_growth_rules")


class CannotJudgeError(Exception):
    """The guard cannot give a trustworthy report; never a silent pass."""


def _collect_head(tree: Path, plugin_dir: Path, rows_file: Path) -> tuple[list[str], list[dict]]:
    """Node ids and plugin rows of the whole suite collected in the head ``tree``."""
    env_extra = {"NTFOB_PLUGIN_DIR": str(plugin_dir), "TGG_ROWS_FILE": str(rows_file)}
    args = ["--collect-only", "-q", "--continue-on-collection-errors", "-p", _PLUGIN]
    res = ntf._pytest(sys.executable, tree, env_extra, args)
    if res.returncode not in (0, 5):
        raise CannotJudgeError(f"collecting in {tree.name} exited {res.returncode}:\n{(res.stdout + res.stderr)[-1500:]}")
    ids = ntf.parse_collected(res.stdout)
    expected = 0 if res.returncode == 5 else ntf.collected_count(res.stdout)
    if expected != len(ids):
        raise CannotJudgeError(f"collecting in {tree.name}: pytest reported {expected} tests, {len(ids)} ids were read from its output")
    try:
        rows = json.loads(rows_file.read_text(encoding="utf-8"))
    except (OSError, ValueError) as err:
        raise CannotJudgeError(f"the plugin rows of {tree.name} are missing or unreadable: {err}") from err
    if {row["nodeid"] for row in rows} != set(ids):
        raise CannotJudgeError(f"the plugin rows of {tree.name} do not match the collected ids")
    return ids, rows


def _collect_base(tree: Path) -> tuple[list[str], list[str]]:
    """Node ids of the whole suite collected in the base ``tree``, and the paths that failed to collect there.

    The base tree runs with the PR's environment, so a file can fail there through no fault of its own (a dependency
    the PR removed or bumped): pytest's ``ERROR <path>`` lines name those files.
    """
    res = ntf._pytest(sys.executable, tree, {}, ["--collect-only", "-q", "--continue-on-collection-errors"])
    if res.returncode not in (0, 1, 2, 5):
        raise CannotJudgeError(f"collecting in {tree.name} exited {res.returncode}:\n{(res.stdout + res.stderr)[-1500:]}")
    # "ERROR <path>" or "ERROR <path> - <message>"; the path can hold spaces.
    errors = sorted({m.group(1).partition("::")[0] for m in re.finditer(r"^ERROR (.+?)(?: - |$)", res.stdout, re.M)})
    if res.returncode in (1, 2) and not errors:
        raise CannotJudgeError(
            f"collecting in {tree.name} exited {res.returncode} without naming a file:\n{(res.stdout + res.stderr)[-1500:]}"
        )
    ids = ntf.parse_collected(res.stdout)
    printed = ntf.collected_count(res.stdout)
    if printed is None and re.search(r"^no tests collected", res.stdout, re.M):
        printed = 0
    if printed != len(ids):
        raise CannotJudgeError(f"collecting in {tree.name}: pytest reported {printed} tests, {len(ids)} ids were read from its output")
    return ids, errors


def _read(tree: Path, path: str) -> str:
    return (tree / path).read_text(encoding="utf-8")


def _bodies(tree: Path, path: str) -> dict[str, list[str]]:
    try:
        found = rules.test_bodies(_read(tree, path))
    except SyntaxError as err:
        raise CannotJudgeError(f"{path} does not parse: {err}") from err
    return {f"{path}::{name}": tokens for name, tokens in found.items()}


def _scanners(tree: Path, files: Sequence[str]) -> set[str]:
    out: set[str] = set()
    for path in files:
        try:
            found = rules.scanner_tests(_read(tree, path))
        except SyntaxError as err:
            raise CannotJudgeError(f"{path} does not parse: {err}") from err
        out |= {f"{path}::{name}" for name in found}
    return out


def _duplicates(tree: Path, files: Sequence[str], new_ids: set[str]) -> list[tuple[str, str, float]]:
    new_functions = {rules.function_of(i) for i in new_ids}
    new: dict[str, list[str]] = {}
    for path in files:
        new.update({k: v for k, v in _bodies(tree, path).items() if k in new_functions})
    pool: dict[str, list[str]] = {}
    for folder in sorted({str(Path(p).parent.as_posix()) for p in files}):
        # The test files directly in the folder, named as the new-tests check names them: test_*.py or *_test.py.
        siblings = {*(tree / folder).glob("test_*.py"), *(tree / folder).glob("*_test.py")}
        for sibling in sorted(siblings):
            pool.update(_bodies(tree, sibling.relative_to(tree).as_posix()))
    return rules.likely_duplicates(new, pool)


def _product_diff(repo: Path, base: str, head: str) -> str:
    """The ``-U0`` diff the budget is counted from, as UTF-8 text, free of the user's diff drivers and colour."""
    res = subprocess.run(
        [
            "git", "-c", "core.quotepath=false", "diff", "-U0", "--no-color", "--no-ext-diff", "--no-textconv",
            "--src-prefix=a/", "--dst-prefix=b/", base, head,
        ],
        cwd=repo,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if res.returncode != 0:
        print(f"git diff {base} {head} failed ({res.returncode}): {res.stderr.strip()}", file=sys.stderr)
        raise SystemExit(2)
    return res.stdout


def _judge(
    repo: Path, base: str, head: str, files: list[str], renamed: dict[str, str], deleted: list[str], scratch: Path, *, judged: bool
) -> rules.Report:
    plugin_dir = scratch / "plugin"
    plugin_dir.mkdir()
    shutil.copyfile(_HERE / f"{_PLUGIN}.py", plugin_dir / f"{_PLUGIN}.py")
    head_tree, base_tree = scratch / "head", scratch / "base"
    ntf._git(repo, "worktree", "add", "--detach", str(head_tree), head)
    ntf._git(repo, "worktree", "add", "--detach", str(base_tree), base)

    head_ids, head_rows = _collect_head(head_tree, plugin_dir, scratch / "head_rows.json")
    base_ids, base_errors = _collect_base(base_tree)
    old_to_new = {old: new for new, old in renamed.items()}
    # A file renamed or moved out of a path that failed at base has no base ids either, wherever it now lives.
    moved_out = {new for new, old in renamed.items() if rules.is_not_compared(old, base_errors)}
    not_compared = sorted({old_to_new.get(path, path) for path in base_errors} | moved_out)

    def compared(path: str) -> bool:
        return not rules.is_not_compared(path, not_compared)

    base_set = ntf.remap_base_ids(base_ids, renamed)
    head_set = set(head_ids)
    # A function in a file that wasn't compared has no base to be renamed from, so it doesn't take part in pairing.
    pairs = _renames(base_tree, head_tree, base_set, {i for i in head_set if compared(_path_of(i))}, renamed)
    new_ids = {i for i in head_set - rules.remap_functions(base_set, pairs) if compared(_path_of(i))}

    # Every changed test file, plus every other file whose ids changed (a conftest can change an untouched file's).
    # A file that failed at base is listed on its own instead: a 0 → N row would read as all new.
    changed_paths = {_path_of(i) for i in base_set ^ head_set}
    counts = rules.count_files(
        sorted(p for p in {*files, *deleted, *changed_paths} if compared(p)), base_set, head_set
    )
    scan_files = sorted({*files, *(_path_of(i) for i in new_ids)})
    return rules.build_report(
        counts=counts,
        head_rows=head_rows,
        new_ids=new_ids,
        scanners=_scanners(head_tree, scan_files),
        budget=rules.product_lines(_product_diff(repo, base, head)),
        duplicates=_duplicates(head_tree, files, new_ids),
        renames=pairs,
        not_compared=not_compared,
        judged=judged,
    )


def _path_of(nodeid: str) -> str:
    return nodeid.partition("::")[0]


def _renames(base_tree: Path, head_tree: Path, base_set: set[str], head_set: set[str], renamed: dict[str, str]) -> list[tuple[str, str, float]]:
    """Pair test functions with ids at base only to ones with ids at head only, by body (ids are on head paths).

    A vanished function's body is read at base from its file's old path. A base file that does not parse collected
    no ids there, so it has no vanished functions to read.
    """
    base_functions = {rules.function_of(i) for i in base_set}
    head_functions = {rules.function_of(i) for i in head_set}
    gone, new = base_functions - head_functions, head_functions - base_functions
    vanished: dict[str, list[str]] = {}
    for path in sorted({_path_of(f) for f in gone}):
        found = rules.test_bodies(_read(base_tree, renamed.get(path, path)))
        vanished.update({k: v for name, v in found.items() if (k := f"{path}::{name}") in gone})
    fresh: dict[str, list[str]] = {}
    for path in sorted({_path_of(f) for f in new}):
        fresh.update({k: v for k, v in _bodies(head_tree, path).items() if k in new})
    return rules.pair_renames(vanished, fresh)


def run(repo: Path, base: str, head: str, *, enforce: bool) -> int:
    base = ntf._git(repo, "rev-parse", base).strip()
    head = ntf._git(repo, "rev-parse", head).strip()
    base = ntf._git(repo, "merge-base", base, head).strip()
    entries = ntf.parse_name_status(ntf._git(repo, "diff", "--name-status", "-M30%", "-z", base, head))
    files, renamed = ntf.changed_test_files(entries)
    deleted = sorted({old for status, old, _ in entries if status == "D" and ntf.is_test_file(old)})
    print(f"base {base[:10]}  head {head[:10]}  changed test files: {len(files) + len(deleted)}")
    # A PR that changes nothing under tests/ still has its growth counted, but none of it is flagged (#856).
    judged = any(path.startswith("tests/") for _, old, new in entries for path in (old, new))

    scratch = Path(tempfile.mkdtemp(prefix="tgg-")).resolve()
    try:
        report = _judge(repo, base, head, files, renamed, deleted, scratch, judged=judged)
    except CannotJudgeError as err:
        _emit(f"the guard can't judge this PR: {str(err).rstrip()}\n")
        return 1
    finally:
        for tree in (scratch / "head", scratch / "base"):
            if tree.exists():
                ntf._git(repo, "worktree", "remove", "--force", str(tree), check=False)
        shutil.rmtree(scratch, ignore_errors=True)

    _emit(rules.render_summary(report))
    return rules.exit_status(report, enforce=enforce)


def _emit(text: str) -> None:
    """Print ``text`` and append it to ``$GITHUB_STEP_SUMMARY`` when that is set."""
    print(text, end="" if text.endswith("\n") else "\n")
    target = os.environ.get("GITHUB_STEP_SUMMARY")
    if target:
        with open(target, "a", encoding="utf-8") as handle:
            handle.write(text)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True, help="the branch or commit the PR started from; the guard uses its merge-base with --head")
    ap.add_argument("--head", default="HEAD", help="the PR head commit (default HEAD)")
    ap.add_argument("--repo", default=".", help="repository root (default .)")
    ap.add_argument("--enforce", action="store_true", help="exit 1 on an unjustified scanner or cross-product flag or a marker problem")
    ns = ap.parse_args(argv)
    return run(Path(ns.repo).resolve(), ns.base, ns.head, enforce=ns.enforce)


if __name__ == "__main__":
    sys.exit(main())
