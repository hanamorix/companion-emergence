"""Ratchet: no new hand-rolled temp-plus-replace in brain/ outside the shared writer (#465 C2).

Every state file is written through ``brain.utils.atomic_write`` (a unique temp per save, a bounded retry of a Windows
PermissionError on the replace, fsync, cleanup). This test fails when ``brain/`` gains a call of one of these forms
that is not on a line carrying an explicit exemption marker with a reason::

    os.replace(a, b)  # atomic-write: ok -- <why this is not a hand-rolled atomic write>

Flagged forms (RUNNER PROPOSAL, see 1-spec.md section 4): ``os.replace/rename/renames`` (and ``from os import`` of them),
a method call ``X.replace(arg)`` / ``X.rename(arg)`` with exactly one positional argument and no keywords (the ``Path``
forms), ``tempfile.mkstemp``, ``shutil.move``, and the retry helpers ``replace_file`` / ``retry_transient`` of
``brain.utils.file_ops`` (so a helper cannot be a way round the check). A bare ``replace(obj, a=1)`` that came from
``dataclasses`` is not a file replace and is not flagged: from-imports are resolved by their origin module.

The marker must sit on one of the source lines of the call itself. A marker on lines with no flagged call is a stale
marker and fails, as does a marker with no reason. The exact number of markers in ``brain/`` is pinned, so a drive-by
marker is a visible diff. The two modules that hold the shared writer and the shared retried rename,
``brain/utils/atomic_write.py`` and ``brain/utils/file_ops.py``, are the only files skipped. Markers on pure-move sites (a plain rename of a finished file) are main's ruling, not the owner's original
wording (the owner named the exclusive-create cases).

Aliased imports (``import os as _os``, ``import shutil as sh``) and the ``.replace(target=...)`` keyword spelling are
resolved. Not seen (known limits): a ``replace`` fetched with ``getattr``, ``functools.partial(os.replace, ...)``,
``os.link`` plus unlink, an unbound ``Path.replace(a, b)``, and, by design OUT OF SCOPE, a plain truncating
``write_text`` / ``write_bytes`` straight to a state file's final name (no replace is involved, so there is nothing to
flag; the heal defaults of #511 were that kind of write and are fixed at their sites, not by this check).
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SHARED_WRITERS = ("brain/utils/atomic_write.py", "brain/utils/file_ops.py")
MARKER = re.compile(r"#\s*atomic-write:\s*ok\b(?:\s*--\s*(\S.*?)?)?\s*$")
RETRY_HELPERS = {"replace_file", "retry_transient"}
OS_FUNCS = {"replace", "rename", "renames"}

# The exact number of markers in brain/ (1-spec.md section 3): 14 from the base scan, the staging publish and the two
# shutil.move directory moves. (The three heal moves of attempt_heal.py's text heal went with `attempt_heal_text` when json_io's
# shared text read replaced it, #838 step 8: 21 - 3 = 18.) (The base scan had 15 until #524 replaced the
# whole-buffer poison rename in brain/ingest/pipeline.py with a span-only append, which has no rename to mark.) Plus one
# for the settings migration, which renames the finished old tunables.json aside as its backup (#529). (The emotion rebuild's
# move-aside of an unreadable state copy, SW4, is gone: an unreadable state is simply replaced by the rebuild's write, owner S88.
# The x10 fix's queue step had one more, for the replace of a checked `<file>.x10tmp` copy; it is gone since the step rewrites
# each file once with `write_jsonl_bytes`, owner S84.) #754 replaced the migrators' five persona-folder moves (three renames
# in cli.py and emergence_kit.py, and both shutil.move moves) with the four renames of the one shared install in
# brain/migrator/install_swap.py (the first-install rename, the move aside, the rename in, and the put-back after a failed
# rename in): 20 - 5 + 4. Plus one for the works merge, which renames the old data/works.db (and any sidecars) aside as
# works.db.migrated (#606). Plus one for the protected-folder identities file, whose remember step moves a corrupt copy
# aside before starting fresh (#704, S8). (known_names.py's two, the corrupt database and its journal moved aside, went with its
# own mover `_rename_aside` when the one database mover of sqlite_open.py replaced it, which moves through
# `damaged_files.move_aside`: 18 - 2 = 16, #838 step 19, spec 8.1.) Plus one for the hourly database copy, which renames a
# finished, checked copy onto `<name>.bak1` (brain/health/db_copy.py, #838 step 20, spec 8.3). Plus one for the daily copy of a
# log, which renames a finished, read-back copy into `backups/` (brain/health/daily_copy.py, #838 step 28, spec 7.7). Plus one
# for the backup zips, which renames a finished, tested copy of a zip onto it (brain/health/backup_zip.py, #838 step 29, 7.9).
# Plus one for the queue files that cannot be read: the undo of a move into damaged_files/ (brain/health/unreadable.py, #838
# step 26d, spec 2.3; the moves themselves are `damaged_files.move_aside`'s).
# Plus two for the repair of a damaged database (brain/bridge/db_repair.py, #838 step 24, 8.7): a temp copy put in place over
# a temp that is there, and a checked copy published over the damaged database.
# Minus one for #838 step 10: protected_memory's own move of a corrupt file aside is gone (the shared heal does it).
# Plus one for a judge folder that cannot move into damaged_files/: it is renamed beside itself (brain/memory/judge_selftune.py,
# #838 step 11e, spec 3.10).
# Plus three for a damaged backup zip made new (brain/health/backup_zip.py, #838 step 40, 7.8): the publish of the checked new
# zip, the moved zip going back after a refused publish, and the checked zip a killed run left taking its empty place.
EXPECTED_MARKERS = 25


def flagged_calls(source: str, tree: ast.Module | None = None) -> list[tuple[int, int, str]]:
    """(first line, last line, kind) of each flagged call in ``source`` (``tree``: its parse, to skip parsing again)."""
    tree = ast.parse(source) if tree is None else tree
    bound: dict[str, str] = {}  # local name -> flagged kind, for from-imports of os / tempfile / shutil
    module_alias: dict[str, str] = {}  # local name -> "os" / "tempfile" / "shutil" for `import os as _os`
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.asname and a.name in ("os", "tempfile", "shutil"):
                    module_alias[a.asname] = a.name
        elif isinstance(node, ast.ImportFrom):
            for a in node.names:
                local = a.asname or a.name
                if node.module == "os" and a.name in OS_FUNCS:
                    bound[local] = f"os.{a.name}"
                elif node.module == "tempfile" and a.name == "mkstemp":
                    bound[local] = "tempfile.mkstemp"
                elif node.module == "shutil" and a.name == "move":
                    bound[local] = "shutil.move"
    out: list[tuple[int, int, str]] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        f = node.func
        kind: str | None = None
        if isinstance(f, ast.Name):
            if f.id in bound:
                kind = bound[f.id]
            elif f.id in RETRY_HELPERS:
                kind = f"retry-helper:{f.id}"
        elif isinstance(f, ast.Attribute):
            base = f.value.id if isinstance(f.value, ast.Name) else None
            base = module_alias.get(base, base)
            if base == "os" and f.attr in OS_FUNCS:
                kind = f"os.{f.attr}"
            elif base == "tempfile" and f.attr == "mkstemp":
                kind = "tempfile.mkstemp"
            elif base == "shutil" and f.attr == "move":
                kind = "shutil.move"
            elif f.attr in RETRY_HELPERS:
                kind = f"retry-helper:{f.attr}"
            elif f.attr in ("replace", "rename") and base != "dataclasses" and _path_form(node):
                kind = f"path.{f.attr}"
        if kind:
            out.append((node.lineno, node.end_lineno or node.lineno, kind))
    return out


def _path_form(call: ast.Call) -> bool:
    """``X.replace(dst)`` (one positional, no keywords) or ``X.replace(target=dst)`` (the keyword spelling)."""
    if len(call.args) == 1 and not call.keywords:
        return True
    return not call.args and [k.arg for k in call.keywords] == ["target"]


def check_source(source: str, rel: str, tree: ast.Module | None = None) -> tuple[list[str], int]:
    """(errors, number of valid markers) for one file (``tree``: its parse, to skip parsing again)."""
    errors: list[str] = []
    lines = source.splitlines()
    marker_lines: dict[int, str | None] = {}
    for i, text in enumerate(lines, start=1):
        m = MARKER.search(text)
        if m:
            marker_lines[i] = m.group(1)
    for ln, reason in marker_lines.items():
        if not reason:
            errors.append(f"{rel}:{ln}: atomic-write marker without a reason")
    calls = flagged_calls(source, tree)
    covered: set[int] = set()
    for first, last, kind in calls:
        own = [ln for ln in marker_lines if first <= ln <= last]
        if own and marker_lines[own[0]]:
            covered.update(own)
        else:
            errors.append(
                f"{rel}:{first}: {kind} outside the shared writer needs an atomic-write marker"
            )
    for ln, reason in marker_lines.items():
        if reason and ln not in covered:
            errors.append(f"{rel}:{ln}: stale atomic-write marker (no flagged call on its lines)")
    return errors, len(covered)


def scan_tree() -> tuple[list[str], int]:
    """``check_source`` over every file of ``brain/``, from the process-wide parsed copy (tests/source_tree.py)."""
    from tests.source_tree import brain_sources, brain_trees

    trees = brain_trees()
    errors: list[str] = []
    markers = 0
    for rel, source in brain_sources().items():
        if rel in SHARED_WRITERS:
            continue
        errs, n = check_source(source, rel, trees[rel])
        errors += errs
        markers += n
    return errors, markers


def test_brain_has_no_unmarked_hand_rolled_replace_and_the_marker_count_is_pinned() -> None:
    errors, markers = scan_tree()
    assert errors == []
    assert markers == EXPECTED_MARKERS, f"{markers} markers; the pin is {EXPECTED_MARKERS}"


def test_the_two_owner_named_exclusive_create_cases_carry_their_why() -> None:
    for rel in ("brain/memory/cost_series.py", "brain/memory/embeddings.py"):
        text = (REPO / rel).read_text(encoding="utf-8")
        reasons = [m.group(1) for line in text.splitlines() if (m := MARKER.search(line))]
        assert reasons and all(r for r in reasons), rel


# --- the oracle can fail: a table of synthetic snippets (ST1.5f) -------------------------------------------------

FLAGGED = {
    "os.replace": "import os\nos.replace(a, b)\n",
    "os.rename": "import os\nos.rename(a, b)\n",
    "os.renames": "import os\nos.renames(a, b)\n",
    "from os import replace": "from os import replace\nreplace(a, b)\n",
    "from os import rename as mv": "from os import rename as mv\nmv(a, b)\n",
    "path.replace": "def f(tmp, dst):\n    tmp.replace(dst)\n",
    "path.rename": "def f(tmp, dst):\n    tmp.rename(dst)\n",
    "mkstemp": "import tempfile\nfd, name = tempfile.mkstemp()\n",
    "from tempfile import mkstemp": "from tempfile import mkstemp\nmkstemp()\n",
    "shutil.move": "import shutil\nshutil.move(a, b)\n",
    "retry helper by name": "replace_file(a, b)\n",
    "retry helper by attribute": "file_ops.retry_transient(lambda: 1)\n",
    "replace_file by attribute": "file_ops.replace_file(a, b)\n",
    "path.replace(target=...)": "def f(tmp, dst):\n    tmp.replace(target=dst)\n",
    "path.rename(target=...)": "def f(tmp, dst):\n    tmp.rename(target=dst)\n",
    "aliased os": "import os as _os\n_os.replace(a, b)\n",
    "aliased os.rename": "import os as o\no.rename(a, b)\n",
    "aliased shutil": "import shutil as sh\nsh.move(a, b)\n",
    "aliased tempfile": "import tempfile as tf\ntf.mkstemp()\n",
}
LOOK_ALIKES = {
    "str.replace": "x = s.replace('a', 'b')\n",
    "datetime.replace": "x = dt.replace(tzinfo=None)\n",
    "dataclasses.replace attr": "import dataclasses\ndataclasses.replace(o)\n",
    "from dataclasses import replace (module level)": "from dataclasses import replace\ny = replace(o, a=1)\n",
    "from dataclasses import replace (function local)": "def f(o):\n    from dataclasses import replace\n    return replace(o, a=1)\n",
    "dc_replace alias": "def f(o):\n    from dataclasses import replace as dc_replace\n    return dc_replace(o)\n",
    "os.path.join": "import os\nos.path.join(a, b)\n",
    "os.link": "import os\nos.link(a, b)\n",
    "aliased os, non-replace call": "import os as _os\n_os.path.join(a, b)\n",
    "datetime.replace with a target-free keyword": "x = dt.replace(tzinfo=None, microsecond=0)\n",
}


def test_every_flagged_form_is_flagged() -> None:
    for name, src in FLAGGED.items():
        assert flagged_calls(src), name


def test_look_alikes_are_not_flagged() -> None:
    for name, src in LOOK_ALIKES.items():
        assert flagged_calls(src) == [], name


def test_a_marker_with_a_reason_on_the_calls_own_lines_exempts_it() -> None:
    ok = "import os\nos.replace(a, b)  # atomic-write: ok -- moving a finished file, not writing one\n"
    assert check_source(ok, "x.py") == ([], 1)
    multi = "import os\nos.replace(\n    a,  # atomic-write: ok -- the marker may sit on any line of the call\n    b,\n)\n"
    assert check_source(multi, "x.py") == ([], 1)


def test_a_marker_without_a_reason_fails() -> None:
    errors, _ = check_source("import os\nos.replace(a, b)  # atomic-write: ok\n", "x.py")
    assert any("without a reason" in e for e in errors)
    errors, _ = check_source("import os\nos.replace(a, b)  # atomic-write: ok --\n", "x.py")
    assert any("without a reason" in e for e in errors)


def test_a_marker_on_lines_with_no_flagged_call_is_stale_and_fails() -> None:
    errors, _ = check_source("x = 1  # atomic-write: ok -- nothing here is flagged\n", "x.py")
    assert any("stale" in e for e in errors)
    # a neighbouring call's marker cannot exempt a different call
    src = "import os\nos.replace(a, b)  # atomic-write: ok -- first\n\nos.rename(c, d)\n"
    errors, _ = check_source(src, "x.py")
    assert len(errors) == 1 and "os.rename" in errors[0]


def test_an_unmarked_flagged_call_fails() -> None:
    errors, _ = check_source("import os\nos.replace(a, b)\n", "x.py")
    assert errors and "needs an atomic-write marker" in errors[0]
