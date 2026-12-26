"""#838 3.12 (A-82): `nell migrate --output` deletes nothing. It refuses a kindled's own folder, a folder that overlaps the input
and a folder in use; otherwise it builds beside the output folder and moves what was there to `<name>.backup-<time>`.
`--install-as` refuses an input folder that overlaps the persona's folder or its `<name>.new`.

Every path here is under ``tmp_path``: :func:`_run` asserts it before each run."""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pytest

from brain.bridge.daemon import LOCKFILE, acquire_lock, release_lock
from brain.memory.store import Memory, MemoryStore
from brain.migrator import install_swap
from brain.migrator.cli import build_parser
from brain.paths import get_home
from brain.utils import file_ops

SOURCES = ("nellbrain", "emergence-kit")


@pytest.fixture(autouse=True)
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    home = tmp_path.resolve() / "home"
    home.mkdir()
    monkeypatch.setenv("KINDLED_HOME", str(home))
    monkeypatch.delenv("NELLBRAIN_HOME", raising=False)
    assert get_home() == home
    return home


def _record(mem_id: str) -> dict:
    return {
        "id": mem_id,
        "content": f"from the source {mem_id}",
        "memory_type": "conversation",
        "domain": "us",
        "created_at": "2024-01-01T00:00:00+00:00",
        "emotions": {},
    }


def _source(root: Path, source: str, memories: str | None = None) -> Path:
    """A made-up import source. ``memories``: the memory file's text, None for two good records."""
    root.mkdir(parents=True, exist_ok=True)
    text = json.dumps([_record("m1"), _record("m2")]) if memories is None else memories
    (root / "memories_v2.json").write_text(text, encoding="utf-8")
    if source == "nellbrain":
        (root / "connection_matrix_ids.json").write_text(json.dumps(["m1", "m2"]), encoding="utf-8")
        np.save(root / "connection_matrix.npy", np.array([[0.0, 0.5], [0.5, 0.0]], dtype=np.float32))
        (root / "hebbian_state.json").write_text("{}", encoding="utf-8")
    return root


def _kindled(folder: Path) -> Path:
    """A made-up kindled's folder."""
    (folder / "active_conversations").mkdir(parents=True)
    (folder / "active_conversations" / "c1.jsonl").write_text('{"text": "hello Bob"}\n', encoding="utf-8")
    (folder / "voice.md").write_text("her voice", encoding="utf-8")
    (folder / "persona_config.json").write_text('{"user_name": "Bob"}', encoding="utf-8")
    store = MemoryStore(db_path=folder / "memories.db")
    memory = Memory(
        id="hers",
        content="her own memory",
        memory_type="conversation",
        domain="us",
        created_at=datetime(2024, 1, 1, tzinfo=UTC),
    )
    store.create(memory, fold=False, check_names=False)
    store.close()
    fd = acquire_lock(folder)
    assert fd is not None
    release_lock(folder, fd)
    return folder


def _snapshot(folder: Path) -> dict[str, str]:
    """Every name under ``folder`` with its bytes' hash (a link with its target), links not followed. The start lock's bytes are
    not compared: whoever takes it writes a process id there."""
    found: dict[str, str] = {}
    for root, dirs, files in os.walk(folder):
        for name in dirs + files:
            path = Path(root, name)
            rel = path.relative_to(folder).as_posix()
            if path.is_symlink():
                found[rel] = f"-> {os.readlink(path)}"
            elif path.is_dir():
                found[rel + "/"] = "dir"
            elif name == LOCKFILE:
                found[rel] = "lock"
            else:
                found[rel] = hashlib.sha256(path.read_bytes()).hexdigest()[:12]
    return found


def _run(tmp_path: Path, source: str, input_dir: Path, output: str | Path, *, force: bool = True) -> str:
    """Run `nell migrate --output`; return how it ended."""
    scratch = str(tmp_path.resolve()).lower() + os.sep  # lower: one case has the path in capitals
    for path in (get_home(), Path(input_dir), Path(output)):
        assert str(path.resolve()).lower().startswith(scratch), f"outside the scratch folder: {path}"
    argv = ["--source", source, "--input", str(input_dir), "--output", str(output), "--force-preflight"]
    args = build_parser().parse_args(argv + (["--force"] if force else []))
    try:
        return f"exit {args.func(args)}"
    except Exception as exc:  # noqa: BLE001 - a traceback for the person; the tests tell it from a refusal
        return f"traceback {type(exc).__name__}: {exc}"


def _link(path: Path, target: Path) -> Path:
    try:
        path.symlink_to(target, target_is_directory=True)
    except OSError:
        pytest.skip("this system makes no links")
    return path


# --- refusals before any work ---------------------------------------------------------------------------------------------

TARGETS = ("kindled", "running", "new_inside_kindled", "personas", "data_home", "linked_real", "holds_linked_real")
SPELLINGS = ("direct", "link", "dot_dot", "other_case")
EVERY_WAY = [(source, force) for source in SOURCES for force in (True, False)]  # both imports, with and without --force


_CASE_BLIND = pytest.mark.no_base_failure(reason="skipped on a disk that tells upper from lower case")


@pytest.mark.parametrize(
    "target,spelling",
    [
        pytest.param(t, s, marks=[_CASE_BLIND] if s == "other_case" else [], id=f"{t}-{s}")
        for t in TARGETS
        for s in SPELLINGS
    ],
)
def test_a_kindleds_own_folder_is_refused(tmp_path, home, capsys, target, spelling):
    personas = home / "personas"
    bob = _kindled(personas / "bob")
    carol = _kindled(tmp_path / "elsewhere" / "carol")
    _link(personas / "carol", carol)
    input_dir = _source(tmp_path / "input", "nellbrain")  # holds what the kit's import reads too
    output = {
        "kindled": bob,
        "running": bob,
        "new_inside_kindled": bob / "out",
        "personas": personas,
        "data_home": home,
        "linked_real": carol,
        "holds_linked_real": carol.parent,
    }[target]
    if spelling == "link":
        if not output.exists():
            output = _link(tmp_path / "to", output.parent) / output.name
        else:
            output = _link(tmp_path / "to", output)
    elif spelling == "dot_dot":
        output = output / ".." / output.name if output.exists() else output.parent / ".." / output.parent.name / output.name
    elif spelling == "other_case":
        output = Path(str(output).replace(str(tmp_path.resolve()), str(tmp_path.resolve()).upper(), 1))
        if not Path(str(tmp_path.resolve()).upper()).exists():
            pytest.skip("this disk tells upper from lower case")
    before = _snapshot(tmp_path)
    fd = acquire_lock(bob) if target == "running" else None
    try:
        for source, force in EVERY_WAY:
            ended = _run(tmp_path, source, input_dir, output, force=force)
            assert (ended, _snapshot(tmp_path)) == ("exit 1", before), (source, force)
            said = capsys.readouterr().err
            assert f"--install-as <name>. {install_swap.INSTALL_AS_NEEDS_FORCE}" in said
    finally:
        if fd is not None:
            release_lock(bob, fd)


@pytest.mark.parametrize("source", ["nellbrain", "emergence-kit", "companion-emergence"])
def test_a_kindled_that_exists_is_refused_in_one_sentence(tmp_path, home, capsys, source):
    bob = _kindled(home / "personas" / "bob")
    input_dir = _any_source(tmp_path / "input")
    if source == "companion-emergence":
        input_dir = _kindled(tmp_path / "other-install")
    assert get_home() == home and str(input_dir.resolve()).startswith(str(tmp_path.resolve()) + os.sep)
    before = _snapshot(tmp_path)
    argv = ["--source", source, "--input", str(input_dir), "--install-as", "bob", "--force-preflight"]
    args = build_parser().parse_args(argv)

    assert (args.func(args), _snapshot(tmp_path)) == (1, before)

    said = capsys.readouterr().err
    assert f"already exists at {bob}" in said and "--force" in said


@pytest.mark.parametrize("source", SOURCES)
def test_an_incomplete_output_run_speaks_of_the_output_folder(tmp_path, capsys, source):
    input_dir = _source(tmp_path / "input", source, json.dumps([_record("m1"), {**_record("m2"), "content": ""}]))
    out = tmp_path / "out"

    assert _run(tmp_path, source, input_dir, out) == "exit 0"

    said = capsys.readouterr().out
    if (out / "migration-report.md").exists():
        said += (out / "migration-report.md").read_text(encoding="utf-8")
    report = json.loads(said.splitlines()[0]) if said.startswith("{") else None
    advice = report["advice"] if report else said.rstrip().splitlines()[-1]
    assert "--force" in advice and "output folder" in advice and "kindled" not in advice
    assert "could not be brought over" in (report["headline"] if report else said)
    if source == "nellbrain":
        assert install_swap.INSTALL_AS_NEEDS_FORCE in said


@pytest.mark.parametrize("where", ["same", "input_inside", "output_inside"])
def test_an_output_that_overlaps_the_input_is_refused(tmp_path, where):
    top = tmp_path / "top"
    input_dir = _source(top / "old" / "data", "nellbrain")
    (top / "source-manifest.json").write_text("{}", encoding="utf-8")  # an earlier output, so only the overlap refuses
    (input_dir / "source-manifest.json").write_text("{}", encoding="utf-8")
    output = {"same": input_dir, "input_inside": top, "output_inside": input_dir / "out"}[where]
    before = _snapshot(tmp_path)
    for source, force in EVERY_WAY:
        ended = _run(tmp_path, source, input_dir, output, force=force)
        assert (ended, _snapshot(tmp_path)) == ("exit 1", before), (source, force)


@pytest.mark.parametrize(
    "why", ["in_use", "in_use_at_the_swap", "mount_point", "windows_current_folder", "parent_read_only", "folder_read_only"]
)
def test_a_folder_that_cannot_be_put_in_place_is_refused(tmp_path, monkeypatch, capsys, why):
    out = _kindled(tmp_path / "elsewhere" / "carol")
    source = "nellbrain"
    input_dir = _source(tmp_path / "input", source)
    fd = None
    locked: Path | None = None
    if why.startswith("in_use"):
        fd = acquire_lock(out)
        if why == "in_use_at_the_swap":  # a holder the first look cannot see, or one that starts during the run
            monkeypatch.setattr("brain.migrator.install_swap.lock_holder", lambda folder: None)
    elif why == "mount_point":
        monkeypatch.setattr(os.path, "ismount", lambda path: Path(path) == out.resolve())
    elif why == "windows_current_folder":
        monkeypatch.setattr("brain.migrator.install_swap._IS_WINDOWS", True)
        monkeypatch.chdir(out)
    else:
        if sys.platform.startswith("win") or os.geteuid() == 0:
            pytest.skip("folder modes do not stop this user")
        locked = out.parent if why == "parent_read_only" else out
    if why != "in_use_at_the_swap":  # refused before any work: an input that would stop the run is never read
        (input_dir / "memories_v2.json").unlink()
    before = _snapshot(tmp_path)
    if locked is not None:
        locked.chmod(0o500)
    try:
        ended = _run(tmp_path, source, input_dir, out)
    finally:
        if locked is not None:
            locked.chmod(0o700)
        if fd is not None:
            release_lock(out, fd)
    assert (ended, _snapshot(tmp_path)) == ("exit 1", before)
    said = capsys.readouterr().err
    assert str(out.resolve()) in said
    assert "installed persona" not in said and "Kindled `" not in said
    if why.startswith("in_use"):
        assert f"--install-as <name>. {install_swap.INSTALL_AS_NEEDS_FORCE}" in said


def test_a_folder_that_is_no_earlier_output_is_refused(tmp_path, capsys):
    out = tmp_path / "out"
    out.mkdir()
    (out / "notes.txt").write_text("somebody's own", encoding="utf-8")
    input_dir = _source(tmp_path / "input", "nellbrain")
    before = _snapshot(tmp_path)
    for source, force in EVERY_WAY:
        ended = _run(tmp_path, source, input_dir, out, force=force)
        assert (ended, _snapshot(tmp_path)) == ("exit 1", before), (source, force)
        assert str(out.resolve()) in capsys.readouterr().err


# --- `--install-as` writes into the persona's folder and its `<name>.new`: an input there is refused -------------------------

INSTALL_SOURCES = (*SOURCES, "companion-emergence")
INPUT_AT = ("new", "in_new", "own", "in_own", "personas", "data_home", "link")


def _any_source(folder: Path) -> Path:
    """One made-up folder that every one of the three imports would read."""
    _source(folder, "nellbrain")
    for name, table in (("memories.db", "memories"), ("hebbian.db", "hebbian_edges")):
        conn = sqlite3.connect(folder / name)
        conn.execute(f"CREATE TABLE IF NOT EXISTS {table} (id TEXT)")
        conn.commit()
        conn.close()
    (folder / "persona_config.json").write_text('{"user_name": "Bob"}', encoding="utf-8")
    return folder


@pytest.mark.parametrize("where", INPUT_AT)
def test_an_install_whose_input_it_would_write_into_is_refused(tmp_path, home, capsys, where):
    personas = home / "personas"
    bob, new = personas / "bob", personas / "bob.new"
    input_dir = {
        "new": new,
        "in_new": new / "data",
        "own": bob,
        "in_own": bob / "data",
        "personas": personas,
        "data_home": home,
        "link": new,
    }[where]
    _any_source(input_dir)
    if where == "link":
        input_dir = _link(tmp_path / "to", new)
    assert get_home() == home and str(input_dir.resolve()).startswith(str(tmp_path.resolve()) + os.sep)
    before = _snapshot(tmp_path)
    for source in INSTALL_SOURCES:
        for force in (["--force"], []):
            argv = ["--source", source, "--input", str(input_dir), "--install-as", "bob", "--force-preflight"]
            args = build_parser().parse_args(argv + force)
            assert (args.func(args), _snapshot(tmp_path)) == (1, before), (source, force)
            assert str(input_dir) in capsys.readouterr().err


def test_two_swaps_of_one_folder_in_one_second_both_keep_it(tmp_path, monkeypatch):
    stamps = iter(datetime(2024, 1, 1, 12, 0, 0, micro, tzinfo=UTC) for micro in (1, 2))

    class _Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return next(stamps)

    monkeypatch.setattr(install_swap, "datetime", _Clock)
    live = _kindled(tmp_path / "carol")
    for text in ("first", "second"):
        work = tmp_path / "work"
        work.mkdir()
        (work / "note").write_text(text, encoding="utf-8")
        install_swap.install_over(live, work)
    kept = sorted(tmp_path.glob("carol.backup-*"))
    assert [(kept[0] / "voice.md").exists(), (kept[1] / "note").read_text(encoding="utf-8")] == [True, "first"]


def test_a_build_folder_that_cannot_be_removed_does_not_hide_why_the_run_stopped(tmp_path, monkeypatch):
    def fail(_path):
        raise OSError("cannot remove")

    monkeypatch.setattr(file_ops, "delete_tree", fail)
    with pytest.raises(ValueError, match="why the run stopped"):
        with install_swap.output_build(tmp_path / "out"):
            raise ValueError("why the run stopped")


# --- a run that stops leaves the output as it was -------------------------------------------------------------------------

BAD_MEMORIES = {"missing": None, "damaged": "{", "bad_record": json.dumps([_record("m1"), 5])}
BAD_INPUT = [(bad, source) for bad in BAD_MEMORIES for source in SOURCES] + [("damaged_links", "nellbrain")]


@pytest.mark.parametrize("bad,source", BAD_INPUT, ids=[f"{b}-{s}" for b, s in BAD_INPUT])
def test_bad_input_leaves_the_output_folder_unchanged(tmp_path, bad, source):
    out = _kindled(tmp_path / "out")
    input_dir = _source(tmp_path / "input", source, BAD_MEMORIES.get(bad))
    if bad == "missing":
        (input_dir / "memories_v2.json").unlink()
    elif bad == "damaged_links":  # read after the memories are written
        (input_dir / "connection_matrix_ids.json").write_text("{", encoding="utf-8")
    before = _snapshot(tmp_path)
    ended = _run(tmp_path, source, input_dir, out)
    assert (ended, _snapshot(tmp_path)) == ("exit 1", before)  # the old content: in `out`, where it was


# --- a good run keeps the old folder, whole, as `<name>.backup-<time>` ----------------------------------------------------


WAS_THERE = ("nothing", "empty", "earlier_output", "kindled_elsewhere", "dot", "link")
GOOD_RUNS = [(what, source) for what in WAS_THERE for source in SOURCES]


_AS_BEFORE = pytest.mark.no_base_failure(reason="a new or empty output folder is filled as before")


@pytest.mark.parametrize(
    "what,source",
    [pytest.param(w, s, marks=[_AS_BEFORE] if w in ("nothing", "empty") else [], id=f"{w}-{s}") for w, s in GOOD_RUNS],
)
def test_a_good_run_keeps_what_was_there(tmp_path, monkeypatch, capsys, what, source):
    out = tmp_path / "other-home" / "personas" / "carol"
    out.parent.mkdir(parents=True)
    input_dir = _source(tmp_path / "input", source)
    neighbour = out.with_name("carol.new")
    neighbour.mkdir()
    (neighbour / "notes.txt").write_text("somebody's own", encoding="utf-8")
    given: str | Path = out
    if what == "empty":
        out.mkdir()
    elif what == "earlier_output":
        assert _run(tmp_path, source, input_dir, out) == "exit 0"
    elif what in ("kindled_elsewhere", "dot", "link"):
        _kindled(out)
    if what == "dot":
        if sys.platform.startswith("win"):
            pytest.skip("refused there: the current folder cannot be renamed")
        monkeypatch.chdir(out)
        given = "."
    elif what == "link":
        given = _link(tmp_path / "to", out)
    old = _snapshot(out)
    beside = _snapshot(neighbour)
    capsys.readouterr()

    assert _run(tmp_path, source, input_dir, given) == "exit 0"

    backups = list(out.parent.glob("carol.backup-*"))
    if what in ("nothing", "empty"):
        assert backups == []
    else:
        assert len(backups) == 1
        kept = _snapshot(backups[0])
        assert kept.pop(LOCKFILE) == "lock"  # the swap took the start lock in the old folder
        old.pop(LOCKFILE, None)
        assert kept == old, f"the old folder should be whole in {backups[0]}"
    conn = sqlite3.connect(out / "memories.db")  # the new folder holds this run's memories only
    try:
        assert sorted(row[0] for row in conn.execute("SELECT id FROM memories")) == ["m1", "m2"]
    finally:
        conn.close()
    assert not (out / "voice.md").exists()
    assert _snapshot(neighbour) == beside
    assert sorted(p.name for p in out.parent.iterdir()) == sorted(["carol", "carol.new", *(b.name for b in backups)])
    printed = capsys.readouterr()
    assert all(str(b) in printed.err for b in backups)  # the person is told where the old folder went
    said = printed.out
    if (out / "migration-report.md").exists():
        said += (out / "migration-report.md").read_text(encoding="utf-8")
    assert "carol.new-" not in said  # the report's commands name the output folder
