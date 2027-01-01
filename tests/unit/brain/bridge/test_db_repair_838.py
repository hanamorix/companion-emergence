"""#838 step 24, first half (spec 8.7; A-31, A-39, A-50; build answers B17, B18): the repair of a damaged database from its
verified copy.

Synthetic persona "bob" only, built with the real stores and the real hourly copy. The start of the bridge is recorded, never
run, and ``sleep`` is replaced, so no test waits, spawns or touches a running bridge.
"""

from __future__ import annotations

import errno
import json
import os
import shutil
import sqlite3
import subprocess
import sys
from collections.abc import Callable
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

import psutil
import pytest

from brain import dev_constants, process_identity
from brain.bridge import daemon, db_repair, kill, shutdown_progress, state_file, stop_everything
from brain.bridge.stop_everything import _kill_command as real_kill_command
from brain.emotion import engine_files
from brain.health import damage_note, db_copy, question_notice, unreadable
from brain.health.anomaly import BrainIntegrityError
from brain.memory import db_health
from brain.memory.hebbian import HebbianMatrix
from brain.memory.store import Memory, MemoryStore
from brain.persona_config import PersonaConfig
from brain.utils import log_throttle, sqlite_open
from brain.works.store import WorksStore
from tests.dry_run_support import bad_error_text

PAIR = ["memories.db", "hebbian.db"]
NOTE = dev_constants.DAMAGE_NOTE_FILENAME
RECORD = dev_constants.DB_PAIR_RECORD_FILENAME
GARBAGE = b"not a database " * 400


class Killed(BaseException):
    """Stands for the repair process being killed: nothing in the repair may catch it."""


@pytest.fixture
def persona(tmp_path, monkeypatch) -> Path:
    monkeypatch.setenv("KINDLED_HOME", str(tmp_path))
    monkeypatch.setattr(log_throttle, "_last", {})
    folder = tmp_path / "personas" / "bob"
    folder.mkdir(parents=True)
    return folder


@pytest.fixture
def starts(monkeypatch) -> list:
    """Every start of the bridge the repair asks for: (persona, what the note and the start lock were at that moment)."""
    calls: list = []

    def start(args, **kwargs):
        folder = Path(os.environ["KINDLED_HOME"]) / "personas" / args.persona
        calls.append((args.persona, (folder / NOTE).exists(), daemon.lock_holder(folder)))
        return 0

    monkeypatch.setattr(daemon, "cmd_start", start)
    return calls


def _new_process() -> None:
    """Forget what this process has done: the next open is a new process's first."""
    sqlite_open._repair_process = False
    sqlite_open._checked.clear()
    stop_everything._spawned.clear()
    db_health._reset_for_tests()
    log_throttle._last.clear()


def _remember(persona: Path, text: str) -> None:
    with closing(MemoryStore(persona / "memories.db")) as store:
        store.create(Memory.create_new(content=text, memory_type="event", domain="d"))
    with closing(HebbianMatrix(persona / "hebbian.db")) as links:
        links.strengthen(text, "other", delta=0.2)


def _contents(persona: Path) -> list[str]:
    with closing(sqlite3.connect(persona / "memories.db")) as conn:
        return sorted(row[0] for row in conn.execute("SELECT content FROM memories"))


def _copied_persona(persona: Path) -> dict[str, bytes]:
    """A pair with one memory in its copies and one made after them; returns the copies' bytes."""
    _remember(persona, "old")
    assert db_copy.copy_databases(persona)
    _remember(persona, "newer")
    _new_process()
    return {name: (persona / f"{name}.bak1").read_bytes() for name in PAIR}


def _damage(path: Path) -> None:
    for suffix in ("-wal", "-shm"):
        path.with_name(path.name + suffix).unlink(missing_ok=True)
    path.write_bytes(GARBAGE)


def _write_note(persona: Path, databases: list[str] | str = PAIR) -> None:
    """A note that names ``databases``; a text is written as it is."""
    if isinstance(databases, str):
        (persona / NOTE).write_text(databases, encoding="utf-8")
    else:
        damage_note.write_note(persona, list(databases), "test")


def _note(persona: Path) -> dict | None:
    path = persona / NOTE
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _rows(persona: Path) -> list[dict]:
    log = persona / dev_constants.HEARTBEAT_LOG_NAME
    if not log.exists():
        return []
    return [a for line in log.read_text(encoding="utf-8").splitlines() for a in json.loads(line)["anomalies"]]


def _kept(persona: Path, name: str) -> list[Path]:
    return sorted((persona / dev_constants.DAMAGED_FILES_DIRNAME).glob(f"*/{name}"))


def _no_sleep(seconds: float) -> None:
    raise AssertionError(f"the repair waited {seconds}s")


def _killed_at_the_question(seconds: float) -> None:
    raise Killed


def _assert_restored(persona: Path) -> None:
    """The pair is the copy's with the changes logged after it, nothing is left over, and the next process's opens find nothing
    wrong and can write."""
    assert _note(persona) is None
    assert not list(persona.glob("*.restore.tmp"))
    _new_process()
    before = _rows(persona)
    _remember(persona, "after")
    assert _contents(persona) == ["after", "newer", "old"]
    assert _rows(persona) == before and _note(persona) is None, "the log and the counter agree"


@pytest.mark.parametrize(
    ("damaged", "how"),
    [
        pytest.param("memories.db", _damage, id="memories"),
        pytest.param("hebbian.db", _damage, id="hebbian"),
        pytest.param("memories.db", Path.unlink, id="memories-missing"),
        pytest.param("hebbian.db", lambda path: path.write_bytes(b""), id="hebbian-emptied"),
        pytest.param("hebbian.db", bad_error_text, id="hebbian-error-text-not-utf8"),
    ],
)
def test_a_damaged_pair_is_restored_from_its_copies_and_started(persona, starts, _no_real_stop, damaged, how):
    copies = _copied_persona(persona)
    how(persona / damaged)
    bytes_before = (persona / damaged).read_bytes() if (persona / damaged).exists() else None
    _write_note(persona)
    shutil.rmtree(persona / dev_constants.COMMAND_RUNS_DIRNAME, ignore_errors=True)  # any record of the opens above
    sqlite_open._run_recorded.clear()

    db_repair.run_repair(persona, sleep=_no_sleep)

    assert not list((persona / dev_constants.COMMAND_RUNS_DIRNAME).glob("*.json")), "the repair writes no run record"
    assert starts ==[("bob", False, None)], "started once, after the note was removed and the lock released"
    assert {name: (persona / f"{name}.bak1").read_bytes() for name in PAIR} == copies, "a copy is only read"
    if bytes_before is not None:
        assert [kept.read_bytes() for kept in _kept(persona, damaged)] == [bytes_before]
    for name in ("memories", "hebbian"):
        assert not _kept(persona, f"change_log/{name}_changes.db"), "the log was replayed and stays"
    record = json.loads((persona / RECORD).read_text(encoding="utf-8"))
    restored = {r["file"]: r["detail"] for r in _rows(persona) if r["action"] == "database_restored"}
    assert set(restored) == set(PAIR) and all(record[name]["copied_at"] in restored[name] for name in PAIR)
    assert all("recorded after it were made again" in text and "not in it" not in text for text in restored.values())
    _assert_restored(persona)


def _put_in_place(db: Path, content: bytes) -> None:
    """As a person does with the app closed: the file, without the side files of the one it replaces."""
    for suffix in ("-wal", "-shm"):
        db.with_name(db.name + suffix).unlink(missing_ok=True)
    db.write_bytes(content)


@pytest.mark.parametrize("new_file", [False, True], ids=["older", "new-and-empty"])
@pytest.mark.parametrize("gone", [RECORD, dev_constants.CHANGE_LOG_DIRNAME], ids=["log-there", "record-there"])
def test_the_copy_job_keeps_the_copy_from_a_replaced_database(persona, starts, _no_real_stop, gone, new_file):
    """#838 B81: the job runs before any open."""
    _remember(persona, "old")
    older = (persona / "memories.db").read_bytes()
    _remember(persona, "newer")
    assert db_copy.copy_databases(persona)
    copies = {name: (persona / f"{name}.bak1").read_bytes() for name in PAIR}
    if new_file:
        MemoryStore(persona.parent / "memories.db").close()
        older = (persona.parent / "memories.db").read_bytes()
    _put_in_place(persona / "memories.db", older)
    (persona / gone).unlink() if gone == RECORD else shutil.rmtree(persona / gone)
    _new_process()

    db_copy.copy_databases(persona)

    assert {name: (persona / f"{name}.bak1").read_bytes() for name in PAIR} == copies
    assert _note(persona)["databases"] == PAIR
    sqlite_open._run_recorded.clear()
    shutil.rmtree(persona / dev_constants.COMMAND_RUNS_DIRNAME, ignore_errors=True)
    db_repair.run_repair(persona, sleep=_no_sleep)
    _assert_restored(persona)


def test_a_lone_pair_member_behind_its_log_keeps_its_copy(persona, _no_real_stop):
    MemoryStore(persona / "memories.db").close()
    older = (persona / "memories.db").read_bytes()
    with closing(MemoryStore(persona / "memories.db")) as store:
        store.create(Memory.create_new(content="newer", memory_type="event", domain="d"))
    db_copy.copy_databases(persona)
    copy = (persona / "memories.db.bak1").read_bytes()
    _put_in_place(persona / "memories.db", older)

    db_copy.copy_databases(persona)

    assert (persona / "memories.db.bak1").read_bytes() == copy


def test_a_writer_that_starts_during_the_comparison_is_no_finding(persona, _no_real_stop, monkeypatch):
    _copied_persona(persona)
    real, writers = sqlite_open.stat_path, []

    def write_then_stat(path):
        if Path(path).name == "memories_changes.db" and not writers:
            writers.append(None)  # the writer's own open comes here too
            writers[0] = MemoryStore(persona / "memories.db")
            writers[0].create(Memory.create_new(content="live", memory_type="event", domain="d"))
        return real(path)

    monkeypatch.setattr(sqlite_open, "stat_path", write_then_stat)
    with closing(sqlite3.connect(persona / "memories.db")) as conn:
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")  # closed cleanly: no -wal when the comparison looks

    db_copy.copy_databases(persona)
    writers[0].close()

    assert _note(persona) is None
    with closing(sqlite3.connect(persona / "memories.db.bak1")) as conn:
        assert ("live",) in conn.execute("SELECT content FROM memories").fetchall()


@pytest.mark.parametrize("name", ["known_names.db", "crystallizations.db", "kindled_link/kindled_link.db", "data/works.db"])
def test_another_database_is_restored_alone(persona, starts, _no_real_stop, name):
    path = persona / name
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path)) as conn:
        conn.execute("CREATE TABLE t(x)")
        conn.execute("INSERT INTO t VALUES ('old')")
        conn.commit()
    assert db_copy.copy_databases(persona)
    _damage(path)
    _write_note(persona, [name])
    PersonaConfig(kindled_relay_url="r").save(persona / "persona_config.json")

    db_repair.run_repair(persona, sleep=_no_sleep)

    told = [entry["file"] for entry in question_notice.read(persona)["info"]]
    assert told == [name] * name.startswith("kindled_link/"), "links are in use, so a copy without one is told (B103)"
    with closing(sqlite3.connect(path)) as conn:
        assert conn.execute("SELECT x FROM t").fetchall() == [("old",)]
    assert [kept.read_bytes() for kept in _kept(persona, name)] == [GARBAGE]
    assert _note(persona) is None and len(starts) == 1
    ((named, detail),) = [(r["file"], r["detail"]) for r in _rows(persona) if r["action"] == "database_restored"]
    (kept,) = _kept(persona, name)
    assert named == name and "what was written after that time is not in it" in detail
    assert f"the damaged file is kept at {kept.relative_to(persona).as_posix()} until " in detail


def _edit_record(persona: Path, field: str, name: str = "hebbian.db") -> None:
    record = json.loads((persona / RECORD).read_text(encoding="utf-8"))
    record[name][field] += 1
    (persona / RECORD).write_text(json.dumps(record), encoding="utf-8")


@pytest.mark.parametrize(
    "spoil",
    [
        pytest.param(lambda p: (p / "hebbian.db.bak1").unlink(), id="one-copy-missing"),
        pytest.param(
            lambda p: ((p / RECORD).unlink(), shutil.rmtree(p / dev_constants.CHANGE_LOG_DIRNAME)), id="no-record-no-logs"
        ),
        pytest.param(lambda p: _edit_record(p, "size"), id="size-differs"),
        pytest.param(lambda p: _edit_record(p, "counter"), id="counter-differs"),
        pytest.param(
            lambda p: (p / "hebbian.db.bak1").write_bytes(b"x" * (p / "hebbian.db.bak1").stat().st_size), id="copy-damaged"
        ),
        pytest.param(lambda p: bad_error_text(p / "hebbian.db.bak1"), id="copy-error-text-not-utf8"),
    ],
)
def test_without_a_verified_copy_nothing_is_swapped(persona, starts, _no_real_stop, spoil):
    """No restore: the salvage asks, offering the readable copy of the memories.db of which nothing reads (B53), and waits."""
    _copied_persona(persona)
    _damage(persona / "memories.db")
    spoil(persona)
    live = {name: (persona / name).read_bytes() for name in PAIR}
    _write_note(persona)

    with pytest.raises(Killed):
        db_repair.run_repair(persona, sleep=_killed_at_the_question)

    assert {name: (persona / name).read_bytes() for name in PAIR} == live
    note = _note(persona)
    assert note["state"] == "salvage_question" and starts == []
    assert "cannot use anything from the damaged memories.db." in note["words"]
    assert not _kept(persona, "memories.db")
    assert {r["file"] for r in _rows(persona) if r["action"] == "alarmed_unrecoverable"} == set(PAIR)


def test_a_log_made_new_does_not_stand_for_the_changes_since_the_copy(persona, starts, _no_real_stop):
    """#838 B99 row 22: the change made after the copy is in no log, and nothing else shows it."""
    _copied_persona(persona)
    (persona / RECORD).unlink()
    shutil.rmtree(persona / dev_constants.CHANGE_LOG_DIRNAME)
    MemoryStore(persona / "memories.db").close()  # an open makes the logs anew, with nothing in them
    HebbianMatrix(persona / "hebbian.db").close()
    _new_process()
    _damage(persona / "memories.db")  # so that its counter cannot be read
    _write_note(persona)

    with pytest.raises(Killed):  # it asks
        db_repair.run_repair(persona, sleep=_killed_at_the_question)

    assert _note(persona)["state"] == "salvage_question"


def test_a_copy_without_a_table_is_no_copy(persona, starts, _no_real_stop):
    """#838 B93: a file of zero bytes passes SQLite's check; it is not put back, and the replace offer does not count it."""
    path = persona / "crystallizations.db"
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute("CREATE TABLE t(x)")
    path.with_name(f"{path.name}.bak1").write_bytes(b"")
    _damage(path)
    _write_note(persona, [path.name])

    db_repair.run_repair(persona, sleep=_killed_at_the_question)

    assert path.read_bytes() == GARBAGE and _note(persona)["state"] == "cannot_be_read_or_fixed"
    assert not unreadable._database_copies_ok(persona, [path.name])


def test_a_copy_that_opens_but_fails_its_check_is_not_swapped_in(persona, starts, _no_real_stop):
    path = persona / "works.db"
    WorksStore(path)
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.executemany(
            "INSERT INTO works (id, title, type, created_at, content_path, word_count) VALUES (?, ?, 't', 'now', 'p', 1)",
            [(f"w{i:03d}", "x" * 500) for i in range(200)],
        )
    assert db_copy.copy_databases(persona)
    with (persona / "works.db.bak1").open("r+b") as fh:
        fh.seek(fh.read().index(b"w100xxx") // 4096 * 4096)  # a page of the works' rows, past the list of tables
        fh.write(b"\xff" * 4096)
    _damage(path)
    _write_note(persona, ["works.db"])

    with pytest.raises(Killed):
        db_repair.run_repair(persona, sleep=_killed_at_the_question)

    assert path.read_bytes() == GARBAGE and starts == []
    note = _note(persona)
    assert note["state"] == "salvage_question", "what reads of the copy is asked about, never swapped by itself"
    assert "cannot use anything from the damaged works.db." in note["words"] and "More may be missing from works.db" in note["words"]


# ---- failures and kills ------------------------------------------------------------------------------------------------------


def _fail_nth(real, nth: int, exc: BaseException):
    """``real``, raising ``exc`` on its ``nth`` call only."""
    calls = {"n": 0}

    def wrapped(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == nth:
            raise exc
        return real(*args, **kwargs)

    return wrapped


# (module, name, which call) of each stage of a restore of the pair.
STAGES = [
    pytest.param(db_repair, "copy_database", 2, id="making-the-temps"),
    pytest.param(db_repair, "move_database_aside", 2, id="keeping-the-damaged-set"),
    pytest.param(db_repair, "replace_file", 3, id="before-the-first-rename"),  # after the two temps are put in place
    pytest.param(db_repair, "replace_file", 4, id="between-the-renames"),
    pytest.param(damage_note, "remove_note", 1, id="removing-the-note"),
]


def _stage(monkeypatch, module, name: str, nth: int, exc: BaseException) -> None:
    monkeypatch.setattr(module, name, _fail_nth(getattr(module, name), nth, exc))


@pytest.mark.parametrize(("module", "name", "nth"), STAGES)
def test_a_failed_repair_keeps_the_app_stopped_and_is_tried_again(
    persona, starts, _no_real_stop, monkeypatch, module, name, nth
):
    _copied_persona(persona)
    _damage(persona / "memories.db")
    _write_note(persona)
    _stage(monkeypatch, module, name, nth, OSError("injected"))
    seen: list = []

    def sleep(seconds: float) -> None:
        sqlite_open._repair_process = False  # as another process sees it
        with pytest.raises(BrainIntegrityError, match=r"The repair did not work: injected"):
            MemoryStore(persona / "memories.db")
        sqlite_open._repair_process = True
        seen.append((seconds, _note(persona)["state"], len(starts), daemon.lock_holder(persona) is not None))

    db_repair.run_repair(persona, sleep=sleep)

    assert seen == [(30.0, "failed", 0, True)]
    assert len(starts) == 1
    assert "repair_retried" in [r["action"] for r in _rows(persona)]
    _assert_restored(persona)


@pytest.mark.parametrize(("module", "name", "nth"), STAGES)
def test_a_killed_repair_leaves_the_note_and_the_next_one_finishes(
    persona, starts, _no_real_stop, monkeypatch, module, name, nth
):
    copies = _copied_persona(persona)
    _damage(persona / "memories.db")
    _write_note(persona)
    with monkeypatch.context() as patch:
        _stage(patch, module, name, nth, Killed())
        with pytest.raises(Killed):
            db_repair.run_repair(persona, sleep=_no_sleep)
    assert _note(persona) is not None and starts == []
    _new_process()
    with pytest.raises(BrainIntegrityError, match="wait for the repair"):
        MemoryStore(persona / "memories.db")
    _new_process()

    db_repair.run_repair(persona, sleep=_no_sleep)

    assert {name: (persona / f"{name}.bak1").read_bytes() for name in PAIR} == copies
    assert len(starts) == 1
    assert "damage_not_found" not in [r["action"] for r in _rows(persona)], "what had begun is not looked at"
    _assert_restored(persona)


def test_the_retries_wait_the_four_delays_with_no_cap(persona, starts, _no_real_stop, monkeypatch):
    _copied_persona(persona)
    _damage(persona / "memories.db")
    _write_note(persona)
    monkeypatch.setattr(db_repair.shutil, "disk_usage", lambda path: shutil._ntuple_diskusage(1, 1, 0))
    waited: list = []

    def sleep(seconds: float) -> None:
        waited.append(seconds)
        if len(waited) == 6:
            (persona / NOTE).unlink()  # ends the test: with no note there is nothing to repair

    db_repair.run_repair(persona, sleep=sleep)

    assert waited == [30.0, 60.0, 300.0, 600.0, 600.0, 600.0]
    assert starts == [] and (persona / "memories.db").read_bytes() == GARBAGE
    retried = [r for r in _rows(persona) if r["action"] == "repair_retried"]
    assert len(retried) == 1, "throttled like any failure"


# ---- a note that cannot be read ----------------------------------------------------------------------------------------------


@pytest.mark.parametrize("half", [False, True], ids=["whole", "half-swapped"])
def test_a_note_that_no_longer_parses_is_rebuilt_from_the_files(persona, starts, _no_real_stop, monkeypatch, half):
    """With nothing wrong it is removed and the app started. A pair left half swapped passes every check: its temp file names
    it."""
    _copied_persona(persona)
    if half:
        _damage(persona / "memories.db")
        _write_note(persona)
        with monkeypatch.context() as patch:
            patch.setattr(db_repair, "replace_file", _fail_nth(db_repair.replace_file, 4, Killed()))  # between the renames
            with pytest.raises(Killed):
                db_repair.run_repair(persona, sleep=_no_sleep)
        _new_process()
    (persona / NOTE).write_text("{ not json", encoding="utf-8")

    db_repair.run_repair(persona, sleep=_no_sleep)

    assert len(starts) == 1
    if half:
        _assert_restored(persona)
    else:
        assert _note(persona) is None and not _kept(persona, "memories.db")
        assert not question_notice.read(persona)["info"]  # the memories are there: nothing to tell


def test_a_note_that_cannot_be_read_from_disk_is_kept(persona, starts, _no_real_stop, monkeypatch):
    _copied_persona(persona)
    _write_note(persona)

    def fault(persona_dir):
        raise db_repair.JsonFileError(damage_note.note_path(persona_dir), "io", "fault")

    monkeypatch.setattr(damage_note, "read_note", fault)
    waited: list = []

    def sleep(seconds: float) -> None:
        waited.append(_note(persona) is not None)
        (persona / NOTE).unlink()

    db_repair.run_repair(persona, sleep=sleep)

    assert waited == [True] and starts == []


# ---- waiting for the databases, and the start --------------------------------------------------------------------------------


@pytest.mark.parametrize("busy", ["command", "lock", "lost-the-take"])
def test_the_repair_waits_until_nothing_uses_the_databases(persona, starts, _no_real_stop, monkeypatch, busy):
    _copied_persona(persona)
    _damage(persona / "memories.db")
    _write_note(persona)
    module, name, stand_in = {
        "command": (engine_files, "live_command_runs", lambda persona_dir: [{"pid": 1}]),
        "lock": (daemon, "lock_holder", lambda persona_dir: 1),
        "lost-the-take": (daemon, "acquire_lock", lambda persona_dir, **kwargs: None),
    }[busy]
    monkeypatch.setattr(module, name, stand_in)
    waited: list = []

    def sleep(seconds: float) -> None:
        waited.append((seconds, (persona / "memories.db").read_bytes() == GARBAGE))
        if len(waited) == 3:
            (persona / NOTE).unlink()

    db_repair.run_repair(persona, sleep=sleep)

    # A lock lost to another between the look and the take ends the repair at once (spec 8.7 (a)); else it waits, touching
    # nothing, and a note that goes ends the wait.
    assert waited == ([] if busy == "lost-the-take" else [(0.1, True)] * 3)
    assert starts == [] and (persona / "memories.db").read_bytes() == GARBAGE


@pytest.mark.parametrize(("held", "said"), [(False, "waiting"), (True, "restoring")], ids=["free", "another-holds-the-lock"])
def test_a_repair_that_begins_to_wait_says_so_unless_another_holds_the_start_lock(
    persona, starts, _no_real_stop, monkeypatch, held, said
):
    _copied_persona(persona)
    _damage(persona / "memories.db")
    _write_note(persona)
    damage_note.set_state(persona, "restoring")  # as a killed repair leaves it, or a running one has it
    monkeypatch.setattr(engine_files, "live_command_runs", lambda persona_dir: [{"pid": 1}])
    fd = daemon.acquire_lock(persona) if held else None
    seen: list = []

    def sleep(seconds: float) -> None:
        seen.append(_note(persona)["state"])
        (persona / NOTE).unlink()

    try:
        db_repair.run_repair(persona, sleep=sleep)
    finally:
        if fd is not None:
            daemon.release_lock(persona, fd)

    assert seen == [said]


def test_a_repair_over_a_database_that_cannot_be_fixed_keeps_nothing_again(persona, starts, _no_real_stop):
    for name in ("works.db", "crystallizations.db"):
        _make_db(persona / name)
    assert db_copy.copy_databases(persona)
    _damage(persona / "works.db")
    _damage(persona / "crystallizations.db")
    (persona / "works.db.bak1").write_bytes(GARBAGE)
    _write_note(persona, ["works.db", "crystallizations.db"])

    db_repair.run_repair(persona, sleep=_no_sleep)

    kept = sorted((persona / dev_constants.DAMAGED_FILES_DIRNAME).rglob("*"))
    assert kept and _note(persona)["databases"] == ["works.db"]
    _new_process()
    db_repair.run_repair(persona, sleep=_no_sleep)
    assert sorted((persona / dev_constants.DAMAGED_FILES_DIRNAME).rglob("*")) == kept
    assert (_note(persona)["state"], starts) == ("cannot_be_read_or_fixed", [])


def _unlookable(monkeypatch) -> list[bool]:
    """While the list holds True, the note's file cannot be looked at."""
    on = [True]
    real = damage_note.stat_path

    def look(target):
        if on[0] and Path(target).name == NOTE:
            raise PermissionError(13, "Permission denied", str(target))
        return real(target)

    monkeypatch.setattr(damage_note, "stat_path", look)
    return on


def test_a_running_repair_waits_through_a_note_it_cannot_look_at(persona, starts, _no_real_stop, monkeypatch):
    _copied_persona(persona)
    _damage(persona / "memories.db")
    _write_note(persona)
    monkeypatch.setattr(daemon, "lock_holder", lambda persona_dir: 1)
    on = _unlookable(monkeypatch)
    waited: list = []

    def sleep(seconds: float) -> None:
        waited.append(seconds)
        if len(waited) == 3:
            on[0] = False
            (persona / NOTE).unlink()

    db_repair.run_repair(persona, sleep=sleep)

    assert len(waited) == 3 and starts == []


def test_the_retry_of_the_start_goes_on_while_the_note_cannot_be_looked_at(persona, _no_real_stop, monkeypatch):
    _copied_persona(persona)
    _write_note(persona)
    _damage(persona / "memories.db")
    results = [2, 0]
    on = _unlookable(monkeypatch)
    on[0] = False

    def start(args, **kwargs):
        on[0] = True
        monkeypatch.setattr(state_file, "is_running", lambda persona_dir: False)
        return results.pop(0)

    monkeypatch.setattr(daemon, "cmd_start", start)
    seen: list = []

    db_repair.run_repair(persona, sleep=seen.append)

    assert seen == [30.0] and results == []


@pytest.mark.parametrize(
    ("results", "running", "stopped_by_user", "waited", "rows", "left"),
    [
        pytest.param([1, 2, 0], False, False, [30.0, 60.0], 1, [], id="returns-a-failure"),
        pytest.param([RuntimeError("no"), 0], False, False, [30.0], 1, [], id="raises"),
        pytest.param([1], True, False, [], 0, [], id="a-bridge-is-running"),
        pytest.param([1, 0], False, True, [30.0], 1, [0], id="the-last-stop-is-the-users"),
    ],
)
def test_a_start_that_fails_is_tried_again_at_the_delays(
    persona, _no_real_stop, monkeypatch, results, running, stopped_by_user, waited, rows, left
):
    _copied_persona(persona)
    _write_note(persona)
    _damage(persona / "memories.db")

    def start(args, **kwargs):
        monkeypatch.setattr(state_file, "is_running", lambda persona_dir: running)
        if stopped_by_user:
            stopped = SimpleNamespace(phase="stopped", stop_reason=daemon.REASON_USER_STOP)
            monkeypatch.setattr(state_file, "read", lambda persona_dir: stopped)
        result = results.pop(0)
        if isinstance(result, Exception):
            raise result
        return result

    monkeypatch.setattr(daemon, "cmd_start", start)
    seen: list = []

    db_repair.run_repair(persona, sleep=seen.append)

    assert seen == waited and results == left
    faults = [r["file"] for r in _rows(persona) if r["kind"] == "io_fault"]
    assert faults == [daemon.LOCKFILE] * rows, "throttled; a row of the start, not of a database"


def test_a_bridge_record_that_cannot_be_read_ends_no_retry(persona, _no_real_stop, monkeypatch):
    _copied_persona(persona)
    _write_note(persona)
    _damage(persona / "memories.db")
    results = [1, 0]

    def unreadable(persona_dir):
        raise OSError("fault")

    def start(args, **kwargs):
        monkeypatch.setattr(state_file, "is_running", unreadable)
        return results.pop(0)

    monkeypatch.setattr(daemon, "cmd_start", start)
    seen: list = []

    db_repair.run_repair(persona, sleep=seen.append)

    assert seen == [30.0] and results == []


# ---- a folder that is a link -------------------------------------------------------------------------------------------------


def _make_db(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path)) as conn:
        conn.execute("CREATE TABLE t(x)")
        conn.execute("INSERT INTO t VALUES ('old')")
        conn.commit()


def _old_rows(path: Path) -> list:
    with closing(sqlite3.connect(path)) as conn:
        return conn.execute("SELECT x FROM t").fetchall()


def _move_behind_a_link(persona: Path, folder: str, outside: Path) -> None:
    (persona / folder).rename(outside)
    (persona / folder).symlink_to(outside, target_is_directory=True)


def _files(folder: Path) -> dict[str, bytes]:
    return {path.name: path.read_bytes() for path in folder.iterdir()}


@pytest.mark.parametrize("copy", [True, False], ids=["copy", "no-copy"])
@pytest.mark.parametrize("name", ["data/works.db", "kindled_link/kindled_link.db"])
def test_a_database_behind_a_linked_folder_is_left_until_the_folder_is_back(
    persona, starts, _no_real_stop, tmp_path, requires_symlinks, name, copy
):
    _make_db(persona / name)
    _make_db(persona / "crystallizations.db")
    assert db_copy.copy_databases(persona)
    if not copy:
        (persona / f"{name}.bak1").unlink()
    _damage(persona / name)
    _damage(persona / "crystallizations.db")
    folder, outside = name.split("/")[0], tmp_path / "outside"
    _move_behind_a_link(persona, folder, outside)
    before = _files(outside)
    _write_note(persona, [name, "crystallizations.db"])

    db_repair.run_repair(persona, sleep=_no_sleep)  # no timer: the repair ends

    assert _files(outside) == before and not _kept(persona, name), "nothing of it changed"
    assert _old_rows(persona / "crystallizations.db") == [("old",)], "the other one is restored"
    assert (_note(persona)["state"], starts) == ("cannot_be_read_or_fixed", [])
    assert _note(persona)["databases"] == [name]
    words = damage_note.refusal_words(persona)
    assert str(persona / folder) in words.split(". ")[0]
    assert name in words and "reinstall" in words and "GitHub" in words and "cannot be read" not in words

    (persona / folder).unlink()
    outside.rename(persona / folder)
    _new_process()
    db_repair.run_repair(persona, sleep=_no_sleep)

    if copy:
        assert _old_rows(persona / name) == [("old",)] and _note(persona) is None and len(starts) == 1
        restored = [r["detail"] for r in _rows(persona) if r["action"] == "database_restored" and r["file"] == name]
        assert restored and "restored from the backup of " in restored[0]
    else:
        assert _note(persona)["state"] == "cannot_be_read_or_fixed" and "folders" not in _note(persona)["words"]


@pytest.mark.parametrize(
    ("spoil", "state"),
    [
        pytest.param(lambda p: _damage(p / "change_log" / "hebbian_changes.db"), "cannot_be_read_or_fixed", id="no-replay"),
        pytest.param(lambda p: (p / "hebbian.db.bak1").unlink(), "cannot_be_read_or_fixed", id="no-copy"),
        pytest.param(lambda p: None, None, id="replayed"),
    ],
)
def test_a_linked_change_log_folder_stops_only_a_repair_that_would_move_a_log(
    persona, starts, _no_real_stop, tmp_path, requires_symlinks, spoil, state
):
    _copied_persona(persona)
    spoil(persona)
    _damage(persona / "memories.db")
    _move_behind_a_link(persona, dev_constants.CHANGE_LOG_DIRNAME, tmp_path / "outside")
    before = (_files(tmp_path / "outside"), {name: (persona / name).read_bytes() for name in PAIR})
    _write_note(persona)

    db_repair.run_repair(persona, sleep=_no_sleep)

    assert not list(persona.glob("*.restore.tmp"))
    if state is None:  # the log is only read, through the link
        assert _note(persona) is None and len(starts) == 1 and _contents(persona) == ["newer", "old"]
        return
    assert (_files(tmp_path / "outside"), {name: (persona / name).read_bytes() for name in PAIR}) == before
    assert not _kept(persona, "memories.db")
    assert (_note(persona)["state"], starts) == (state, [])


def test_a_passing_failure_beside_a_folder_in_the_way_is_retried(
    persona, starts, _no_real_stop, monkeypatch, tmp_path, requires_symlinks
):
    for name in ("data/works.db", "crystallizations.db"):
        _make_db(persona / name)
    assert db_copy.copy_databases(persona)
    _damage(persona / "crystallizations.db")
    _damage(persona / "data" / "works.db")
    _move_behind_a_link(persona, "data", tmp_path / "outside")
    _write_note(persona, ["data/works.db", "crystallizations.db"])
    _stage(monkeypatch, db_repair, "replace_file", 2, OSError("injected"))
    seen: list = []

    db_repair.run_repair(persona, sleep=lambda seconds: seen.append(_note(persona)["state"]))

    assert seen == ["failed"] and _note(persona)["state"] == "cannot_be_read_or_fixed"
    assert _old_rows(persona / "crystallizations.db") == [("old",)] and starts == []


# ---- the look before anything is changed (build answer B55) ------------------------------------------------------------------


def _older_version_writes(persona: Path) -> None:
    """Fifty memories as a version without the change log writes them: no counter and no log row moves."""
    with closing(sqlite3.connect(persona / "memories.db", isolation_level=None)) as conn:
        conn.execute("CREATE TEMP TABLE one AS SELECT * FROM memories LIMIT 1")
        for i in range(50):
            conn.execute("UPDATE one SET id = ?, content = ?", (f"m{i}", f"written by the older version {i}"))
            conn.execute("INSERT INTO memories SELECT * FROM one")


def _left_from_a_salvage(persona: Path) -> None:
    (persona / dev_constants.SALVAGE_DIRNAME).mkdir()
    (persona / "memories.db.restore.tmp").write_bytes(b"from a failed attempt")
    body = {"question": "salvage", "answer": "yes", "files": []}
    (persona / "question_request_0000000000001.json").write_text(json.dumps(body), encoding="utf-8")


def _hebbian_gone_without_a_trace(persona: Path) -> None:
    (persona / "hebbian.db").unlink()
    (persona / "hebbian.db.bak1").unlink()
    (persona / RECORD).unlink()
    shutil.rmtree(persona / dev_constants.CHANGE_LOG_DIRNAME)


@pytest.mark.parametrize(
    "since",
    [
        pytest.param(lambda persona: None, id="healthy"),
        pytest.param(_older_version_writes, id="written-by-an-older-version"),
        pytest.param(_left_from_a_salvage, id="temps-and-a-waiting-answer-left"),
        pytest.param(_hebbian_gone_without_a_trace, id="links-gone-and-nothing-says-there-were-any"),
    ],
)
def test_a_note_whose_damage_is_gone_is_removed_and_nothing_is_moved(persona, starts, _no_real_stop, since):
    _copied_persona(persona)
    _write_note(persona)
    since(persona)
    before = _contents(persona)

    db_repair.run_repair(persona, sleep=_no_sleep)

    assert _note(persona) is None and len(starts) == 1 and _contents(persona) == before
    assert not (persona / dev_constants.DAMAGED_FILES_DIRNAME).exists()
    named = "hebbian.db" if since is _hebbian_gone_without_a_trace else NOTE
    assert [r["file"] for r in _rows(persona) if r["action"] == "damage_not_found"] == [named]
    assert not list(persona.glob("*.restore.tmp")) and not list(persona.glob("question_request*"))
    assert not (persona / dev_constants.SALVAGE_DIRNAME).exists()


def _gone(persona: Path, name: str) -> None:
    """A pair with a memory and nothing to compare it with, one of the two moved away and its -wal left."""
    _remember(persona, "old")
    shutil.rmtree(persona / dev_constants.CHANGE_LOG_DIRNAME)
    (persona / name).unlink()
    (persona / f"{name}-wal").write_bytes(b"not yet in the file " * 100)


def _empty_works(persona: Path) -> None:
    with closing(sqlite3.connect(persona / "works.db")) as conn:
        conn.execute("CREATE TABLE t(x)")


def _gone_behind_a_link(persona: Path) -> None:
    (persona / "data").mkdir()
    (persona / "data" / "works.db-wal").write_bytes(b"left")
    _move_behind_a_link(persona, "data", persona.parent / "outside")


def _never_had_a_memory_beside_a_lost_one(persona: Path) -> None:
    MemoryStore(persona / "memories.db").close()
    HebbianMatrix(persona / "hebbian.db").close()
    (persona / "works.db").write_bytes(GARBAGE)


@pytest.mark.parametrize(
    ("make", "noted", "told", "rows"),
    [
        pytest.param(lambda p: _gone(p, "memories.db"), PAIR, {"memories.db": "with the name memories.db-wal"},
                     {"memories.db": "gone"}, id="memories-gone"),
        pytest.param(lambda p: _gone(p, "hebbian.db"), PAIR, {"hebbian.db": "may put that copy in place"},
                     {"hebbian.db": "gone"}, id="links-gone"),
        pytest.param(_empty_works, ["works.db"], {}, {"works.db": "no entries"}, id="other-empty"),
        pytest.param(_gone_behind_a_link, ["data/works.db"], {"data/works.db": "There is no file "}, {"data/works.db": "gone"},
                     id="gone-behind-a-link", marks=pytest.mark.skipif(sys.platform == "win32", reason="makes a link")),
        pytest.param(_never_had_a_memory_beside_a_lost_one, [*PAIR, "works.db"], {"memories.db": "holds no memories"},
                     {"memories.db": "no entries", "hebbian.db": "no entries"}, id="never-had-one-and-the-note-stays"),
        pytest.param(lambda p: _gone(p, "memories.db"), "{ not json", {"memories.db": "record of damage could not be read"},
                     {"memories.db": "gone"}, id="note-unreadable"),
        pytest.param(_never_had_a_memory_beside_a_lost_one, '{"databases": []}', {"memories.db": "could not be read"},
                     {"memories.db": "no entries", "hebbian.db": "no entries"}, id="note-names-nothing-beside-a-lost-one"),
    ],
)  # fmt: skip
def test_a_start_without_entries_is_told(persona, starts, _no_real_stop, make, noted, told, rows):
    make(persona)
    _new_process()
    _write_note(persona, noted)

    db_repair.run_repair(persona, sleep=_no_sleep)

    info = {entry["file"]: entry["why"] for entry in question_notice.read(persona)["info"]}
    assert info.keys() == told.keys() and all(words in info[name] for name, words in told.items())
    said = {r["file"]: r["detail"] for r in _rows(persona) if r["action"] == "damage_not_found"}
    assert said.keys() == rows.keys() and all(words in said[name] for name, words in rows.items())
    stays = (_note(persona) or {}).get("databases")
    lost_one_stays = make is _never_had_a_memory_beside_a_lost_one
    assert (stays, len(starts)) == ((["works.db"], 0) if lost_one_stays else (None, 1))
    for kept in _kept(persona, "*-wal"):
        assert str(kept) in info[kept.name[:-4]] and "Do this before " in info[kept.name[:-4]]


def _sqlite_fault(code: int) -> sqlite3.OperationalError:
    fault = sqlite3.OperationalError("injected")
    fault.sqlite_errorcode = code
    return fault


def _refused_check(cause: int | Exception) -> BrainIntegrityError:
    """As the integrity check raises it: the SQLite error, or the lack of memory, is the cause."""
    refused = BrainIntegrityError("db", "injected")
    refused.__cause__ = _sqlite_fault(cause) if isinstance(cause, int) else cause
    return refused


def _stays_unreadable(monkeypatch, path: Path) -> None:
    """The plain read of ``path`` fails too: a fault that does not pass."""
    real = unreadable.read_fault
    monkeypatch.setattr(unreadable, "read_fault", lambda at: OSError(errno.EIO, "injected") if at == path else real(at))


_UNREAD_PAGE = BrainIntegrityError("db", "failed to get page 3")  # rows of the check: no SQLite error is its cause


@pytest.mark.parametrize(
    ("exc", "times", "unreadable_file", "waited", "restored"),
    [
        pytest.param(_refused_check(sqlite3.SQLITE_IOERR), 1, False, 1, False, id="ioerr"),
        pytest.param(_refused_check(MemoryError()), 1, False, 1, False, id="no-memory"),
        pytest.param(_refused_check(sqlite3.SQLITE_IOERR), 1, True, 0, True, id="ioerr-unreadable"),
        pytest.param(OSError(errno.EIO, "injected"), 1, False, 1, False, id="failed-look"),
        pytest.param(_UNREAD_PAGE, 1, False, 0, False, id="page-read-at-the-second-check"),
        pytest.param(_UNREAD_PAGE, 2, False, 0, True, id="page-unread-twice"),
    ],
)
def test_only_a_fault_that_stays_restores(
    persona, starts, _no_real_stop, monkeypatch, exc, times, unreadable_file, waited, restored
):
    """#838 B55: a database that cannot be read is restored; a fault that may pass keeps the note and is looked at again."""
    path = persona / "crystallizations.db"
    _make_db(path)
    assert db_copy.copy_databases(persona)
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute("INSERT INTO t VALUES ('since the copy')")
    _write_note(persona, [path.name])
    real, left = db_repair.check_database_file, [times]

    def faulty(looked_at, *args, **kwargs):
        if Path(looked_at) == path and left[0]:  # the live file only, never a temp
            left[0] -= 1
            raise exc
        return real(looked_at, *args, **kwargs)

    monkeypatch.setattr(db_repair, "check_database_file", faulty)
    if unreadable_file:
        _stays_unreadable(monkeypatch, path)
    seen: list = []

    db_repair.run_repair(persona, sleep=lambda _: seen.append(_note(persona)["state"]))

    assert seen == ["failed"] * waited
    assert _old_rows(path) == ([("old",)] if restored else [("old",), ("since the copy",)])
    assert _note(persona) is None and len(starts) == 1


def test_a_folder_where_a_change_log_belongs_holds_no_repair_up(persona, starts, _no_real_stop):
    _copied_persona(persona)
    log = persona / dev_constants.CHANGE_LOG_DIRNAME / "memories_changes.db"
    log.unlink()
    log.mkdir()
    _write_note(persona)

    db_repair.run_repair(persona, sleep=_no_sleep)

    assert _note(persona) is None and len(starts) == 1


def test_a_passing_fault_at_the_log_does_not_pass_an_older_database(persona, starts, _no_real_stop, monkeypatch):
    """The compare takes a log it cannot read for no log: the database would then pass, and the note go."""
    _remember(persona, "old")
    assert db_copy.copy_databases(persona)
    older = (persona / "memories.db").read_bytes()
    _remember(persona, "newer")
    _put_in_place(persona / "memories.db", older)
    _new_process()
    _write_note(persona)
    real, left = sqlite_open._log_high_water, [1]

    def faulty(conn, log):
        if left[0]:
            left[0] -= 1
            raise _sqlite_fault(sqlite3.SQLITE_IOERR)
        return real(conn, log)

    monkeypatch.setattr(sqlite_open, "_log_high_water", faulty)
    seen: list = []

    db_repair.run_repair(persona, sleep=seen.append)

    assert seen == [30.0]
    assert _contents(persona) == ["newer", "old"]


def test_a_folder_where_a_database_belongs_ends_the_repair(persona, starts, _no_real_stop, monkeypatch):
    """No restore or salvage gets past it. A folder of no size reads as a database not made yet: not sound either."""
    real, new = db_repair.database_file_state, sqlite_open.DatabaseFile.NEW
    monkeypatch.setattr(db_repair, "database_file_state", lambda db: new if db.is_dir() else real(db))
    (persona / "crystallizations.db" / "theirs").mkdir(parents=True)
    (persona / "data").mkdir()
    _damage(persona / "data" / "works.db")  # no copy: the salvage runs, and its finding joins the folder's
    _write_note(persona, ["crystallizations.db", "data/works.db"])

    db_repair.run_repair(persona, sleep=_no_sleep)

    assert (_note(persona)["state"], starts) == ("cannot_be_read_or_fixed", [])
    assert "crystallizations.db, data/works.db cannot be read or repaired" in _note(persona)["words"]
    assert (persona / "crystallizations.db" / "theirs").is_dir()
    assert not list((persona / dev_constants.DAMAGED_FILES_DIRNAME).glob("*"))


@pytest.mark.parametrize(
    ("fault", "lasting", "waited", "kept"),
    [
        pytest.param(_refused_check(sqlite3.SQLITE_IOERR), False, [30.0], ["newer", "old"], id="passing"),
        pytest.param(_refused_check(sqlite3.SQLITE_IOERR), True, [], ["old"], id="unreadable"),
        pytest.param(_UNREAD_PAGE, False, [], ["newer", "old"], id="page-read-at-the-second-check"),
    ],
)
def test_a_fault_at_the_log_check_replays_the_log_unless_the_log_stays_unreadable(
    persona, starts, _no_real_stop, monkeypatch, fault, lasting, waited, kept
):
    _copied_persona(persona)
    _damage(persona / "memories.db")
    _write_note(persona)
    real, left = sqlite_open.check_database_file, [1]

    def faulty(looked_at, *args, **kwargs):
        if Path(looked_at).name == "memories_changes.db" and kwargs.get("caller") == "replay" and left[0]:
            left[0] -= 1
            raise fault
        return real(looked_at, *args, **kwargs)

    monkeypatch.setattr(sqlite_open, "check_database_file", faulty)
    if lasting:
        _stays_unreadable(monkeypatch, persona / dev_constants.CHANGE_LOG_DIRNAME / "memories_changes.db")
    seen: list = []

    db_repair.run_repair(persona, sleep=seen.append)

    assert seen == waited
    assert _contents(persona) == kept


@pytest.mark.parametrize(
    ("module", "name", "exc", "notices", "noted"),
    [
        pytest.param(question_notice, "add_info", Killed(), 1, PAIR, id="killed-before-the-notice"),
        pytest.param(damage_note, "remove_note", Killed(), 1, PAIR, id="killed-before-the-note-goes"),
        pytest.param(damage_note, "remove_note", Killed(), 1, "{", id="unreadable-and-killed-before-the-note-goes"),
        pytest.param(question_notice, "add_info", OSError("full"), 0, PAIR, id="notice-cannot-be-written"),
    ],
)
def test_the_notice_is_written_once_and_holds_up_no_start(persona, starts, _no_real_stop, monkeypatch, module, name,
                                                          exc, notices, noted):  # fmt: skip
    _gone(persona, "memories.db")
    (persona / dev_constants.DAMAGED_FILES_DIRNAME / "pending.jsonl.2026-01-01T00-00-00Z").mkdir(parents=True)  # no date
    _write_note(persona, noted)
    monkeypatch.setattr(module, name, _fail_nth(getattr(module, name), 1, exc))
    if isinstance(exc, Killed):
        with pytest.raises(Killed):
            db_repair.run_repair(persona, sleep=_no_sleep)
        _new_process()

    db_repair.run_repair(persona, sleep=_no_sleep)

    entries = question_notice.read(persona)["info"]
    assert _note(persona) is None and len(starts) == 1 and len(entries) == notices
    assert all("memories.db-wal" in entry["why"] for entry in entries)


def _held_by_a_writer(persona: Path, monkeypatch) -> Callable[[], None]:
    holder = sqlite3.connect(persona / "works.db", isolation_level=None)
    holder.execute("BEGIN EXCLUSIVE")
    return holder.close


def _held_on_windows(persona: Path, monkeypatch) -> Callable[[], None]:
    """Windows gives SQLite a held file as "cannot open"; the plain read says who is to blame."""
    refused = sqlite3.OperationalError("unable to open database file")
    refused.sqlite_errorcode = sqlite3.SQLITE_CANTOPEN
    real = db_repair.check_database_file
    monkeypatch.setattr(db_repair, "check_database_file", _fail_nth(real, 1, refused))
    monkeypatch.setattr(unreadable, "read_fault", lambda path: OSError(errno.EBUSY, "in use"))
    return lambda: None


@pytest.mark.parametrize("hold", [_held_by_a_writer, _held_on_windows], ids=["busy", "cannot-open-on-windows"])
def test_a_held_database_is_a_failed_attempt_and_is_not_replaced(persona, starts, _no_real_stop, monkeypatch, hold):
    monkeypatch.setattr(dev_constants, "SQLITE_STORE_BUSY_TIMEOUT_S", 0.0)  # the look does not sit out a writer here
    _make_db(persona / "works.db")
    assert db_copy.copy_databases(persona)
    with closing(sqlite3.connect(persona / "works.db")) as conn, conn:
        conn.execute("INSERT INTO t VALUES ('since the copy')")
    _write_note(persona, ["works.db"])
    release = hold(persona, monkeypatch)
    seen: list = []

    def sleep(seconds: float) -> None:
        seen.append((_note(persona)["state"], "begun" in _note(persona)))
        release()

    db_repair.run_repair(persona, sleep=sleep)

    assert seen == [("failed", False)]
    assert _old_rows(persona / "works.db") == [("old",), ("since the copy",)]
    assert _note(persona) is None and len(starts) == 1 and not _kept(persona, "works.db")


def test_the_note_says_begun_before_a_move_and_nothing_moves_when_it_cannot(persona, starts, _no_real_stop, monkeypatch):
    _copied_persona(persona)
    _damage(persona / "memories.db")
    _write_note(persona)
    monkeypatch.setattr(damage_note, "set_begun", _fail_nth(damage_note.set_begun, 1, OSError("no room")))
    begun_at_move: list = []
    real = db_repair.move_database_aside

    def move(*args, **kwargs):
        begun_at_move.append(_note(persona).get("begun"))
        return real(*args, **kwargs)

    monkeypatch.setattr(db_repair, "move_database_aside", move)
    failed: list = []

    def sleep(seconds: float) -> None:
        failed.append(((persona / "memories.db").read_bytes() == GARBAGE, list(begun_at_move)))

    db_repair.run_repair(persona, sleep=sleep)

    assert failed == [(True, [])]
    assert begun_at_move == [sorted(PAIR)] * 2
    _assert_restored(persona)


def test_a_group_that_is_back_leaves_the_note_and_is_not_restored_again(persona, starts, _no_real_stop, monkeypatch):
    names = ["works.db", "crystallizations.db"]
    for name in names:
        _make_db(persona / name)
    assert db_copy.copy_databases(persona)
    for name in names:
        _damage(persona / name)
    _write_note(persona, names)
    with monkeypatch.context() as patch:
        _stage(patch, db_repair, "replace_file", 4, Killed())  # the second group's swap
        with pytest.raises(Killed):
            db_repair.run_repair(persona, sleep=_no_sleep)
    assert _note(persona)["databases"] == ["crystallizations.db"]
    _new_process()

    db_repair.run_repair(persona, sleep=_no_sleep)

    assert len(_kept(persona, "works.db")) == 1, "the finished group is not restored again"
    assert _note(persona) is None and len(starts) == 1


def test_a_timed_retry_does_not_restore_a_restored_group_again(persona, starts, _no_real_stop, monkeypatch):
    _copied_persona(persona)
    _make_db(persona / "works.db")
    assert db_copy.copy_databases(persona)
    _damage(persona / "memories.db")
    _damage(persona / "works.db")
    _write_note(persona, [*PAIR, "works.db"])
    _stage(monkeypatch, db_repair, "_restore", 2, OSError("injected"))  # the second group, once

    db_repair.run_repair(persona, sleep=lambda seconds: None)

    assert _note(persona) is None and _old_rows(persona / "works.db") == [("old",)]
    restored = [row["file"] for row in _rows(persona) if row["action"].startswith(("database_", "restored_without"))]
    assert restored.count("memories.db") == 1 and restored.count("works.db") == 1


def test_a_database_file_that_is_a_link_becomes_a_plain_file(persona, starts, _no_real_stop, tmp_path, requires_symlinks):
    path, outside = persona / "works.db", tmp_path / "elsewhere.db"
    _make_db(path)
    assert db_copy.copy_databases(persona)
    path.rename(outside)
    _damage(outside)
    path.symlink_to(outside)
    _write_note(persona, ["works.db"])

    db_repair.run_repair(persona, sleep=_no_sleep)

    assert not path.is_symlink() and _old_rows(path) == [("old",)]
    assert outside.read_bytes() == GARBAGE and len(starts) == 1


# ---- ending what uses the databases, on processes of the test's own ----------------------------------------------------------


@pytest.fixture
def children(monkeypatch, _no_real_stop):
    """Starts sleeping processes of the test's own, which the real ``kill_command`` may end."""
    monkeypatch.setattr(stop_everything, "_kill_command", real_kill_command)
    started: list[subprocess.Popen] = []

    def start(*argv: str) -> subprocess.Popen:
        started.append(subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)", *argv]))
        return started[-1]

    yield start
    for child in started:
        child.kill()
        child.wait()


def _record(persona: Path, child: subprocess.Popen, token: str | None = "own") -> None:
    path = engine_files.command_run_path(persona, child.pid)
    path.parent.mkdir(exist_ok=True)
    token = process_identity.token_of(child.pid) if token == "own" else token
    path.write_text(json.dumps({"pid": child.pid, "pid_token": token}), encoding="utf-8")


def test_the_repair_ends_every_command_it_can_tell_and_waits_for_the_rest(
    persona, starts, children, monkeypatch, caplog
):
    _copied_persona(persona)
    _damage(persona / "memories.db")
    _write_note(persona)
    first, late, untold, reused, parent = (children() for _ in range(5))
    _record(persona, first)
    _record(persona, untold, None)
    _record(persona, reused, "another-process")  # its writer is gone and the pid names something else
    _record(persona, parent)
    monkeypatch.setattr(stop_everything, "_own_chain", lambda: {os.getpid(), parent.pid})
    waits: list = []

    def sleep(seconds: float) -> None:
        first.poll(), late.poll()  # reap the ended ones
        waits.append(seconds)
        assert len(waits) < 100 and starts == []
        if len(waits) == 1:
            _record(persona, late)  # recorded during the wait
        if len(waits) == 4:
            assert untold.poll() is None and parent.poll() is None, "waited for"
            for child in (untold, parent):  # they end by themselves
                child.kill()
                child.wait()

    db_repair.run_repair(persona, sleep=sleep)

    assert first.poll() is not None and late.poll() is not None
    assert reused.poll() is None, "a reused pid is not ended"
    said = [r.getMessage() for r in caplog.records]
    assert len([line for line in said if f"could not end the running command {untold.pid} " in line]) == 1
    assert len([line for line in said if f"command {parent.pid} runs this repair" in line]) == 1
    assert len(starts) == 1


@pytest.mark.parametrize(
    ("known_by", "asked"),
    [("bridge-file", True), ("lock-and-command-line", True), ("lock-only", False), ("over-the-repair", False)],
)
def test_the_bridge_is_asked_to_exit_and_not_ended_as_a_command(
    persona, starts, children, monkeypatch, caplog, known_by, asked
):
    _copied_persona(persona)
    _damage(persona / "memories.db")
    _write_note(persona)
    argv = ["brain.bridge.runner", "--persona-dir", str(persona)] if known_by == "lock-and-command-line" else []
    bridge = children(*argv)
    monkeypatch.setattr(daemon, "lock_holder", lambda persona_dir: bridge.pid if bridge.poll() is None else None)
    if known_by in ("bridge-file", "over-the-repair"):
        named = SimpleNamespace(pid=bridge.pid, pid_token=process_identity.token_of(bridge.pid))
        monkeypatch.setattr(stop_everything, "_bridge", lambda persona_dir: named)
    if known_by == "over-the-repair":
        monkeypatch.setattr(stop_everything, "_own_chain", lambda: {os.getpid(), bridge.pid})
    if asked or known_by == "over-the-repair":
        _record(persona, bridge)  # it has a run record, as a bridge does
    seen: list = []

    def sleep(seconds: float) -> None:
        request = shutdown_progress.read_record(persona, shutdown_progress.REQUEST_FILENAME)
        seen.append(None if request is None else request["pid"])
        assert bridge.poll() is None, "not ended as a command"
        if len(seen) == 1:
            shutdown_progress.delete_record(persona, shutdown_progress.REQUEST_FILENAME)  # lost: asked again
        if len(seen) == 3:
            bridge.kill()  # its hard exit
            bridge.wait()

    db_repair.run_repair(persona, sleep=sleep)

    assert seen == [bridge.pid if asked else None] * 3
    assert len(starts) == 1
    over = [r for r in caplog.records if "runs this repair; waiting" in r.getMessage()]
    assert len(over) == (1 if known_by == "over-the-repair" else 0)


def test_a_tree_that_is_ended_never_holds_this_process():
    assert os.getpid() not in [child.pid for child in kill._children(psutil.Process(os.getppid()))]


# ---- what a repair that fails again and again keeps (build answer B83) -------------------------------------------------------


def _no_hard_links(monkeypatch) -> None:
    def refuse(*args, **kwargs):
        raise OSError(errno.EPERM, "no hard links on this disk")

    monkeypatch.setattr(os, "link", refuse)


def _stuck(monkeypatch, name: str) -> list[bool]:
    """The side file ``name``, which is made here, cannot be moved aside while the list's one item is True."""
    stuck = [True]
    real = sqlite_open.move_aside

    def move(path, *args, **kwargs):
        if stuck[0] and path.name == name:
            raise PermissionError(errno.EACCES, "held", str(path))
        return real(path, *args, **kwargs)

    monkeypatch.setattr(sqlite_open, "move_aside", move)
    return stuck


def _added_back(persona: Path) -> dict:
    (question,) = [e for e in question_notice.read(persona)["files"].values() if e["question"] == "add_back"]
    return question


@pytest.mark.parametrize("case", ["restore", "salvage", "coarse-file-times"])
def test_a_wal_that_stays_stuck_leaves_one_set(persona, starts, _no_real_stop, monkeypatch, case):
    _copied_persona(persona)
    if case == "salvage":
        _edit_record(persona, "size")  # no verified copy
    else:
        shutil.rmtree(persona / dev_constants.CHANGE_LOG_DIRNAME)  # no replay: there is a question to name the folder
    _damage(persona / "memories.db")
    wal = b"w" * 100
    (persona / "memories.db-wal").write_bytes(wal)
    _write_note(persona)
    _no_hard_links(monkeypatch)
    if case == "coarse-file-times":
        monkeypatch.setattr(shutil, "copystat", lambda *args, **kwargs: None)  # the copy's time is not the file's
    stuck = _stuck(monkeypatch, "memories.db-wal")
    failures: list = []

    def sleep(seconds: float) -> None:
        if _note(persona)["state"] == "salvage_question":
            request = {"question": "salvage", "answer": "yes", "files": [NOTE]}
            (persona / "question_request_0000000000001.json").write_text(json.dumps(request), encoding="utf-8")
            return
        failures.append(seconds)
        stuck[0] = len(failures) < 3

    db_repair.run_repair(persona, sleep=sleep)

    assert len(failures) == 3 and _note(persona) is None
    folders = sorted((persona / dev_constants.DAMAGED_FILES_DIRNAME).iterdir())
    assert len(folders) == (2 if case == "salvage" else 1), "a salvage's offer has one of its own (issue 1022)"
    folder = folders[-1]
    files = {path.name for path in folder.iterdir()}
    assert {"hebbian.db", "memories.db", "memories.db.bak1"} <= files
    assert not [name for name in files if name.endswith(("db-1", "bak1-1"))], "nothing is copied a second time"
    assert (folder / "memories.db-wal").read_bytes() == wal
    assert _added_back(persona)["folders"] == [f"{dev_constants.DAMAGED_FILES_DIRNAME}/{folders[0].name}"]


def test_a_wal_joins_only_the_very_file_that_was_kept(persona, starts, _no_real_stop, monkeypatch):
    name = "kindled_link/kindled_link.db"  # one folder down, as in the kept set
    path = persona / name
    _make_db(path)
    assert db_copy.copy_databases(persona)
    _damage(path)
    wal = path.with_name(path.name + "-wal")
    wal.write_bytes(b"w" * 100)
    _write_note(persona, [name])
    _no_hard_links(monkeypatch)
    stuck = _stuck(monkeypatch, wal.name)
    failures: list = []

    def sleep(seconds: float) -> None:
        failures.append(seconds)
        if len(failures) == 2:
            path.write_bytes(GARBAGE + b"written meanwhile")
        stuck[0] = len(failures) < 4

    db_repair.run_repair(persona, sleep=sleep)

    assert len(failures) == 4 and _note(persona) is None
    first, second = _kept(persona, name)
    assert [first.read_bytes(), second.read_bytes()] == [GARBAGE, GARBAGE + b"written meanwhile"]
    assert [kept.parent for kept in _kept(persona, f"{name}-wal")] == [second.parent]


def test_a_replayed_file_is_kept_when_the_log_is_lost_before_the_next_attempt(persona, starts, _no_real_stop, monkeypatch):
    _copied_persona(persona)
    _damage(persona / "memories.db")
    _write_note(persona)
    real = db_repair._report
    failures: list = []

    def report(persona_dir, name, action, detail, **kwargs):
        if action in ("database_restored", "restored_without_replay") and len(failures) < 2:
            raise OSError("after the swap")
        real(persona_dir, name, action, detail, **kwargs)

    def sleep(seconds: float) -> None:
        failures.append(seconds)
        if len(failures) == 1:
            shutil.rmtree(persona / dev_constants.CHANGE_LOG_DIRNAME)

    monkeypatch.setattr(db_repair, "_report", report)

    db_repair.run_repair(persona, sleep=sleep)

    assert len(failures) == 2 and _contents(persona) == ["old"]
    _first, replayed = _kept(persona, "memories.db")  # a third attempt keeps the bare copy no second time
    with closing(sqlite3.connect(replayed)) as conn:
        assert sorted(row[0] for row in conn.execute("SELECT content FROM memories")) == ["newer", "old"]
    assert f"{dev_constants.DAMAGED_FILES_DIRNAME}/{replayed.parent.name}" in _added_back(persona)["folders"]
