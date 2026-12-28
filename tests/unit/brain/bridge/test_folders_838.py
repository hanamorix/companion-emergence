"""#838 step 34j (spec 8.7, A-16, A-31; build answers B66, B77): one add-back question for one damage, over every folder kept
for it.

Synthetic persona "bob" only, built with the real stores and the real hourly copy. The start of the bridge is recorded, never
run.
"""

from __future__ import annotations

import os
import shutil
import sqlite3
import sys
from contextlib import closing
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from brain import dev_constants
from brain.bridge import db_repair
from brain.forgetting import graveyard
from brain.health import damage_note, db_copy, question_notice
from brain.memory.hebbian import HebbianMatrix
from brain.memory.store import MemoryStore
from brain.recovery import engine as recovery
from brain.utils import sqlite_open
from brain.utils.damaged_files import folder_date, kept_until, until_day
from brain.utils.time import _filename_safe_timestamp, iso_utc
from tests.unit.brain.bridge.test_db_repair_838 import (
    PAIR,
    Killed,
    _contents,
    _fail_nth,
    _kept,
    _new_process,
    _no_sleep,
    _remember,
    _rows,
    _write_note,
    persona,
    starts,
)

__all__ = ["persona", "starts"]  # the fixtures

#: Whether a file that another connection has open can be moved; on Windows it cannot, so the stuck cases are made by hand.
_POSIX = pytest.mark.skipif(sys.platform == "win32", reason="a -wal kept open cannot be set up on Windows")


def _raw(persona: Path, name: str) -> sqlite3.Connection:
    """A connection that records nothing and leaves what it writes in the ``-wal``."""
    conn = sqlite3.connect(persona / name, isolation_level=None)
    conn.execute("PRAGMA wal_autocheckpoint=0")
    return conn


def _held_reader(persona: Path, name: str, table: str) -> sqlite3.Connection:
    """A reader that keeps what follows out of the database file: it stays in the ``-wal``."""
    conn = _raw(persona, name)
    conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    conn.execute("BEGIN")
    conn.execute(f"SELECT count(*) FROM {table}").fetchone()
    return conn


def _unrecorded(conn: sqlite3.Connection, mid: str) -> None:
    """A memory written with no record of it, as an older version of the app writes."""
    conn.execute(
        "INSERT INTO memories (id, content, memory_type, domain, emotions_json, tags_json, created_at) "
        "VALUES (?, ?, 'event', 'd', '{}', '[]', ?)",
        (mid, mid, datetime.now(UTC).isoformat()),
    )


def _ids(persona: Path) -> list[str]:
    with closing(sqlite3.connect(persona / "memories.db")) as conn:
        return [row[0] for row in conn.execute("SELECT id FROM memories ORDER BY rowid")]


def _links(persona: Path) -> set[tuple]:
    with closing(sqlite3.connect(persona / "hebbian.db")) as conn:
        return {tuple(row) for row in conn.execute("SELECT memory_a, memory_b FROM hebbian_edges")}


def _base(persona: Path) -> None:
    for text in ("a", "b", "c", "d", "e"):
        _remember(persona, text)
    assert db_copy.copy_databases(persona)
    _remember(persona, "logged")
    _new_process()


def _questions(persona: Path) -> dict:
    return {n: e for n, e in question_notice.read(persona)["files"].items() if e["question"] == "add_back"}


def _begin(persona: Path) -> None:
    _write_note(persona)
    damage_note.set_begun(persona, list(PAIR))  # as for damage the look would not find again


def _repair(persona: Path, sleep=_no_sleep) -> None:
    _new_process()
    db_repair.run_repair(persona, sleep=sleep)


def _yes(persona: Path) -> str:
    """A yes to the one question; a second one adds nothing."""
    _new_process()
    ((name, _entry),) = _questions(persona).items()
    words = recovery.add_back(persona, name)
    held = _contents(persona), _links(persona)
    recovery.add_back(persona, name)
    assert (_contents(persona), _links(persona)) == held, "a second yes adds nothing"
    return words


def _fail_rename(monkeypatch, name: str, times: int) -> None:
    real, left = db_repair.replace_file, [times]

    def replace(src, dst, **kwargs):
        if str(src).endswith(".restore.tmp") and Path(dst).name == name and left[0]:
            left[0] -= 1
            raise OSError("held")
        return real(src, dst, **kwargs)

    monkeypatch.setattr(db_repair, "replace_file", replace)


def _stuck_wal(monkeypatch, name: str, times: int) -> list[float]:
    """The ``-wal`` of ``name`` cannot be moved for the first ``times`` attempts; returns the waits."""
    real, waits = sqlite_open.move_aside, []

    def move(path, *args, **kwargs):
        if path.name == f"{name}-wal" and len(waits) < times:
            raise PermissionError("held")
        return real(path, *args, **kwargs)

    monkeypatch.setattr(sqlite_open, "move_aside", move)
    return waits


@_POSIX
@pytest.mark.parametrize(
    ("how", "links_on_disk"),
    [  # without hard links: where the kept file is a copy, moved or left by a killed process
        ("hebbian-wal", True),
        ("memories-wal", True),
        ("killed-at-hebbian", True),
        ("killed-at-rename", True),
        ("memories.db", True),
        ("hebbian.db", True),
        ("hebbian-wal", False),
        ("killed-at-hebbian", False),
    ],
)
def test_one_question_over_every_folder_brings_back_what_only_a_wal_held(
    persona, starts, _no_real_stop, monkeypatch, how, links_on_disk
):
    """Three faded links, a forgotten memory, and in the ``-wal`` alone an unrecorded memory, link and newer text."""
    if not links_on_disk:

        def refuse(*args, **kwargs):
            raise OSError("no hard links")

        monkeypatch.setattr(os, "link", refuse)
    _base(persona)
    ids = _ids(persona)
    faded = {tuple(sorted(pair)) for pair in zip(ids[:3], ids[1:4], strict=True)}
    with closing(HebbianMatrix(persona / "hebbian.db")) as links:
        for a, b in faded:
            links.strengthen(a, b, delta=0.2)
    with closing(_raw(persona, "memories.db")) as conn:
        _unrecorded(conn, "old text")
    readers = [_held_reader(persona, "memories.db", "memories"), _held_reader(persona, "hebbian.db", "hebbian_edges")]
    with closing(HebbianMatrix(persona / "hebbian.db")) as links:
        for a, b in faded:
            links._conn.execute("DELETE FROM hebbian_edges WHERE memory_a = ? AND memory_b = ?", (a, b))
        links._conn.commit()
    with closing(MemoryStore(persona / "memories.db")) as store:
        forgotten = ids[4]
        store.hard_delete(forgotten)
    monkeypatch.setattr(graveyard, "read_all", lambda *a, **k: [{"memory_id": forgotten, "forgotten_at_iso": iso_utc(datetime.now(UTC))}])
    pair = tuple(sorted((ids[0], ids[3])))
    writers = [_raw(persona, "memories.db"), _raw(persona, "hebbian.db")]
    _unrecorded(writers[0], "unrecorded")
    writers[0].execute("UPDATE memories SET content = 'newer text' WHERE id = 'old text'")
    writers[1].execute("INSERT INTO hebbian_edges (memory_a, memory_b, weight) VALUES (?, ?, 0.3)", pair)
    _begin(persona)
    sleep = _no_sleep
    if how.endswith("-wal"):
        waits = _stuck_wal(monkeypatch, how.replace("-wal", ".db"), 3)
        sleep = waits.append
    elif how.endswith(".db"):
        _fail_rename(monkeypatch, how, 4)
        sleep = [].append
    else:
        with monkeypatch.context() as patch:
            name, nth = ("move_database_aside", 2) if how == "killed-at-hebbian" else ("replace_file", 1)
            patch.setattr(db_repair, name, _fail_nth(getattr(db_repair, name), nth, Killed()))
            with pytest.raises(Killed):
                _repair(persona)

    _repair(persona, sleep)
    for conn in [*readers, *writers]:
        conn.close()
    _yes(persona)

    got = _contents(persona)
    assert "unrecorded" in got and "newer text" in got and "old text" not in got and "logged" in got
    assert pair in _links(persona) and not _links(persona) & faded, "no faded link comes back"
    assert forgotten not in _ids(persona)
    if how.endswith(".db"):
        assert len(_kept(persona, "memories.db")) == 1, "a repair that fails again and again keeps one set"


@_POSIX
@pytest.mark.parametrize(
    ("stage", "later", "lost"),
    [
        pytest.param(("move_database_aside", 1), True, False, id="before-a-move-written-between"),
        pytest.param(("move_database_aside", 2), False, False, id="at-hebbian"),
        pytest.param(("move_database_aside", 2), True, True, id="at-hebbian-written-between-log-lost"),
        pytest.param(("remove_note", 1), False, True, id="after-the-swap-log-lost"),
        pytest.param(("remove_note", 1), True, False, id="after-the-swap-written-between"),
    ],
)
def test_a_repair_killed_and_begun_again_asks_once_and_brings_everything_back(
    persona, starts, _no_real_stop, monkeypatch, stage, later, lost
):
    """An older version of the app can write between the two processes: that is found and asked about too."""
    _base(persona)
    reader = _held_reader(persona, "memories.db", "memories")
    writer = _raw(persona, "memories.db")
    _unrecorded(writer, "first")
    if lost:
        shutil.rmtree(persona / dev_constants.CHANGE_LOG_DIRNAME)
    _begin(persona)
    with monkeypatch.context() as patch:
        name, nth = stage
        module = damage_note if name == "remove_note" else db_repair
        patch.setattr(module, name, _fail_nth(getattr(module, name), nth, Killed()))
        with pytest.raises(Killed):
            _repair(persona)
    reader.close()
    writer.close()
    if later:
        with closing(sqlite3.connect(persona / "memories.db", isolation_level=None)) as conn:
            _unrecorded(conn, "second")

    _repair(persona)
    _yes(persona)

    got = _contents(persona)
    assert "first" in got and "logged" in got and (not later or "second" in got), got


def test_what_is_mended_between_two_attempts_of_one_process_is_asked_about(persona, starts, _no_real_stop, monkeypatch):
    _base(persona)
    _begin(persona)
    _fail_rename(monkeypatch, "memories.db", 2)
    seen = []

    def sleep(seconds: float) -> None:
        seen.append(len(_questions(persona)))
        if len(seen) == 1:
            with closing(sqlite3.connect(persona / "memories.db", isolation_level=None)) as conn:
                _unrecorded(conn, "mended by hand")

    _repair(persona, sleep)
    _yes(persona)

    assert seen[0] == 0 and "mended by hand" in _contents(persona)


def test_a_links_file_that_never_reads_keeps_no_question(persona, starts, _no_real_stop):
    _base(persona)
    with closing(sqlite3.connect(persona / "memories.db", isolation_level=None)) as conn:
        _unrecorded(conn, "unrecorded")
    (persona / "hebbian.db").write_bytes(b"not a database " * 400)
    _begin(persona)
    _repair(persona)
    ((name, _entry),) = _questions(persona).items()

    assert "could not be read" in recovery.add_back(persona, name)
    assert "unrecorded" in _contents(persona)


@pytest.mark.parametrize("db", PAIR)
def test_a_held_file_keeps_the_question_and_nothing_older_is_added(persona, monkeypatch, db):
    """The newest folder's file is held at the first yes: an older text added once would stay, so it waits for the second."""
    _remember(persona, "in place")
    old = _folder(persona, 2, {"one": "older text", "two": "second"})
    new = _folder(persona, 1, {"one": "newer text", "two": "second"})
    for name, weight in ((old, 0.2), (new, 0.4)):
        with closing(HebbianMatrix(persona / name / "hebbian.db")) as links:
            links.strengthen("one", "two", delta=weight)
    question_notice.offer(persona, "add_back", new, "why", folders=[old, new])

    def weights() -> list[float]:
        with closing(sqlite3.connect(persona / "hebbian.db")) as conn:
            return [row[0] for row in conn.execute("SELECT weight FROM hebbian_edges WHERE memory_a = 'one'")]

    with monkeypatch.context() as patch:
        busy = sqlite3.OperationalError("database is locked")
        busy.sqlite_errorcode = sqlite3.SQLITE_BUSY
        reader = "read_source_memories" if db == "memories.db" else "read_source_edges"
        patch.setattr(recovery, reader, _fail_nth(getattr(recovery, reader), 1, busy))
        with pytest.raises(sqlite3.DatabaseError, match="could not be fully carried out"):
            recovery.add_back(persona, new)
    held_back = _contents(persona)
    assert "older text" not in held_back and "newer text" not in held_back and not weights(), "nothing is added"

    recovery.add_back(persona, new)

    assert "newer text" in _contents(persona) and "older text" not in _contents(persona)
    assert [weight > 0.3 for weight in weights()] == [True], "the newer file's link"


@pytest.mark.parametrize(
    ("fault", "added", "links"),
    [
        ("refused", {"one", "three"}, {("one", "two"), ("one", "three")}),
        ("write", {"one"}, {("one", "two")}),
        ("removal", {"one"}, {("one", "two"), ("one", "three"), ("three", "two")}),
        ("links", set(), {("one", "two")}),
    ],
)
def test_the_links_of_a_memory_that_did_not_get_in_are_taken_out(persona, monkeypatch, fault, added, links):
    """B95: the links go in first. "one - two" was there before the yes."""
    name = _folder(persona, 1, {"one": "1", "two": "2", "three": "3"})
    with closing(HebbianMatrix(persona / name / "hebbian.db")) as kept:
        for pair in (("one", "two"), ("one", "three"), ("two", "three")):
            kept.strengthen(*pair)
    with closing(HebbianMatrix(persona / "hebbian.db")) as live:
        live.strengthen("one", "two")
    recovery.write_add_back(persona, recovery.add_back_offer(persona, name, frozenset({name}), "then", None))
    create, ensure = MemoryStore.create, HebbianMatrix.ensure_edge
    disk = sqlite3.OperationalError("disk I/O error")

    def refusing(store, memory, **kwargs):
        if memory.id == "two":
            raise ValueError("refused") if fault == "refused" else disk
        return create(store, memory, **kwargs)

    def failing(*args):
        raise sqlite3.OperationalError("the removal failed") if fault == "removal" else disk

    if fault == "links":
        monkeypatch.setattr(HebbianMatrix, "ensure_edge", lambda self, a, b, w: failing() if a == "three" else ensure(self, a, b, w))
    else:
        monkeypatch.setattr(MemoryStore, "create", refusing)
    if fault == "removal":
        monkeypatch.setattr(HebbianMatrix, "remove_edge", failing)

    if fault == "refused":
        assert recovery.add_back(persona, name).startswith("2 memories and 1 link between memories were added back")
    else:
        with pytest.raises(sqlite3.OperationalError, match="disk I/O error"):
            recovery.add_back(persona, name)

    assert set(_ids(persona)) & {"one", "two", "three"} == added
    assert _links(persona) == links


def _folder(persona: Path, days_old: float, memories: dict[str, str] | None = None) -> str:
    """A kept-aside folder made ``days_old`` days ago, with a memories.db of ``memories`` (id to text); its name."""
    made = datetime.now(UTC) - timedelta(days=days_old)
    name = f"{dev_constants.DAMAGED_FILES_DIRNAME}/{_filename_safe_timestamp(made)}"
    (persona / name).mkdir(parents=True)
    with closing(MemoryStore(persona / name / "memories.db")):
        pass
    with closing(sqlite3.connect(persona / name / "memories.db", isolation_level=None)) as conn:
        for mid, text in (memories or {}).items():
            _unrecorded(conn, mid)
            conn.execute("UPDATE memories SET content = ?, created_at = '2026-01-01T00:00:00+00:00' WHERE id = ?", (text, mid))
    os.utime(persona / name, (made.timestamp(), made.timestamp()))
    return name


@pytest.mark.parametrize(("lost", "copies"), [(None, 1), ("the log is missing", 2)], ids=["compared", "not-replayed"])
def test_the_yes_of_a_comparison_adds_a_memory_with_a_changed_id_once(persona, lost, copies):
    """B77: judged for each folder against what the database holds by then. The other kind of offer is unchanged."""
    _remember(persona, "other")
    folders = frozenset({_folder(persona, 2, {"one": "the same"}), _folder(persona, 1, {"changed": "the same"})})
    offer = recovery.add_back_offer(persona, min(folders), folders, "the copy's time", lost)
    recovery.write_add_back(persona, offer)

    recovery.add_back(persona, min(folders))

    assert _contents(persona).count("the same") == copies


def test_a_question_takes_folders_and_keeps_its_answer_and_the_words_of_a_lost_log(persona):
    first, second, third = (_folder(persona, days) for days in (3, 2, 1))

    def ask(name: str, lost: str | None) -> dict:
        folders = frozenset({name})
        recovery.write_add_back(persona, recovery.add_back_offer(persona, name, folders, "then", lost)._replace(found_at="t"))
        ((_key, entry),) = _questions(persona).items()
        return entry

    ask(first, None)
    question_notice.update(persona, lambda data: data["files"][first].update(state="no"))
    lost = ask(second, "the log is missing")
    after = ask(third, None)

    assert after["state"] == "no" and after["folders"] == sorted([first, second, third])
    assert "compared" not in after and "the log is missing" in after["why"] and after["why"] == lost["why"]
    assert until_day(kept_until(Path(first).name)) in after["why"], "the earliest day of its folders"


def test_a_question_held_in_memory_keeps_the_words_of_a_lost_log_and_every_folder(persona, monkeypatch):
    _remember(persona, "in place")
    _write_note(persona)
    offer = db_repair._HeldOffer(persona, lambda seconds: None)
    stamps = [_filename_safe_timestamp(datetime.now(UTC) + timedelta(seconds=n)) for n in (1, 2)]
    with monkeypatch.context() as patch:
        patch.setattr(question_notice, "update", _fail_nth(question_notice.update, 1, OSError("full")))
        for stamp, lost in zip(stamps, ("the log is missing", None), strict=True):
            (persona / dev_constants.DAMAGED_FILES_DIRNAME / stamp).mkdir(parents=True)
            shutil.copyfile(persona / "memories.db", persona / dev_constants.DAMAGED_FILES_DIRNAME / stamp / "memories.db")
            patch.setattr(question_notice, "update", _fail_nth(question_notice.update, 1, OSError("full")))
            offer.make(stamp, "then", lost, recovery.Found(1, 0, False))
    offer.finish()

    ((_name, entry),) = _questions(persona).items()
    assert "the log is missing" in entry["why"] and "compared" not in entry
    assert entry["folders"] == sorted(f"{dev_constants.DAMAGED_FILES_DIRNAME}/{stamp}" for stamp in stamps)


def test_the_question_takes_a_folder_that_is_not_filled_yet_after_the_kept_ones_are_gone(persona):
    """``damaged_files/`` emptied by hand between two attempts: the next attempt writes its folder before it fills it."""
    _remember(persona, "in place")
    _write_note(persona)
    offer = db_repair._HeldOffer(persona, lambda seconds: None)
    first, second = (_filename_safe_timestamp(datetime.now(UTC) + timedelta(seconds=n)) for n in (1, 2))
    kept = persona / dev_constants.DAMAGED_FILES_DIRNAME
    (kept / first).mkdir(parents=True)
    shutil.copyfile(persona / "memories.db", kept / first / "memories.db")
    offer.make(first, "then", None, recovery.Found(1, 0, False))
    shutil.rmtree(kept)

    offer.make(second, "then", None, recovery.Found(1, 0, False))

    ((_name, entry),) = _questions(persona).items()
    assert f"{dev_constants.DAMAGED_FILES_DIRNAME}/{second}" in entry["folders"]


@pytest.mark.parametrize(
    ("written_later", "expected"),
    [(False, [("new", False), ("old", False)]), (True, [("new", True), ("new", False), ("old", False)])],
    ids=["wal-is-newer", "written-after-the-wal"],
)
def test_which_file_is_read_with_which_wal(persona, written_later, expected):
    """One file kept twice, once with a ``-wal``: with it, and alone too when it was written to later. Another file after."""
    old, plain, new = (_folder(persona, days) for days in (3, 2, 1))
    for name in (plain, new):
        (persona / name / "memories.db").write_bytes(b"one file, kept twice")
    (persona / new / "memories.db-wal").write_bytes(b"a log")
    stamp = datetime.now(UTC) - timedelta(days=1)
    written = (stamp + timedelta(hours=1 if written_later else -1)).timestamp()
    for name in (plain, new):
        os.utime(persona / name / "memories.db", (written, written))

    readings = recovery._readings(persona, [old, plain, new], "memories.db")

    names = {persona / new: "new", persona / old: "old"}
    assert [(names[folder], alone) for reads, _ in readings for folder, alone in reads] == expected
    assert [otherwise and otherwise[1] for _, otherwise in readings] == [None if written_later else True, None]


@pytest.mark.parametrize("raises", [True, False], ids=["it-raises", "nothing-and-a-fault"])
@pytest.mark.parametrize("db", PAIR)
def test_a_file_that_never_reads_with_its_wal_is_read_alone(persona, monkeypatch, db, raises):
    _remember(persona, "in place")
    name = _folder(persona, 1, {"kept": "from the file alone"})
    with closing(HebbianMatrix(persona / name / "hebbian.db")) as links:
        links.strengthen("kept", "kept-too", delta=0.2)
    (persona / name / f"{db}-wal").write_bytes(b"a damaged log")
    reader = "read_source_memories" if db == "memories.db" else "read_source_edges"
    real = getattr(recovery, reader)

    def read(folder, *, alone, **kwargs):
        if alone:
            return real(folder, alone=alone, **kwargs)
        if raises:
            raise sqlite3.DatabaseError("database disk image is malformed")
        kwargs["unread"].append("a part that does not read")
        return {} if db == "memories.db" else []

    monkeypatch.setattr(recovery, reader, read)
    question_notice.offer(persona, "add_back", name, "why", folders=[name])

    assert "could not be read" in recovery.add_back(persona, name)
    assert "from the file alone" in _contents(persona)


@pytest.mark.parametrize(
    ("found_days_ago", "earlier_left", "own_left"),
    [
        pytest.param(20, 9.0, 14.0, id="a-repair-of-20-days"),  # it had 9 days left when the damage was found
        pytest.param(None, -11.0, 14.0, id="no-time-of-the-finding"),
        pytest.param(-1, -11.0, -6.0, id="a-finding-ahead-of-the-clock"),
    ],
)
def test_the_days_of_a_repair_do_not_count_against_the_kept_folders(persona, found_days_ago, earlier_left, own_left):
    """A-16. ``*_left``: the days from now on for which a folder is kept, of one made before the finding and one of this
    repair's own."""
    earlier, own = _folder(persona, 25), _folder(persona, 20)
    found = None if found_days_ago is None else iso_utc(datetime.now(UTC) - timedelta(days=found_days_ago))
    damage_note.write_note(persona, list(PAIR), "test")
    damage_note._change(persona, {"found_at": found})
    old = until_day(datetime(2000, 1, 1, tzinfo=UTC))
    question_notice.offer(persona, "add_back", own, f"kept{old}, or deleted on 2000-01-01.", folders=[own])
    aside = db_repair._KeptAside()
    aside.folders.add(own)

    def left() -> list[float]:
        now = datetime.now(UTC)
        return [round((kept_until(Path(f).name, folder=persona / f) - now).total_seconds() / 86400, 1) for f in (earlier, own)]

    db_repair._count_the_days(persona, aside)
    assert left() == [earlier_left, own_left]
    new = until_day(kept_until(Path(own).name, folder=persona / own))
    assert _questions(persona)[own]["why"] == f"kept{new}, or deleted on {new.removeprefix(' until ')}."
    before = folder_date(Path(earlier).name, persona / earlier)
    damage_note.write_note(persona, list(PAIR), "a second damage")
    db_repair._count_the_days(persona, aside)
    assert folder_date(Path(earlier).name, persona / earlier) >= before, "a second repair takes nothing back"


@pytest.mark.parametrize("cannot", [False, True], ids=["set", "cannot-be-set"])
def test_a_repair_moves_the_dates_before_its_note_goes(persona, starts, _no_real_stop, monkeypatch, cannot):
    _base(persona)
    earlier = _folder(persona, 25)
    _write_note(persona)
    damage_note._change(persona, {"found_at": iso_utc(datetime.now(UTC) - timedelta(days=20))})
    if cannot:

        def refuse(path, mtime_ns):
            raise PermissionError("not allowed")

        monkeypatch.setattr(db_repair, "set_mtime_ns", refuse)
    damage_note.set_begun(persona, list(PAIR))

    _repair(persona)

    assert damage_note.note_exists(persona) is False and len(starts) == 1
    moved = datetime.now(UTC) - folder_date(Path(earlier).name, persona / earlier) < timedelta(days=6)
    assert moved is not cannot
    assert any(r["file"].endswith(Path(earlier).name) for r in _rows(persona)) is cannot
