"""#838 steps 20 and 22 (spec 8.2, 8.3; acceptance A-10, A-13, A-38, A-40; build answers B5 Q4, B17): the hourly database copy, the
pair record and the clearing of the change logs.

Synthetic databases only. Every database holds one table ``t``; a writer connection is left open where a test needs rows that are
still in the write-ahead log.
"""

from __future__ import annotations

import errno
import json
import os
import sqlite3
import subprocess
import sys
import threading
import time
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

import pytest

from brain import dev_constants
from brain.bridge import supervisor
from brain.bridge.central_cadence import JobOutcome
from brain.bridge.events import EventBus
from brain.bridge.provider import FakeProvider
from brain.health import db_copy, question_notice
from brain.health.alarm import compute_pending_alarms
from brain.health.anomaly import BrainIntegrityError
from brain.memory.store import Memory, MemoryStore
from brain.utils import log_throttle, sqlite_open
from brain.works.location import works_db_path
from brain.works.store import WorksStore
from tests.dry_run_support import bad_error_text

EVERY_DATABASE = (
    "memories.db",
    "hebbian.db",
    "crystallizations.db",
    "works.db",
    "data/works.db",
    "kindled_link/kindled_link.db",
    "attunement/patterns.db",
    "known_names.db",
    "memory_activation_baseline.db",
)
RECORD = dev_constants.DB_PAIR_RECORD_FILENAME


@pytest.fixture(autouse=True)
def _fresh_throttle(monkeypatch):
    monkeypatch.setattr(log_throttle, "_last", {})


@pytest.fixture
def persona(tmp_path) -> Path:
    folder = tmp_path / "bob"
    folder.mkdir()
    return folder


@pytest.fixture
def writers():
    """Connections a test leaves open; closed at the end."""
    opened: list[sqlite3.Connection] = []
    yield opened
    for conn in opened:
        conn.close()


def _make(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path, isolation_level=None)) as conn:
        conn.execute("PRAGMA journal_mode = WAL")
        conn.execute("CREATE TABLE IF NOT EXISTS t(x TEXT)")
        conn.execute("INSERT INTO t VALUES (?)", (value,))


def _commit(path: Path, value: str) -> None:
    with closing(sqlite3.connect(path, isolation_level=None)) as conn:
        conn.execute("INSERT INTO t VALUES (?)", (value,))


def _values(path: Path) -> list[str]:
    with closing(sqlite3.connect(path)) as conn:
        assert conn.execute("PRAGMA integrity_check").fetchall() == [("ok",)]
        return [row[0] for row in conn.execute("SELECT x FROM t ORDER BY rowid")]


def _bak(persona: Path, name: str) -> Path:
    return persona / f"{name}.bak1"


def _record(persona: Path) -> dict:
    return json.loads((persona / RECORD).read_text(encoding="utf-8"))


def _rows(persona: Path) -> list[dict]:
    log = persona / dev_constants.HEARTBEAT_LOG_NAME
    if not log.exists():
        return []
    return [a for line in log.read_text(encoding="utf-8").splitlines() for a in json.loads(line)["anomalies"]]


def _leftovers(persona: Path) -> list[str]:
    return sorted(p.relative_to(persona).as_posix() for p in persona.rglob("*.bak?.tmp*"))


def test_the_set_is_every_db_by_name_outside_the_skipped_folders(persona):
    wanted = [*EVERY_DATABASE, "notes/any.DB"]
    skipped = [
        "damaged_files/2026-04-25T18-30-00Z/memories.db",
        "damaged_files/2026-04-25T18-30-00Z/gone.db.bak1",
        "backups/memories.db",
        "recover-backup-20260425/memories.db",
        "images/x.db",
        "files/x.db",
        "embeddings.db",
        "memories.db.bak1",
        "memories.db-wal",
        "memories.db.bak1.tmp",
    ]
    for name in (*wanted, *skipped):
        (persona / name).parent.mkdir(parents=True, exist_ok=True)
        (persona / name).write_bytes(b"")
    (persona / "folder.db").mkdir()
    (persona / "data" / "only_the_copy.db.bak1").write_bytes(b"")  # a database whose file is gone is found by its copy
    wanted.append("data/only_the_copy.db")
    assert sorted(p.relative_to(persona).as_posix() for p in db_copy.database_files(persona)) == sorted(wanted)


@pytest.fixture
def no_index_check(monkeypatch):
    """For a ``memories.db`` that is not the app's: the job's check of its search index would open it and start its log."""
    monkeypatch.setattr(db_copy, "check_search_index", lambda db, **kwargs: None)


@pytest.mark.usefixtures("no_index_check")
def test_every_database_gets_a_checked_copy_and_the_pair_is_recorded(persona, writers):
    for name in EVERY_DATABASE:
        _make(persona / name, f"first {name}")
    writer = sqlite3.connect(persona / "memories.db", isolation_level=None)
    writers.append(writer)
    writer.execute("PRAGMA wal_autocheckpoint = 0")
    writer.execute("INSERT INTO t VALUES ('only in the log')")
    writer.execute("CREATE TABLE change_counter (id INTEGER PRIMARY KEY, seq INTEGER)")
    writer.execute("INSERT INTO change_counter VALUES (1, 7)")
    for suffix in ("", "-wal"):
        (persona / f"crystallizations.db.bak1.tmp{suffix}").write_bytes(b"left by a killed run")

    assert db_copy.copy_databases(persona) is True

    for name in EVERY_DATABASE:
        expected = [f"first {name}"] + (["only in the log"] if name == "memories.db" else [])
        assert _values(_bak(persona, name)) == expected, name
    record = _record(persona)
    assert sorted(record) == ["hebbian.db", "memories.db"]
    # each copy's change counter: the number the copied file holds, 0 for one that was never recorded
    assert (record["memories.db"]["counter"], record["hebbian.db"]["counter"]) == (7, 0)
    for name, entry in record.items():
        assert entry["size"] == _bak(persona, name).stat().st_size
        assert entry["copied_at"].endswith("Z")
    assert _leftovers(persona) == []
    assert _rows(persona) == []

    _commit(persona / "works.db", "second")
    assert db_copy.copy_databases(persona) is True
    assert _values(_bak(persona, "works.db")) == ["first works.db", "second"]


def _copied_once(persona: Path) -> dict[str, bytes]:
    """One good run over the pair and one nested database, then a new row in each, so a later copy would differ."""
    names = ("memories.db", "hebbian.db", "kindled_link/kindled_link.db")
    for name in names:
        _make(persona / name, "old")
    assert db_copy.copy_databases(persona) is True
    for name in names:
        _commit(persona / name, "new")
        (persona / f"{name}.bak2").touch()  # an older copy of today: none is due
    return {name: _bak(persona, name).read_bytes() for name in names}


def _older(persona: Path, name: str) -> Path:
    return persona / f"{name}.bak2"


def _copied_with_older_copies(persona: Path, hours: float, aged: list[str]) -> None:
    """Current copies that end in "old" (the databases one row more, "new"), older copies that hold "older", ``aged``'s ``hours``
    old."""
    names = ("memories.db", "hebbian.db", "known_names.db")
    for name in names:
        _make(persona / name, "older")
    assert db_copy.copy_databases(persona) is True
    for name in names:
        _older(persona, name).write_bytes(_bak(persona, name).read_bytes())
        _commit(persona / name, "old")
    assert db_copy.copy_databases(persona) is True  # renews each .bak1; no older copy is due
    for name in names:
        _commit(persona / name, "new")
    for name in aged:
        if hours is None:
            _older(persona, name).unlink()
        else:
            os.utime(_older(persona, name), (time.time() - hours * 3600,) * 2)


@pytest.mark.parametrize(
    "hours, aged, taken",
    [
        (23, ["memories.db", "hebbian.db", "known_names.db"], False),
        (25, ["hebbian.db", "known_names.db"], True),  # one member due takes both
        (-25, ["memories.db", "known_names.db"], True),
        (None, ["memories.db", "hebbian.db", "known_names.db"], True),
    ],
    ids=["young", "a-day-old", "a-day-ahead", "missing"],
)
def test_the_older_copy_is_taken_from_the_current_one_once_a_day(persona, hours, aged, taken):
    _copied_with_older_copies(persona, hours, aged)
    was = {name: _values(_bak(persona, name)) for name in ("memories.db", "hebbian.db", "known_names.db")}

    assert db_copy.copy_databases(persona) is True

    for name, current in was.items():
        assert _values(_older(persona, name)) == (current if taken else ["older"]), name
        assert _values(_bak(persona, name))[-1] == "new", name
    assert _leftovers(persona) == []


@pytest.mark.parametrize("why", ["bad-current-copy", "empty-record", "stop"])
def test_an_older_copy_that_cannot_be_taken_stays(persona, monkeypatch, why):
    names = ["memories.db", "hebbian.db"]
    _copied_with_older_copies(persona, 25, names)
    before = {name: (_older(persona, name).read_bytes(), _bak(persona, name).read_bytes()) for name in names}
    stop = None
    if why == "bad-current-copy":
        _bak(persona, "hebbian.db").write_bytes(b"not a database " * 400)
    elif why == "empty-record":
        (persona / RECORD).write_text("{}", encoding="utf-8")
    else:
        monkeypatch.setattr(dev_constants, "DB_COPY_STEP_PAGES", 1)

        answers = iter([False, True])  # yes once, in the older copy: a current copy started after it would go through
        stop = lambda: next(answers, False)  # noqa: E731

    assert db_copy.copy_databases(persona, stop) is True

    for name in names:
        assert _older(persona, name).read_bytes() == before[name][0], name
        assert (_bak(persona, name).read_bytes() == before[name][1]) is (why == "stop"), name
    reported = [r["file"] for r in _rows(persona)]
    assert reported == (["hebbian.db"] if why == "bad-current-copy" else [])
    assert _leftovers(persona) == []


@pytest.mark.parametrize(("spare", "taken"), [(2.5, False), (5.5, True)], ids=["nearly-full", "room"])  # in databases' sizes
def test_the_older_copy_never_takes_the_room_of_the_current_one(persona, monkeypatch, spare, taken):
    names, unit, real = ["memories.db", "hebbian.db", "known_names.db"], 1_000_000, db_copy.copy_database
    for name in names:
        _make(persona / name, "x" * unit)
    # an emulated disk: it holds the databases, a current copy of each, and ``spare`` more (#838 step 84)
    free = lambda: int((6 + spare) * unit) - sum(p.stat().st_size for p in persona.rglob("*") if p.is_file())  # noqa: E731
    def copy_if_it_fits(source, dest, stop):
        if Path(source.execute("PRAGMA database_list").fetchone()[2]).stat().st_size > free():
            raise OSError("disk is full")
        real(source, dest, stop)

    monkeypatch.setattr(db_copy.shutil, "disk_usage", lambda path: SimpleNamespace(free=free()))
    monkeypatch.setattr(db_copy, "copy_database", copy_if_it_fits)
    for run in range(4):
        for name in names:
            _commit(persona / name, f"run {run}")
            if run == 3 and taken:
                os.utime(_older(persona, name), (time.time() - 25 * 3600,) * 2)
        db_copy.copy_databases(persona)
        assert [_values(_bak(persona, name))[-1] for name in names] == [f"run {run}"] * 3
    older = [_values(_older(persona, name))[-1] for name in names if _older(persona, name).exists()]
    assert older == (["run 2"] * 3 if taken else []) and bool(_rows(persona)) is not taken  # left out means reported


@pytest.mark.parametrize(
    "case, gone, renewed",  # by place in ``names``: ``gone``, no older copy afterwards
    [
        ("exactly-the-room", [], [0, 1, 2]),
        ("one-byte-short", [0, 1], [0, 1, 2]),
        ("out-of-reach", [], []),  # one byte short even without the older copies
        ("room-found", [], []),  # the copy fails all the same
        ("bad-current-copy", [2], [2]),
        ("no-older-taken", [0, 1], [0, 1, 2]),  # it would leave the next current copy one byte short
    ],
)
def test_a_full_disk_gives_up_the_older_copy_only_when_that_makes_the_current_one(persona, monkeypatch, case, gone, renewed):
    names, unit, real = ["memories.db", "hebbian.db", "known_names.db"], 1_000_000, db_copy.copy_database
    for name, table in zip(names, ["memories", "hebbian_edges", "other"], strict=True):
        _make(persona / name, "x" * unit)
        with closing(sqlite3.connect(persona / name)) as conn:
            conn.execute(f"CREATE TABLE {table}(x)")
    db_copy.copy_databases(persona)
    for name in names:
        _older(persona, name).write_bytes(_bak(persona, name).read_bytes())
        _commit(persona / name, "new")
    if case == "bad-current-copy":
        _bak(persona, "hebbian.db").write_bytes(b"not a database " * 400)
    used = lambda: sum(p.stat().st_size for p in persona.rglob("*") if p.is_file())  # noqa: E731
    size_of = lambda paths: sum(p.stat().st_size for p in paths)  # noqa: E731
    live, copies = [persona / n for n in names[:2]], [_bak(persona, n) for n in names[:2]]
    olders = size_of(_older(persona, n) for n in names[:2])
    need = size_of([*live, persona / RECORD]) + 2 * 4096  # one page of each, for the copy's journal
    opened = 2 * 32768  # the ``-shm`` that opening each database of the pair makes
    if case == "no-older-taken":
        for name in names[:2]:
            _older(persona, name).unlink()
    lone = size_of([persona / names[2]]) + 4096  # what ``known_names.db`` needs, its own ``-shm`` made by its open
    short = {"one-byte-short": -1, "out-of-reach": -olders - 1, "room-found": 2 * unit, "bad-current-copy": lone - 1 + 32768 - need}
    short["no-older-taken"] = size_of(copies) - 1  # the older copy is written from the current one
    capacity = used() + need + opened + short.get(case, 0)  # an emulated disk
    if case == "room-found":  # what a killed run left is not room that is taken
        (persona / "memories.db.bak1.tmp").write_bytes(b"x" * int(2.5 * unit))
    real_connect = sqlite3.connect

    def copy_if_it_fits(source, dest, stop):
        database = Path(source.execute("PRAGMA database_list").fetchone()[2])
        unit_named = "known_names.db" if database.name == "known_names.db" else "memories.db and hebbian.db"
        assert not [r for r in _rows(persona) if f"older copy of {unit_named}" in r["detail"]]  # no row before the copy
        if case == "room-found" or database.stat().st_size > capacity - used():
            raise OSError(errno.ENOSPC, "disk is full")
        real(source, dest, stop)

    # With no room, a copy or a finished temporary opens only as immutable, or as the job's check of its temporary copy does:
    # in exclusive mode, which makes no ``-shm`` (#838 B100).
    def connect(database, *args, **kwargs):
        name = str(database)
        there = name.startswith("file:") or Path(name).exists()  # the copy's own new file is not there yet
        if there and name.split("?")[0].endswith((".bak1", ".tmp")) and not ("immutable=1" in name or "mode=rw" in name):
            raise sqlite3.OperationalError("disk I/O error")
        return real_connect(database, *args, **kwargs)

    monkeypatch.setattr(db_copy.shutil, "disk_usage", lambda path: SimpleNamespace(free=capacity - used()))
    monkeypatch.setattr(db_copy, "copy_database", copy_if_it_fits)
    monkeypatch.setattr(sqlite_open.sqlite3, "connect", connect)

    db_copy.copy_databases(persona)

    monkeypatch.undo()
    assert [_older(persona, name).exists() for name in names] == [place not in gone for place in range(3)]
    assert [place for place, name in enumerate(names) if _bak(persona, name).read_bytes().count(b"new")] == renewed
    told = [r["detail"] for r in _rows(persona) if "removed to make room" in r["detail"]]
    assert len(told) == (case in ("one-byte-short", "bad-current-copy"))
    assert case != "one-byte-short" or "memories.db and hebbian.db" in told[0]


@pytest.mark.parametrize("how", ["check", "backup"])
@pytest.mark.parametrize("bad", ["kindled_link/kindled_link.db", "hebbian.db"], ids=["single", "pair-member"])
def test_a_failed_copy_keeps_the_old_copy_and_is_reported(persona, monkeypatch, how, bad):
    old = _copied_once(persona)
    old_record = _record(persona)
    if how == "check":
        real = db_copy.check_database_file

        def check(path, **options):
            if Path(path).name == f"{Path(bad).name}.bak1.tmp":
                raise BrainIntegrityError(str(path), "row 1 missing from index")
            real(path, **options)

        monkeypatch.setattr(db_copy, "check_database_file", check)
    else:
        for suffix in ("-wal", "-shm"):
            (persona / f"{bad}{suffix}").unlink(missing_ok=True)
        (persona / bad).write_bytes(b"not a database " * 400)

    assert db_copy.copy_databases(persona) is True

    kept = {"memories.db", "hebbian.db"} if bad == "hebbian.db" else {bad}
    for name in old:
        assert (_bak(persona, name).read_bytes() == old[name]) is (name in kept), name
    assert (_record(persona) == old_record) is (bad == "hebbian.db")
    assert [(r["file"], r["kind"], r["action"]) for r in _rows(persona)] == [(bad, "io_fault", "alarmed_unrecoverable")]
    assert compute_pending_alarms(persona) == []  # one failure counts toward the threshold, it does not alarm by itself
    assert _leftovers(persona) == []


@pytest.mark.parametrize("written", ["memories.db", "hebbian.db"])
def test_a_commit_between_the_two_copies_discards_the_pair(persona, monkeypatch, written):
    old = _copied_once(persona)
    old_record = _record(persona)
    real = db_copy.copy_database

    def copy_then_commit(source, dest, stop):
        real(source, dest, stop)
        if Path(dest).name == "memories.db.bak1.tmp":
            _commit(persona / written, "during the copy")

    monkeypatch.setattr(db_copy, "copy_database", copy_then_commit)

    assert db_copy.copy_databases(persona) is False

    for name in ("memories.db", "hebbian.db"):
        assert _bak(persona, name).read_bytes() == old[name], name
    assert _record(persona) == old_record
    assert _bak(persona, "kindled_link/kindled_link.db").read_bytes() != old["kindled_link/kindled_link.db"]
    assert [r["file"] for r in _rows(persona)] == ["memories.db", "hebbian.db"]
    assert all("written while it was being copied" in r["detail"] for r in _rows(persona))
    assert question_notice.read(persona)["files"] == {}  # they were read: no second look at them
    assert _leftovers(persona) == []


def test_the_copies_are_checked_after_the_window_so_a_commit_during_the_check_discards_nothing(persona, monkeypatch):
    _copied_once(persona)
    real = db_copy.check_database_file

    def commit_then_check(path, **options):
        _commit(persona / "memories.db", "during the check")
        real(path, **options)

    monkeypatch.setattr(db_copy, "check_database_file", commit_then_check)
    assert db_copy.copy_databases(persona) is True
    assert _values(_bak(persona, "memories.db")) == ["old", "new"]


def test_a_publish_that_fails_half_way_leaves_no_pair_on_record(persona, monkeypatch):
    _copied_once(persona)
    real = db_copy.replace_file

    def replace(src, dst):
        if Path(dst).name == "hebbian.db.bak1":
            raise PermissionError("held open")
        real(src, dst)

    monkeypatch.setattr(db_copy, "replace_file", replace)
    assert db_copy.copy_databases(persona) is True
    assert _record(persona) == {}
    assert [r["file"] for r in _rows(persona)] == ["hebbian.db"]
    assert _leftovers(persona) == []


def test_a_record_write_that_fails_is_reported_as_the_pair(persona, monkeypatch):
    _copied_once(persona)
    real = db_copy.write_json
    writes: list[dict] = []

    def write(path, data):
        writes.append(data)
        if len(writes) == 2:
            raise PermissionError("held open")
        real(path, data)

    monkeypatch.setattr(db_copy, "write_json", write)
    db_copy.copy_databases(persona)
    assert _record(persona) == {}
    assert [r["file"] for r in _rows(persona)] == ["memories.db"]


def test_the_old_works_file_is_not_retired_while_it_is_being_copied(persona, monkeypatch):
    """#838 build answer B14: a copy published after the retire would be a copy with no file, read as damage every hour."""
    WorksStore(persona / "data" / "works.db")
    real = db_copy.copy_database
    retiring = threading.Thread(target=works_db_path, args=(persona,), daemon=True)
    waited: list[bool] = []

    def copy_while_a_retire_is_asked(source, dest, stop):
        if Path(dest).parent.name == "data":
            retiring.start()
            retiring.join(timeout=0.5)
            waited.append(retiring.is_alive())
        real(source, dest, stop)

    monkeypatch.setattr(db_copy, "copy_database", copy_while_a_retire_is_asked)
    db_copy.copy_databases(persona)
    retiring.join(timeout=10.0)

    assert waited == [True]
    assert not (persona / "data" / "works.db.bak1").exists()
    assert (persona / "data" / "works.db.migrated.bak1").is_file()


@pytest.mark.parametrize(
    "stop_after, copied",
    [
        (0, []),
        (1, ["hebbian.db", "memories.db"]),
        (2, ["crystallizations.db", "hebbian.db", "memories.db"]),
    ],
    ids=["before-the-pair", "after-the-pair", "after-one-more"],
)
def test_no_copy_starts_after_a_stop_is_asked(persona, stop_after, copied):
    for name in ("memories.db", "hebbian.db", "crystallizations.db", "works.db"):
        _make(persona / name, "x")
    asked = iter([False] * stop_after)
    db_copy.copy_databases(persona, lambda: next(asked, True))
    assert sorted(p.name.removesuffix(".bak1") for p in persona.glob("*.bak1")) == copied


@pytest.mark.parametrize("name", ["memories.db", "hebbian.db"])
def test_a_lone_pair_member_is_copied_with_no_record(persona, name):
    _make(persona / name, "alone")
    assert db_copy.copy_databases(persona) is True
    assert _values(_bak(persona, name)) == ["alone"]
    assert not (persona / RECORD).exists()


def _empty(path: Path, how: str) -> None:
    for suffix in ("-wal", "-shm"):
        path.with_name(path.name + suffix).unlink(missing_ok=True)
    if how == "missing":
        path.unlink()
    else:
        path.write_bytes(b"")


@pytest.mark.parametrize("how", ["missing", "zero-bytes"])
@pytest.mark.parametrize("emptied", ["kindled_link/kindled_link.db", "hebbian.db"], ids=["single", "pair-member"])
def test_an_emptied_database_with_a_copy_is_damaged_and_no_copy_is_replaced(persona, how, emptied):
    old = _copied_once(persona)
    old_record = _record(persona)
    _empty(persona / emptied, how)
    (persona / f"{emptied}-wal").write_bytes(b"committed changes")  # any connection to the database would delete this
    (persona / f"{emptied}-journal").write_bytes(b"journal")

    assert db_copy.copy_databases(persona) is True

    held = {"memories.db", "hebbian.db"} if emptied == "hebbian.db" else {emptied}
    for name in old:
        assert (_bak(persona, name).read_bytes() == old[name]) is (name in held), name
    assert (_record(persona) == old_record) is (emptied == "hebbian.db")
    assert (persona / f"{emptied}-wal").read_bytes() == b"committed changes"
    assert (persona / f"{emptied}-journal").read_bytes() == b"journal"
    assert (persona / emptied).exists() is (how == "zero-bytes")
    noted = ["memories.db", "hebbian.db"] if emptied == "hebbian.db" else [emptied]
    assert [(r["file"], r["kind"], r["action"]) for r in _rows(persona)] == [
        (emptied, "sqlite_integrity_fail", "alarmed_unrecoverable"),
        *[(name, "sqlite_integrity_fail", "app_stopped") for name in noted],
    ]
    assert sorted(entry.file for entry in compute_pending_alarms(persona)) == sorted(noted)


@pytest.mark.parametrize("how", ["missing", "zero-bytes"])
@pytest.mark.parametrize("name", ["works.db", "hebbian.db"], ids=["single", "pair-member"])
def test_an_emptied_database_with_no_copy_is_new_and_is_not_connected_to(persona, how, name):
    _make(persona / "memories.db", "kept")
    _make(persona / name, "x")
    _empty(persona / name, how)
    (persona / f"{name}-wal").write_bytes(b"committed changes")

    assert db_copy.copy_databases(persona) is True

    assert _values(_bak(persona, "memories.db")) == ["kept"]
    assert not _bak(persona, name).exists()
    assert (persona / f"{name}-wal").read_bytes() == b"committed changes"
    assert not (persona / RECORD).exists()
    assert _rows(persona) == []


def test_a_database_with_tables_and_no_rows_is_copied(persona):
    _copied_once(persona)
    with closing(sqlite3.connect(persona / "kindled_link/kindled_link.db", isolation_level=None)) as conn:
        conn.execute("DELETE FROM t")
    assert db_copy.copy_databases(persona) is True
    assert _values(_bak(persona, "kindled_link/kindled_link.db")) == []
    assert _rows(persona) == []


@pytest.mark.parametrize("unreadable", ["crystallizations.db", "memories.db"], ids=["single", "pair-member"])
def test_a_database_that_cannot_be_looked_at_is_an_io_fault_and_is_not_copied(persona, monkeypatch, unreadable):
    for name in ("memories.db", "hebbian.db", "crystallizations.db"):
        _make(persona / name, "x")
    real = db_copy.database_file_state

    def look(path):
        if Path(path).name == unreadable:
            raise PermissionError("held")
        return real(path)

    monkeypatch.setattr(db_copy, "database_file_state", look)
    assert db_copy.copy_databases(persona) is True
    held = {"memories.db", "hebbian.db"} if unreadable == "memories.db" else {unreadable}
    for name in ("memories.db", "hebbian.db", "crystallizations.db"):
        assert _bak(persona, name).exists() is (name not in held), name
    assert [(r["file"], r["kind"]) for r in _rows(persona)] == [(unreadable, "io_fault")]


def test_a_source_that_cannot_be_opened_is_reported_by_its_own_name(persona, monkeypatch):
    for name in ("memories.db", "hebbian.db"):
        _make(persona / name, "x")
    real = db_copy.open_copy_source

    def open_source(path, uri_options=""):
        if Path(path).name == "hebbian.db":
            raise sqlite3.OperationalError("unable to open database file")
        return real(path, uri_options)

    monkeypatch.setattr(db_copy, "open_copy_source", open_source)
    db_copy.copy_databases(persona)
    assert [r["file"] for r in _rows(persona)] == ["hebbian.db"]


def test_the_copy_source_writes_nothing_and_creates_nothing(persona):
    _make(persona / "a b#%41.db", "x")  # characters a database address built by hand would misread
    (db,) = db_copy.database_files(persona)
    with closing(sqlite_open.open_copy_source(db)) as source:
        assert source.execute("SELECT x FROM t").fetchall() == [("x",)]
        with pytest.raises(sqlite3.OperationalError):
            source.execute("INSERT INTO t VALUES ('y')")
    with pytest.raises(sqlite3.OperationalError):
        sqlite_open.open_copy_source(persona / "absent.db")
    assert not (persona / "absent.db").exists()


def _job(persona: Path, interval: float, should_stop=None):
    jobs = supervisor._build_gated_jobs(
        persona_dir=persona,
        provider=FakeProvider(),
        event_bus=EventBus(),
        is_session_busy=None,
        finalize_after_hours=24.0,
        finalize_interval_s=None,
        initiate_review_interval_s=None,
        maintenance_interval_s=None,
        self_model_interval_s=None,
        compaction_interval_s=None,
        calibration_interval_s=None,
        interest_sweep_interval_s=None,
        judge_selftune_interval_s=None,
        clustering_interval_s=None,
        intensity_drivers=lambda: None,
        tick_stats={"closed_sessions": 0, "pruned_empty_sessions": 0},
        should_stop=should_stop,
        db_copy_interval_s=interval,
    )
    (job,) = [j for j in jobs if j.name == "db_copy"]
    return job


@pytest.mark.parametrize("cut", [False, True], ids=["nothing-cut", "a-later-copy-cut"])
def test_after_a_discarded_pair_the_job_waits_one_interval_unless_a_later_copy_was_cut(persona, monkeypatch, cut):
    clock = [1000.0]
    kept = [False, True, True]
    calls: list[float] = []

    def copy(_persona_dir, should_stop, _stop_clearing):
        calls.append(clock[0])
        should_stop()  # a later copy of the same run, cut when this answers yes
        return kept.pop(0)

    monkeypatch.setattr(supervisor, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    monkeypatch.setattr(supervisor.db_copy, "copy_databases", copy)
    job = _job(persona, 50.0, should_stop=lambda: cut and len(calls) == 1)

    assert job.run() is (JobOutcome.PAUSED if cut else JobOutcome.SKIPPED)
    clock[0] += 49.0
    assert job.run() is (JobOutcome.COMPLETED if cut else JobOutcome.SKIPPED)
    clock[0] += 1.0
    assert job.run() is JobOutcome.COMPLETED
    assert calls == [1000.0, *([1049.0] if cut else []), 1050.0]


@pytest.mark.parametrize("stop_at", [2, 4], ids=["in-the-pair's-second-file", "in-a-lone-database"])
def test_a_copy_stopped_between_two_steps_publishes_nothing(persona, monkeypatch, stop_at):
    old = _copied_once(persona)
    old_record = _record(persona)
    monkeypatch.setattr(dev_constants, "DB_COPY_STEP_PAGES", 1)  # each database here has two pages
    asked = iter([False] * stop_at)

    assert db_copy.copy_databases(persona, lambda: next(asked, True)) is True

    unchanged = set(old) if stop_at == 2 else {"kindled_link/kindled_link.db"}
    assert {name for name in old if _bak(persona, name).read_bytes() == old[name]} == unchanged
    assert (_record(persona) == old_record) is (stop_at == 2)
    assert _rows(persona) == []  # a stop is no failure
    assert _leftovers(persona) == []


@pytest.mark.usefixtures("no_index_check")
def test_a_stepped_copy_is_flushed_each_step_and_a_commit_between_steps_does_not_start_it_over(persona, monkeypatch):
    old = _copied_once(persona)
    monkeypatch.setattr(dev_constants, "DB_COPY_STEP_PAGES", 1)
    flushed: list[int] = []
    monkeypatch.setattr(os, "fdatasync", flushed.append, raising=False)
    asked: list[int] = []

    def commit_and_go_on() -> bool:
        asked.append(1)
        assert len(asked) < 50, "the copy starts over at every commit"
        _commit(persona / "memories.db", "between two steps")
        return False

    assert db_copy.copy_databases(persona, commit_and_go_on) is False  # the pair was written during the copy

    assert len(flushed) == 6  # one for each step: three files of two pages
    for name in ("memories.db", "hebbian.db"):
        assert _bak(persona, name).read_bytes() == old[name], name


@pytest.mark.parametrize(
    "message, outcome, published",
    [
        ("during the copy", JobOutcome.PAUSED, False),
        ("after the copy", JobOutcome.COMPLETED, True),
        ("a stop", JobOutcome.PAUSED, False),
    ],
)
def test_the_job_pauses_only_when_a_copy_was_cut_short_or_not_started(persona, monkeypatch, message, outcome, published):
    old = _copied_once(persona)
    monkeypatch.setattr(dev_constants, "DB_COPY_STEP_PAGES", 1)
    busy: list[bool] = []
    idle = iter([True, False]) if message == "during the copy" else None
    # idle again after the one message: the job still counts what was cut
    monkeypatch.setattr(supervisor.cli_throttle, "is_chat_idle", lambda: next(idle, True) if idle else not busy)
    real = db_copy.copy_databases

    def copy_then_a_message(*args):
        kept = real(*args)
        busy.append(True)
        return kept

    monkeypatch.setattr(supervisor.db_copy, "copy_databases", copy_then_a_message)

    assert _job(persona, 50.0, should_stop=lambda: message == "a stop").run() is outcome
    assert (_bak(persona, "memories.db").read_bytes() != old["memories.db"]) is published


class _BuiltError(Exception):
    pass


def test_the_supervisor_schedules_the_copy_hourly(persona, monkeypatch):
    seen: dict = {}

    def build(**kwargs):
        seen.update(kwargs)
        raise _BuiltError

    monkeypatch.setattr(supervisor, "_build_gated_jobs", build)
    with pytest.raises(_BuiltError):
        supervisor.run_folded(threading.Event(), persona_dir=persona, provider=FakeProvider(), event_bus=EventBus())
    assert seen["db_copy_interval_s"] == 3600.0


# #838 step 22 (spec 8.3; acceptance A-13, A-40): each good copy of the pair clears the two change logs.

# A process whose change log cannot be used (no folder can be made for it), so it counts and does not record. It writes one row
# for each line it is sent and answers when the row is committed.
_UNRECORDED_PROCESS = """
import sys
from brain.utils import sqlite_open

def refuse(folder):
    raise PermissionError(13, "not writable", str(folder))

sqlite_open.make_dirs = refuse
profile = sqlite_open.OpenProfile(5.0, record_changes=True)
conn = sqlite_open.open_store_connection(sys.argv[1], caller="test", integrity_check=False, profile=profile)
for line in sys.stdin:
    conn.execute("INSERT INTO t VALUES (?)", (line.strip(),))
    conn.commit()
    print("done", flush=True)
"""


def _recording(path: Path) -> sqlite3.Connection:
    profile = sqlite_open.OpenProfile(5.0, record_changes=True)
    return sqlite_open.open_store_connection(path, caller="test", integrity_check=False, profile=profile)


def _insert(conn: sqlite3.Connection, value: str) -> None:
    conn.execute("INSERT INTO t VALUES (?)", (value,))
    conn.commit()


def _log_file(persona: Path, stem: str) -> Path:
    return persona / dev_constants.CHANGE_LOG_DIRNAME / f"{stem}_changes.db"


def _log_query(persona: Path, stem: str, sql: str) -> list:
    with closing(sqlite3.connect(_log_file(persona, stem))) as conn:
        return [row[0] for row in conn.execute(sql)]


def _logged(persona: Path, stem: str) -> list[int]:
    return _log_query(persona, stem, f"SELECT seq FROM {stem}_changes ORDER BY seq")


def _highest(persona: Path, stem: str) -> list[int]:
    return _log_query(persona, stem, f"SELECT seq FROM sqlite_sequence WHERE name = '{stem}_changes'")


def _recorded_pair(persona: Path) -> None:
    """Three logged changes of memories.db and five of hebbian.db."""
    for stem, changes in (("memories", 3), ("hebbian", 5)):
        _make(persona / f"{stem}.db", "never logged")
        with closing(_recording(persona / f"{stem}.db")) as conn:
            for n in range(changes):
                _insert(conn, f"logged {n}")


def test_a_good_copy_clears_each_log_up_to_the_counter_that_copy_holds(persona, monkeypatch):
    _recorded_pair(persona)
    real = db_copy.write_json
    writes: list[dict] = []

    def write_then_change(path, data):
        real(path, data)
        writes.append(data)
        if len(writes) == 2:  # the record is written, the logs are not yet cleared
            with closing(_recording(persona / "memories.db")) as conn:
                _insert(conn, "after the copy")

    monkeypatch.setattr(db_copy, "write_json", write_then_change)

    assert db_copy.copy_databases(persona) is True

    assert sqlite_open.stored_counter(persona / "memories.db") == 4
    assert (_logged(persona, "memories"), _logged(persona, "hebbian")) == ([4], [])
    assert (_highest(persona, "memories"), _highest(persona, "hebbian")) == ([4], [5])
    for stem in ("memories", "hebbian"):
        _recording(persona / f"{stem}.db").close()  # the compare at open
    assert _rows(persona) == []


@pytest.mark.parametrize("how", ["check", "publish", "record", "commit between", "lone member"])
def test_nothing_is_cleared_unless_the_whole_pair_is_published(persona, monkeypatch, how):
    _recorded_pair(persona)
    stems = ["memories", "hebbian"]
    if how == "check":

        def check(path, **options):
            raise BrainIntegrityError(str(path), "row 1 missing from index")

        monkeypatch.setattr(db_copy, "check_database_file", check)
    elif how == "publish":
        real_replace = db_copy.replace_file

        def replace(src, dst):
            if Path(dst).name == "hebbian.db.bak1":
                raise PermissionError("held open")
            real_replace(src, dst)

        monkeypatch.setattr(db_copy, "replace_file", replace)
    elif how == "record":
        real_write = db_copy.write_json

        def write(path, data):
            if data:
                raise PermissionError("held open")
            real_write(path, data)

        monkeypatch.setattr(db_copy, "write_json", write)
    elif how == "commit between":
        real_copy = db_copy.copy_database

        def copy_then_commit(source, dest, stop):
            real_copy(source, dest, stop)
            if Path(dest).name == "memories.db.bak1.tmp":
                _commit(persona / "memories.db", "during the copy")

        monkeypatch.setattr(db_copy, "copy_database", copy_then_commit)
    else:
        (persona / "hebbian.db").unlink()
        stems = ["memories"]

    db_copy.copy_databases(persona)

    assert _logged(persona, "memories") == [1, 2, 3]
    if "hebbian" in stems:
        assert _logged(persona, "hebbian") == [1, 2, 3, 4, 5]


def test_a_message_during_the_clearing_ends_it_and_does_not_pause_the_job(persona, monkeypatch):
    _recorded_pair(persona)
    busy: list[bool] = []
    monkeypatch.setattr(supervisor.cli_throttle, "is_chat_idle", lambda: not busy)
    real = db_copy.clear_change_log

    def a_message_then_clear(db, up_to, stop):
        busy.append(True)
        real(db, up_to, stop)

    monkeypatch.setattr(db_copy, "clear_change_log", a_message_then_clear)

    assert _job(persona, 50.0).run() is JobOutcome.COMPLETED

    assert _logged(persona, "memories") == [2, 3]  # one slice of each, the first of one row
    assert _logged(persona, "hebbian") == [2, 3, 4, 5]


@pytest.mark.usefixtures("no_index_check")
@pytest.mark.parametrize("fault",["held by a writer", "read only", "not a database", "error text not utf-8"])
def test_a_log_that_cannot_be_cleared_is_reported_once_and_the_copy_stands(persona, monkeypatch, writers, fault):
    _recorded_pair(persona)
    log = _log_file(persona, "memories")
    if fault == "held by a writer":
        monkeypatch.setattr(dev_constants, "SQLITE_STORE_BUSY_TIMEOUT_S", 0.05)
        holder = sqlite3.connect(log, isolation_level=None)
        writers.append(holder)
        holder.execute("BEGIN IMMEDIATE")
    elif fault == "read only":
        log.chmod(0o444)
    elif fault == "error text not utf-8":
        bad_error_text(log)
    else:
        log.write_bytes(b"not a database " * 400)

    assert db_copy.copy_databases(persona) is True
    assert db_copy.copy_databases(persona) is True
    log.chmod(0o644)

    assert _record(persona)["memories.db"]["counter"] == 3
    assert _values(_bak(persona, "memories.db"))[-1] == "logged 2"
    assert _logged(persona, "hebbian") == []
    (row,) = _rows(persona)
    assert (row["kind"], row["file"]) == ("io_fault", "change_log/memories_changes.db")
    assert "could not be cleared" in row["detail"]


def test_a_recording_and_an_unrecorded_process_keep_their_break_through_a_copy_and_a_clearing(persona):
    _recorded_pair(persona)
    db = persona / "memories.db"
    command = [sys.executable, "-c", _UNRECORDED_PROCESS, str(db)]
    with (
        closing(_recording(db)) as recording,
        subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as other,
    ):

        def unrecorded(value: str) -> None:
            other.stdin.write(value + "\n")
            other.stdin.flush()
            assert other.stdout.readline() == "done\n"

        _insert(recording, "4")
        unrecorded("6")
        _insert(recording, "7")
        assert db_copy.copy_databases(persona) is True
        assert _logged(persona, "memories") == []
        _insert(recording, "8")
        unrecorded("10")
        _insert(recording, "11")
        other.stdin.close()
        assert other.wait(timeout=60) == 0

    assert _record(persona)["memories.db"]["counter"] == 7
    assert _logged(persona, "memories") == [8, 11]  # the change without a row is still a break
    _recording(db).close()  # the compare at open: a cleared log is not read as behind the database, or ahead of it
    (row,) = _rows(persona)  # only the report of the process that could not record
    assert (row["kind"], row["file"]) == ("io_fault", "change_log/memories_changes.db")
    assert "not writable" in row["detail"]


def test_every_run_mends_the_memories_index_before_it_copies_it(persona):
    path = persona / "memories.db"
    with closing(MemoryStore(path)) as store:
        store.create(Memory.create_new(content="apple", memory_type="event", domain="d"))

    for _ in range(2):
        with closing(sqlite3.connect(path, isolation_level=None)) as conn:
            conn.execute("DROP TABLE memories_fts_idx")

        db_copy.copy_databases(persona)

        with closing(sqlite3.connect(_bak(persona, "memories.db"))) as conn:
            assert conn.execute("SELECT COUNT(*) FROM memories_fts WHERE memories_fts MATCH 'apple'").fetchone() == (1,)
        _bak(persona, "memories.db").unlink()


@pytest.mark.usefixtures("no_index_check")
@pytest.mark.parametrize("prepared", [None, b""], ids=["no log file", "a log never prepared"])
def test_a_database_with_no_log_rows_has_nothing_to_clear(persona, prepared):
    for name in ("memories.db", "hebbian.db"):
        _make(persona / name, "never recorded")
    log = _log_file(persona, "memories")
    if prepared is not None:
        log.parent.mkdir()
        log.write_bytes(prepared)

    assert db_copy.copy_databases(persona) is True

    assert _rows(persona) == []
    assert (log.read_bytes() if log.exists() else None) == prepared
    assert log.parent.exists() is (prepared is not None)
