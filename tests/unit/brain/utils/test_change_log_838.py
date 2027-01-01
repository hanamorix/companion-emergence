"""#838 steps 21 and 24b (spec 8.4, 8.6; build answers B15Q, B15LOG; acceptance A-40, A-41): the change log of a database, its
counter and the compare at open.

Synthetic databases only. The reader of the log here is the smallest one the tests need; the replay has its own file
(``tests/unit/brain/bridge/test_replay_838.py``).
"""

from __future__ import annotations

import errno
import json
import os
import shutil
import sqlite3
import subprocess
import sys
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from brain import cli, dev_constants
from brain.bridge import persisted_cadence, stop_watch
from brain.health import damage_note
from brain.health.anomaly import BrainIntegrityError
from brain.health.json_io import DryRunReads
from brain.health.walker import walk_persona
from brain.memory import db_health
from brain.memory.hebbian import HebbianMatrix
from brain.memory.store import Memory, MemoryStore
from brain.utils import sqlite_open
from brain.utils.sqlite_open import (
    OpenProfile,
    copy_database,
    open_copy_source,
    open_store_connection,
    stored_counter,
)
from tests.dry_run_support import bad_error_text

RECORDED = OpenProfile(5.0, record_changes=True)


def _open(path: Path, setup=None, profile: OpenProfile = RECORDED) -> sqlite3.Connection:
    return open_store_connection(path, caller="test", integrity_check=False, profile=profile, setup=setup)


def _run(path: Path, *statements: str) -> None:
    """Statements through one recording open, each committed."""
    with closing(_open(path)) as conn:
        for statement in statements:
            conn.execute(statement)
            conn.commit()


def _raw(path: Path, *statements: str) -> list[tuple]:
    """Statements through a plain connection (nothing is recorded); the last one's rows."""
    with closing(sqlite3.connect(path, isolation_level=None)) as conn:
        rows: list[tuple] = []
        for statement in statements:
            rows = conn.execute(statement).fetchall()
        return rows


def _log_path(db: Path) -> Path:
    return db.parent / dev_constants.CHANGE_LOG_DIRNAME / f"{db.stem}_changes.db"


def _typed(conn: sqlite3.Connection, table: str, columns: list[str], where: str = "1") -> list[tuple]:
    """Each row as (storage class, value) pairs; text comes back as its bytes, so nothing is decoded."""
    conn.text_factory = bytes
    picked = ", ".join(f'typeof("{c}"), "{c}"' for c in columns)
    rows = conn.execute(f'SELECT {picked} FROM "{table}" WHERE {where} ORDER BY rowid').fetchall()
    return [tuple((row[i].decode(), row[i + 1]) for i in range(0, len(row), 2)) for row in rows]


def _log(db: Path) -> list[dict]:
    log = f"{db.stem}_changes"
    with closing(sqlite3.connect(_log_path(db))) as conn:
        layouts = {
            row[0]: (row[1], json.loads(row[2]), json.loads(row[3]))
            for row in conn.execute(f"SELECT id, tbl, keys, cols FROM {db.stem}_layouts")
        }
        entries = []
        for seq, op, layout, at in conn.execute(f"SELECT seq, op, layout, at FROM {log} ORDER BY seq").fetchall():
            table, keys, columns = layouts[layout]
            key = _typed(conn, log, [f"k{i}" for i in range(len(keys))], f"seq = {seq}")[0]
            new = None
            if op != "delete":
                new = dict(zip(columns, _typed(conn, log, [f"v{i}" for i in range(len(columns))], f"seq = {seq}")[0], strict=True))
            conn.text_factory = str
            entries.append({"seq": seq, "op": op, "table": table, "key": dict(zip(keys, key, strict=True)), "row": new, "at": at})
    return entries


def _counter(db: Path) -> int:
    return _raw(db, "SELECT seq FROM change_counter")[0][0]


def _rows(persona: Path) -> list[tuple[str, str]]:
    """(kind, file) of every anomaly row."""
    log = persona / dev_constants.HEARTBEAT_LOG_NAME
    if not log.exists():
        return []
    return [(a["kind"], a["file"]) for line in log.read_text(encoding="utf-8").splitlines() for a in json.loads(line)["anomalies"]]


def test_the_open_sets_the_log_to_be_written_through(tmp_path, monkeypatch):
    """By the statement: this SQLite is already built to write through, so the setting's value alone would show nothing."""
    statements: list[str] = []
    connect = sqlite3.connect

    def traced(*args, **kwargs):
        conn = connect(*args, **kwargs)
        conn.execute("PRAGMA synchronous = NORMAL")  # the database's own, as on an SQLite built lower
        conn.set_trace_callback(statements.append)
        return conn

    monkeypatch.setattr(sqlite_open.sqlite3, "connect", traced)
    with closing(_open(tmp_path / "data.db")) as conn:
        assert conn.execute("PRAGMA chg_log.synchronous").fetchone()[0] == 2
        assert conn.execute("PRAGMA main.synchronous").fetchone()[0] == 2
    assert "PRAGMA chg_log.synchronous = FULL" in statements


def test_every_row_change_of_every_ordinary_table_is_one_log_row_and_moves_the_counter(tmp_path):
    db = tmp_path / "data.db"
    _raw(
        db,
        "CREATE TABLE named (id TEXT PRIMARY KEY, n INTEGER)",
        "CREATE TABLE pairs (a TEXT, b TEXT, w REAL, PRIMARY KEY (a, b))",
        "CREATE TABLE bare (x TEXT)",
        "CREATE VIRTUAL TABLE words USING fts5(content)",
    )
    _run(
        db,
        "INSERT INTO named VALUES ('one', 1)",
        "UPDATE named SET id = 'two', n = 2 WHERE id = 'one'",
        "INSERT OR REPLACE INTO named VALUES ('two', 3)",
        "INSERT INTO pairs VALUES ('p', 'q', 0.5)",
        "DELETE FROM pairs",
        "INSERT INTO bare VALUES ('r')",
        "UPDATE bare SET x = 's'",
        "INSERT INTO words VALUES ('not recorded')",
    )
    entries = _log(db)
    assert [(e["op"], e["table"], [v for _, v in e["key"].values()]) for e in entries] == [
        ("insert", "named", [b"one"]),
        ("update", "named", [b"one"]),  # the old key, so that a changed key replays
        ("delete", "named", [b"two"]),  # INSERT OR REPLACE is a delete and an insert
        ("insert", "named", [b"two"]),
        ("insert", "pairs", [b"p", b"q"]),
        ("delete", "pairs", [b"p", b"q"]),
        ("insert", "bare", [1]),  # no primary key: rowid
        ("update", "bare", [1]),
    ]
    assert entries[1]["row"] == {"id": ("text", b"two"), "n": ("integer", 2)}
    assert [e["at"] is not None for e in entries] == [e["op"] == "delete" for e in entries]
    assert [e["seq"] for e in entries] == list(range(1, 9))
    assert _counter(db) == 8


@pytest.mark.parametrize(
    ("column", "value"),
    [
        ("real_col", "0.1 + 0.2"),
        ("real_col", "4.9e-324"),
        ("real_col", "1.7976931348623157e308"),
        ("real_col", "3.0"),
        ("real_col", "9e999"),
        ("int_col", "9007199254740993"),
        ("text_col", "CAST(x'610062' AS TEXT)"),
        ("text_col", "CAST(x'fffe' AS TEXT)"),
        ("blob_col", "x''"),
        ("blob_col", "NULL"),
        ("text_col", "x'00ff'"),
        ("int_col", "'not a number'"),
        ("untyped", "42"),
    ],
    ids=[
        "sum", "tiny", "huge", "whole", "infinity", "big-int", "nul-text", "not-utf8", "empty-blob", "null", "blob-in-text",
        "text-in-int", "untyped",
    ],
)
def test_the_log_gives_back_the_storage_class_and_value_the_database_holds(tmp_path, column, value):
    db = tmp_path / "data.db"
    columns = ["id", "real_col", "int_col", "text_col", "blob_col", "untyped"]
    _raw(db, "CREATE TABLE t (id TEXT PRIMARY KEY, real_col REAL, int_col INTEGER, text_col TEXT, blob_col BLOB, untyped)")
    _run(db, f"INSERT INTO t (id, {column}) VALUES ('a', {value})", f"UPDATE t SET {column} = {value}")
    with closing(sqlite3.connect(db)) as conn:
        held = dict(zip(columns, _typed(conn, "t", columns)[0], strict=True))
    assert [entry["row"] for entry in _log(db)] == [held, held]


def test_a_blob_key_two_blob_columns_and_a_column_added_later_are_logged(tmp_path):
    db = tmp_path / "data.db"
    _raw(db, "CREATE TABLE t (k BLOB PRIMARY KEY, a BLOB, b BLOB)")
    _run(db, "INSERT INTO t VALUES (x'01', x'02', x'03')")
    _raw(db, "ALTER TABLE t ADD COLUMN later REAL")
    _run(db, "UPDATE t SET later = 0.1")
    first, second = _log(db)
    assert first["row"] == {"k": ("blob", b"\x01"), "a": ("blob", b"\x02"), "b": ("blob", b"\x03")}
    assert second["key"] == {"k": ("blob", b"\x01")}
    assert second["row"]["later"] == ("real", 0.1)


def test_both_stores_and_the_fts_health_connection_record_their_writes(tmp_path):
    with closing(MemoryStore(tmp_path / "memories.db")) as store:
        memory_id = store.create(Memory.create_new("a note", "fact", "self"))
    with closing(HebbianMatrix(tmp_path / "hebbian.db")) as matrix:
        matrix.strengthen("a", "b")
    with closing(MemoryStore.connect_for_fts_health(tmp_path / "memories.db")) as conn:
        conn.execute("UPDATE memories SET content = 'changed'")
        conn.commit()
    memories = [(e["op"], e["table"], e["key"]["id"][1]) for e in _log(tmp_path / "memories.db") if e["table"] == "memories"]
    assert memories[0] == ("insert", "memories", memory_id.encode())
    assert memories[-1] == ("update", "memories", memory_id.encode())
    assert [e["table"] for e in _log(tmp_path / "hebbian.db")] == ["hebbian_edges"]
    assert _rows(tmp_path) == []


def _without_the_peak_column(persona: Path) -> Path:
    """A memories database of the layout before the peak column, with one memory whose feelings hold a 7.0."""
    db = persona / "memories.db"
    with closing(MemoryStore(db)) as store:
        store.create(Memory.create_new("a note", "fact", "self"))
    _raw(db, """UPDATE memories SET emotions_json = '{"joy": 7.0}'""", "ALTER TABLE memories DROP COLUMN peak_emotion_intensity")
    _run(db)  # the log knows this layout, so the open has nothing to write to it before the column is added
    return db


def _peaks(db: Path) -> list[tuple]:
    return _raw(db, "SELECT peak_emotion_intensity FROM memories")


@pytest.mark.parametrize("held_log", [False, True], ids=["free", "held-log"])
def test_the_peak_column_is_added_and_filled_with_no_log_row_and_no_count(tmp_path, monkeypatch, held_log):
    monkeypatch.setattr(dev_constants, "MEMORIES_DB_BUSY_TIMEOUT_S", 0.05)
    db = _without_the_peak_column(tmp_path)
    before, logged = _counter(db), len(_log(db))
    holder = sqlite3.connect(_log_path(db), isolation_level=None)
    with closing(holder):
        if held_log:
            holder.execute("BEGIN IMMEDIATE")
        with closing(MemoryStore(db)) as store:
            assert _peaks(db) == [(7.0,)]
            assert _counter(db) == before
            if held_log:
                holder.execute("ROLLBACK")
            store.create(Memory.create_new("a second note", "fact", "self"))  # the triggers are back
    assert _counter(db) > before
    if not held_log:
        assert len(_log(db)) - logged == _counter(db) - before
        assert "update" not in {entry["op"] for entry in _log(db)[logged:]}


def test_a_held_database_adds_no_peak_column_and_the_next_open_does_both(tmp_path, monkeypatch):
    monkeypatch.setattr(dev_constants, "MEMORIES_DB_BUSY_TIMEOUT_S", 0.05)
    db = _without_the_peak_column(tmp_path)
    with closing(sqlite3.connect(db, isolation_level=None)) as holder:
        holder.execute("BEGIN IMMEDIATE")
        with pytest.raises(sqlite3.OperationalError, match="locked"):
            MemoryStore(db)
    assert "peak_emotion_intensity" not in {row[1] for row in _raw(db, "PRAGMA table_info(memories)")}
    MemoryStore(db).close()
    assert _peaks(db) == [(7.0,)]


@pytest.mark.parametrize(
    "change",
    [
        "emotions_json = '[1]'",
        "emotions_json = 'not json'",
        "emotions_json = CAST(x'fffe' AS TEXT)",
        """emotions_json = '{"joy": NaN}'""",
        "id = CAST(x'fffe' AS TEXT), emotions_json = '{}'",
    ],
    ids=["not-a-mapping", "not-json", "not-utf8", "nan", "id-not-utf8"],
)
def test_a_row_whose_own_data_cannot_be_read_does_not_fail_the_open(tmp_path, change):
    db = _without_the_peak_column(tmp_path)
    _raw(db, f"UPDATE memories SET {change}")
    MemoryStore(db).close()
    assert _peaks(db) == [(0.0,)]


def test_a_log_row_that_cannot_be_written_aborts_the_data_write(tmp_path):
    db = tmp_path / "data.db"
    _raw(db, "CREATE TABLE t (id INTEGER PRIMARY KEY)")
    _run(db, "INSERT INTO t VALUES (1)")
    _raw(_log_path(db), "CREATE TRIGGER refuse BEFORE INSERT ON data_changes BEGIN SELECT RAISE(ABORT, 'no room'); END")
    with pytest.raises(sqlite3.IntegrityError, match="no room"):
        _run(db, "INSERT INTO t VALUES (2)")
    assert _raw(db, "SELECT id FROM t") == [(1,)]


def test_an_open_with_nothing_to_create_does_not_wait_for_a_writer(tmp_path):
    db = tmp_path / "data.db"
    _raw(db, "CREATE TABLE t (id INTEGER PRIMARY KEY)")
    _run(db, "INSERT INTO t VALUES (1)")
    with closing(sqlite3.connect(db, isolation_level=None)) as holder:
        holder.execute("BEGIN IMMEDIATE")
        _open(db, profile=OpenProfile(0.05, record_changes=True)).close()  # "database is locked" if it needed to write


def _three_changes(persona: Path) -> Path:
    db = persona / "memories.db"
    _raw(db, "CREATE TABLE t (id INTEGER PRIMARY KEY)")
    _run(db, "INSERT INTO t VALUES (1)", "INSERT INTO t VALUES (2)", "INSERT INTO t VALUES (3)")
    return db


def _write_record(persona: Path, memories: dict, hebbian: dict) -> None:
    record = {"memories.db": memories, "hebbian.db": hebbian}
    (persona / dev_constants.DB_PAIR_RECORD_FILENAME).write_text(json.dumps(record), encoding="utf-8")


LOG_ROW = ("io_fault", "change_log/memories_changes.db")
DAMAGE_ROW = ("sqlite_integrity_fail", "memories.db")


def _copy_due(persona: Path) -> bool:
    """True when the hourly copy job's cadence says now."""
    state = persisted_cadence.load_cadence(persona, dev_constants.DB_COPY_CADENCE_FILE)
    return state.next_at is not None and state.next_at <= datetime.now(UTC)


@pytest.mark.parametrize(
    ("counter", "log", "record", "expected"),
    [
        (3, "whole", None, "nothing"),
        (2, "whole", None, "damage"),  # the log is ahead
        (4, "whole", None, "nothing"),  # ahead by one: a crash between the two commits
        (5, "whole", None, "copy"),
        (3, "cleared", None, "nothing"),  # the high-water outlives the clearing
        (3, "missing", None, "copy"),
        (3, "whole", ({"counter": 3}, {"counter": 0}), "nothing"),
        (3, "whole", ({"counter": 4}, {"counter": 0}), "damage"),  # behind the newest copy
        (3, "whole", ({"counter": 4}, {"size": 1}), "nothing"),  # a record without both counters is no pair
        (6, "whole", ({"counter": 5}, {"counter": 0}), "nothing"),  # a break the newest copy covers is none
        (7, "whole", ({"counter": 5}, {"counter": 0}), "copy"),
    ],
    ids=[
        "equal", "log-ahead", "ahead-by-1", "ahead-by-2", "cleared", "missing", "copy-equal", "behind-copy", "no-counter",
        "copy-covers", "past-the-copy",
    ],
)
def test_the_open_acts_by_direction(tmp_path, counter, log, record, expected):
    db = _three_changes(tmp_path)
    _raw(db, f"UPDATE change_counter SET seq = {counter}")
    if log == "cleared":
        _raw(_log_path(db), "DELETE FROM memories_changes")
    elif log == "missing":
        for path in _log_path(db).parent.iterdir():
            path.unlink()
    if record is not None:
        _write_record(tmp_path, *record)
    for _ in range(2):  # one row per finding, however often the database is opened
        if expected == "damage":
            with pytest.raises(BrainIntegrityError):
                _open(db)
        else:
            _open(db).close()
    rows = {"nothing": set(), "copy": {LOG_ROW}, "damage": {DAMAGE_ROW, ("sqlite_integrity_fail", "hebbian.db")}}[expected]
    assert set(_rows(tmp_path)) == rows and (expected == "damage" or len(_rows(tmp_path)) == len(rows))
    assert _counter(db) == counter, "nothing is written to the database"
    assert damage_note.noted_databases(tmp_path) == (["memories.db", "hebbian.db"] if expected == "damage" else [])
    assert _copy_due(tmp_path) == (expected == "copy")


@pytest.mark.parametrize("held", [False, True], ids=["free", "held-by-a-writer"])
def test_a_database_behind_its_log_is_handed_over_with_nothing_written_to_it(tmp_path, held):
    """A-40: no raise and no counting triggers, also while another writer holds it; the log rows are still there."""
    db = _three_changes(tmp_path)
    _raw(db, "UPDATE change_counter SET seq = 1")  # as a database put back by hand
    logged, held_bytes = _log(db), db.read_bytes()
    with closing(sqlite3.connect(db, isolation_level=None)) as holder:
        if held:
            holder.execute("BEGIN IMMEDIATE")
        with pytest.raises(BrainIntegrityError, match="Changes that were recorded are missing from it"):
            _open(db, profile=OpenProfile(0.05, record_changes=True))
    assert (_log(db), db.read_bytes()) == (logged, held_bytes)
    assert damage_note.noted_databases(tmp_path) == ["memories.db", "hebbian.db"]


def test_a_dry_run_records_a_database_behind_its_log_and_writes_nothing(tmp_path, _no_real_stop):
    db = tmp_path / "memories.db"
    with closing(MemoryStore(db)) as store:
        store.create(Memory.create_new("a note", "fact", "self"))
    _raw(db, "UPDATE change_counter SET seq = 0")
    held = db.read_bytes()
    reads = DryRunReads(tmp_path)
    with pytest.raises(BrainIntegrityError):
        MemoryStore(db, dry_reads=reads)
    assert db.read_bytes() == held and damage_note.noted_databases(tmp_path) == [] and _rows(tmp_path) == []
    assert [(found.path, found.state) for found in reads.damaged] == [(db, "lost_changes")]
    reads.repair()  # the offer's yes
    assert damage_note.noted_databases(tmp_path) == ["memories.db", "hebbian.db"]


def test_a_dry_run_with_no_change_log_still_tells_a_database_behind_its_copy(tmp_path, _no_real_stop):
    db = tmp_path / "memories.db"
    with closing(MemoryStore(db)) as store:
        store.create(Memory.create_new("a note", "fact", "self"))
    _raw(db, "UPDATE change_counter SET seq = 0")
    shutil.rmtree(tmp_path / dev_constants.CHANGE_LOG_DIRNAME)
    record = {name: {"counter": 5} for name in sqlite_open.PAIR_DATABASES}
    (tmp_path / dev_constants.DB_PAIR_RECORD_FILENAME).write_text(json.dumps(record), encoding="utf-8")
    reads = DryRunReads(tmp_path)
    with pytest.raises(BrainIntegrityError):
        MemoryStore(db, dry_reads=reads)
    assert [found.state for found in reads.damaged] == ["lost_changes"]
    assert not (tmp_path / dev_constants.CHANGE_LOG_DIRNAME).exists()


def test_a_dry_run_whose_first_look_failed_still_writes_nothing(tmp_path, monkeypatch, _no_real_stop):
    """The second look, where the triggers are installed, hands a dry run's database over the same way."""
    db = tmp_path / "memories.db"
    with closing(MemoryStore(db)) as store:
        store.create(Memory.create_new("a note", "fact", "self"))
    _raw(db, "UPDATE change_counter SET seq = 0")
    held = db.read_bytes()
    monkeypatch.setattr(sqlite_open, "_compare_change_counter", lambda *args, **kwargs: None)
    reads = DryRunReads(tmp_path)
    with pytest.raises(BrainIntegrityError):
        MemoryStore(db, dry_reads=reads)
    assert db.read_bytes() == held and damage_note.noted_databases(tmp_path) == []
    assert [found.state for found in reads.damaged] == ["lost_changes"] and not _no_real_stop


@pytest.mark.parametrize(("name", "answer"), [("memories.db", "y"), ("hebbian.db", "n")])
def test_a_dry_run_command_reports_a_database_behind_its_log_and_offers_the_repair(
    tmp_path, monkeypatch, capsys, name, answer
):
    monkeypatch.setenv("KINDLED_HOME", str(tmp_path))
    persona = tmp_path / "personas" / "bob"
    persona.mkdir(parents=True)
    with closing(MemoryStore(persona / "memories.db")) as store:
        store.create(Memory.create_new("a note", "fact", "self"))
    with closing(HebbianMatrix(persona / "hebbian.db")) as links:
        links.strengthen("a", "b")
    _raw(persona / name, "UPDATE change_counter SET seq = 0")
    held = (persona / name).read_bytes()
    monkeypatch.setattr("builtins.input", lambda prompt="": answer)
    monkeypatch.setattr(stop_watch, "_interactive", lambda: True)
    monkeypatch.setattr(cli, "_engine_ready_or_refuse", lambda persona_dir, dry_run: None)  # the links open after it

    assert cli.main(["dream", "--persona", "bob", "--dry-run"]) == 1

    assert f"{name}: damaged, some saved changes are missing" in capsys.readouterr().err
    assert (persona / name).read_bytes() == held
    assert bool(damage_note.noted_databases(persona)) == (answer == "y")
    assert damage_note.noted_field(persona, "older") == (name if answer == "y" else None)


def test_a_new_pair_record_is_read_at_the_next_open(tmp_path):
    db = _three_changes(tmp_path)
    _write_record(tmp_path, {"counter": 3}, {"counter": 0})
    _open(db).close()
    assert _rows(tmp_path) == []
    _write_record(tmp_path, {"counter": 40}, {"counter": 0})
    with pytest.raises(BrainIntegrityError):
        _open(db)
    assert DAMAGE_ROW in _rows(tmp_path)


def _damaged_page(log: Path) -> None:
    """The log's last page zeroed: its header and schema read, its rows do not."""
    data = bytearray(log.read_bytes())
    size = int.from_bytes(data[16:18], "big")
    root = _raw(log, "SELECT rootpage FROM sqlite_master WHERE name = 'memories_changes'")[0][0]
    data[(root - 1) * size : root * size] = b"\xa5" * size
    log.write_bytes(data)


@pytest.mark.parametrize(
    "break_log", ["garbage", _damaged_page, bad_error_text], ids=["not-a-database", "damaged-page", "error-text-not-utf8"]
)
def test_a_damaged_log_is_moved_aside_and_a_new_one_records(tmp_path, break_log):
    db = _three_changes(tmp_path)
    (_garbage if break_log == "garbage" else break_log)(_log_path(db))
    held = _log_path(db).read_bytes()
    _run(db, "INSERT INTO t VALUES (4)")
    assert (_counter(db), [e["seq"] for e in _log(db)]) == (4, [4])
    kept = list((tmp_path / dev_constants.DAMAGED_FILES_DIRNAME).glob("*/change_log/memories_changes.db"))
    assert [path.read_bytes() for path in kept] == [held]
    assert _copy_due(tmp_path), "the new log holds fewer changes than the database"


def _garbage(log: Path) -> None:
    log.write_bytes(b"not a database " * 100)


def _folder_at_the_log(log: Path) -> None:
    log.unlink()
    log.mkdir()


def _file_at_the_folder(log: Path) -> None:
    for path in log.parent.iterdir():
        path.unlink()
    log.parent.rmdir()
    log.parent.write_bytes(b"")


def _read_only(log: Path) -> None:
    os.chmod(log, 0o444)


@pytest.mark.parametrize("break_log", [_folder_at_the_log, _file_at_the_folder, _read_only])
def test_a_log_that_cannot_be_used_leaves_the_database_open_and_counting_by_two(tmp_path, break_log):
    db = _three_changes(tmp_path)
    break_log(_log_path(db))
    _run(db, "INSERT INTO t VALUES (4)")
    _run(db, "INSERT INTO t VALUES (5)")
    assert _raw(db, "SELECT count(*) FROM t") == [(5,)]
    assert _counter(db) == 3 + 2 + 2
    assert _rows(tmp_path) == [LOG_ROW]


def test_a_log_held_by_another_process_past_the_wait_does_not_fail_the_open(tmp_path):
    db = _three_changes(tmp_path)
    _raw(_log_path(db), "PRAGMA journal_mode = DELETE")  # in WAL mode a holder stops only writers, so the open would not wait
    with closing(sqlite3.connect(_log_path(db), isolation_level=None)) as holder:
        holder.execute("BEGIN EXCLUSIVE")
        with closing(_open(db, profile=OpenProfile(0.05, record_changes=True))) as conn:
            conn.execute("INSERT INTO t VALUES (4)")  # the log is off this connection, so its lock does not stop the write
            conn.commit()
    assert _counter(db) == 5


def test_a_full_disk_at_the_log_does_not_fail_the_open(tmp_path, monkeypatch):
    db = _three_changes(tmp_path)

    def full(folder):
        raise OSError(errno.ENOSPC, "No space left on device", str(folder))

    monkeypatch.setattr(sqlite_open, "make_dirs", full)
    _run(db, "INSERT INTO t VALUES (4)")
    assert _counter(db) == 5
    assert _rows(tmp_path) == [LOG_ROW]


DATABASE_ROW = ("io_fault", "data.db")
DATA_LOG_ROW = ("io_fault", "change_log/data_changes.db")
# The held-lock tests run out a real, short busy wait: SQLite's own wait takes no injected clock.
NO_WAIT_PROFILE = OpenProfile(0.05, wal_fallback=False, journal_mode=None, record_changes=True)


def _hold(lock: str):
    """A fault: another writer holds the database with ``lock``."""

    def arrange(db: Path, monkeypatch):
        holder = sqlite3.connect(db, isolation_level=None)
        holder.execute(lock)
        return holder.close

    return arrange


def _no_counter_for(message: str):
    """A fault: the making of the counter fails with `message` (a full disk, a disk error)."""

    def arrange(db: Path, monkeypatch):
        def fail(conn):
            raise sqlite3.OperationalError(message)

        monkeypatch.setattr(sqlite_open, "_create_counter", fail)
        return monkeypatch.undo

    return arrange


def _unreadable_layout(db: Path, monkeypatch):
    def fail(conn):
        raise sqlite3.OperationalError("disk I/O error")

    monkeypatch.setattr(sqlite_open, "_recorded_tables", fail)
    return monkeypatch.undo


def _read_only_file(db: Path, monkeypatch):
    if os.name != "nt" and os.geteuid() == 0:
        pytest.skip("needs a file the process cannot write")
    os.chmod(db, 0o444)

    def writable():
        for path in (db, Path(f"{db}-wal"), Path(f"{db}-shm")):  # a WAL file made meanwhile took the database's mode
            if path.exists():
                os.chmod(path, 0o644)

    return writable


def _unwritable_folder(db: Path, monkeypatch):
    if sys.platform == "win32" or os.geteuid() == 0:
        pytest.skip("needs a folder the process cannot write")
    os.chmod(db.parent, 0o555)
    return lambda: os.chmod(db.parent, 0o755)


@pytest.mark.parametrize(
    ("journal", "arrange", "failure", "rows"),
    [
        ("WAL", _hold("BEGIN IMMEDIATE"), "locked", []),
        ("DELETE", _hold("BEGIN IMMEDIATE"), "locked", []),
        ("DELETE", _hold("BEGIN EXCLUSIVE"), "locked", []),
        ("DELETE", _unwritable_folder, "readonly|unable to open", []),  # the alarm log is in that folder
        ("WAL", _read_only_file, "readonly", [DATABASE_ROW]),
        ("WAL", _no_counter_for("database or disk is full"), "disk is full", [DATABASE_ROW]),
        ("WAL", _no_counter_for("disk I/O error"), "I/O error", [DATABASE_ROW]),
        ("WAL", _unreadable_layout, "I/O error", [DATABASE_ROW]),
    ],
    ids=["held", "held-rollback-journal", "unreadable-hold", "unwritable-folder", "read-only", "full-disk", "disk-error",
         "layout"],
)
def test_an_open_that_cannot_make_the_counter_fails_and_the_next_one_succeeds(
    tmp_path, monkeypatch, journal, arrange, failure, rows
):
    db = tmp_path / "data.db"
    _raw(db, f"PRAGMA journal_mode = {journal}", "CREATE TABLE t (id INTEGER PRIMARY KEY)")
    _log_path(db).parent.mkdir()
    release = arrange(db, monkeypatch)
    try:
        with pytest.raises(sqlite3.DatabaseError, match=failure):
            _open(db, profile=NO_WAIT_PROFILE)
        assert _rows(tmp_path) == rows  # the database, never the log
    finally:
        release()
    _run(db, "INSERT INTO t VALUES (1)")
    assert (_counter(db), [e["seq"] for e in _log(db)]) == (1, [1])


_STORES = {"memories.db": MemoryStore, "hebbian.db": HebbianMatrix}


def _without_counter(persona: Path, name: str) -> Path:
    """A store's database as an earlier version left it, at this process's first open of it."""
    db = persona / name
    _STORES[name](db).close()
    _raw(db, "DROP TABLE change_counter")
    for path in _log_path(db).parent.iterdir():
        path.unlink()
    sqlite_open._checked.clear()
    db_health._reset_for_tests()
    return db


@pytest.mark.parametrize(
    ("arrange", "failure", "rows", "finding"),
    [
        (_hold("BEGIN IMMEDIATE"), "locked", 0, []),
        (_read_only_file, "readonly", 1, ["io_fault"]),
        (_no_counter_for("database or disk is full"), "disk is full", 1, ["io_fault"]),
        (_no_counter_for("disk I/O error"), "I/O error", 1, ["io_fault"]),
    ],
    ids=["held", "read-only", "full-disk", "disk-error"],
)
@pytest.mark.parametrize("name", list(_STORES), ids=["memories", "links"])
@pytest.mark.large_grid(reason="#838 step 21e asks for both stores held, full, with a disk error and read-only", ids=8)
def test_a_store_that_cannot_take_its_counter_does_not_open_and_the_health_check_says_why(
    requires_symlinks, tmp_path, monkeypatch, name, arrange, failure, rows, finding
):
    for constant in ("MEMORIES_DB_BUSY_TIMEOUT_S", "SQLITE_STORE_BUSY_TIMEOUT_S"):
        monkeypatch.setattr(dev_constants, constant, 0.05)
    (tmp_path / "bob").mkdir()
    persona = tmp_path / "linked"
    os.symlink(tmp_path / "bob", persona, target_is_directory=True)
    db = _without_counter(persona, name)
    release = arrange(db, monkeypatch)
    try:
        with pytest.raises(sqlite3.OperationalError, match=failure):
            _STORES[name](db)
        assert [row for row in _rows(persona) if row[1] == name] == [("io_fault", name)] * rows
        assert [a.kind for a in walk_persona(persona) if a.file == name] == finding
        assert [row for row in _rows(persona) if row[1] == name] == [("io_fault", name)] * rows  # once
    finally:
        release()
    _STORES[name](db).close()
    assert _counter(db) == 0


def _count_busy_waits(monkeypatch) -> list[str]:
    """The statements of the connections made from now on that ran out a busy wait, one item a wait. A lock met with no wait
    set (a look that only asks) is not one. Counted, not timed: a slow machine stretches a wait."""
    waits: list[str] = []
    connect = sqlite3.connect

    def counted(run, conn, sql, *args):
        try:
            return run(sql, *args)
        except sqlite3.OperationalError as exc:
            if sqlite_open.is_lock_error(exc) and sqlite3.Connection.execute(conn, "PRAGMA busy_timeout").fetchone()[0]:
                waits.append(sql)
            raise

    class Counted(sqlite3.Connection):
        def execute(self, sql, *args):
            return counted(super().execute, self, sql, *args)

        def executemany(self, sql, *args):
            return counted(super().executemany, self, sql, *args)

        def executescript(self, sql):
            return counted(super().executescript, self, sql)

        def commit(self):
            run = super().commit
            return counted(lambda _sql: run(), self, "COMMIT")

    def counting(*a, **k):
        # on top of the class the open asked for, if it asked for one
        k["factory"] = type("Counted", (Counted, k.get("factory", sqlite3.Connection)), {})
        return connect(*a, **k)

    monkeypatch.setattr(sqlite3, "connect", counting)
    return waits


def test_a_held_memories_database_is_waited_for_once_at_its_first_open(tmp_path, monkeypatch):
    monkeypatch.setattr(dev_constants, "MEMORIES_DB_BUSY_TIMEOUT_S", 0.05)
    db = _without_counter(tmp_path, "memories.db")
    with closing(sqlite3.connect(db, isolation_level=None)) as holder:
        holder.execute("BEGIN IMMEDIATE")
        waits = _count_busy_waits(monkeypatch)
        with pytest.raises(sqlite3.OperationalError, match="locked"):
            MemoryStore(db)
    assert waits == ["BEGIN IMMEDIATE"]


def test_triggers_already_in_place_stay_when_the_second_look_meets_a_fault(tmp_path, monkeypatch):
    db = tmp_path / "data.db"
    _raw(db, "CREATE TABLE t (id INTEGER PRIMARY KEY)")

    def change_the_layout_and_break_the_look(conn):
        conn.execute("CREATE TABLE added (x)")
        _unreadable_layout(db, monkeypatch)

    with closing(_open(db, setup=change_the_layout_and_break_the_look)) as conn:
        conn.execute("INSERT INTO t VALUES (1)")
        conn.commit()
    assert [e["seq"] for e in _log(db)] == [1]
    assert _rows(tmp_path) == [DATABASE_ROW]


@pytest.mark.parametrize("journal", ["WAL", "DELETE"])
def test_a_held_log_does_not_stop_the_making_of_the_counter(tmp_path, journal):
    db = tmp_path / "data.db"
    _raw(db, "PRAGMA journal_mode = WAL", "CREATE TABLE t (id INTEGER PRIMARY KEY)")
    _run(db)  # the log gets its tables, so that nothing but the look at its lock meets the holder
    _raw(db, "DROP TABLE change_counter")
    _raw(_log_path(db), f"PRAGMA journal_mode = {journal}")
    with closing(sqlite3.connect(_log_path(db), isolation_level=None)) as log_holder:
        log_holder.execute("BEGIN EXCLUSIVE")
        with closing(_open(db, profile=NO_WAIT_PROFILE)) as conn:
            _insert(conn)
            conn.commit()
    assert _counter(db) == 2  # counted, not recorded
    assert _rows(tmp_path) == [DATA_LOG_ROW]


def test_a_connection_that_records_fails_while_the_log_is_held(tmp_path):
    db = _three_changes(tmp_path)
    with closing(_open(db, profile=NO_WAIT_PROFILE)) as conn, closing(sqlite3.connect(_log_path(db), isolation_level=None)) as holder:
        holder.execute("BEGIN IMMEDIATE")
        with pytest.raises(sqlite3.OperationalError, match="locked"):
            conn.execute("INSERT INTO t VALUES (4)")
        conn.rollback()
    assert _counter(db) == 3


def _log_that_needs_preparing(persona: Path) -> Path:
    """A database with its counter whose log file is gone, so the next open has to write the log's tables."""
    db = persona / "data.db"
    _raw(db, "PRAGMA journal_mode = WAL", "CREATE TABLE t (id INTEGER PRIMARY KEY)")
    _run(db, "INSERT INTO t VALUES (1)")
    for path in _log_path(db).parent.iterdir():
        path.unlink()
    return db


def test_a_held_database_whose_log_needs_preparing_is_not_reported_as_an_unusable_log(tmp_path):
    db = _log_that_needs_preparing(tmp_path)
    with closing(sqlite3.connect(db, isolation_level=None)) as holder:
        holder.execute("BEGIN IMMEDIATE")
        _open(db, profile=NO_WAIT_PROFILE).close()
    assert _rows(tmp_path) == []


def test_a_held_log_that_needs_preparing_is_waited_for_once(tmp_path, monkeypatch):
    db = _log_that_needs_preparing(tmp_path)
    _raw(_log_path(db), "PRAGMA journal_mode = WAL", "CREATE TABLE other (x)")
    with closing(sqlite3.connect(_log_path(db), isolation_level=None)) as holder:
        holder.execute("BEGIN IMMEDIATE")
        waits = _count_busy_waits(monkeypatch)
        _open(db, profile=OpenProfile(0.05, record_changes=True)).close()
    assert waits == ["BEGIN IMMEDIATE"]
    assert _rows(tmp_path) == [DATA_LOG_ROW]


@pytest.mark.parametrize(
    ("holds", "lowest_left"),
    [
        ((1.0, 1.0, 1.0), [2, 4, 8]),  # a slow disk, every commit alike: the slices go on doubling
        ((0.0, 1.0, 1.0), [2, 4, 5]),  # the hold grows with the rows: back to one row a slice
        ((0.0, 1.0, 1.0, 1.0, 1.0), [2, 4, 5, 7, 11]),  # the disk turns slow: one row is measured again, then they grow
    ],
    ids=["commit-cost-alone", "cost-with-rows", "disk-turns-slow"],
)
def test_a_clearing_sizes_its_slices_by_the_time_held_and_lets_writers_in_between(tmp_path, monkeypatch, holds, lowest_left):
    db = tmp_path / "data.db"
    _raw(db, "CREATE TABLE t (id INTEGER PRIMARY KEY)")
    _run(db, *(f"INSERT INTO t VALUES ({i})" for i in range(12)))
    ticks = iter([tick for held in holds for tick in (0.0, held)])  # the clock at each slice's start and end
    pauses = []

    def pause(seconds):
        with closing(sqlite3.connect(_log_path(db), timeout=0, isolation_level=None)) as writer:
            writer.execute("BEGIN IMMEDIATE")  # raises "database is locked" if the clearing still held the lock
        pauses.append(_log(db)[0]["seq"])
        if len(pauses) == len(holds):
            raise OSError("cut short")

    monkeypatch.setattr(sqlite_open, "time", SimpleNamespace(monotonic=lambda: next(ticks), sleep=pause))
    sqlite_open.clear_change_log(db, 11)
    assert pauses == lowest_left
    assert _rows(tmp_path) == [DATA_LOG_ROW]
    monkeypatch.undo()
    sqlite_open.clear_change_log(db, 11)  # the next one finishes what was cut short
    assert [e["seq"] for e in _log(db)] == [12]


def test_an_emptied_log_gives_its_room_back_and_keeps_its_numbering(tmp_path):
    db = tmp_path / "data.db"
    _raw(db, "CREATE TABLE t (body TEXT)")
    with closing(_open(db)) as store:
        store.executemany("INSERT INTO t VALUES (?)", [("x" * 1000,)] * 300)
        store.commit()
        sqlite_open.clear_change_log(db, 300)
        assert _log_path(db).stat().st_size < 50_000  # over 300 kB before, and the connection is still open
        assert _raw(_log_path(db), "SELECT seq FROM sqlite_sequence") == [(300,)]
        store.execute("INSERT INTO t VALUES ('next')")
        store.commit()
        assert [e["seq"] for e in _log(db)] == [301]


def _insert(conn: sqlite3.Connection) -> None:
    conn.execute("INSERT INTO t VALUES (1)")


@pytest.mark.parametrize("recording", [True, False], ids=["recording", "counting"])
def test_the_clustering_is_neither_logged_nor_counted_and_a_later_column_is(tmp_path, monkeypatch, recording):
    db = tmp_path / "memories.db"
    with closing(MemoryStore(db)) as store:
        memory_id = store.create(Memory.create_new("a note", "fact", "self"))
    if not recording:
        monkeypatch.setattr(sqlite_open, "make_dirs", lambda folder: (_ for _ in ()).throw(PermissionError(errno.EACCES, "no")))
    before, logged = _counter(db), len(_log(db))
    with closing(MemoryStore(db)) as store:
        store.set_cluster_memberships({memory_id: 0}, np.zeros((1, 4)), model_id="m")
    assert (_counter(db), len(_log(db))) == (before, logged)
    _raw(db, "ALTER TABLE memories ADD COLUMN later REAL")
    _run(db, "UPDATE memories SET later = 0.5")
    assert _counter(db) == before + (1 if recording else 2)
    if recording:
        row = _log(db)[-1]["row"]
        assert row["later"] == ("real", 0.5)
        assert not {"cluster_id", "cluster_model_id"} & row.keys()
    assert "cluster_centroids" not in {entry["table"] for entry in _log(db)}


# The second process: its change log cannot be used (no folder can be made for it), so it counts and does not record.
_UNRECORDED_WRITER = """
import sys
from brain.utils import sqlite_open

def refuse(folder):
    raise PermissionError(13, "not writable", str(folder))

sqlite_open.make_dirs = refuse
profile = sqlite_open.OpenProfile(5.0, record_changes=True)
conn = sqlite_open.open_store_connection(sys.argv[1], caller="test", integrity_check=False, profile=profile)
conn.execute("INSERT INTO t VALUES (5)")
conn.commit()
conn.close()
"""


def test_a_recording_and_an_unrecorded_process_leave_a_break_that_stays_through_a_copy(tmp_path):
    db = _three_changes(tmp_path)
    with closing(_open(db)) as recording:
        recording.execute("INSERT INTO t VALUES (4)")
        recording.commit()
        subprocess.run([sys.executable, "-c", _UNRECORDED_WRITER, str(db)], check=True, timeout=60)  # while the first is open
        recording.execute("INSERT INTO t VALUES (6)")
        recording.commit()
        with closing(open_copy_source(db)) as source:
            copy_database(source, tmp_path / "copy.db")
        recording.execute("INSERT INTO t VALUES (7)")
        recording.commit()
    assert stored_counter(tmp_path / "copy.db") == 7
    assert [e["seq"] for e in _log(db)] == [1, 2, 3, 4, 7, 8]  # the break of the unrecorded change stays; later rows are past the copy


def _link_to_nothing(outside: Path) -> None:
    outside.rename(outside.with_name("gone"))  # an unmounted disk, say


def _link_to_garbage(outside: Path) -> None:
    (outside / "memories_changes.db").write_bytes(b"not a database " * 100)  # met at the attach


def _link_to_a_log_that_cannot_be_prepared(outside: Path) -> None:
    log = outside / "memories_changes.db"  # attaches and compares, then its layout table cannot be read
    _raw(log, "DROP TABLE memories_layouts", "CREATE VIEW memories_layouts AS SELECT 1 AS id")


@pytest.mark.parametrize("arrange", [_link_to_nothing, _link_to_garbage, _link_to_a_log_that_cannot_be_prepared])
def test_a_change_log_folder_that_leads_out_of_the_persona_folder_is_reported_by_its_plain_name(
    requires_symlinks, tmp_path, arrange
):
    persona = tmp_path / "bob"
    persona.mkdir()
    db = _three_changes(persona)
    outside = tmp_path / "elsewhere"
    (persona / "change_log").rename(outside)
    os.symlink(outside, persona / "change_log", target_is_directory=True)
    arrange(outside)
    _run(db, "INSERT INTO t VALUES (4)")
    assert _counter(db) == 5
    assert _rows(persona) == [("io_fault", "memories_changes.db")]


def test_a_difference_met_while_another_process_writes_waits_for_a_later_open(tmp_path):
    db = _three_changes(tmp_path)
    _raw(db, "UPDATE change_counter SET seq = 5")
    with closing(sqlite3.connect(db, isolation_level=None)) as holder:
        holder.execute("BEGIN IMMEDIATE")
        _open(db, profile=OpenProfile(0.05, record_changes=True)).close()
        assert _rows(tmp_path) == []
    _open(db).close()
    assert _rows(tmp_path) == [LOG_ROW]


def test_a_file_that_is_not_a_database_does_not_open_for_the_fts_health_check(tmp_path):
    db = tmp_path / "memories.db"
    db.write_bytes(b"not a database " * 100)
    sqlite_open._checked.add(str(db.absolute()))  # the health check runs inside the first open, after this claim
    with pytest.raises(sqlite3.DatabaseError, match="not a database"):
        MemoryStore.connect_for_fts_health(db)
    assert _rows(tmp_path) == [("io_fault", "memories.db")]
