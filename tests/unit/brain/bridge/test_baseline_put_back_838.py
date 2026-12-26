"""The put-back or rebuild of the activation baseline at the maintenance pass (#838 spec 8.5, A-62, A-63), and the hourly
job's refusal of a copy taken of a database emptied under it."""

from __future__ import annotations

import json
import os
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from brain import dev_constants
from brain.bridge import db_repair
from brain.health import db_copy
from brain.health.anomaly import BrainIntegrityError
from brain.initiate.resonance import MemoryActivationBaseline
from brain.utils import log_throttle, sqlite_open
from tests.unit.brain.bridge.test_db_repair_838 import _no_hard_links, _stuck
from tests.unit.brain.bridge.test_supervisor_db_overhead import _drive_one_maintenance_tick

NAME = "memory_activation_baseline.db"
GARBAGE = b"not a database " * 400


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    monkeypatch.setattr(log_throttle, "_last", {})


@pytest.fixture
def persona(tmp_path, monkeypatch) -> Path:
    monkeypatch.setenv("KINDLED_HOME", str(tmp_path))
    folder = tmp_path / "personas" / "bob"
    folder.mkdir(parents=True)
    return folder


def _make(path: Path, value: str) -> None:
    with closing(sqlite3.connect(path)) as conn:
        conn.execute("CREATE TABLE IF NOT EXISTS t(x TEXT)")
        conn.execute("INSERT INTO t VALUES (?)", (value,))
        conn.commit()


def _values(path: Path) -> list[str]:
    with closing(sqlite3.connect(path)) as conn:
        return [row[0] for row in conn.execute("SELECT x FROM t ORDER BY rowid")]


def _break(db: Path, how: str) -> None:
    if how == "missing":
        db.unlink()
    else:
        db.write_bytes(b"" if how == "zero" else GARBAGE)


def _actions(persona: Path) -> list[str]:
    log = persona / dev_constants.HEARTBEAT_LOG_NAME
    if not log.exists():
        return []
    return [a["action"] for line in log.read_text(encoding="utf-8").splitlines() for a in json.loads(line)["anomalies"]]


def _stamped(persona: Path) -> dict[str, bytes]:
    """What was kept aside, by name; everything must be in one stamp folder."""
    files = [p for p in (persona / dev_constants.DAMAGED_FILES_DIRNAME).rglob("*") if p.is_file()]
    assert len({p.parent for p in files}) <= 1
    return {p.name: p.read_bytes() for p in files}


@pytest.mark.parametrize(
    ("main", "copy"),
    # empty or missing with no copy is a new database, not damage
    [(main, copy) for main in ("garbage", "zero", "missing") for copy in ("good", "garbage")] + [("garbage", "absent")],
)
def test_a_broken_baseline_is_put_back_or_cleared_for_a_rebuild(persona, _no_real_stop, main, copy):
    db, bak = persona / NAME, persona / f"{NAME}.bak1"
    _make(db, "live")
    if copy == "good":
        _make(bak, "copied")
    elif copy == "garbage":
        bak.write_bytes(GARBAGE)
    _break(db, main)
    journal = persona / f"{NAME}-journal"
    if main != "garbage":  # beside a file SQLite opens, the open itself deals with a journal
        journal.write_bytes(b"left journal")

    db_repair.put_back_rebuildable(persona)  # no earlier open: the pass finds it itself, as after a restart

    kept = _stamped(persona)
    expected_kept = {} if main == "missing" else {NAME: b"" if main == "zero" else GARBAGE}
    assert not journal.exists()
    if main != "garbage":
        assert kept.pop(f"{NAME}-journal") == b"left journal"
    if copy == "good":
        assert _values(db) == ["copied"] and bak.exists()
        expected_action = "rebuildable_put_back"
    else:
        assert not db.exists() and not bak.exists()
        if copy == "garbage":
            expected_kept[f"{NAME}.bak1"] = GARBAGE
        expected_action = "rebuildable_rebuilt"
    assert kept == expected_kept
    assert [a for a in _actions(persona) if a.startswith("rebuildable")] == [expected_action]
    assert not list(persona.glob("*.restore.tmp*"))
    assert not (persona / dev_constants.DAMAGE_NOTE_FILENAME).exists() and _no_real_stop == []
    MemoryActivationBaseline(db).close()  # opens again in this process
    assert sqlite_open.database_file_state(db) is sqlite_open.DatabaseFile.PRESENT


@pytest.mark.parametrize("state", ["healthy", "new", "refused_but_sound"])
def test_a_sound_baseline_is_not_moved(persona, _no_real_stop, state):
    db = persona / NAME
    if state != "new":
        _make(db, "live")
        _make(persona / f"{NAME}.bak1", "copied")
    if state == "refused_but_sound":
        sqlite_open.refuse_until_put_back(db)
        (persona / f"{NAME}.restore.tmp").write_bytes(GARBAGE)  # left by an attempt that failed

    db_repair.put_back_rebuildable(persona)

    assert not (persona / dev_constants.DAMAGED_FILES_DIRNAME).exists()
    assert db.exists() == (state != "new")
    if state != "new":
        assert _values(db) == ["live"]
    MemoryActivationBaseline(db).close()


@pytest.mark.parametrize("copy", ["good", "absent"])
def test_a_failed_attempt_stays_refused_and_the_next_pass_finishes(persona, _no_real_stop, monkeypatch, copy):
    db = persona / NAME
    db.write_bytes(GARBAGE)
    if copy == "good":
        _make(persona / f"{NAME}.bak1", "copied")
    with pytest.raises(BrainIntegrityError):
        MemoryActivationBaseline(db)

    def held(*args, **kwargs):
        raise PermissionError("held open")

    with monkeypatch.context() as patch:
        patch.setattr(db_repair, "replace_file" if copy == "good" else "move_database_aside", held)
        db_repair.put_back_rebuildable(persona)

    with pytest.raises(BrainIntegrityError, match="replaces it while it is running"):
        MemoryActivationBaseline(db)

    db_repair.put_back_rebuildable(persona)

    MemoryActivationBaseline(db).close()
    assert db.read_bytes() != GARBAGE


@pytest.mark.skipif(os.name == "nt", reason="an open file cannot be renamed over on Windows")
def test_a_process_that_holds_the_old_file_keeps_writing_to_the_moved_one(persona, _no_real_stop):
    db = persona / NAME
    _make(db, "live")
    _make(persona / f"{NAME}.bak1", "copied")
    with closing(sqlite3.connect(db)) as held:
        held.execute("PRAGMA journal_mode = WAL")  # the baseline's own mode
        held.execute("SELECT * FROM t").fetchall()
        sqlite_open.refuse_until_put_back(db)
        # the held handle's file is sound, so the second look is made to find it broken
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(db_repair, "_is_broken", lambda path: True)
            db_repair.put_back_rebuildable(persona)
        held.execute("INSERT INTO t VALUES ('late')")
        held.commit()

    assert _values(db) == ["copied"]
    [moved] = (persona / dev_constants.DAMAGED_FILES_DIRNAME).glob(f"*/{NAME}")
    assert _values(moved) == ["live", "late"]


def test_the_maintenance_job_puts_the_baseline_back(persona, _no_real_stop):
    db = persona / NAME
    db.write_bytes(GARBAGE)
    _make(persona / f"{NAME}.bak1", "copied")

    _drive_one_maintenance_tick(persona, throttle_grants=True)

    assert _values(db) == ["copied"]


def test_a_wal_that_stays_stuck_leaves_one_set_of_the_baseline(persona, _no_real_stop, monkeypatch):
    db, wal = persona / NAME, persona / f"{NAME}-wal"

    def copies() -> list[bytes]:
        return [p.read_bytes() for p in (persona / dev_constants.DAMAGED_FILES_DIRNAME).glob(f"*/{NAME}")]

    db.write_bytes(GARBAGE)
    # as after the open that found the damage: a real open here would delete the made-up -wal
    sqlite_open.refuse_until_put_back(db)
    wal.write_bytes(b"w" * 100)
    _make(persona / f"{NAME}.bak1", "copied")
    _no_hard_links(monkeypatch)
    stuck = _stuck(monkeypatch, wal.name)

    for _ in range(3):
        db_repair.put_back_rebuildable(persona)
    assert copies() == [GARBAGE]

    stuck[0] = False
    db_repair.put_back_rebuildable(persona)
    put = db.stat()
    damaged = b"x" * put.st_size  # the put file, damaged with its size and time left
    db.write_bytes(damaged)
    os.utime(db, ns=(put.st_atime_ns, put.st_mtime_ns))
    sqlite_open.refuse_until_put_back(db)
    db_repair.put_back_rebuildable(persona)
    assert damaged in copies()


@pytest.mark.parametrize("name", ["works.db", "memories.db"])
def test_the_hourly_job_keeps_the_copy_of_a_database_emptied_while_it_is_copied(persona, _no_real_stop, monkeypatch, name):
    databases = [persona / "memories.db", persona / "hebbian.db"] if name == "memories.db" else [persona / name]
    for db in databases:
        _make(db, "old")
    assert db_copy.copy_databases(persona)
    real = db_copy.open_copy_source

    def emptied_first(path, *options):
        if Path(path) == persona / name:
            Path(path).write_bytes(b"")
        return real(path, *options)

    monkeypatch.setattr(db_copy, "open_copy_source", emptied_first)

    db_copy.copy_databases(persona)

    for db in databases:
        assert _values(sqlite_open.database_copy_path(db)) == ["old"]
    assert not list(persona.glob("*.bak1.tmp*"))
