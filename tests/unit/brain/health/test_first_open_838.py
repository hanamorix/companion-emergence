"""#838 step 24, first half (spec 8.1, 8.5, 8.7, 6.4; A-27, A-31; build answers B18, B27): the first-open check of the shared
open, the index rebuild, the refusal's row and the reader exceptions.

Synthetic persona "bob" only; the stop's acts are recorded by ``tests/conftest.py::_no_real_stop``.
"""

from __future__ import annotations

import json
import os
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from brain import dev_constants
from brain.health import walker
from brain.health.anomaly import BrainIntegrityError
from brain.memory import db_health
from brain.memory.embedding_matrix import EmbeddingMatrix
from brain.memory.store import MemoryStore
from brain.migrator import companion_emergence
from brain.recovery.source_reader import read_source_memories
from brain.utils import log_throttle, sqlite_open
from brain.utils.sqlite_open import OpenProfile, open_store_connection

NOTE = dev_constants.DAMAGE_NOTE_FILENAME


@pytest.fixture
def persona(tmp_path, monkeypatch) -> Path:
    monkeypatch.setenv("KINDLED_HOME", str(tmp_path))
    monkeypatch.setattr(log_throttle, "_last", {})
    db_health._reset_for_tests()
    folder = tmp_path / "personas" / "bob"
    folder.mkdir(parents=True)
    return folder


def _make(path: Path, rows: int = 1) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path)) as conn:
        conn.execute("CREATE TABLE IF NOT EXISTS t(a TEXT, b TEXT)")
        conn.executemany("INSERT INTO t VALUES (?, ?)", [(f"a{n}" + "x" * 500, f"b{n}") for n in range(rows)])
        conn.commit()


def _wrong_index(path: Path) -> None:
    """A database whose one index no longer matches its table: the index of column a, declared to be of column b."""
    _make(path, rows=5)
    with closing(sqlite3.connect(path)) as conn:
        conn.execute("CREATE INDEX i ON t(a)")
        conn.execute("PRAGMA writable_schema = ON")
        conn.execute("UPDATE sqlite_master SET sql = 'CREATE INDEX i ON t(b)' WHERE name = 'i'")
        conn.commit()


def _bad_page(path: Path) -> None:
    _make(path, rows=200)
    with path.open("r+b") as fh:
        fh.seek(4096 * 3)
        fh.write(b"\xff" * 4096)


def _open(path: Path, *, check: bool = False, profile: OpenProfile | None = None) -> None:
    open_store_connection(path, caller="test", integrity_check=check, profile=profile).close()


def _note(persona: Path) -> dict | None:
    path = persona / NOTE
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _rows(persona: Path) -> list[dict]:
    log = persona / dev_constants.HEARTBEAT_LOG_NAME
    if not log.exists():
        return []
    return [a for line in log.read_text(encoding="utf-8").splitlines() for a in json.loads(line)["anomalies"]]


# ---- the first open of a process ---------------------------------------------------------------------------------------------


def test_the_first_open_checks_whatever_the_store_passes(persona, _no_real_stop, monkeypatch):
    checked: list = []
    real = sqlite_open.check_integrity

    def counting(conn, db_path, **kwargs):
        checked.append(Path(db_path).name)
        real(conn, db_path, **kwargs)

    monkeypatch.setattr(sqlite_open, "check_integrity", counting)
    for name in ("works.db", "known_names.db", "scratch.db"):
        _make(persona / name)
        for _ in range(3):
            _open(persona / name)

    assert checked == ["works.db", "known_names.db"]


def test_damage_found_by_a_first_open_that_asked_for_no_check_stops(persona, _no_real_stop, monkeypatch):
    reindexed: list = []
    monkeypatch.setattr(sqlite_open, "reindex", lambda conn: reindexed.append(conn))
    _bad_page(persona / "works.db")

    with pytest.raises(BrainIntegrityError):
        _open(persona / "works.db")

    assert _note(persona)["databases"] == ["works.db"] and [call[0] for call in _no_real_stop] == ["spawn"]
    assert reindexed == [], "REINDEX over a damaged page can lose rows that could still be read"


def test_a_page_reported_in_the_check_rows_is_not_rebuilt_over(persona, _no_real_stop, monkeypatch):
    """The check can name a damaged page in its rows without raising: that is not index damage."""

    def page_row(conn, db_path, **kwargs):
        raise BrainIntegrityError(str(db_path), "row 1 missing from index i; Tree 2 page 2 cell 0: 2nd reference to page 3")

    reindexed: list = []
    monkeypatch.setattr(sqlite_open, "check_integrity", page_row)
    monkeypatch.setattr(sqlite_open, "reindex", lambda conn: reindexed.append(conn))
    _make(persona / "works.db")

    with pytest.raises(BrainIntegrityError):
        _open(persona / "works.db")

    assert reindexed == [] and _note(persona)["databases"] == ["works.db"]


@pytest.mark.parametrize("check", [True, False])
def test_an_index_that_is_wrong_is_rebuilt_and_stops_nothing(persona, _no_real_stop, check):
    path = persona / "works.db"
    _wrong_index(path)

    _open(path, check=check)

    with closing(sqlite3.connect(path)) as conn:
        assert conn.execute("PRAGMA integrity_check").fetchall() == [("ok",)]
        assert conn.execute("SELECT count(*) FROM t").fetchone() == (5,)
    assert _note(persona) is None and _no_real_stop == []


def test_a_held_database_opens_unchecked_and_the_next_open_checks(persona, _no_real_stop):
    path = persona / "works.db"
    _bad_page(path)
    quick = OpenProfile(0.0, journal_mode=None, wal_fallback=False)
    with closing(sqlite3.connect(path, isolation_level=None)) as other:
        other.execute("BEGIN EXCLUSIVE")
        _open(path, profile=quick)
    assert _note(persona) is None and _no_real_stop == []

    with pytest.raises(BrainIntegrityError):
        _open(path, profile=quick)
    assert _note(persona) is not None


def test_a_damaged_baseline_stays_refused_for_the_process(persona, _no_real_stop):
    path = persona / "memory_activation_baseline.db"
    path.write_bytes(b"not a database " * 400)

    for _ in range(2):
        with pytest.raises(BrainIntegrityError, match="put-back pending"):
            _open(path)

    assert _note(persona) is None and _no_real_stop == []


def test_the_search_index_check_runs_at_the_first_open_and_its_fault_does_not_fail_it(persona, _no_real_stop, monkeypatch):
    MemoryStore(persona / "memories.db").close()
    sqlite_open._checked.clear()
    ran: list = []

    def boom(db_path):
        ran.append(Path(db_path).name)
        raise RuntimeError("a bug in the check")

    monkeypatch.setattr(db_health, "run_fts_health_check_once", boom)
    for _ in range(3):
        MemoryStore(persona / "memories.db", integrity_check=False).close()

    assert ran == ["memories.db"] and _note(persona) is None


@pytest.mark.skipif(os.name == "nt", reason="an open file cannot be renamed over on Windows")
def test_a_database_replaced_while_it_was_opened_is_opened_again(persona, monkeypatch):
    path = persona / "works.db"
    _make(path, rows=1)
    _make(persona / "other", rows=2)
    real = sqlite_open._set_up
    replaced: list = []

    def set_up(conn, *args):
        real(conn, *args)
        if not replaced:
            replaced.append(os.replace(persona / "other", path))

    monkeypatch.setattr(sqlite_open, "_set_up", set_up)

    with closing(open_store_connection(path, caller="test", integrity_check=False)) as conn:
        assert conn.execute("SELECT count(*) FROM t").fetchone() == (2,)


@pytest.mark.parametrize("operation", ["check", "reindex"])
def test_the_check_and_the_rebuild_leave_an_attached_file_alone(tmp_path, operation):
    """The change log is attached to a recording connection: neither covers it (build answer B18)."""
    _make(tmp_path / "main.db")
    _wrong_index(tmp_path / "log.db")
    with closing(sqlite3.connect((tmp_path / "main.db").as_uri(), uri=True)) as conn:
        conn.execute("ATTACH DATABASE ? AS chg_log", ((tmp_path / "log.db").as_uri() + "?mode=ro",))
        if operation == "check":
            sqlite_open.check_integrity(conn, tmp_path / "main.db", caller="test")
        else:
            sqlite_open.reindex(conn)


# ---- the reader exceptions ---------------------------------------------------------------------------------------------------


def _embeddings(persona: Path):
    matrix = EmbeddingMatrix(persona / "memories.db", model_id="model")
    return matrix._load_from_db("model")  # noqa: SLF001 - the one read of the class


def _count(persona: Path):
    return companion_emergence._count_rows(persona / "memories.db", "memories")  # noqa: SLF001 - the preflight's read


@pytest.mark.parametrize(
    "read",
    [
        pytest.param(_embeddings, id="embeddings"),
        pytest.param(_count, id="migrate-preflight"),
        pytest.param(read_source_memories, id="recover-source"),
    ],
)
def test_the_readers_open_read_only(persona, monkeypatch, read):
    MemoryStore(persona / "memories.db").close()
    real = sqlite3.connect
    opened: list = []

    def connect(target, *args, **kwargs):
        opened.append(str(target))
        return real(target, *args, **kwargs)

    monkeypatch.setattr(sqlite3, "connect", connect)
    read(persona)
    on_memories = [t for t in opened if "memories.db" in t]
    assert on_memories and all("mode=ro" in t for t in on_memories)


def test_the_health_walker_checks_works_db_with_a_read_only_open(persona, monkeypatch, _no_real_stop):
    _make(persona / "data" / "works.db")
    seen: list = []
    monkeypatch.setattr(walker, "check_database_file", lambda path, **kwargs: seen.append(kwargs["read_only"]))

    walker.walk_persona(persona)

    assert seen == [True]
