"""#838 step 23b (spec 8.5, 8.7; A-31; build answer B42 case 1): when a damaged index may be mended.

A check that names only indexes is mended only when no index holds an entry its table lacks, at every open that asks for the
check, at a first open, in the health walker's look at ``works.db`` and in the repair's own checks. The files are damaged for
real: a single old page put back (a lost write of the table's page or of the index's), or the search index's own blocks
removed. What counts is which rows are there afterwards.

Synthetic persona "bob" only.
"""

from __future__ import annotations

import contextlib
import os
import sqlite3
import subprocess
import sys
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path

import pytest

from brain import dev_constants
from brain.bridge import db_repair
from brain.health import db_copy, walker
from brain.health.anomaly import BrainIntegrityError
from brain.health.json_io import DryRunReads
from brain.memory.store import Memory, MemoryStore
from brain.utils import sqlite_open
from brain.utils.sqlite_open import OpenProfile, open_store_connection
from brain.works import Work
from brain.works.store import WorksStore
from tests.unit.brain.bridge.test_db_repair_838 import (
    PAIR,
    _damage,
    _new_process,
    _no_sleep,
    _note,
    _remember,
    _rows,
    persona,
    starts,
)

__all__ = ["persona", "starts"]  # the fixtures

SEARCH_INDEX_CHECKED = pytest.mark.skipif(
    sqlite3.sqlite_version_info < (3, 44), reason="integrity_check looks at search indexes from SQLite 3.44 on"
)


def _page(path: Path, name: str, old: bytes | None = None) -> bytes:
    """The root page of the table or index ``name`` (all of it, for these few rows); with ``old``, put that back in its place,
    as a disk that did not keep the last write would."""
    with closing(sqlite3.connect(path)) as conn:
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        root = conn.execute("SELECT rootpage FROM sqlite_master WHERE name = ?", (name,)).fetchone()[0]
        size = conn.execute("PRAGMA page_size").fetchone()[0]
    with path.open("r+b") as fh:
        fh.seek((root - 1) * size)
        now = fh.read(size)
        if old is not None:
            fh.seek((root - 1) * size)
            fh.write(old)
    return now


def _query(path: Path, sql: str) -> list[tuple]:
    with closing(sqlite3.connect(path)) as conn:
        return conn.execute(sql).fetchall()


def _whole(path: Path) -> bool:
    return _query(path, "PRAGMA integrity_check") == [("ok",)]


def _mends(persona: Path) -> list[str]:
    return [r["file"] for r in _rows(persona) if r["action"] == "indexes_rebuilt"]


# ---- the pair: a stale table page or a stale index page, after an insert, an update and a delete ------------------------------


def _memories(persona: Path) -> list[tuple]:
    return _query(persona / "memories.db", "SELECT content, memory_type FROM memories NOT INDEXED ORDER BY content")


def _change(persona: Path, operation: str) -> None:
    with closing(MemoryStore(persona / "memories.db")) as store:
        if operation == "insert":
            store.create(Memory.create_new(content="newest", memory_type="event", domain="d"))
            return
        target = store._conn.execute("SELECT id FROM memories WHERE content = 'old'").fetchone()[0]
        if operation == "update":
            store.update(target, memory_type="changed")
        else:
            store.hard_delete(target)


@pytest.mark.parametrize(
    ("lost", "operation", "door", "damage"),
    [
        pytest.param("memories", "insert", "first", True, id="table-insert-first-open"),
        pytest.param("memories", "insert", "later", True, id="table-insert-later-open"),
        pytest.param("memories", "update", "later", True, id="table-update"),
        pytest.param("idx_memories_type", "update", "first", True, id="index-update"),
        pytest.param("idx_memories_type", "delete", "later", True, id="index-delete"),
        pytest.param("idx_memories_type", "insert", "first", False, id="index-insert-first-open"),
        pytest.param("idx_memories_type", "insert", "later", False, id="index-insert-later-open"),
        pytest.param("memories", "delete", "later", False, id="table-delete"),
    ],
)
def test_a_lost_page_is_damage_only_when_an_index_holds_what_its_table_lacks(
    persona, starts, _no_real_stop, lost, operation, door, damage
):
    _remember(persona, "old")
    _remember(persona, "other")
    assert db_copy.copy_databases(persona)
    before_rows = _memories(persona)
    old_page = _page(persona / "memories.db", lost)
    _change(persona, operation)
    after_rows = _memories(persona)
    _page(persona / "memories.db", lost, old_page)
    assert not _whole(persona / "memories.db")
    if door == "first":
        _new_process()

    def opened() -> None:
        MemoryStore(persona / "memories.db", integrity_check=door == "later").close()

    if damage:
        with pytest.raises(BrainIntegrityError):
            opened()
        assert _note(persona)["databases"] == PAIR and _mends(persona) == []
        _new_process()
        db_repair.run_repair(persona, sleep=_no_sleep)
        assert _note(persona) is None and _memories(persona) == after_rows
    else:
        opened()
        assert _note(persona) is None and _no_real_stop == [] and _mends(persona) == ["memories.db"]
        # accepted (B42): a delete that the table lost looks like an index that is only short, so the row is back
        assert _memories(persona) == (before_rows if operation == "delete" else after_rows)
    assert _whole(persona / "memories.db")


# ---- works.db: the health walker's own look, and both search indexes ----------------------------------------------------------


def _work(store: WorksStore, word: str) -> None:
    work = Work(
        id=word, title=word, type="idea", created_at=datetime.now(UTC), session_id=None, word_count=1, summary=None
    )
    assert store.insert(work, content=word)


def _lost_after_a_new_work(persona: Path, lost: str) -> Path:
    """``works.db`` holding one work, then a second, and the page ``lost`` as it was before the second."""
    path = persona / "works.db"
    store = WorksStore(path)
    _work(store, "apple")
    old_page = _page(path, lost)
    _work(store, "zebra")
    _page(path, lost, old_page)
    _new_process()
    return path


def _titles(path: Path) -> list[str]:
    return [row[0] for row in _query(path, "SELECT title FROM works NOT INDEXED ORDER BY title")]


def _found(path: Path, word: str) -> int:
    return len(_query(path, f"SELECT id FROM works_fts WHERE works_fts MATCH '{word}'"))


def _walk(persona: Path) -> list[str]:
    return [a.kind for a in walker.walk_persona(persona) if a.file == "works.db"]


def _ordinary_open(persona: Path) -> list[str]:
    try:
        open_store_connection(persona / "works.db", caller="test", integrity_check=True).close()
    except BrainIntegrityError:
        return ["sqlite_integrity_fail"]
    return []


def _repairs_check(persona: Path) -> list[str]:
    return ["sqlite_integrity_fail"] if db_repair._is_broken(persona / "works.db") else []


@pytest.mark.parametrize(
    ("lost", "door", "damage", "found"),
    [
        pytest.param("works", _walk, True, 1, id="walker-table"),
        pytest.param("idx_works_type", _walk, False, 1, id="walker-short-index"),
        pytest.param("idx_works_type", _repairs_check, False, 1, id="repair-short-index"),
        pytest.param("works", _repairs_check, True, 1, id="repair-table"),
        pytest.param("works_fts_data", _walk, False, 1, id="walker-search-index", marks=SEARCH_INDEX_CHECKED),
        pytest.param("works_fts_data", _ordinary_open, False, 1, id="open-search-index", marks=SEARCH_INDEX_CHECKED),
        # accepted (B42): the search index lost the work from its own copy of the text: listed, not found, no text lost
        pytest.param("works_fts_content", _walk, False, 0, id="walker-search-text", marks=SEARCH_INDEX_CHECKED),
    ],
)
def test_the_walker_and_the_repair_follow_the_same_order(persona, _no_real_stop, lost, door, damage, found):
    path = _lost_after_a_new_work(persona, lost)

    findings = door(persona)

    if damage:
        assert findings == ["sqlite_integrity_fail"] and _mends(persona) == []
        assert not _whole(path), "left as it is for the repair"
        assert (_note(persona) is None) == (door is _repairs_check)
    else:
        assert findings == [] and _note(persona) is None and _no_real_stop == []
        assert _whole(path) and _titles(path) == ["apple", "zebra"] and _found(path, "zebra") == found
        assert _mends(persona) == ["works.db"]


@SEARCH_INDEX_CHECKED
def test_a_damaged_search_index_of_the_memories_is_mended_at_a_later_open(persona, _no_real_stop):
    """Also after this process has had its one search-index check."""
    _remember(persona, "apple zebra")
    MemoryStore(persona / "memories.db").close()  # the process's first open of the filled database, with that check
    with closing(sqlite3.connect(persona / "memories.db")) as conn:
        conn.execute("DELETE FROM memories_fts_data WHERE id > 10")  # its index blocks, not its structure record
        conn.commit()
    assert not _whole(persona / "memories.db")

    MemoryStore(persona / "memories.db").close()

    assert _note(persona) is None and _no_real_stop == [] and _mends(persona) == ["memories.db"]
    assert _whole(persona / "memories.db")
    assert _query(persona / "memories.db", "SELECT count(*) FROM memories_fts WHERE memories_fts MATCH 'zebra'") == [(1,)]


# ---- what stops a mend ---------------------------------------------------------------------------------------------------------

_HOLD = """
import sqlite3, sys
conn = sqlite3.connect(sys.argv[1], isolation_level=None)
conn.execute("BEGIN IMMEDIATE")
print("held", flush=True)
sys.stdin.readline()
"""


@pytest.mark.parametrize("asked", [True, False], ids=["a-later-open-that-asks", "a-first-open"])
def test_a_write_lock_held_by_another_process_is_busy_and_not_damage(persona, _no_real_stop, asked):
    path = _lost_after_a_new_work(persona, "idx_works_type")
    held = path.read_bytes()
    if asked:
        sqlite_open._checked.add(str(path.absolute()))

    def opened() -> None:
        open_store_connection(path, caller="test", integrity_check=asked, profile=OpenProfile(0.0)).close()

    other = subprocess.Popen([sys.executable, "-c", _HOLD, str(path)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    try:
        assert other.stdout.readline() == "held\n"
        with pytest.raises(sqlite3.OperationalError, match="locked"):
            opened()
        assert path.read_bytes() == held and _note(persona) is None and _no_real_stop == [] and _rows(persona) == []
    finally:
        other.communicate("\n", timeout=30)

    opened()

    assert _whole(path) and _titles(path) == ["apple", "zebra"]


@pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0, reason="root writes a read-only file")
def test_a_mend_that_cannot_be_written_is_reported_as_that_fault(persona, _no_real_stop):
    path = _lost_after_a_new_work(persona, "idx_works_type")
    path.chmod(0o444)
    try:
        with pytest.raises(sqlite3.OperationalError, match="readonly"):
            _ordinary_open(persona)
    finally:
        path.chmod(0o644)

    assert _note(persona) is None and _no_real_stop == []
    assert [(r["kind"], r["file"]) for r in _rows(persona)] == [("io_fault", "works.db")]


def test_a_dry_run_mends_nothing(persona, _no_real_stop):
    path = _lost_after_a_new_work(persona, "idx_works_type")
    before = path.read_bytes()

    with pytest.raises(BrainIntegrityError):
        open_store_connection(path, caller="test", integrity_check=True, dry_reads=DryRunReads(persona)).close()

    assert path.read_bytes() == before and _mends(persona) == [] and _no_real_stop == []


def test_an_error_text_that_is_not_utf8_during_the_mend_is_damage(persona, _no_real_stop, monkeypatch):
    path = _lost_after_a_new_work(persona, "idx_works_type")

    def undecodable(conn) -> None:
        raise UnicodeDecodeError("utf-8", b"\xff", 0, 1, "invalid start byte")

    monkeypatch.setattr(sqlite_open, "reindex", undecodable)

    assert _ordinary_open(persona) == ["sqlite_integrity_fail"]
    assert _note(persona)["databases"] == ["works.db"] and not _whole(path)


# ---- the repair's checks of its copies and its logs ----------------------------------------------------------------------------


def _empty_index_page(folder: Path) -> bytes:
    """The page of an index with no entry yet, as it was before the first row."""
    path = folder / "empty.db"
    _query(path, "CREATE TABLE t(a UNIQUE)")
    page = _page(path, "sqlite_autoindex_t_1")
    path.unlink()
    return page


@pytest.mark.parametrize(
    ("damaged", "index"),
    [
        pytest.param("memories.db.bak1", "sqlite_autoindex_memories_1", id="a-copy"),
        pytest.param(f"{dev_constants.CHANGE_LOG_DIRNAME}/memories_changes.db", "sqlite_autoindex_memories_layouts_1", id="a-log"),
    ],
)
def test_the_repair_mends_a_short_index_of_its_copy_and_of_its_log(persona, starts, tmp_path, damaged, index):
    _remember(persona, "old")
    assert db_copy.copy_databases(persona)
    _remember(persona, "newer")
    _page(persona / damaged, index, _empty_index_page(tmp_path))
    _damage(persona / "memories.db")
    _new_process()
    with contextlib.suppress(BrainIntegrityError, sqlite3.Error):
        MemoryStore(persona / "memories.db").close()  # the finding: writes the note

    _new_process()
    db_repair.run_repair(persona, sleep=_no_sleep)

    assert _note(persona) is None and _whole(persona / "memories.db")
    assert [row[0] for row in _memories(persona)] == ["newer", "old"]
    assert {r["action"] for r in _rows(persona) if r["file"] == "memories.db"} >= {"database_restored"}
    assert all(".tmp" not in name for name in _mends(persona)) and not list(persona.glob("*/heartbeats.log.jsonl"))


@pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0, reason="root writes a read-only file")
def test_a_log_whose_index_cannot_be_mended_keeps_the_logged_changes(persona, starts, tmp_path):
    """A read-only log is a fault to try again after, not a log that cannot be replayed: nothing is swapped, the row names the
    log, and once it can be written the change after the copy comes back."""
    _remember(persona, "old")
    assert db_copy.copy_databases(persona)
    _remember(persona, "newer")
    log = persona / dev_constants.CHANGE_LOG_DIRNAME / "memories_changes.db"
    _page(log, "sqlite_autoindex_memories_layouts_1", _empty_index_page(tmp_path))
    _damage(persona / "memories.db")
    damaged = (persona / "memories.db").read_bytes()
    _new_process()
    with pytest.raises(BrainIntegrityError):
        MemoryStore(persona / "memories.db")

    log.chmod(0o444)
    try:
        _new_process()
        with pytest.raises(AssertionError, match="the repair waited"):
            db_repair.run_repair(persona, sleep=_no_sleep)
    finally:
        for path in log.parent.glob(f"{log.name}*"):  # SQLite makes a -wal and a -shm with the database's own mode
            path.chmod(0o644)
    assert _note(persona) is not None and (persona / "memories.db").read_bytes() == damaged
    named = {r["file"] for r in _rows(persona) if r["kind"] == "io_fault"}
    assert f"{dev_constants.CHANGE_LOG_DIRNAME}/memories_changes.db" in named

    _new_process()
    db_repair.run_repair(persona, sleep=_no_sleep)

    assert _note(persona) is None and [row[0] for row in _memories(persona)] == ["newer", "old"]
