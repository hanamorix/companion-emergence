"""A damaged search index of ``works.db`` is mended at the first open and at a failed save (#838 B76, B86). The index's own
table holds the only copy of some texts, so none may be lost."""

from __future__ import annotations

import sqlite3
from datetime import UTC, datetime
from pathlib import Path

import pytest

from brain.bridge import stop_everything
from brain.health.alarm import compute_pending_alarms
from brain.utils import sqlite_open
from brain.works import Work
from brain.works.store import WorksStore
from tests.unit.brain.memory.test_db_health import _rows, _spoil, _statement

_COLUMN = _statement("works_fts", "    content,", "    contenu,")
_REPORT = [("schema_mismatch", "indexes_rebuilt", "works.db")]


def _save(db: Path, name: str, text: str) -> bool:
    work = Work(id=name, title=name, type="story", created_at=datetime.now(UTC), session_id=None, word_count=1, summary=None)
    return WorksStore(db).insert(work, content=text)


def _seeded(tmp_path: Path, text: str = "apple") -> Path:
    db = tmp_path / "works.db"
    _save(db, "w1", text)
    _save(db, "w2", text)
    _new_process()
    return db


def _new_process() -> None:
    sqlite_open._checked.clear()
    WorksStore._INITIALISED_PATHS.clear()


def _texts(db: Path) -> list[tuple]:
    conn = sqlite3.connect(db)
    try:
        return conn.execute("SELECT rowid, c0, c3 FROM works_fts_content ORDER BY rowid").fetchall()
    finally:
        conn.close()


@pytest.mark.parametrize(
    "damage",
    [
        pytest.param(_COLUMN, id="column-name"),
        pytest.param("DELETE FROM works_fts_idx", id="no-index-words"),
    ],
)
def test_the_first_open_mends_the_index_and_keeps_every_text(tmp_path, damage):
    db = _seeded(tmp_path)
    before = _texts(db)
    _spoil(db, damage)

    WorksStore(db)

    assert _texts(db) == before and _rows(tmp_path) == _REPORT
    assert compute_pending_alarms(tmp_path) == []
    _new_process()
    assert _save(db, "w3", "pear")
    assert {work.id for work in WorksStore(db).search("apple OR pear")} == {"w1", "w2", "w3"}
    assert _rows(tmp_path) == _REPORT  # sound at the next start


@pytest.mark.no_base_failure(reason="the old open reports nothing either: this holds the new check to the same")
def test_works_without_a_single_word_are_not_reported(tmp_path):
    db = _seeded(tmp_path, "... !!")
    conn = sqlite3.connect(db)
    conn.execute("UPDATE works_fts SET title = ''")
    conn.commit()
    conn.close()

    WorksStore(db)

    assert _rows(tmp_path) == []


def test_a_failed_save_mends_the_index_and_saves(tmp_path):
    db = _seeded(tmp_path)
    WorksStore(db)  # this process's first open
    _spoil(db, _COLUMN)

    assert _save(db, "w3", "pear")

    assert [text for _, _, text in _texts(db)] == ["apple", "apple", "pear"]
    assert _rows(tmp_path) == _REPORT


def test_a_text_that_cannot_be_read_leaves_everything_as_it_was(tmp_path):
    db = _seeded(tmp_path)
    store = WorksStore(db)
    _spoil(db, "UPDATE works_fts_content SET c3 = CAST(x'ff' AS TEXT) WHERE id = 2")
    _spoil(db, _COLUMN)
    held = sqlite3.connect(db)
    held.text_factory = bytes
    snapshot = "SELECT * FROM works_fts_content, sqlite_master WHERE name = 'works_fts'"
    before = held.execute(snapshot).fetchall()

    with pytest.raises(sqlite3.OperationalError, match="no column named content"):
        _save(db, "w3", "pear")

    assert held.execute(snapshot).fetchall() == before
    held.close()
    assert store.get("w3") is None
    assert _rows(tmp_path)[-1] == ("io_fault", "alarmed_unrecoverable", "works.db")


def test_a_mend_that_would_leave_the_index_twice_is_not_committed(tmp_path):
    db = _seeded(tmp_path)
    _spoil(db, _statement("works_fts", "works_fts", "Works_fts"))  # one letter's case: the app works on such a file

    WorksStore(db)

    assert [text for _, _, text in _texts(db)] == ["apple", "apple"]  # read by a new connection: the file still opens
    assert _save(db, "w3", "pear")
    assert _rows(tmp_path) == [("io_fault", "alarmed_unrecoverable", "works.db")]


def test_damage_to_the_file_found_at_a_failed_save_goes_to_the_repair(tmp_path, monkeypatch):
    db = _seeded(tmp_path)
    WorksStore(db)
    stopped: list[list[str]] = []
    monkeypatch.setattr(stop_everything, "stop_for_damage", lambda persona, noted, *a, **k: stopped.append(noted))
    _spoil(db, _statement("works_fts_data", "block BLOB", "blocc BLOB"))  # the save fails over this
    # and damage that every SQLite's check names: 3.47.1's can pass the file above, whose index is then mended
    _spoil(db, "CREATE TABLE lost(a); INSERT INTO lost VALUES (NULL)")
    _spoil(db, "UPDATE sqlite_master SET sql = 'CREATE TABLE lost(a NOT NULL)' WHERE name = 'lost'")

    with pytest.raises(sqlite3.DatabaseError):
        _save(db, "w3", "pear")

    assert stopped == [["works.db"]]
