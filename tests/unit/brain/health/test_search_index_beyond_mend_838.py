"""A search index that no mend helps (#838 B89): damage when the file cannot be checked (SQLite's plain error, here an unknown
tokenizer) or cannot be saved into (here an unknown module, which passes the integrity check). Real files, really damaged."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from brain.health import db_copy, walker
from brain.health.anomaly import BrainIntegrityError
from brain.health.json_io import DryRunReads
from brain.memory.store import MemoryStore
from brain.utils import sqlite_open
from brain.works.store import WorksStore
from tests.unit.brain.bridge.test_db_repair_838 import (
    _new_process,
    _note,
    _remember,
    _rows,
    persona,
)
from tests.unit.brain.memory.test_db_health import _spoil, _statement
from tests.unit.brain.works.test_search_index_838 import _save

__all__ = ["persona"]  # the fixture

_PLAIN = {  # the integrity check ends in SQLite's plain error and the index cannot be dropped
    # an unknown option, not an unknown tokenizer: from SQLite 3.47 a tokenizer is loaded only when used, so the drop works
    "memories.db": _statement("memories_fts", "content, content=", 'content, tokenise="porter", content='),
    "works.db": _statement("works_fts", "tokenize", "tokenise"),
}
_MODULE = {  # the integrity check passes, the index cannot be dropped and takes no write
    name: _statement(name.replace(".db", "_fts"), "fts5(", "fts9(") for name in _PLAIN
}
_CASE = {  # passes, cannot be dropped, takes the write
    name: _statement(name.replace(".db", "_fts"), name.replace(".db", "_fts"), name.replace(".db", "_fts").capitalize())
    for name in _PLAIN
}


def _seeded(persona: Path, name: str) -> Path:
    if name == "memories.db":
        _remember(persona, "apple")
    else:
        _save(persona / name, "w1", "apple")
    _new_process()
    WorksStore._INITIALISED_PATHS.clear()
    return persona / name


def _open(path: Path):
    return MemoryStore(path) if path.name == "memories.db" else WorksStore(path)


@pytest.mark.parametrize("name", ["memories.db", "works.db"])
def test_a_first_open_of_a_file_that_cannot_be_checked_stops(persona, name):
    path = _seeded(persona, name)
    _spoil(path, _PLAIN[name])

    with pytest.raises(BrainIntegrityError):
        _open(path)

    assert _note(persona) is not None


def test_a_dropped_table_of_the_works_index_is_mended(persona):
    path = _seeded(persona, "works.db")
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute("DROP TABLE works_fts_idx")  # SQLite's plain error, or a row that names the index in newer ones

    _open(path)

    assert _note(persona) is None
    with closing(sqlite3.connect(path)) as conn:
        assert conn.execute("SELECT id FROM works_fts WHERE works_fts MATCH 'apple'").fetchall() == [("w1",)]


def test_a_mend_stopped_by_a_full_disk_stops_nothing(persona, monkeypatch):
    path = _seeded(persona, "memories.db")
    _spoil(path, _PLAIN["memories.db"])  # the plain error beside an index that differs: beyond the mend, but for the disk

    def full(conn):
        error = sqlite3.OperationalError("database or disk is full")
        error.sqlite_errorcode = sqlite3.SQLITE_FULL
        raise error

    monkeypatch.setattr(MemoryStore, "fts_remake", staticmethod(full))

    with pytest.raises(BrainIntegrityError):
        MemoryStore(path)

    assert _note(persona) is None


@pytest.mark.parametrize("damage", [_PLAIN, _MODULE], ids=["cannot-be-checked", "takes-no-write"])
@pytest.mark.parametrize("name", ["memories.db", "works.db"])
def test_a_failed_save_goes_to_the_repair(persona, name, damage):
    path = _seeded(persona, name)
    store = _open(path)
    _spoil(path, damage[name])

    with pytest.raises(sqlite3.DatabaseError):
        if name == "memories.db":
            _remember_on(store)
        else:
            _save(path, "w2", "pear")
    store.close()

    assert _note(persona) is not None


def _remember_on(store: MemoryStore) -> None:
    from brain.memory.store import Memory

    store.create(Memory.create_new(content="pear", memory_type="event", domain="d"))


@pytest.mark.parametrize("name", ["memories.db", "works.db"])
def test_an_index_that_takes_the_write_stops_nothing(persona, name):
    path = _seeded(persona, name)
    _spoil(path, _CASE[name])

    with closing(_open(path)) if name == "memories.db" else closing(sqlite3.connect(path)):
        sqlite_open.check_database_file(path, caller="test", read_only=True)

    assert _note(persona) is None


@pytest.mark.parametrize("name", ["memories.db", "works.db"])
def test_a_copy_of_a_file_that_takes_no_write_is_refused_and_the_older_copy_stays(persona, name):
    path = _seeded(persona, name)
    if name == "works.db":
        _remember(persona, "apple")
    assert db_copy.copy_databases(persona)
    older = sqlite_open.database_copy_path(path).read_bytes()
    _spoil(path, _MODULE[name])

    with pytest.raises(BrainIntegrityError) as refused:
        sqlite_open.check_database_file(path, caller="test", read_only=True)
    db_copy.copy_databases(persona)

    assert "search index" in refused.value.detail
    assert sqlite_open.database_copy_path(path).read_bytes() == older


def test_the_yes_of_a_dry_run_hands_over_a_file_that_takes_no_write(persona):
    path = _seeded(persona, "memories.db")
    _spoil(path, _MODULE["memories.db"])
    reads = DryRunReads(persona)
    with pytest.raises(BrainIntegrityError):
        MemoryStore(path, dry_reads=reads)
    assert _note(persona) is None

    ((_, mended),) = reads.repair()

    assert not mended and _note(persona) is not None


def test_the_health_walker_asks_about_the_memories_too(persona):
    path = _seeded(persona, "memories.db")
    _spoil(path, _MODULE["memories.db"])

    walker.walk_persona(persona)

    assert _note(persona) is not None


def test_a_plain_error_beside_the_app_s_index_is_reported_and_stops_nothing(persona):
    path = _seeded(persona, "works.db")
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute("CREATE VIRTUAL TABLE other USING fts5(x, tokenize='porter')")
    _spoil(path, _statement("other", "tokenize", "tokenise"))

    WorksStore(path)

    assert [(row["kind"], row["file"]) for row in _rows(persona)] == [("io_fault", "works.db")]
    assert _note(persona) is None


@pytest.mark.parametrize(
    "damage",
    [
        pytest.param([_statement("works_fts", "    content,", "    contenu,")], id="sound-file-changed-statement"),
        pytest.param(
            [
                _PLAIN["works.db"],
                "UPDATE sqlite_master SET name = 'Works_fts_content', tbl_name = 'Works_fts_content',"
                " sql = replace(sql, 'works_fts_content', 'Works_fts_content') WHERE name = 'works_fts_content'",
            ],
            id="damaged-file-content-table-in-another-case",
        ),
    ],
)
def test_the_salvage_of_works_makes_the_index_from_the_app_s_statement(tmp_path, damage):
    source = tmp_path / "works.db"
    _save(source, "w1", "apple")
    for statement in damage:
        _spoil(source, statement)
    (tmp_path / "work").mkdir()

    out = sqlite_open.salvage_database(source, tmp_path / "work")

    with closing(sqlite3.connect(out)) as conn:
        assert conn.execute("PRAGMA integrity_check").fetchall() == [("ok",)]
        assert conn.execute("SELECT id FROM works_fts WHERE works_fts MATCH 'apple'").fetchall() == [("w1",)]
        statement = conn.execute("SELECT sql FROM sqlite_master WHERE name = 'works_fts'").fetchone()[0]
    assert "porter" in statement and "contenu" not in statement
