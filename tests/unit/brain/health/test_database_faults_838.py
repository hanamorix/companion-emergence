"""#838 step 23g: a damaged database whose SQLite error text is not UTF-8 raises ``UnicodeDecodeError``, not ``sqlite3.Error``;
each place that handles a damaged database handles it too. The change log's two places are rows of ``test_change_log_838.py``
and ``test_db_copy_838.py``.

Synthetic databases only.
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from brain import dev_constants
from brain.health import unreadable
from brain.memory import db_health, known_names
from brain.memory.store import MemoryStore
from brain.migrator import companion_emergence
from brain.recovery.source_reader import read_source_edges
from brain.works.location import works_db_path
from brain.works.store import WorksStore
from tests.dry_run_support import bad_error_text


def _table_database(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path)) as conn:
        conn.execute("CREATE TABLE t(x)")
        conn.commit()
    return path


def _known_names_read_after_the_first_open(persona: Path) -> None:
    known_names.admit_names(persona, ["Alice"], known_names.SOURCES[0])
    path = known_names.known_names_path(persona)
    assert known_names._read_rows(path).names, "this process has opened and checked it"
    bad_error_text(path)
    assert known_names._read_rows(path) == known_names.EMPTY


def _merge_of_an_old_works_file(persona: Path) -> None:
    legacy = persona / "data" / "works.db"
    legacy.parent.mkdir()
    WorksStore(legacy).schema_version()
    bad_error_text(legacy)
    with pytest.warns(RuntimeWarning, match="could not merge"):
        assert works_db_path(persona) == persona / "works.db"
    assert legacy.is_file()


def _import_count(persona: Path) -> None:
    bad_error_text(_table_database(persona / "memories.db"))
    (persona / "persona_config.json").write_text("{}", encoding="utf-8")
    found = companion_emergence.preflight_companion_emergence(persona)
    uncounted = [w["detail"]["database"] for w in found["warnings"] if w["code"] == "uncounted_database"]
    assert found["ok"] and "memories.db" in uncounted and found["memory_count"] is None


def _whole_file_read_of_a_database(persona: Path) -> None:
    path = _table_database(persona / "works.db")
    bad_error_text(path)
    assert unreadable.read_fault(path) is None, "the bytes read: damage is not this look's"
    assert unreadable._database_fault(path) is None


def _links_of_a_kept_aside_database(persona: Path) -> None:
    bad_error_text(_table_database(persona / "hebbian.db"))
    unread: list[str] = []
    assert read_source_edges(persona, unread=unread) == []
    assert len(unread) == 1


def test_the_search_index_check_takes_error_text_that_is_not_utf8_for_a_damaged_index(tmp_path, monkeypatch):
    # No file damage passes the check's own connect and fails only its statement, so the statement raises here.
    real, calls = MemoryStore.fts_integrity_check, []

    def fails(conn):  # the first time: the check; the mend's own look at the new index is the real one
        calls.append(conn)
        if len(calls) == 1:
            b"\xff".decode()
        real(conn)

    persona = tmp_path / "bob"
    persona.mkdir()
    MemoryStore(persona / "memories.db").close()
    db_health._reset_for_tests()
    monkeypatch.setattr(MemoryStore, "fts_integrity_check", fails)
    db_health.run_fts_health_check_once(persona / "memories.db")
    log = (persona / dev_constants.HEARTBEAT_LOG_NAME).read_text(encoding="utf-8")
    rows = [a for line in log.splitlines() for a in json.loads(line)["anomalies"]]
    assert [r["action"] for r in rows] == ["reconstructed_from_memories"]


@pytest.mark.parametrize(
    "case",
    [
        _known_names_read_after_the_first_open,
        _merge_of_an_old_works_file,
        _import_count,
        _whole_file_read_of_a_database,
        _links_of_a_kept_aside_database,
    ],
)
def test_error_text_that_is_not_utf8_is_handled_as_a_database_fault(tmp_path, case):
    persona = tmp_path / "bob"
    persona.mkdir()
    case(persona)
