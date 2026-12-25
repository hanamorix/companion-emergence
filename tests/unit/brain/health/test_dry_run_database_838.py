"""#838 spec 3.6, A-21 (build answer B41): a ``--dry-run`` command that opens a damaged database reports and offers; it writes,
moves, mends and stops nothing before a yes, and a yes does what any other open does.

Synthetic persona "bob" only; the stop's acts are recorded by ``tests/conftest.py::_no_real_stop``.
"""

from __future__ import annotations

import io
import json
import shutil
import sqlite3
import sys
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

import pytest

from brain import cli, dev_constants
from brain.bridge import stop_watch
from brain.health import damage_note
from brain.health.anomaly import BrainIntegrityError
from brain.memory import db_health
from brain.memory.store import Memory, MemoryStore
from brain.utils import log_throttle, sqlite_open
from tests.dry_run_support import build_persona, folder_listing

_MODES = {
    "dream": (["dream"], ["memories.db", "hebbian.db", "crystallizations.db"]),
    "heartbeat": (["heartbeat"], ["memories.db", "hebbian.db"]),
    "reflex": (["reflex"], ["memories.db"]),
    "research": (["research"], ["memories.db"]),
    "soul-review": (["soul", "review"], ["memories.db", "crystallizations.db"]),
    "recover": (["recover"], ["memories.db"]),
}


@pytest.fixture
def persona(tmp_path, monkeypatch) -> Path:
    monkeypatch.setattr(log_throttle, "_last", {})
    db_health._reset_for_tests()
    folder = build_persona(tmp_path, monkeypatch)
    sqlite_open._checked.clear()  # the command is a process of its own
    return folder


def _lose_page(path: Path, name: str) -> None:
    """A table with an index, filled, and the page of ``name`` (the table or the index) as it was before the rows."""
    with closing(sqlite3.connect(path)) as conn:
        conn.execute("CREATE TABLE zz(a TEXT)")
        conn.execute("CREATE INDEX zz_i ON zz(a)")
        conn.commit()
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        root = conn.execute("SELECT rootpage FROM sqlite_master WHERE name = ?", (name,)).fetchone()[0]
        size = conn.execute("PRAGMA page_size").fetchone()[0]
        start = (root - 1) * size
        old = path.read_bytes()[start : start + size]
        conn.executemany("INSERT INTO zz VALUES (?)", [(f"a{n}",) for n in range(5)])
        conn.commit()
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    with path.open("r+b") as fh:
        fh.seek(start)
        fh.write(old)


def _short_index(path: Path) -> None:
    _lose_page(path, "zz_i")


def _stale_table(path: Path) -> None:
    _lose_page(path, "zz")


def _bad_pages(path: Path) -> None:
    data = path.read_bytes()
    path.write_bytes(data[:4096] + b"\xff" * (len(data) - 4096))


def _bad_pages_beside_a_left_wal(path: Path) -> None:
    """Damaged pages with a ``-wal`` and ``-shm`` left beside them, as a killed process leaves them."""
    sides = [path, path.with_name(path.name + "-wal"), path.with_name(path.name + "-shm")]
    with closing(sqlite3.connect(path)) as conn:
        conn.execute("CREATE TABLE zz(a)")
        conn.commit()
        left = [side.read_bytes() for side in sides]
    for side, content in zip(sides, left, strict=True):
        side.write_bytes(content)
    with path.open("r+b") as fh:
        fh.seek(4096)
        fh.write(b"\xff" * 4096)


def _missing_beside_a_wal(path: Path) -> None:
    shutil.copy2(path, path.with_name(path.name + ".bak1"))
    path.unlink()
    path.with_name(path.name + "-wal").write_bytes(b"a left write-ahead log")


def _empty_beside_a_wal_with_no_copy(path: Path) -> None:
    path.write_bytes(b"")
    path.with_name(path.name + "-wal").write_bytes(b"a left write-ahead log")


def _missing_beside_a_wal_with_no_copy(path: Path) -> None:
    path.unlink()
    path.with_name(path.name + "-wal").write_bytes(b"a left write-ahead log")


def _missing_with_a_copy(path: Path) -> None:
    path.rename(path.with_name(path.name + ".bak1"))


def _noted(path: Path) -> None:
    damage_note.write_note(path.parent, damage_note.databases_to_note(path.name), "test")


def _bad_search_index(path: Path) -> None:
    with closing(MemoryStore(path)) as store:
        for n in range(10):
            store.create(Memory.create_new(content=f"apple number {n}", memory_type="event", domain="d"))
    sqlite_open._checked.clear()
    db_health._reset_for_tests()  # the command is a process of its own: its search-index check has not run
    with closing(sqlite3.connect(path)) as conn:
        conn.execute("DELETE FROM memories_fts_data WHERE rowid > 10")
        conn.commit()


_KINDS = {
    "pages": _bad_pages,
    "pages-left-wal": _bad_pages_beside_a_left_wal,
    "index": _short_index,
    "stale-table": _stale_table,
    "missing-wal-copy": _missing_beside_a_wal,
    "empty-wal-no-copy": _empty_beside_a_wal_with_no_copy,
    "missing-wal-no-copy": _missing_beside_a_wal_with_no_copy,
    "missing-copy": _missing_with_a_copy,
    "noted": _noted,
}


def _run(mode: str) -> int:
    return cli.main([*_MODES[mode][0], "--persona", "bob", "--dry-run"])


def _files(persona: Path) -> list:
    """Everything but the command's own run record, which A-21 allows."""
    return [entry for entry in folder_listing(persona) if not entry[0].startswith(dev_constants.COMMAND_RUNS_DIRNAME)]


_CASES = [(mode, db, kind) for mode, (_argv, dbs) in _MODES.items() for db in dbs for kind in _KINDS]
_CASES += [(mode, "memories.db", "search-index") for mode in ("recover", "reflex")]  # the one database with a search index


@pytest.mark.parametrize(
    ("mode", "db", "kind", "answer"),
    # a typed no and no terminal (end of input) take turns, over the rows of each kind too
    [
        pytest.param(*case, "n\n" if (n + n // len(_KINDS)) % 2 else "", id=f"{case[0]}-{case[1][:-3]}-{case[2]}")
        for n, case in enumerate(_CASES)
    ],
)
def test_a_dry_run_names_a_damaged_database_and_changes_nothing(
    persona, _no_real_stop, monkeypatch, capsys, mode, db, kind, answer
):
    ({**_KINDS, "search-index": _bad_search_index}[kind])(persona / db)
    before = _files(persona)
    monkeypatch.setattr(sys, "stdin", io.StringIO(answer))
    monkeypatch.setattr(stop_watch, "_interactive", lambda: bool(answer))

    assert _run(mode) == 1

    assert _files(persona) == before
    assert _no_real_stop == []
    said = capsys.readouterr()
    assert f"{db}: is damaged; not repaired. The app may be running on it." in said.err
    assert ("Repair the damaged files now?" in said.out) == bool(answer), "no terminal, no question"
    assert ("A yes can stop the app while a database is repaired." in said.out) == bool(answer)


@pytest.mark.parametrize(
    ("name", "state", "warned"),
    [
        ("memories.db", "damaged_database", True),
        ("kindled_link/kindled_link.db", "lost_changes", True),
        ("memory_activation_baseline.db", "damaged_database", False),
        ("reflex_arcs.json", "damaged", False),
    ],
)
def test_the_question_says_a_yes_stops_the_app_only_for_a_database_that_does(persona, monkeypatch, name, state, warned):
    found = SimpleNamespace(path=persona / name, state=state, repair=object(), copy=None)
    asked: list[str] = []
    monkeypatch.setattr(cli, "_prompt_yes_no", lambda question: asked.append(question) or False)

    cli.offer_dry_run_repairs(SimpleNamespace(notes=[], damaged=[found]), persona, ask=True)

    assert [("can stop the app" in question) for question in asked] == [warned]


@pytest.mark.parametrize(
    ("flags", "terminal"), [(["--json"], True), ([], False)], ids=["json-in-a-terminal", "no-terminal"]
)
def test_json_output_ends_with_the_line_that_names_the_damaged_database(
    persona, _no_real_stop, monkeypatch, capsys, flags, terminal
):
    """The window reads the last line of ``nell recover --dry-run --json``."""
    _bad_pages(persona / "memories.db")
    monkeypatch.setattr(sys, "stdin", io.StringIO("y\n"))
    monkeypatch.setattr(stop_watch, "_interactive", lambda: terminal)

    assert cli.main(["recover", "--persona", "bob", "--dry-run", *flags]) == 1

    out = capsys.readouterr().out
    assert json.loads(out.splitlines()[-1]) == {"kind": "DamagedReport", "damaged": ["memories.db"]}
    assert "Repair the damaged files now?" not in out and _no_real_stop == []


_STARTED, _MENDED = "the repair has been started.", "repaired."
_YES = [
    ("dream", "memories.db", "pages", _STARTED),
    ("soul-review", "crystallizations.db", "pages", _STARTED),
    ("dream", "memories.db", "index", _MENDED),
    ("dream", "hebbian.db", "index", _MENDED),
    ("soul-review", "crystallizations.db", "index", _MENDED),
    ("dream", "memories.db", "stale-table", _STARTED),
    ("soul-review", "crystallizations.db", "stale-table", _STARTED),
    ("recover", "memories.db", "search-index", _MENDED),
    ("reflex", "memories.db", "missing-wal-copy", _STARTED),
    ("recover", "memories.db", "missing-wal-copy", _STARTED),
    # the log is ahead of the empty file left in the database's place: the same open as any other finds it
    ("research", "memories.db", "empty-wal-no-copy", _STARTED),
    ("soul-review", "crystallizations.db", "empty-wal-no-copy", _MENDED),
    ("heartbeat", "hebbian.db", "noted", _STARTED),
]


@pytest.mark.parametrize(("mode", "db", "kind", "said"), _YES, ids=[f"{c[0]}-{c[1][:-3]}-{c[2]}" for c in _YES])
def test_a_yes_does_what_any_other_open_does(persona, _no_real_stop, monkeypatch, capsys, mode, db, kind, said):
    ({**_KINDS, "search-index": _bad_search_index}[kind])(persona / db)
    monkeypatch.setattr(sys, "stdin", io.StringIO("y\n"))
    monkeypatch.setattr(stop_watch, "_interactive", lambda: True)

    _run(mode)

    assert f"{db}: {said}" in capsys.readouterr().err
    note = persona / dev_constants.DAMAGE_NOTE_FILENAME
    if said == _MENDED:
        assert not note.exists() and _no_real_stop == []
        sqlite_open._checked.clear()
        sqlite_open.check_database_file(persona / db, caller="test")
    else:
        assert [call[0] for call in _no_real_stop if call[0] == "spawn"] == ["spawn"]
        pair = list(sqlite_open.PAIR_DATABASES)
        expected = pair if db in pair else [db]
        assert json.loads(note.read_text(encoding="utf-8"))["databases"] == expected


def test_a_yes_that_cannot_open_the_database_says_so_and_starts_nothing(persona, _no_real_stop, monkeypatch, capsys):
    _bad_pages(persona / "memories.db")

    def held(conn, db_path, **kwargs):
        raise BrainIntegrityError(str(db_path), "database is locked") from sqlite3.OperationalError("database is locked")

    def yes(question: str) -> bool:
        monkeypatch.setattr(sqlite_open, "check_integrity", held)  # someone else holds it by now
        return True

    monkeypatch.setattr(cli, "_prompt_yes_no", yes)
    monkeypatch.setattr(stop_watch, "_interactive", lambda: True)

    _run("reflex")

    assert "memories.db: could not be repaired" in capsys.readouterr().err
    assert not (persona / dev_constants.DAMAGE_NOTE_FILENAME).exists() and _no_real_stop == []
