"""#838 step 34 (spec 8.11, 8.12; A-51, A-59, A-60, A-63): the salvage of a damaged database that has no verified copy.

Synthetic persona "bob" only. The "program" reading uses the machine's own ``sqlite3`` in the place of the bundled one (the
pinned 3.55.0 is checked by the build that ships it) and is skipped where there is none with ``.recover``. The repair's
``sleep`` is replaced: it is where the test is the user, so no test waits.
"""

from __future__ import annotations

import contextlib
import errno
import json
import os
import re
import shutil
import sqlite3
import struct
import subprocess
import sys
from collections.abc import Callable, Iterator
from contextlib import closing
from datetime import UTC, datetime, timedelta
from functools import partial
from pathlib import Path
from unittest.mock import Mock

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from brain import dev_constants
from brain.attunement import store as patterns
from brain.attunement.schemas import LearnedPattern
from brain.bridge import daemon, db_repair, stop_everything
from brain.engines import dedup_sweep
from brain.forgetting import graveyard
from brain.forgetting.salience import SalienceInputs
from brain.health import damage_note, db_copy, question_notice
from brain.health.anomaly import BrainIntegrityError
from brain.kindled_link.gate import GateDecision
from brain.kindled_link.identity import KindledIdentity
from brain.kindled_link.protocol import sign_envelope
from brain.kindled_link.session import complete_session, on_session_open, open_session
from brain.kindled_link.store import KindledLinkStore
from brain.kindled_link.tick import run_kindled_link_tick
from brain.memory import db_health, known_names
from brain.memory.clustering import run_clustering_pass
from brain.memory.embeddings import resolve_embedding_model_id
from brain.memory.hebbian import MAX_WEIGHT, HebbianMatrix
from brain.memory.store import Memory, MemoryStore
from brain.recovery import engine as recovery
from brain.recovery.source_reader import read_source_edges, read_source_memories
from brain.soul.store import SoulStore
from brain.utils import log_throttle, sqlite_open
from brain.utils.damaged_files import UNTIL_DAY_PATTERN
from brain.utils.time import parse_filename_safe_timestamp
from brain.works.store import WorksStore
from tests.unit.brain.bridge.test_db_repair_838 import _edit_record

PAIR = ["memories.db", "hebbian.db"]
NOTE = dev_constants.DAMAGE_NOTE_FILENAME
GARBAGE = b"not a database " * 400


def _program_with_recover() -> str | None:
    """The first ``sqlite3`` on PATH whose ``.recover`` runs. The very first may be built without it: on GitHub's macOS it
    is the Android SDK's, ahead of the system's."""
    for folder in os.environ.get("PATH", "").split(os.pathsep):
        found = shutil.which("sqlite3", path=folder)
        if found is None:
            continue
        done = subprocess.run(
            [found, ":memory:", ".recover"], stdin=subprocess.DEVNULL, capture_output=True, timeout=60, check=False
        )
        if done.returncode == 0:
            return found
    return None


SQLITE3 = _program_with_recover()
_HAS_PROGRAM = pytest.mark.skipif(SQLITE3 is None, reason="no sqlite3 program with .recover on PATH")
READINGS = [pytest.param("program", marks=_HAS_PROGRAM), "python"]


class Killed(BaseException):
    """Stands for the repair process being killed: nothing in the repair may catch it."""


@pytest.fixture(autouse=True)
def _no_bundled_program(monkeypatch):
    """What ``bundled_sqlite3`` finds beside the test's interpreter is not the test's business."""
    monkeypatch.setattr(sqlite_open, "bundled_sqlite3", lambda: None, raising=False)


@pytest.fixture
def persona(tmp_path, monkeypatch) -> Path:
    monkeypatch.setenv("KINDLED_HOME", str(tmp_path))
    monkeypatch.setattr(log_throttle, "_last", {})
    folder = tmp_path / "personas" / "bob"
    folder.mkdir(parents=True)
    return folder


@pytest.fixture
def starts(monkeypatch) -> list:
    calls: list = []
    monkeypatch.setattr(daemon, "cmd_start", lambda args, **kwargs: calls.append(args.persona) or 0)
    return calls


def _use(monkeypatch, reading: str) -> None:
    if reading == "program":
        monkeypatch.setattr(sqlite_open, "bundled_sqlite3", lambda: Path(SQLITE3), raising=False)


def _new_process() -> None:
    sqlite_open._repair_process = False
    sqlite_open._checked.clear()
    stop_everything._spawned.clear()
    db_health._reset_for_tests()
    log_throttle._last.clear()


def _query(db: Path, sql: str) -> list:
    with closing(sqlite3.connect(db)) as conn:
        return conn.execute(sql).fetchall()


def _run(db: Path, *statements: str) -> None:
    with closing(sqlite3.connect(db)) as conn, conn:
        for statement in statements:
            conn.execute(statement)


def _overwrite(db: Path, page: int) -> None:
    with db.open("r+b") as fh:
        fh.seek(4096 * page)
        fh.write(b"\xff" * 4096)


def _bad_index(db: Path, index: str) -> None:
    """Damage that fails the check and costs no row: the root page of an index is overwritten."""
    [(root,)] = _query(db, f"SELECT rootpage FROM sqlite_master WHERE name = '{index}'")
    for suffix in ("-wal", "-shm"):
        assert not db.with_name(db.name + suffix).exists()
    _overwrite(db, root - 1)


# ---- what is read ------------------------------------------------------------------------------------------------------------


def _numbered(path: Path) -> list:
    """A database of the shape of the measured test (``test-sqlite-cli-recover``): a table and an index, many pages."""
    _run(path, "CREATE TABLE m(id INTEGER PRIMARY KEY, txt TEXT)", "CREATE INDEX mi ON m(txt)")
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.executemany("INSERT INTO m VALUES (?, ?)", [(i, f"row {i:05d} " + "é" * 40) for i in range(3000)])
    return _query(path, "SELECT * FROM m NOT INDEXED ORDER BY id")


def _index_garbage(db: Path) -> None:
    _bad_index(db, "mi")


def _table_page(db: Path) -> None:
    offset = db.read_bytes().index(b"row 00500 ")  # the first copy is the table's
    _overwrite(db, offset // 4096)


def _header17(db: Path) -> None:
    with db.open("r+b") as fh:
        fh.write(b"garbage garbage!!")


def _half(db: Path) -> None:
    os.truncate(db, db.stat().st_size // 2)


@pytest.mark.large_grid(reason="A-51: each of the four damage patterns with each of the two readings", ids=8)
@pytest.mark.parametrize("reading", READINGS)
@pytest.mark.parametrize(
    "damage", [_index_garbage, _table_page, _header17, _half], ids=["index", "table-page", "header", "half"]
)
def test_the_rows_that_come_back_are_the_original_s(tmp_path, monkeypatch, damage, reading):
    _use(monkeypatch, reading)
    source = tmp_path / "rows.db"
    original = _numbered(source)
    damage(source)
    damaged = source.read_bytes()
    workdir = tmp_path / "work"
    workdir.mkdir()

    out = sqlite_open.salvage_database(source, workdir)

    assert source.read_bytes() == damaged, "only copies are opened"
    if out is None:
        assert reading == "python" and damage is _header17, "the figures of appendix N, 8.11"
        return
    rows = _query(out, "SELECT * FROM m ORDER BY id")
    assert set(rows) <= set(original), "no row is altered or made up"
    if damage in (_index_garbage, _header17):
        assert rows == original
    else:
        assert len(rows) > (1000 if reading == "program" else 100)
    assert _query(out, "PRAGMA integrity_check") == [("ok",)]


_STAND_IN = pytest.mark.skipif(sys.platform == "win32", reason="the stand-in program is a shell script")


def _stand_in(folder: Path, does: str) -> Path:
    program = folder / "stand-in-sqlite3"
    program.write_text(f"#!/bin/sh\n{does}\n", encoding="utf-8")
    program.chmod(0o755)
    return program


# why the program is said not to have finished (build answer B58); None: it is not said that way
@pytest.mark.parametrize(
    ("program", "why"),
    [
        pytest.param("not-a-program", None, id="will-not-start"),
        pytest.param(sys.executable, None, id="exits-with-an-error"),
        pytest.param("timeout", "it took longer than 0 minutes", id="time-limit", marks=_HAS_PROGRAM),
        pytest.param("page-cap", "it produced too much data", id="page-cap", marks=_HAS_PROGRAM),
        pytest.param("kill -9 $$", "it was stopped", id="killed", marks=_STAND_IN),
        pytest.param("kill -11 $$", "it was stopped", id="crashed", marks=_STAND_IN),
    ],
)
def test_a_program_that_cannot_be_used_leaves_python_s_reading(tmp_path, monkeypatch, program, why):
    if program.startswith("kill"):
        program = _stand_in(tmp_path, program)
    elif program == "timeout":
        program = SQLITE3
        monkeypatch.setattr(dev_constants, "SALVAGE_PROGRAM_TIMEOUT_S", 0.0)
    elif program == "page-cap":  # its load stops at the cap
        program = SQLITE3
        monkeypatch.setattr(dev_constants, "SALVAGE_PROGRAM_CAP_MULTIPLE", 0)
        monkeypatch.setattr(dev_constants, "SALVAGE_PROGRAM_CAP_FLOOR_BYTES", 16 * 4096)
    elif program == "not-a-program":
        program = tmp_path / "sqlite3"
        program.write_text("no program", encoding="utf-8")
    monkeypatch.setattr(sqlite_open, "bundled_sqlite3", lambda: Path(program))
    source = tmp_path / "rows.db"
    original = _numbered(source)
    _index_garbage(source)
    workdir = tmp_path / "work"
    workdir.mkdir()

    stopped: list = []

    assert _query(sqlite_open.salvage_database(source, workdir, stopped=stopped), "SELECT * FROM m ORDER BY id") == original
    assert stopped == ([why] if why else [])


@_STAND_IN
@pytest.mark.parametrize("spoil", [None, "memories.db"], ids=["asked", "cannot-be-read"])
def test_a_program_that_did_not_finish_is_said_in_the_question_or_the_notice(
    persona, starts, _no_real_stop, monkeypatch, tmp_path, spoil
):
    _pair(persona)
    if not spoil:  # an hourly copy that is damaged too: it is read by the same program
        _copies(persona)
        _bad_index(persona / "memories.db.bak1", "idx_memories_domain")
    _bad_index(persona / "memories.db", "idx_memories_domain")
    if spoil:
        _garbage(spoil)(persona)
    program = _stand_in(tmp_path, "kill -9 $$")
    monkeypatch.setattr(sqlite_open, "bundled_sqlite3", lambda: program)
    _write_note(persona)

    with contextlib.suppress(Killed):
        db_repair.run_repair(persona, sleep=_user())

    words = _note(persona)["words"]
    assert _note(persona)["state"] == ("cannot_be_read_or_fixed" if spoil else "salvage_question")
    for read in ("memories.db", *([] if spoil else ["the hourly copy of memories.db"])):
        assert f"The database recovery program did not finish on {read} (it was stopped)." in words


def test_a_salvage_whose_last_step_fails_is_not_asked_again(persona, starts, _no_real_stop, monkeypatch):
    _pair(persona)
    _bad_index(persona / "hebbian.db", "idx_hebbian_a")
    _write_note(persona)
    real, failures = damage_note.remove_note, [PermissionError("held")]

    def remove(folder):
        if failures:
            raise failures.pop()
        real(folder)

    monkeypatch.setattr(damage_note, "remove_note", remove)

    db_repair.run_repair(persona, sleep=_user(lambda: _press(persona, "yes", 1), lambda: None))

    assert _note(persona) is None and starts == ["bob"]
    assert _actions(persona, "salvage_offered") == sorted(PAIR) and len(_kept(persona, "memories.db")) == 1


@pytest.mark.parametrize("reading", READINGS)
def test_a_damaged_search_index_and_text_that_is_not_utf8_cost_no_work(tmp_path, monkeypatch, reading):
    _use(monkeypatch, reading)
    source = tmp_path / "rows.db"
    WorksStore(source).close()
    with closing(sqlite3.connect(source)) as conn, conn:
        for i in range(30):
            conn.execute(
                "INSERT INTO works (id, title, type, created_at, content_path, word_count) VALUES (?, ?, 't', 'now', 'p', 1)",
                (f"w{i}", f"title {i}"),
            )
            conn.execute("INSERT INTO works_fts VALUES (?, ?, 's', 'a lantern in the fog')", (f"w{i}", f"title {i}"))
        conn.execute("UPDATE works SET title = CAST(x'6f6bff' AS TEXT) WHERE id = 'w1'")
    _run(source, "UPDATE works_fts_data SET block = x'ffffffffffffffff' WHERE id > 10")  # once the index is written
    assert _query(source, "PRAGMA integrity_check") != [("ok",)]
    version = _query(source, "PRAGMA user_version")
    workdir = tmp_path / "work"
    workdir.mkdir()

    out = sqlite_open.salvage_database(source, workdir)

    assert len(_query(out, "SELECT id FROM works_fts WHERE works_fts MATCH 'lantern'")) == 30
    assert _query(out, "SELECT title FROM works WHERE id = 'w1'") == [("ok\ufffd",)]
    assert _query(out, "PRAGMA user_version") == version


@_HAS_PROGRAM
def test_the_persona_s_path_reaches_the_program_as_data(tmp_path, monkeypatch):
    _use(monkeypatch, "program")
    quote = "" if os.name == "nt" else '"'
    folder = tmp_path / f"-rf 'a b' {quote}ünï;$(x)"
    (folder / "work").mkdir(parents=True)
    source = folder / "rows.db"
    original = _numbered(source)
    _header17(source)  # Python reads nothing of this: the rows can only be the program's

    out = sqlite_open.salvage_database(source, folder / "work")

    assert _query(out, "SELECT * FROM m ORDER BY id") == original


def test_a_full_disk_is_not_taken_for_an_unreadable_database(tmp_path, monkeypatch):
    source = tmp_path / "rows.db"
    source.write_bytes(GARBAGE)
    (tmp_path / "work").mkdir()
    monkeypatch.setattr(sqlite_open.shutil, "disk_usage", lambda path: shutil._ntuple_diskusage(1, 1, 0))

    with pytest.raises(OSError, match="free space"):
        sqlite_open.salvage_database(source, tmp_path / "work")


def _spoil_pages(db: Path, marks: list[bytes]) -> bytes:
    """Overwrite the table leaf page (first byte 13) that holds each of ``marks``; the pages as they were."""
    data = db.read_bytes()
    lost = b""
    for mark in marks:
        pages = (data[start : start + 4096] for start in range(0, len(data), 4096))
        [page] = [number for number, page in enumerate(pages) if page[0] == 13 and mark in page]
        lost += data[4096 * page : 4096 * (page + 1)]
        _overwrite(db, page)
    return lost


@pytest.mark.large_grid(reason="#881 step 34b: a bad page near either end and in the middle, with each reading", ids=8)
@pytest.mark.parametrize("reading", READINGS)
@pytest.mark.parametrize(
    ("indexed", "bad"),
    [(True, [60]), (True, [1500]), (True, [2940]), (False, [900, 2100])],
    ids=["2-percent", "50-percent", "98-percent", "two-pages-no-index"],
)
def test_a_bad_page_costs_only_its_own_rows(tmp_path, monkeypatch, reading, indexed, bad):
    _use(monkeypatch, reading)
    source = tmp_path / "rows.db"
    original = _numbered(source)
    if not indexed:
        _run(source, "DROP INDEX mi")
        _run(source, "VACUUM")
    lost = _spoil_pages(source, [f"row {row:05d} ".encode() for row in bad])
    (tmp_path / "work").mkdir()

    out = sqlite_open.salvage_database(source, tmp_path / "work")

    kept = [row for row in original if row[1].encode() not in lost]
    assert len(original) - len(kept) < 200 * len(bad)
    assert _query(out, "SELECT * FROM m ORDER BY id") == kept, "the same rows with and without the program"


def _leaves(db: Path, rows: int) -> list[list[int]]:
    """The row numbers on each table leaf page of ``m``, in order: read page by page from the file itself."""
    data, leaves = db.read_bytes(), []
    for start in range(4096, len(data), 4096):  # not the first page, which holds the schema
        page = data[start : start + 4096]
        if page[0] == 13:
            leaves.append([row for row in range(rows) if f"row {row:05d} ".encode() in page])
    return sorted(leaf for leaf in leaves if leaf)


@pytest.mark.parametrize("bad", ["first-and-last", "first-and-the-one-with-row-2047", "around-a-short-run"])
def test_the_reader_goes_on_past_two_bad_pages(tmp_path, bad):
    """Without the program and with no index: two bad pages cost only their own rows."""
    source = tmp_path / "rows.db"
    _numbered(source)
    _run(source, "DROP INDEX mi", "UPDATE m SET txt = txt || printf('%.1500c', 'x') WHERE id BETWEEN 1500 AND 1503")
    _run(source, "VACUUM")
    original = _query(source, "SELECT * FROM m ORDER BY id")
    leaves = _leaves(source, 3000)
    if bad == "first-and-last":
        pair = leaves[0], leaves[-1]
    elif bad == "first-and-the-one-with-row-2047":
        pair = leaves[0], next(leaf for leaf in leaves if 2047 in leaf)
    else:  # a page of a few long rows between two pages of many short ones
        short = next(i for i, leaf in enumerate(leaves) if len(leaf) < 5 and len(leaves[i - 1]) > 20)
        after = next(i for i in range(short + 1, len(leaves)) if len(leaves[i]) > 4)
        assert sum(map(len, leaves[short:after])) < len(leaves[short - 1])
        pair = leaves[short - 1], leaves[after]
    lost = _spoil_pages(source, [f"row {leaf[0]:05d} ".encode() for leaf in pair])
    (tmp_path / "work").mkdir()

    out = sqlite_open.salvage_database(source, tmp_path / "work")

    assert _query(out, "SELECT * FROM m ORDER BY id") == [row for row in original if row[1].encode() not in lost]


# ---- a damaged number or key (#881 step 34e) --------------------------------------------------------------------------------


def _tree(data: bytes, root: int) -> tuple[list[int], list[int]]:
    """(interior pages, leaf pages in key order) of the table b-tree whose root page is ``root``."""
    if data[4096 * (root - 1)] != 5:
        return [], [root]
    inner, leaves = [root], []
    right = int.from_bytes(data[4096 * (root - 1) + 8 : 4096 * (root - 1) + 12], "big")
    for child in [*(int.from_bytes(data[at : at + 4], "big") for at in _cells(data, root)), right]:
        below, ends = _tree(data, child)
        inner += below
        leaves += ends
    return inner, leaves


def _cells(data: bytes, page: int) -> list[int]:
    base = 4096 * (page - 1)
    start = base + (12 if data[base] == 5 else 8)
    count = int.from_bytes(data[base + 3 : base + 5], "big")
    return [base + int.from_bytes(data[start + 2 * i : start + 2 * i + 2], "big") for i in range(count)]


def _number_at(data: bytes, page: int, cell: int) -> tuple[int, int, int]:
    """(where, how many bytes, the value) of the row number or separator key in a cell of ``page``."""
    at = _cells(data, page)[cell]
    if data[4096 * (page - 1)] == 5:
        at += 4  # the child pointer
    else:
        while data[at] & 0x80:  # the length of the row
            at += 1
        at += 1
    value, length = 0, 0
    while True:
        value = value << 7 | data[at + length] & 0x7F
        length += 1
        if not data[at + length - 1] & 0x80:
            return at, length, value


def _set_number(data: bytearray, page: int, cell: int, value: int) -> None:
    at, length, _ = _number_at(data, page, cell)
    assert value < 128**length
    for i in range(length):
        data[at + i] = value >> 7 * (length - 1 - i) & 0x7F | (0x80 if i < length - 1 else 0)


def _keyed(path: Path, count: int = 3000, size: int = 1900, indexed: bool = True) -> list[str]:
    """A table whose key is not its row number, as ``memories`` is; two rows to a page, so the tree is three levels deep."""
    _run(path, "CREATE TABLE m(k TEXT PRIMARY KEY, txt TEXT)" if indexed else "CREATE TABLE m(k TEXT, txt TEXT)")
    texts = [f"row {i:05d} " + "x" * size for i in range(1, count + 1)]
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.executemany("INSERT INTO m VALUES (?, ?)", [(text[:9], text) for text in texts])
    return texts


def _damage(path: Path, spoil: Callable[[bytearray, list[int], list[int]], set[str]]) -> set[str]:
    """Let ``spoil`` change the table's pages; the texts it says are lost with their pages."""
    [(root,)] = _query(path, "SELECT rootpage FROM sqlite_master WHERE name = 'm'")
    data = bytearray(path.read_bytes())
    lost = spoil(data, *_tree(bytes(data), root))
    path.write_bytes(data)
    return lost


def _ruin(data: bytearray, page: int) -> set[str]:
    """Ruin ``page`` and give the texts its rows held. Only the start of each live cell is read: a SQLite that does not zero
    what it frees leaves old copies of rows, which live elsewhere now, in the rest of the page."""
    found = (re.search(rb"(row \d{5} )x", data[at : at + 40]) for at in _cells(data, page))
    lost = {match[1].decode() for match in found if match}
    data[4096 * (page - 1) : 4096 * page] = b"\xff" * 4096
    return lost


def _read(path: Path, most: int = 100) -> tuple[list[str], int]:
    """(the first ten characters of each text the reader gives, the faults it told); a walk that does not end fails here."""
    faults: list[Exception] = []

    def fault(exc: Exception) -> None:
        faults.append(exc)
        assert len(faults) <= most, f"the walk does not end: {exc}"

    with closing(sqlite3.connect(path)) as conn:
        return [row[1][:10] for row in sqlite_open.readable_rows(conn, "m", fault)], len(faults)


def _names(texts: list[str]) -> list[str]:
    return [text[:10] for text in texts]


@pytest.mark.parametrize("indexed", [True, False], ids=["indexed", "no-index-and-a-high-number-earlier"])
def test_the_reader_ends_after_a_row_number_that_reads_small(tmp_path, indexed):
    """The number before a page that cannot be read says 5: the reading goes on behind that page, never back."""
    path = tmp_path / "m.db"
    texts = _keyed(path, size=150, indexed=indexed)

    def spoil(data, inner, leaves):
        if not indexed:
            _set_number(data, leaves[10], 4, 16000)
        _set_number(data, leaves[-10], -1, 5)
        return _ruin(data, leaves[-9])

    lost = _damage(path, spoil)

    rows, faults = _read(path)  # a few per row of the ruined page at most: a walk that goes back tells far more

    assert sorted(rows) == [name for name in _names(texts) if name not in lost]
    assert lost and faults


def _root_key(data, inner, leaves):
    _set_number(data, inner[0], 0, _number_at(data, inner[0], 0)[2] - 40)
    return set()


def _several_keys(data, inner, leaves):
    assert len(inner) > 3, "three levels"
    for page in inner[1:4]:
        _set_number(data, page, 5, _number_at(data, page, 5)[2] - 1)
    return set()


def _keys_and_a_leaf(data, inner, leaves):
    """The scan stops at the ruined leaf, early on, and the fetch is sent wrong by the keys: neither gives it all."""
    lost = _ruin(data, leaves[20])
    _set_number(data, inner[1], 5, _number_at(data, inner[1], 5)[2] - 1)
    _set_number(data, inner[3], 5, _number_at(data, inner[3], 5)[2] - 1)
    return lost


def _numbers_that_send_a_seek_back(data, inner, leaves):
    """The numbers before a ruined leaf read small, so the reading seeks from far back; there one seek hands out a number
    below the one it was asked for, which must not send the reading further back."""
    lost = _ruin(data, leaves[8])
    for leaf, cell, value in ((5, -1, 5), (6, 0, 7), (7, 0, 3), (7, 1, 3)):
        _set_number(data, leaves[leaf], cell, value)
    return lost


@pytest.mark.parametrize(
    "spoil",
    [_root_key, _several_keys, _keys_and_a_leaf, _numbers_that_send_a_seek_back],
    ids=["root", "several-pages", "and-a-leaf", "a-seek-sent-back"],
)
def test_every_row_a_scan_or_a_fetch_can_read_is_given_once(tmp_path, spoil):
    path = tmp_path / "m.db"
    texts = _keyed(path)
    lost = _damage(path, spoil)

    rows, faults = _read(path)

    assert sorted(rows) == [name for name in _names(texts) if name not in lost]
    assert bool(faults) == bool(lost), "a row that the scan read is not told as not read"


def test_row_numbers_at_the_top_of_the_range_do_not_overflow(tmp_path):
    path = tmp_path / "m.db"
    texts = _keyed(path, size=150)
    _run(path, f"UPDATE m SET rowid = rowid + {2**62}")

    def spoil(data, inner, leaves):
        at, length, _ = _number_at(data, leaves[30], -1)
        assert length == 9
        data[at : at + 9] = b"\xbf" + b"\xff" * 8  # 2**63 - 1
        return _ruin(data, leaves[31])

    lost = _damage(path, spoil)

    rows, _ = _read(path)

    assert sorted(rows) == [name for name in _names(texts) if name not in lost]


@pytest.mark.parametrize("damage", ["cell-lost", "index-only"])
def test_a_row_that_is_listed_and_not_found_is_said(tmp_path, damage):
    """A lost cell hides a page from the scan without any error; a damaged index alone costs no row."""
    path = tmp_path / "rows.db"
    texts = _keyed(path, size=150)
    if damage == "cell-lost":

        def spoil(data, inner, leaves):
            base = 4096 * (inner[0] - 1)
            data[base + 3 : base + 5] = (len(_cells(data, inner[0])) - 1).to_bytes(2, "big")
            return set()

        _damage(path, spoil)
    else:
        _bad_index(path, "sqlite_autoindex_m_1")
    (tmp_path / "work").mkdir()
    in_part: list[str] = []

    out = sqlite_open.salvage_database(path, tmp_path / "work", in_part=in_part)

    kept = _query(out, "SELECT COUNT(*) FROM m")[0][0]
    if damage == "cell-lost":
        assert kept < len(texts) and in_part == ["rows.db"]
    else:
        assert kept == len(texts) and in_part == []


@pytest.mark.parametrize("value", [5, 900], ids=["reads-low", "reads-high"])
def test_two_rows_under_one_number_are_both_salvaged(tmp_path, value):
    path = tmp_path / "rows.db"
    texts = _keyed(path, size=150)
    before = {text[:10]: number for number, text in _query(path, "SELECT rowid, txt FROM m")}

    def spoil(data, inner, leaves):
        page = next(leaf for leaf in leaves if _number_at(data, leaf, 0)[2] > 300)
        _set_number(data, page, 1, value)
        return set()

    _damage(path, spoil)
    (tmp_path / "work").mkdir()

    out = sqlite_open.salvage_database(path, tmp_path / "work")

    after = {text[:10]: number for number, text in _query(out, "SELECT rowid, txt FROM m")}
    assert sorted(after) == _names(texts)
    moved = [name for name in before if after[name] != before[name]]
    assert len(moved) <= 2, "no other row is pushed off its number"


def test_the_add_back_reads_all_past_a_damaged_key(tmp_path):
    with closing(MemoryStore(tmp_path / "memories.db")) as store:
        for i in range(200):
            store.create(Memory.create_new(content=f"memory {i} " + "x" * 300, memory_type="event", domain="d"))
    _run(tmp_path / "memories.db", "PRAGMA journal_mode=DELETE")
    [(root,)] = _query(tmp_path / "memories.db", "SELECT rootpage FROM sqlite_master WHERE name = 'memories'")
    data = bytearray((tmp_path / "memories.db").read_bytes())
    inner, _ = _tree(bytes(data), root)
    _set_number(data, inner[0], 2, _number_at(data, inner[0], 2)[2] - 3)
    (tmp_path / "memories.db").write_bytes(data)
    _new_process()
    unread: list[str] = []

    memories = read_source_memories(tmp_path, unread=unread)

    assert len(memories) == 200 and unread == []


def test_the_add_back_reads_the_links_behind_a_bad_page(tmp_path):
    HebbianMatrix(tmp_path / "hebbian.db").close()
    with closing(sqlite3.connect(tmp_path / "hebbian.db")) as conn, conn:
        conn.executemany(
            "INSERT INTO hebbian_edges (memory_a, memory_b, weight) VALUES (?, ?, 1.25)",
            [(f"a{i:05d}", f"b{i:05d}") for i in range(3000)],
        )
    lost = _spoil_pages(tmp_path / "hebbian.db", [b"a00100b00100" + struct.pack(">d", 1.25)])
    _new_process()
    unread: list[str] = []

    links = sorted(a for a, _, _ in read_source_edges(tmp_path, unread=unread))

    assert links == [f"a{i:05d}" for i in range(3000) if f"a{i:05d}b{i:05d}".encode() not in lost]
    assert 2800 < len(links) < 3000 and unread


# ---- the repair --------------------------------------------------------------------------------------------------------------


def _pair(persona: Path, links: bool = True) -> None:
    """A persona with memories and links and no copy of them."""
    with closing(MemoryStore(persona / "memories.db")) as store:
        ids = [store.create(Memory.create_new(content=f"memory {i}", memory_type="event", domain="d")) for i in range(5)]
    with closing(HebbianMatrix(persona / "hebbian.db")) as matrix:
        if links:
            for a, b in zip(ids, ids[1:], strict=False):
                matrix.strengthen(a, b, delta=0.5)
    _new_process()


def _content(persona: Path) -> tuple[list, list]:
    return (
        _query(persona / "memories.db", "SELECT id, content, rowid FROM memories NOT INDEXED ORDER BY id"),
        _query(persona / "hebbian.db", "SELECT memory_a, memory_b, weight FROM hebbian_edges NOT INDEXED ORDER BY 1, 2"),
    )


def _bytes(persona: Path, names: list[str] = PAIR) -> dict[str, bytes]:
    return {name: (persona / name).read_bytes() for name in names}


def _write_note(persona: Path, databases: list[str] = PAIR) -> None:
    damage_note.write_note(persona, list(databases), "test")


def _note(persona: Path) -> dict | None:
    path = persona / NOTE
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _kept(persona: Path, name: str) -> list[Path]:
    return sorted((persona / dev_constants.DAMAGED_FILES_DIRNAME).glob(f"*/{name}"))


def _actions(persona: Path, action: str) -> list[str]:
    log = persona / dev_constants.HEARTBEAT_LOG_NAME
    rows = [a for line in log.read_text(encoding="utf-8").splitlines() for a in json.loads(line)["anomalies"]]
    return sorted(r["file"] for r in rows if r["action"] == action)


def _press(persona: Path, answer: str, stamp: int, question: str = "salvage") -> Path:
    path = persona / f"question_request_{stamp:013d}.json"
    path.write_text(json.dumps({"question": question, "answer": answer, "files": [NOTE]}), encoding="utf-8")
    return path


def _user(*steps: Callable[[], object]) -> Callable[[float], None]:
    """The repair's ``sleep``: each wait is the user's next step; a wait past the last one is a kill."""
    left = list(steps)

    def sleep(seconds: float) -> None:
        if not left:
            raise Killed
        left.pop(0)()

    return sleep


@pytest.mark.parametrize("reading", READINGS)
def test_nothing_changes_before_the_yes_and_the_yes_swaps_the_pair(persona, starts, _no_real_stop, monkeypatch, reading):
    _use(monkeypatch, reading)
    _pair(persona)
    original = _content(persona)
    _run(  # rows that damage altered: a link to no memory, and weights outside the range
        persona / "hebbian.db",
        "INSERT INTO hebbian_edges (memory_a, memory_b, weight) SELECT 'gone', memory_b, 1.0 FROM hebbian_edges LIMIT 1",
        "INSERT INTO hebbian_edges (memory_a, memory_b, weight) SELECT memory_a, 'zz', 1.0 FROM hebbian_edges LIMIT 1",
        "UPDATE hebbian_edges SET weight = 99 WHERE rowid = 1",
        "UPDATE hebbian_edges SET weight = -3 WHERE rowid = 2",
        "UPDATE hebbian_edges SET weight = 'junk' WHERE rowid = 3",
    )
    altered = {tuple(row[:2]): row[2] for row in _query(persona / "hebbian.db", "SELECT * FROM hebbian_edges WHERE rowid < 4")}
    held = {99: MAX_WEIGHT, -3: 0}  # a weight that is no number is a damaged value: with no copy the link is left out
    wanted = [
        (a, b, held[altered[(a, b)]] if (a, b) in altered else w)
        for a, b, w in original[1]
        if altered.get((a, b)) != "junk"
    ]
    _bad_index(persona / "hebbian.db", "idx_hebbian_a")
    before = _bytes(persona)
    for name in PAIR:
        (persona / f"{name}.bak2").write_bytes(b"an older copy")
    other = _press(persona, "yes", 1, question="replace")
    _write_note(persona)
    seen: list = []

    def look(answer: str | None) -> Callable[[], None]:
        def step() -> None:
            assert _bytes(persona) == before and not _kept(persona, "memories.db"), "nothing before the yes"
            seen.append((_note(persona)["state"], _note(persona)["words"]))
            assert "A question is waiting for your answer in the app's window" in damage_note.refusal_words(persona)
            assert not list(persona.glob("question_request_0000000000002.json")), "a no is taken"
            if answer:
                _press(persona, answer, 2 if answer == "no" else 3)

        return step

    db_repair.run_repair(persona, sleep=_user(look("no"), lambda: None, look("yes")))

    assert [state for state, _ in seen] == ["salvage_question"] * 2
    assert "5 memories" in seen[0][1] and "3 links" in seen[0][1] and "cannot be fully trusted" in seen[0][1]
    assert "1 entry could be read but not kept." in seen[0][1]
    assert "If you say no, nothing is changed and the app stays stopped." in seen[0][1] and "for 14 days" in seen[0][1]
    assert _note(persona) is None and starts == ["bob"] and other.exists()
    assert [p.name for p in persona.glob("question_request*")] == [other.name]
    assert _content(persona) == (original[0], wanted)
    assert [_kept(persona, name)[0].read_bytes() for name in PAIR] == [before[name] for name in PAIR]
    for name in PAIR:  # an older copy is kept aside too, and stays where it is
        assert _kept(persona, f"{name}.bak2")[0].read_bytes() == (persona / f"{name}.bak2").read_bytes() == b"an older copy"
    # no log is replayed: both are kept aside, to be made anew
    assert all(_kept(persona, f"change_log/{name}_changes.db") for name in ("memories", "hebbian"))
    assert not (persona / dev_constants.SALVAGE_DIRNAME).exists()
    assert _actions(persona, "salvage_offered") == _actions(persona, "salvage_agreed") == sorted(PAIR)
    record = json.loads((persona / dev_constants.DB_PAIR_RECORD_FILENAME).read_text(encoding="utf-8"))
    assert {name: entry["size"] for name, entry in record.items()} == {n: (persona / n).stat().st_size for n in PAIR}
    _new_process()
    with closing(MemoryStore(persona / "memories.db")) as store:
        store.create(Memory.create_new(content="after", memory_type="event", domain="d"))
    HebbianMatrix(persona / "hebbian.db").close()
    assert _note(persona) is None, "the next open finds no damage"


@pytest.mark.parametrize("pressed", ["while-it-was-dead", "before-the-question"])
def test_an_interrupted_salvage_starts_over_and_takes_only_an_answer_to_its_words(persona, starts, _no_real_stop, pressed):
    _pair(persona)
    _bad_index(persona / "hebbian.db", "idx_hebbian_a")
    before = _bytes(persona)
    _write_note(persona)
    if pressed == "before-the-question":
        _press(persona, "yes", 1)  # an old press: nothing has been shown yet
    with pytest.raises(Killed):
        db_repair.run_repair(persona, sleep=_user())
    assert _bytes(persona) == before and _note(persona)["state"] == "salvage_question"
    if pressed == "while-it-was-dead":
        _press(persona, "yes", 2)
    _new_process()

    if pressed == "before-the-question":
        with pytest.raises(Killed):
            db_repair.run_repair(persona, sleep=_user())
        assert _bytes(persona) == before and not list(persona.glob("question_request*"))
    else:
        db_repair.run_repair(persona, sleep=_user())
        assert _note(persona) is None and starts == ["bob"]


def _garbage(name: str) -> Callable[[Path], None]:
    def spoil(persona: Path) -> None:
        (persona / name).write_bytes(GARBAGE)

    return spoil


def _no_memories_table(persona: Path) -> None:
    """A database that reads, but of which the memories are not part: a yes would start the kindled with none."""
    (persona / "memories.db").unlink()
    _run(persona / "memories.db", "CREATE TABLE lost_and_found(x)", "CREATE TABLE calibration_log(x)")


def test_a_link_id_that_is_not_utf8_is_dropped_and_stops_nothing(persona):
    _pair(persona)
    _run(
        persona / "hebbian.db",
        "INSERT INTO hebbian_edges (memory_a, memory_b, weight) VALUES (CAST(x'ff' AS TEXT), 'zz', 1.0)",
    )

    sqlite_open.keep_existing_links(persona / "memories.db", persona / "hebbian.db")

    assert _query(persona / "hebbian.db", "SELECT COUNT(*) FROM hebbian_edges") == [(4,)]


@pytest.mark.parametrize(
    ("spoil", "lost"),
    [
        pytest.param(_no_memories_table, "memories.db", id="no-memories-table"),
        pytest.param(_garbage("memories.db"), "memories.db", id="memories"),
        pytest.param(_garbage("hebbian.db"), "hebbian.db", id="hebbian"),
        pytest.param(lambda p: (p / "memories.db").unlink(), "memories.db", id="memories-gone"),
    ],
)
def test_a_pair_with_one_member_that_cannot_be_read_is_left_whole(persona, starts, _no_real_stop, spoil, lost):
    _pair(persona)
    good = _bytes(persona)
    spoil(persona)
    before = {name: (persona / name).read_bytes() if (persona / name).exists() else None for name in PAIR}
    _write_note(persona)

    db_repair.run_repair(persona, sleep=_user())  # nothing is asked, and no timer: the repair ends

    assert {name: (persona / name).read_bytes() if (persona / name).exists() else None for name in PAIR} == before
    note = _note(persona)
    assert note["state"] == "cannot_be_read_or_fixed" and starts == []
    assert note["words"].startswith(f"{lost} cannot be read or repaired.") and "GitHub" in note["words"]
    assert "einstall" in note["words"] and not (persona / dev_constants.DAMAGED_FILES_DIRNAME).exists()
    assert _actions(persona, "database_unfixable") == [lost]
    _new_process()
    with pytest.raises(BrainIntegrityError, match="cannot be read or repaired"):
        MemoryStore(persona / "memories.db")

    (persona / lost).write_bytes(good[lost])  # a later start reads it
    db_repair.run_repair(persona, sleep=_user(lambda: _press(persona, "yes", 1)))

    assert _note(persona) is None and starts == ["bob"]


def test_a_database_outside_the_pair_is_salvaged_while_the_pair_cannot_be(persona, starts, _no_real_stop):
    _pair(persona, links=False)  # a hebbian.db with no rows
    (persona / "memories.db").write_bytes(GARBAGE)
    works = persona / "works.db"
    WorksStore(works).close()  # tables and no rows
    _bad_index(works, "idx_works_type")
    _write_note(persona, [*PAIR, "works.db"])

    db_repair.run_repair(persona, sleep=_user(lambda: _press(persona, "yes", 1)))

    assert _query(works, "PRAGMA integrity_check") == [("ok",)] and _kept(persona, "works.db")
    note = _note(persona)
    assert (note["state"], note["databases"], starts) == ("cannot_be_read_or_fixed", PAIR, [])


def test_what_was_restored_leaves_the_note_while_the_question_waits(persona, starts, _no_real_stop):
    works, crystals = persona / "works.db", persona / "crystallizations.db"
    _run(crystals, "CREATE TABLE t(x)")
    assert db_copy.copy_databases(persona)
    crystals.write_bytes(GARBAGE)
    WorksStore(works).close()  # no copy of it: it is asked about
    _bad_index(works, "idx_works_type")
    _new_process()
    _write_note(persona, ["works.db", "crystallizations.db"])

    with pytest.raises(Killed):
        db_repair.run_repair(persona, sleep=_user())

    assert (_note(persona)["state"], _note(persona)["databases"]) == ("salvage_question", ["works.db"])
    assert _query(crystals, "PRAGMA integrity_check") == [("ok",)]


def test_a_pair_with_no_links_is_salvaged_and_offered(persona, starts, _no_real_stop, monkeypatch):
    _pair(persona, links=False)
    _bad_index(persona / "hebbian.db", "idx_hebbian_a")
    _write_note(persona)
    pressed: list[datetime] = []
    swapping: list[str] = []  # the note's state once the answer has been taken
    swap = db_repair._swap
    monkeypatch.setattr(db_repair, "_swap", lambda *args: swapping.append(_note(persona)["state"]) or swap(*args))

    def yes() -> None:
        pressed.append(datetime.now(UTC))
        _press(persona, "yes", 1)

    db_repair.run_repair(persona, sleep=_user(yes))

    assert _note(persona) is None and _content(persona)[1] == [] and len(_content(persona)[0]) == 5
    assert swapping == ["restoring"]
    [kept] = _kept(persona, "memories.db")  # dated from the swap: its 14 days start then, however long the question stood
    assert parse_filename_safe_timestamp(kept.parent.name) >= pressed[0]


@pytest.mark.parametrize("killed", [False, True], ids=["straight-through", "killed-after-the-swap"])
def test_an_emptied_database_is_salvaged_from_its_copy_which_is_kept(persona, starts, _no_real_stop, monkeypatch, killed):
    _pair(persona)
    original = _content(persona)
    assert db_copy.copy_databases(persona)
    _edit_record(persona, "counter", "memories.db")  # other copies: no restore (#838 B93)
    copy = (persona / "memories.db.bak1").read_bytes()
    (persona / "memories.db").write_bytes(b"")
    _new_process()
    _write_note(persona)
    if killed:
        with monkeypatch.context() as patch:
            swap = db_repair._swap

            def swap_and_die(*args):
                swap(*args)
                raise Killed

            patch.setattr(db_repair, "_swap", swap_and_die)
            with pytest.raises(Killed):
                db_repair.run_repair(persona, sleep=_user(lambda: _press(persona, "yes", 1)))
        _new_process()

    db_repair.run_repair(persona, sleep=_user(lambda: _press(persona, "yes", 2)))

    assert _note(persona) is None and _content(persona) == original and not list(persona.glob("*.restore.tmp"))
    assert copy in [kept.read_bytes() for kept in _kept(persona, "memories.db.bak1")]
    assert not list(persona.glob("*.bak1")), "a repair killed after the swap moves the copy it still finds"


# ---- the hourly copy and a hebbian.db that is gone (build answer B53) --------------------------------------------------------


def _ask(persona: Path, before: dict | None = None) -> str | None:
    """Run the repair up to the salvage question and leave it there; the question's words, None when nothing was asked.
    Nothing of a database may have changed."""
    files = {path.name: path.read_bytes() for path in persona.glob("*.db*") if not path.name.endswith(("-shm", "-wal"))}
    _write_note(persona)
    try:
        db_repair.run_repair(persona, sleep=_user())
    except Killed:
        pass
    assert {name: (persona / name).read_bytes() for name in files} == files, "nothing before the yes"
    note = _note(persona)
    _new_process()
    return note["words"] if note["state"] == "salvage_question" else None


def _agree(persona: Path) -> None:
    db_repair.run_repair(persona, sleep=_user(lambda: _press(persona, "yes", 9)))
    assert _note(persona) is None
    _new_process()


def _opens(persona: Path) -> None:
    """Both stores open, twice, and find no damage."""
    for _ in range(2):
        MemoryStore(persona / "memories.db").close()
        HebbianMatrix(persona / "hebbian.db").close()
        assert _note(persona) is None
        _new_process()


def _copies(persona: Path) -> None:
    assert db_copy.copy_databases(persona)
    _new_process()


@pytest.mark.parametrize(
    ("shape", "log", "record", "copy"),
    [
        pytest.param("missing", True, False, None, id="missing-log"),
        pytest.param("zero", False, True, None, id="zero-record"),
        pytest.param("tableless", True, True, GARBAGE, id="tableless-both-copy-unreadable"),
        pytest.param("tableless", False, False, None, id="tableless-neither"),
        pytest.param("missing", False, False, None, id="missing-neither"),
    ],
)
def test_a_hebbian_db_that_is_gone_gets_the_question_and_no_links(persona, starts, _no_real_stop, shape, log, record, copy):
    _pair(persona)
    memories = _content(persona)[0]
    if record:
        _copies(persona)
        for name in PAIR:
            (persona / f"{name}.bak1").unlink()
    if not log:
        shutil.rmtree(persona / "change_log")
    for suffix in ("", "-wal", "-shm"):
        (persona / f"hebbian.db{suffix}").unlink(missing_ok=True)
    if shape == "zero":
        (persona / "hebbian.db").write_bytes(b"")
    elif shape == "tableless":
        _run(persona / "hebbian.db", "CREATE TABLE t(x)", "DROP TABLE t")
    if copy:
        (persona / "hebbian.db.bak1").write_bytes(copy)
    if not (log or record):  # nothing says that links were lost, so the look passes them: the memories are damaged too
        _bad_index(persona / "memories.db", "idx_memories_domain")

    words = _ask(persona)

    assert "5 memories" in words and ("links between memories (hebbian.db) are gone" in words) == (log or record)
    said = "Their last backup is from" if log or record else "How much can be read from it cannot be counted."
    assert (said in words) == bool(copy)
    _agree(persona)
    assert starts == ["bob"] and _content_of_memories(persona) == memories
    assert [kept.read_bytes() for kept in _kept(persona, "hebbian.db.bak1")] == ([copy] if copy else [])
    assert bool(_kept(persona, "hebbian.db")) == (shape != "missing") and not (persona / "hebbian.db").exists()
    _opens(persona)
    assert _content(persona) == (memories, [])


def _content_of_memories(persona: Path) -> list:
    return _query(persona / "memories.db", "SELECT id, content, rowid FROM memories NOT INDEXED ORDER BY id")


def _empty_damaged_memories(persona: Path) -> None:
    """The memories table is there and gives no memory, and the file fails its check."""
    _run(persona / "memories.db", "DELETE FROM memories")
    _bad_index(persona / "memories.db", "idx_memories_domain")


@pytest.mark.parametrize(
    ("live", "copy", "offered"),
    [
        pytest.param(_no_memories_table, "holds", "5 memories", id="no-table-beside-a-copy"),
        pytest.param(_empty_damaged_memories, "holds", "5 memories", id="no-memory-beside-a-copy"),
        pytest.param(_empty_damaged_memories, None, None, id="no-memory-no-copy"),
        pytest.param(_no_memories_table, "garbage", None, id="no-table-copy-unreadable"),
        pytest.param(_garbage("memories.db"), "empty", "0 memories", id="the-kindled-had-none"),
    ],
)
def test_a_memories_db_that_gives_no_memory_counts_as_unreadable(persona, starts, _no_real_stop, live, copy, offered):
    _pair(persona, links=False)
    if copy == "empty":
        _run(persona / "memories.db", "DELETE FROM memories")
    if copy:
        _copies(persona)
        _edit_record(persona, "counter", "memories.db")  # other copies: no restore (#838 B93)
    if copy == "garbage":
        (persona / "memories.db.bak1").write_bytes(GARBAGE)
    live(persona)

    words = _ask(persona)

    if offered is None:
        assert words is None and _note(persona)["state"] == "cannot_be_read_or_fixed"
        assert (persona / "memories.db.bak1").exists() == bool(copy), "a group that cannot be fixed keeps its copies"
        assert not (persona / dev_constants.DAMAGED_FILES_DIRNAME).exists()
    else:
        assert f"This can still be read: {offered}" in words


@pytest.mark.parametrize(
    "cause",
    ["record-empty", "record-gone", "record-not-matching", "other-copy-gone", "copy-fails-its-check"],
)
def test_a_readable_copy_is_offered_when_nothing_can_be_read_of_the_file(persona, starts, _no_real_stop, cause):
    _pair(persona)
    original = _content(persona)
    _copies(persona)
    record = persona / dev_constants.DB_PAIR_RECORD_FILENAME
    if cause in ("record-empty", "record-gone"):
        shutil.rmtree(persona / dev_constants.CHANGE_LOG_DIRNAME)  # with whole logs a lost record restores (B93)
    if cause == "record-empty":
        record.write_text("{}", encoding="utf-8")
    elif cause == "record-gone":
        record.unlink()
    elif cause == "record-not-matching":
        _edit_record(persona, "counter", "memories.db")  # other copies: no restore (#838 B93)
    elif cause == "other-copy-gone":
        (persona / "hebbian.db.bak1").unlink()
    else:
        _bad_index(persona / "memories.db.bak1", "idx_memories_domain")
    copy = (persona / "memories.db.bak1").read_bytes()
    (persona / "memories.db").write_bytes(GARBAGE)

    words = _ask(persona)

    assert "cannot use anything from the damaged memories.db." in words and "is missing." in words
    said = words.split("cannot use anything from the damaged memories.db.")[1].split("The makers of")[0]
    own_date = cause in ("record-empty", "record-gone", "record-not-matching")
    assert ("The date on that file is" in said.split("There is also")[0]) == own_date
    _agree(persona)
    assert [row[:2] for row in _content(persona)[0]] == [row[:2] for row in original[0]]
    assert [kept.read_bytes() for kept in _kept(persona, "memories.db")] == [GARBAGE]
    assert copy in [kept.read_bytes() for kept in _kept(persona, "memories.db.bak1")]


@pytest.mark.parametrize("reading", READINGS)
def test_a_file_read_in_part_is_offered_and_its_copy_named_and_kept(persona, starts, _no_real_stop, monkeypatch, reading):
    _use(monkeypatch, reading)
    _pair(persona)
    with closing(sqlite3.connect(persona / "memories.db")) as conn, conn:
        conn.execute("CREATE TEMP TABLE one AS SELECT * FROM memories LIMIT 1")
        for i in range(300):
            conn.execute("UPDATE one SET id = ?, content = ?", (f"m{i:05d}", f"row {i:05d} " + "x" * 200))
            conn.execute("INSERT INTO memories SELECT * FROM one")
    _copies(persona)
    _edit_record(persona, "counter", "memories.db")  # other copies: no restore (#838 B93)
    original = _content_of_memories(persona)
    lost = _spoil_pages(persona / "memories.db", [b"row 00150 "])
    kept = [row for row in original if row[1].encode() not in lost]

    words = _ask(persona)

    assert f"This can still be read: {len(kept)} memories" in words and "More may be missing from memories.db" in words
    assert "missing from hebbian.db" not in words and "comes from its hourly copy" not in words
    assert "305 memories can be read from it" in words and "4 links can be read from it" in words and "14 days" in words
    _agree(persona)
    assert _content_of_memories(persona) == kept and 250 < len(kept) < 305
    assert all(_kept(persona, f"{name}.bak1") for name in PAIR) and not list(persona.glob("*.bak1"))


def _held() -> sqlite3.OperationalError:
    exc = sqlite3.OperationalError("database is locked")
    exc.sqlite_errorcode = sqlite3.SQLITE_BUSY
    return exc


@pytest.mark.parametrize(
    ("fault", "said", "named"),
    [
        pytest.param(OSError(errno.ENOSPC, "No space left", "/disk/x"), "No space left", "/disk/x", id="full-disk"),
        pytest.param(PermissionError(errno.EACCES, "held"), "held", None, id="held-file"),
        pytest.param(_held(), "database is locked", None, id="locked"),
    ],
)
def test_a_full_disk_or_a_held_file_fails_the_attempt_and_never_leads_to_the_older_copy(
    persona, starts, _no_real_stop, monkeypatch, fault, said, named
):
    _pair(persona)
    _copies(persona)
    _edit_record(persona, "counter", "memories.db")  # other copies: no restore (#838 B93)
    _bad_index(persona / "memories.db", "idx_memories_domain")
    before = _bytes(persona)
    fresh = sqlite_open._fresh_copy

    def failing(source, workdir, beside=None):
        if source == persona / "memories.db":
            raise fault
        return fresh(source, workdir, beside)

    monkeypatch.setattr(sqlite_open, "_fresh_copy", failing)

    assert _ask(persona) is None and _bytes(persona) == before
    note = _note(persona)
    assert note["state"] == "failed" and note["failure_file"] == named and said in note["failure_error"]
    refused = damage_note.refusal_words(persona)
    assert "stopped: memories.db, hebbian.db. The repair did not work" in refused and said in refused
    assert (named is None) or f"did not work on {named}: " in refused


def test_a_further_attempt_reads_the_wal_that_an_earlier_one_moved_aside(persona, starts, _no_real_stop, monkeypatch):
    _pair(persona)
    monkeypatch.setattr(db_repair, "_still_damaged", lambda *_: True)  # what is read is under test, not the finding
    with closing(MemoryStore(persona / "memories.db")) as store, closing(HebbianMatrix(persona / "hebbian.db")) as links:
        newer = store.create(Memory.create_new(content="newest", memory_type="event", domain="d"))
        older = _query(persona / "memories.db", "SELECT id FROM memories WHERE content = 'memory 0'")[0][0]
        links.strengthen(older, newer, delta=0.5)
        newest = {p: p.read_bytes() for name in PAIR for p in (persona / name, persona / f"{name}-wal")}
    for path, data in newest.items():  # as a killed app leaves it: the newest of both in the -wal alone
        path.write_bytes(data)
    _new_process()
    link, replace = sqlite_open.link_aside, db_repair.replace_file
    links_fail, renames_fail = [True], [True, True]

    def failing(real, at, left):
        def run(*args, **kwargs):
            if args[at] == persona / "hebbian.db" and left:
                left.pop()
                raise PermissionError("held")
            return real(*args, **kwargs)

        return run

    # the first swap fails at the hebbian link, with memories' -wal moved; two more at the hebbian rename
    monkeypatch.setattr(sqlite_open, "link_aside", failing(link, 0, links_fail))
    monkeypatch.setattr(db_repair, "replace_file", failing(replace, 1, renames_fail))
    _write_note(persona)
    press = iter(range(1, 20))

    db_repair.run_repair(persona, sleep=_user(*[partial(_press_next, persona, press)] * 12))

    assert not links_fail and not renames_fail and _note(persona) is None
    assert ("newest",) in _query(persona / "memories.db", "SELECT content FROM memories")
    edges = _query(persona / "hebbian.db", "SELECT memory_a, memory_b FROM hebbian_edges")
    assert tuple(sorted((older, newer))) in [tuple(sorted(edge)) for edge in edges]


class _KillAt:
    """Lets the repair's ``at``-th file step happen and kills it right after."""

    def __init__(self, patch: pytest.MonkeyPatch, at: int, steps: list | None = None) -> None:
        self.left = at
        names = ("link_aside", "move_database_aside", "replace_file", "delete_file", "set_change_log_aside", "write_json")
        for module, name in steps or [(db_repair, name) for name in names]:
            patch.setattr(module, name, self._counted(getattr(module, name)))

    def _counted(self, step):
        def run(*args, **kwargs):
            result = step(*args, **kwargs)
            self.left -= 1
            if self.left == 0:
                raise Killed
            return result

        return run


def _gone_links(persona: Path) -> None:
    for suffix in ("-wal", "-shm"):
        (persona / f"hebbian.db{suffix}").unlink(missing_ok=True)
    (persona / "hebbian.db").write_bytes(b"")


def _press_next(persona: Path, stamps: Iterator[int]) -> None:
    _press(persona, "yes", next(stamps))


@pytest.fixture(scope="module", params=[_gone_links, _garbage("memories.db")], ids=["gone-links", "copy-offered"])
def damaged_start(request, tmp_path_factory) -> tuple[Path, list]:
    """A damaged persona and its memories, made once: each case of the kill test starts from a copy."""
    home = tmp_path_factory.mktemp("damaged_start")
    folder = home / "personas" / "bob"
    folder.mkdir(parents=True)
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("KINDLED_HOME", str(home))
        # as the autouse guard does for a test, which a module fixture is set up without: no run record in the start
        patch.setattr("brain.emotion.engine_files.register_command_run", lambda *args: None, raising=False)
        _pair(folder)
        _copies(folder)
        memories = [row[:2] for row in _content_of_memories(folder)]
        _edit_record(folder, "counter", "memories.db")  # other copies: no restore (#838 B93)
        if request.param is _gone_links:
            (folder / "hebbian.db.bak1").unlink()
        request.param(folder)
    return folder, memories


_KILL_STRIDE = 4  # one case kills after every fourth step, to stay inside the CPU budget; the four cases cover every step


@pytest.mark.large_grid(reason="each of two starts, its file steps shared out over four cases for the CPU budget", ids=8)
@pytest.mark.parametrize("first", range(1, _KILL_STRIDE + 1))
def test_a_salvage_killed_after_any_of_its_file_steps_ends_the_same(
    persona, starts, _no_real_stop, monkeypatch, damaged_start, first
):
    start, memories = damaged_start

    for at in range(first, 60, _KILL_STRIDE):
        shutil.rmtree(persona)
        shutil.copytree(start, persona)
        _new_process()
        _write_note(persona)
        press = iter(range(1, 9))
        yes = _user(*[partial(_press_next, persona, press)] * 3)
        with monkeypatch.context() as patch:
            killer = _KillAt(patch, at)
            try:
                db_repair.run_repair(persona, sleep=yes)
            except Killed:
                pass
        _new_process()
        if _note(persona) is not None:
            db_repair.run_repair(persona, sleep=yes)
        _new_process()
        assert _note(persona) is None, at
        assert [row[:2] for row in _content_of_memories(persona)] == memories, at
        assert _kept(persona, "memories.db.bak1") and not list(persona.glob("*.bak1")), at
        if killer.left > 0:
            break
    assert at > 6 and killer.left > 0, at  # the run went past the last step


def _only_in_the_wal(db: Path, content: str, memory: int) -> None:
    """``db`` as a killed app leaves it: the new content is in the ``-wal`` alone. The file's own bytes and time stay."""
    data, before = db.read_bytes(), db.stat().st_mtime_ns
    wal = db.with_name(db.name + "-wal")
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.execute("UPDATE memories SET content = ? WHERE content = ?", (content, f"memory {memory}"))
        conn.commit()
        left = wal.read_bytes()
    db.write_bytes(data)
    wal.write_bytes(left)
    os.utime(db, ns=(before, before))


_LATER = [(None, True), (None, False), ("written", True), ("written", False), ("second-wal", True)]


@pytest.mark.parametrize(("later", "hard_links"), _LATER)
def test_a_new_process_reads_only_the_wal_that_belongs_to_the_file_in_place(
    persona, starts, _no_real_stop, monkeypatch, hard_links, later
):
    _pair(persona)
    db = persona / "memories.db"
    _only_in_the_wal(db, "newest", 0)
    monkeypatch.setattr(db_repair, "_still_damaged", lambda *_: True)  # what is read is under test, not the finding
    if not hard_links:
        monkeypatch.setattr(os, "link", lambda *_: (_ for _ in ()).throw(OSError(errno.EPERM, "no hard links")))
    start = persona.parent / "start"
    shutil.copytree(persona, start)

    def repair_killed(at: int) -> bool:
        """A new process's repair with a yes to each question, killed after its ``at``-th file step (0: not at all)."""
        _new_process()
        press = iter(range(1, 9))
        with monkeypatch.context() as patch:
            _KillAt(patch, at, [(sqlite_open, "link_aside"), (sqlite_open, "move_aside"), (db_repair, "replace_file")])
            try:
                db_repair.run_repair(persona, sleep=_user(*[partial(_press_next, persona, press)] * 3))
            except Killed:
                return True
        return False

    for at in range(1, 30) if later is None else [0]:
        shutil.rmtree(persona)
        shutil.copytree(start, persona)
        _write_note(persona)
        killed = repair_killed(at or 2)  # the second file step moves memories.db's -wal away
        first = next(iter(_kept(persona, "memories.db")), None)
        if later == "written":  # an older version writes into the file in place, which has lost its -wal
            _run(db, "UPDATE memories SET content = 'older' WHERE content = 'memory 1'")
            os.utime(db, (2e9, 2e9))  # a time after the kept folder's name
            os.utime(first.parent, (3e9, 3e9))  # a folder's own time proves nothing
        elif later == "second-wal":  # it leaves a -wal of its own, which the next repair moves and is killed
            _only_in_the_wal(db, "second", 2)
            assert repair_killed(2)
        assert _note(persona) is None or not repair_killed(0)
        rows = {content for _, content, _ in _content_of_memories(persona)}
        assert {None: "newest", "written": "older", "second-wal": "second"}[later] in rows and _note(persona) is None, at
        if later is not None:  # what was not read is named
            assert f"{first.parent.name} and was not read" in (persona / dev_constants.HEARTBEAT_LOG_NAME).read_text()
        if not killed:
            break
    assert later is not None or 3 < at < 29


# ---- a damaged value in a row (build answer B62) ---------------------------------------------------------------------------


def _spoil(db: Path, table: str, sql: str, values: tuple = ()) -> None:
    """Write what the table itself would refuse or convert, as damage does: run ``sql`` while ``table``'s schema holds no
    NOT NULL and no column type that converts a value."""
    [(schema,)] = _query(db, f"SELECT sql FROM sqlite_master WHERE name = '{table}'")
    loose = schema.replace(" NOT NULL", "").replace(" TEXT", " BLOB").replace(" REAL", " BLOB").replace(" INTEGER", " BLOB")
    for text, statement, args in ((loose, sql, values), (schema, None, ())):
        with closing(sqlite3.connect(db)) as conn, conn:
            conn.execute("PRAGMA writable_schema = ON")
            conn.execute("UPDATE sqlite_master SET sql = ? WHERE name = ?", (text, table))
        if statement is not None:
            with closing(sqlite3.connect(db)) as conn, conn:
                conn.execute(statement, args)


def _three(folder: Path) -> Path:
    """Three memories, the second with a value of its own in every column the cases spoil."""
    path = folder / "memories.db"
    with closing(MemoryStore(path)) as store:
        for name in ("a", "b", "c"):
            memory = Memory.create_new(
                content=f"text {name}", memory_type="event", domain="work", emotions={"joy": 5.0},
                tags=["t"], importance=7.0, metadata={"k": 1},
            )
            memory.id = name
            store.create(memory, check_names=False)
    _run(
        path,
        "UPDATE memories SET last_accessed_at = '2026-02-02T00:00:00+00:00', protected = 1, recall_count = 2, "
        "state = 'fading', embedding = x'00000000', embedding_model_id = 'model'",
    )
    return path


def _row(db: Path, ident: str) -> dict:
    with closing(sqlite3.connect(db)) as conn:
        conn.row_factory = sqlite3.Row
        return dict(conn.execute("SELECT rowid, * FROM memories WHERE id = ?", (ident,)).fetchone())


def _salvaged(path: Path, tmp_path: Path) -> tuple[Path | None, sqlite_open.RowTally]:
    workdir = tmp_path / "work"
    shutil.rmtree(workdir, ignore_errors=True)
    workdir.mkdir()
    tally = sqlite_open.RowTally.new()
    return sqlite_open.salvage_database(path, workdir, needs="memories", tally=tally), tally


LEFT_OUT = object()

# (column, what damage put there, what the memory gets when no copy has the value)
_DAMAGED_VALUES = [
    ("importance", None, 0.0),
    ("importance", "abc", 0.0),
    ("score", None, 0.0),
    ("memory_type", None, "conversation"),
    ("domain", b"x", "us"),
    ("emotions_json", None, "{}"),
    ("emotions_json", "{broken", "{}"),
    ("emotions_json", "[1]", "{}"),
    ("tags_json", "{}", "[]"),
    ("metadata_json", "{broken", "{}"),
    ("active", None, 1),
    ("active", "yes", 1),
    ("state", None, "active"),
    ("recall_count", "abc", 0.0),
    ("peak_emotion_intensity", None, 5.0),
    ("protected", None, 0),
    ("last_accessed_at", "no time", None),
    ("embedding", "abc", None),
    ("content", None, LEFT_OUT),
    ("content", b"x", LEFT_OUT),
    ("created_at", None, LEFT_OUT),
    ("created_at", "no time", LEFT_OUT),
    ("id", None, LEFT_OUT),
    ("id", "", LEFT_OUT),
]


@pytest.mark.large_grid(reason="A-59: each column of the memories with the row in the hourly copy and without it", ids=48)
@pytest.mark.parametrize("copy", ["copy", "no-copy"])
@pytest.mark.parametrize(
    ("column", "bad", "filled"), _DAMAGED_VALUES, ids=[f"{c}-{i}" for i, (c, _, _) in enumerate(_DAMAGED_VALUES)]
)
def test_a_damaged_value_is_taken_from_the_copy_or_filled_in(tmp_path, column, bad, filled, copy):
    path = _three(tmp_path)
    original = _row(path, "b")
    if copy == "copy":
        shutil.copy(path, sqlite_open.database_copy_path(path))
        # the same row is the one with the same id, never the one with the same row number
        _run(sqlite_open.database_copy_path(path), "UPDATE memories SET rowid = 100 - rowid")
    _spoil(path, "memories", f"UPDATE memories SET {column} = ? WHERE id = 'b'", (bad,))
    _bad_index(path, "idx_memories_domain")

    out, tally = _salvaged(path, tmp_path)

    from_copy = copy == "copy" and column not in ("id", "state")  # a state goes by its own row
    if filled is LEFT_OUT and not from_copy:
        assert _query(out, "SELECT id FROM memories ORDER BY id") == [("a",), ("c",)]
        assert (len(tally.replaced), len(tally.left_out)) == (0, 1)
        return
    expected = original if from_copy else {**original, column: filled}
    if column == "embedding" and not from_copy:
        expected["embedding"] = expected["embedding_model_id"] = None
    assert _row(out, "b") == expected and len(_query(out, "SELECT id FROM memories")) == 3
    assert (len(tally.replaced), len(tally.left_out)) == (1, 0)
    with closing(MemoryStore(out, integrity_check=False)) as store:
        assert store.get("b").content == "text b"
        assert "b" in {memory.id for memory in store.list_active()}  # it stays in recall


@pytest.mark.parametrize(
    ("snapshot", "state", "full"),
    [("'full'", "'fadin'", "full"), ("CAST(x'66ff' AS TEXT)", "'fading'", "f" + chr(65533))],
    ids=["state-damaged", "full-text-not-utf8"],
)
def test_a_faded_memory_keeps_its_full_text_beside_a_copy_from_before_the_fade(tmp_path, snapshot, state, full):
    path = _three(tmp_path)
    copy = sqlite_open.database_copy_path(path)
    shutil.copy(path, copy)
    _run(copy, "UPDATE memories SET state = 'active'")
    _spoil(path, "memories", f"UPDATE memories SET content_snapshot = {snapshot}, state = {state} WHERE id = 'b'")
    _bad_index(path, "idx_memories_domain")

    out, _ = _salvaged(path, tmp_path)

    assert (_row(out, "b")["state"], _row(out, "b")["content_snapshot"]) == ("fading", full)


@pytest.mark.parametrize("copy", [True, False], ids=["copy", "no-copy"])
@pytest.mark.parametrize("reading", READINGS)
def test_a_count_in_an_older_integer_column_is_no_damage(tmp_path, monkeypatch, reading, copy):
    """A file first made before v0.0.42 declares ``recall_count INTEGER``, and the app puts fractions there."""
    _use(monkeypatch, reading)
    path = _three(tmp_path)
    _run(
        path,
        "PRAGMA writable_schema = ON",
        "UPDATE sqlite_master SET sql = replace(sql, 'recall_count REAL', 'recall_count INTEGER') WHERE name = 'memories'",
    )
    _run(path, "UPDATE memories SET recall_count = CASE id WHEN 'a' THEN 8.1 WHEN 'b' THEN 0.1 ELSE 3.5 END")
    if copy:
        shutil.copy(path, sqlite_open.database_copy_path(path))
    _run(path, "UPDATE memories SET recall_count = 9e999 WHERE id = 'c'")  # not finite: still damage
    _bad_index(path, "idx_memories_domain")

    out, tally = _salvaged(path, tmp_path)

    counts = _query(out, "SELECT recall_count FROM memories ORDER BY id")
    assert counts == [(8.1,), (0.1,), (3.5 if copy else 0,)]
    assert (len(tally.replaced), len(tally.left_out)) == (1, 0)


def test_a_vector_that_is_not_finite_is_taken_from_the_copy_or_made_anew(tmp_path):
    path = _three(tmp_path)
    sound, nan, inf = (struct.pack("<2f", 1.0, value) for value in (2.0, float("nan"), float("inf")))
    write = "UPDATE memories SET embedding = ?, embedding_model_id = ? WHERE id = ?"
    in_use = resolve_embedding_model_id()
    copy = sqlite_open.database_copy_path(path)
    shutil.copy(path, copy)
    for db, vectors, model in ((copy, (sound, sound, inf), "older"), (path, (sound, nan, inf), in_use)):
        with closing(sqlite3.connect(db)) as conn, conn:
            conn.executemany(write, [(vector, model, ident) for ident, vector in zip("abc", vectors, strict=True)])
    _bad_index(path, "idx_memories_domain")

    out, _ = _salvaged(path, tmp_path)

    got = [(_row(out, i)["embedding"], _row(out, i)["embedding_model_id"]) for i in "abc"]
    assert got == [(sound, in_use), (sound, "older"), (None, None)]
    with closing(MemoryStore(out, integrity_check=False)) as store:
        assert run_clustering_pass(store, min_vectors=1).ran


def test_a_vector_whose_model_is_lost_is_made_anew(tmp_path):
    path = _three(tmp_path)
    _spoil(path, "memories", "UPDATE memories SET embedding_model_id = ? WHERE id = 'b'", (b"x",))
    _bad_index(path, "idx_memories_domain")

    out, _ = _salvaged(path, tmp_path)

    assert (_row(out, "b")["embedding"], _row(out, "b")["embedding_model_id"]) == (None, None)
    with closing(MemoryStore(out, integrity_check=False)) as store:  # the backfill takes it up
        assert "b" in {row.memory.id for row in store.list_unembedded_since(None, limit=9, current_model_id="model", min_chars=1)}


# one flipped bit can make an entry's name no text, or rename a column
@pytest.mark.parametrize("reading", READINGS)
@pytest.mark.parametrize(
    "spoiled",
    [
        "UPDATE sqlite_master SET name = CAST(name AS BLOB) WHERE name = 'memories'",
        "UPDATE sqlite_master SET sql = replace(sql, 'content TEXT', 'cbntent TEXT') WHERE name = 'memories'",
    ],
    ids=["entry-no-text", "column-renamed"],
)
def test_a_damaged_schema_ends_the_salvage_without_an_error(tmp_path, monkeypatch, reading, spoiled):
    _use(monkeypatch, reading)
    path = _three(tmp_path)
    _spoil(path, "memories", "UPDATE memories SET importance = NULL WHERE id = 'b'")
    _run(path, "PRAGMA writable_schema = ON", spoiled)

    out, _ = _salvaged(path, tmp_path)

    # a renamed column is none of the app's (S235); an entry that is no text takes its table with it in Python's reading
    if out is not None:
        assert _query(out, "SELECT id FROM memories ORDER BY id") == [("a",), ("b",), ("c",)]
    else:
        assert "cbntent" in spoiled or (reading == "python" and "name = CAST" in spoiled)


def test_two_rows_of_the_search_index_under_one_number_are_both_kept(tmp_path):
    path = tmp_path / "works.db"
    WorksStore(path).close()
    for number in (1, 2):
        _run(
            path,
            f"INSERT INTO works_fts (id, title, summary, content) VALUES ('w{number}', 'title {number}', '', 'body')",
        )
    data = bytearray(path.read_bytes())
    [(root,)] = _query(path, "SELECT rootpage FROM sqlite_master WHERE name = 'works_fts_content'")
    _set_number(data, root, 1, 1)  # the second row's number reads as the first's
    path.write_bytes(data)
    assert _query(path, "SELECT id FROM works_fts_content NOT INDEXED") == [(1,), (1,)]
    workdir = tmp_path / "work"
    workdir.mkdir()

    out = sqlite_open.salvage_database(path, workdir)

    assert sorted(_query(out, "SELECT id FROM works_fts")) == [("w1",), ("w2",)]


def test_two_damaged_values_of_one_row_cost_no_memory(tmp_path):
    """The copy's own value is damaged too for one of them: it is not taken."""
    path = _three(tmp_path)
    shutil.copy(path, sqlite_open.database_copy_path(path))
    _spoil(sqlite_open.database_copy_path(path), "memories", "UPDATE memories SET importance = NULL")
    _spoil(path, "memories", "UPDATE memories SET content = NULL, importance = NULL WHERE id = 'b'")
    _bad_index(path, "idx_memories_domain")

    out, tally = _salvaged(path, tmp_path)

    assert (_row(out, "b")["content"], _row(out, "b")["importance"], len(tally.replaced)) == ("text b", 0.0, 1)


@pytest.mark.parametrize("reading", READINGS)
def test_rows_that_the_new_table_refuses_or_converts_are_told_after_either_reading(tmp_path, monkeypatch, reading):
    """SQLite's program leaves out what its table refuses and converts a number in a text column, both without a word."""
    _use(monkeypatch, reading)
    path = _three(tmp_path)
    _spoil(path, "memories", "UPDATE memories SET importance = NULL WHERE id = 'a'")
    _spoil(path, "memories", "UPDATE memories SET domain = 7 WHERE id = 'b'")
    _spoil(path, "memories", "UPDATE memories SET content = NULL WHERE id = 'c'")
    _bad_index(path, "idx_memories_domain")

    out, tally = _salvaged(path, tmp_path)

    assert _query(out, "SELECT id, importance, domain FROM memories ORDER BY id") == [("a", 0.0, "work"), ("b", 7.0, "us")]
    assert (len(tally.replaced), len(tally.left_out)) == (2, 1)


@_HAS_PROGRAM
def test_a_schema_that_python_cannot_read_leaves_the_program_s_reading(tmp_path, monkeypatch):
    _use(monkeypatch, "program")
    path = _three(tmp_path)
    _run(path, "PRAGMA writable_schema = ON", "UPDATE sqlite_master SET sql = 'garbled' WHERE name = 'idx_memories_domain'")
    workdir = tmp_path / "work"
    workdir.mkdir()
    in_part: list[str] = []

    out = sqlite_open.salvage_database(path, workdir, needs="memories", in_part=in_part)

    assert _query(out, "SELECT id FROM memories ORDER BY id") == [("a",), ("b",), ("c",)]
    assert in_part == ["memories.db"]  # what the app's reader cannot read it cannot count: the question says so (S235)


@pytest.mark.parametrize("copy", [True, False], ids=["copy", "no-copy"])
def test_a_link_with_a_damaged_value_is_taken_from_the_copy_or_left_out(tmp_path, copy):
    _pair(tmp_path)
    path = tmp_path / "hebbian.db"
    original = _query(path, "SELECT * FROM hebbian_edges ORDER BY memory_a, memory_b")
    if copy:
        shutil.copy(path, sqlite_open.database_copy_path(path))
        _run(sqlite_open.database_copy_path(path), "UPDATE hebbian_edges SET rowid = 100 - rowid")
    _spoil(path, "hebbian_edges", "UPDATE hebbian_edges SET weight = 'junk' WHERE rowid = 2")
    _bad_index(path, "idx_hebbian_a")
    workdir = tmp_path / "work"
    workdir.mkdir()
    tally = sqlite_open.RowTally.new()

    out = sqlite_open.salvage_database(path, workdir, tally=tally)

    rows = _query(out, "SELECT * FROM hebbian_edges ORDER BY memory_a, memory_b")
    if copy:
        assert rows == original and (len(tally.replaced), len(tally.left_out)) == (1, 0)
    else:
        assert len(rows) == 3 and (len(tally.replaced), len(tally.left_out)) == (0, 1)


@pytest.mark.parametrize(
    "fault",
    [sqlite3.SQLITE_BUSY, sqlite3.SQLITE_FULL, sqlite3.SQLITE_IOERR],
    ids=["held", "full-disk", "disk-fault"],
)
def test_a_copy_that_cannot_be_read_for_the_disk_fails_the_attempt(tmp_path, monkeypatch, fault):
    path = _three(tmp_path)
    shutil.copy(path, sqlite_open.database_copy_path(path))
    _spoil(path, "memories", "UPDATE memories SET importance = NULL WHERE id = 'b'")
    _bad_index(path, "idx_memories_domain")

    def failing(*args):
        exc = sqlite3.OperationalError("the disk")
        exc.sqlite_errorcode = fault
        raise exc

    monkeypatch.setattr(sqlite_open, "open_copy_source", failing)

    with pytest.raises(sqlite3.OperationalError, match="the disk"):
        _salvaged(path, tmp_path)


@pytest.mark.parametrize("spoiled", [True, False], ids=["one-value", "sound-rows"])
def test_the_question_says_how_many_entries_were_mended(persona, starts, _no_real_stop, spoiled):
    _pair(persona)
    if spoiled:
        _spoil(persona / "memories.db", "memories", "UPDATE memories SET importance = NULL WHERE rowid = 1")
    _bad_index(persona / "memories.db", "idx_memories_domain")

    words = _ask(persona)

    said = "In memories.db, a damaged value was replaced in 1 entry."
    assert (said in words) is spoiled and ("damaged value" in words) is spoiled and "5 memories" in words


def test_an_id_that_is_not_utf8_is_left_out(tmp_path):
    path = _three(tmp_path)
    _run(path, "UPDATE memories SET id = CAST(x'62ff' AS TEXT) WHERE id = 'b'")
    _bad_index(path, "idx_memories_domain")

    out, tally = _salvaged(path, tmp_path)

    assert _query(out, "SELECT id FROM memories ORDER BY id") == [("a",), ("c",)] and len(tally.left_out) == 1
    unread: list[str] = []
    back = sqlite_open.RowTally.new()
    assert sorted(read_source_memories(tmp_path, unread=unread, tally=back)) == ["a", "c"]  # the add-back does not add it
    assert len(back.left_out) == 1


@pytest.mark.parametrize("copy", [True, False], ids=["copy", "no-copy"])
def test_the_add_back_mends_what_it_adds_and_says_how_many(persona, copy):
    """The kept file has ``a`` (held by the kindled already), ``b`` and ``c`` to add; the copy kept beside it is the one the
    restore used. A column the add-back does not take over costs nothing."""
    name = f"{dev_constants.DAMAGED_FILES_DIRNAME}/2026-01-01T00-00-00.000000Z"
    kept = persona / name
    kept.mkdir(parents=True)
    path = _three(kept)
    _run(path, "UPDATE memories SET content_snapshot = 'full b' WHERE id = 'b'")
    if copy:
        shutil.copy(path, sqlite_open.database_copy_path(path))
    _spoil(path, "memories", "UPDATE memories SET importance = NULL WHERE id = 'a'")  # held already: not counted
    _spoil(path, "memories", "UPDATE memories SET content = NULL WHERE id = 'c'")
    # the last access is set anew by the add-back: nothing of it is counted
    _spoil(path, "memories", "UPDATE memories SET recall_count = 'abc', state = x'00', last_accessed_at = 'no time' WHERE id = 'b'")
    with closing(MemoryStore(persona / "memories.db")) as store:
        memory = Memory.create_new(content="held", memory_type="event", domain="d")
        memory.id = "a"
        store.create(memory)

    words = recovery.add_back(persona, name)

    rows = _query(persona / "memories.db", "SELECT id, content, importance FROM memories ORDER BY id")
    added = [("b", "text b", 7.0)] + ([("c", "text c", 7.0)] if copy else [])
    assert [row for row in rows if row[0] != "a"] == added and rows[0][1] == "held"
    faded = _query(persona / "memories.db", "SELECT state, content_snapshot, recall_count FROM memories WHERE id = 'b'")
    assert faded == [("fading", "full b", 2.0 if copy else 0.0)]
    counts = (2, 0) if copy else (1, 1)
    left = " 1 memory could be read but not added." if counts[1] else ""
    noun = "memory" if counts[0] == 1 else "memories"
    assert words.endswith(f"In {counts[0]} {noun} a damaged value was replaced.{left}")


def test_the_copy_the_restore_used_is_kept_beside_the_damaged_database(persona):
    path = _three(persona)
    shutil.copy(path, sqlite_open.database_copy_path(path))
    used = sqlite_open.database_copy_path(path).read_bytes()
    stamp = "2026-01-01T00-00-00.000000Z"

    db_repair._HeldOffer(persona, lambda seconds: None).make(stamp, "the time", "the reason")
    newer = persona / "newer"
    newer.write_bytes(b"the next hourly copy")
    newer.replace(sqlite_open.database_copy_path(path))

    assert (persona / dev_constants.DAMAGED_FILES_DIRNAME / stamp / "memories.db.bak1").read_bytes() == used


# ---- a damaged list of tables, and errors of the content (#838 S233, S234, S235) -----------------------------------------------


def _flip(path: Path, old: bytes, new: bytes) -> None:
    """One flipped bit: the first ``old`` of the file becomes ``new``."""
    data = path.read_bytes()
    assert old in data and len(old) == len(new) and sum(bin(a ^ b).count("1") for a, b in zip(old, new, strict=True)) == 1
    path.write_bytes(data.replace(old, new, 1))


def _works(persona: Path) -> None:
    (persona / "data").mkdir()
    WorksStore(persona / "data" / "works.db")


def _write_version(path: Path) -> None:
    """The header's write version above what SQLite writes: the file is read and can not be written."""
    data = bytearray(path.read_bytes())
    data[18] |= 4
    path.write_bytes(data)


@pytest.mark.parametrize(
    ("name", "spoil"),
    [
        pytest.param("memories.db", partial(_flip, old=b"content='memories'", new=b"contenp='memories'"), id="statement"),
        pytest.param(
            "hebbian.db", partial(_flip, old=b"\x17''\x01\x84\x03table", new=b"\x17&'\x01\x84\x03table"), id="name-that-is-bytes"
        ),
        pytest.param("memories.db", partial(_flip, old=b"DEFAULT 'active'", new=b"DEFAULT 'ac\xf4ive'"), id="not-utf8"),
        pytest.param("hebbian.db", _write_version, id="read-only-header"),
        pytest.param("data/works.db", partial(_flip, old=b"tokenize", new=b"tkkenize"), id="search-index"),
    ],
)
def test_a_flipped_bit_in_the_list_of_tables_is_not_tried_for_ever(persona, starts, _no_real_stop, name, spoil):
    _pair(persona)
    _works(persona)
    spoil(persona / name)
    if name in PAIR:  # a pair is salvaged together: what brings the flipped file here when it passes its own check
        other = PAIR[1 - PAIR.index(name)]
        _bad_index(persona / other, {"memories.db": "idx_memories_domain", "hebbian.db": "idx_hebbian_a"}[other])
    _write_note(persona, PAIR if name in PAIR else [name])
    _new_process()

    with contextlib.suppress(Killed):
        db_repair.run_repair(persona, sleep=_user())

    note = _note(persona)
    assert note["state"] in ("salvage_question", "cannot_be_read_or_fixed"), note.get("failure_error")


def _fault(code: int | None, said: str = "the fault", kind: type[sqlite3.Error] = sqlite3.OperationalError) -> sqlite3.Error:
    exc = kind(said)
    if code is not None:
        exc.sqlite_errorcode = code
    return exc


_FROM_OUTSIDE = (
    "BUSY", "LOCKED", "PROTOCOL", "CANTOPEN", "PERM", "READONLY", "FULL", "IOERR", "NOMEM", "INTERRUPT", "NOLFS",
    "MISUSE", "RANGE", "INTERNAL",
)  # the last three are the app's own


@pytest.mark.large_grid(reason="S234: each known fault from outside and each kind of error beside them", ids=24)
@pytest.mark.parametrize(
    ("fault", "of_the_content"),
    [
        *(pytest.param(_fault(getattr(sqlite3, f"SQLITE_{name}")), False, id=name.lower()) for name in _FROM_OUTSIDE),
        pytest.param(sqlite3.ProgrammingError("closed"), False, id="app-misuses-sqlite"),
        pytest.param(TypeError("app"), False, id="app-type"),
        pytest.param(ValueError("app"), False, id="app-value"),
        pytest.param(MemoryError(), False, id="memory"),
        pytest.param(_fault(sqlite3.SQLITE_ERROR, "SQL logic error"), True, id="logic"),
        pytest.param(_fault(sqlite3.SQLITE_TOOBIG, kind=sqlite3.DataError), True, id="too-big"),
        pytest.param(_fault(None, "Could not decode to UTF-8 column"), True, id="no-code"),
        pytest.param(OverflowError("too large"), True, id="overflow"),
        pytest.param(UnicodeDecodeError("utf-8", b"\xff", 0, 1, "bad"), True, id="decoding"),
    ],
)
def test_only_an_error_of_the_content_ends_a_reading(tmp_path, monkeypatch, fault, of_the_content):
    path = _three(tmp_path)
    _bad_index(path, "idx_memories_domain")

    def failing(*args, **kwargs):
        raise fault

    monkeypatch.setattr(sqlite_open, "_read_into", failing)
    if of_the_content:
        assert _salvaged(path, tmp_path)[0] is None
    else:
        with pytest.raises(type(fault)):
            _salvaged(path, tmp_path)


def test_an_error_of_the_content_in_one_row_costs_that_row(tmp_path, monkeypatch):
    path = _three(tmp_path)
    _bad_index(path, "idx_memories_domain")
    mend = sqlite_open.mend_row

    def failing(table, info, row, *args):
        if row.get("id") == "b":
            raise OverflowError("too large")
        return mend(table, info, row, *args)

    monkeypatch.setattr(sqlite_open, "mend_row", failing)

    out, tally = _salvaged(path, tmp_path)

    assert _query(out, "SELECT id FROM memories ORDER BY id") == [("a",), ("c",)] and len(tally.left_out) == 1


def _rewrite(path: Path, *statements: str) -> None:
    """Change the list of tables as damage does: the statements run with the list itself open to them."""
    _run(path, "PRAGMA writable_schema = ON", *statements)


def _statement(table: str, old: str, new: str) -> str:
    return f"UPDATE sqlite_master SET sql = replace(sql, '{old}', '{new}') WHERE name = '{table}'"


def _rewrites(*statements: str) -> Callable[[Path], None]:
    return lambda path: _rewrite(path, *statements)


@pytest.mark.large_grid(reason="S235: each kind of damage to the list of tables, with and without the copy", ids=16)
@pytest.mark.parametrize("copy", [True, False], ids=["copy", "no-copy"])
@pytest.mark.parametrize(
    "spoil",
    [
        pytest.param(_rewrites("ALTER TABLE cluster_centroids RENAME TO cluster_centroidz"), id="table-name"),
        pytest.param(_rewrites("ALTER TABLE memories RENAME COLUMN domain TO domaim"), id="column-name"),
        pytest.param(_rewrites("ALTER TABLE memories RENAME COLUMN domain TO Domain"), id="capital-letter"),
        pytest.param(_rewrites(_statement("memories", "embedding BLOB,", "embedding BLOB" + chr(12))), id="comma-lost"),
        pytest.param(_rewrites(_statement("change_counter", "change_counter", "Change_counter")), id="statement-only"),
        pytest.param(_rewrites(_statement("memories", "content TEXT", "content) TEXT")), id="broken-statement"),
        pytest.param(_rewrites("CREATE TABLE stray (x)"), id="unknown-table"),
    ],
)
def test_a_database_whose_tables_are_not_the_app_s_gives_nothing(tmp_path, spoil, copy):
    path = _three(tmp_path)
    if copy:
        shutil.copy(path, sqlite_open.database_copy_path(path))
    spoil(path)
    before = path.read_bytes()

    out, _ = _salvaged(path, tmp_path)

    assert out is None and path.read_bytes() == before


@pytest.mark.parametrize(
    ("name", "old", "new", "rebuilt"),
    [
        pytest.param("works.db", b"tableworksworks", b"taBleworksworks", False, id="type"),
        pytest.param("memories.db", b"tablechange_counter", b"tableChange_counter", True, id="name"),
    ],
)
def test_an_entry_that_disagrees_with_its_statement_is_not_handed_on(tmp_path, name, old, new, rebuilt):
    """The sound file passes its check; it is read instead, which brings the table back by its statement or not at all."""
    path = _make(tmp_path, name)
    _flip(path, old, new)
    workdir = tmp_path / "work"
    workdir.mkdir()

    out = sqlite_open.salvage_database(path, workdir)

    if not rebuilt:
        assert out is None
    else:
        assert _query(out, "SELECT type, name FROM sqlite_master WHERE name = 'change_counter'") == [("table", "change_counter")]


@pytest.mark.large_grid(reason="S235: each damage to the search index's entries, with each of the two readings", ids=6)
@pytest.mark.parametrize("reading", READINGS)
@pytest.mark.parametrize(
    ("old", "new"),
    [
        pytest.param(b"CREATE VIRTUAL TABLE memories_fts", b"CREATE VIRTUEL TABLE memories_fts", id="statement"),
        pytest.param(b"USING fts5(\n    content", b"USING ftq5(\n    content", id="module"),
        pytest.param(b"tablememories_fts_data", b"tableMemories_fts_data", id="capital"),
    ],
)
def test_damage_to_the_search_index_does_not_reach_the_salvaged_database(tmp_path, monkeypatch, old, new, reading):
    _use(monkeypatch, reading)
    path = _three(tmp_path)
    _flip(path, old, new)

    out, _ = _salvaged(path, tmp_path)

    if out is None:  # a statement that does not parse: the app's reader can read nothing of the file
        assert reading == "python" and b"VIRTUEL" in new
        return
    with closing(MemoryStore(out)) as store:
        store.create(Memory.create_new(content="written after", memory_type="event", domain="d"), check_names=False)
    assert _query(out, "SELECT count(*) FROM memories_fts WHERE memories_fts MATCH 'written OR text'") == [(4,)]


@pytest.mark.parametrize("reading", READINGS)
def test_a_search_index_lost_from_the_list_is_made_anew(tmp_path, monkeypatch, reading):
    """The file passes its check, and the store could not make the index beside the tables it left."""
    _use(monkeypatch, reading)
    path = _three(tmp_path)
    _rewrite(path, "DELETE FROM sqlite_master WHERE name = 'memories_fts'")

    out, _ = _salvaged(path, tmp_path)

    with closing(MemoryStore(out)) as store:
        store.create(Memory.create_new(content="written after", memory_type="event", domain="d"), check_names=False)
    assert _query(out, "SELECT count(*) FROM memories_fts WHERE memories_fts MATCH 'written OR text'") == [(4,)]


@pytest.mark.parametrize(
    "spoil",
    [
        pytest.param(_statement("memories_fts_data", "PRIMARY", "PRI\rARY"), id="data-statement"),
        pytest.param(_statement("memories_fts_docsize", "PRIMARY", "PRI\rARY"), id="docsize-statement"),
        pytest.param("UPDATE memories_fts_data SET block = x'00' WHERE id = 10", id="structure-record"),
    ],
)
def test_a_copied_memories_db_takes_a_new_memory_past_a_damaged_search_index(tmp_path, monkeypatch, spoil):
    path = _three(tmp_path)
    _rewrite(path, spoil)
    monkeypatch.setattr(sqlite_open, "_read_into", lambda *args, **kwargs: pytest.fail("the file is to be copied"))

    out, _ = _salvaged(path, tmp_path)

    for written in ("first", "second"):  # the second after another start
        with closing(MemoryStore(out)) as store:
            store.create(Memory.create_new(content=written, memory_type="event", domain="d"), check_names=False)
    assert _query(out, "SELECT count(*) FROM memories_fts WHERE memories_fts MATCH 'first OR second OR text'") == [(5,)]


_WORK = "INSERT INTO works (id, title, type, created_at, content_path, word_count) VALUES ('w', 't', 't', 'now', 'p', 1)"
_WORK_TEXT = "INSERT INTO works_fts (id, title, summary, content) VALUES ('w', 't', 's', 'body')"


@pytest.mark.parametrize(
    ("name", "statements", "read", "said"),
    [
        pytest.param("works.db", [_WORK], True, True, id="work-without-text"),
        pytest.param("works.db", [_WORK], False, False, id="work-without-text-copied"),
        pytest.param("works.db", [_WORK, _WORK_TEXT], True, False, id="work-with-text"),
        pytest.param("known_names.db", ["DROP TABLE stopword_names"], True, True, id="table-gone"),
        pytest.param(
            "crystallizations.db",
            ["DROP TABLE voice_evolution", "DROP TABLE crystallization_sources"],
            True,
            False,
            id="tables-of-first-use-gone",
        ),
    ],
)
def test_a_loss_that_no_read_runs_into_is_told_of_a_file_that_was_read(tmp_path, name, statements, read, said):
    path = _make(tmp_path, name)
    _run(path, *statements)
    if read:
        _write_version(path)  # sound, and not to be copied
    workdir = tmp_path / "work"
    workdir.mkdir()
    in_part: list[str] = []

    assert sqlite_open.salvage_database(path, workdir, in_part=in_part) is not None
    assert in_part == ([name] if said else [])


@pytest.mark.parametrize("mode", [0o600, 0o400], ids=["writable", "read-only"])
@pytest.mark.parametrize("reading", READINGS)
def test_a_lowered_page_count_in_the_header_hides_no_row(tmp_path, monkeypatch, reading, mode):
    _use(monkeypatch, reading)
    path = tmp_path / "rows.db"
    original = _numbered(path)
    data = bytearray(path.read_bytes())
    data[28:32] = (3).to_bytes(4, "big")
    path.write_bytes(data)
    path.chmod(mode)
    workdir = tmp_path / "work"
    workdir.mkdir()
    in_part: list[str] = []

    out = sqlite_open.salvage_database(path, workdir, in_part=in_part)

    assert _query(out, "SELECT * FROM m ORDER BY id") == original and in_part == []
    assert path.read_bytes() == bytes(data)


def test_a_damaged_list_in_the_hourly_copy_refuses_nothing(tmp_path):
    _pair(tmp_path)
    path = tmp_path / "hebbian.db"
    copy = sqlite_open.database_copy_path(path)
    shutil.copy(path, copy)
    _rewrite(copy, "ALTER TABLE hebbian_edges RENAME COLUMN weight TO weighp")
    _bad_index(path, "idx_hebbian_a")
    workdir = tmp_path / "work"
    workdir.mkdir()

    out = sqlite_open.salvage_database(path, workdir)

    assert _query(out, "SELECT count(*) FROM hebbian_edges") == [(4,)]


def test_a_salvaged_database_keeps_no_stored_trigger_and_the_store_makes_them_again(tmp_path):
    path = _three(tmp_path)
    _rewrite(path, "UPDATE sqlite_master SET sql = replace(sql, 'INTO memories_fts', 'INTO lemories_fts') WHERE type = 'trigger'")

    out, _ = _salvaged(path, tmp_path)

    with closing(MemoryStore(out)) as store:
        store.create(Memory.create_new(content="written after", memory_type="event", domain="d"), check_names=False)
    assert _query(out, "SELECT count(*) FROM memories_fts WHERE memories_fts MATCH 'written'") == [(1,)]


def _drop_added(path: Path) -> None:
    """The layout of a file from before the columns the store adds."""
    _run(path, "DROP INDEX idx_memories_state", *(f"ALTER TABLE memories DROP COLUMN {column}" for column in _ADDED_LATER))


_ADDED_LATER = (
    "state", "content_snapshot", "recall_count", "peak_emotion_intensity", "embedding", "embedding_model_id", "cluster_id",
    "cluster_model_id",
)


def _earlier_salvage(path: Path) -> None:
    _run(path, "CREATE TABLE lost_and_found(rootpgno INTEGER, id, c0)", "CREATE TABLE lost_and_found_0(x)")


def _no_search_index(path: Path) -> None:
    _run(path, "DROP TRIGGER memories_fts_ai", "DROP TRIGGER memories_fts_ad", "DROP TRIGGER memories_fts_au",
         "DROP TABLE memories_vocab", "DROP TABLE memories_fts")  # fmt: skip


@pytest.mark.large_grid(reason="S235: each sound layout of memories.db passes, with and without the copy", ids=8)
@pytest.mark.parametrize(
    ("before_copy", "after_copy"),
    [
        pytest.param(None, None, id="as-made"),
        pytest.param(_drop_added, None, id="older"),
        pytest.param(_earlier_salvage, None, id="salvaged-before"),
        pytest.param(None, _no_search_index, id="no-search-index"),
    ],
)
@pytest.mark.parametrize("copy", [True, False], ids=["copy", "no-copy"])
def test_a_sound_memories_db_passes(tmp_path, before_copy, after_copy, copy):
    path = _three(tmp_path)
    if before_copy:
        before_copy(path)
    if copy:
        shutil.copy(path, sqlite_open.database_copy_path(path))
    if after_copy:
        after_copy(path)

    out, _ = _salvaged(path, tmp_path)

    assert _query(out, "SELECT id FROM memories ORDER BY id") == [("a",), ("b",), ("c",)]


def _make(folder: Path, name: str) -> Path:
    """A database of one of the seven kinds, as its own code makes it, with its side tables."""
    path = folder / name
    if name == "memories.db":
        MemoryStore(path).close()
    elif name == "hebbian.db":
        HebbianMatrix(path).close()
    elif name == "crystallizations.db":
        with closing(SoulStore(path)) as store:
            store.link_source_memory("c", "m")
            store._ensure_voice_evolution_table()
    elif name == "works.db":
        WorksStore(path)
    elif name == "kindled_link.db":
        KindledLinkStore(path).close()
    elif name == "patterns.db":  # with a row: its table has a generated column, which takes no value (#854)
        with closing(sqlite3.connect(path)) as conn, conn:
            patterns._setup_patterns_db(conn)
            patterns._save(conn, LearnedPattern("p", "tone", "key", "text", 1, "immature", "", "", None, None, None, [], "1"))
    else:
        with closing(sqlite3.connect(path)) as conn, conn:
            known_names._ensure_tables(conn)
    return path


@pytest.mark.large_grid(reason="S235: a sound database of each of the seven kinds passes, with and without the copy", ids=14)
@pytest.mark.parametrize(
    "name",
    ["memories.db", "hebbian.db", "crystallizations.db", "works.db", "known_names.db", "kindled_link.db", "patterns.db"],
)
@pytest.mark.parametrize("copy", [True, False], ids=["copy", "no-copy"])
def test_a_sound_database_of_each_kind_passes(tmp_path, name, copy):
    path = _make(tmp_path, name)
    if copy:
        shutil.copy(path, sqlite_open.database_copy_path(path))
    workdir = tmp_path / "work"
    workdir.mkdir()

    out = sqlite_open.salvage_database(path, workdir)
    assert out is not None and sqlite_open.row_counts(out) == sqlite_open.row_counts(path)


@pytest.mark.parametrize("copy", [True, False], ids=["copy", "no-copy"])
@pytest.mark.parametrize("reading", READINGS)
def test_text_that_is_not_utf8_is_taken_from_the_copy_or_kept_and_counted(tmp_path, monkeypatch, reading, copy):
    """``b``'s text and time of creation hold one bad byte each way the test of B62 takes them; ``c``'s tags do not."""
    _use(monkeypatch, reading)
    path = _three(tmp_path)
    if copy:
        shutil.copy(path, sqlite_open.database_copy_path(path))
    _spoil(path, "memories", "UPDATE memories SET content = CAST(x'74ff' AS TEXT) WHERE id = 'b'")
    _spoil(path, "memories", "UPDATE memories SET tags_json = CAST(x'5bff5d' AS TEXT) WHERE id = 'c'")
    _bad_index(path, "idx_memories_domain")

    out, tally = _salvaged(path, tmp_path)

    rows = {row[0]: row[1:] for row in _query(out, "SELECT id, content, tags_json FROM memories")}
    assert rows["b"][0] == ("text b" if copy else "t" + chr(65533))
    assert json.loads(rows["c"][1]) == (["t"] if copy else [])  # no JSON with replacement characters: the copy's, else filled in
    assert (len(tally.replaced), len(tally.left_out)) == (2, 0)


@pytest.mark.parametrize("copy", [True, False], ids=["copy", "no-copy"])
def test_text_of_the_works_search_index_that_is_not_utf8_is_mended_too(tmp_path, copy):
    path = _make(tmp_path, "works.db")
    _run(path, "INSERT INTO works_fts (id, title, summary, content) VALUES ('w', 'title', 's', 'body')")
    if copy:
        shutil.copy(path, sqlite_open.database_copy_path(path))
    _spoil(path, "works_fts_content", "UPDATE works_fts_content SET c3 = CAST(x'62ff' AS TEXT)")
    _bad_index(path, "idx_works_type")
    workdir = tmp_path / "work"
    workdir.mkdir()
    tally = sqlite_open.RowTally.new()

    out = sqlite_open.salvage_database(path, workdir, tally=tally)

    assert _query(out, "SELECT id, content FROM works_fts") == [("w", "body" if copy else "b" + chr(65533))]
    assert (len(tally.replaced), len(tally.left_out)) == (1, 0)


@pytest.mark.parametrize("newer_copy", [True, False], ids=["newer-copy", "no-copy"])
def test_the_add_back_reads_a_kept_file_of_an_older_layout(tmp_path, newer_copy):
    path = _three(tmp_path)
    if newer_copy:
        shutil.copy(path, sqlite_open.database_copy_path(path))
    _drop_added(path)
    unread: list[str] = []

    assert sorted(read_source_memories(tmp_path, unread=unread)) == ["a", "b", "c"] and not unread


@pytest.mark.parametrize("table", ["memories", "hebbian_edges"])
def test_the_add_back_takes_nothing_from_a_table_that_is_not_as_the_app_makes_it(tmp_path, table):
    _pair(tmp_path)
    name = "memories.db" if table == "memories" else "hebbian.db"
    _run(tmp_path / name, f"ALTER TABLE {table} ADD COLUMN stray TEXT")
    unread: list[str] = []

    edges = read_source_edges(tmp_path, unread=unread)
    memories = read_source_memories(tmp_path, unread=unread)

    assert (len(memories), len(edges)) == ((0, 4) if table == "memories" else (5, 0)) and len(unread) == 1


# ---- rows the program could not place (#881 step 72, build answer B87) ---------------------------------------------------------


def _many(folder: Path, older: bool = False) -> Path:
    """Memories on many pages; ``older``: written before the columns that the store adds."""
    path = _three(folder)
    if older:
        _drop_added(path)
    row = {name: value for name, value in _row(path, "a").items() if name != "rowid"}
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.executemany(
            f"INSERT INTO memories ({', '.join(row)}) VALUES ({', '.join('?' * len(row))})",
            [tuple({**row, "id": f"m{n}", "content": f"{n} " + "x" * 900}.values()) for n in range(300)],
        )
    if older:
        MemoryStore(path).close()  # adds the columns
    return path


def _zero(db: Path, table: str) -> None:
    """Overwrite the page above ``table``'s leaves."""
    _overwrite(db, _query(db, f"SELECT rootpage FROM sqlite_master WHERE name = '{table}'")[0][0] - 1)


def _delete_a_block(db: Path) -> None:
    _run(db, "PRAGMA secure_delete = OFF", "DELETE FROM memories WHERE rowid BETWEEN 40 AND 140")


@_HAS_PROGRAM
@pytest.mark.parametrize(
    ("before", "older"),
    [(None, False), (_delete_a_block, False), (None, True), (_earlier_salvage, False)],
    ids=["root", "deleted-stay-deleted", "older-layout", "salvaged-before"],
)
def test_rows_that_the_key_index_lists_go_back(tmp_path, monkeypatch, before, older):
    _use(monkeypatch, "program")
    path = _many(tmp_path, older)
    if before:
        before(path)
    rows = "SELECT rowid, id, content, state, peak_emotion_intensity FROM memories ORDER BY id"
    lost = "SELECT name FROM sqlite_master WHERE name LIKE 'lost%' ORDER BY name"
    original, earlier = _query(path, rows), _query(path, lost)  # an earlier salvage's tables stay, this one's goes
    _zero(path, "memories")

    out, _ = _salvaged(path, tmp_path)

    assert _query(out, rows) == original
    if before is not _delete_a_block:  # there the rows of free pages stay where the program put them
        # 3.55.0 also leaves a page of the search index (two values) there; a table left empty is not named
        for (name,) in set(_query(out, lost)) - set(earlier):
            assert _query(out, f"SELECT DISTINCT nfield FROM {name}") == [(2,)]


@_HAS_PROGRAM
def test_a_listed_row_is_mended_or_stays_where_it_is(tmp_path, monkeypatch):
    _use(monkeypatch, "program")
    path = _many(tmp_path)
    _spoil(path, "memories", "UPDATE memories SET importance = 'abc' WHERE id = 'a'")
    _spoil(path, "memories", "UPDATE memories SET id = '' WHERE id = 'b'")
    _zero(path, "memories")

    out, tally = _salvaged(path, tmp_path)

    assert _query(out, "SELECT id, importance FROM memories WHERE id IN ('a', 'c') ORDER BY id") == [("a", 0.0), ("c", 7.0)]
    assert (len(tally.replaced), len(tally.left_out)) == (1, 1)
    assert _query(out, "SELECT c0 FROM lost_and_found WHERE nfield > 2") == [("",)], "a row not taken is not thrown away"


class _Faulting:
    """A connection on which looking up the key ``h`` fails."""

    def __init__(self, conn: sqlite3.Connection, fault: sqlite3.Error) -> None:
        self.conn, self.fault = conn, fault

    def execute(self, sql: str, args: tuple = ()):
        if args[:1] == ("h",):
            raise self.fault
        return self.conn.execute(sql, args)


_LOST = [  # (number of values, row number, key, value): each in doubt but the first three, two of which are one row
    *[(3, 1, "a", "placed"), (3, 4, "d", "twice"), (3, 4, "d", "twice"), (3, 9, "z", "unlisted"), (3, 2, "b", "in two")],
    *[(3, 3, "c", "differs"), (3, 3, "c", "from this"), (3, 5, "e", "held"), (4, 6, "f", "too wide"), (3, 7, "g", "freed")],
    (3, 8, "h", "its lookup fails"),
]
_WHOLE_LIST = {"a": "placed", "d": "twice", "y": "e"}  # "y" holds the row number that "e" is listed under
_ONE_PAGE_TWICE = ("PRAGMA writable_schema = ON", "UPDATE sqlite_master SET rootpage = 2 WHERE name = 'u'")


@pytest.mark.parametrize(
    ("spoil", "wanted", "fault", "held"),
    [
        pytest.param((), {}, None, _WHOLE_LIST | {"h": "its lookup fails"}, id="sound-list"),
        pytest.param((), {}, _fault(sqlite3.SQLITE_CORRUPT), _WHOLE_LIST, id="one-lookup-fails"),
        pytest.param((), {}, _fault(sqlite3.SQLITE_BUSY), None, id="a-held-file-raises"),
        pytest.param((), {"missing": {}}, None, {"y": "e"}, id="not-the-app-s-tables"),
        pytest.param(_ONE_PAGE_TWICE, {}, None, {"y": "e"}, id="one-page-twice"),
    ],
)
def test_a_row_in_doubt_is_not_placed(tmp_path, spoil, wanted, fault, held):
    path = tmp_path / "file.db"
    tables = [f"CREATE TABLE {name}(k TEXT, v TEXT, w TEXT, PRIMARY KEY(k, w))" for name in ("t", "u")]
    _run(path, *tables, "CREATE TABLE gone(x)", "DROP TABLE gone", "INSERT INTO u (rowid, k, w) VALUES (2, 'b', 'w')")
    _run(path, *(f"INSERT INTO t (rowid, k, w) VALUES ({number}, '{key}', 'w')" for number, key in enumerate("abcdefgh", 1)))
    free_page = path.stat().st_size // 4096  # the dropped table's, the last one
    _run(path, *spoil)
    layout = {name: {"k": "TEXT", "v": "TEXT", "w": "TEXT"} for name in ("t", "u")} | wanted
    lost = "CREATE TABLE lost_and_found(rootpgno, pgno, nfield, id, c0, c1, c2)"
    paths = [tmp_path / "recovered", tmp_path / "out"]
    for made in paths:
        _run(made, lost, *tables, "INSERT INTO t (rowid, k, v, w) VALUES (5, 'y', 'e', 'w')")
        with closing(sqlite3.connect(made)) as conn, conn:
            conn.executemany(
                "INSERT INTO lost_and_found VALUES (0, ?, ?, ?, ?, ?, 'w')",
                [(free_page if key == "g" else 2, count, number, key, value) for count, number, key, value in _LOST],
            )
    hourly = sqlite_open.CopyRows(tmp_path / "no-copy")

    with closing(sqlite3.connect(paths[0])) as src, closing(sqlite3.connect(paths[1])) as dst:
        with closing(sqlite3.connect(path)) as first:
            damaged = first if fault is None else _Faulting(first, fault)
            place = partial(sqlite_open._place_listed, src, dst, damaged, ["t", "u"], (layout, layout))
            if held is None:
                with pytest.raises(sqlite3.OperationalError):
                    place(hourly=hourly, tally=sqlite_open.RowTally.new())
                return
            place(hourly=hourly, tally=sqlite_open.RowTally.new())
        assert dict(dst.execute("SELECT k, v FROM t")) == held


def test_the_list_of_free_pages_takes_in_the_wal_and_is_checked(tmp_path):
    path, kept = tmp_path / "live.db", tmp_path / "kept.db"
    with closing(sqlite3.connect(path)) as conn:
        conn.executescript(
            "PRAGMA journal_mode = WAL; CREATE TABLE t(x); INSERT INTO t VALUES (zeroblob(99999));"
            "PRAGMA wal_checkpoint(TRUNCATE); DELETE FROM t;"
        )
        [(count,)] = conn.execute("PRAGMA freelist_count").fetchall()
        for suffix in ("", "-wal"):
            shutil.copyfile(f"{path}{suffix}", f"{kept}{suffix}")

    assert len(sqlite_open._free_pages(kept)) == count > 0
    sqlite_open.write_bytes_at(kept, 39, bytes([count + 1]))  # the header's count of free pages
    assert sqlite_open._free_pages(kept) is None


# ---- memories and links that nothing confirms (#881 step 73, build answer B87Q) ----------------------------------------------


@_HAS_PROGRAM
@pytest.mark.parametrize(
    ("confirmed", "copy", "answer"),
    [(True, False, "no"), (True, False, "yes"), (False, False, "yes"), (False, True, "no"), (False, True, "yes")],
    ids=["some-no", "some-yes", "none-yes", "copy-no", "copy-yes"],
)
def test_unconfirmed_rows_are_asked_about_in_a_second_question(
    persona, starts, _no_real_stop, monkeypatch, confirmed, copy, answer
):
    _use(monkeypatch, "program")
    path = _many(persona)
    chain = {tuple(sorted((f"m{n}", f"m{n + 1}"))) for n in range(150, 299)}  # enough links for more than one page
    every = chain | {("a", "b"), ("a", "m80"), ("a", "m50")}  # the links
    with closing(HebbianMatrix(persona / "hebbian.db")) as matrix:
        for one, other in every:
            matrix.strengthen(one, other, delta=0.5)
    with closing(HebbianMatrix(persona / "hebbian.db")) as matrix:
        matrix.strengthen("b", "gone", delta=0.5)  # no such memory
    forgotten = {"memory_id": "m50", "forgotten_at_iso": "2026-03-01T00:00:00+00:00"}
    (persona / "forgotten_memories.jsonl").write_text(json.dumps(forgotten) + "\n", encoding="utf-8")
    _new_process()
    _run(path, "UPDATE memories SET content = '' WHERE id = 'm90'")
    ids = "SELECT id FROM memories"
    before = {i for (i,) in _query(path, ids)}
    if copy:  # that the restore cannot use
        _copies(persona)
        _edit_record(persona, "counter", "memories.db")
        _run(path, "UPDATE memories SET id = 'new', content = 'after the copy' WHERE id = 'm200'")
    if confirmed:  # a deleted block: its rows stand on free pages, where no index lists them
        _delete_a_block(path)
        kept = {i for (i,) in _query(path, ids)}
        _zero(persona / "hebbian.db", "hebbian_edges")  # its key index puts every link back, the one without a memory too
    else:  # the key index is damaged too
        _zero(path, "sqlite_autoindex_memories_1")
    _zero(path, "memories")
    if not (confirmed or copy):  # every link is offered too
        _zero(persona / "hebbian.db", "sqlite_autoindex_hebbian_edges_1")
        _zero(persona / "hebbian.db", "hebbian_edges")
    _write_note(persona)
    seen: list[str] = []
    steps = [
        lambda: _press(persona, "yes", 1),
        lambda: (seen.append(_note(persona)["words"]), _press(persona, "close", 2)),
    ]
    goes_on = confirmed or copy  # else no memory would go in without them
    if not goes_on:
        steps.append(lambda: _press(persona, "no", 3))  # which changes nothing: the next press still counts
    steps.append(lambda: _press(persona, answer, 4))

    db_repair.run_repair(persona, sleep=_user(*steps))

    links_in = {tuple(sorted(row)) for row in _query(persona / "hebbian.db", "SELECT memory_a, memory_b FROM hebbian_edges")}
    got = {i for (i,) in _query(persona / "memories.db", ids)}
    assert "like a memory" in seen[0] or "like memories" in seen[0]
    assert ("If you say no, nothing is changed" in seen[0]) is (not goes_on)
    assert _note(persona) is None and ("m50" in got) is copy, "the copy's own rows are not looked through"
    assert len(_query(persona / "memories.db", "SELECT 1 FROM memories_fts")) == len(got)
    if answer == "no":
        assert got == (kept if confirmed else before)
        assert links_in == (chain | {("a", "b")} if confirmed else every)
        assert not confirmed or "1 link that belongs to" in seen[0]
    else:
        assert {"a", "m80", "m90"} <= got <= before | {"new"} and ("new" in got) is copy
        assert links_in == (every if copy else every - {("a", "m50")})


@_HAS_PROGRAM
@pytest.mark.parametrize(
    ("code", "confirmed", "state"),
    [(sqlite3.SQLITE_ERROR, True, None), (sqlite3.SQLITE_IOERR, True, "failed"),
     (sqlite3.SQLITE_ERROR, False, "cannot_be_read_or_fixed")],
    ids=["content-fault", "disk-fault", "nothing-confirmed"],
)  # fmt: skip
def test_a_fault_while_the_offer_is_prepared(persona, starts, _no_real_stop, monkeypatch, code, confirmed, state):
    _use(monkeypatch, "program")
    path = _many(persona)
    HebbianMatrix(persona / "hebbian.db").close()
    _new_process()
    if confirmed:
        _delete_a_block(path)
    else:
        _zero(path, "sqlite_autoindex_memories_1")
    _zero(path, "memories")
    _write_note(persona)
    fault = sqlite3.OperationalError("no such table: lost_and_found")
    fault.sqlite_errorcode = code
    monkeypatch.setattr(db_repair, "put_unconfirmed", Mock(side_effect=fault))

    with contextlib.suppress(Killed):  # a failed attempt is tried again for ever
        db_repair.run_repair(persona, sleep=_user(*[lambda: _press(persona, "yes", 1)] * (state is None)))

    note = _note(persona)
    assert (note and note["state"]) == state
    assert state is not None or "could not be prepared" in (persona / dev_constants.HEARTBEAT_LOG_NAME).read_text()


@_HAS_PROGRAM
def test_with_every_offered_memory_left_out_the_file_gives_nothing(persona, starts, _no_real_stop, monkeypatch):
    _use(monkeypatch, "program")
    path = _three(persona)
    lines = [{"memory_id": name, "forgotten_at_iso": "2026-03-01T00:00:00+00:00"} for name in "abc"]
    (persona / "forgotten_memories.jsonl").write_text("".join(f"{json.dumps(x)}\n" for x in lines), encoding="utf-8")
    HebbianMatrix(persona / "hebbian.db").close()
    _new_process()
    _zero(path, "sqlite_autoindex_memories_1")
    _zero(path, "memories")
    _write_note(persona)

    db_repair.run_repair(persona, sleep=_user())  # nothing is asked: a wait would be a kill

    assert _note(persona)["state"] == "cannot_be_read_or_fixed"


def test_two_offered_rows_under_one_number_both_go_in(tmp_path):
    path = _three(tmp_path)
    lost = tmp_path / "recovered"
    _run(lost, "CREATE TABLE lost_and_found(rootpgno, pgno, nfield, id, c0, c1, c2, c3, c4, c5, c6, c7, c8)")
    chosen = []
    with closing(sqlite3.connect(lost)) as conn, conn:
        for own_number, name in enumerate(("x", "y"), 1):
            when = "2026-01-01T00:00:00+00:00"
            row = [name, "text", "event", "d", "{}", "[]", 1.0, 1.0, when]
            conn.execute(f"INSERT INTO lost_and_found VALUES (0, 2, 9, 1, {', '.join('?' * 9)})", row)
            columns = [c for c in _row(path, "a") if c != "rowid"][:9]
            values = dict(zip(columns, row, strict=True)) | {"rowid": 1}
            chosen.append([sqlite_open.Unconfirmed("lost_and_found", own_number, "memories", values, False)])

    sqlite_open.put_unconfirmed(lost, chosen, path, "memories", made_from=False)

    assert {i for (i,) in _query(path, "SELECT id FROM memories")} == {"a", "b", "c", "x", "y"}


@pytest.mark.parametrize(
    ("spoil", "offered"),
    [(None, {1: False, 2: False, 9: False}), ("free-list", {1: False, 2: False, 9: False}), ("tables", {})],
    ids=["sound", "free-list-damaged", "list-of-tables-fails"],
)
def test_only_rows_that_look_like_memories_are_offered(tmp_path, spoil, offered):
    path = _three(tmp_path)
    row = _row(path, "a")
    del row["rowid"]
    full = list(row.values())
    older = full[: len(full) - len(sqlite_open._app_layouts("memories.db")[1]["memories"]) + 13]
    values = [full, older, [None, *full[1:]], [*full[:6], "abc", *full[7:]], full[:12], [*full, "extra"], full, full]
    # a vector that is not finite keeps no memory back: it is mended as the memory is put
    values.append(list((row | {"embedding": struct.pack("<f", float("nan"))}).values()))
    wide = len(full) + 1
    recovered, out = tmp_path / "recovered", tmp_path / "out"
    shutil.copyfile(path, out)
    table = f"CREATE TABLE lost_and_found(rootpgno, pgno, nfield, id, {', '.join(f'c{n}' for n in range(wide))})"
    for made in (recovered, out):  # the program's file, and the new file with its copy of the table
        with closing(sqlite3.connect(made)) as conn, conn:
            conn.execute(table)
            for number, found in enumerate(values, 1):
                marks = ", ".join("?" * (4 + wide))
                padded = [*found, *[None] * (wide - len(found))]
                conn.execute(f"INSERT INTO lost_and_found VALUES ({marks})", (0, 2, len(found), 50 + number, *padded))
    # a text that is not UTF-8, which the copy step writes into the new file as ordinary text
    _run(recovered, "UPDATE lost_and_found SET c1 = CAST(X'ff' AS TEXT) WHERE rowid = 7")
    _run(out, "DELETE FROM lost_and_found WHERE rowid = 8")  # placed: taken from the new file's table
    expected = sqlite_open._expected_layout(path)
    if spoil == "tables":
        expected = ({**expected[0], "gone": {}}, expected[1])
    if spoil == "free-list":
        sqlite_open.write_bytes_at(path, 39, b"\x09")
    offer: list = []

    with closing(sqlite3.connect(recovered)) as src, closing(sqlite3.connect(out)) as dst:
        src.text_factory = sqlite_open.decoded_text
        with closing(sqlite3.connect(path)) as first:
            hourly, tally = sqlite_open.CopyRows(tmp_path / "no-copy"), sqlite_open.RowTally.new()
            sqlite_open._place_listed(src, dst, first, ["memories"], expected, hourly=hourly, tally=tally, offer=offer)

    assert {found.number: found.freed for found in offer} == offered


def test_of_differing_rows_the_one_off_a_free_page_is_offered(tmp_path):
    path = _three(tmp_path)

    def found(number: int, ident: str, text: str, freed: bool = False) -> sqlite_open.Unconfirmed:
        row = {"id": ident, "content": text, "rowid": number}
        return sqlite_open.Unconfirmed("lost_and_found", number, "memories", row, freed)

    offer = [
        *[found(1, "copies", "same"), found(2, "copies", "same")],
        *[found(3, "old", "before", freed=True), found(4, "old", "now")],
        *[found(5, "undecided", "one"), found(6, "undecided", "two")],
        found(7, "a", "held already"),
    ]

    chosen = sqlite_open.choose_unconfirmed(offer, path, "memories")

    assert [[one.number for one in copies] for copies in chosen] == [[1, 2], [4]]


@_HAS_PROGRAM
@pytest.mark.parametrize("answer", ["no", "yes"])
def test_the_unused_copy_is_compared_with_what_the_second_answer_puts_in(
    persona, starts, _no_real_stop, monkeypatch, answer
):
    _use(monkeypatch, "program")
    path = _many(persona)
    HebbianMatrix(persona / "hebbian.db").close()
    _new_process()
    every = {i for (i,) in _query(path, "SELECT id FROM memories")}
    _copies(persona)
    _edit_record(persona, "counter", "memories.db")  # no restore; the damaged file is read, the copy is not used
    _delete_a_block(path)
    _zero(path, "memories")
    _write_note(persona)
    compare, found = recovery.compare_with_copy, []
    monkeypatch.setattr(recovery, "compare_with_copy", lambda *args: found.append(compare(*args)) or found[-1])

    db_repair.run_repair(persona, sleep=_user(lambda: _press(persona, "yes", 1), lambda: _press(persona, answer, 2)))

    missing = every - {i for (i,) in _query(path, "SELECT id FROM memories")}
    assert ("m80" in missing) is (answer == "no")
    assert [new.memories for new in found] == [len(missing)], "only what the yes did not put in is offered again"
    [folder] = _offers(persona)  # a no does not drop it
    recovery.add_back(persona, folder)
    assert {i for (i,) in _query(path, "SELECT id FROM memories")} == every


# ---- what only an unused hourly copy holds (build answer B94) ----------------------------------------------------------------


def _older_pair_beside_a_copy(persona: Path) -> dict[str, str]:
    """An older, damaged ``memories.db`` of ``old`` and ``kept`` with a ``hebbian.db`` whose only link, to ``new``, is in its
    ``-wal``; a sound hourly copy that also holds ``new``, ``forgotten`` and ``merged``; the pair's record lost and its change
    logs unreadable."""
    ids: dict[str, str] = {}

    def create(*names: str) -> None:
        with closing(MemoryStore(persona / "memories.db")) as store:
            for name in names:
                ids[name] = store.create(Memory.create_new(content=name, memory_type="event", domain="d"))

    create("old", "kept")
    older = (persona / "memories.db").read_bytes()
    create("new", "forgotten", "merged")
    with closing(HebbianMatrix(persona / "hebbian.db")) as matrix:
        matrix.strengthen(ids["old"], ids["new"], delta=0.5)
        links = {suffix: (persona / f"hebbian.db{suffix}").read_bytes() for suffix in ("", "-wal")}
        for other in ("kept", "forgotten", "merged"):
            matrix.strengthen(ids["old"], ids[other], delta=0.5)
    _copies(persona)
    with closing(MemoryStore(persona / "memories.db")) as store:
        graveyard.append(
            persona, memory=store.get(ids["forgotten"]), salience_at_drop=0.0, lived_age_hours=0.0, reason="test",
            inputs=SalienceInputs(emotion=0.0, hebbian=0.0, recall=0.0, soul=0.0, freshness=0.0),
        )
        dedup_sweep._archive_preimage(persona, store.get(ids["merged"]))
    (persona / "memories.db").write_bytes(older)
    for suffix, data in links.items():
        (persona / f"hebbian.db{suffix}").write_bytes(data)
    (persona / "hebbian.db-shm").unlink(missing_ok=True)
    (persona / dev_constants.DB_PAIR_RECORD_FILENAME).unlink()
    for log in (persona / dev_constants.CHANGE_LOG_DIRNAME).glob("*.db"):
        log.write_bytes(GARBAGE)
    _bad_index(persona / "memories.db", "idx_memories_domain")
    _new_process()
    _write_note(persona)
    return ids


def _offers(persona: Path) -> dict[str, dict]:
    files = question_notice.read(persona)["files"]
    return {name: entry for name, entry in files.items() if entry["question"] == question_notice.ADD_BACK}


@pytest.mark.parametrize(
    ("without", "memories", "links"),
    [
        pytest.param(None, {"new"}, {"kept", "new"}, id="both-copies"),
        pytest.param("hebbian.db", {"new"}, {"new"}, id="no-hebbian-copy"),
        pytest.param("memories.db", set(), {"kept"}, id="no-memories-copy"),
    ],
)
def test_what_only_an_unused_copy_holds_is_offered_and_added_back(
    persona, starts, _no_real_stop, monkeypatch, without, memories, links
):
    ids = _older_pair_beside_a_copy(persona)
    if without:
        (persona / f"{without}.bak1").unlink()
    else:  # a question already stands, and the first swap fails: one question and one folder for the copy all the same
        standing = "damaged_files/2020-01-01T00-00-00Z"
        offer = recovery.add_back_offer(persona, standing, frozenset({standing}), "then", "the log is lost")
        recovery.write_add_back(persona, offer._replace(found_at=_note(persona)["found_at"]))
        swap, failed = db_repair._swap, []

        def fails_once(*args, **kwargs):
            if not failed:
                failed.append(True)
                raise OSError(errno.EIO, "the disk")
            swap(*args, **kwargs)

        monkeypatch.setattr(db_repair, "_swap", fails_once)
    waits = iter(range(1, 2000))

    def press(_seconds: float) -> None:
        stamp = next(waits)
        if _note(persona)["state"] == "salvage_question":
            _press(persona, "yes", stamp)

    db_repair.run_repair(persona, sleep=press)

    [(folder, entry)] = _offers(persona).items()
    assert len(entry["folders"]) == (1 if without else 2)
    assert entry["compared"] == "yes" and "by the file itself. That copy" in entry["why"]
    assert UNTIL_DAY_PATTERN.search(entry["why"]), "a repair can still write the day anew"
    if without == "memories.db":  # filled with a copy: the live file is never the kept one
        assert not (persona / without).samefile(persona / next(f for f in entry["folders"]) / without)
    recovery.add_back(persona, folder)
    names = {mid: name for name, mid in ids.items()}
    found = {names[mid] for [mid] in _query(persona / "memories.db", "SELECT id FROM memories")}
    assert found == {"old", "kept"} | memories
    edges = _query(persona / "hebbian.db", "SELECT memory_a, memory_b FROM hebbian_edges")
    assert {names[b] if names[a] == "old" else names[a] for a, b in edges} == links


@pytest.mark.parametrize("copies", ["nothing-new", "damaged", "unreadable", "uncomparable"])
def test_a_copy_that_offers_nothing_asks_nothing_and_stops_nothing(persona, starts, _no_real_stop, monkeypatch, copies):
    _older_pair_beside_a_copy(persona)
    waits: list = []
    if copies == "nothing-new":  # no copy of the memories, and the copy of the links holds none
        (persona / "memories.db.bak1").unlink()
        _run(persona / "hebbian.db.bak1", "DELETE FROM hebbian_edges")
    elif copies == "damaged":
        for name in PAIR:
            (persona / f"{name}.bak1").write_bytes(GARBAGE)
    elif copies == "uncomparable":  # #838 B99 row 28: once for each reason, over three attempts
        reasons, swap = ["the disk", "the disk", "another"], db_repair._swap

        def cannot(*args):  # the fault's text names the attempt's own folder
            raise OSError(errno.EIO, reasons.pop(0), str(args[-1]))

        def fails_twice(*args, **kwargs):
            if reasons:
                raise OSError(errno.EIO, "the swap")
            swap(*args, **kwargs)

        monkeypatch.setattr(db_repair.recovery, "compare_with_copy", cannot)
        monkeypatch.setattr(db_repair, "_swap", fails_twice)
        waits = [lambda: None] * 4
    else:
        holds = db_repair.copy_holds_its_table

        def fails(path: Path, name: str) -> bool:
            if path.name.endswith(".bak1"):
                raise OSError(errno.EIO, "the disk")
            return holds(path, name)

        monkeypatch.setattr(db_repair, "copy_holds_its_table", fails)

    db_repair.run_repair(persona, sleep=_user(lambda: _press(persona, "yes", 1), *waits))

    assert _note(persona) is None and starts == ["bob"] and not _offers(persona)
    assert len(_kept(persona, "memories.db")) == 1, "the swap's own folder alone"
    log = (persona / dev_constants.HEARTBEAT_LOG_NAME).read_text(encoding="utf-8")
    rows = {"nothing-new": 0, "damaged": 2, "unreadable": 1, "uncomparable": 2}[copies]
    assert log.count("the app cannot tell what it holds") == rows


@pytest.mark.parametrize("replay", ["works", "raises"])
def test_the_newest_memory_that_only_the_change_log_holds_is_offered(
    persona, starts, _no_real_stop, monkeypatch, caplog, replay
):
    _pair(persona)
    _copies(persona)
    with closing(MemoryStore(persona / "memories.db")) as store:
        store.create(Memory.create_new(content="newest", memory_type="event", domain="d"))
    _new_process()
    original = _content(persona)[0]
    _edit_record(persona, "counter")  # no restore
    (persona / "memories.db").write_bytes(GARBAGE)
    if replay == "raises":
        monkeypatch.setattr(db_repair, "_replay", Mock(side_effect=MemoryError))
    _write_note(persona)

    _agree(persona)

    assert starts == ["bob"]
    if replay == "raises":
        assert not _offers(persona) and "could not be put on the hourly copies (MemoryError)" in caplog.text
        return
    [(folder, entry)] = _offers(persona).items()
    assert re.match(
        r"Some of Bob's memories, or links between them, are missing after the repair\. The hourly backup of [^.]+ and the "
        r"changes recorded after it still hold them\. Add them back\? Memories that were deleted",
        entry["why"],
    )
    recovery.add_back(persona, folder)
    assert sorted(row[:2] for row in _content(persona)[0]) == sorted(row[:2] for row in original)


@pytest.mark.parametrize("way", ["restore", "salvage"])
def test_a_repair_of_the_links_sends_nothing_until_a_link_is_resumed(persona, starts, _no_real_stop, monkeypatch, way):
    """#838 B103. The relay ignores every ack: it serves an old reply leg and an undated opening at each fetch."""
    db = persona / "kindled_link" / "kindled_link.db"
    db.parent.mkdir()
    me, her = (KindledIdentity(Ed25519PrivateKey.generate()) for _ in range(2))
    then = datetime.now(UTC) - timedelta(minutes=10)
    with closing(KindledLinkStore(db)) as mine, closing(KindledLinkStore(":memory:")) as hers:
        for store, peer, state in [(hers, me, "paired"), (mine, her, "paired")] + [
            (mine, KindledIdentity(Ed25519PrivateKey.generate()), s) for s in ("pending_remote", "revoked", "blocked")
        ]:
            store.upsert_peer(peer_id=peer.key_id, identity_pub_hex=peer.public_bytes.hex(), fingerprint=state,
                              consent_state=state, relay_url="r", relay_mailbox="m", now=then)  # fmt: skip
        reply = on_session_open(hers, her, envelope=open_session(mine, me, peer_id=her.key_id, now=then), now=then)
        complete_session(mine, me, reply_envelope=reply, now=then)
        undated = open_session(hers, her, peer_id=me.key_id, now=then) | {"created_at": "soon"}
        undated["signature"] = sign_envelope(undated, her)
        mine.save_draft(peer_id=her.key_id, session_id=reply["session_id"], payload_json='{"body": "b"}', now=then)
        mine.queue_rotation_notice(her.key_id, '{"expires_at": "2999-01-01T00:00:00Z"}', then)
    _new_process()
    if way == "restore":
        assert db_copy.copy_databases(persona)
        db.write_bytes(GARBAGE)
    else:
        _bad_index(db, "sqlite_autoindex_transcript_1")
    damaged, hold, unchanged = db.read_bytes(), KindledLinkStore.hold_links, []

    def fails_once(store, now):
        if not unchanged:
            raise OSError("injected")
        return hold(store, now)

    monkeypatch.setattr(KindledLinkStore, "hold_links", fails_once)
    _write_note(persona, ["kindled_link/kindled_link.db"])
    waits = [lambda: _press(persona, "yes", 1)] if way == "salvage" else []

    db_repair.run_repair(persona, sleep=_user(*waits, lambda: unchanged.append(db.read_bytes() == damaged)))

    assert unchanged == [True] and _note(persona) is None
    _new_process()
    pushed: list[dict] = []
    relay = Mock(push=pushed.append, fetch=lambda: [{"id": "1", "envelope": reply}, {"id": "2", "envelope": undated}])
    with closing(KindledLinkStore(db)) as mine:
        tick = partial(run_kindled_link_tick, persona, store=mine, identity=me, relay_client=relay, provider=Mock(),
                       config=Mock(kindled_link_enabled=True), throttle=Mock(should_yield=lambda: False),
                       gate=Mock(review=lambda *a, **k: GateDecision(action="send")))  # fmt: skip
        tick(now=datetime.now(UTC))
        states = dict(_query(db, "SELECT fingerprint, consent_state FROM peers"))
        assert states == {"paired": "paused", "pending_remote": "revoked", "revoked": "revoked", "blocked": "blocked"}
        assert pushed == [] and not mine.get_pending_drafts()
        mine.set_consent(her.key_id, "paired", datetime.now(UTC))
        tick(now=datetime.now(UTC) + timedelta(hours=1))
        assert _query(db, "SELECT COUNT(*) FROM session_keys") == [(0,)], "neither handshake was taken for an opening"
    notice, opening = pushed
    assert "session_open" not in notice and opening["session_id"] not in (reply["session_id"], undated["session_id"])
    (told,) = question_notice.read(persona)["info"]
    assert ("put back as they were on" if way == "restore" else "rebuilt from a damaged file") in told["why"]


def test_the_room_check_counts_a_wal_that_an_earlier_attempt_moved_aside(persona, monkeypatch):
    _pair(persona)
    databases = [persona / name for name in PAIR]
    monkeypatch.setattr(db_repair.shutil, "disk_usage", lambda _: shutil._ntuple_diskusage(1, 1, 1 << 20))
    db_repair._check_room(persona, databases)  # a MiB is enough for the small pair
    kept = sqlite_open.link_aside(databases[0], persona, "2026-01-01T00-00-00.000000Z")
    kept.with_name(kept.name + "-wal").write_bytes(b"x" * (1 << 20))
    os.utime(databases[0], (0, 0))  # not written since it was kept
    with pytest.raises(OSError, match="not enough free space"):
        db_repair._check_room(persona, databases)
