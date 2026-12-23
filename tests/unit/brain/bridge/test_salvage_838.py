"""#838 step 34 (spec 8.11, 8.12; A-51, A-59, A-60, A-63): the salvage of a damaged database that has no verified copy.

Synthetic persona "bob" only. The "program" reading uses the machine's own ``sqlite3`` in the place of the bundled one (the
pinned 3.55.0 is checked by the build that ships it) and is skipped where there is none. The repair's ``sleep`` is replaced:
it is where the test is the user, so no test waits.
"""

from __future__ import annotations

import json
import os
import shutil
import sqlite3
import struct
import sys
from collections.abc import Callable
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path

import pytest

from brain import dev_constants
from brain.bridge import daemon, db_repair, stop_everything
from brain.health import damage_note, db_copy
from brain.health.anomaly import BrainIntegrityError
from brain.memory import db_health
from brain.memory.hebbian import MAX_WEIGHT, HebbianMatrix
from brain.memory.store import Memory, MemoryStore
from brain.recovery.source_reader import read_source_edges
from brain.utils import log_throttle, sqlite_open
from brain.utils.time import parse_filename_safe_timestamp
from brain.works.store import WorksStore

PAIR = ["memories.db", "hebbian.db"]
NOTE = dev_constants.DAMAGE_NOTE_FILENAME
GARBAGE = b"not a database " * 400
SQLITE3 = shutil.which("sqlite3")
_HAS_PROGRAM = pytest.mark.skipif(SQLITE3 is None, reason="no sqlite3 program on this machine")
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
    source = tmp_path / "works.db"
    original = _numbered(source)
    damage(source)
    damaged = source.read_bytes()
    workdir = tmp_path / "work"
    workdir.mkdir()

    out = sqlite_open.salvage_database(source, workdir)

    assert source.read_bytes() == damaged, "only copies are opened"
    if out is None:
        assert reading == "python" and damage in (_header17, _half), "the figures of appendix N, 8.11"
        return
    rows = _query(out, "SELECT * FROM m ORDER BY id")
    assert set(rows) <= set(original), "no row is altered or made up"
    if damage in (_index_garbage, _header17):
        assert rows == original
    else:
        assert len(rows) > (1000 if reading == "program" else 100)
    assert _query(out, "PRAGMA integrity_check") == [("ok",)]


@pytest.mark.parametrize(
    "program",
    [
        pytest.param("not-a-program", id="will-not-start"),
        pytest.param(sys.executable, id="exits-with-an-error"),
        pytest.param("timeout", id="time-limit", marks=_HAS_PROGRAM),
        pytest.param("page-cap", id="page-cap", marks=_HAS_PROGRAM),
    ],
)
def test_a_program_that_cannot_be_used_leaves_python_s_reading(tmp_path, monkeypatch, program):
    if program == "timeout":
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
    source = tmp_path / "works.db"
    original = _numbered(source)
    _index_garbage(source)
    workdir = tmp_path / "work"
    workdir.mkdir()

    assert _query(sqlite_open.salvage_database(source, workdir), "SELECT * FROM m ORDER BY id") == original


@pytest.mark.parametrize("reading", READINGS)
def test_a_damaged_search_index_and_text_that_is_not_utf8_cost_no_work(tmp_path, monkeypatch, reading):
    _use(monkeypatch, reading)
    source = tmp_path / "works.db"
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
    source = folder / "works.db"
    original = _numbered(source)
    _header17(source)  # Python reads nothing of this: the rows can only be the program's

    out = sqlite_open.salvage_database(source, folder / "work")

    assert _query(out, "SELECT * FROM m ORDER BY id") == original


def test_a_full_disk_is_not_taken_for_an_unreadable_database(tmp_path, monkeypatch):
    source = tmp_path / "works.db"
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
    source = tmp_path / "works.db"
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
    held = {99: MAX_WEIGHT, -3: 0, "junk": 0}
    wanted = [(a, b, held[altered[(a, b)]] if (a, b) in altered else w) for a, b, w in original[1]]
    _bad_index(persona / "hebbian.db", "idx_hebbian_a")
    before = _bytes(persona)
    other = _press(persona, "yes", 1, question="replace")
    _write_note(persona)
    seen: list = []

    def look(answer: str | None) -> Callable[[], None]:
        def step() -> None:
            assert _bytes(persona) == before and not _kept(persona, "memories.db"), "nothing before the yes"
            seen.append((_note(persona)["state"], _note(persona)["words"]))
            assert not list(persona.glob("question_request_0000000000002.json")), "a no is taken"
            if answer:
                _press(persona, answer, 2 if answer == "no" else 3)

        return step

    db_repair.run_repair(persona, sleep=_user(look("no"), lambda: None, look("yes")))

    assert [state for state, _ in seen] == ["salvage_question"] * 2
    assert "memories: 5" in seen[0][1] and "hebbian_edges: 4" in seen[0][1] and "suspect" in seen[0][1]
    assert _note(persona) is None and starts == ["bob"] and other.exists()
    assert [p.name for p in persona.glob("question_request*")] == [other.name]
    assert _content(persona) == (original[0], wanted)
    assert [_kept(persona, name)[0].read_bytes() for name in PAIR] == [before[name] for name in PAIR]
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
    assert note["words"].startswith(f"{lost} cannot be read or fixed.") and "GitHub" in note["words"]
    assert "einstall" in note["words"] and not (persona / dev_constants.DAMAGED_FILES_DIRNAME).exists()
    assert _actions(persona, "database_unfixable") == [lost]
    _new_process()
    with pytest.raises(BrainIntegrityError, match="cannot be read or fixed"):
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


def test_a_pair_with_no_links_is_salvaged_and_offered(persona, starts, _no_real_stop):
    _pair(persona, links=False)
    _bad_index(persona / "hebbian.db", "idx_hebbian_a")
    _write_note(persona)
    pressed: list[datetime] = []

    def yes() -> None:
        pressed.append(datetime.now(UTC))
        _press(persona, "yes", 1)

    db_repair.run_repair(persona, sleep=_user(yes))

    assert _note(persona) is None and _content(persona)[1] == [] and len(_content(persona)[0]) == 5
    [kept] = _kept(persona, "memories.db")  # dated from the swap: its 14 days start then, however long the question stood
    assert parse_filename_safe_timestamp(kept.parent.name) >= pressed[0]


@pytest.mark.parametrize("killed", [False, True], ids=["straight-through", "killed-after-the-swap"])
def test_an_emptied_database_is_salvaged_from_its_copy_which_is_kept(persona, starts, _no_real_stop, monkeypatch, killed):
    _pair(persona)
    original = _content(persona)
    assert db_copy.copy_databases(persona)
    (persona / dev_constants.DB_PAIR_RECORD_FILENAME).write_text("{}", encoding="utf-8")  # the copies are no verified pair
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
    # A repair killed after the swap reads the new file next, and the copy it kept is overwritten by the next hourly one.
    assert (persona / "memories.db.bak1").exists() == killed
