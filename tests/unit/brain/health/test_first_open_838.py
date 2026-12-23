"""#838 steps 24 and 25 (spec 8.1, 8.5, 8.7, 6.4; A-27, A-31, A-63; build answers B14, B18, B27): the first-open check of the
shared open, the index rebuild, the refusal's row, the reader exceptions and the test for an empty or missing database before
every connect.

Synthetic persona "bob" only; the stop's acts are recorded by ``tests/conftest.py::_no_real_stop``.
"""

from __future__ import annotations

import io
import json
import os
import sqlite3
import threading
from contextlib import closing, redirect_stdout
from pathlib import Path

import pytest

from brain import dev_constants
from brain.health import damage_note, unreadable, walker
from brain.health.anomaly import BrainIntegrityError
from brain.initiate.resonance import MemoryActivationBaseline
from brain.kindled_link.store import KindledLinkStore
from brain.memory import db_health, known_names
from brain.memory.embedding_matrix import EmbeddingMatrix
from brain.memory.hebbian import HebbianMatrix
from brain.memory.store import MemoryStore
from brain.migrator import companion_emergence
from brain.migrator.cli import build_parser
from brain.recovery.source_reader import read_source_edges, read_source_memories
from brain.soul.store import SoulStore
from brain.utils import log_throttle, sqlite_open
from brain.utils.sqlite_open import OpenProfile, open_store_connection
from brain.works.location import works_db_path
from brain.works.store import WorksStore
from tests.dry_run_support import bad_error_text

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


def _bad_check_row(path: Path) -> None:
    """A wrong index whose name is not UTF-8, so that the check's own result row cannot be decoded."""
    _wrong_index(path)
    with closing(sqlite3.connect(path)) as conn:
        conn.execute("PRAGMA writable_schema = ON")
        conn.execute(
            "UPDATE sqlite_master SET name = CAST(x'ff' AS TEXT), "
            "sql = 'CREATE INDEX ' || CAST(x'22ff22' AS TEXT) || ' ON t(b)' WHERE name = 'i'"
        )
        conn.commit()


@pytest.mark.parametrize(
    ("damage", "said"), [(bad_error_text, "not valid UTF-8"), (_bad_check_row, "Could not decode")], ids=["error", "row"]
)
def test_an_error_text_that_is_not_utf8_is_damage(persona, _no_real_stop, damage, said):
    path = persona / "works.db"
    _make(path)
    damage(path)

    with pytest.raises(BrainIntegrityError, match=said):
        _open(path)

    assert _note(persona)["databases"] == ["works.db"] and [call[0] for call in _no_real_stop] == ["spawn"]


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


# ---- an empty or missing database, before every connect (step 25) -------------------------------------------------------------


def _emptied(path: Path, how: str) -> None:
    """A database that has a copy, then is missing or zero bytes."""
    _make(path)
    path.with_name(path.name + ".bak1").write_bytes(path.read_bytes())
    if how == "missing":
        path.unlink()
    else:
        path.write_bytes(b"")


def _kept(persona: Path) -> list[str]:
    folder = persona / dev_constants.DAMAGED_FILES_DIRNAME
    return sorted(p.name for p in folder.rglob("*") if p.is_file())


@pytest.mark.parametrize(
    ("name", "noted", "how"),
    [
        pytest.param("memories.db", ["memories.db", "hebbian.db"], "missing", id="pair-missing"),
        pytest.param("memories.db", ["memories.db", "hebbian.db"], "zero", id="pair-zero"),
        pytest.param("known_names.db", ["known_names.db"], "missing", id="single-missing"),
        pytest.param("memory_activation_baseline.db", None, "zero", id="rebuildable-zero"),
    ],
)
def test_an_emptied_database_is_damage_and_is_never_connected_to(persona, _no_real_stop, name, noted, how):
    _emptied(persona / name, how)
    copy = (persona / f"{name}.bak1").read_bytes()
    (persona / f"{name}-wal").write_bytes(b"committed changes")
    (persona / f"{name}-journal").write_bytes(b"journal")

    for _ in range(2):
        with pytest.raises(BrainIntegrityError):
            _open(persona / name)

    assert not (persona / name).exists() or (persona / name).stat().st_size == 0
    assert (persona / f"{name}.bak1").read_bytes() == copy
    assert _kept(persona) == [f"{name}-wal"] and (persona / f"{name}-journal").exists()
    if noted is None:
        assert _note(persona) is None and _no_real_stop == []
    else:
        assert _note(persona)["databases"] == noted and [call[0] for call in _no_real_stop] == ["spawn"]


@pytest.mark.parametrize("zero", [False, True], ids=["missing", "zero"])
def test_a_new_database_opens_and_a_log_without_it_is_kept_aside(persona, _no_real_stop, zero):
    path = persona / "crystallizations.db"
    if zero:
        path.write_bytes(b"")
    (persona / "crystallizations.db-wal").write_bytes(b"orphan")
    (persona / "crystallizations.db-shm").write_bytes(b"orphan")

    _open(path)

    assert _kept(persona) == ["crystallizations.db-shm", "crystallizations.db-wal"]
    assert _note(persona) is None and _no_real_stop == []
    assert [(r["action"], r["file"]) for r in _rows(persona)] == [("kept_aside", "crystallizations.db")]


@pytest.mark.parametrize("fault", ["look", "linked-folder", "lock"])
def test_a_look_that_fails_or_a_log_that_cannot_be_kept_aside_connects_to_nothing(
    persona, tmp_path, _no_real_stop, monkeypatch, fault
):
    """A disk or permission fault is no damage. A -wal that cannot be kept aside (its folder links out of the persona folder,
    or its lock file fails) stays where it is, and nothing connects, which would delete it."""
    if fault == "lock":
        path = persona / "crystallizations.db"
        path.with_name("crystallizations.db-wal").write_bytes(b"committed changes")

        def refuse(target):
            raise PermissionError("no")

        monkeypatch.setattr(sqlite_open, "file_lock", refuse)
    elif fault == "look":
        path = persona / "memories.db"

        def refuse(db_path):
            raise PermissionError("no")

        monkeypatch.setattr(sqlite_open, "database_file_state", refuse)
    else:
        (tmp_path / "outside").mkdir()
        try:
            (persona / "kindled_link").symlink_to(tmp_path / "outside", target_is_directory=True)
        except OSError:
            pytest.skip("no symlinks here")
        path = persona / "kindled_link" / "kindled_link.db"
        path.with_name("kindled_link.db-wal").write_bytes(b"committed changes")

    with pytest.raises(sqlite3.OperationalError, match="unable to open"):
        _open(path)

    assert not path.exists() and _note(persona) is None and _no_real_stop == []
    if fault != "look":
        assert path.with_name(path.name + "-wal").read_bytes() == b"committed changes"
    assert {r["kind"] for r in _rows(persona)} == {"io_fault"}
    assert fault != "lock" or len(_rows(persona)) == 1


def test_a_log_that_cannot_be_moved_is_no_fault_once_the_database_is_there(persona, _no_real_stop, monkeypatch):
    """The fresh look after a failed move (B36): another program has made the database meanwhile."""
    path = persona / "crystallizations.db"
    (persona / "crystallizations.db-wal").write_bytes(b"in use")

    def made_by_another(db_path, *args, **kwargs):
        _make(Path(db_path))  # its connect deletes a -wal beside an empty database
        Path(f"{db_path}-wal").write_bytes(b"in use")

    monkeypatch.setattr(sqlite_open, "move_database_aside", made_by_another)

    assert sqlite_open.look_before_connect(path, "test")

    assert (persona / "crystallizations.db-wal").read_bytes() == b"in use"
    assert _note(persona) is None and _no_real_stop == [] and _rows(persona) == []


@pytest.mark.parametrize("held_look", [1, 2], ids=["after-first-look", "after-second-look"])
def test_a_second_first_open_leaves_the_log_the_first_one_made(persona, _no_real_stop, monkeypatch, held_look):
    """Two first opens beside an old -wal (B36): the second is held after its first look, or after its second (under the
    lock). The first opens, writes and stays open while the second goes on, and the second is released without waiting for
    the first to finish."""
    path = persona / "works.db"
    wal = persona / "works.db-wal"
    wal.write_bytes(b"orphan")
    held, release, move_on, wrote, finish = (threading.Event() for _ in range(5))
    real_look, real_lock = sqlite_open.database_file_state, sqlite_open.file_lock
    looks: list[object] = []
    errors: list[BaseException] = []

    def look(db_path):
        state = real_look(db_path)
        if threading.current_thread().name == "second":
            looks.append(state)
            if len(looks) == held_look:
                held.set()
                assert release.wait(10)
        return state

    def lock(target):
        if held_look == 2 and threading.current_thread().name == "first":
            move_on.set()  # about to wait for the second
        return real_lock(target)

    def first():
        with closing(open_store_connection(path, caller="test", integrity_check=False)) as conn:
            conn.execute("CREATE TABLE t(a)")
            conn.execute("INSERT INTO t VALUES (1)")
            conn.commit()
            wrote.set()
            move_on.set()
            assert finish.wait(10)

    def run(target):
        try:
            target()
        except BaseException as exc:  # handed to the test's thread
            errors.append(exc)

    monkeypatch.setattr(sqlite_open, "database_file_state", look)
    monkeypatch.setattr(sqlite_open, "file_lock", lock)
    second = threading.Thread(
        target=run, args=(lambda: sqlite_open.look_before_connect(path, "test"),), name="second", daemon=True
    )
    opener = threading.Thread(target=run, args=(first,), name="first", daemon=True)
    try:
        second.start()
        assert held.wait(10)
        opener.start()
        assert move_on.wait(10), errors
        release.set()
        second.join(10)
        assert wrote.wait(10), errors
        with closing(sqlite3.connect(path)) as fresh:
            assert fresh.execute("SELECT a FROM t").fetchall() == [(1,)]
    finally:
        release.set()
        finish.set()
        for thread in (second, opener):
            if thread.ident is not None:
                thread.join(10)

    assert errors == [] and _kept(persona) == ["works.db-wal"]


@pytest.mark.parametrize(("filled", "log"), [(True, True), (False, False)], ids=["filled-with-log", "new-without-log"])
def test_an_open_with_no_log_to_move_takes_no_lock(persona, monkeypatch, filled, log):
    """Only a log that is to be moved is locked (B36): a normal open gets no lock and no lock file."""
    if filled:
        _make(persona / "works.db")
    if log:
        (persona / "works.db-wal").write_bytes(b"")
    locked: list[Path] = []
    monkeypatch.setattr(sqlite_open, "file_lock", locked.append)

    assert sqlite_open.look_before_connect(persona / "works.db", "test") is filled

    assert locked == []


@pytest.mark.parametrize("journal", ["DELETE", "WAL"])
def test_a_database_another_process_is_creating_is_not_damage(persona, _no_real_stop, journal):
    """With no copy a database in the middle of its first write is a new one: nothing is noted or moved. In WAL mode SQLite
    writes the main file before there is a -wal, which is why the -wal is looked for first."""
    path = persona / "works.db"
    with closing(sqlite3.connect(path, isolation_level=None)) as other:
        other.execute(f"PRAGMA journal_mode = {journal}")
        assert journal == "DELETE" or (path.stat().st_size > 0 and not path.with_name("works.db-wal").exists())
        other.execute("BEGIN IMMEDIATE")
        other.execute("CREATE TABLE t(a)")

        sqlite_open.look_before_connect(path, "test")

        other.execute("COMMIT")
        assert other.execute("SELECT count(*) FROM t").fetchone() == (0,)

    assert _note(persona) is None and _no_real_stop == [] and _kept(persona) == []


def test_a_brand_new_persona_opens_every_database_with_no_finding(persona, _no_real_stop):
    """No file and no copy, for every database of the set; also a database that an update of the app adds."""
    (persona / "kindled_link").mkdir()
    MemoryStore(persona / "memories.db").close()
    HebbianMatrix(persona / "hebbian.db").close()
    SoulStore(persona / "crystallizations.db").close()
    WorksStore(persona / "works.db").schema_version()
    KindledLinkStore(persona / "kindled_link" / "kindled_link.db").close()
    MemoryActivationBaseline(persona / "memory_activation_baseline.db").close()
    assert known_names.admit_names(persona, ["pretzel"], "tool") == ["pretzel"]

    assert all(
        (persona / name).stat().st_size > 0
        for name in damage_note.STOPPING_DATABASES | damage_note.REBUILDABLE_DATABASES
        if name != "data/works.db"
    )
    assert _note(persona) is None and _no_real_stop == [] and _rows(persona) == []


def _walk_works(persona: Path):
    assert [(a.file, a.kind) for a in walker.walk_persona(persona) if a.file == "works.db"] == [
        ("works.db", "sqlite_integrity_fail")
    ]


def _raises(error: type[Exception], read):
    def run(persona: Path):
        with pytest.raises(error):
            read(persona)

    return run


def _preflight(persona: Path):
    """Through the command: the emptied database is named as not counted, and no error gets out."""
    (persona / "persona_config.json").write_text('{"user_name": "Bob"}', encoding="utf-8")
    argv = ["--source", "companion-emergence", "--input", str(persona), "--preflight"]
    args = build_parser().parse_args(argv)
    out = io.StringIO()
    with redirect_stdout(out):
        assert args.func(args) == 0
    result = json.loads(out.getvalue())
    assert result["memory_count"] is None
    assert [w["detail"]["database"] for w in result["warnings"]] == ["memories.db"]


def _replace_offer_look(persona: Path):
    assert unreadable.read_fault(persona / "memories.db") is None


@pytest.mark.parametrize(
    ("name", "read", "how"),
    [
        pytest.param("memories.db", _raises(BrainIntegrityError, _embeddings), "zero", id="embeddings"),
        pytest.param("memories.db", _raises(BrainIntegrityError, _embeddings), "missing", id="embeddings-missing"),
        pytest.param("memories.db", _preflight, "zero", id="migrate-preflight"),
        pytest.param("memories.db", _raises(sqlite3.DatabaseError, read_source_memories), "missing", id="recover-source"),
        pytest.param("hebbian.db", _raises(sqlite3.DatabaseError, read_source_edges), "zero", id="recover-source-links"),
        pytest.param("works.db", _walk_works, "zero", id="health-walker"),
        pytest.param("data/works.db", works_db_path, "zero", id="works-merge"),
        pytest.param("memories.db", _replace_offer_look, "zero", id="replace-offer-look"),
    ],
)
@pytest.mark.filterwarnings("ignore:works_db_path")
def test_no_other_connect_reaches_an_emptied_database(persona, _no_real_stop, name, read, how):
    _emptied(persona / name, how)
    wal = persona / f"{name}-wal"
    wal.write_bytes(b"committed changes")

    read(persona)

    assert not (persona / name).exists() or (persona / name).stat().st_size == 0
    # a connect would have deleted the -wal: it is where it was, or the own folder's test kept it aside
    assert wal.exists() or _kept(persona) == [wal.name]
