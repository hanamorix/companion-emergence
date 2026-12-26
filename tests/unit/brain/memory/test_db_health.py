"""Once-per-process FTS5 health check (INC-3 — spec §6c, S60/S61/S62/S74).

Criteria covered: C37 (AC22, S60, S61, S62, S74) parts (a)-(f); C34 (S61,
S48/S58 side effect) — a per-turn `MemoryStore(integrity_check=False)` open
no longer takes any transaction for the retired `_boot_fts_backstop` and
returns fast even while another connection holds a long write transaction
open, because that check no longer runs from `MemoryStore.__init__` at all.

Each test states the fail-first oracle it proves against the pre-change
`_boot_fts_backstop` (store.py, ran unconditionally on every open, and
treated a lock timeout the same as real corruption).
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from contextlib import closing, suppress
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from brain import dev_constants
from brain.bridge.server import build_app
from brain.health import db_copy
from brain.health.anomaly import BrainIntegrityError
from brain.memory import db_health
from brain.memory import store as memory_store
from brain.memory.store import Memory, MemoryStore
from brain.utils import sqlite_open
from brain.utils.failure_scope import failure_scope
from brain.utils.sqlite_open import OpenProfile
from brain.works import store as works_store
from tests.thread_support import finish_threads, release_at_teardown


def _mem(content: str) -> Memory:
    return Memory.create_new(content=content, memory_type="event", domain="d")


@pytest.fixture(autouse=True)
def _reset_db_health_state():
    """Every test starts with a clean once-per-process checked-paths set —
    otherwise a path resolved by an earlier test (or a colliding tmp_path)
    would silently short-circuit this test's own check."""
    db_health._reset_for_tests()
    yield
    db_health._reset_for_tests()


@pytest.fixture
def tmp_home(tmp_path, monkeypatch):
    monkeypatch.setenv("KINDLED_HOME", str(tmp_path))
    return tmp_path


def _seeded_db(tmp_path: Path, n: int = 5) -> Path:
    db = tmp_path / "memories.db"
    store = MemoryStore(db)
    for i in range(n):
        store.create(_mem(f"apple {i}"))
    store.close()
    _new_process()  # the open that made the database ran the check once
    return db


def _run_check(db: Path) -> None:
    """The check as the shared open runs it: inside the process's first open of the database, which is then claimed."""
    sqlite_open._checked.add(str(db.absolute()))
    db_health.run_fts_health_check_once(db)


def _new_process() -> None:
    db_health._reset_for_tests()
    sqlite_open._checked.clear()
    _REPORTED.clear()


_REPORTED: list[dict] = []


@pytest.fixture(autouse=True)
def _collect_reports(monkeypatch):
    """What the check writes to the app's log, as ``{"result", "error"}``."""
    real = db_health.logger.warning
    _REPORTED.clear()

    def collect(message, *args):
        if message.startswith("memories_fts check of"):
            _REPORTED.append({"result": args[1], "error": None if args[2] is None else str(args[2])})
        real(message, *args)

    monkeypatch.setattr(db_health.logger, "warning", collect)


def _health_log_lines(tmp_home: Path, persona: str) -> list[dict]:
    return list(_REPORTED)


def _rows(persona_dir: Path) -> list[tuple[str, str, str]]:
    """The alarm log's rows as (kind, action, file)."""
    log = persona_dir / dev_constants.HEARTBEAT_LOG_NAME
    if not log.exists():
        return []
    rows = [a for line in log.read_text(encoding="utf-8").splitlines() for a in json.loads(line)["anomalies"]]
    return [(a["kind"], a["action"], a["file"]) for a in rows]


# ---------------------------------------------------------------------------
# C37(a) — runs at most once per process.
# ---------------------------------------------------------------------------


def test_c37a_check_runs_at_most_once_across_many_opens(tmp_home, monkeypatch):
    db = _seeded_db(tmp_home)
    calls: list[None] = []
    orig = db_health._classify_and_run

    def counting(conn):
        calls.append(None)
        return orig(conn)

    monkeypatch.setattr(db_health, "_classify_and_run", counting)

    # A process's first open of the database runs the check, whatever it passes (#838 spec 8.7)...
    for _ in range(20):
        s = MemoryStore(db, integrity_check=False)
        s.close()
    # ...and an explicit call afterwards is a no-op for the same resolved path.
    _run_check(db)

    assert len(calls) == 1


def test_c37f_two_different_paths_each_checked_once(tmp_home):
    (tmp_home / "a").mkdir()
    (tmp_home / "b").mkdir()
    db_a = _seeded_db(tmp_home / "a")
    db_b = _seeded_db(tmp_home / "b")

    for db in (db_a, db_b, db_a, db_b):
        _run_check(db)

    assert db_a.resolve() in db_health._checked_paths
    assert db_b.resolve() in db_health._checked_paths
    assert len(db_health._checked_paths) == 2


# ---------------------------------------------------------------------------
# C37(b) — a forced lock timeout classifies as could_not_check, never a
# rebuild attempt, exactly one log line, and the check's own connection ends
# with no open transaction.
# ---------------------------------------------------------------------------


def test_c37b_lock_timeout_is_could_not_check_no_rebuild(tmp_home, monkeypatch):
    persona = tmp_home.name
    db = _seeded_db(tmp_home)

    # Hold a write transaction open on a second connection (WAL: one writer
    # at a time) so the health check's own connection contends for the lock.
    blocker = sqlite3.connect(str(db))
    blocker.execute("PRAGMA journal_mode = WAL")
    blocker.execute("BEGIN IMMEDIATE")
    blocker.execute("CREATE TABLE IF NOT EXISTS _lock_holder(x)")
    try:
        monkeypatch.setattr(dev_constants, "MEMORIES_DB_BUSY_TIMEOUT_S", 0.3)
        t0 = time.time()
        _run_check(db)
        elapsed = time.time() - t0
    finally:
        blocker.rollback()
        blocker.close()

    # Fail-first: pre-change, a lock timeout was caught by the same
    # `except sqlite3.DatabaseError` as real corruption and treated as
    # "rebuild the index" (S60) — this asserts the opposite outcome.
    lines = _health_log_lines(tmp_home, persona)
    assert len(lines) == 1
    assert lines[0]["result"] == "could_not_check"
    assert "lock" in lines[0]["error"].lower() or "busy" in lines[0]["error"].lower()
    # Blocked for roughly the (patched) busy timeout, not instantly, and not
    # forever.
    assert 0.2 <= elapsed <= 5.0


def test_c37b_classify_leaves_no_open_transaction_on_lock_timeout(tmp_path, monkeypatch):
    db = _seeded_db(tmp_path)
    blocker = sqlite3.connect(str(db))
    blocker.execute("PRAGMA journal_mode = WAL")
    blocker.execute("BEGIN IMMEDIATE")
    blocker.execute("CREATE TABLE IF NOT EXISTS _lock_holder(x)")
    try:
        checker = sqlite3.connect(str(db), timeout=0.3)
        checker.execute("PRAGMA busy_timeout = 300")
        result, error = db_health._classify_and_run(checker)
        assert result == "could_not_check"
        assert not checker.in_transaction
        checker.close()
    finally:
        blocker.rollback()
        blocker.close()


# ---------------------------------------------------------------------------
# C37(c) — a memory missing from the index rebuilds and logs, and the NEXT
# process start (a fresh `_reset_for_tests`, matching a new process) finds it
# healthy and logs nothing further.
# ---------------------------------------------------------------------------


def test_c37c_a_missing_row_rebuilds_and_logs_then_next_start_is_healthy(tmp_home):
    persona = tmp_home.name
    db = _seeded_db(tmp_home, n=5)

    conn = sqlite3.connect(str(db))
    conn.execute(
        "DELETE FROM memories_fts_docsize WHERE rowid = (SELECT MIN(rowid) FROM memories_fts_docsize)"
    )
    conn.commit()
    conn.close()

    _run_check(db)
    lines = _health_log_lines(tmp_home, persona)
    assert len(lines) == 1
    assert lines[0]["result"] == "damaged"  # FTS5's own check at rank 1 sees the missing row before the count does
    assert _rows(db.parent) == [("schema_mismatch", "reconstructed_from_memories", "memories.db")]

    conn2 = sqlite3.connect(str(db))
    assert (
        conn2.execute("SELECT COUNT(*) FROM memories").fetchone()[0]
        == conn2.execute("SELECT COUNT(*) FROM memories_fts_docsize").fetchone()[0]
    )
    conn2.close()

    # Next process start: fresh once-per-process state.
    db_health._reset_for_tests()
    _run_check(db)
    lines_after = _health_log_lines(tmp_home, persona)
    assert len(lines_after) == 1, "healthy re-check must not append another line"


# ---------------------------------------------------------------------------
# C37(d) — real, reproduced FTS corruption (not a mocked exception): a
# damaged shadow table classifies `damaged`, rebuilds, and logs.
# ---------------------------------------------------------------------------


def test_c37d_damaged_fts_shadow_table_rebuilds_and_logs(tmp_home):
    persona = tmp_home.name
    db = _seeded_db(tmp_home, n=10)

    # Corrupt the FTS5 shadow *content* — the index leaf rows, not the
    # structure record (rowid 10) or averages (rowid 1) — so the
    # integrity-check genuinely raises SQLITE_CORRUPT_VTAB AND `rebuild`
    # (which just re-scans `memories`, not the old shadow rows) can actually
    # repair it on every SQLite version — a real, reproduced FTS5
    # corruption, not a mock. (The error *text* varies by version, so it
    # isn't asserted; #318.)
    conn = sqlite3.connect(str(db))
    conn.execute("DELETE FROM memories_fts_data WHERE rowid > 10")
    conn.commit()
    conn.close()

    _run_check(db)

    lines = _health_log_lines(tmp_home, persona)
    assert [line["result"] for line in lines] == ["damaged"], lines
    assert lines[0]["error"]

    # Rebuild actually restored the index — re-open and confirm FTS is usable
    # again (mirrors test_fts_sync.py's C2 no-memory-lost assertion).
    store = MemoryStore(db)
    try:
        rows = store._conn.execute(
            "SELECT COUNT(*) FROM memories_fts WHERE memories_fts MATCH 'apple'"
        ).fetchone()[0]
        assert rows == 10
    finally:
        store.close()


def test_c37d_missing_fts_structure_record_is_damaged_never_could_not_check(tmp_home):
    """#318: with the FTS5 structure record gone, SQLite 3.42 can't even
    construct the table ("vtable constructor failed: memories_fts") — the
    old text-only classifier logged that as `could_not_check` and never
    tried a rebuild. It is damage. Newer SQLite can rebuild from it; 3.42's
    FTS5 can't (every FTS command, `DROP TABLE` included, fails to construct
    the table), so a `rebuild_failed` line is the honest outcome there."""
    persona = tmp_home.name
    db = _seeded_db(tmp_home, n=10)
    conn = sqlite3.connect(str(db))
    conn.execute("DELETE FROM memories_fts_data WHERE rowid IN (1, 10)")
    conn.commit()
    conn.close()

    _run_check(db)

    results = [line["result"] for line in _health_log_lines(tmp_home, persona)]
    assert "damaged" in results, results
    assert "could_not_check" not in results


def test_c37d_malformed_disk_image_logs_and_reports_rebuild_failure(tmp_home, monkeypatch):
    """A rebuild attempt that itself fails logs `rebuild_failed` (db_health.py), in
    addition to the classification that asked for it."""
    persona = tmp_home.name
    db = _seeded_db(tmp_home, n=10)
    conn = sqlite3.connect(str(db))
    conn.execute("DELETE FROM memories_fts_docsize WHERE rowid = (SELECT MIN(rowid) FROM memories_fts_docsize)")
    conn.commit()
    conn.close()

    def fail(conn):
        raise sqlite3.DatabaseError("database disk image is malformed")

    monkeypatch.setattr(MemoryStore, "fts_rebuild", staticmethod(fail))

    _run_check(db)

    results = [line["result"] for line in _health_log_lines(tmp_home, persona)]
    assert results == ["damaged", "rebuild_failed"]


def test_c37d_a_truncated_database_does_not_open_for_the_check(tmp_home):
    """Its layout cannot be read for the recording triggers (#838 build answer B28): the check's open fails and is reported,
    and the store's own integrity check follows."""
    db = _seeded_db(tmp_home, n=10)
    size = db.stat().st_size
    with db.open("r+b") as fh:
        fh.truncate(size // 2)

    with pytest.raises(sqlite3.DatabaseError, match="malformed"):
        _run_check(db)

    assert _rows(db.parent) == [("io_fault", "alarmed_unrecoverable", "memories.db")]


# ---------------------------------------------------------------------------
# 2026-09-27 orchestrator ruling: spec §6c/S60/S62 outranks 2-plan.md's own
# looser "any other DatabaseError → damaged" wording. Only a genuine
# corruption signal (the integrity-check itself reporting damage/corruption,
# or "database disk image is malformed") may trigger a rebuild; a
# non-corruption DatabaseError this check didn't anticipate (I/O, "unable to
# open", permissions, ...) must be `could_not_check` — logged, no rebuild —
# same as a lock timeout, never treated as corruption.
# ---------------------------------------------------------------------------


class _FakeConnRaisingOnIntegrityCheck:
    """A minimal stand-in for `sqlite3.Connection` that raises a controlled,
    non-corruption `DatabaseError` on the integrity-check statement, and
    records every `execute` call so a test can assert a rebuild was never
    attempted."""

    def __init__(self, message: str, errorcode: int | None = None) -> None:
        self._message = message
        self._errorcode = errorcode
        self.executed: list[str] = []
        self.in_transaction = False
        self.closed = False

    def execute(self, sql, *args):
        self.executed.append(sql)
        if "busy_timeout" in sql:
            return None
        if "sqlite_master" in sql:  # the comparison of statements: nothing listed
            self.executed.pop()
            return sqlite3.connect(":memory:", factory=sqlite3.Connection).execute("SELECT 1 WHERE 0")
        if "integrity-check" in sql:
            exc = sqlite3.OperationalError(self._message)
            if self._errorcode is not None:
                # What the sqlite3 module sets on a real error (Python 3.11+).
                exc.sqlite_errorcode = self._errorcode
            raise exc
        raise AssertionError(f"unexpected execute after the integrity-check failure: {sql!r}")

    def commit(self):
        pass

    def rollback(self):
        pass

    def close(self):
        self.closed = True


def test_non_corruption_database_error_is_could_not_check_not_damaged():
    """Fail-first against ef565b49 (this increment's first commit): that
    version's catch-all `else: result, error = "damaged", msg` classified
    ANY non-lock, non-malformed `DatabaseError` as corruption and attempted a
    rebuild for it — this asserts the corrected behavior directly against
    `_classify_and_run`, independent of any real OS-level error
    reproduction (deterministic, cross-platform)."""
    fake = _FakeConnRaisingOnIntegrityCheck("unable to open database file")
    result, error = db_health._classify_and_run(fake)
    assert result == "could_not_check"
    assert error == "unable to open database file"
    # Exactly one execute call (the integrity-check itself) — no rebuild
    # statement was ever issued for this non-corruption error.
    assert fake.executed == ["INSERT INTO memories_fts(memories_fts, rank) VALUES('integrity-check', 1)"]


def test_fts_vtable_corruption_is_damaged_whatever_the_message_says():
    """#318: SQLite words the same FTS5 shadow-table damage differently by
    version — "vtable constructor failed: memories_fts" on 3.42, "database
    disk image is malformed" on 3.47 — but the error code is
    SQLITE_CORRUPT_VTAB on every version. On 3.42 the old text-only
    classifier saw neither "corrupt" nor "malformed" and logged
    `could_not_check`, so real FTS damage was never rebuilt."""
    fake = _FakeConnRaisingOnIntegrityCheck(
        "vtable constructor failed: memories_fts",
        errorcode=sqlite3.SQLITE_CORRUPT_VTAB,
    )
    result, _ = db_health._classify_and_run(fake)
    assert result == "damaged"


def test_corrupt_error_code_is_malformed_whatever_the_message_says():
    """A plain SQLITE_CORRUPT (the whole-file case: a truncated database) is
    corruption even if a future SQLite words it without "malformed"."""
    fake = _FakeConnRaisingOnIntegrityCheck("some future wording", errorcode=sqlite3.SQLITE_CORRUPT)
    result, _ = db_health._classify_and_run(fake)
    assert result == "malformed"


def test_non_corruption_error_code_stays_could_not_check():
    fake = _FakeConnRaisingOnIntegrityCheck("database is locked", errorcode=sqlite3.SQLITE_BUSY)
    result, _ = db_health._classify_and_run(fake)
    assert result == "could_not_check"


def test_non_corruption_database_error_end_to_end_logs_but_does_not_rebuild(tmp_home, monkeypatch):
    """Same property through the full `run_fts_health_check_once` pipeline:
    logs `could_not_check` (not `damaged`), and the outer rebuild step in
    `run_fts_health_check_once` is never reached (only one `execute` call:
    the failing integrity-check itself — a `rebuild` INSERT would be a
    second call)."""
    persona = tmp_home.name
    fake = _FakeConnRaisingOnIntegrityCheck("disk I/O error")
    # The fake connection stands for SQLite's, which change recording would attach a log to: recording is left out here.
    profile = OpenProfile(dev_constants.MEMORIES_DB_BUSY_TIMEOUT_S)
    monkeypatch.setattr(memory_store, "memories_profile", lambda: profile)
    monkeypatch.setattr(db_health.sqlite3, "connect", lambda *a, **kw: fake)
    monkeypatch.setattr(MemoryStore, "fts_is_the_app_s", staticmethod(lambda conn: True))  # it makes a database
    sqlite_open._checked.add(str(tmp_home / "memories.db"))  # the check runs inside the first open, after this claim

    db_health.run_fts_health_check_once(tmp_home / "memories.db")

    lines = _health_log_lines(tmp_home, persona)
    assert len(lines) == 1
    assert lines[0]["result"] == "could_not_check"
    assert lines[0]["error"] == "disk I/O error"
    expected_pragma = (
        f"PRAGMA busy_timeout = {int(dev_constants.MEMORIES_DB_BUSY_TIMEOUT_S * 1000)}"
    )
    assert fake.executed == [
        expected_pragma,
        "INSERT INTO memories_fts(memories_fts, rank) VALUES('integrity-check', 1)",
    ]
    assert fake.closed


# ---------------------------------------------------------------------------
# no_schema vs. legacy-persona-missing-FTS-table (code-red-team pass 1, M2):
# a brand-new persona (no `memories` table either) is a true no-op; a legacy
# persona whose `memories` table already has rows but predates the FTS table
# must be backfilled now, not silently skipped for a whole process lifetime.
# ---------------------------------------------------------------------------


def test_no_schema_is_a_true_noop_for_a_brand_new_persona(tmp_home):
    persona = tmp_home.name
    db = tmp_home / "memories.db"  # file doesn't exist yet at all

    _run_check(db)

    assert db.exists()  # sqlite3.connect creates the (empty) file
    assert _health_log_lines(tmp_home, persona) == []
    conn = sqlite3.connect(str(db))
    tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master").fetchall()}
    conn.close()
    assert "memories" not in tables, "a true no-op must not create any schema"


def test_legacy_persona_missing_fts_table_is_backfilled_not_skipped(tmp_home):
    """Reproduces a persona whose `memories.db` predates the FTS5 table:
    `memories` already has rows, `memories_fts` (and its shadow tables /
    triggers) don't exist. Fail-first: before this fix, this hit the same
    'no such table' branch as a brand-new persona and was classified
    `no_schema` — silently skipped, not logged, and the once-per-process
    flag then prevented any retry for the rest of this bridge's lifetime."""
    persona = tmp_home.name
    db = _seeded_db(tmp_home, n=3)

    conn = sqlite3.connect(str(db))
    conn.execute("DROP TRIGGER IF EXISTS memories_fts_ai")
    conn.execute("DROP TRIGGER IF EXISTS memories_fts_ad")
    conn.execute("DROP TRIGGER IF EXISTS memories_fts_au")
    conn.execute("DROP TABLE IF EXISTS memories_vocab")
    conn.execute("DROP TABLE IF EXISTS memories_fts")
    conn.commit()
    conn.close()

    _run_check(db)

    lines = _health_log_lines(tmp_home, persona)
    assert len(lines) == 1
    assert lines[0]["result"] == "fts_missing"

    conn2 = sqlite3.connect(str(db))
    try:
        rows = conn2.execute(
            "SELECT COUNT(*) FROM memories_fts WHERE memories_fts MATCH 'apple'"
        ).fetchone()[0]
        assert rows == 3, "pre-existing rows must be backfilled into the rebuilt FTS index"
    finally:
        conn2.close()


# ---------------------------------------------------------------------------
# C37(e) — healthy → no log line.
# ---------------------------------------------------------------------------


def test_c37e_healthy_logs_nothing(tmp_home):
    persona = tmp_home.name
    db = _seeded_db(tmp_home, n=5)
    _run_check(db)
    assert _health_log_lines(tmp_home, persona) == []


# ---------------------------------------------------------------------------
# #838 B76: damage that opens cleanly and passes `integrity_check`.
# ---------------------------------------------------------------------------


def _statement(name: str, old: str, new: str) -> str:
    return f"UPDATE sqlite_master SET sql = replace(sql, '{old}', '{new}') WHERE name = '{name}'"


_STRUCTURE = "UPDATE memories_fts_data SET block = x'00' WHERE id = 10"
_TRIGGER = _statement("memories_fts_ai", "rowid, content) VALUES", "rowid, contenu) VALUES")


def _spoil(db: Path, statement: str) -> None:
    conn = sqlite3.connect(db)
    conn.execute("PRAGMA writable_schema = ON")
    conn.executescript(statement)
    conn.commit()
    conn.execute("CREATE TABLE zz(x)")  # so that an open connection reads the list of tables again
    conn.execute("DROP TABLE zz")
    conn.close()


def _found(store: MemoryStore, word: str) -> int:
    return store._conn.execute("SELECT COUNT(*) FROM memories_fts WHERE memories_fts MATCH ?", (word,)).fetchone()[0]


@pytest.mark.parametrize(
    "damage",
    [
        pytest.param(_statement("memories_fts_docsize", "PRIMARY", "PRI\rARY"), id="table-statement"),
        pytest.param(_statement("memories_fts", "    content,", "    contenu,"), id="column-name"),
        pytest.param(_STRUCTURE, id="structure-record"),
        pytest.param(_TRIGGER, id="trigger"),
        pytest.param("DELETE FROM memories_fts_idx", id="no-index-words"),
    ],
)
def test_the_first_open_mends_the_index(tmp_home, damage):
    db = _seeded_db(tmp_home)
    _spoil(db, damage)

    _run_check(db)

    assert _rows(db.parent) == [("schema_mismatch", "reconstructed_from_memories", "memories.db")]
    _new_process()
    store = MemoryStore(db)
    try:
        store.create(_mem("pear"))
        assert _found(store, "apple OR pear") == 6
    finally:
        store.close()
    assert _health_log_lines(tmp_home, tmp_home.name) == []  # sound at the next start


@pytest.mark.no_base_failure(reason="the old check reports nothing either: this holds the wider one to the same")
@pytest.mark.parametrize("damage", [None, "DELETE FROM sqlite_master WHERE type = 'trigger'"], ids=["wordless", "no-triggers"])
def test_a_sound_index_is_not_reported(tmp_home, damage):
    db = tmp_home / "memories.db"
    store = MemoryStore(db)
    store.create(_mem("... !!" if damage is None else "apple"))  # without a word the index has nowhere to look, rightly
    store.close()
    if damage:
        _spoil(db, damage)  # a salvaged file has no triggers until its store is opened
    _new_process()

    _run_check(db)

    assert _health_log_lines(tmp_home, tmp_home.name) == [] and _rows(db.parent) == []


@pytest.mark.parametrize(("dropped", "checks"), [(False, 0), (True, 1)], ids=["sound", "dropped-table"])
def test_a_tool_servers_first_open_checks_only_a_database_that_fails(tmp_home, monkeypatch, dropped, checks):
    db = _seeded_db(tmp_home)
    if dropped:
        _spoil(db, "DROP TABLE memories_fts_idx")
    calls: list = []
    real = db_health._classify_and_run
    monkeypatch.setattr(db_health, "_classify_and_run", lambda conn: calls.append(1) or real(conn))

    with closing(MemoryStore(db)) as store:
        assert _found(store, "apple") == 5 and len(calls) == checks


def test_a_held_database_at_the_check_leaves_the_failed_integrity_check_standing(tmp_home, monkeypatch):
    db = _seeded_db(tmp_home)
    _spoil(db, "DROP TABLE memories_fts_idx")

    def held(conn, path):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(db_health, "check_and_mend_search_index", held)

    with pytest.raises(BrainIntegrityError):
        MemoryStore(db)


_SHORT_INDEX = "DELETE FROM memories_fts_docsize WHERE id = 5"
# SQLite's check can leave out the list of free pages (issue 1021): this is a damage it reports.
_BAD_COUNTER = "PRAGMA ignore_check_constraints = 1; UPDATE change_counter SET id = 2"


def _first_open(db: Path) -> None:
    MemoryStore(db).close()


def _hourly_job(db: Path) -> None:
    sqlite_open._checked.add(str(db.absolute()))  # the bridge's first open is long past
    db_copy._check_memories_index(db)


def _failed_save(db: Path) -> None:
    sqlite_open._checked.add(str(db.absolute()))
    with closing(MemoryStore(db, integrity_check=False)) as store:
        store.create(_mem("pear"))


def _rebuild_past_the_cache(db: Path) -> None:
    with closing(sqlite3.connect(db)) as conn:
        conn.execute("PRAGMA cache_size = 10")
        MemoryStore.fts_remake(conn)


@pytest.mark.parametrize(
    ("damages", "way"),
    [
        pytest.param(
            (_SHORT_INDEX, _BAD_COUNTER),
            _first_open,
            id="reported-damage",
            marks=pytest.mark.no_base_failure(reason="an open already mends nothing beside damage that is reported"),
        ),
        pytest.param(("DROP TABLE memories_fts_idx",), _first_open, id="plain-error-at-an-open"),
        pytest.param((_SHORT_INDEX,), _hourly_job, id="hourly-job"),
        pytest.param((_STRUCTURE,), _failed_save, id="failed-save"),
        pytest.param((_SHORT_INDEX, "PRAGMA journal_mode = DELETE"), _rebuild_past_the_cache, id="rollback-journal"),
    ],
)
def test_a_damaged_file_is_not_written_to_before_the_repair_takes_it(tmp_home, monkeypatch, damages, way):
    db = tmp_home / "memories.db"
    with closing(MemoryStore(db)) as store:
        for i in range(400):
            store.create(_mem(f"apple {i} " + "x" * 300))
    _new_process()
    for damage in damages:
        _spoil(db, damage)
    with closing(sqlite3.connect(db, isolation_level=None)) as conn:  # free pages
        conn.execute("CREATE TABLE junk(b)")
        conn.executemany("INSERT INTO junk VALUES(?)", [(b"j" * 3000,)] * 60)
        conn.execute("DROP TABLE junk")
        leaves = "SELECT pageno FROM dbstat WHERE name = 'memories' AND pagetype = 'leaf' ORDER BY pageno"
        pages = [row[0] for row in conn.execute(leaves)]
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    data = bytearray(db.read_bytes())
    size, trunk = int.from_bytes(data[16:18], "big"), int.from_bytes(data[32:36], "big")
    at = (trunk - 1) * size + 4  # the first free-list page: how many free pages it lists, then their numbers
    listed = int.from_bytes(data[at : at + 4], "big")
    for i, page in enumerate(pages[3 : 3 + listed]):  # it now lists pages that hold memories
        data[at + 4 + 4 * i : at + 8 + 4 * i] = page.to_bytes(4, "big")
    db.write_bytes(bytes(data))

    def stop(path, exc, **kwargs):
        raise exc

    monkeypatch.setattr(sqlite_open, "check_failed", stop)

    with suppress(BrainIntegrityError, sqlite3.DatabaseError):
        way(db)

    with closing(sqlite3.connect(f"file:{db}?mode=ro", uri=True)) as conn:
        assert conn.execute("SELECT COUNT(*) FROM memories NOT INDEXED WHERE content LIKE 'apple %'").fetchone()[0] == 400


def test_no_mend_of_works_or_of_an_ordinary_index_is_kept_over_other_damage(tmp_home):
    works, db = tmp_home / "works.db", _seeded_db(tmp_home)
    works_store.WorksStore(works).schema_version()
    for path in (works, db):  # an index 199 entries short, and after them a NULL where none is allowed
        _spoil(path, f"CREATE TABLE many(a); INSERT INTO many VALUES {'(1),' * 199}(NULL); CREATE INDEX i ON many(a) WHERE 0")
        _spoil(path, "UPDATE sqlite_master SET sql = 'CREATE INDEX i ON many(a)' WHERE name = 'i'")
        _spoil(path, "UPDATE sqlite_master SET sql = 'CREATE TABLE many(a NOT NULL)' WHERE name = 'many'")

    with closing(sqlite3.connect(works)) as conn, pytest.raises(sqlite3.DatabaseError, match="not kept"):
        works_store.remake_search_index(conn)
    found = BrainIntegrityError(str(db), "row 5 missing from index idx_memories_domain")
    assert not sqlite_open._mend_indexes(db, found, 5.0, db)


@pytest.mark.no_base_failure(reason="every mend was kept before; this holds the check to the same")
def test_a_mend_is_kept_when_only_an_index_is_left_wrong(tmp_home):
    db = _seeded_db(tmp_home)
    partial = "UPDATE sqlite_master SET sql = sql || ' WHERE rowid != 5' WHERE name = 'idx_memories_domain'"
    whole = "UPDATE sqlite_master SET sql = replace(sql, ' WHERE rowid != 5', '') WHERE name = 'idx_memories_domain'"
    for damage in (partial, "REINDEX", whole, _SHORT_INDEX):
        _spoil(db, damage)

    with closing(sqlite3.connect(db)) as conn:
        MemoryStore.fts_remake(conn)
        assert conn.execute("SELECT COUNT(*) FROM memories_fts_docsize").fetchone()[0] == 5


def test_a_mend_not_kept_goes_to_the_repairs_check_and_a_held_database_there_fails_nothing(tmp_home, monkeypatch):
    db, looked = _seeded_db(tmp_home), []
    monkeypatch.setattr(db_health, "run_fts_health_check", lambda path: False)
    monkeypatch.setattr(sqlite_open, "check_database_file", lambda path, **kw: looked.append(kw["caller"]) or _held(path))

    assert sqlite_open.check_search_index(db, once=False, finder="hourly copy") is False and looked == ["hourly copy"]


def test_the_bridges_start_checks_the_search_index(tmp_home, monkeypatch):
    MemoryStore(_seeded_db(tmp_home)).close()  # as a service start, which opens it before the app is built
    ran: list = []
    monkeypatch.setattr(db_health, "run_fts_health_check_once", lambda path: ran.append(Path(path).name))

    with TestClient(build_app(persona_dir=tmp_home, background_threads=False)):
        assert ran == ["memories.db"]


@pytest.mark.parametrize(("damage", "write"), [(_STRUCTURE, "create"), (_TRIGGER, "grief")])
def test_a_failed_save_mends_the_index_and_saves(tmp_home, damage, write):
    db = _seeded_db(tmp_home)
    store = MemoryStore(db)
    try:
        _spoil(db, damage)  # after this process's first-open check
        memory = _mem("pear")
        if write == "create":
            store.create(memory)
        else:
            memory.metadata["grief_referent_id"] = "lost"
            assert store.create_grief_touch_unless_recent(memory, hours=1) == memory.id
        assert _found(store, "apple OR pear") == 6
    finally:
        store.close()
    assert _rows(db.parent) == [("schema_mismatch", "reconstructed_from_memories", "memories.db")]


def test_a_mend_that_cannot_be_made_leaves_the_save_as_it_failed(tmp_home, monkeypatch):
    db = _seeded_db(tmp_home)
    store = MemoryStore(db)
    try:
        _spoil(db, _STRUCTURE)

        def fail(conn):
            raise sqlite3.DatabaseError("database disk image is malformed")

        monkeypatch.setattr(MemoryStore, "fts_rebuild", staticmethod(fail))  # after the drop

        with pytest.raises(sqlite3.IntegrityError) as raised:
            store.create(_mem("pear"))

        assert failure_scope(raised.value) == "environment"  # a queued memory stays queued
        assert not store._conn.in_transaction
        # the failed mend left the index and its triggers where they were
        assert store._conn.execute("SELECT COUNT(*) FROM sqlite_master WHERE type = 'trigger'").fetchone()[0] == 3
    finally:
        store.close()


def _held(conn):
    raise sqlite3.OperationalError("database is locked")


@pytest.mark.parametrize(
    ("damage", "check", "tries", "rows"),
    [
        pytest.param(None, None, 2, 0, id="nothing-found"),
        pytest.param(_STRUCTURE, None, 2, 1, id="fails-again"),
        pytest.param(
            None, _held, 1, 0, id="not-checked", marks=pytest.mark.no_base_failure(reason="the old save is tried once too")
        ),
    ],
)
def test_a_save_that_still_fails_is_tried_once_more_only_after_a_check(tmp_home, monkeypatch, damage, check, tries, rows):
    db = _seeded_db(tmp_home)
    if check:
        monkeypatch.setattr(MemoryStore, "fts_is_the_app_s", staticmethod(check))
    store = MemoryStore(db)
    errors: list[sqlite3.OperationalError] = []

    def fail(self, memory):
        errors.append(sqlite3.OperationalError("SQL logic error"))
        errors[-1].sqlite_errorcode = sqlite3.SQLITE_ERROR
        raise errors[-1]

    monkeypatch.setattr(MemoryStore, "_insert_memory_row", fail)
    try:
        if damage:
            _spoil(db, damage)
        with pytest.raises(sqlite3.OperationalError) as raised:
            store.create(_mem("pear"))
    finally:
        store.close()
    assert raised.value is errors[-1] and len(errors) == tries
    assert len(_rows(db.parent)) == rows  # a mend is told, nothing found is not


def test_a_save_is_kept_when_another_connection_mended_before_the_check(tmp_home, monkeypatch):
    db = _seeded_db(tmp_home)
    store = MemoryStore(db)
    real = db_health.check_and_mend_search_index

    def mend_first(conn, path):
        other = sqlite3.connect(db)
        MemoryStore.fts_remake(other)
        other.close()
        return real(conn, path)

    monkeypatch.setattr(db_health, "check_and_mend_search_index", mend_first)
    try:
        _spoil(db, _STRUCTURE)
        store.create(_mem("pear"))
        assert _found(store, "apple OR pear") == 6
    finally:
        store.close()
    assert _rows(db.parent) == []  # this store mended nothing


def test_a_held_database_is_no_fault_of_the_index(tmp_home, monkeypatch):
    db = _seeded_db(tmp_home)
    _spoil(db, _statement("memories_fts_docsize", "PRIMARY", "PRI\rARY"))  # found without a write, so the mend meets the lock
    blocker = sqlite3.connect(db)
    blocker.execute("BEGIN IMMEDIATE")
    try:
        monkeypatch.setattr(dev_constants, "MEMORIES_DB_BUSY_TIMEOUT_S", 0.3)
        _run_check(db)
    finally:
        blocker.rollback()
        blocker.close()

    assert [line["result"] for line in _health_log_lines(tmp_home, tmp_home.name)] == ["changed_statement", "rebuild_failed"]
    assert _rows(db.parent) == []


# ---------------------------------------------------------------------------
# C34 — with the once-per-process check already done, a per-turn
# `MemoryStore(integrity_check=False)` open takes no transaction of its own
# and returns fast even while another connection holds a long write
# transaction open (the retired `_boot_fts_backstop` used to contend for
# that same write lock on every open).
# ---------------------------------------------------------------------------


def test_c34_per_turn_open_takes_no_transaction_while_a_writer_holds_one(tmp_home):
    db = _seeded_db(tmp_home)
    _run_check(db)  # "already done" precondition

    holder = sqlite3.connect(str(db))
    holder.execute("PRAGMA journal_mode = WAL")
    holder.execute("BEGIN IMMEDIATE")
    holder.execute("CREATE TABLE IF NOT EXISTS _writer_holds_this(x)")
    try:
        t0 = time.time()
        s = MemoryStore(db, integrity_check=False)
        elapsed = time.time() - t0
        try:
            # No BEGIN/INSERT for the retired FTS check: the store's own
            # constructor-time work (schema DDL) already committed before
            # returning, so it should not be sitting in an open transaction.
            assert not s._conn.in_transaction
        finally:
            s.close()
    finally:
        holder.rollback()
        holder.close()

    # Fail-first: pre-change, `_boot_fts_backstop` ran its integrity-check
    # INSERT on this very open and blocked behind `holder`'s write lock for
    # up to the busy timeout (30 s) — this open must return fast instead (2 s leaves room for a busy host).
    assert elapsed <= 2.0


def test_c34_per_turn_open_fast_during_a_real_clustering_write(tmp_path, monkeypatch, request):
    """Same property as the synthetic-holder test above, proven against the
    REAL, unmodified `set_cluster_memberships` write path instead of a
    hand-rolled `BEGIN IMMEDIATE` stand-in.

    Builds its own small fixture in `tmp_path` — no sibling-worktree fixture,
    no fixed row count needed for timing, so this never depends on anything
    outside the repo and never skips in CI (2026-09-27 orchestrator ruling:
    the earlier version of this test depended on an absolute path into a
    sibling `dragonfly-ram-spike` worktree that CI does not have). Instead of
    racing a wall-clock sleep against however long a real write happens to
    take on a given machine, this brackets the writer's OWN transaction via a
    `sqlite3.Connection` subclass that blocks in `commit()` — every real
    UPDATE/DELETE/INSERT `set_cluster_memberships` issues has already
    executed and the write lock is genuinely held — until the reader has had
    its chance to open, independent of row count or CPU speed.
    (`sqlite3.Connection` is an immutable builtin type — its `commit` method
    can't be monkeypatched directly, hence the subclass + `factory=` seam.)
    """
    import numpy as np

    db = tmp_path / "memories.db"
    store = MemoryStore(db)
    ids = []
    for i in range(200):
        m = _mem(f"synthetic memory {i}")
        store.create(m)
        ids.append(m.id)
    store.close()
    _run_check(db)  # "already done" precondition

    memberships = {mid: i % 4 for i, mid in enumerate(ids)}
    centroids = np.random.default_rng(0).random((4, 8)).astype(np.float32)

    started = threading.Event()
    proceed = threading.Event()
    done = threading.Event()
    target_conn: list[sqlite3.Connection] = []

    class _BlockingConnection(sqlite3.Connection):
        def commit(self):
            # Only the WRITER's own connection blocks here — the reader's
            # (and the writer's own constructor-time schema-DDL) commits
            # must pass through untouched, or this test would
            # deadlock/misattribute.
            if target_conn and target_conn[0] is self:
                started.set()
                # Bounded on purpose: a reader open that blocked on this writer would wait for a gate only the test
                # thread (the reader) opens; expiry lets the commit finish, so that regression ends as the `elapsed`
                # assert below.
                proceed.wait(timeout=5)
            return super().commit()

    real_connect = sqlite3.connect

    def connect_with_blocking_factory(*args, **kwargs):
        cls = _BlockingConnection  # on top of the class the open asked for, if it asked for one
        kwargs["factory"] = type(cls.__name__, (cls, kwargs.get("factory", sqlite3.Connection)), {})
        return real_connect(*args, **kwargs)

    monkeypatch.setattr(sqlite3, "connect", connect_with_blocking_factory)

    def _run_clustering():
        # A fresh MemoryStore/connection — sqlite3 connections cannot cross
        # threads, so the writer opens its own inside the thread it runs on.
        writer_store = MemoryStore(db, integrity_check=False)
        target_conn.append(writer_store._conn)
        try:
            writer_store.set_cluster_memberships(memberships, centroids, model_id="test-model")
        finally:
            target_conn.clear()
            writer_store.close()
        done.set()

    t = threading.Thread(target=_run_clustering)
    release_at_teardown(request, proceed, [t])
    t.start()
    assert started.wait(timeout=5), (
        "the writer's real commit should have been reached (and blocked) within 5s"
    )

    t0 = time.time()
    reader = MemoryStore(db, integrity_check=False)
    elapsed = time.time() - t0
    reader.close()

    proceed.set()
    finish_threads(t)

    assert done.is_set(), "clustering write should have completed once the commit was let go"
    assert elapsed <= 2.0  # the blocked open waited up to the 30 s busy timeout; 2 s leaves room for a busy host
