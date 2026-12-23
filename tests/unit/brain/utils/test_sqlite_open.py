"""Unit tests of `brain.utils.sqlite_open` on real SQLite files and `:memory:`."""

from __future__ import annotations

import dataclasses
import inspect
import sqlite3

import pytest

from brain import dev_constants
from brain.health.anomaly import BrainIntegrityError
from brain.utils import sqlite_open
from brain.utils.sqlite_open import (
    OpenProfile,
    check_integrity,
    close_on_error,
    default_profile,
    open_store_connection,
    strict_wal_profile,
)
from tests.unit.brain.utils.test_sqlite_open_equivalence import (
    CLOSE,
    NOT_OK_ROWS,
    install,
)


def test_statements_run_in_the_documented_order(tmp_path, monkeypatch) -> None:
    rec = install(monkeypatch, tmp_path)
    seen = []
    conn = open_store_connection(
        tmp_path / "a.db",
        caller="TestStore",
        integrity_check=True,
        setup=lambda c: seen.append(list(c.trace)),
    )
    assert rec.conns == [conn]
    assert seen == [
        ["PRAGMA main.integrity_check", "PRAGMA journal_mode = WAL", "PRAGMA busy_timeout = 5000"]
    ]
    assert rec.connects == [
        {
            # the recorder gives paths a tmp token and forward slashes, on every OS
            "args": ["<TMP>/a.db"],
            "kwargs": {"timeout": 5.0},
        }
    ]
    conn.close()


def test_integrity_false_issues_no_integrity_statement(tmp_path, monkeypatch) -> None:
    install(monkeypatch, tmp_path)
    conn = open_store_connection(tmp_path / "a.db", caller="TestStore", integrity_check=False)
    assert conn.trace == ["PRAGMA journal_mode = WAL", "PRAGMA busy_timeout = 5000"]
    conn.close()


def test_integrity_check_is_a_required_keyword() -> None:
    p = inspect.signature(open_store_connection).parameters["integrity_check"]
    assert p.kind is inspect.Parameter.KEYWORD_ONLY
    assert p.default is inspect.Parameter.empty
    with pytest.raises(TypeError):
        open_store_connection(":memory:", caller="TestStore")  # type: ignore[call-arg]


def test_a_profile_has_no_default_timeout_of_its_own() -> None:
    """The timeout is stated by whoever builds a profile (the two module profiles read the dev constant): a field
    default would be a second copy frozen at class definition (#531)."""
    with pytest.raises(TypeError):
        OpenProfile()  # type: ignore[call-arg]


def test_the_module_profiles_use_wal_are_frozen_and_read_the_constant() -> None:
    assert default_profile().journal_mode == strict_wal_profile().journal_mode == "WAL"
    assert default_profile() == OpenProfile(dev_constants.SQLITE_STORE_BUSY_TIMEOUT_S, True)
    assert strict_wal_profile() == OpenProfile(dev_constants.SQLITE_STORE_BUSY_TIMEOUT_S, False)
    with pytest.raises(dataclasses.FrozenInstanceError):
        default_profile().wal_fallback = False  # type: ignore[misc]


def test_a_profile_timeout_reaches_connect_and_the_pragma(tmp_path, monkeypatch) -> None:
    rec = install(monkeypatch, tmp_path)
    conn = open_store_connection(
        tmp_path / "a.db",
        caller="TestStore",
        integrity_check=False,
        profile=OpenProfile(busy_timeout_s=30.0),
    )
    assert rec.connects[0]["kwargs"]["timeout"] == 30.0
    assert "PRAGMA busy_timeout = 30000" in conn.trace
    assert conn.execute("PRAGMA busy_timeout").fetchone()[0] == 30000
    conn.close()


def test_wal_failure_is_swallowed_by_the_default_profile(tmp_path, monkeypatch) -> None:
    rec = install(monkeypatch, tmp_path)
    rec.fail_on("PRAGMA journal_mode = WAL", sqlite3.OperationalError("no WAL"))
    conn = open_store_connection(tmp_path / "a.db", caller="TestStore", integrity_check=False)
    assert "PRAGMA busy_timeout = 5000" in conn.trace
    conn.close()


def test_only_operational_error_is_swallowed_on_the_wal_pragma(tmp_path, monkeypatch) -> None:
    """Base caught `sqlite3.OperationalError` only: any other DatabaseError from the
    WAL pragma (a non-database file opened without the integrity check) propagates."""
    rec = install(monkeypatch, tmp_path)
    exc = sqlite3.DatabaseError("file is not a database")
    rec.fail_on("PRAGMA journal_mode = WAL", exc)
    with pytest.raises(sqlite3.DatabaseError) as raised:
        open_store_connection(
            tmp_path / "a.db", caller="TestStore", integrity_check=False, profile=default_profile()
        )
    assert raised.value is exc
    assert CLOSE in rec.conns[0].trace
    assert not any("busy_timeout" in s for s in rec.conns[0].trace)


def test_a_fractional_timeout_reaches_connect_and_the_pragma_unrounded(
    tmp_path, monkeypatch
) -> None:
    rec = install(monkeypatch, tmp_path)
    conn = open_store_connection(
        tmp_path / "a.db",
        caller="TestStore",
        integrity_check=False,
        profile=OpenProfile(busy_timeout_s=0.5),
    )
    assert rec.connects[0]["kwargs"]["timeout"] == 0.5
    assert "PRAGMA busy_timeout = 500" in conn.trace
    conn.close()


def test_wal_failure_propagates_and_closes_under_the_strict_profile(tmp_path, monkeypatch) -> None:
    rec = install(monkeypatch, tmp_path)
    exc = sqlite3.OperationalError("no WAL")
    rec.fail_on("PRAGMA journal_mode = WAL", exc)
    with pytest.raises(sqlite3.OperationalError) as raised:
        open_store_connection(
            tmp_path / "a.db",
            caller="TestStore",
            integrity_check=False,
            profile=strict_wal_profile(),
        )
    assert raised.value is exc
    assert CLOSE in rec.conns[0].trace
    assert not any("busy_timeout" in s for s in rec.conns[0].trace)


def test_not_ok_result_raises_with_the_detail_and_closes(tmp_path, monkeypatch) -> None:
    rec = install(monkeypatch, tmp_path)
    rec.integrity_result = NOT_OK_ROWS
    with pytest.raises(BrainIntegrityError) as raised:
        open_store_connection(tmp_path / "a.db", caller="TestStore", integrity_check=True)
    assert str(raised.value) == (
        f"integrity check failed for {tmp_path / 'a.db'}: *** in database main ***; row 1 missing"
    )
    assert CLOSE in rec.conns[0].trace
    with pytest.raises(sqlite3.ProgrammingError):
        rec.conns[0].execute("SELECT 1")
    assert not any("journal_mode" in s or "busy_timeout" in s for s in rec.conns[0].trace)


def test_check_integrity_does_not_close_the_connection(tmp_path, monkeypatch) -> None:
    rec = install(monkeypatch, tmp_path)
    conn = sqlite3.connect(str(tmp_path / "a.db"))
    check_integrity(conn, tmp_path / "a.db", caller="TestStore")  # ok result: no raise
    rec.integrity_result = NOT_OK_ROWS
    with pytest.raises(BrainIntegrityError):
        check_integrity(conn, tmp_path / "a.db", caller="TestStore")
    assert CLOSE not in conn.trace
    conn.close()


def test_the_caller_label_reaches_the_retry_log(tmp_path, monkeypatch, caplog) -> None:
    monkeypatch.setattr("brain.health.integrity_retry.time.sleep", lambda s: None)
    rec = install(monkeypatch, tmp_path)
    rec.fail_on("PRAGMA main.integrity_check", sqlite3.OperationalError("disk I/O error"), times=1)
    with caplog.at_level("WARNING", logger="brain.health.integrity_retry"):
        open_store_connection(
            tmp_path / "a.db", caller="LabelledStore", integrity_check=True
        ).close()
    assert any("LabelledStore" in r.getMessage() for r in caplog.records)


def test_row_factory_is_left_alone(tmp_path) -> None:
    conn = open_store_connection(tmp_path / "a.db", caller="TestStore", integrity_check=True)
    assert conn.row_factory is None
    assert conn.execute("PRAGMA main.integrity_check").fetchall() == [("ok",)]
    conn.close()


def test_setup_runs_last_gets_the_connection_and_can_set_a_row_factory(tmp_path) -> None:
    def setup(conn: sqlite3.Connection) -> None:
        conn.row_factory = sqlite3.Row
        conn.execute("CREATE TABLE t (x)")

    conn = open_store_connection(
        tmp_path / "a.db", caller="TestStore", integrity_check=True, setup=setup
    )
    assert conn.row_factory is sqlite3.Row
    assert conn.execute("SELECT count(*) FROM t").fetchone()[0] == 0
    conn.close()


def test_a_failing_setup_closes_the_connection_and_propagates_the_same_exception(
    tmp_path, monkeypatch
) -> None:
    rec = install(monkeypatch, tmp_path)
    exc = RuntimeError("setup broke")

    def setup(conn: sqlite3.Connection) -> None:
        raise exc

    with pytest.raises(RuntimeError) as raised:
        open_store_connection(
            tmp_path / "a.db", caller="TestStore", integrity_check=True, setup=setup
        )
    assert raised.value is exc
    assert CLOSE in rec.conns[0].trace


def test_the_in_memory_database_opens_with_the_default_profile() -> None:
    conn = open_store_connection(":memory:", caller="TestStore", integrity_check=True)
    assert conn.execute("PRAGMA busy_timeout").fetchone()[0] == 5000
    conn.close()


@pytest.mark.parametrize(
    "settings",
    [
        pytest.param({"journal_mode": "DELETE"}, id="delete-failure-ignored"),
        pytest.param({"journal_mode": None}, id="leave-failure-ignored"),
        pytest.param({"journal_mode": "MEMORY", "wal_fallback": False}, id="unlisted-mode"),
        pytest.param({"journal_mode": "WAL; DROP TABLE t", "wal_fallback": False}, id="sql-text"),
        pytest.param({"journal_mode": "wal"}, id="other-spelling"),
        pytest.param({"read_only": True}, id="read-only-with-a-mode"),
    ],
)
def test_a_profile_outside_the_closed_set_cannot_be_built(settings) -> None:
    with pytest.raises(ValueError):
        OpenProfile(5.0, **settings)


@pytest.mark.parametrize("before, journal_mode, after", [("WAL", "DELETE", "delete"), ("DELETE", None, "delete"), ("WAL", None, "wal")])
def test_the_journal_mode_is_the_profiles(tmp_path, before, journal_mode, after) -> None:
    """None leaves the file's journal mode as the connection finds it."""
    seed = sqlite3.connect(tmp_path / "a.db")
    seed.execute(f"PRAGMA journal_mode = {before}")
    seed.execute("CREATE TABLE t (x)")
    seed.close()
    conn = open_store_connection(
        tmp_path / "a.db",
        caller="TestStore",
        integrity_check=False,
        profile=OpenProfile(None, wal_fallback=False, journal_mode=journal_mode, autocommit=True),
    )
    assert conn.execute("PRAGMA journal_mode").fetchone()[0] == after
    assert conn.isolation_level is None
    assert conn.execute("PRAGMA busy_timeout").fetchone()[0] == 5000  # None: sqlite3.connect's default wait
    conn.close()


def test_a_read_only_open_neither_writes_nor_creates_the_file(tmp_path) -> None:
    profile = OpenProfile(None, wal_fallback=False, journal_mode=None, read_only=True)
    with pytest.raises(sqlite3.OperationalError):
        open_store_connection(tmp_path / "absent.db", caller="TestStore", integrity_check=False, profile=profile)
    assert not (tmp_path / "absent.db").exists()
    sqlite3.connect(tmp_path / "a.db").execute("CREATE TABLE t (x)").connection.close()
    conn = open_store_connection(tmp_path / "a.db", caller="TestStore", integrity_check=False, profile=profile)
    with pytest.raises(sqlite3.OperationalError, match="readonly"):
        conn.execute("INSERT INTO t VALUES (1)")
    conn.close()


def test_close_on_error_is_exported() -> None:
    assert sqlite_open.close_on_error is close_on_error


def test_the_default_profile_reads_the_busy_timeout_at_open_time(tmp_path, monkeypatch) -> None:
    """#528 / #602: the dev constant is read when a store opens, not frozen at import."""
    monkeypatch.setattr(dev_constants, "SQLITE_STORE_BUSY_TIMEOUT_S", 12.0)
    conn = open_store_connection(tmp_path / "a.db", caller="TestStore", integrity_check=False)
    assert conn.execute("PRAGMA busy_timeout").fetchone()[0] == 12000
    conn.close()
