"""#838 step 19 (spec 8.1, 6.1, 5.1; build answers B3 Q3 and B5 Q4): the generic database operations of ``brain.utils.sqlite_open``.

``reindex``, ``copy_database`` (the copy of a live database, backup only) and ``move_database_aside`` (the one mover of a damaged
database set into ``damaged_files/``, with its one report row). The open sequence itself is not touched here (spec 15 row 21).

A test that needs the data home to be a folder sets ``KINDLED_HOME`` with its own ``monkeypatch`` and does NOT take
``tests.home_support.home_is_tmp_path`` as well.
"""

from __future__ import annotations

import json
import logging
import os
import sqlite3
from pathlib import Path

import pytest

from brain import dev_constants
from brain.health.alarm import compute_pending_alarms
from brain.health.anomaly import LEGAL_PAIRS
from brain.health.report import report_io_fault
from brain.utils import damaged_files, log_throttle, sqlite_open

LOG_NAME = dev_constants.HEARTBEAT_LOG_NAME
STAMP = "2026-04-25T18-30-00.123456Z"
STAMP_2 = "2026-04-25T18-31-00.000001Z"


@pytest.fixture(autouse=True)
def _fresh_throttle(monkeypatch):
    monkeypatch.setattr(log_throttle, "_last", {})


@pytest.fixture
def roots(tmp_path, monkeypatch):
    """A data home with a persona folder under it, and a folder under neither."""
    home = tmp_path / "home"
    persona = home / "personas" / "Nell"
    persona.mkdir(parents=True)
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    monkeypatch.setenv("KINDLED_HOME", str(home))
    return {"home": home, "persona": persona, "outside": outside}


@pytest.fixture
def persona(roots) -> Path:
    return roots["persona"]


def _write_set(db: Path, suffixes=("-journal", "-wal", "-shm"), main: bytes = b"main bytes") -> dict[str, bytes]:
    """A fake damaged set: plain bytes (the mover reads none of them)."""
    db.parent.mkdir(parents=True, exist_ok=True)
    files = {"": main}
    files.update({suffix: f"sidecar {suffix}".encode() for suffix in suffixes})
    for suffix, data in files.items():
        db.with_name(db.name + suffix).write_bytes(data)
    return files


def _rows(persona: Path) -> list[dict]:
    log = persona / LOG_NAME
    if not log.exists():
        return []
    return [a for line in log.read_text(encoding="utf-8").splitlines() for a in json.loads(line)["anomalies"]]


def _kept_files(persona: Path) -> dict[str, bytes]:
    """Every kept-aside file, ``<stamp>/<relative path>`` -> bytes."""
    root = persona / dev_constants.DAMAGED_FILES_DIRNAME
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob("*") if p.is_file()} if root.exists() else {}


# ---- C1: the mover ------------------------------------------------------------------------------------------------------------


def test_c1_the_sidecar_suffixes_are_the_dev_constant():
    assert dev_constants.DATABASE_SIDECAR_SUFFIXES == ("-journal", "-wal", "-shm")


def test_c1_a_set_goes_into_one_stamp_folder_by_rename_and_nothing_is_left(persona):
    db = persona / "known_names.db"
    files = _write_set(db)
    kept = sqlite_open.move_database_aside(db, persona, replacement_follows=False)
    assert kept is not None and kept.parent.parent == persona / dev_constants.DAMAGED_FILES_DIRNAME
    assert kept.name == "known_names.db"
    stamp = kept.parent.name
    assert _kept_files(persona) == {f"{stamp}/known_names.db{suffix}": data for suffix, data in files.items()}
    assert [p for p in persona.iterdir() if p.name.startswith("known_names.db")] == []  # the live set is gone
    assert os.path.isdir(kept.parent) and len(list((persona / dev_constants.DAMAGED_FILES_DIRNAME).iterdir())) == 1


def test_c1_with_a_replacement_following_the_main_file_is_linked_and_stays_live(persona):
    db = persona / "memories.db"
    files = _write_set(db)
    kept = sqlite_open.move_database_aside(db, persona, replacement_follows=True)
    assert kept is not None
    assert db.read_bytes() == files[""] and os.path.samefile(db, kept)  # never absent: the same inode as the kept copy
    for suffix in dev_constants.DATABASE_SIDECAR_SUFFIXES:
        assert not db.with_name(db.name + suffix).exists()
        assert (kept.parent / f"memories.db{suffix}").read_bytes() == files[suffix]


@pytest.mark.parametrize("present", [(), ("-wal",), ("-journal", "-shm")], ids=["main-only", "wal-only", "journal-and-shm"])
def test_c1_only_the_sidecars_that_exist_are_moved(persona, present):
    db = persona / "works.db"
    files = _write_set(db, present)
    kept = sqlite_open.move_database_aside(db, persona, replacement_follows=False)
    assert kept is not None
    assert sorted(p.name for p in kept.parent.iterdir()) == sorted(f"works.db{s}" for s in files)


def test_c1_the_sidecars_are_the_dev_constant_not_a_private_list(persona, monkeypatch):
    monkeypatch.setattr(dev_constants, "DATABASE_SIDECAR_SUFFIXES", ("-extra",))
    db = persona / "k.db"
    _write_set(db, ("-wal", "-extra"))
    kept = sqlite_open.move_database_aside(db, persona, replacement_follows=False)
    assert kept is not None
    assert sorted(p.name for p in kept.parent.iterdir()) == ["k.db", "k.db-extra"]
    assert (persona / "k.db-wal").exists()  # not in the constant here: left


def test_c1_rename_mode_moves_the_sidecars_before_the_main_file(persona, monkeypatch):
    db = persona / "known_names.db"
    _write_set(db)
    order: list[str] = []
    real = sqlite_open.move_aside
    monkeypatch.setattr(sqlite_open, "move_aside", lambda path, *a: (order.append(path.name), real(path, *a))[1])
    sqlite_open.move_database_aside(db, persona, replacement_follows=False)
    assert order == ["known_names.db-journal", "known_names.db-wal", "known_names.db-shm", "known_names.db"]


def test_c1_link_mode_links_the_main_file_before_any_sidecar_moves(persona, monkeypatch):
    db = persona / "known_names.db"
    _write_set(db)
    order: list[str] = []
    real_link, real_move = sqlite_open.link_aside, sqlite_open.move_aside
    monkeypatch.setattr(sqlite_open, "link_aside", lambda path, *a: (order.append("link " + path.name), real_link(path, *a))[1])
    monkeypatch.setattr(sqlite_open, "move_aside", lambda path, *a: (order.append("move " + path.name), real_move(path, *a))[1])
    sqlite_open.move_database_aside(db, persona, replacement_follows=True)
    assert order == ["link known_names.db", "move known_names.db-journal", "move known_names.db-wal", "move known_names.db-shm"]


def test_c1_a_failing_link_in_link_mode_moves_nothing(persona, monkeypatch):
    db = persona / "memories.db"
    files = _write_set(db)

    def no_link(src, dst, **k):
        raise PermissionError(13, "denied")

    def no_copy(src, dst, **k):
        raise PermissionError(13, "denied")

    monkeypatch.setattr(damaged_files.os, "link", no_link)
    monkeypatch.setattr(damaged_files.shutil, "copyfileobj", no_copy)
    assert sqlite_open.move_database_aside(db, persona, replacement_follows=True) is None
    assert {p.name: p.read_bytes() for p in persona.iterdir() if p.is_file() and p.name.startswith("memories.db")} == {
        f"memories.db{s}": d for s, d in files.items()
    }
    assert _kept_files(persona) == {}
    (row,) = _rows(persona)
    assert row["kind"] == "io_fault" and row["action"] == "alarmed_unrecoverable" and row["file"] == "memories.db"


def test_c1_the_root_decision_runs_first_and_a_persona_folder_that_holds_the_file_asks_for_a_path(persona, monkeypatch):
    db = persona / "known_names.db"
    _write_set(db)
    order: list[str] = []
    real_decide, real_path = sqlite_open.keep_aside_decision, damaged_files.kept_aside_path
    monkeypatch.setattr(sqlite_open, "keep_aside_decision", lambda *a: (order.append("decision"), real_decide(*a))[1])
    monkeypatch.setattr(damaged_files, "kept_aside_path", lambda *a, **k: (order.append("path"), real_path(*a, **k))[1])
    assert sqlite_open.move_database_aside(db, persona, replacement_follows=False) is not None
    assert order[0] == "decision" and "path" in order[1:]


@pytest.mark.parametrize("where", ["home", "outside"], ids=["under-the-home-not-this-persona", "under-neither-root"])
def test_c1_a_persona_folder_that_does_not_hold_the_file_keeps_nothing_aside(persona, roots, monkeypatch, caplog, where):
    """NONE (the file belongs to no persona) and NOT_REPAIRED (under no root): nothing moved, no path asked for, no row, one WARNING."""
    folder = roots["home"] if where == "home" else roots["outside"]
    db = folder / "stray.db"
    files = _write_set(db)
    asked: list[object] = []
    real_path = damaged_files.kept_aside_path
    monkeypatch.setattr(damaged_files, "kept_aside_path", lambda *a, **k: (asked.append(a), real_path(*a, **k))[1])
    with caplog.at_level(logging.DEBUG, logger=sqlite_open.logger.name):
        assert sqlite_open.move_database_aside(db, persona, replacement_follows=False) is None
        assert sqlite_open.move_database_aside(db, persona, replacement_follows=False) is None
    assert asked == []
    assert {p.name: p.read_bytes() for p in folder.iterdir() if p.is_file()} == {f"stray.db{s}": d for s, d in files.items()}
    assert _rows(persona) == [] and not (persona / dev_constants.DAMAGED_FILES_DIRNAME).exists()
    levels = [r.levelno for r in caplog.records if "left where it is" in r.getMessage()]
    assert levels == [logging.WARNING, logging.DEBUG]  # once, then throttled


def test_c1_a_database_in_a_subfolder_keeps_its_relative_path(persona):
    db = persona / "kindled_link" / "kindled_link.db"
    _write_set(db, ("-wal",))
    kept = sqlite_open.move_database_aside(db, persona, replacement_follows=False)
    assert kept is not None
    stamp = kept.parents[1].name
    assert kept == persona / dev_constants.DAMAGED_FILES_DIRNAME / stamp / "kindled_link" / "kindled_link.db"
    assert sorted(_kept_files(persona)) == [f"{stamp}/kindled_link/kindled_link.db{s}" for s in ("", "-wal")]
    (row,) = _rows(persona)
    assert row["file"] == "kindled_link/kindled_link.db"


@pytest.mark.parametrize("sidecars", [(), ("-journal", "-wal", "-shm")], ids=["nothing", "sidecars"])
def test_c1_a_main_file_that_is_gone_is_none_and_its_sidecars_are_still_moved(persona, sidecars):
    for suffix in sidecars:
        (persona / f"known_names.db{suffix}").write_bytes(b"orphan sidecar")
    assert sqlite_open.move_database_aside(persona / "known_names.db", persona, replacement_follows=True) is None
    assert sorted(Path(name).name for name in _kept_files(persona)) == sorted(f"known_names.db{s}" for s in sidecars)
    assert [r["action"] for r in _rows(persona)] == ["kept_aside"] * bool(sidecars)
    assert not list(persona.glob("known_names.db*"))


def test_c1_a_main_file_that_vanishes_under_the_move_is_none_logged_and_writes_no_row(persona, monkeypatch, caplog):
    db = persona / "known_names.db"
    _write_set(db, ())

    def gone(src, dst):
        raise FileNotFoundError(2, "moved by another process")

    monkeypatch.setattr(damaged_files, "replace_file", gone)
    with caplog.at_level(logging.WARNING, logger=sqlite_open.logger.name):
        assert sqlite_open.move_database_aside(db, persona, replacement_follows=False) is None
    assert _rows(persona) == []
    assert any("went away while it was being kept aside" in r.getMessage() for r in caplog.records)


def test_c1_a_sidecar_that_vanishes_is_skipped_and_the_rest_is_moved(persona, monkeypatch):
    db = persona / "known_names.db"
    files = _write_set(db)
    real = damaged_files.replace_file

    def vanish_wal(src, dst):
        if str(src).endswith("-wal"):
            os.remove(src)  # SQLite removed it between the check and the move
        return real(src, dst)

    monkeypatch.setattr(damaged_files, "replace_file", vanish_wal)
    kept = sqlite_open.move_database_aside(db, persona, replacement_follows=False)
    assert kept is not None
    assert sorted(p.name for p in kept.parent.iterdir()) == sorted(f"known_names.db{s}" for s in files if s != "-wal")
    assert [r["detail"] for r in _rows(persona)] == ["database set kept aside (3 file(s))"]


def test_c1_a_failing_move_of_the_main_file_leaves_it_live_reports_once_and_never_raises(persona, monkeypatch, caplog):
    db = persona / "known_names.db"
    files = _write_set(db, ())

    def refuse(src, dst):
        raise PermissionError(13, "in use")

    monkeypatch.setattr(damaged_files, "replace_file", refuse)
    with caplog.at_level(logging.WARNING, logger=sqlite_open.logger.name):
        assert sqlite_open.move_database_aside(db, persona, replacement_follows=False) is None
        assert sqlite_open.move_database_aside(db, persona, replacement_follows=False) is None
    assert db.read_bytes() == files[""]
    (row,) = _rows(persona)  # the second report inside the throttle interval writes none
    assert row["kind"] == "io_fault" and row["action"] == "alarmed_unrecoverable" and row["file"] == "known_names.db"
    assert any("could not keep database" in r.getMessage() for r in caplog.records)


def test_c1_a_failing_move_of_a_subfolder_database_names_it_by_its_relative_path(persona, monkeypatch):
    db = persona / "kindled_link" / "kindled_link.db"
    _write_set(db, ())

    def refuse(src, dst):
        raise PermissionError(13, "in use")

    monkeypatch.setattr(damaged_files, "replace_file", refuse)
    assert sqlite_open.move_database_aside(db, persona, replacement_follows=False) is None
    (row,) = _rows(persona)
    assert row["kind"] == "io_fault" and row["file"] == "kindled_link/kindled_link.db"  # B5 Q4, not "kindled_link.db"


def test_c1_accepted_edge_in_link_mode_a_sidecar_that_fails_after_the_link_leaves_the_set_live_and_reports(persona, monkeypatch):
    """[#838 s19 E1] Link mode: the main file is linked first, a sidecar move then fails. The call is None with one `io_fault` row; the
    live set is as it was (the main file and the unmoved sidecars stay), the extra link and the sidecar already moved stay in the stamp
    folder, nothing is deleted, and no `kept_aside` row is written."""
    db = persona / "memories.db"
    files = _write_set(db)
    real = damaged_files.replace_file

    def refuse_wal(src, dst):
        if str(src).endswith("-wal"):
            raise PermissionError(13, "in use")
        return real(src, dst)

    monkeypatch.setattr(damaged_files, "replace_file", refuse_wal)
    assert sqlite_open.move_database_aside(db, persona, replacement_follows=True, stamp=STAMP) is None
    assert db.read_bytes() == files[""] and db.with_name("memories.db-wal").read_bytes() == files["-wal"]  # the live set still holds the file
    kept = {name.split("/", 1)[1]: data for name, data in _kept_files(persona).items()}
    assert kept == {"memories.db": files[""], "memories.db-journal": files["-journal"]}  # the link and the sidecar moved before the failure
    assert [r["action"] for r in _rows(persona)] == ["alarmed_unrecoverable"]


def test_c1_accepted_edge_sidecars_already_moved_when_the_main_move_fails_stay_in_the_stamp_folder(persona, monkeypatch):
    """[#838 s19 E1] Rename mode: the sidecars are moved first, so a failing main move leaves them kept, the main file live, nothing
    deleted, and no `kept_aside` row; the caller's next try keeps the main file aside in another stamp folder."""
    db = persona / "known_names.db"
    files = _write_set(db)
    real = damaged_files.replace_file

    def refuse_main(src, dst):
        if Path(src) == db:
            raise PermissionError(13, "in use")
        return real(src, dst)

    monkeypatch.setattr(damaged_files, "replace_file", refuse_main)
    assert sqlite_open.move_database_aside(db, persona, replacement_follows=False, stamp=STAMP) is None
    assert db.read_bytes() == files[""]  # still live
    assert {name.split("/", 1)[1]: data for name, data in _kept_files(persona).items()} == {
        f"known_names.db{s}": d for s, d in files.items() if s
    }
    assert [r["action"] for r in _rows(persona)] == ["alarmed_unrecoverable"]
    monkeypatch.setattr(damaged_files, "replace_file", real)
    kept = sqlite_open.move_database_aside(db, persona, replacement_follows=False, stamp=STAMP_2)
    assert kept is not None and kept.parent.name == STAMP_2 and not db.exists()


def test_c1_a_caller_stamp_puts_a_pair_into_one_folder_and_none_makes_its_own(persona):
    for name in ("memories.db", "hebbian.db"):
        _write_set(persona / name, ("-wal",))
    first = sqlite_open.move_database_aside(persona / "memories.db", persona, replacement_follows=True, stamp=STAMP)
    second = sqlite_open.move_database_aside(persona / "hebbian.db", persona, replacement_follows=True, stamp=STAMP)
    assert first is not None and second is not None and first.parent == second.parent
    assert first.parent.name == STAMP
    assert sorted(p.name for p in first.parent.iterdir()) == ["hebbian.db", "hebbian.db-wal", "memories.db", "memories.db-wal"]
    third = sqlite_open.move_database_aside(persona / "memories.db", persona, replacement_follows=True)
    assert third is not None and third.parent.name != STAMP  # no stamp given: a new event, a new folder


def test_c1_a_taken_name_in_the_stamp_folder_takes_a_number(persona):
    db = persona / "known_names.db"
    for content in (b"one", b"two"):
        db.write_bytes(content)
        sqlite_open.move_database_aside(db, persona, replacement_follows=False, stamp=STAMP)
    folder = persona / dev_constants.DAMAGED_FILES_DIRNAME / STAMP
    assert {p.name: p.read_bytes() for p in folder.iterdir()} == {"known_names.db": b"one", "known_names.db-1": b"two"}


# ---- C2: the row --------------------------------------------------------------------------------------------------------------


def test_c2_one_row_per_set_names_the_live_file_and_the_kept_main_file(persona, caplog):
    db = persona / "known_names.db"
    _write_set(db)
    with caplog.at_level(logging.WARNING):
        kept = sqlite_open.move_database_aside(db, persona, replacement_follows=False)
    (row,) = _rows(persona)  # one row for four files
    assert row["kind"] == "sqlite_integrity_fail" and row["action"] == "kept_aside"
    assert row["file"] == "known_names.db"  # never a -journal / -wal / -shm / .corrupt- name (B5 Q4)
    assert row["quarantine_path"] == kept.relative_to(persona).as_posix()
    assert row["detail"] == "database set kept aside (4 file(s))"
    assert not [r for r in caplog.records if "illegal" in r.getMessage()]  # the pair is legal


def test_c2_the_pair_is_in_the_legal_pairs_table():
    assert "kept_aside" in LEGAL_PAIRS["sqlite_integrity_fail"]


def test_c2_the_alarm_lists_the_database_on_the_first_row(persona):
    db = persona / "kindled_link" / "kindled_link.db"
    _write_set(db, ())
    sqlite_open.move_database_aside(db, persona, replacement_follows=False)
    assert [a.file for a in compute_pending_alarms(persona)] == ["kindled_link/kindled_link.db"]


def test_c2_report_io_fault_names_the_file_it_is_given_and_by_default_the_path_name(persona):
    path = persona / "kindled_link" / "kindled_link.db"
    assert report_io_fault(persona, path, OSError("a")) is True
    assert report_io_fault(persona, path, OSError("b"), file="kindled_link/kindled_link.db") is False  # the throttle key is the path
    log_throttle._last.clear()
    assert report_io_fault(persona, path, OSError("c"), file="kindled_link/kindled_link.db") is True
    assert [r["file"] for r in _rows(persona)] == ["kindled_link.db", "kindled_link/kindled_link.db"]


# ---- C4: reindex and copy_database -----------------------------------------------------------------------------------------


def _flip_index_key(db: Path, index: str, key: bytes) -> None:
    """Flip one byte of ``key`` inside the leaf page of ``index`` (a real, small index fault; a whole-page overwrite makes REINDEX raise)."""
    conn = sqlite3.connect(str(db))
    try:
        root = conn.execute("SELECT rootpage FROM sqlite_master WHERE name = ?", (index,)).fetchone()[0]
        page_size = conn.execute("PRAGMA page_size").fetchone()[0]
    finally:
        conn.close()
    with open(db, "r+b") as fh:
        fh.seek((root - 1) * page_size)
        page = bytearray(fh.read(page_size))
        at = page.find(key)
        assert at >= 0, "the key is not in the index leaf"
        page[at + len(key) - 1] ^= 0x01
        fh.seek((root - 1) * page_size)
        fh.write(bytes(page))


def test_c4_reindex_runs_the_statement_and_repairs_a_real_index_fault(tmp_path):
    db = tmp_path / "idx.db"
    conn = sqlite3.connect(str(db))
    conn.execute("CREATE TABLE t (id INTEGER PRIMARY KEY, k TEXT)")
    conn.execute("CREATE INDEX ik ON t (k)")
    conn.executemany("INSERT INTO t (k) VALUES (?)", [(f"key-{i:04d}",) for i in range(150)])
    conn.commit()
    conn.close()
    _flip_index_key(db, "ik", b"key-0050")
    conn = sqlite3.connect(str(db))
    try:
        assert conn.execute("PRAGMA integrity_check").fetchall() != [("ok",)]
        assert conn.execute("SELECT id FROM t INDEXED BY ik WHERE k = 'key-0050'").fetchall() == []  # the index misses the row
        seen: list[str] = []
        conn.set_trace_callback(seen.append)
        sqlite_open.reindex(conn)
        assert any(s.strip().upper().startswith("REINDEX MAIN.") for s in seen)
        assert conn.execute("PRAGMA integrity_check").fetchall() == [("ok",)]
        assert conn.execute("SELECT id FROM t INDEXED BY ik WHERE k = 'key-0050'").fetchall() == [(51,)]
    finally:
        conn.close()


def _wal_source(path: Path, rows_before: int, rows_after: int) -> sqlite3.Connection:
    """A WAL database whose first rows are checkpointed into the main file and whose newest rows are only in the ``-wal`` file."""
    conn = sqlite3.connect(str(path))
    conn.execute("PRAGMA journal_mode = WAL")
    conn.execute("PRAGMA wal_autocheckpoint = 0")
    conn.execute("CREATE TABLE t (id INTEGER PRIMARY KEY, v TEXT)")
    conn.executemany("INSERT INTO t (v) VALUES (?)", [(f"old-{i}",) for i in range(rows_before)])
    conn.commit()
    conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    conn.executemany("INSERT INTO t (v) VALUES (?)", [(f"new-{i}",) for i in range(rows_after)])
    conn.commit()
    return conn


def _all_rows(path: Path) -> list[tuple]:
    conn = sqlite3.connect(str(path))
    try:
        return conn.execute("SELECT id, v FROM t ORDER BY id").fetchall()
    finally:
        conn.close()


def test_c4_copy_database_copies_the_rows_that_are_only_in_the_wal_row_for_row(tmp_path):
    src_path = tmp_path / "src.db"
    src = _wal_source(src_path, 20, 30)
    try:
        # the oracle can fail: a byte copy of the main file alone has the old rows and misses the new ones
        (tmp_path / "bytes.db").write_bytes(src_path.read_bytes())
        assert len(_all_rows(tmp_path / "bytes.db")) == 20
        dest = tmp_path / "copy.db"
        sqlite_open.copy_database(src, dest)
        assert _all_rows(dest) == src.execute("SELECT id, v FROM t ORDER BY id").fetchall() and len(_all_rows(dest)) == 50
        check = sqlite3.connect(str(dest))
        try:
            assert check.execute("PRAGMA integrity_check").fetchall() == [("ok",)]
        finally:
            check.close()
        assert sorted(p.name for p in tmp_path.iterdir() if p.name.startswith("copy.db")) == ["copy.db"]  # no -wal / -shm left
        assert src.execute("SELECT count(*) FROM t").fetchone()[0] == 50  # the source is open and unchanged
    finally:
        src.close()


def test_c4_copy_database_runs_no_integrity_check_and_does_not_publish(tmp_path, monkeypatch):
    src = _wal_source(tmp_path / "src.db", 3, 3)

    def forbidden(*a, **k):
        raise AssertionError("the copy step makes no integrity check (spec 8.3, 8.10)")

    monkeypatch.setattr(sqlite_open, "check_integrity", forbidden)
    try:
        sqlite_open.copy_database(src, tmp_path / "copy.db")
        assert len(_all_rows(tmp_path / "copy.db")) == 6  # it copied; it ran no check and published nothing (no `.bak1` is made)
    finally:
        src.close()
    assert not [p for p in tmp_path.iterdir() if "bak" in p.name]


def test_c4_a_destination_that_exists_is_refused_and_left_alone(tmp_path):
    src = _wal_source(tmp_path / "src.db", 1, 1)
    dest = tmp_path / "copy.db"
    dest.write_bytes(b"an older copy")
    try:
        with pytest.raises(FileExistsError):
            sqlite_open.copy_database(src, dest)
    finally:
        src.close()
    assert dest.read_bytes() == b"an older copy"


class _FailingBackup:
    """A stand-in source whose ``backup`` fails after it has made the destination file and its sidecars (the real one is a C type)."""

    def __init__(self, exc: BaseException, dest: Path) -> None:
        self._exc = exc
        self._dest = dest

    def backup(self, target: sqlite3.Connection) -> None:
        target.execute("CREATE TABLE half (x)")
        target.commit()
        for suffix in dev_constants.DATABASE_SIDECAR_SUFFIXES:  # what a copy of a WAL database leaves while it is open
            self._dest.with_name(self._dest.name + suffix).write_bytes(b"sidecar")
        raise self._exc


def test_c4_a_failing_backup_removes_the_destination_and_its_sidecars_and_re_raises_the_same_exception(tmp_path):
    exc = sqlite3.OperationalError("disk I/O error")
    dest = tmp_path / "copy.db"
    with pytest.raises(sqlite3.OperationalError) as caught:
        sqlite_open.copy_database(_FailingBackup(exc, dest), dest)  # type: ignore[arg-type]
    assert caught.value is exc
    assert [p.name for p in tmp_path.iterdir()] == []  # the destination and all three sidecars are gone


def test_c4_a_failed_cleanup_is_logged_and_never_replaces_the_original_exception(tmp_path, monkeypatch, caplog):
    def no_delete(path):
        raise PermissionError(13, "in use")

    monkeypatch.setattr(sqlite_open, "delete_file", no_delete)
    exc = sqlite3.OperationalError("disk I/O error")
    with caplog.at_level(logging.WARNING, logger=sqlite_open.logger.name):
        with pytest.raises(sqlite3.OperationalError) as caught:
            sqlite_open.copy_database(_FailingBackup(exc, tmp_path / "copy.db"), tmp_path / "copy.db")  # type: ignore[arg-type]
    assert caught.value is exc
    assert any("could not remove" in r.getMessage() for r in caplog.records)
