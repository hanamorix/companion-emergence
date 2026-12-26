"""`scripts/check_bundled_sqlite3.py`, the check of the shipped `sqlite3` program (#897)."""

from __future__ import annotations

import importlib.util
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).resolve().parents[3] / "scripts" / "check_bundled_sqlite3.py"
_spec = importlib.util.spec_from_file_location("check_bundled_sqlite3_under_test", _SCRIPT)
check = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(check)


def test_every_damage_is_one_python_cannot_read_past(tmp_path):
    original = tmp_path / "original.db"
    check.make_database(original)
    with closing(sqlite3.connect(original)) as conn:
        assert conn.execute("PRAGMA integrity_check").fetchall() == [("ok",)]

    for name, damage in check.DAMAGE.items():
        damaged = tmp_path / f"{name}.db"
        damaged.write_bytes(damage(original.read_bytes()))
        with closing(sqlite3.connect(damaged)) as conn:
            try:
                verdict = conn.execute("PRAGMA integrity_check").fetchall()
            except sqlite3.DatabaseError:
                continue
        assert verdict != [("ok",)], name


def test_a_missing_program_and_one_that_fails_both_stop_the_check(monkeypatch, tmp_path):
    with pytest.raises(SystemExit, match="-version exited"):
        check.check(Path(sys.executable))  # Python refuses `-version`

    monkeypatch.setattr(sys, "executable", str(tmp_path / "python"))
    with pytest.raises(SystemExit, match="no sqlite3 program beside"):
        check.main()


def test_a_repair_that_reads_without_the_program_stops_the_check(monkeypatch):
    monkeypatch.setattr("brain.utils.sqlite_open.bundled_sqlite3", lambda: None)
    with pytest.raises(SystemExit, match="did not read the damaged database"):
        check.check_salvage()


def test_a_program_with_linenoise_in_it_needs_the_notice_beside_it(tmp_path):
    program = tmp_path / "sqlite3"
    program.write_bytes(b"\x00nothing else in here\x00")
    check.check_notice(program)

    program.write_bytes(b"\x00LINENOISE_COLS\x00")
    with pytest.raises(SystemExit, match="linenoise"):
        check.check_notice(program)

    (tmp_path / "sqlite3-NOTICE.txt").write_bytes((_SCRIPT.parents[1] / "app" / "sqlite3-NOTICE.txt").read_bytes())
    check.check_notice(program)
