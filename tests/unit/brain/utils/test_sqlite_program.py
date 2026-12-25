"""The finder for the `sqlite3` program the app ships beside its Python (#897)."""

from __future__ import annotations

import sys

from brain.utils.sqlite_program import bundled_sqlite3


def test_the_program_beside_the_interpreter_is_found_and_none_means_it_is_not_there(monkeypatch, tmp_path):
    name = "sqlite3.exe" if sys.platform == "win32" else "sqlite3"
    monkeypatch.setattr(sys, "executable", str(tmp_path / "python"))
    monkeypatch.setenv("PATH", str(tmp_path / "elsewhere"))
    (tmp_path / "elsewhere").mkdir()
    (tmp_path / "elsewhere" / name).write_bytes(b"another copy")

    assert bundled_sqlite3() is None  # a copy on PATH is not the app's own

    (tmp_path / name).write_bytes(b"not a program")  # found without being run
    assert bundled_sqlite3() == tmp_path / name


def test_an_interpreter_that_does_not_know_its_path_never_finds_a_program_in_the_current_folder(monkeypatch, tmp_path):
    (tmp_path / "sqlite3").write_bytes(b"x")
    (tmp_path / "sqlite3.exe").write_bytes(b"x")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "executable", "")

    assert bundled_sqlite3() is None
