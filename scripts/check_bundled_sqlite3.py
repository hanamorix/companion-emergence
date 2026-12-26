#!/usr/bin/env python3
"""Checks that the `sqlite3` program shipped beside this Python runs, and that its `.recover` salvages a damaged database (#897).

Run it with the built runtime's own Python, because the program is looked up beside the interpreter:

    app/src-tauri/python-runtime/bin/python3 -B -P scripts/check_bundled_sqlite3.py

A small made-up database is damaged in four ways. Each time `.recover` writes SQL, the same program loads that SQL into a new
file, Python runs an integrity check on the file, and its rows are compared with the original's. Then the app's own repair
is run on such a database, and has to read it with the program. Exits 1 on the first failure.
It also fails when the program contains linenoise and linenoise's copyright notice is not beside it.
Everything happens in a temporary folder.
"""

from __future__ import annotations

import sqlite3
import subprocess
import sys
import tempfile
from collections.abc import Callable
from contextlib import closing
from pathlib import Path

ROWS = 2000
PAGE = 4096
_TABLE_LEAF, _INDEX_LEAF = 0x0D, 0x0A  # the first byte of a page (SQLite file format, "B-tree Pages")
_QUERY = "SELECT id, name, body FROM notes"


def make_database(path: Path) -> None:
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute(f"PRAGMA page_size = {PAGE}")
        conn.execute("CREATE TABLE notes (id INTEGER PRIMARY KEY, name TEXT NOT NULL, body TEXT NOT NULL)")
        conn.execute("CREATE VIRTUAL TABLE notes_search USING fts5 (body)")  # memories.db has one: the program must know FTS5
        conn.execute("CREATE INDEX notes_by_name ON notes (name)")
        conn.executemany("INSERT INTO notes VALUES (?, ?, ?)", ((i, f"name {i * 7919 % ROWS:05d}", f"böse {i} " * 12) for i in range(1, ROWS + 1)))


def _overwrite_page(data: bytes, kind: int) -> bytes:
    """Overwrite the middle one of the pages of this kind (page 1, the schema, is left out)."""
    starts = [at for at in range(PAGE, len(data), PAGE) if data[at] == kind]
    at = starts[len(starts) // 2]
    return data[:at] + b"\xa5" * PAGE + data[at + PAGE :]


# How the file is damaged -> the damaged bytes. The first and last lose rows for good, the other two hold every row still.
DAMAGE: dict[str, Callable[[bytes], bytes]] = {
    "table page": lambda data: _overwrite_page(data, _TABLE_LEAF),
    "index page": lambda data: _overwrite_page(data, _INDEX_LEAF),
    "first 17 bytes": lambda data: b"\xa5" * 17 + data[17:],
    "cut in half": lambda data: data[: len(data) // 2],
}
LOSES_ROWS = {"table page", "cut in half"}


def _run(program: Path, *args: str, stdin: bytes = b"") -> bytes:
    done = subprocess.run([str(program), *args], input=stdin, capture_output=True, timeout=120, check=False)
    if done.returncode != 0:
        raise SystemExit(f"FAIL: {program.name} {' '.join(args)} exited {done.returncode}: {done.stderr.decode(errors='replace')[-500:]}")
    return done.stdout


def check_notice(program: Path) -> None:
    """linenoise's licence wants its copyright notice shipped with a program that contains it (sqlite.org's macOS one does)."""
    notice = program.with_name("sqlite3-NOTICE.txt")
    if b"linenoise" in program.read_bytes().lower() and not (notice.is_file() and "Salvatore Sanfilippo" in notice.read_text(encoding="utf-8")):
        raise SystemExit(f"FAIL: {program.name} contains linenoise, but its copyright notice is not in {notice}")


def check(program: Path) -> None:
    print("  version:", _run(program, "-version").decode().strip())
    with tempfile.TemporaryDirectory(prefix="check-sqlite3-") as folder:
        original = Path(folder, "original.db")
        make_database(original)
        with closing(sqlite3.connect(original)) as conn:
            rows = set(conn.execute(_QUERY))
        for name, damage in DAMAGE.items():
            damaged, recovered = Path(folder, f"{name}.db"), Path(folder, f"{name} recovered.db")
            damaged.write_bytes(damage(original.read_bytes()))
            _run(program, str(recovered), stdin=_run(program, str(damaged), ".recover"))
            with closing(sqlite3.connect(recovered)) as conn:
                verdict = conn.execute("PRAGMA integrity_check").fetchall()
                found = set(conn.execute(_QUERY))
            print(f"  {name}: {len(found)} of {len(rows)} rows, integrity {verdict[0][0]}")
            enough = 0 < len(found) < len(rows) if name in LOSES_ROWS else found == rows
            if verdict != [("ok",)] or not enough or not found <= rows:
                raise SystemExit(f"FAIL: .recover after damage '{name}' did not give back what it should")


def check_salvage() -> None:
    """The app's own repair of a damaged database has to find the program and read with it (#838). It runs the program with
    another command line than the check above, and reads with Python instead, without saying so, when that fails."""
    from brain.utils import sqlite_open

    read = sqlite_open._read_with_python

    def only_after_the_program(source: Path, out: Path, **kwargs) -> bool:
        if kwargs.get("damaged") is None:  # Python's own reading of the damaged file
            raise SystemExit("FAIL: the repair did not read the damaged database with SQLite's program")
        return read(source, out, **kwargs)

    with tempfile.TemporaryDirectory(prefix="check-salvage-") as folder:
        damaged, work = Path(folder, "notes.db"), Path(folder, "work")
        work.mkdir()
        make_database(damaged)
        damaged.write_bytes(DAMAGE["table page"](damaged.read_bytes()))
        sqlite_open._read_with_python = only_after_the_program
        try:
            out = sqlite_open.salvage_database(damaged, work)
        finally:
            sqlite_open._read_with_python = read
        if out is None:
            raise SystemExit("FAIL: the repair got nothing out of the damaged database")
        with closing(sqlite3.connect(out)) as conn:
            found = len(conn.execute(_QUERY).fetchall())
    print(f"  the app's repair: {found} of {ROWS} rows")
    if not found:
        raise SystemExit("FAIL: the repair gave back no row")


def main() -> None:
    from brain.utils.sqlite_program import bundled_sqlite3

    program = bundled_sqlite3()
    if program is None:
        raise SystemExit(f"FAIL: no sqlite3 program beside {sys.executable}")
    print("  program:", program)
    check_notice(program)
    check(program)
    check_salvage()


if __name__ == "__main__":
    main()
