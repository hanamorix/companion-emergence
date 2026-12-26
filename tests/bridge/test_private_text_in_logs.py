"""#930, #939: SQLite quotes a memory whose text is not valid UTF-8 in its error; that text must reach no log, `/health`,
tool result or record.

Real damaged rows, read through the real stores. The connection leaves the text out, so nothing that writes the error down has
to know about it.
"""

from __future__ import annotations

import ast
import contextlib
import os
import sqlite3
import subprocess
import sys
import traceback
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

import pytest

from brain.memory.hebbian import HebbianMatrix
from brain.memory.store import MemoryStore
from brain.paths import get_home, get_log_dir, get_persona_dir
from brain.recovery.source_reader import read_source_memories
from brain.tools.dispatch import dispatch
from tests.unit.brain.emotion._engine_support import make_persona, row

ROOT = Path(__file__).resolve().parents[2]
SECRET = "zqsecret"
CLEAN = "Could not decode to UTF-8 (text left out)"
# The named exceptions to `PrivateTextConnection`'s `text_factory`. The salvage, the add-back and the recovery read a damaged
# file and its hourly copy, and keep a text that is not UTF-8 with replacement characters in the bad places (#838 S233). Their
# `decoded_text` raises for no value, so no error of theirs can quote one.
READS_BAD_TEXT_ON_PURPOSE = frozenset({"brain/recovery/engine.py", "brain/recovery/source_reader.py", "brain/utils/sqlite_open.py"})


@pytest.fixture
def persona() -> Path:
    """The persona `nell` with one memory whose text is damaged."""
    path = get_persona_dir("nell")
    make_persona(path, [row(datetime.now(UTC), emotions={"joy": 6.0}, mid="seed")])
    (path / "emotion_vocabulary.json").write_text('{"version": 1, "emotions": []}', encoding="utf-8")
    with contextlib.closing(sqlite3.connect(path / "memories.db")) as conn, conn:
        conn.execute("UPDATE memories SET content = CAST(? AS TEXT) WHERE id = 'seed'", (b"zqsecret 'one'\n\xff zqsecret",))
    return path


def _files_with_the_text() -> list[str]:
    """Every file under the home that holds the text, except the damaged database itself."""
    return [
        p.relative_to(get_home()).as_posix()
        for p in get_home().rglob("*")
        if p.is_file() and not p.name.startswith("memories.db") and SECRET.encode() in p.read_bytes()
    ]


def _get(persona: Path) -> object:
    with contextlib.closing(MemoryStore(persona / "memories.db")) as store:
        return store.get("seed", bump=False)


@pytest.mark.parametrize("read", [_get, read_source_memories], ids=["store", "read-only copy"])
def test_the_error_of_a_damaged_memory_says_what_happened_without_its_text(persona: Path, read: Callable[[Path], object]) -> None:
    with pytest.raises(sqlite3.OperationalError) as caught:
        read(persona)
    assert str(caught.value) == CLEAN
    assert caught.value.__context__ is None, "Python's own decode error holds the text"
    assert SECRET not in "".join(traceback.TracebackException.from_exception(caught.value, capture_locals=True).format())


def test_a_failed_engine_start_names_what_failed_and_where_but_not_the_memory(persona: Path) -> None:
    """The issue's case: the first rebuild meets the damaged memory; the runtime log and the crash log both get the failure."""
    done = subprocess.run(
        [sys.executable, "-c", "import sys; from brain.cli import main; sys.exit(main())", "supervisor", "rebuild", "--persona", "nell"],
        cwd=ROOT, env={**os.environ, "PYTHONIOENCODING": "utf-8"}, capture_output=True, text=True, encoding="utf-8", timeout=120,
    )
    assert done.returncode == 1, done.stderr
    logs = [(get_log_dir() / name).read_text(encoding="utf-8") for name in ("runtime-nell.log", "cli-crash.log")]
    for text in (*logs, done.stderr):
        assert CLEAN in text, text
        assert "sqlite_open.DamagedTextError" in text and "Traceback (most recent call last)" in text
        assert "engine_rebuild.py" in text
    assert _files_with_the_text() == []
    assert SECRET not in done.stderr + done.stdout


def test_a_tool_result_leaves_the_text_out(persona: Path) -> None:
    """What the companion reads, and what the tool audit log keeps."""
    with contextlib.closing(MemoryStore(persona / "memories.db")) as store, contextlib.closing(HebbianMatrix(":memory:")) as hebbian:
        try:
            shown = str(dispatch("read_full_memory", {"memory_id": "seed"}, store=store, hebbian=hebbian, persona_dir=persona))
        except Exception as exc:  # noqa: BLE001 - the caller writes the error down as it is
            shown = str(exc)
    assert CLEAN in shown and SECRET not in shown


def test_every_connection_the_brain_opens_leaves_damaged_text_out() -> None:
    missing = []
    for path in sorted((ROOT / "brain").rglob("*.py")):
        source = path.read_text(encoding="utf-8")
        if "sqlite3" not in source:
            continue
        name = path.relative_to(ROOT).as_posix()  # once per file: per node it was most of the test's time
        for node in ast.walk(ast.parse(source)):
            where = f"{name}:{getattr(node, 'lineno', 0)}"
            if isinstance(node, ast.ImportFrom) and node.module == "sqlite3" and any(a.name in ("connect", "*") for a in node.names):
                missing.append(where)
            if isinstance(node, ast.Import) and any(a.name == "sqlite3" and a.asname for a in node.names):
                missing.append(where)
            if isinstance(node, ast.Call) and ast.unparse(node.func) == "sqlite3.Connection":
                missing.append(where)
            if isinstance(node, ast.Call) and ast.unparse(node.func).endswith("sqlite3.connect"):
                if not any(k.arg == "factory" and ast.unparse(k.value) == "PrivateTextConnection" for k in node.keywords):
                    missing.append(where)
            if isinstance(node, ast.Assign) and any(isinstance(t, ast.Attribute) and t.attr == "text_factory" for t in node.targets):
                value = ast.unparse(node.value)
                own = value == "_decode_text" and name == "brain/utils/sqlite_open.py"  # PrivateTextConnection itself
                if not own and not (value == "decoded_text" and name in READS_BAD_TEXT_ON_PURPOSE):
                    missing.append(where)
    assert missing == [], "pass factory=PrivateTextConnection (brain/utils/sqlite_open.py) and set no other text_factory"


@pytest.mark.no_base_failure(reason="holds that ordinary text still reads as it did")
def test_ordinary_text_reads_as_it_did(tmp_path: Path) -> None:
    from brain.utils.sqlite_open import default_profile, open_store_connection

    values = ["", "plain", "naïve 🌷 日本", "a\x00b", "line\r\nbreak"]
    with contextlib.closing(open_store_connection(tmp_path / "x.db", caller="t", integrity_check=False, profile=default_profile())) as conn:
        conn.execute("CREATE TABLE t (v)")
        conn.executemany("INSERT INTO t VALUES (?)", [(v,) for v in [*values, b"\xff", 1, 1.5, None]])
        assert [r[0] for r in conn.execute("SELECT v FROM t ORDER BY rowid")] == [*values, b"\xff", 1, 1.5, None]
