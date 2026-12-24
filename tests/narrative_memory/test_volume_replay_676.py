"""#676 C18: the read-only volume replay, on a persona whose figures can be worked out by hand."""

from __future__ import annotations

import importlib.util
import json
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "arcs_volume_replay.py"


def _load():
    spec = importlib.util.spec_from_file_location("arcs_volume_replay", _SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _files(folder: Path) -> dict[str, tuple[bytes, int]]:
    return {str(p.relative_to(folder)): (p.read_bytes(), p.stat().st_mtime_ns) for p in folder.rglob("*") if p.is_file()}


def test_known_rows_give_the_figures_worked_out_by_hand_and_the_persona_is_untouched(tmp_path: Path) -> None:
    script = _load()
    persona = tmp_path / "persona"
    script.write_known_persona(persona)
    with sqlite3.connect(persona / "memories.db") as db:
        assert db.execute("SELECT COUNT(*) FROM memories").fetchone() == (5,)
    db.close()
    before = _files(persona)

    out = script.report(persona)

    assert out == script.KNOWN_FIGURES
    assert _files(persona) == before, "the replay reads the persona and writes only to its copy"
    printed = json.dumps(out)
    for private in ("harbour", "stair", "dream one", "stillness", "a vow", "a lost one", "love"):
        assert private not in printed


def test_a_row_the_running_app_has_not_checkpointed_is_copied(tmp_path: Path) -> None:
    script = _load()
    persona = tmp_path / "persona"
    script.write_known_persona(persona)
    app = sqlite3.connect(persona / "memories.db")
    try:
        app.execute("PRAGMA wal_autocheckpoint = 0")
        app.execute("UPDATE memories SET content = 'only in the wal' WHERE content = 'plain'")
        app.commit()
        script.copy_persona(persona, tmp_path / "copy")
    finally:
        app.close()
    copy = sqlite3.connect(tmp_path / "copy" / "memories.db")
    found = copy.execute("SELECT COUNT(*) FROM memories WHERE content = 'only in the wal'").fetchone()
    copy.close()
    assert found == (1,)


def test_a_folder_with_no_memory_store_is_refused_and_gets_none(tmp_path: Path) -> None:
    script = _load()
    persona = tmp_path / "persona"
    script.write_known_persona(persona)
    (persona / "memories.db").unlink()
    before = _files(persona)
    with pytest.raises(sqlite3.OperationalError):
        script.copy_persona(persona, tmp_path / "copy")
    assert _files(persona) == before


def test_a_damaged_log_line_is_not_printed(tmp_path: Path) -> None:
    """The brain's log reader warns with the start of a damaged line, which is her private text. A child process,
    because the script switches logging off for good."""
    script = _load()
    persona = tmp_path / "persona"
    script.write_known_persona(persona)
    with (persona / "dreams.log.jsonl").open("a", encoding="utf-8") as f:
        f.write('{"harbour lights\n')
    run = subprocess.run(
        [sys.executable, str(_SCRIPT), "--persona-dir", str(persona)], capture_output=True, encoding="utf-8", check=True
    )
    assert json.loads(run.stdout) == script.KNOWN_FIGURES
    assert "harbour" not in run.stderr
