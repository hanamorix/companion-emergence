"""#676 C18: the read-only volume replay, on a persona whose figures can be worked out by hand."""

from __future__ import annotations

import gzip
import importlib.util
import json
import shutil
import sqlite3
import subprocess
import sys
from datetime import UTC, datetime, timedelta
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


def test_moments_in_a_year_archive_count_too(tmp_path: Path) -> None:
    script = _load()
    persona = tmp_path / "persona"
    script.write_known_persona(persona)
    log = persona / "soul_audit.jsonl"
    assert log.stat().st_size
    (persona / "soul_audit.2025.jsonl.gz").write_bytes(gzip.compress(log.read_bytes()))
    log.write_bytes(b"")
    assert script.report(persona) == script.KNOWN_FIGURES


@pytest.mark.parametrize("linked", [False, True])
def test_rows_still_in_the_wal_are_copied_and_the_persona_is_untouched(
    tmp_path: Path, linked: bool, request: pytest.FixtureRequest
) -> None:
    """A persona with rows not checkpointed and no `-shm` (a restored backup): opening it in place would create one."""
    script = _load()
    live, persona = tmp_path / "live", tmp_path / "persona"
    script.write_known_persona(live)
    app = sqlite3.connect(live / "memories.db")
    try:
        app.execute("PRAGMA journal_mode = WAL")
        app.execute("PRAGMA wal_autocheckpoint = 0")
        app.execute("UPDATE memories SET content = 'only in the wal' WHERE content = 'plain'")
        app.commit()
        shutil.copytree(live, persona, ignore=shutil.ignore_patterns("*-shm"))
    finally:
        app.close()
    if linked:
        request.getfixturevalue("requires_symlinks")  # the -wal lies beside the real file, not beside the link
        store = tmp_path / "elsewhere"
        store.mkdir()
        for name in ("memories.db", "memories.db-wal"):
            (persona / name).rename(store / name)
        (persona / "memories.db").symlink_to(store / "memories.db")
    before = _files(tmp_path)
    script.copy_persona(persona, tmp_path / "copy")
    assert {k: v for k, v in _files(tmp_path).items() if not k.startswith("copy")} == before
    copy = sqlite3.connect(tmp_path / "copy" / "memories.db")
    found = copy.execute("SELECT COUNT(*) FROM memories WHERE content = 'only in the wal'").fetchone()
    copy.close()
    assert found == (1,)


def test_a_store_written_to_while_it_is_copied_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    script = _load()
    persona = tmp_path / "persona"
    script.write_known_persona(persona)
    real = shutil.copyfile

    def copyfile(source: Path, dest: Path, **kwargs: object) -> None:
        real(source, dest, **kwargs)
        if Path(source).name == "memories.db":
            source.write_bytes(source.read_bytes() + b"\0" * 4096)

    monkeypatch.setattr(script.shutil, "copyfile", copyfile)
    with pytest.raises(SystemExit, match="while it was copied"):
        script.copy_persona(persona, tmp_path / "copy")


def test_a_memory_forgotten_after_its_arc_closed_was_not_lost_to_it(tmp_path: Path) -> None:
    """The graveyard the replay reads is today's; the arc closes at 96 h with everything it opened with."""
    script = _load()
    persona = tmp_path / "persona"
    script.write_known_persona(persona)
    dreams = persona / "dreams.log.jsonl"
    dreams.write_text(dreams.read_text(encoding="utf-8").splitlines()[0] + "\n", encoding="utf-8")  # nothing extends it
    grave = persona / "forgotten_memories.jsonl"
    row = json.loads(grave.read_text(encoding="utf-8"))
    figures = {}
    for hours in (15, 200):
        at = (datetime(2026, 9, 1, tzinfo=UTC) + timedelta(hours=hours)).isoformat()
        grave.write_text(json.dumps({**row, "forgotten_at_iso": at}) + "\n", encoding="utf-8")
        figures[hours] = script.report(persona)["closes_that_write_grief"]
    assert figures == {15: 1, 200: 0}


def test_a_folder_with_no_memory_store_is_refused_and_gets_none(tmp_path: Path) -> None:
    script = _load()
    persona = tmp_path / "persona"
    script.write_known_persona(persona)
    (persona / "memories.db").unlink()
    before = _files(persona)
    with pytest.raises(FileNotFoundError):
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
