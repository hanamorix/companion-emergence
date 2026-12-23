"""scripts/report_vocabulary_changes.py - what loading would change in a vocabulary file, reported from a copy (#793).

Every file here is generated: a persona folder in a temp KINDLED_HOME holding a vocabulary file with each kind of damage the
loader and the repair still act on.
"""

from __future__ import annotations

import importlib.util
import json
import socket
import sys
import tempfile
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[3] / "scripts" / "report_vocabulary_changes.py"


@pytest.fixture
def mod():
    spec = importlib.util.spec_from_file_location("report_vocabulary_changes_under_test", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _entry(name: str, description: str, days: float) -> dict:
    return {
        "name": name,
        "description": description,
        "category": "persona_extension",
        "decay_half_life_days": days,
        "intensity_clamp": 10.0,
    }


def _damaged_entries() -> list[dict]:
    from brain.health.reconstruct import PLACEHOLDER_DESCRIPTION

    return [
        _entry("Quiet-Zorble", PLACEHOLDER_DESCRIPTION, 3.0),  # first spelling of a twin pair
        _entry("quiet_zorble", "secretdescription of the zorble", 40.0),  # the twin with a real description
        _entry("joy", "secretdescription of a core feeling", 9.0),
        _entry("stubwug", PLACEHOLDER_DESCRIPTION, 1.0),  # the old stub half-life
        {"name": "halfblank", "description": "secretdescription with no half-life"},
    ]


def _persona(tmp_path: Path, monkeypatch, register_feelings) -> Path:
    """A persona folder under a temp KINDLED_HOME, its memories naming one feeling the vocabulary file does not hold."""
    from brain.memory.store import Memory, MemoryStore

    home = tmp_path / "home"
    monkeypatch.setenv("KINDLED_HOME", str(home))
    persona = home / "personas" / "test"
    persona.mkdir(parents=True)

    build = tmp_path / "build"
    build.mkdir()
    register_feelings("orphanfizz", persona_dir=build)  # a memory write discards a name its vocabulary file does not hold
    store = MemoryStore(build / "memories.db")
    try:
        store.create(Memory.create_new(content="a thing", memory_type="event", domain="us", emotions={"orphanfizz": 4.0}))
    finally:
        store.close()
    (persona / "memories.db").write_bytes((build / "memories.db").read_bytes())

    path = persona / "emotion_vocabulary.json"
    path.write_text(json.dumps({"version": 1, "emotions": _damaged_entries()}), encoding="utf-8")
    return path


def _tree(folder: Path) -> dict[str, bytes | None]:
    return {
        p.relative_to(folder).as_posix(): p.read_bytes() if p.is_file() else None for p in sorted(folder.rglob("*"))
    }


def _section(out: str, title: str) -> str:
    return out.split(f"## {title}")[1].split("\n## ")[0]


def test_reports_every_kind_of_change_and_leaves_the_folder_byte_identical(
    mod, tmp_path, monkeypatch, capsys, register_feelings
):
    path = _persona(tmp_path, monkeypatch, register_feelings)
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(scratch))

    def no_network(*args, **kwargs):
        raise AssertionError("the script opened a socket")

    monkeypatch.setattr(socket, "socket", no_network)
    before = _tree(path.parent)

    code = mod.main([str(path), "--live"])

    out = capsys.readouterr().out
    assert code == 0, out
    assert _tree(path.parent) == before
    assert not list(scratch.iterdir()), "the copy was left behind"
    changed = _section(out, "Entries changed")
    assert "stubwug" in changed and "decay_half_life_days: 1.0 -> 14.0" in changed
    assert 'name: "quiet_zorble" -> "Quiet-Zorble"' in changed
    dropped = _section(out, "Entries dropped or merged")
    assert "joy" in dropped and "merged into" in dropped
    assert "orphanfizz" in _section(out, "Entries added")
    half = _section(out, "Engine half-life changes")
    assert "quiet_zorble: 3.0 -> 40.0" in half and "stubwug: 1.0 -> 14.0" in half
    skipped = _section(out, "Entries the loader skips")
    assert "halfblank" in skipped and "category" in skipped
    assert "core feeling" in skipped and "repeats an earlier name" in skipped
    assert "not run here" in _section(out, "Model step")


def test_shapes_only_prints_no_name_description_or_path(mod, tmp_path, monkeypatch, capsys, register_feelings):
    path = _persona(tmp_path, monkeypatch, register_feelings)

    code = mod.main([str(path), "--live", "--shapes-only"])

    captured = capsys.readouterr()
    text = captured.out + captured.err
    assert code == 0, text
    for private in ("zorble", "Zorble", "stubwug", "halfblank", "orphanfizz", "secretdescription", str(tmp_path)):
        assert private not in text, private
    assert "decay_half_life_days: number -> number" in _section(captured.out, "Entries changed")
    assert "Entries added: 1" in captured.out
    assert "2 longer, 0 shorter" in _section(captured.out, "Engine half-life changes")


def test_a_damaged_file_reports_the_restore_from_a_backup(mod, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("KINDLED_HOME", str(tmp_path / "home"))
    folder = tmp_path / "copied"
    folder.mkdir()
    path = folder / "vocabulary-copy.json"  # a copy the owner renamed, outside the home directory: no --live needed
    path.write_text("{ not json", encoding="utf-8")
    good = {"version": 1, "emotions": [_entry("backupblorp", "from the backup", 5.0)]}
    (folder / "vocabulary-copy.json.bak1").write_text(json.dumps(good), encoding="utf-8")
    before = _tree(folder)

    code = mod.main([str(path)])

    out = capsys.readouterr().out
    assert code == 0, out
    assert _tree(folder) == before
    assert "damaged (malformed)" in out and "restored_from_bak1" in out
    assert "backupblorp" in _section(out, "Entries added")
    assert "memories.db: not checked" in out


def test_a_file_under_the_home_directory_needs_live(mod, tmp_path, monkeypatch, capsys, register_feelings):
    path = _persona(tmp_path, monkeypatch, register_feelings)
    before = _tree(path.parent)

    code = mod.main([str(path)])

    captured = capsys.readouterr()
    assert code == 1
    assert "--live" in captured.err and captured.out == ""
    assert _tree(path.parent) == before
