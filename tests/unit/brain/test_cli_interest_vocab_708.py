"""#708, superseded by #838 S99 and B6: `nell interest list` is not a dry run, so a corrupt vocabulary file it reads is repaired
like any other read of it (`vocabulary_file.repair`).

#708 had it leave the file alone, because with no usable backup the repair resets it to `emotions: []` with no rebuild from
memories (the command has no store). The owner's rule (S99: "A function that reads a file and finds it damaged. That is: ALL OF THEM!
Dry-runs are the only exception") and B6 (a non-owner's damage goes to `vocabulary_file.repair`) decided otherwise. Through the real
CLI entry point with a temp KINDLED_HOME; no mocked state files.
"""
from __future__ import annotations

import json
from pathlib import Path

from brain.cli import main


def _persona(home: Path, name: str = "testpersona") -> Path:
    from brain.memory.hebbian import HebbianMatrix
    from brain.memory.store import MemoryStore

    persona_dir = home / "personas" / name
    persona_dir.mkdir(parents=True)
    MemoryStore(db_path=persona_dir / "memories.db").close()
    HebbianMatrix(db_path=persona_dir / "hebbian.db").close()
    (persona_dir / "interests.json").write_text('{"version": 1, "interests": []}', encoding="utf-8")
    return persona_dir


def test_interest_list_repairs_a_corrupt_vocabulary_file(monkeypatch, tmp_path: Path, capsys):
    monkeypatch.setenv("KINDLED_HOME", str(tmp_path))
    monkeypatch.setenv("NELLBRAIN_HOME", str(tmp_path))
    persona_dir = _persona(tmp_path)
    (persona_dir / "emotion_vocabulary.json").write_text('{"version": 1, "emotions": [{"name": "fernweh"', encoding="utf-8")
    assert main(["interest", "list", "--persona", "testpersona"]) == 0
    assert "testpersona" in capsys.readouterr().out
    assert json.loads((persona_dir / "emotion_vocabulary.json").read_text(encoding="utf-8"))["emotions"] == []  # reset: no backup to restore
