"""Task 9 wire-backs: after make_note_and_wire writes a note, the note becomes a
note-state initiate memory (so she mentions it next chat), carries an emotion
delta, and surfaces in the inner-life feed.

persona_dir and the notes folder are DISJOINT siblings — production resolves the
folder under <Documents>, OUTSIDE the deny-listed persona substrate.
"""

import json
from datetime import UTC, datetime

import pytest

from brain.memory.store import MemoryStore
from brain.notes.runner import make_note_and_wire
from brain.pronouns import PRESETS, to_dict


class _Cfg:
    notes_enabled = True
    user_name = "Hana"

    def __init__(self, folder):
        self.notes_folder = folder


class _Provider:
    def complete(self, prompt):
        return json.dumps({"subject": "the sea", "body": "I dreamt of the sea."})


@pytest.mark.parametrize(("key", "expected"), [("she/her", "She hasn't seen it yet."), ("he/him", "He hasn't seen it yet.")])
def test_note_memory_uses_the_pronouns_that_are_set(tmp_path, monkeypatch, key, expected):
    monkeypatch.setattr(_Cfg, "user_pronouns", to_dict(PRESETS[key]), raising=False)
    persona_dir, _folder = _run(tmp_path, monkeypatch)
    store = MemoryStore(persona_dir / "memories.db")
    try:
        (mem,) = store.list_by_type("initiate_outbound", active_only=False, limit=10)
    finally:
        store.close()
    assert mem.content.endswith(expected)


def _run(tmp_path, monkeypatch):
    persona_dir = tmp_path / "persona"
    persona_dir.mkdir()
    folder = tmp_path / "Notes"
    folder.mkdir()
    # autouse _reset_cli_throttle leaves the slot idle/available — compose runs
    # inside the held slot without monkeypatching (defer #57 restructure).
    make_note_and_wire(persona_dir=persona_dir, config=_Cfg(str(folder)), provider=_Provider(),
                       now=datetime(2026, 6, 15, tzinfo=UTC))
    return persona_dir, folder


def test_note_writes_initiate_memory_naming_folder(tmp_path, monkeypatch):
    persona_dir, folder = _run(tmp_path, monkeypatch)
    store = MemoryStore(persona_dir / "memories.db")
    try:
        mems = store.list_by_type("initiate_outbound", active_only=False, limit=10)
    finally:
        store.close()
    # a note-state memory naming the folder, so she can mention it next chat
    note_mems = [m for m in mems if "note" in (m.tags or [])]
    assert len(note_mems) == 1
    assert "Notes" in note_mems[0].content


def test_note_memory_carries_emotion_delta(tmp_path, monkeypatch):
    persona_dir, folder = _run(tmp_path, monkeypatch)
    store = MemoryStore(persona_dir / "memories.db")
    try:
        mems = store.list_by_type("initiate_outbound", active_only=False, limit=10)
    finally:
        store.close()
    note_mems = [m for m in mems if "note" in (m.tags or [])]
    assert note_mems
    # tenderness delta seeded onto the memory (the write checks it against her vocabulary).
    assert isinstance(note_mems[0]._stored_emotions, dict)
