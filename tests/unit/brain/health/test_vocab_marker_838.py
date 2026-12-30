"""#838 step 38: whatever puts a vocabulary file back, or memories with their own feeling names, makes the memory heal run again.

The persona is synthetic (Bob).
"""

from __future__ import annotations

import json
from contextlib import closing
from pathlib import Path

import pytest

from brain.emotion import vocab_heal_marker, vocabulary
from brain.emotion.persona_loader import load_persona_vocabulary
from brain.emotion.vocabulary_file import vocabulary_path
from brain.health import question_notice, unreadable
from brain.memory.hebbian import HebbianMatrix
from brain.memory.store import Memory, MemoryStore
from brain.recovery.engine import run_recovery
from tests.unit.brain.health.test_replace_offer_838 import _answer
from tests.unit.brain.health.test_unreadable_838 import Locked

NEWER = "homesick_for_bob"


@pytest.fixture(autouse=True)
def _fresh_vocabulary_copy():
    vocabulary.clear_file_copy()
    yield
    vocabulary.clear_file_copy()


@pytest.fixture
def persona(tmp_path, monkeypatch) -> Path:
    monkeypatch.setenv("KINDLED_HOME", str(tmp_path))
    folder = tmp_path / "personas" / "bob"
    folder.mkdir(parents=True)
    return folder


def _entries(*names: str) -> str:
    shape = {"description": "d", "category": "persona_extension", "decay_half_life_days": 2.0, "intensity_clamp": 10.0}
    return json.dumps({"version": 1, "emotions": [{"name": n, **shape} for n in names]})


def _remember(folder: Path) -> None:
    """One memory in ``folder`` whose feeling only its own row names (as a restore keeps it)."""
    folder.mkdir(parents=True, exist_ok=True)
    with closing(MemoryStore(folder / "memories.db")) as store:
        store.create(Memory.create_new(content="Bob", memory_type="event", domain="d", emotions={NEWER: 4.0}), check_names=False)
    with closing(HebbianMatrix(folder / "hebbian.db")):
        pass


def _healed(path: Path) -> None:
    """The memory heal has run for this file (as at any earlier start)."""
    if not path.exists():
        path.write_text(_entries("older_one"), encoding="utf-8")
    (path.parent / "cadence").mkdir(exist_ok=True)
    vocab_heal_marker.mark_healed(path, 0)
    assert vocab_heal_marker.is_healed(path)


def _replaced_by_its_backup(persona: Path, monkeypatch) -> None:
    _remember(persona)
    path = vocabulary_path(persona)
    path.write_text(_entries("older_one", NEWER), encoding="utf-8")
    path.with_name(path.name + ".bak1").write_text(_entries("older_one"), encoding="utf-8")
    _healed(path)
    locked = Locked(monkeypatch)
    locked.lock(path)
    question_notice.note(path)
    unreadable.run_unreadable_pass(persona)
    _answer(persona, "yes", path.name)
    unreadable.answer_requests(persona)
    assert NEWER not in path.read_text(encoding="utf-8")  # the backup is in place


def _added_back(persona: Path, monkeypatch) -> None:
    name = "damaged_files/20261223T000000.000000Z"
    with closing(MemoryStore(persona / "memories.db")), closing(HebbianMatrix(persona / "hebbian.db")):
        pass
    _remember(persona / name)
    _healed(vocabulary_path(persona))
    question_notice.offer(persona, "add_back", name, "why")
    _answer(persona, "yes", name, question="add_back")
    unreadable.answer_requests(persona)


def _recovered(persona: Path, monkeypatch) -> None:
    with closing(MemoryStore(persona / "memories.db")), closing(HebbianMatrix(persona / "hebbian.db")):
        pass
    source = persona.parent / "source"
    _remember(source)
    _healed(vocabulary_path(persona))
    run_recovery(persona, source_dir=source)


@pytest.mark.parametrize("how", [_replaced_by_its_backup, _added_back, _recovered])
def test_the_next_load_adds_back_the_names_the_memories_use(persona, monkeypatch, how):
    how(persona, monkeypatch)

    with closing(MemoryStore(persona / "memories.db")) as store:
        load_persona_vocabulary(vocabulary_path(persona), store=store, persona_dir=persona)

    assert NEWER in vocabulary_path(persona).read_text(encoding="utf-8")
