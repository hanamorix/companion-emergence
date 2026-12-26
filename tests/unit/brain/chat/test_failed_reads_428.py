"""#428: when a database read fails, the line that depends on it is left out of her prompt and the failure is logged. Before, she
read that nothing was lost, or that no memory was found of words nobody could look up. The owner chose to leave the lines out."""

from __future__ import annotations

import logging
import sqlite3
from collections.abc import Iterator
from pathlib import Path

import pytest

from brain.chat.prompt import _build_recall_block, build_volatile_context
from brain.engines.daemon_state import DaemonState
from brain.memory.store import Memory, MemoryStore
from brain.soul.store import SoulStore
from brain.utils import log_throttle


@pytest.fixture(autouse=True)
def _nothing_logged_yet(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(log_throttle, "_last", {})


@pytest.fixture
def store(tmp_path: Path) -> Iterator[MemoryStore]:
    store = MemoryStore(tmp_path / "memories.db")
    store.create(Memory.create_new("we talked about a trip to lisbon", "event", "d"))
    yield store
    store.close()


def _prompt(persona: Path, store: MemoryStore) -> str:
    souls = SoulStore(str(persona / "crystallizations.db"))
    try:
        return build_volatile_context(
            persona, voice_md="", daemon_state=DaemonState(), soul_store=souls, store=store, user_input="hello"
        )
    finally:
        souls.close()


def _raise_locked(*_a: object, **_k: object) -> None:
    raise sqlite3.OperationalError("database is locked")


@pytest.mark.parametrize("unreadable", ["brain.grief.prompt._count_fading", "brain.narrative_memory.state.load_or_recover"])
def test_a_failed_read_of_her_losses_says_nothing_instead_of_still(
    tmp_path: Path, store: MemoryStore, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, unreadable: str
) -> None:
    assert "memory · loss: still." in _prompt(tmp_path, store)
    monkeypatch.setattr(unreadable, _raise_locked)
    with caplog.at_level(logging.WARNING):
        assert "memory · loss" not in _prompt(tmp_path, store)
    assert "prompt assembly: loss failed; left out of this turn" in caplog.messages


def test_words_that_could_not_be_looked_up_are_not_called_unknown(
    tmp_path: Path, store: MemoryStore, caplog: pytest.LogCaptureFixture
) -> None:
    asked = "Tell me about Marcus and Lisbon"
    assert "not recognised" in _build_recall_block(store, asked, persona_dir=tmp_path)
    store._conn.execute("DROP TABLE memories_vocab")
    with caplog.at_level(logging.WARNING):
        block = _build_recall_block(store, asked, persona_dir=tmp_path)
    assert "not recognised" not in block
    assert "we talked" in block  # what the search did find is still there
    assert [m for m in caplog.messages if "could not look up" in m]
    assert "no such table" not in caplog.text  # the error's own message can quote private text


@pytest.mark.no_base_failure(reason="an empty store holds no memory of any word, and she still reads so")
def test_an_empty_store_knows_no_word(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path / "memories.db")
    assert "not recognised" in _build_recall_block(store, "Tell me about Marcus", persona_dir=tmp_path)
    store.close()
