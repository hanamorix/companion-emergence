"""#550: of the memories of a thought only the short one (`monologue`) is retrieved. One row per read site; in each,
more rows of the other types than the reader's limit (or pool) rank ahead of the `monologue` one."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from brain import grief
from brain.dev_constants import MONOLOGUE_UNRETRIEVED_TYPES
from brain.forgetting import graveyard
from brain.grief.prompt import pick_top_grave
from brain.memory import links, relevance, semantic_recall
from brain.memory.store import FtsPhrases, Memory, MemoryStore
from tests.unit.brain.memory.test_links_960 import (
    persona,  # noqa: F401 - a fixture: word-overlap embeddings
)
from tests.unit.brain.memory.test_monologue_last import _no_reranker
from tests.unit.brain.memory.test_name_budget import _Budget

_TYPES = sorted(MONOLOGUE_UNRETRIEVED_TYPES)
_X = MONOLOGUE_UNRETRIEVED_TYPES


def _fill(save, *, flood: int = 60) -> str:
    """The `monologue` memory, oldest and the weaker match, then `flood` newer, better-matching ones of the other types."""
    start = datetime.now(UTC) - timedelta(days=2)
    mono = save("quokka lantern harbour ferry evening", "monologue", start)
    for i in range(flood):
        save("quokka quokka", _TYPES[i % len(_TYPES)], start + timedelta(minutes=i + 1))
    return mono


def _saver(store: MemoryStore, *, embed: bool = False):
    def save(content: str, memory_type: str, created: datetime) -> str:
        memory = Memory.create_new(content=content, memory_type=memory_type, domain="us")
        memory.created_at = created
        store.create(memory)
        if embed:
            store.embed_row(memory.id, content)
        return memory.id

    return save


_GENERAL_READERS = {
    "search_text": lambda s, **kw: s.search_text("quokka", limit=1, bump=False, **kw),
    "search_fts_scored": lambda s, **kw: [m for m, _ in s.search_fts_scored("quokka", limit=1, **kw)],
    "list_active": lambda s, **kw: s.list_active(limit=1, **kw),
}


@pytest.mark.parametrize("read", _GENERAL_READERS.values(), ids=_GENERAL_READERS)
def test_a_general_reader_leaves_types_out_only_when_asked_and_before_its_limit(tmp_path: Path, read) -> None:
    store = MemoryStore(tmp_path / "memories.db")
    mono = _fill(_saver(store))
    assert [m.id for m in read(store, exclude_types=_X)] == [mono]
    assert read(store)[0].memory_type in _X  # a caller that does not ask gets every type


def test_the_walk_past_rejected_rows_leaves_the_types_out_too(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path / "memories.db")
    save = _saver(store)
    mono = _fill(save)
    save("quokka quokka quokka rejected", "event", datetime.now(UTC))  # fills the first page, so the walk runs
    found = store.search_fts_scored(
        "quokka", limit=1, keep=lambda text: "rejected" not in text, keep_budget=_Budget(5.0), exclude_types=_X
    )
    assert [m.id for m, _ in found] == [mono]


def test_most_alike_leaves_types_out_before_it_counts(persona) -> None:  # noqa: F811
    mono = persona.holds("quokka lantern harbour", memory_type="monologue")
    for i in range(6):
        persona.holds("quokka lantern", memory_type=_TYPES[i % len(_TYPES)])
    seed = persona.holds("quokka lantern")
    assert [m.id for m in links.most_alike(persona.store, persona.hebbian, seed, exclude_types=_X)] == [mono]
    assert {m.memory_type for m in links.most_alike(persona.store, persona.hebbian, seed)} <= _X


_RANKED_READERS = {
    "name_search": (True, lambda s: relevance.rank_name_hits(s, None, ["quokka"], limit=1)),
    "ranker_off": (False, lambda s: relevance.rank_memories(s, None, "quokka", limit=1)),
    "ranker_off_phrases": (False, lambda s: relevance.rank_memories(s, None, FtsPhrases(["quokka"]), limit=1)),
}


@pytest.mark.parametrize(("ranked", "read"), _RANKED_READERS.values(), ids=_RANKED_READERS)
def test_the_word_searches_return_the_monologue_row_behind_the_others(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ranked: bool, read
) -> None:
    monkeypatch.setattr(relevance, "RELEVANCE_RANKING_ENABLED", ranked)
    store = MemoryStore(tmp_path / "memories.db")
    mono = _fill(_saver(store))
    assert [m.id for m, _ in read(store)] == [mono]


def test_the_meaning_search_takes_no_candidate_of_these_types(persona, monkeypatch) -> None:  # noqa: F811
    _no_reranker(monkeypatch)
    mono = _fill(_saver(persona.store, embed=True))
    search = semantic_recall.search_paragraphs(persona.store, "quokka", log_calibration=False)
    assert list(search.pool) == [mono]


def _entry(memory_id: str, memory_type: str, day: int) -> dict:
    return {
        "memory_id": memory_id,
        "memory_type": memory_type,
        "forgotten_at_iso": f"2026-01-{day:02d}T00:00:00+00:00",
        "lived_age_hours_at_forgetting": float(day),
        "summary": "quokka lantern",
        "emotion_at_ingest": {"joy": 9.0},
        "salience_inputs_at_drop": {"emotion": 0.9},
    }


_LOST = [_entry("mono", "monologue", 1)] + [_entry(t, t, day) for day, t in enumerate(_TYPES, start=2)]

_LOST_READERS = {
    "graveyard_search": lambda d: graveyard.search(d, "quokka", limit=1)[0],
    "loss_block_pick": lambda d: pick_top_grave(entries=_LOST, lived_age_hours_now=24.0),
}


@pytest.mark.parametrize("read", _LOST_READERS.values(), ids=_LOST_READERS)
def test_lost_memories_of_these_types_are_not_returned(tmp_path: Path, read) -> None:
    (tmp_path / graveyard.GRAVEYARD_FILENAME).write_text("".join(json.dumps(e) + "\n" for e in _LOST), "utf-8")
    assert read(tmp_path)["memory_id"] == "mono"


def _drop(memory_type: str, persona_dir: Path, store: MemoryStore) -> None:
    memory = Memory.create_new(content="quokka", memory_type=memory_type, domain="us", emotions={"joy": 9.0})
    grief.handle_drop(memory=memory, persona_dir=persona_dir, store=store)


def _touch(memory_type: str, persona_dir: Path, store: MemoryStore) -> None:  # an arc's member comes this way too
    grief.handle_recall_touch(
        touched_ids=["m"],
        graveyard_entries=[_entry("m", memory_type, 1)],
        persona_dir=persona_dir,
        store=store,
        lived_age_hours_now=24.0,
    )


@pytest.mark.parametrize("write", [_drop, _touch], ids=["drop", "recall_touch"])
def test_only_the_monologue_memory_gets_a_grief_note(tmp_path: Path, write) -> None:
    store = MemoryStore(tmp_path / "memories.db")
    for memory_type in _TYPES:
        write(memory_type, tmp_path, store)
    assert store.list_by_type("grief_event") == []
    write("monologue", tmp_path, store)
    assert len(store.list_by_type("grief_event")) == 1
