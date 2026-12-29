"""#550: of the memories of a thought only the short one (`monologue`) is retrieved. One row per read site; in each,
more rows of the other types than the reader's limit (or pool) rank ahead of the `monologue` one."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from brain import grief
from brain.chat.prompt import _build_recall_block, _extract_recall_tokens
from brain.dev_constants import MONOLOGUE_UNRETRIEVED_TYPES
from brain.engines.research import ResearchEngine
from brain.forgetting import graveyard
from brain.grief.prompt import pick_top_grave
from brain.initiate import resonance
from brain.initiate.emit import emit_initiate_candidate, read_candidates
from brain.initiate.new_sources import GateThresholds
from brain.initiate.review import run_initiate_review_tick
from brain.initiate.schemas import SemanticContext
from brain.memory import links, relevance, semantic_recall
from brain.memory.hebbian import HebbianMatrix
from brain.memory.store import FtsPhrases, Memory, MemoryStore
from brain.soul.review import _related_memories
from brain.tools.impls.add_memory import add_memory
from tests.unit.brain.initiate.test_review import _promote_all_reflection_run, _snap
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


def _research(store: MemoryStore, keywords: list[str]) -> list[str]:
    interest = SimpleNamespace(topic="quokka", related_keywords=keywords)
    return ResearchEngine._memory_context(SimpleNamespace(store=store), interest)[1]


_PROMPT_SEEDS = {
    "research_topic": lambda s: _research(s, []),
    "research_keywords": lambda s: _research(s, ["quokka"]),
    "soul_review_related": lambda s: [i for i, _ in _related_memories(s, "quokka", limit=1)],
}


@pytest.mark.parametrize("read", _PROMPT_SEEDS.values(), ids=_PROMPT_SEEDS)
def test_a_prompt_gets_the_monologue_row_behind_the_others(tmp_path: Path, read) -> None:
    store = MemoryStore(tmp_path / "memories.db")
    mono = _fill(_saver(store))
    assert read(store) == [mono]


def test_a_dream_is_shown_no_memory_of_these_types(persona) -> None:  # noqa: F811
    mono = persona.holds("quokka lantern harbour", memory_type="monologue")
    others = [persona.holds("quokka lantern", memory_type=_TYPES[i % len(_TYPES)]) for i in range(6)]
    seed = persona.store.get(persona.holds("quokka lantern"), bump=False)
    dreamer = persona.dreamer()
    assert [m.id for m in dreamer._alike(seed)] == [mono]  # no links yet: by meaning
    assert {m.memory_type for m in links.most_alike(persona.store, persona.hebbian, seed.id)} <= _X  # upkeep sees all
    for other in others:
        persona.hebbian.strengthen(seed.id, other, delta=1.0)
    persona.hebbian.strengthen(seed.id, mono, delta=0.1)
    linked = dreamer._spread_activate(seed, depth=2, decay_per_hop=0.5, limit=1)
    assert [m.id for m, _ in linked] == [mono]


def test_resonance_picks_and_links_no_memory_of_these_types(tmp_path: Path, monkeypatch) -> None:
    store = MemoryStore(tmp_path / "memories.db")
    save = _saver(store)
    old = datetime.now(UTC) - timedelta(days=30)
    mono = save("quokka lantern", "monologue", old)
    fact = save("harbour ferry", "fact", old)
    t1, t2, t3 = (save(f"quokka {t}", t, old) for t in _TYPES)
    hebbian = HebbianMatrix(tmp_path / "hebbian.db")
    # t1 is the most active; mono's three heaviest neighbours are all of these types
    for a, b, weight in [(mono, t1, 1.0), (mono, t2, 1.0), (mono, t3, 1.0), (t1, t2, 1.0), (t1, t3, 1.0),
                         (t1, fact, 0.5), (mono, fact, 0.2)]:  # fmt: skip
        hebbian.strengthen(a, b, delta=weight)
    with resonance.MemoryActivationBaseline(tmp_path / "memory_activation_baseline.db") as baseline:
        for _ in range(12):
            baseline.update(mono, 0.1, alpha=0.08)
    monkeypatch.setattr(resonance, "load_gate_thresholds", lambda _d: GateThresholds(recall_resonance_top_n=1))
    resonance.run_resonance_tick(tmp_path)
    assert [c.semantic_context.linked_memory_ids for c in read_candidates(tmp_path)] == [[mono, fact]]


def test_composing_a_reach_out_quotes_no_memory_of_these_types(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr("brain.initiate.review.reflection_run", _promote_all_reflection_run)
    store = MemoryStore(tmp_path / "memories.db")
    save = _saver(store)
    linked = [save("quokka", _TYPES[i % len(_TYPES)], datetime.now(UTC)) for i in range(5)]
    linked.append(save("harbour ferry", "monologue", datetime.now(UTC)))
    emit_initiate_candidate(
        tmp_path, kind="message", source="dream", source_id="d", emotional_snapshot=_snap(),
        semantic_context=SemanticContext(linked_memory_ids=linked, topic_tags=[]),
    )  # fmt: skip
    provider = MagicMock(complete=MagicMock(side_effect=["s", "t", '{"decision": "hold", "reasoning": "x"}']))
    run_initiate_review_tick(tmp_path, provider=provider, voice_template="x", cap_per_tick=1)
    prompt = provider.complete.call_args_list[0].args[0]
    assert "harbour ferry" in prompt and "quokka" not in prompt


def test_add_memory_links_these_types_but_does_not_name_them(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path / "memories.db")
    hebbian = HebbianMatrix(tmp_path / "hebbian.db")
    save = _saver(store)
    ids = [save("harbour lights", t, datetime.now(UTC)) for t in ("monologue", "monologue_trace")]
    result = add_memory(
        content="harbour lights again tonight", memory_type="event", domain="us", emotions={"love": 9, "joy": 6},
        importance=8, store=store, hebbian=hebbian, persona_dir=tmp_path,
    )  # fmt: skip
    assert result["auto_linked_to"] == ids[:1]
    assert {other for other, _ in hebbian.neighbors(result["id"])} == set(ids)


def test_a_word_only_these_memories_hold_is_listed_as_not_recognised(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path / "memories.db")
    save = _saver(store)
    save("Bob mentioned Zanzibar", "monologue_trace", datetime.now(UTC))
    save("Bob mentioned Lisbon", "monologue", datetime.now(UTC))
    block = _build_recall_block(store, "Tell me about Zanzibar and Lisbon", persona_dir=tmp_path)
    listed = block.split("not recognised (searched; no memory found):")[1].lower()
    assert "zanzibar" in listed and "lisbon" not in listed
    assert _extract_recall_tokens("zanzibar lisbon", store)[0] == "lisbon"  # and ranks as absent for the search


def test_the_walk_past_rejected_rows_leaves_the_types_out_too(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path / "memories.db")
    save = _saver(store)
    mono = _fill(save)
    save("quokka quokka quokka rejected", "event", datetime.now(UTC))  # fills the first page, so the walk runs
    found = store.search_fts_scored(
        "quokka", limit=1, keep=lambda text: "rejected" not in text, keep_budget=_Budget(5.0), exclude_types=_X
    )
    assert [m.id for m, _ in found] == [mono]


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
