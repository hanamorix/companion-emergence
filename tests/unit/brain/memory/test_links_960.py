"""#960: a new memory is linked to the few most like it, and a dream about a memory without links finds some by meaning."""

from __future__ import annotations

import contextlib
import json
import sqlite3
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from brain.bridge import cli_throttle, model_tier
from brain.bridge.provider import FakeProvider
from brain.engines.consolidation import Decision, run_consolidation
from brain.engines.dream import DreamEngine
from brain.engines.heartbeat import HeartbeatEngine
from brain.memory import embedding_matrix, embeddings, links
from brain.memory.hebbian import HebbianMatrix
from brain.memory.pending import ClaimedBatch, PendingQueue
from brain.memory.store import Memory, MemoryStore


class _ByWords(embeddings.FakeEmbeddingProvider):
    """Texts are as alike as the words they share."""

    _axes: dict[str, int] = {}

    def embed(self, text: str) -> np.ndarray:
        vec = np.zeros(self._dim)
        for word in text.split():
            vec[self._axes.setdefault(word, len(self._axes)) % self._dim] += 1.0
        return vec / np.linalg.norm(vec)

    def model_id(self) -> str:
        return model_tier.model_for_tier(model_tier.TIER_EMBEDDING)  # the id the matrix loads vectors by


class _Judge(FakeProvider):
    """Calls every candidate new, and dreams the same words."""

    def generate(self, prompt: str, *, system: str | None = None) -> str:
        return '{"verdict": "new"}'


@dataclass
class _Persona:
    dir: Path
    store: MemoryStore
    hebbian: HebbianMatrix

    def holds(self, content: str, *, importance: float = 1.0, **kw: Any) -> str:
        """A saved memory with its vector, and no links."""
        memory = Memory.create_new(content=content, domain="us", importance=importance, **{"memory_type": "fact", **kw})
        self.store.create(memory)
        self.store.embed_row(memory.id, content)
        return memory.id

    def saves(self, *contents: str, classifier: Any = lambda _c, _x: Decision("new")) -> list[str]:
        """New memories, through the consolidation gate."""
        for content in contents:
            PendingQueue(self.dir).enqueue(Memory.create_new(content=content, memory_type="fact", domain="us"), source="t")
        return run_consolidation(self.store, persona_dir=self.dir, hebbian=self.hebbian, classifier=classifier).committed_ids

    def links(self, memory_id: str) -> dict[str, float]:
        return {other: pytest.approx(weight) for other, weight in self.hebbian.neighbors(memory_id)}

    def dreamer(self, **kw: Any) -> DreamEngine:
        return DreamEngine(
            store=self.store, hebbian=self.hebbian, provider=FakeProvider(), persona_name="Canary",
            persona_system_prompt="You are Canary.", log_path=self.dir / "dreams.log.jsonl", **kw,
        )


@pytest.fixture
def persona(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[_Persona]:
    monkeypatch.setattr(embeddings, "build_embedding_provider", lambda: _ByWords(dim=256))
    monkeypatch.setattr("brain.engines.heartbeat.build_tier_provider", lambda *_a, **_k: _Judge())
    with contextlib.closing(MemoryStore(tmp_path / "memories.db")) as store:
        with contextlib.closing(HebbianMatrix(tmp_path / "hebbian.db")) as hebbian:
            yield _Persona(tmp_path, store, hebbian)


def test_the_heartbeat_links_what_it_saves_and_what_it_dreams_of(persona: _Persona) -> None:
    tea = [persona.holds(f"green tea {rest}") for rest in ("at dawn", "at noon", "at night")]
    sea = persona.holds("waves crash against tall dark rocks", importance=9.0, memory_type="conversation")
    shore = persona.holds("waves crash softly")
    (persona.dir / "hb_config.json").write_text(json.dumps({"dream_every_hours": 0}), encoding="utf-8")
    heartbeat = HeartbeatEngine(
        store=persona.store, hebbian=persona.hebbian, provider=FakeProvider(), state_path=persona.dir / "hb_state.json",
        config_path=persona.dir / "hb_config.json", dream_log_path=persona.dir / "dreams.log.jsonl",
        heartbeat_log_path=persona.dir / "heartbeats.log.jsonl", persona_name="Canary", persona_system_prompt="You are Canary.",
    )
    heartbeat.run_tick()  # the first tick ever only sets up
    PendingQueue(persona.dir).enqueue(Memory.create_new(content="green tea at home", memory_type="fact", domain="us"), source="t")
    heartbeat.run_tick()

    [saved] = [m.id for m in persona.store.list_active() if m.content == "green tea at home"]
    assert persona.links(saved) == dict.fromkeys(tea, 0.5)
    [dream] = [json.loads(line) for line in (persona.dir / "dreams.log.jsonl").read_text(encoding="utf-8").splitlines()]
    assert dream["seed_id"] == sea and dream["neighbour_ids"][0] == shore
    assert persona.links(sea)[shore] == 0.5


def test_a_new_memory_is_linked_to_the_three_most_like_it(persona: _Persona) -> None:
    far = persona.holds("a b x y z")
    near = [persona.holds(c) for c in ("a b c d", "a b c q", "a b c r")]
    [saved] = persona.saves("a b c d e")
    assert persona.links(saved) == dict.fromkeys(near, 0.5) and persona.links(far) == {}
    assert {persona.store.get(m, bump=False).recall_count for m in [far, *near, saved]} == {0}, "looking is not recalling"


def test_a_batch_builds_the_matrix_once_and_a_call_that_fails_does_not_cost_the_links(
    persona: _Persona, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each save makes the kept matrix stale, and building it copies every vector she has."""
    near = persona.holds("a b c d")
    builds: list[int] = []
    monkeypatch.setattr(embedding_matrix, "_stack_hook", lambda: builds.append(1))

    def judge(candidate: Memory, _context: Any) -> Decision:
        if candidate.content == "a b c h":
            raise OSError("the call failed")  # ends the run, after three were saved
        return Decision("new")

    saved = persona.saves("a b c e", "a b c f", "a b c g", "a b c h", classifier=judge)
    assert len(saved) == 3 and all(near in persona.links(new) for new in saved)
    assert len(builds) == 1


def test_a_batch_that_is_all_alike_gives_no_memory_more_than_ten(persona: _Persona) -> None:
    saved = persona.saves(*(f"a b c d e f g h {n}" for n in range(30)))
    assert max(len(persona.links(new)) for new in saved) == 10


def test_a_batch_whose_file_cannot_be_removed_is_linked(persona: _Persona, monkeypatch: pytest.MonkeyPatch) -> None:
    near = persona.holds("a b c d")

    def held(_claim: Any) -> None:
        raise PermissionError("another program has the file open")

    monkeypatch.setattr(ClaimedBatch, "close", held)
    with contextlib.suppress(PermissionError):
        persona.saves("a b c e")
    [saved] = [m.id for m in persona.store.list_active() if m.content == "a b c e"]
    assert persona.links(saved) == {near: 0.5}


def test_a_correction_keeps_its_strong_link(persona: _Persona) -> None:
    old, other = persona.holds("the train leaves at nine"), persona.holds("the train is late")
    [saved] = persona.saves("the train leaves at ten", classifier=lambda _c, _x: Decision("correction", target_id=old))
    assert persona.links(saved) == {old: 5.0, other: 0.5}


def test_no_link_to_a_memory_that_is_fading_or_a_loss_or_from_a_peer_or_has_ten(persona: _Persona) -> None:
    fading, full, free = (persona.holds(c) for c in ("a b c d", "a b c e", "a b q r"))
    persona.store.fade(fading, summary="a b c d")
    persona.holds("a b c f", memory_type="grief_event")
    persona.holds("a b c g", memory_type="kindled_peer")
    for i in range(10):
        persona.hebbian.strengthen(full, f"other{i}", 0.5)
    [saved] = persona.saves("a b c d e")
    assert persona.links(saved) == {free: 0.5}


def test_a_save_that_cannot_be_linked_is_still_saved(persona: _Persona, monkeypatch: pytest.MonkeyPatch) -> None:
    persona.holds("a b c d")

    def broken(*_args: Any) -> None:
        raise OSError("disk")

    with monkeypatch.context() as patch:
        patch.setattr(HebbianMatrix, "ensure_edge", broken)
        saved = persona.saves("a b c e", "a b c f")
    assert len(saved) == 2 and PendingQueue(persona.dir).drain() == []

    def not_ready() -> None:
        raise embeddings.EmbeddingNotReadyError("the model is not built yet")

    monkeypatch.setattr(embeddings, "get_ready_embedding_provider", not_ready)
    [unread] = persona.saves("a b c g")
    assert persona.links(unread) == {}


def test_a_dream_keeps_to_the_links_its_memory_has(persona: _Persona) -> None:
    seed, linked, alike = persona.holds("a b c d"), persona.holds("q r s"), persona.holds("a b c e")
    persona.hebbian.strengthen(seed, linked, 0.5)
    result = persona.dreamer().run_cycle(seed_id=seed)
    assert [m.id for m, _ in result.neighbours] == [linked] and persona.links(alike) == {}


@pytest.mark.parametrize("why", ["a dry run", "no slot", "a grief", "fading", "no vector"])
def test_a_dream_that_makes_no_links(persona: _Persona, monkeypatch: pytest.MonkeyPatch, why: str) -> None:
    alike = persona.holds("a b c e")
    seed = persona.holds("a b c d", memory_type="grief_event" if why == "a grief" else "fact")
    if why == "fading":
        persona.store.fade(seed, summary="a b c d")
    if why == "no vector":
        seed = Memory.create_new(content="a b c d", memory_type="fact", domain="us")
        persona.store.create(seed)
        seed = seed.id
    if why == "no slot":
        monkeypatch.setattr(cli_throttle, "background_slot", lambda **_kw: contextlib.nullcontext(False))
    result = persona.dreamer().run_cycle(seed_id=seed, dry_run=why == "a dry run")
    assert persona.links(seed) == persona.links(alike) == {}
    assert [m.id for m, _ in result.neighbours] == ([alike] if why in ("a dry run", "no slot") else [])


def test_a_dream_that_cannot_look_for_memories_is_still_dreamed(persona: _Persona, monkeypatch: pytest.MonkeyPatch) -> None:
    seed = persona.holds("a b c d")

    def broken(*_args: Any, **_kw: Any) -> None:
        raise ValueError("vectors of two sizes")

    monkeypatch.setattr(links, "most_alike", broken)
    result = persona.dreamer().run_cycle(seed_id=seed)
    assert result.memory is not None and result.neighbours == []


def test_a_dream_that_cannot_be_linked_is_logged_like_any_other(persona: _Persona, monkeypatch: pytest.MonkeyPatch) -> None:
    """Without its line in the dream log the same dream would come back at every heartbeat."""
    seed, alike = persona.holds("a b c d"), persona.holds("a b c e")

    def locked(*_args: Any) -> None:
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(HebbianMatrix, "ensure_edge", locked)
    result = persona.dreamer().run_cycle(seed_id=seed)
    assert result.memory is not None and result.strengthened_edges == 0
    assert alike in (persona.dir / "dreams.log.jsonl").read_text(encoding="utf-8")


def test_a_memory_that_goes_while_she_dreams_is_not_linked(persona: _Persona, monkeypatch: pytest.MonkeyPatch) -> None:
    seed, deleted, faded, kept = (persona.holds(c) for c in ("a b c d", "a b c e", "a b c f", "a b c g"))

    def dreams(*_args: Any, **_kw: Any) -> str:
        assert persona.links(seed) == {}, "a call that fails must leave no links"
        persona.store.hard_delete(deleted)
        persona.store.fade(faded, summary="a b")
        return "DREAM: a b c"

    monkeypatch.setattr(FakeProvider, "generate", dreams)
    result = persona.dreamer().run_cycle(seed_id=seed)
    assert persona.links(seed) == {kept: 0.5} and result.strengthened_edges == 1
