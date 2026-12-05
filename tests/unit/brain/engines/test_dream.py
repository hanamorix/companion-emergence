"""Tests for brain.engines.dream — associative dream cycle."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from brain.bridge.chat import ChatMessage, ChatResponse
from brain.bridge.provider import FakeProvider, LLMProvider
from brain.emotion import engine as emotion_engine
from brain.emotion import engine_utils
from brain.emotion.engine import EmotionEngine
from brain.emotion.state import EmotionalState
from brain.engines import dream_seeds
from brain.engines.consolidation import Decision, run_consolidation
from brain.engines.dream import DreamEngine, NoSeedAvailable
from brain.memory.hebbian import HebbianMatrix
from brain.memory.store import Memory, MemoryStore
from tests.unit.brain.emotion._engine_support import half_fade, make_live


class _PrefixedFakeProvider(LLMProvider):
    """Returns a response already starting with 'DREAM:' — exercises the
    engine's no-double-prefix branch.
    """

    def generate(self, prompt: str, *, system: str | None = None) -> str:
        return "DREAM: already prefixed response"

    def name(self) -> str:
        return "fake-prefixed"

    def chat(self, messages: list[ChatMessage], *, tools=None, options=None) -> ChatResponse:  # type: ignore[override]
        return ChatResponse(content=self.generate(messages[-1].content), tool_calls=())


class _UnprefixedFakeProvider(LLMProvider):
    """Returns a response WITHOUT the DREAM prefix — exercises the engine's
    auto-prefix branch explicitly.
    """

    def generate(self, prompt: str, *, system: str | None = None) -> str:
        return "just a raw thought with no prefix"

    def name(self) -> str:
        return "fake-unprefixed"

    def chat(self, messages: list[ChatMessage], *, tools=None, options=None) -> ChatResponse:  # type: ignore[override]
        return ChatResponse(content=self.generate(messages[-1].content), tool_calls=())


@pytest.fixture
def store(tmp_path) -> MemoryStore:
    # On-disk so store.persona_dir == tmp_path: gated "dream" candidates land in
    # tmp_path's pending queue (not the CWD) and can be promoted when a test
    # needs the end-state DB row.
    return MemoryStore(db_path=tmp_path / "memories.db")


@pytest.fixture
def hebbian() -> HebbianMatrix:
    return HebbianMatrix(db_path=":memory:")


@pytest.fixture
def engine(store: MemoryStore, hebbian: HebbianMatrix, tmp_path: Path) -> DreamEngine:
    return DreamEngine(
        store=store,
        hebbian=hebbian,
        provider=FakeProvider(),
        log_path=tmp_path / "dreams.log.jsonl",
        persona_name="Nell",
        persona_system_prompt=(
            "You are Nell. You just woke from a dream about interconnected memories. "
            "Reflect in first person, 2-3 sentences, starting with 'DREAM: '. "
            "Be honest and specific, not abstract."
        ),
    )


def _mem(content: str, importance: float = 5.0, **kw: object) -> Memory:
    defaults: dict[str, object] = {"memory_type": "conversation", "domain": "us"}
    defaults.update(kw)
    m = Memory.create_new(content=content, **defaults)  # type: ignore[arg-type]
    m.importance = importance
    return m


def test_run_cycle_raises_if_no_seed_candidates(engine: DreamEngine) -> None:
    with pytest.raises(NoSeedAvailable):
        engine.run_cycle()


def test_run_cycle_picks_highest_importance_seed_in_window(
    engine: DreamEngine, store: MemoryStore
) -> None:
    low = _mem("low", importance=2.0)
    high = _mem("high", importance=8.0)
    store.create(low)
    store.create(high)

    result = engine.run_cycle()
    assert result.seed.id == high.id


def test_run_cycle_autoselects_production_ingest_memory_shape(
    engine: DreamEngine, store: MemoryStore
) -> None:
    """Dream seeds include extracted chat memories tagged by production ingest."""
    seed = Memory.create_new(
        content="Hana told me a meaningful thing in chat",
        memory_type="fact",
        domain="brain",
        tags=["auto_ingest", "conversation", "fact"],
        importance=9.0,
        metadata={"source_summary": "conversation:sess-prod"},
    )
    store.create(seed)

    result = engine.run_cycle()
    assert result.seed.id == seed.id


def test_run_cycle_explicit_seed_overrides_autoselect(
    engine: DreamEngine, store: MemoryStore
) -> None:
    m1 = _mem("low", importance=2.0)
    m2 = _mem("explicit", importance=1.0)
    store.create(m1)
    store.create(m2)

    result = engine.run_cycle(seed_id=m2.id)
    assert result.seed.id == m2.id


def test_run_cycle_writes_dream_memory_to_store(engine: DreamEngine, store: MemoryStore) -> None:
    seed = _mem("seed content", importance=8.0)
    store.create(seed)

    result = engine.run_cycle()
    assert result.memory is not None
    assert result.memory.memory_type == "dream"

    # The dream is enqueued as a gated candidate; promote it (id preserved) so
    # the store.get() end-state assertion holds.
    run_consolidation(
        store,
        persona_dir=store.persona_dir,
        classifier=lambda _c, _ctx: Decision("new"),
    )
    restored = store.get(result.memory.id)
    assert restored is not None
    assert restored.memory_type == "dream"


def test_run_cycle_dream_content_starts_with_dream_prefix(
    engine: DreamEngine, store: MemoryStore
) -> None:
    seed = _mem("seed", importance=8.0)
    store.create(seed)

    result = engine.run_cycle()
    assert result.memory is not None
    assert result.memory.content.startswith("DREAM:")


def test_run_cycle_metadata_includes_seed_and_activated_ids(
    engine: DreamEngine, store: MemoryStore, hebbian: HebbianMatrix
) -> None:
    seed = _mem("seed", importance=8.0)
    neighbour = _mem("neighbour", importance=4.0)
    store.create(seed)
    store.create(neighbour)
    hebbian.strengthen(seed.id, neighbour.id, delta=0.7)

    result = engine.run_cycle()
    assert result.memory is not None
    md = result.memory.metadata
    assert md["seed_id"] == seed.id
    assert neighbour.id in md["activated"]
    assert md["provider"] == "fake"


def test_run_cycle_strengthens_edges_to_each_activated_neighbour(
    engine: DreamEngine, store: MemoryStore, hebbian: HebbianMatrix
) -> None:
    seed = _mem("seed", importance=8.0)
    n1 = _mem("n1", importance=4.0)
    n2 = _mem("n2", importance=4.0)
    for m in (seed, n1, n2):
        store.create(m)
    hebbian.strengthen(seed.id, n1.id, delta=0.5)
    hebbian.strengthen(seed.id, n2.id, delta=0.5)

    before_n1 = hebbian.weight(seed.id, n1.id)
    before_n2 = hebbian.weight(seed.id, n2.id)

    result = engine.run_cycle()
    assert result.strengthened_edges == 2

    assert hebbian.weight(seed.id, n1.id) > before_n1
    assert hebbian.weight(seed.id, n2.id) > before_n2


def test_run_cycle_dry_run_returns_result_without_writes(
    engine: DreamEngine, store: MemoryStore, hebbian: HebbianMatrix
) -> None:
    seed = _mem("seed", importance=8.0)
    neighbour = _mem("neighbour", importance=4.0)
    store.create(seed)
    store.create(neighbour)
    hebbian.strengthen(seed.id, neighbour.id, delta=0.5)

    count_before = store.count()
    weight_before = hebbian.weight(seed.id, neighbour.id)

    result = engine.run_cycle(dry_run=True)

    assert result.memory is None
    assert result.dream_text is None
    assert result.strengthened_edges == 0
    assert store.count() == count_before
    assert hebbian.weight(seed.id, neighbour.id) == weight_before


def test_run_cycle_dry_run_populates_seed_neighbours_and_prompt(
    engine: DreamEngine, store: MemoryStore
) -> None:
    seed = _mem("seed", importance=8.0)
    store.create(seed)

    result = engine.run_cycle(dry_run=True)
    assert result.seed.id == seed.id
    assert result.prompt != ""
    assert result.system_prompt != ""


def test_run_cycle_respects_lookback_window(engine: DreamEngine, store: MemoryStore) -> None:
    old = _mem("old", importance=9.0)
    old.created_at = datetime.now(UTC) - timedelta(hours=48)
    store.create(old)
    recent = _mem("recent", importance=2.0)
    store.create(recent)

    result = engine.run_cycle()
    assert result.seed.id == recent.id


def test_run_cycle_appends_to_dreams_log(
    engine: DreamEngine, store: MemoryStore, tmp_path: Path
) -> None:
    seed = _mem("seed", importance=8.0)
    store.create(seed)

    engine.run_cycle()

    log_path = tmp_path / "dreams.log.jsonl"
    assert log_path.exists()
    lines = log_path.read_text().strip().splitlines()
    assert len(lines) == 1
    entry = json.loads(lines[0])
    assert entry["seed_id"] == seed.id
    assert entry["provider"] == "fake"
    assert "timestamp" in entry
    assert "dream_id" in entry


def test_run_cycle_dry_run_does_not_log(
    engine: DreamEngine, store: MemoryStore, tmp_path: Path
) -> None:
    seed = _mem("seed", importance=8.0)
    store.create(seed)

    engine.run_cycle(dry_run=True)
    log_path = tmp_path / "dreams.log.jsonl"
    assert not log_path.exists() or log_path.read_text() == ""


def test_run_cycle_prompt_contains_seed_and_neighbours(
    engine: DreamEngine, store: MemoryStore, hebbian: HebbianMatrix
) -> None:
    seed = _mem("the seed thought", importance=8.0)
    neighbour = _mem("the neighbour thought", importance=4.0)
    store.create(seed)
    store.create(neighbour)
    hebbian.strengthen(seed.id, neighbour.id, delta=0.5)

    result = engine.run_cycle(dry_run=True)
    assert "the seed thought" in result.prompt
    assert "the neighbour thought" in result.prompt


def test_run_cycle_system_prompt_mentions_nell_and_dream_prefix(
    engine: DreamEngine, store: MemoryStore
) -> None:
    seed = _mem("seed", importance=8.0)
    store.create(seed)

    result = engine.run_cycle(dry_run=True)
    assert "Nell" in result.system_prompt
    assert "DREAM:" in result.system_prompt


def test_run_cycle_respects_neighbour_limit(
    store: MemoryStore, hebbian: HebbianMatrix, tmp_path: Path
) -> None:
    """neighbour_limit is constructor-level calibration; build a fresh engine
    with the override and assert it propagates into the cycle."""
    capped_engine = DreamEngine(
        store=store,
        hebbian=hebbian,
        provider=FakeProvider(),
        log_path=tmp_path / "dreams.log.jsonl",
        persona_name="Nell",
        persona_system_prompt="You are Nell. Reflect in first person.",
        neighbour_limit=3,
    )
    seed = _mem("seed", importance=8.0)
    store.create(seed)
    for i in range(10):
        n = _mem(f"n{i}")
        store.create(n)
        hebbian.strengthen(seed.id, n.id, delta=0.5)

    result = capped_engine.run_cycle(dry_run=True)
    assert len(result.neighbours) <= 3


def test_run_cycle_explicit_seed_not_found_raises(engine: DreamEngine) -> None:
    """When --seed id doesn't exist in the store, NoSeedAvailable surfaces.

    CLI users can pass stale ids; the error must be a clean engine-level
    exception, not a downstream AttributeError.
    """
    with pytest.raises(NoSeedAvailable, match="not found"):
        engine.run_cycle(seed_id="00000000-0000-0000-0000-000000000000")


def test_run_cycle_auto_prefixes_when_llm_omits_dream_prefix(
    store: MemoryStore, hebbian: HebbianMatrix, tmp_path: Path
) -> None:
    """If the LLM response doesn't start with 'DREAM:', the engine prepends it.

    Explicitly exercises the auto-prefix branch that FakeProvider's always-
    prefixed output skips over.
    """
    engine = DreamEngine(
        store=store,
        hebbian=hebbian,
        provider=_UnprefixedFakeProvider(),
        log_path=tmp_path / "dreams.log.jsonl",
        persona_name="Nell",
        persona_system_prompt="You are Nell. Reflect in first person.",
    )
    seed = _mem("seed", importance=8.0)
    store.create(seed)

    result = engine.run_cycle()
    assert result.memory is not None
    assert result.memory.content == "DREAM: just a raw thought with no prefix"


def test_run_cycle_does_not_double_prefix_when_llm_already_prefixed(
    store: MemoryStore, hebbian: HebbianMatrix, tmp_path: Path
) -> None:
    """LLM response that already starts with 'DREAM:' is NOT double-prefixed."""
    engine = DreamEngine(
        store=store,
        hebbian=hebbian,
        provider=_PrefixedFakeProvider(),
        log_path=tmp_path / "dreams.log.jsonl",
        persona_name="Nell",
        persona_system_prompt="You are Nell. Reflect in first person.",
    )
    seed = _mem("seed", importance=8.0)
    store.create(seed)

    result = engine.run_cycle()
    assert result.memory is not None
    assert result.memory.content == "DREAM: already prefixed response"
    assert not result.memory.content.startswith("DREAM: DREAM:")


def test_run_cycle_no_neighbours_branch_surfaces_in_prompt(
    engine: DreamEngine, store: MemoryStore
) -> None:
    """Seed with zero Hebbian edges uses the 'no neighbours' prompt branch
    and reports strengthened_edges=0 (no edges to reinforce).
    """
    seed = _mem("lonely seed", importance=8.0)
    store.create(seed)

    result = engine.run_cycle(dry_run=True)
    assert len(result.neighbours) == 0
    assert "No other memories resonated" in result.prompt


def test_dream_system_prompt_uses_persona_name(tmp_path: Path) -> None:
    """DreamEngine must render the persona name into its system prompt,
    not hardcode 'Nell'. Multi-persona correctness fix.
    """
    from brain.bridge.provider import FakeProvider
    from brain.engines.dream import DreamEngine
    from brain.memory.hebbian import HebbianMatrix
    from brain.memory.store import Memory, MemoryStore

    captured: dict[str, str | None] = {}

    class CapturingProvider(FakeProvider):
        def generate(self, prompt: str, *, system: str | None = None) -> str:
            captured["system"] = system
            return "DREAM: test"

    store = MemoryStore(tmp_path / "memories.db")
    hm = HebbianMatrix(":memory:")
    try:
        store.create(
            Memory.create_new(
                content="seed",
                memory_type="conversation",
                domain="us",
                emotions={"love": 5.0},
            )
        )
        engine = DreamEngine(
            store=store,
            hebbian=hm,
            provider=CapturingProvider(),
            persona_name="Iris",
            persona_system_prompt="You are Iris. Reflect in first person, 2-3 sentences, starting with 'DREAM: '.",
            lookback_hours=100000,
        )
        try:
            engine.run_cycle()
        except Exception:
            pass  # NoSeedAvailable may raise for incomplete setup; voice check still valid

    finally:
        store.close()
        hm.close()

    assert captured.get("system") is not None
    assert "Iris" in captured["system"]
    assert "Nell" not in captured["system"]


def test_dream_completion_emits_initiate_candidate(tmp_path: Path) -> None:
    """After a dream is logged, an initiate candidate is emitted.

    Phase 4.1 of the initiate physiology: the dream engine fires
    `emit_initiate_candidate` with `source="dream"` immediately after
    the log write. Wrapped in try/except inside the engine so an emit
    failure can't break the dream itself.
    """
    from brain.engines.dream import DreamEngine
    from brain.initiate.emit import read_candidates

    persona_dir = tmp_path / "p"
    persona_dir.mkdir()

    store = MemoryStore(tmp_path / "memories.db")
    hm = HebbianMatrix(db_path=":memory:")
    try:
        seed = _mem("seed for initiate emit", importance=8.0)
        store.create(seed)

        engine = DreamEngine(
            store=store,
            hebbian=hm,
            provider=FakeProvider(),
            log_path=persona_dir / "dreams.log.jsonl",
            persona_dir=persona_dir,
            persona_name="Nell",
            persona_system_prompt=(
                "You are Nell. Reflect in first person, 2-3 sentences, starting with 'DREAM: '."
            ),
        )
        engine.run_cycle()
    finally:
        store.close()
        hm.close()

    candidates = read_candidates(persona_dir)
    assert len(candidates) == 1
    assert candidates[0].source == "dream"
    assert candidates[0].kind == "message"


def test_dream_initiate_candidate_carries_real_emotion_vector(tmp_path: Path, register_feelings) -> None:
    """v0.0.9: dream candidates carry the aggregated dream-memory emotions
    in `emotional_snapshot.vector`, not a zero-filled dict.
    """
    from brain.engines.dream import DreamEngine
    from brain.initiate.emit import read_candidates

    persona_dir = tmp_path / "p"
    persona_dir.mkdir()
    # A feeling her vocabulary holds beyond the framework's own, in the file of both folders this test reads (the store's and the
    # engine's): a process that is not the owner reads it from there.
    register_feelings("longing", persona_dir=tmp_path)
    register_feelings("longing", persona_dir=persona_dir)

    store = MemoryStore(tmp_path / "memories.db")
    hm = HebbianMatrix(db_path=":memory:")
    try:
        # Seed memory with a real emotion so the dream memory inherits it.
        seed = _mem("seed", importance=8.0, emotions={"longing": 6.0})
        store.create(seed)

        engine = DreamEngine(
            store=store,
            hebbian=hm,
            provider=FakeProvider(),
            log_path=persona_dir / "dreams.log.jsonl",
            persona_dir=persona_dir,
            persona_name="Nell",
            persona_system_prompt=(
                "You are Nell. Reflect in first person, 2-3 sentences, starting with 'DREAM: '."
            ),
        )
        engine.run_cycle()
    finally:
        store.close()
        hm.close()

    candidates = read_candidates(persona_dir)
    assert len(candidates) == 1
    snap = candidates[0].emotional_snapshot
    assert snap is not None
    # The dream memory should have aggregated `longing` from the seed, so the
    # candidate's vector must carry it — not an empty/zero dict.
    assert snap.vector.get("longing", 0.0) > 0.0


def test_dream_engine_empty_persona_raises() -> None:
    """DreamEngine must reject empty persona_name / persona_system_prompt
    to force callers to be explicit."""
    import pytest

    from brain.bridge.provider import FakeProvider
    from brain.engines.dream import DreamEngine
    from brain.memory.hebbian import HebbianMatrix
    from brain.memory.store import MemoryStore

    store = MemoryStore(":memory:")
    hm = HebbianMatrix(":memory:")
    try:
        with pytest.raises(ValueError, match="persona_name"):
            DreamEngine(
                store=store,
                hebbian=hm,
                provider=FakeProvider(),
                # persona_name omitted → should raise
            )
    finally:
        store.close()
        hm.close()


def test_select_seed_neutral_mood_matches_importance(
    engine: DreamEngine, store: MemoryStore
) -> None:
    # No emotional signal -> gate skipped -> highest importance wins (unchanged).
    store.create(_mem("low", importance=2.0))
    store.create(_mem("high", importance=8.0))
    seed = engine._select_seed(seed_id=None, lookback_hours=24, eng=None)
    assert seed.content == "high"


def test_select_seed_includes_grief_events_in_pool(
    engine: DreamEngine, store: MemoryStore
) -> None:
    # Grief-toned conversation residue makes the mood read grief; the gated pool
    # then includes the grief_event breadcrumb, which grief_pull lifts to the top.
    store.create(_mem("sad one", importance=1.0, emotions={"grief": 6.0}))
    store.create(_mem("sad two", importance=1.0, emotions={"grief": 6.0}))
    store.create(_mem("sad three", importance=1.0, emotions={"grief": 6.0}))
    bc = _mem(
        "the loss",
        importance=1.0,
        emotions={"memory_grief": 6.0, "grief": 5.0},
        memory_type="grief_event",
        domain="grief",
    )
    store.create(bc)
    seed = engine._select_seed(seed_id=None, lookback_hours=24, eng=None)
    assert seed.id == bc.id


def test_select_seed_explicit_id_unchanged(
    engine: DreamEngine, store: MemoryStore
) -> None:
    m = _mem("x", importance=1.0)
    store.create(m)
    assert engine._select_seed(seed_id=m.id, lookback_hours=24, eng=None).id == m.id


def test_build_prompt_grief_seed_uses_processing_framing(engine: DreamEngine) -> None:
    grief = Memory.create_new(
        content="the morning we stopped talking about it",
        memory_type="grief_event",
        domain="grief",
        emotions={"memory_grief": 8.0},
    )
    _system, user_prompt = engine._build_prompt(grief, [])
    assert "sit with" in user_prompt.lower()
    assert "thread" not in user_prompt.lower()  # not the association framing


def test_build_prompt_normal_seed_uses_association_framing(engine: DreamEngine) -> None:
    mem = Memory.create_new(
        content="a normal recollection",
        memory_type="meta",
        domain="us",
        emotions={},
    )
    _system, user_prompt = engine._build_prompt(mem, [])
    assert "Seed memory" in user_prompt


def test_strengthen_edges_skips_fading_neighbour(engine: DreamEngine) -> None:
    seed = _mem("seed", importance=5.0)
    active_n = _mem("active_n", importance=5.0)
    fading_n = _mem("fading_n", importance=5.0)
    fading_n.state = "fading"
    count = engine._strengthen_edges(seed, [(active_n, 1.0), (fading_n, 1.0)], 0.1)
    assert count == 1
    assert engine.hebbian.weight(seed.id, active_n.id) > 0.0
    assert engine.hebbian.weight(seed.id, fading_n.id) == 0.0


def test_strengthen_edges_skips_all_when_seed_fading(engine: DreamEngine) -> None:
    seed = _mem("seed", importance=5.0)
    seed.state = "fading"
    n1 = _mem("n1", importance=5.0)
    n2 = _mem("n2", importance=5.0)
    count = engine._strengthen_edges(seed, [(n1, 1.0), (n2, 1.0)], 0.1)
    assert count == 0
    assert engine.hebbian.weight(seed.id, n1.id) == 0.0
    assert engine.hebbian.weight(seed.id, n2.id) == 0.0


def test_strengthen_edges_all_active_unchanged(engine: DreamEngine) -> None:
    seed = _mem("seed", importance=5.0)
    n1 = _mem("n1", importance=5.0)
    n2 = _mem("n2", importance=5.0)
    count = engine._strengthen_edges(seed, [(n1, 1.0), (n2, 1.0)], 0.1)
    assert count == 2
    assert engine.hebbian.weight(seed.id, n1.id) > 0.0
    assert engine.hebbian.weight(seed.id, n2.id) > 0.0


# --- emotion rework B1 PR 5: a live persona's dreams read the engine ------------------------------------------------


def _go_live(persona_dir: Path, store: MemoryStore, **seed: float) -> EmotionEngine:
    store.create(Memory.create_new(content="seed", memory_type="conversation", domain="us", emotions=seed or {"joy": 5.0}))
    make_live(persona_dir, datetime.now(UTC))
    return emotion_engine.engine_for(persona_dir)


def _half_faded(monkeypatch: pytest.MonkeyPatch) -> None:
    # Halving the stored value tells a faded read from a stored one: the engine's per-memory read fades through
    # `engine_utils.faded_emotion`.
    monkeypatch.setattr(engine_utils, "faded_emotion", half_fade)


def _live_dream_engine(store: MemoryStore, hebbian: HebbianMatrix, persona_dir: Path) -> DreamEngine:
    return DreamEngine(
        store=store,
        hebbian=hebbian,
        provider=FakeProvider(),
        log_path=persona_dir / "dreams.log.jsonl",
        persona_dir=persona_dir,
        persona_name="Nell",
        persona_system_prompt="You are Nell. Reflect in first person, starting with 'DREAM: '.",
    )


def test_live_cycle_stores_the_mean_of_faded_values(
    store: MemoryStore, hebbian: HebbianMatrix, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _go_live(tmp_path, store, love=6.0)
    _half_faded(monkeypatch)
    seed = _mem("seed", emotions={"love": 8.0})
    neighbour = _mem("neighbour", emotions={"love": 4.0, "awe": 6.0})
    store.create(seed)
    store.create(neighbour)
    hebbian.strengthen(seed.id, neighbour.id, delta=0.7)

    result = _live_dream_engine(store, hebbian, tmp_path).run_cycle(seed_id=seed.id)

    # love: the mean of the faded 4 and 2; awe: only the neighbour carries it, faded to 3.
    assert result.memory is not None
    assert result.memory._stored_emotions == pytest.approx({"love": 3.0, "awe": 3.0})


def test_live_dream_holds_old_rows_within_range(store: MemoryStore, hebbian: HebbianMatrix, tmp_path: Path) -> None:
    _go_live(tmp_path, store)
    seed = _mem("seed", emotions={"love": 18.0, "tenderness": -0.3})
    neighbour = _mem("neighbour", emotions={"love": 14.0, "tenderness": -0.5})
    store.create(seed)
    store.create(neighbour)
    hebbian.strengthen(seed.id, neighbour.id, delta=0.7)

    result = _live_dream_engine(store, hebbian, tmp_path).run_cycle(seed_id=seed.id)

    assert result.memory is not None
    assert all(0.0 <= v <= 10.0 for v in result.memory._stored_emotions.values())
    assert result.memory._stored_emotions["love"] == 10.0
    assert result.memory._stored_emotions["tenderness"] == 0.0 # a negative mean is held to 0 and kept, not dropped


def _mood_rows(store: MemoryStore) -> list[Memory]:
    """Three grief conversation rows from 20 hours ago, a fresh joyful making, and three joyful breadcrumbs.

    The old aggregate reads conversation rows only, so its mood is grief. The engine also counts the making, so its mood
    holds joy too. Neither counts a grief_event, so the breadcrumbs' own joy sets no mood. Returns the breadcrumbs.
    """
    earlier = datetime.now(UTC) - timedelta(hours=20)
    for i in range(3):
        row = _mem(f"sad {i}", importance=1.0, emotions={"grief": 6.0})
        row.created_at = earlier
        store.create(row)
    store.create(Memory.create_new(content="made", memory_type="making", domain="interior", emotions={"joy": 8.0}))
    breadcrumbs = [
        _mem(f"bright loss {i}", importance=9.0, emotions={"joy": 5.0}, memory_type="grief_event", domain="grief")
        for i in range(3)
    ]
    for crumb in breadcrumbs:
        store.create(crumb)
    return breadcrumbs


def test_off_mood_is_empty_like_an_empty_engine_read(
    store: MemoryStore, hebbian: HebbianMatrix, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # B1 PR 7: with the engine not reading, the old aggregate of the conversation rows (grief here) is gone; the mood
    # is empty, the same as the live path's accepted empty read during a rebuild.
    _mood_rows(store)
    seen: list[EmotionalState] = []
    real = dream_seeds.select_seed

    def _spy(candidates, mood, *args, **kwargs):
        seen.append(mood)
        return real(candidates, mood, *args, **kwargs)

    monkeypatch.setattr(dream_seeds, "select_seed", _spy)
    _live_dream_engine(store, hebbian, tmp_path).run_cycle(dry_run=True)
    assert [m.emotions for m in seen] == [{}]


def test_live_mood_comes_from_the_engine_read(store: MemoryStore, hebbian: HebbianMatrix, tmp_path: Path) -> None:
    breadcrumbs = _mood_rows(store)
    make_live(tmp_path, datetime.now(UTC))
    eng = emotion_engine.engine_for(tmp_path)
    eng.note_active(datetime.now(UTC))
    assert set(eng.read()) == {"grief", "joy"}

    seed = _live_dream_engine(store, hebbian, tmp_path).run_cycle(dry_run=True).seed

    # The engine's joy opens the pool to the joy-congruent breadcrumbs, and their importance lifts one to the top.
    assert seed.id in {b.id for b in breadcrumbs}


# ---- #587: only a dream that is dreamed counts as a recall of its memories ----


def _ticks(store: MemoryStore, *ids: str) -> list[tuple[float, bool]]:
    rows = [store.get(i, bump=False) for i in ids]
    return [(r.recall_count, r.last_accessed_at is not None) for r in rows]


def test_a_dry_run_ticks_neither_seed_nor_neighbours(
    engine: DreamEngine, store: MemoryStore, hebbian: HebbianMatrix
) -> None:
    seed = _mem("seed", importance=8.0)
    neighbour = _mem("neighbour", importance=4.0)
    store.create(seed)
    store.create(neighbour)
    hebbian.strengthen(seed.id, neighbour.id, delta=0.5)

    result = engine.run_cycle(seed_id=seed.id, dry_run=True)

    assert [m.id for m, _ in result.neighbours] == [neighbour.id]
    assert _ticks(store, seed.id, neighbour.id) == [(0.0, False), (0.0, False)]


def test_a_denied_slot_ticks_neither_seed_nor_neighbours(
    engine: DreamEngine, store: MemoryStore, hebbian: HebbianMatrix, monkeypatch
) -> None:
    import contextlib

    from brain.bridge import cli_throttle

    @contextlib.contextmanager
    def _denied(**_kw):
        yield False

    monkeypatch.setattr(cli_throttle, "background_slot", _denied)
    seed = _mem("seed", importance=8.0)
    neighbour = _mem("neighbour", importance=4.0)
    store.create(seed)
    store.create(neighbour)
    hebbian.strengthen(seed.id, neighbour.id, delta=0.5)

    result = engine.run_cycle(seed_id=seed.id)

    assert result.dream_text is None
    assert _ticks(store, seed.id, neighbour.id) == [(0.0, False), (0.0, False)]


@pytest.mark.no_base_failure(
    reason="pins that a dreamed dream still ticks its seed and neighbours once (#587 moved the tick after the call); it did on main too"
)
def test_a_dreamed_dream_ticks_its_seed_and_neighbours_once(
    engine: DreamEngine, store: MemoryStore, hebbian: HebbianMatrix
) -> None:
    seed = _mem("seed", importance=8.0)
    neighbour = _mem("neighbour", importance=4.0)
    store.create(seed)
    store.create(neighbour)
    hebbian.strengthen(seed.id, neighbour.id, delta=0.5)

    result = engine.run_cycle(seed_id=seed.id)

    assert result.dream_text is not None
    assert _ticks(store, seed.id, neighbour.id) == [(1.0, True), (1.0, True)]


def test_a_dream_call_that_fails_ticks_nothing(
    engine: DreamEngine, store: MemoryStore, hebbian: HebbianMatrix, monkeypatch
) -> None:
    def _boom(*_a, **_kw):
        raise RuntimeError("simulated dream failure")

    monkeypatch.setattr(engine.provider, "generate", _boom)
    seed = _mem("seed", importance=8.0)
    neighbour = _mem("neighbour", importance=4.0)
    store.create(seed)
    store.create(neighbour)
    hebbian.strengthen(seed.id, neighbour.id, delta=0.5)

    with pytest.raises(RuntimeError, match="simulated dream failure"):
        engine.run_cycle(seed_id=seed.id)
    assert _ticks(store, seed.id, neighbour.id) == [(0.0, False), (0.0, False)]


def test_a_failed_recall_tick_does_not_cost_the_dream(
    engine: DreamEngine, store: MemoryStore, hebbian: HebbianMatrix, monkeypatch
) -> None:
    seed = _mem("seed", importance=8.0)
    neighbour = _mem("neighbour", importance=4.0)
    store.create(seed)
    store.create(neighbour)
    hebbian.strengthen(seed.id, neighbour.id, delta=0.5)
    real_get = store.get

    def _get(memory_id, *, bump=True):
        if bump is True:
            raise RuntimeError("simulated tick failure")
        return real_get(memory_id, bump=bump)

    monkeypatch.setattr(store, "get", _get)
    result = engine.run_cycle(seed_id=seed.id)

    assert result.memory is not None and result.dream_text is not None
    assert engine.log_path.exists()


def test_an_auto_picked_seed_is_ticked_once_like_its_neighbours(
    engine: DreamEngine, store: MemoryStore, hebbian: HebbianMatrix
) -> None:
    """#717: the seed the engine picks for itself was in front of her as much as one asked for by id."""
    seed = _mem("seed", importance=8.0)
    neighbour = _mem("neighbour", importance=4.0)
    store.create(seed)
    store.create(neighbour)
    hebbian.strengthen(seed.id, neighbour.id, delta=0.5)

    result = engine.run_cycle()

    assert result.seed.id == seed.id and result.dream_text is not None
    assert _ticks(store, seed.id, neighbour.id) == [(1.0, True), (1.0, True)]


def test_an_auto_picked_grief_seed_is_ticked_once(engine: DreamEngine, store: MemoryStore) -> None:
    """#717: a grief_event the engine picks as its seed counts like any other seed (owner ruling, 2026-11-27)."""
    for i in range(3):
        store.create(_mem(f"sad {i}", importance=1.0, emotions={"grief": 6.0}))
    loss = _mem(
        "the loss", importance=1.0, emotions={"memory_grief": 6.0, "grief": 5.0}, memory_type="grief_event", domain="grief"
    )
    store.create(loss)

    result = engine.run_cycle()

    assert result.seed.id == loss.id and result.dream_text is not None
    assert _ticks(store, loss.id) == [(1.0, True)]
