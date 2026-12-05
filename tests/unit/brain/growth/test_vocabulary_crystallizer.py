"""Tests for brain.growth.crystallizers.vocabulary."""

from __future__ import annotations

from brain.growth.crystallizers.vocabulary import crystallize_vocabulary
from brain.memory.store import Memory, MemoryStore


def _mem(content: str, emotions: dict[str, float], *, domain: str = "us") -> Memory:
    return Memory.create_new(
        content=content,
        memory_type="conversation",
        domain=domain,
        emotions=emotions,
        tags=[],
        importance=8.0,
    )


def test_crystallizer_returns_empty_when_there_is_not_enough_evidence() -> None:
    store = MemoryStore(":memory:")
    try:
        store.create(_mem("one tender complicated moment", {"love": 8, "grief": 7}))

        result = crystallize_vocabulary(store, current_vocabulary_names=set(), eng=None)

        assert result == []
    finally:
        store.close()


def test_crystallizer_proposes_recurring_unnamed_emotional_configuration() -> None:
    store = MemoryStore(":memory:")
    try:
        first = _mem("love and grief braided through the promise", {"love": 9, "grief": 8})
        second = _mem("another love-grief evening", {"love": 8, "grief": 7})
        third = _mem("grief softened by love", {"grief": 9, "love": 7})
        store.create(first)
        store.create(second)
        store.create(third)
        store.create(_mem("plain joy", {"joy": 9}))

        result = crystallize_vocabulary(store, current_vocabulary_names={"love", "grief", "joy"}, eng=None)

        assert len(result) == 1
        proposal = result[0]
        assert proposal.name == "grief_love_blend"  # #174: canonical sorted spelling
        assert "love" in proposal.description
        assert "grief" in proposal.description
        assert proposal.evidence_memory_ids == (first.id, second.id, third.id)
        assert proposal.score >= 0.7
        assert proposal.relational_context == "recurring emotional configuration in us memories"

    finally:
        store.close()


def test_crystallizer_skips_configuration_when_name_already_exists() -> None:
    store = MemoryStore(":memory:")
    try:
        store.create(_mem("love and grief braided through the promise", {"love": 9, "grief": 8}))
        store.create(_mem("another love-grief evening", {"love": 8, "grief": 7}))
        store.create(_mem("grief softened by love", {"grief": 9, "love": 7}))

        result = crystallize_vocabulary(
            store,
            current_vocabulary_names={"love", "grief", "love_grief_blend"},
            eng=None,
        )

        assert result == []
    finally:
        store.close()


def test_crystallizer_treats_reversed_blend_name_as_existing() -> None:
    """#174: grief_love_blend and love_grief_blend are the same configuration."""
    store = MemoryStore(":memory:")
    try:
        store.create(_mem("love and grief braided", {"love": 9, "grief": 8}))
        store.create(_mem("another love-grief evening", {"love": 8, "grief": 7}))
        store.create(_mem("grief softened by love", {"love": 9, "grief": 7}))

        result = crystallize_vocabulary(
            store, current_vocabulary_names={"love", "grief", "grief_love_blend"}, eng=None
        )

        assert result == []
    finally:
        store.close()


def test_crystallizer_mints_blend_name_in_canonical_sorted_order() -> None:
    """#174: never mint love_grief_blend — the canonical spelling sorts its parts."""
    store = MemoryStore(":memory:")
    try:
        store.create(_mem("love and grief braided", {"love": 9, "grief": 8}))
        store.create(_mem("another love-grief evening", {"love": 8, "grief": 7}))
        store.create(_mem("grief softened by love", {"love": 9, "grief": 7}))

        result = crystallize_vocabulary(store, current_vocabulary_names={"love", "grief"}, eng=None)

        assert [p.name for p in result] == ["grief_love_blend"]
    finally:
        store.close()


def _three_blend_memories(store: MemoryStore, first: str, second: str) -> None:
    for content in ("one", "two", "three"):
        store.create(_mem(content, {first: 9, second: 8}), check_names=False)


def test_a_blends_half_life_is_the_mean_of_its_parents() -> None:
    """#784 A4 item 3: a blend fades at the mean of its parents' half-lives, not a fixed 45 days."""
    from brain.emotion import vocabulary
    from brain.emotion.vocabulary import Emotion

    vocabulary.register(Emotion("ache four", "fades in four days", "persona_extension", 4.0))
    vocabulary.register(Emotion("ache ten", "fades in ten days", "persona_extension", 10.0))
    store = MemoryStore(":memory:")
    try:
        _three_blend_memories(store, "ache four", "ache ten")
        result = crystallize_vocabulary(store, current_vocabulary_names={"ache four", "ache ten"}, eng=None)
        assert [p.decay_half_life_days for p in result] == [7.0]
    finally:
        store.close()
        vocabulary._unregister("ache four")
        vocabulary._unregister("ache ten")


def test_a_parent_with_a_null_entry_counts_the_half_life_the_engine_decays_it_by() -> None:
    """#784 A4 item 3: a null half-life in her vocabulary goes on to the table, then the default, as the engine's order does."""
    from brain import dev_constants
    from brain.emotion import vocabulary
    from brain.emotion.vocabulary import Emotion

    vocabulary.register(Emotion("drift null", "never fades by her entry", "persona_extension", None))
    vocabulary.register(Emotion("ache ten", "fades in ten days", "persona_extension", 10.0))
    store = MemoryStore(":memory:")
    try:
        _three_blend_memories(store, "drift null", "ache ten")
        result = crystallize_vocabulary(store, current_vocabulary_names={"drift null", "ache ten"}, eng=None)
        assert [p.decay_half_life_days for p in result] == [(dev_constants.EMOTION_DEFAULT_HALF_LIFE_DAYS + 10.0) / 2]
    finally:
        store.close()
        vocabulary._unregister("drift null")
        vocabulary._unregister("ache ten")


def test_the_half_life_without_an_engine_matches_the_engines(tmp_path) -> None:
    """#784 A4 item 3: the no-engine order is the engine's own, so both give a blend the same half-life."""
    import json

    from brain.emotion import vocabulary
    from brain.emotion.engine import EmotionEngine
    from brain.emotion.persona_loader import load_persona_vocabulary

    entries = [
        {"name": "ache four", "description": "d", "category": "persona_extension", "decay_half_life_days": 4.0, "intensity_clamp": 10.0},
        {"name": "drift null", "description": "d", "category": "persona_extension", "decay_half_life_days": None, "intensity_clamp": 10.0},
    ]
    (tmp_path / "emotion_vocabulary.json").write_text(json.dumps({"version": 1, "emotions": entries}), encoding="utf-8")
    load_persona_vocabulary(tmp_path / "emotion_vocabulary.json")
    store = MemoryStore(":memory:")
    try:
        _three_blend_memories(store, "ache four", "drift null")
        names = {"ache four", "drift null"}
        engine = EmotionEngine(tmp_path)
        expected = (engine.half_life("ache four") + engine.half_life("drift null")) / 2
        assert [p.decay_half_life_days for p in crystallize_vocabulary(store, current_vocabulary_names=names, eng=None)] == [expected]
        assert [p.decay_half_life_days for p in crystallize_vocabulary(store, current_vocabulary_names=names, eng=engine)] == [expected]
    finally:
        store.close()
        vocabulary._unregister("ache four")
        vocabulary._unregister("drift null")


def test_crystallizer_treats_hyphen_and_case_variants_as_existing() -> None:
    """#174 reopen: Grief-Love_blend already names this configuration."""
    store = MemoryStore(":memory:")
    try:
        store.create(_mem("love and grief braided", {"love": 9, "grief": 8}))
        store.create(_mem("another love-grief evening", {"love": 8, "grief": 7}))
        store.create(_mem("grief softened by love", {"love": 9, "grief": 7}))

        result = crystallize_vocabulary(
            store, current_vocabulary_names={"love", "grief", "Love-Grief_blend"}, eng=None
        )

        assert result == []
    finally:
        store.close()
