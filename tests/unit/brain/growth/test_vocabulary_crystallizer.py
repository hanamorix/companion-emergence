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
        # Distinct times, so "oldest first" is defined: a coarse Windows clock can give all three one timestamp, and tied times
        # are ordered by id (#784 A4 item 4), not by creation.
        for minute, mem in enumerate((first, second, third)):
            store._conn.execute("UPDATE memories SET created_at = ? WHERE id = ?", (f"2026-01-01T00:0{minute}:00+00:00", mem.id))
        store._conn.commit()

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


def test_the_crystallizer_reads_only_rows_with_two_strong_feelings(monkeypatch) -> None:
    """#784 A4 item 4: the crystallizer asks the store for rows with two feelings at the intensity floor, not every active memory."""
    store = MemoryStore(":memory:")
    try:
        _three_blend_memories(store, "love", "grief")
        monkeypatch.setattr(store, "list_active", lambda *a, **k: (_ for _ in ()).throw(AssertionError("read every active memory")))
        result = crystallize_vocabulary(store, current_vocabulary_names={"love", "grief"}, eng=None)
        assert [p.name for p in result] == ["grief_love_blend"]
    finally:
        store.close()


def test_a_sqlite_without_json_each_falls_back_to_every_active_memory_and_logs_once(monkeypatch, caplog) -> None:
    """#784 A4 item 4: an old SQLite raises OperationalError on json_each; the crystallizer reads every active memory instead,
    gives the same proposal, and says so once per process."""
    import logging
    import sqlite3

    from brain.growth.crystallizers import vocabulary as crystallizer

    def no_json_each(*a, **k):
        raise sqlite3.OperationalError("no such table: json_each")

    monkeypatch.setattr(crystallizer, "_FALLBACK_LOGGED", False)
    store = MemoryStore(":memory:")
    try:
        _three_blend_memories(store, "love", "grief")
        monkeypatch.setattr(store, "list_active_with_strong_feelings", no_json_each)
        with caplog.at_level(logging.WARNING):
            first = crystallize_vocabulary(store, current_vocabulary_names={"love", "grief"}, eng=None)
            second = crystallize_vocabulary(store, current_vocabulary_names={"love", "grief"}, eng=None)
        assert [p.name for p in first] == [p.name for p in second] == ["grief_love_blend"]
        assert len([r for r in caplog.records if "narrower read failed" in r.getMessage()]) == 1
    finally:
        store.close()


def test_the_narrower_read_gives_the_proposals_every_active_memory_gives_on_a_seeded_store(monkeypatch) -> None:
    """#784 A4 item 4: nothing the clustering can use is left out, so the proposals match the uncapped read, tick after tick."""
    import random

    rng = random.Random(784)
    names = ["love", "grief", "ache", "drift", "warmth", "dread"]
    store = MemoryStore(":memory:")
    try:
        for i in range(300):
            feelings = {name: round(rng.uniform(0, 10), 1) for name in rng.sample(names, rng.randint(1, 4))}
            store.create(_mem(f"m{i}", feelings), check_names=False)
        known: set[str] = set(names)
        for _ in range(5):  # each tick names one blend, so later ticks reach the next cluster
            narrow = crystallize_vocabulary(store, current_vocabulary_names=known, eng=None)
            with monkeypatch.context() as m:
                m.setattr(store, "list_active_with_strong_feelings", lambda *a, **k: store.list_active())
                full = crystallize_vocabulary(store, current_vocabulary_names=known, eng=None)
            assert narrow == full
            known |= {p.name for p in narrow}
        assert len(known) > len(names)  # the seed really produces blends
    finally:
        store.close()


def test_tied_times_give_the_same_proposal_whichever_order_the_rows_come_in(monkeypatch) -> None:
    """#784 A4 item 4: the two reads hand rows over in opposite orders (list_active newest first, the narrower read oldest first).
    With tied timestamps (a coarse Windows clock) the clustering must not depend on that order."""
    store = MemoryStore(":memory:")
    try:
        store.create(_mem("a", {"love": 9, "grief": 8}), check_names=False)
        store.create(_mem("b", {"grief": 9, "love": 8}), check_names=False)
        store.create(_mem("c", {"grief": 9, "love": 8}), check_names=False)
        store._conn.execute("UPDATE memories SET created_at = '2026-01-01T00:00:00+00:00'")
        store._conn.commit()
        rows = store.list_active()
        orders = []
        for given in (rows, list(reversed(rows))):
            with monkeypatch.context() as m:
                m.setattr(store, "list_active_with_strong_feelings", lambda *a, _g=given, **k: _g)
                orders.append(crystallize_vocabulary(store, current_vocabulary_names={"love", "grief"}, eng=None))
        assert orders[0] == orders[1]
    finally:
        store.close()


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
