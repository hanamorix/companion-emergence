"""add_memory's write gate scores the feelings the name check keeps (#741, #801 step 12).

The store's check (`MemoryStore.create` -> `checked`) drops a feeling name her vocabulary cannot hold. The gate used to score
the raw map first, so a memory could pass it, or take its stored importance, from a feeling that was then thrown away.

Synthetic stores only: an in-memory store (its registry answers, no persona folder) and a tmp persona folder with the bridge faked.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from brain.emotion import vocabulary_access
from brain.memory.hebbian import HebbianMatrix
from brain.memory.store import MemoryStore
from brain.tools.impls.add_memory import add_memory

UNKNOWN = "zzq_unregistered_feeling"


@pytest.fixture
def store():
    s = MemoryStore(":memory:")
    yield s
    s.close()


def _add(store: MemoryStore, emotions: dict, importance: int | None = None, persona_dir: Path | None = None) -> dict:
    return add_memory(
        content="Bob told Canary about his week",
        memory_type="conversation",
        domain="us",
        emotions=emotions,
        importance=importance,
        store=store,
        hebbian=HebbianMatrix(":memory:"),
        persona_dir=persona_dir or Path("."),
    )


def _only_row(store: MemoryStore):
    rows = store.list_active()
    assert len(rows) == 1
    return rows[0]


def test_a_memory_whose_only_strong_feeling_is_discarded_is_refused(store: MemoryStore) -> None:
    result = _add(store, {UNKNOWN: 16})
    assert result["created"] is False
    assert "below threshold" in result["reason"]
    assert "emotion_score=0" in result["reason"]
    assert store.count() == 0


def test_a_refusal_below_the_threshold_lists_the_names_that_were_dropped(store: MemoryStore) -> None:
    """#784 A4 item 1: a dropped name lowered the score, so the below-threshold result says which names went and why."""
    result = _add(store, {UNKNOWN: 16, "---": 5})
    assert result["created"] is False
    assert result["discarded_emotions"] == [UNKNOWN]
    assert result["refused_emotions"] == ["---"]


def test_a_discarded_feeling_with_a_low_importance_given_is_refused(store: MemoryStore) -> None:
    result = _add(store, {UNKNOWN: 20}, importance=3)
    assert result["created"] is False
    assert store.count() == 0


@pytest.mark.no_base_failure(reason="control: with importance 7 given the old order also passed the gate and the store's check dropped the name, so the stored row was already right")
def test_a_discarded_feeling_with_importance_seven_given_stores_only_the_kept_feelings(store: MemoryStore) -> None:
    result = _add(store, {"joy": 4, UNKNOWN: 16}, importance=7)
    assert result["created"] is True
    row = _only_row(store)
    assert row._stored_emotions == {"joy": 4.0}
    assert row._stored_score == pytest.approx(4.0)
    assert row._stored_peak == pytest.approx(4.0)
    assert row.importance == 7


def test_the_gate_scores_only_the_kept_value(store: MemoryStore) -> None:
    """Kept 10 and discarded 9 sum to 19 raw (passes); the kept 10 alone scores importance 5 and is refused."""
    assert _add(store, {"love": 10, UNKNOWN: 9})["created"] is False
    assert store.count() == 0


def test_the_stored_importance_comes_from_the_kept_score(store: MemoryStore) -> None:
    """Kept 20 and discarded 15 sum to 35 raw (importance 9); the kept 20 alone is importance 7."""
    result = _add(store, {"love": 20, UNKNOWN: 15})
    assert result["created"] is True
    assert result["importance"] == 7
    row = _only_row(store)
    assert row.importance == 7
    assert row.metadata["importance"] == 7
    assert row._stored_emotions == {"love": 20.0}


def test_two_spellings_of_one_feeling_are_scored_as_their_mean(store: MemoryStore) -> None:
    """`Joy` 20 and `joy` 10 average to 15 (importance band 5); the raw sum 30 would have given 9."""
    result = _add(store, {"Joy": 20, "joy": 10})
    assert result["created"] is True
    assert result["importance"] == 5
    row = _only_row(store)
    assert row._stored_emotions == {"joy": 15.0}
    assert row.importance == 5


@pytest.mark.no_base_failure(reason="control: a memory with only kept feelings was unchanged by the old order too")
def test_a_memory_with_only_kept_feelings_is_unchanged(store: MemoryStore) -> None:
    result = _add(store, {"love": 9, "joy": 8})
    assert result["created"] is True
    assert result["importance"] == 5
    assert _only_row(store)._stored_emotions == {"love": 9.0, "joy": 8.0}


@pytest.mark.no_base_failure(reason="guard: the old order also ran the check once (inside create); this pins that moving it into add_memory did not double it")
def test_the_check_runs_once_per_add_memory(store: MemoryStore, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict] = []
    real = vocabulary_access.check_feelings_report  # #784 A4 item 1: add_memory checks through the report, which check_feelings wraps

    def spy(persona_dir, raw, fields=None):
        calls.append(dict(raw))
        return real(persona_dir, raw, fields)

    monkeypatch.setattr(vocabulary_access, "check_feelings_report", spy)
    assert _add(store, {"love": 9, "joy": 8})["created"] is True
    assert len(calls) == 1


def test_through_dispatch_the_owner_reports_a_refused_name_and_adds_a_new_one_with_its_half_life(tmp_path: Path) -> None:
    """#784 A4 item 1: `add_memory` lists the names it dropped and takes a half-life for a new name, through the tool dispatch."""
    import json

    from brain.emotion import vocabulary
    from brain.tools.dispatch import dispatch

    vocabulary.set_bridge_owner(True)  # tests/conftest.py puts the flag back
    store = MemoryStore(tmp_path / "memories.db")
    try:
        result = dispatch(
            "add_memory",
            {
                "content": "the long ache of the move",
                "memory_type": "feeling",
                "domain": "self",
                "emotions": {"---": 5, "Brand New Ache": 9, "love": 9},
                "emotion_half_lives": {"Brand New Ache": 9.0},
            },
            store=store,
            hebbian=HebbianMatrix(":memory:"),
            persona_dir=tmp_path,
        )
    finally:
        store.close()
    assert result["created"] is True
    assert result["refused_emotions"] == ["---"]
    assert "discarded_emotions" not in result
    entries = json.loads((tmp_path / "emotion_vocabulary.json").read_text(encoding="utf-8"))["emotions"]
    assert [(e["name"], e["decay_half_life_days"]) for e in entries] == [("brand_new_ache", 9.0)]


def test_a_bad_half_life_for_a_core_feeling_is_ignored_and_the_feeling_kept(store: MemoryStore) -> None:
    """#874 review: a core name's half-life is never used, so an invalid one must not cost the memory that feeling."""
    result = add_memory(
        content="c", memory_type="feeling", domain="self", emotions={"love": 9}, importance=8,
        emotion_half_lives={"love": -1},
        store=store, hebbian=HebbianMatrix(":memory:"), persona_dir=Path("."),
    )
    assert result["created"] is True
    assert "refused_emotions" not in result
    assert _only_row(store)._stored_emotions == {"love": 9.0}


def test_a_half_life_finds_its_feeling_under_another_spelling_of_the_name(tmp_path: Path) -> None:
    """#784 A4 item 1: a half-life keyed "brand-new ache" applies to the feeling sent as "Brand New Ache" (one tidied name)."""
    import json

    from brain.emotion import vocabulary

    vocabulary.set_bridge_owner(True)  # tests/conftest.py puts the flag back
    persona_store = MemoryStore(tmp_path / "memories.db")
    try:
        result = add_memory(
            content="c", memory_type="feeling", domain="self", emotions={"Brand New Ache": 9, "love": 9},
            emotion_half_lives={"brand-new ache": 12.0},
            store=persona_store, hebbian=HebbianMatrix(":memory:"), persona_dir=tmp_path,
        )
    finally:
        persona_store.close()
    assert result["created"] is True
    entries = json.loads((tmp_path / "emotion_vocabulary.json").read_text(encoding="utf-8"))["emotions"]
    assert [(e["name"], e["decay_half_life_days"]) for e in entries] == [("brand_new_ache", 12.0)]


def test_with_no_bridge_a_new_name_is_listed_as_discarded_and_a_name_she_has_is_kept(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """#784 A4 item 1: in a process that is not the owner and finds no bridge, a new name cannot be added; the result says so."""
    import json

    monkeypatch.setattr(vocabulary_access, "post_to_bridge", lambda *a, **k: {"error": "bridge unreachable"})
    vocabulary_access._ADD_RETRY_AFTER.clear()
    entry = {"name": "Quiet Dread", "description": "dread, still", "category": "persona_extension", "decay_half_life_days": 6.0, "intensity_clamp": 10.0}
    (tmp_path / "emotion_vocabulary.json").write_text(json.dumps({"version": 1, "emotions": [entry]}), encoding="utf-8")
    persona_store = MemoryStore(tmp_path / "memories.db")
    try:
        result = _add(persona_store, {"quiet dread": 9, "Never Seen Ache": 8, "love": 9}, persona_dir=tmp_path)
        assert result["created"] is True
        assert result["discarded_emotions"] == ["Never Seen Ache"]
        assert "refused_emotions" not in result
        assert _only_row(persona_store)._stored_emotions == {"Quiet Dread": 9.0, "love": 9.0}
    finally:
        persona_store.close()


def test_a_name_the_bridge_refuses_is_not_scored(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """With a bridge up, a name the gate refuses comes back `refused` for the one add call and is dropped before the gate."""
    asked: list[dict] = []

    def fake_post(persona_dir, route, body, *args, **kwargs):
        asked.append(body)
        return {"results": [{"name": item["name"], "spelling": None, "outcome": "refused", "changed": False} for item in body["items"]]}

    monkeypatch.setattr(vocabulary_access, "post_to_bridge", fake_post)
    vocabulary_access._ADD_RETRY_AFTER.clear()
    persona_store = MemoryStore(tmp_path / "memories.db")
    try:
        result = _add(persona_store, {UNKNOWN: 16}, persona_dir=tmp_path)
        assert result["created"] is False
        assert persona_store.count() == 0
    finally:
        persona_store.close()
    assert len(asked) == 1
