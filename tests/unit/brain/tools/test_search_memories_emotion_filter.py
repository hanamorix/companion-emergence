"""#343: `search_memories`' `emotion` option is a filter, not a reordering.

The memories carrying the emotion are found first and every search of the call (semantic, keyword, name) runs over that set
only, so a carrying memory is found however many better matches do not carry it. Driven through the real `dispatch` path with
the scripted embedder and reranker of `test_search_memories_keyword_merge.py`. Synthetic data only.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from brain.dev_constants import RERANK_MIN_REAL_CANDIDATES
from brain.memory import relevance
from brain.memory.relevance import CANDIDATE_POOL
from brain.memory.store import Memory, MemoryStore
from brain.tools.dispatch import dispatch
from brain.tools.schemas import SCHEMAS
from tests import deep_nesting
from tests.deep_nesting import DEEP_MARKER
from tests.unit.brain.tools.test_search_memories_keyword_merge import (
    _ctx,
    _semantic_setup,
    _set_vec,
)
from tests.unit.brain.tools.test_search_memories_name_protection import _list

_CROWD = CANDIDATE_POOL + 10

deep_is_unloadable = deep_nesting.deep_is_unloadable  # the shared fixture, taken by name


def _add(
    store: MemoryStore,
    content: str,
    *,
    emotions: dict[str, float] | None = None,
    importance: float = 5.0,
    days_old: float = 0.0,
) -> Memory:
    memory = Memory.create_new(
        content=content, memory_type="event", domain="d", importance=importance, emotions=emotions or {}
    )
    store.create(memory)
    if days_old:
        store._conn.execute(  # noqa: SLF001
            "UPDATE memories SET created_at = ? WHERE id = ?",
            ((datetime.now(UTC) - timedelta(days=days_old)).isoformat(), memory.id),
        )
        store._conn.commit()  # noqa: SLF001
    return memory


def _search(ctx: dict, query: str, **args) -> dict:
    return dispatch("search_memories", {"query": query, **args}, **ctx)


def _ids(result: dict) -> list[str]:
    return [m["id"] for m in result["memories"]]


@pytest.mark.parametrize("order", ["relevance", "age"])
def test_keyword_search_finds_a_carrying_memory_behind_a_full_pool_of_better_matches(tmp_path: Path, order: str) -> None:
    ctx = _ctx(tmp_path)
    for i in range(_CROWD):
        _add(ctx["store"], f"quokka quokka {i}", emotions={"grief": 6.0}, importance=9.0)
    carrying = _add(
        ctx["store"], "one quokka in a long sentence about many other things", emotions={"joy": 5.0}, importance=1.0, days_old=90
    )
    result = _search(ctx, "quokka", mode="lexical", order=order, emotion="joy")
    assert _ids(result) == [carrying.id]


def test_semantic_search_ranks_only_carrying_memories(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """More memories than the coarse cut holds are closer to the query and do not carry the emotion.

    Five carry it: the reranker's width before its first measurement (`RERANK_MIN_REAL_CANDIDATES`)."""
    ctx = _ctx(tmp_path)
    store = ctx["store"]
    carrying = [_add(store, f"deep breathing eases thoughts {i}", emotions={"joy": 5.0}) for i in range(RERANK_MIN_REAL_CANDIDATES)]
    _semantic_setup(monkeypatch, store, "calm evening", [(m, 6.0 - i) for i, m in enumerate(carrying)])
    for i in range(_CROWD):
        _set_vec(store, _add(store, f"closer to the query {i}", emotions={"grief": 5.0}).id, 0.99)
    result = _search(ctx, "calm evening", limit=10, emotion="joy")
    assert result["mode"] == "semantic"
    assert _ids(result) == [m.id for m in carrying]


def test_semantic_search_merges_only_carrying_keyword_hits(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    ctx = _ctx(tmp_path)
    store = ctx["store"]
    carrying = [_add(store, f"deep breathing eases thoughts {i}", emotions={"joy": 5.0}) for i in range(5)]
    keyword = _add(store, "the quokka photographs along the studio wall", emotions={"joy": 1.0})
    for i in range(3):
        _add(store, f"quokka quokka {i}", emotions={"grief": 5.0}, importance=9.0)
    _semantic_setup(monkeypatch, store, "quokka", [(m, 6.0 - i) for i, m in enumerate(carrying)])
    result = _search(ctx, "quokka", limit=10, emotion="joy")
    assert result["mode"] == "semantic"
    assert set(_ids(result)) == {keyword.id, *(m.id for m in carrying)}


def test_the_name_search_runs_over_carrying_memories(tmp_path: Path) -> None:
    ctx = _ctx(tmp_path)
    _list(tmp_path, "pretzel")
    for i in range(_CROWD):
        _add(ctx["store"], f"pretzel pretzel {i}", emotions={"grief": 5.0}, importance=9.0)
    carrying = _add(ctx["store"], "a long quiet walk home with pretzel in the rain", emotions={"joy": 5.0}, importance=1.0, days_old=90)
    assert _ids(_search(ctx, "pretzel", mode="lexical", emotion="joy")) == [carrying.id]


def test_the_filter_holds_when_relevance_ranking_is_off(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """The newest-first fallback looks past newer memories that do not carry the emotion."""
    monkeypatch.setattr(relevance, "RELEVANCE_RANKING_ENABLED", False)
    ctx = _ctx(tmp_path)
    carrying = _add(ctx["store"], "quokka on the old pier", emotions={"joy": 5.0}, days_old=30)
    for i in range(_CROWD):
        _add(ctx["store"], f"quokka {i}", emotions={"grief": 5.0})
    assert _ids(_search(ctx, "quokka", mode="lexical", emotion="joy")) == [carrying.id]


def test_the_filter_holds_for_a_name_when_relevance_ranking_is_off(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(relevance, "RELEVANCE_RANKING_ENABLED", False)
    ctx = _ctx(tmp_path)
    _list(tmp_path, "pretzel")
    carrying = _add(ctx["store"], "a walk home with pretzel", emotions={"joy": 5.0}, days_old=30)
    for i in range(_CROWD):
        _add(ctx["store"], f"pretzel {i}", emotions={"grief": 5.0})
    assert _ids(_search(ctx, "pretzel", mode="lexical", emotion="joy")) == [carrying.id]


def test_only_active_rows_with_readable_emotions_are_offered_to_the_filter(tmp_path: Path) -> None:
    """One damaged row must not break every search for a feeling."""
    store = _ctx(tmp_path)["store"]
    rows = {name: _add(store, f"quokka {name}", emotions={"joy": 5.0}).id for name in ("good", "damaged", "list", "null", "gone")}
    for name, stored in (("damaged", "{joy"), ("list", '["joy"]'), ("null", "null")):
        store._conn.execute("UPDATE memories SET emotions_json = ? WHERE id = ?", (stored, rows[name]))  # noqa: SLF001
    store._conn.execute("UPDATE memories SET active = 0 WHERE id = ?", (rows["gone"],))  # noqa: SLF001
    store._conn.commit()  # noqa: SLF001
    assert store.active_emotion_names() == {rows["good"]: ["joy"]}


@pytest.mark.parametrize("mode", ["semantic", "lexical"])
def test_an_emotion_no_memory_carries_finds_nothing(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, mode: str) -> None:
    ctx = _ctx(tmp_path)
    near = _add(ctx["store"], "quokka on the pier", emotions={"grief": 5.0})
    _semantic_setup(monkeypatch, ctx["store"], "quokka", [(near, 6.0)])
    result = _search(ctx, "quokka", mode=mode, emotion="joy")
    assert (result["count"], result["memories"], result["emotion_filter"]) == (0, [], "joy")


def test_spelling_variants_of_one_feeling_match(tmp_path: Path) -> None:
    ctx = _ctx(tmp_path)
    store = ctx["store"]
    # stored as an older brain wrote it: the row keeps the spelling, the filter tidies both sides
    variant = _add(store, "quokka at dusk", emotions={"joy": 5.0})
    store._conn.execute("UPDATE memories SET emotions_json = '{\"JOY\": 5.0}' WHERE id = ?", (variant.id,))  # noqa: SLF001
    store._conn.commit()  # noqa: SLF001
    _add(store, "quokka at dawn", emotions={"grief": 5.0})
    assert _ids(_search(ctx, "quokka", mode="lexical", emotion="  Joy ")) == [variant.id]


def test_only_the_asked_feelings_names_are_checked_against_her_vocabulary(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The check can add a name to her vocabulary, so a search must not send it every name her memories hold."""
    from brain.emotion import vocabulary_access  # noqa: PLC0415

    ctx = _ctx(tmp_path)
    joyful = _add(ctx["store"], "quokka on the pier", emotions={"joy": 5.0})
    _add(ctx["store"], "quokka in the rain", emotions={"grief": 5.0})
    asked: list[str] = []
    real = vocabulary_access.names_used

    def spy(persona_dir, names):
        names = list(names)
        asked.extend(names)
        return real(persona_dir, names)

    monkeypatch.setattr(vocabulary_access, "names_used", spy)
    from brain.tools.impls import search_memories as tool  # noqa: PLC0415

    assert tool.carrying_ids(ctx["store"], tmp_path, "joy") == {joyful.id}
    assert asked == ["joy"]


def test_a_name_her_vocabulary_discards_does_not_count(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from brain.emotion import vocabulary_access  # noqa: PLC0415

    ctx = _ctx(tmp_path)
    _add(ctx["store"], "quokka on the pier", emotions={"joy": 5.0})
    monkeypatch.setattr(vocabulary_access, "names_used", lambda _dir, names: dict.fromkeys(names))
    assert _ids(_search(ctx, "quokka", mode="lexical", emotion="joy")) == []


def test_exclude_ids_and_the_filter_apply_together(tmp_path: Path) -> None:
    ctx = _ctx(tmp_path)
    first, second = (_add(ctx["store"], f"quokka {i}", emotions={"joy": 5.0}) for i in range(2))
    _add(ctx["store"], "quokka quokka", emotions={"grief": 5.0})
    assert _ids(_search(ctx, "quokka", mode="lexical", emotion="joy", exclude_ids=[first.id])) == [second.id]


@pytest.mark.parametrize("emotion", ["", "   "])
def test_a_blank_emotion_is_no_filter(tmp_path: Path, emotion: str) -> None:
    ctx = _ctx(tmp_path)
    memory = _add(ctx["store"], "quokka on the pier", emotions={"grief": 5.0})
    result = _search(ctx, "quokka", mode="lexical", emotion=emotion)
    assert (_ids(result), result["emotion_filter"]) == ([memory.id], None)


def test_stored_emotions_past_the_parsers_limit_are_passed_over(tmp_path: Path, deep_is_unloadable: None) -> None:
    ctx = _ctx(tmp_path)
    carrying = _add(ctx["store"], "quokka on the pier", emotions={"joy": 5.0})
    deep = _add(ctx["store"], "quokka at night", emotions={"joy": 5.0})
    ctx["store"]._conn.execute(  # noqa: SLF001
        "UPDATE memories SET emotions_json = ? WHERE id = ?", (f'{{"joy": 5.0, "x": {DEEP_MARKER}}}', deep.id)
    )
    ctx["store"]._conn.commit()  # noqa: SLF001
    assert ctx["store"].active_emotion_names() == {carrying.id: ["joy"]}


def test_the_description_says_it_filters() -> None:
    text = SCHEMAS["search_memories"]["parameters"]["properties"]["emotion"]["description"]
    assert "Boosts" not in text
    assert "Only memories carrying" in text
