"""The arcs pass takes felt-time moments: cutover, cursor, seeds, titles, weights, failure (#676: C1-C3, C8, C10-C13, C21, C22)."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

import brain.narrative_memory as nm
from brain.memory.store import Memory, MemoryStore
from brain.narrative_memory import run_pass
from brain.narrative_memory.arc import Arc, ArcMember
from brain.narrative_memory.state import (
    LOG_FILENAME,
    STATE_FILENAME,
    ArcsState,
    load_or_recover,
    save_state,
)

_CURSOR = "2026-12-20T10:00:00.500000+00:00"
_LATER = "2026-12-20T11:00:00.000000Z"


@dataclass
class _Moment:
    label: str
    seed_memory_ids: tuple[str, ...]
    ts_iso: str = _LATER
    type: str = "dream"
    ref: str = "dreams.log.jsonl:1"
    lived_age_hours: float = 7.0  # a moment's own age, which the pass must not stamp (D3)


@dataclass
class _FeltTime:
    lived_age_hours: float | None = 500.0


class _Bus:
    def __init__(self) -> None:
        self.events: list[dict[str, Any]] = []

    def publish(self, event: dict[str, Any]) -> None:
        self.events.append(event)


class _Nothing:
    def weight(self, a: str, b: str) -> float:
        return 0.0

    def get(self, memory_id: str) -> None:
        return None


def _pass(persona: Path, moments: list[_Moment] | Callable = (), *, lived: float | None = 500.0, **over: Any) -> dict:
    sweep = moments if callable(moments) else lambda _dir, _cursor: list(moments)
    kwargs: dict[str, Any] = {
        "event_bus": _Bus(), "anchor_sweep": sweep, "candidate_pool": lambda _dir, *, opened_at_iso: [],
        "salience_score": lambda memory, *, ctx: 0.5, "is_exempt": lambda memory: False, "hebbian": _Nothing(),
        "felt_time_state": _FeltTime(lived),
    }
    return run_pass(persona, **{**kwargs, **over})


def _events(persona: Path, kind: str) -> list[dict]:
    log = persona / LOG_FILENAME
    rows = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()] if log.exists() else []
    return [r for r in rows if r["event"] == kind]


def _memory(persona: Path, **emotions: float) -> str:
    store = MemoryStore(persona / "memories.db")
    try:
        memory = Memory.create_new(content="tea in the garden", memory_type="episodic", domain="us", emotions=emotions)
        store.create(memory)
        return memory.id
    finally:
        store.close()


def _arc(arc_id: str, *members: str, title: str = "tea", age: float = 490.0, **over: Any) -> Arc:
    opened = "2026-12-19T10:00:00+00:00"
    arc = Arc(
        id=arc_id, state="open", seed_anchor_type="dream", seed_anchor_ref=f"dreams.log.jsonl:{arc_id}",
        seed_memory_ids=members, title=title, opened_at_iso=opened, lived_age_at_open=age, last_extended_at_iso=opened,
        closed_at_iso=None, lived_age_at_close=None, members=tuple(ArcMember(m, opened, age, 0.0) for m in members),
    )
    return replace(arc, **over)


@pytest.fixture
def persona(tmp_path: Path) -> Path:
    """A persona whose first pass already set the cursor."""
    save_state(tmp_path, ArcsState(last_pass_ts_iso=_CURSOR, anchor_cursor_iso=_CURSOR))
    return tmp_path


def _hold(persona: Path, *arcs: Arc) -> None:
    now = datetime.now(UTC).isoformat()
    save_state(persona, ArcsState(open={a.id: a for a in arcs}, last_pass_ts_iso=now, anchor_cursor_iso=_CURSOR))


def _open(persona: Path) -> list[Arc]:
    return list(load_or_recover(persona).open.values())


# --- the cursor ---------------------------------------------------------------------------------


@pytest.mark.parametrize("lived", [500.0, None])
def test_the_first_pass_only_sets_the_cursor(tmp_path: Path, lived: float | None) -> None:
    result = _pass(tmp_path, [_Moment("old dream", ("m1",))], lived=lived)
    assert _open(tmp_path) == [] and result["cursor"] == "cutover" and result["moments_taken"] == 0
    assert load_or_recover(tmp_path).anchor_cursor_iso is not None

    after = datetime.now(UTC).isoformat().replace("+00:00", "Z")
    result = _pass(tmp_path, [_Moment("old dream", ("m1",)), _Moment("new dream", ("m2",), ts_iso=after)])
    assert [a.title for a in _open(tmp_path)] == ["new dream"]
    assert (result["cursor"], result["moments_taken"]) == ("moved", 1)


def test_moments_are_compared_with_the_cursor_as_times(persona: Path) -> None:
    """In the cursor's own second: `10:00:00Z` sorts after `10:00:00.5+00:00` as text and is earlier."""
    _pass(persona, [
        _Moment("before", ("m1",), ts_iso="2026-12-20T10:00:00Z"), _Moment("at", ("m2",), ts_iso=_CURSOR),
        _Moment("after", ("m3",), ts_iso="2026-12-20T10:00:00.600000Z"), _Moment("no time", ("m4",), ts_iso="soon"),
    ])
    assert [a.title for a in _open(persona)] == ["after"]


def test_an_unreadable_cursor_is_a_cutover(persona: Path) -> None:
    save_state(persona, ArcsState(last_pass_ts_iso=_CURSOR, anchor_cursor_iso="yesterday"))
    assert _pass(persona, [_Moment("dream", ("m1",))])["cursor"] == "cutover"
    assert _open(persona) == [] and load_or_recover(persona).anchor_cursor_iso > _LATER


@pytest.mark.parametrize("unknown", [float("nan"), None])
def test_an_unknown_lived_age_holds_the_moments_for_the_next_pass(persona: Path, unknown: float | None) -> None:
    result = _pass(persona, [_Moment("dream", ("m1",))], lived=unknown)
    state = load_or_recover(persona)
    assert result["cursor"] == "held" and result["moments_taken"] == 0
    assert state.open == {} and state.anchor_cursor_iso == _CURSOR and not state.replayed

    _pass(persona, [_Moment("dream", ("m1",))])
    assert [a.title for a in _open(persona)] == ["dream"]


def test_the_cursor_is_the_last_moment_read_not_the_time_of_the_pass(persona: Path) -> None:
    """So a moment logged while the logs are read, or after a pass whose clock ran ahead, is still to come (#955)."""
    _pass(persona, [])
    assert load_or_recover(persona).anchor_cursor_iso == _CURSOR
    _pass(persona, [_Moment("tea", ("m1",))])
    assert load_or_recover(persona).anchor_cursor_iso == _LATER


def test_a_moment_taken_twice_changes_nothing(persona: Path) -> None:
    moment = _Moment("dream", ("m1", "m2"))
    _pass(persona, [moment])
    first = load_or_recover(persona)
    first.anchor_cursor_iso = _CURSOR
    save_state(persona, first)

    result = _pass(persona, [moment])

    (arc,) = _open(persona)
    assert [m.memory_id for m in arc.members] == ["m1", "m2"]
    assert (result["opened"], result["extended"]) == (0, 0) and len(_events(persona, "member_added")) == 2


def test_an_unreadable_moment_log_fails_the_pass_before_it_saves(persona: Path) -> None:
    before = (persona / STATE_FILENAME).read_bytes()

    def sweep(_dir: Path, _cursor: str) -> list[_Moment]:
        raise PermissionError("denied")

    with pytest.raises(PermissionError):
        _pass(persona, sweep)
    assert (persona / STATE_FILENAME).read_bytes() == before


# --- opening and extending ----------------------------------------------------------------------


def test_an_arc_carries_the_lived_age_of_the_pass_that_opened_it(persona: Path) -> None:
    _pass(persona, [_Moment("dream", ("m1", "m2"))], lived=321.5)
    (arc,) = _open(persona)
    assert arc.lived_age_at_open == 321.5 and [m.lived_age_at_join for m in arc.members] == [321.5, 321.5]
    assert {e["lived_age_hours"] for k in ("arc_opened", "member_added") for e in _events(persona, k)} == {321.5}


def test_which_arc_a_moment_joins(persona: Path) -> None:
    long = "a lamp in the harbour window that nobody lit and nobody put out again"
    cut = "a lamp in the harbour window that nobody lit and nobody put…"
    _hold(persona, _arc("tea", "t1"), _arc("lamp", "l1", title=cut))
    result = _pass(persona, [
        _Moment("another label", ("t1", "t2")),  # shares a seed
        _Moment(long, ("l2",)),  # its cut title is that arc's title
        _Moment("tea", ("l1", "x1")),  # a seed in one arc, the title of the other: the seed wins
        _Moment("tea", ()),  # names no memory
        _Moment("", ("t2", "t3")),  # no label, but a seed in an open arc
        _Moment(" \n ", ("z1",)),  # no label and no arc: nothing
    ])
    members = {a.id: [m.memory_id for m in a.members] for a in _open(persona)}
    assert members == {"tea": ["t1", "t2", "t3"], "lamp": ["l1", "l2", "x1"]}
    assert result["opened"] == 0 and result["extended"] == 4
    assert (result["moments_taken"], result["moments_seedless"], result["moments_untitled"]) == (6, 1, 1)


def test_moments_apply_in_time_order_and_titles_stay_unique(persona: Path) -> None:
    result = _pass(persona, [
        _Moment("tea", ("b",), ts_iso="2026-12-20T13:00:00Z"),
        _Moment("tea", ("a",), ts_iso="2026-12-20T12:00:00+00:00"),
        _Moment("rain", ("c",), ts_iso="2026-12-20T12:30:00Z"),
    ])
    assert [(a.title, [m.memory_id for m in a.members]) for a in _open(persona)] == [("tea", ["a", "b"]), ("rain", ["c"])]
    assert (result["opened"], result["extended"]) == (2, 1)


def test_a_moment_that_names_no_memory_does_not_keep_an_arc_of_its_title_open(persona: Path) -> None:
    _memory(persona)
    _hold(persona, _arc("stale", "s1", title="tea", age=400.0))
    result = _pass(persona, [_Moment("tea", ())])
    assert (result["closed"], result["moments_seedless"], _open(persona)) == (1, 1, [])


def test_only_a_new_member_keeps_a_stale_arc_open(persona: Path) -> None:
    _memory(persona)
    _hold(persona, _arc("quiet", "q1", age=400.0), _arc("fed", "f1", title="rain", age=400.0))
    _pass(persona, [_Moment("x", ("q1",)), _Moment("y", ("f1", "f2"))])
    assert [a.id for a in _open(persona)] == ["fed"]


def test_the_event_and_the_arc_carry_the_cut_title(persona: Path) -> None:
    _pass(persona, [_Moment("one\ntwo " * 40, ("m1",))])
    (arc,), (event,) = _open(persona), _events(persona, "arc_opened")
    assert arc.title == event["title"] and arc.title.startswith("one two one") and len(arc.title) <= 60
    from brain.narrative_memory.tool import list_open_arcs, recall_arc

    assert [a["title"] for a in list_open_arcs(persona_dir=persona)["open"]] == [arc.title]
    assert arc.title in json.dumps(recall_arc(query=arc.id, persona_dir=persona), ensure_ascii=False)


# --- weight, closing and grief ------------------------------------------------------------------


def test_an_open_arc_carries_its_strongest_feeling(persona: Path) -> None:
    memory_id = _memory(persona, love=8.0, joy=3.0)
    _pass(persona, [_Moment("dream", (memory_id, "never stored"))])
    (arc,) = _open(persona)
    assert (arc.max_member_emotion_normalised, arc.dominant_non_grief_emotion) == (0.8, ("love", 8.0))
    store = MemoryStore(persona / "memories.db")
    try:
        assert store.get(memory_id, bump=False).recall_count == 0.0
    finally:
        store.close()


def test_one_arc_whose_feelings_cannot_be_read_keeps_its_weight(persona: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    good = _memory(persona, love=8.0)
    _hold(
        persona, _arc("bad", "b1", max_member_emotion_normalised=0.6, dominant_non_grief_emotion=("joy", 6.0)),
        _arc("good", good, title="rain"), _arc("stale", "s1", title="snow", age=400.0),
    )
    real = nm._compute_arc_close_emotion_inputs

    def compute(*, arc: Arc, **kwargs: Any) -> Any:
        if arc.id == "bad":
            raise RuntimeError("no feelings today")
        return real(arc=arc, **kwargs)

    monkeypatch.setattr(nm, "_compute_arc_close_emotion_inputs", compute)
    assert _pass(persona)["closed"] == 1
    assert {a.id: a.max_member_emotion_normalised for a in _open(persona)} == {"bad": 0.6, "good": 0.8}


def _grief(persona: Path) -> list[str]:
    store = MemoryStore(persona / "memories.db")
    try:
        return [m.metadata["grief_subtype"] for m in store.list_by_type("grief_event")]
    finally:
        store.close()


@pytest.mark.parametrize("how", ["missing", "cannot open", "supervisor's failed"])
def test_with_no_memory_store_nothing_closes_and_moments_are_still_taken(
    persona: Path, monkeypatch: pytest.MonkeyPatch, how: str
) -> None:
    stale = _arc("stale", "s1", age=400.0, max_member_emotion_normalised=0.7)
    _hold(persona, stale)
    if how != "missing":
        seed = _memory(persona, love=9.0)
        _hold(persona, replace(stale, members=(replace(stale.members[0], memory_id=seed),)))  # joined after the first moment
    with monkeypatch.context() as patch:
        if how == "cannot open":
            def _down(*_args: Any, **_kwargs: Any) -> None:
                raise OSError("disk")

            patch.setattr("brain.memory.store.MemoryStore", _down)
        over = {"store_available": False} if how == "supervisor's failed" else {}
        result = _pass(persona, [_Moment("dream", ("m1",))], **over)
    state = load_or_recover(persona)
    assert (result["opened"], result["closed"], result["cursor"]) == (1, 0, "moved")
    assert state.open["stale"].max_member_emotion_normalised == 0.7 and state.anchor_cursor_iso == _LATER

    if how != "missing":
        assert _pass(persona)["closed"] == 1 and _grief(persona) == ["arc_close"]


@pytest.mark.no_base_failure(reason="pins closing and grief numbers this change must leave alone (#676 D12, D14)")
def test_when_a_quiet_arc_closes_and_what_grieves(persona: Path) -> None:
    five, four = _memory(persona, love=5.0), _memory(persona, love=4.0)
    _hold(
        persona, _arc("five", five, age=100.0, seed_memory_ids=("m1",)),
        _arc("four", four, title="rain", age=100.0, seed_memory_ids=("m1",)),
    )
    assert _pass(persona, lived=171.9)["closed"] == 0
    assert _pass(persona, lived=172.0)["closed"] == 2
    assert [e["reason"] for e in _events(persona, "arc_closed")] == ["stale_72h"] * 2
    assert _grief(persona) == ["arc_close"], "the arc at 5/10 grieves, the one at 4/10 does not"


def _forget(persona: Path, memory_id: str, *, deleted: bool = True) -> None:
    from brain.forgetting import graveyard
    from brain.forgetting.salience import SalienceInputs

    store = MemoryStore(persona / "memories.db")
    try:
        graveyard.append(
            persona, memory=store.get(memory_id, bump=False), salience_at_drop=0.1, lived_age_hours=1.0, reason="test",
            inputs=SalienceInputs(emotion=0.5, hebbian=0.0, recall=0.0, soul=0.0, freshness=0.0),
        )
        if deleted:
            store.hard_delete(memory_id)
    finally:
        store.close()


def test_an_arc_grieves_only_when_there_was_something_to_lose(persona: Path) -> None:
    """A dream that simply passes is no loss, however strongly it was felt (D25)."""
    passed, grown, kept, gone, back = (_memory(persona, love=9.0) for _ in range(5))
    _hold(
        persona, _arc("passed", passed, "never stored", title="passed", age=100.0),
        _arc("grown", "m1", grown, title="grown", age=100.0, seed_memory_ids=("m1",)),
        _arc("lost", kept, gone, title="lost", age=100.0), _arc("back", back, title="back", age=100.0),
    )
    _forget(persona, gone)
    _forget(persona, back, deleted=False)  # in the graveyard, and in the store: not lost
    assert _pass(persona, lived=200.0)["closed"] == 4
    store = MemoryStore(persona / "memories.db")
    try:
        assert store.get(back, bump=False).recall_count == 0.0, "a check, not a recall (#587)"
        grief = {m.metadata["grief_referent_id"] for m in store.list_by_type("grief_event") if m.metadata["grief_subtype"] == "arc_close"}
    finally:
        store.close()
    assert grief == {"grown", "lost"}


def _grief_block(persona: Path) -> str:
    from brain.grief.prompt import render_grief_block

    store = MemoryStore(persona / "memories.db")
    try:
        return render_grief_block(persona, store)
    finally:
        store.close()


def test_the_grief_block_names_no_arc_that_simply_passed(persona: Path) -> None:
    """The block reads the closed arcs, not the grief that was written, so it has to know the difference (D25)."""
    _hold(persona, _arc("passed", _memory(persona, love=9.0), title="passed", age=100.0))
    assert _pass(persona, lived=200.0)["closed"] == 1
    assert "passed" not in _grief_block(persona)

    _hold(persona, _arc("grown", "m1", _memory(persona, love=8.0), title="grown", age=100.0, seed_memory_ids=("m1",)))
    assert _pass(persona, lived=200.0)["closed"] == 1
    assert "the arc 'grown'" in _grief_block(persona)
    assert [e["had_loss"] for e in _events(persona, "arc_closed")] == [False, True], "a rebuild from the log knows it too"


def test_a_close_that_cannot_tell_what_was_lost_still_closes(persona: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def _broken(*_args: Any) -> bool:
        raise OSError("disk")

    _hold(persona, _arc("a", "m1", _memory(persona, love=9.0), age=100.0, seed_memory_ids=("m1",)))
    monkeypatch.setattr(nm, "_had_something_to_lose", _broken)
    assert _pass(persona, lived=200.0)["closed"] == 1
    (arc,) = load_or_recover(persona).recently_closed
    assert arc.had_loss is False and _grief(persona) == []


def _grieving(persona: Path, *arc_ids: str) -> None:
    """Stale arcs that had something to lose."""
    _hold(persona, *(_arc(i, "m1", _memory(persona, love=9.0), title=i, age=100.0, seed_memory_ids=("m1",)) for i in arc_ids))


@pytest.mark.parametrize(
    "failure",
    [
        sqlite3.OperationalError("database is locked"),
        OSError(28, "No space left on device"),
        sqlite3.DatabaseError("database disk image is malformed"),  # damage, which the app repairs (#838)
    ],
)
def test_an_arc_whose_grief_cannot_be_saved_stays_open_until_it_can(
    persona: Path, monkeypatch: pytest.MonkeyPatch, failure: Exception
) -> None:
    """Closed first, it would never be grieved: the next pass no longer looks at it (#953)."""
    _grieving(persona, "a", "b")
    tries: list[str] = []

    def broken(*_args: Any, **_kwargs: Any) -> str:
        tries.append("a grief")
        raise failure

    with monkeypatch.context() as patch:
        patch.setattr(MemoryStore, "create", broken)
        assert _pass(persona, lived=200.0)["closed"] == 0
    assert [a.id for a in _open(persona)] == ["a", "b"] and _events(persona, "arc_closed") == []
    assert len(tries) == 1, "a locked database makes every try wait, so the first one ends the sweep"

    assert _pass(persona, lived=200.0)["closed"] == 2
    assert _open(persona) == [] and _grief(persona) == ["arc_close"] * 2


def test_a_close_that_failed_after_its_grief_does_not_grieve_twice(persona: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _grieving(persona, "a")

    def broken(*_args: Any) -> None:
        raise OSError(28, "No space left on device")

    with monkeypatch.context() as patch:
        patch.setattr(nm, "append_event", broken)
        with pytest.raises(OSError):
            _pass(persona, lived=200.0)
    assert _grief(persona) == ["arc_close"], "the grief comes first (#953)"

    assert _pass(persona, lived=200.0)["closed"] == 1 and _grief(persona) == ["arc_close"]


@pytest.mark.no_base_failure(reason="pins what the change leaves alone: an error that trying again cannot heal still closes (#953)")
@pytest.mark.parametrize("failure", [ValueError("not a memory"), sqlite3.IntegrityError("constraint failed")])
def test_grief_that_can_never_be_written_does_not_keep_its_arc_open(
    persona: Path, monkeypatch: pytest.MonkeyPatch, failure: Exception
) -> None:
    _grieving(persona, "a")

    def broken(**_kwargs: Any) -> str:
        raise failure

    monkeypatch.setattr("brain.grief.breadcrumb.write_breadcrumb", broken)
    assert _pass(persona, lived=200.0)["closed"] == 1 and _grief(persona) == []


def test_an_arc_that_cannot_be_read_while_it_closes_stays_open_until_it_can(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Closed with one of these reads missing, it would count as no loss or as weightless and never be grieved (#992)."""
    real = MemoryStore.get
    reads: list[str] = []

    def closing(name: str, failing: int, failure: Exception) -> tuple[int, list[str], int]:
        persona = tmp_path / name
        persona.mkdir()
        kept, gone = _memory(persona, love=9.0), _memory(persona, love=9.0)
        _hold(persona, _arc("lost", kept, gone, age=100.0), _arc("next", kept, gone, age=100.0))
        _forget(persona, gone)

        def get(self: MemoryStore, memory_id: str, **kwargs: Any) -> Memory | None:
            reads.append(memory_id)
            if len(reads) == failing:
                raise failure
            return real(self, memory_id, **kwargs)

        reads.clear()
        with monkeypatch.context() as patch:
            patch.setattr(MemoryStore, "get", get)
            _pass(persona, lived=200.0)
        _pass(persona, lived=200.0)
        return len(_events(persona, "arc_closed")), [a.id for a in _open(persona)], _grief(persona).count("arc_close")

    failures = (sqlite3.OperationalError("disk I/O error"), sqlite3.DatabaseError("database disk image is malformed"))
    for failure in failures:
        kind = type(failure).__name__
        assert closing(f"{kind}-whole", 0, failure) == (2, [], 2), kind
        for failing in range(1, len(reads) + 1):
            assert closing(f"{kind}-read-{failing}", failing, failure) == (2, [], 2), f"{kind}, read {failing} failed"


def _damage(persona: Path, column: str, where: str, *values: str) -> None:
    """Text that is not valid UTF-8: no later read can heal it."""
    with sqlite3.connect(persona / "memories.db") as db:
        assert db.execute(f"UPDATE memories SET {column} = CAST(x'7bff7d' AS TEXT) WHERE {where}", values).rowcount == 1
    db.close()


@pytest.mark.no_base_failure(reason="pins what the change leaves alone: a damaged memory does not keep any arc open (#992)")
def test_a_damaged_memory_keeps_no_arc_open(persona: Path) -> None:
    _grieving(persona, "a", "b", "c")
    damaged = load_or_recover(persona).open["a"].members[1].memory_id
    _damage(persona, "content", "id = ?", damaged)
    assert _pass(persona, lived=200.0)["closed"] == 3 and _grief(persona) == ["arc_close"] * 2


def test_an_arc_that_stays_unreadable_holds_back_only_itself(persona: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _grieving(persona, "a", "b", "c")
    unreadable = load_or_recover(persona).open["a"].members[1].memory_id
    real = MemoryStore.get

    def get(self: MemoryStore, memory_id: str, **kwargs: Any) -> Memory | None:
        if memory_id == unreadable:
            raise sqlite3.OperationalError("disk I/O error")
        return real(self, memory_id, **kwargs)

    monkeypatch.setattr(MemoryStore, "get", get)
    assert _pass(persona, lived=200.0)["closed"] == 2
    assert [a.id for a in _open(persona)] == ["a"] and _grief(persona) == ["arc_close"] * 2


def test_a_damaged_grief_memory_keeps_no_arc_open(persona: Path) -> None:
    """Whether a close was grieved already is looked up in all of them (#953)."""
    _grieving(persona, "a")
    _pass(persona, lived=200.0)
    _damage(persona, "metadata_json", "memory_type = 'grief_event'")
    _grieving(persona, "b")
    assert _pass(persona, lived=200.0)["closed"] == 1
    with sqlite3.connect(persona / "memories.db") as db:
        assert db.execute("SELECT count(*) FROM memories WHERE memory_type = 'grief_event'").fetchone() == (2,)
    db.close()


def test_with_the_forgotten_memories_unreadable_nothing_closes(persona: Path) -> None:
    """Whether an arc lost a memory is written there: closed without it, the arc would never grieve (D23, D25)."""
    from brain.forgetting.graveyard import GRAVEYARD_FILENAME

    kept, gone = _memory(persona, love=9.0), _memory(persona, love=9.0)
    _hold(persona, _arc("lost", kept, gone, age=100.0))
    _forget(persona, gone)
    grave = persona / GRAVEYARD_FILENAME
    readable = grave.read_bytes()
    grave.unlink()
    grave.mkdir()  # a read of it fails on every system
    assert _pass(persona, lived=200.0)["closed"] == 0
    grave.rmdir()
    grave.write_bytes(readable)
    assert _pass(persona, lived=200.0)["closed"] == 1 and "arc_close" in _grief(persona)


def test_checking_the_members_of_an_open_arc_is_not_a_recall(persona: Path) -> None:
    from brain.forgetting import graveyard
    from brain.forgetting.salience import SalienceInputs

    memory_id = _memory(persona, love=8.0)
    store = MemoryStore(persona / "memories.db")
    try:
        graveyard.append(
            persona, memory=store.get(memory_id, bump=False), salience_at_drop=0.1, lived_age_hours=1.0, reason="test",
            inputs=SalienceInputs(emotion=0.8, hebbian=0.0, recall=0.0, soul=0.0, freshness=0.0),
        )
        _hold(persona, _arc("a", memory_id))
        _pass(persona)
        assert store.get(memory_id, bump=False).recall_count == 0.0
    finally:
        store.close()


# --- a pass that failed halfway -----------------------------------------------------------------


def test_a_pass_that_failed_before_its_log_write_leaves_no_trace_and_is_run_again(persona: Path) -> None:
    def explode(_dir: Path, *, opened_at_iso: str) -> list:
        raise RuntimeError("the candidate sweep broke")

    moment = _Moment("dream", ("m1",))
    with pytest.raises(RuntimeError):
        _pass(persona, [moment], candidate_pool=explode)
    assert _events(persona, "arc_opened") == [] and _open(persona) == []

    _pass(persona, [moment])
    assert [a.title for a in _open(persona)] == ["dream"] and len(_events(persona, "arc_opened")) == 1


def test_a_moment_at_the_very_time_of_the_pass_is_taken(persona: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The cursor moves to that time, so the next pass would skip it."""
    monkeypatch.setattr(nm, "_now_iso", lambda: _LATER)
    _pass(persona, [_Moment("now", ("m1",), ts_iso=_LATER)])
    assert [a.title for a in _open(persona)] == ["now"]


def test_a_moment_dated_later_than_the_pass_waits_for_the_clock(persona: Path) -> None:
    """From a clock that ran ahead. Taken early it would stay after the cursor, and open an arc again and again."""
    ahead = (datetime.now(UTC) + timedelta(hours=5)).isoformat()
    result = _pass(persona, [_Moment("ahead", ("m1",), ts_iso=ahead), _Moment("now", ("m2",))])
    assert [a.title for a in _open(persona)] == ["now"] and result["moments_taken"] == 1


def test_a_pass_that_failed_after_closing_an_arc_grieves_it_once(persona: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    later = _memory(persona, love=8.0)
    _pass(persona, [_Moment("dream", ("m1",)), _Moment("again", ("m1", later))], lived=100.0)
    with monkeypatch.context() as patch:
        patch.setattr(nm, "save_state", lambda *_a: (_ for _ in ()).throw(OSError("disk full")))
        with pytest.raises(OSError):
            _pass(persona, lived=200.0)

    state = load_or_recover(persona)
    assert state.open == {}
    assert [(a.max_member_emotion_normalised, a.dominant_non_grief_emotion) for a in state.recently_closed] == [(0.8, ("love", 8.0))]
    assert _pass(persona, lived=300.0)["closed"] == 0 and _grief(persona) == ["arc_close"]


def test_the_forgotten_memories_are_read_once_a_pass_however_many_arcs_are_open(
    persona: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The file grows for ever, and since #676 every open arc is weighed at every pass."""
    from brain.forgetting import graveyard

    MemoryStore(persona / "memories.db").close()
    reads: list[Path] = []
    real = graveyard.read_all
    monkeypatch.setattr(graveyard, "read_all", lambda directory: reads.append(directory) or real(directory))
    _pass(persona, [_Moment(f"title {i}", (f"m{i}",), ref=f"dreams.log.jsonl:{i}") for i in range(5)])
    assert len(load_or_recover(persona).open) == 5
    assert reads == [persona]


def test_an_extension_logs_the_lived_age_it_joined_at(persona: Path) -> None:
    _hold(persona, _arc("held", "s1"))
    _pass(persona, [_Moment("x", ("s1", "n1"))])
    assert [(e["memory_id"], e["lived_age_hours"]) for e in _events(persona, "member_added")] == [("n1", 500.0)]
