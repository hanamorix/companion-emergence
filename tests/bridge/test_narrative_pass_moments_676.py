"""#676: narrative arcs open from the dream, growth and soul moments felt time reads.

The supervisor's pass against real log rows (C5-C7, C9, C12), then the whole path in the live order (C14): a heartbeat
dreams, its felt tick labels the dream, the arcs pass opens an arc, the arc weighs on felt time, and it closes with grief.
Temp persona dirs only.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import sqlite3
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import MagicMock

import pytest

import brain.bridge.supervisor as sup
import brain.narrative_memory as narrative_memory
import brain.narrative_memory.state as narrative_state
from brain.felt_time.state import Anchor, FeltTimeState
from brain.felt_time.state import load_or_recover as load_felt
from brain.felt_time.state import persist as save_felt
from brain.growth.log import GrowthLogEvent, append_growth_event
from brain.memory.store import Memory, MemoryStore
from brain.narrative_memory.arc import Arc, ArcMember
from brain.narrative_memory.state import STATE_FILENAME, ArcsState, load_or_recover, save_state
from brain.soul.audit import append_audit_entry
from brain.soul.review import Decision
from tests.bridge.test_felt_time_moments_through_path_676 import (
    _dream_text,
    _heartbeat,
    _make_dream_due,
    persona,  # noqa: F401 - the live-order persona fixture
)

_CURSOR = "2026-12-20T10:00:00+00:00"
_AT = "2026-12-20T11:00:00.000000Z"


def _arcs_pass(persona_dir: Path) -> None:
    sup._run_narrative_memory_pass(persona_dir, provider=MagicMock(), event_bus=MagicMock())


def _open(persona_dir: Path) -> list[Arc]:
    return list(load_or_recover(persona_dir).open.values())


def _members(arc: Arc) -> list[str]:
    return [m.memory_id for m in arc.members]


def _memory(persona_dir: Path, content: str = "tea in the garden", **emotions: float) -> str:
    store = MemoryStore(persona_dir / "memories.db")
    try:
        memory = Memory.create_new(content=content, memory_type="event", domain="us", emotions=emotions)
        store.create(memory)
        return memory.id
    finally:
        store.close()


def _recalls(persona_dir: Path, memory_id: str) -> float:
    store = MemoryStore(persona_dir / "memories.db")
    try:
        return store.get(memory_id, bump=False).recall_count
    finally:
        store.close()


def _dream(persona_dir: Path, **row: object) -> None:
    row = {"timestamp": _AT, "seed_id": "m1", "neighbour_ids": [], "provider": "fake", **row}
    with (persona_dir / "dreams.log.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")


def _felt_dream(persona_dir: Path, label: str, *, ref: str = "dreams.log.jsonl:1", ts: str = _AT) -> None:
    anchor = Anchor(type="dream", ts=ts, label=label, source_ref=ref)
    save_felt(FeltTimeState(lived_age_hours=500.0, last_tick_ts=_CURSOR, anchors={"dream": anchor}), persona_dir)


@pytest.fixture
def ready(tmp_path: Path) -> Path:
    """A persona whose cutover pass has run and whose lived age is known."""
    save_felt(FeltTimeState(lived_age_hours=500.0, last_tick_ts=_CURSOR), tmp_path)
    save_state(tmp_path, ArcsState(last_pass_ts_iso=_CURSOR, anchor_cursor_iso=_CURSOR))
    return tmp_path


# --- titles and seeds ---------------------------------------------------------------------------


def test_a_dream_titles_its_arc_from_its_memory_without_a_recall(ready: Path) -> None:
    dream_id = _memory(ready, "DREAM: the river ran uphill")
    _dream(ready, seed_id="m1", neighbour_ids=["m2", 7, "m1"], dream_id=dream_id)
    _arcs_pass(ready)
    (arc,) = _open(ready)
    assert arc.title == "the river ran uphill" and _members(arc) == ["m1", "m2", dream_id]
    assert (arc.seed_anchor_type, arc.seed_anchor_ref, arc.lived_age_at_open) == ("dream", "dreams.log.jsonl:1", 500.0)
    assert _recalls(ready, dream_id) == 0.0


def test_a_dream_not_in_the_store_takes_felt_times_label_for_that_row_only(ready: Path, caplog) -> None:
    """A pending dream, or one deduplication dropped (its id then never resolves; the pass still runs)."""
    _dream(ready, seed_id="m1", dream_id="gone")
    _dream(ready, seed_id="m2", dream_id="gone too", timestamp="2026-12-20T12:00:00Z")
    _felt_dream(ready, "the long stair", ref="dreams.log.jsonl:2", ts="2026-12-20T12:00:00Z")
    with caplog.at_level(logging.INFO, logger="brain.narrative_memory"):
        _arcs_pass(ready)
    assert [(a.title, _members(a)) for a in _open(ready)] == [("the long stair", ["m2", "gone too"])]
    assert any("felt-time titles=1" in r.getMessage() for r in caplog.records)
    assert not any("the long stair" in r.getMessage() for r in caplog.records), "no dream text in the log"
    _arcs_pass(ready)
    assert len(_open(ready)) == 1


@pytest.mark.parametrize("felt", [("dreams.log.jsonl:9", _AT), ("dreams.log.jsonl:1", "2026-12-20T12:00:00Z")])
def test_a_dream_with_no_label_opens_nothing_and_still_feeds_an_open_arc(ready: Path, felt: tuple[str, str]) -> None:
    _felt_dream(ready, "another night", ref=felt[0], ts=felt[1])
    held = ArcMember("m1", _CURSOR, 499.0, 0.0)
    arc = Arc(
        id="arc_1", state="open", seed_anchor_type="soul", seed_anchor_ref="soul_audit.jsonl:1", seed_memory_ids=("m1",),
        title="tea", opened_at_iso=_CURSOR, lived_age_at_open=499.0, last_extended_at_iso=_CURSOR, closed_at_iso=None,
        lived_age_at_close=None, members=(held,),
    )
    now = datetime.now(UTC).isoformat()
    save_state(ready, ArcsState(open={"arc_1": arc}, last_pass_ts_iso=now, anchor_cursor_iso=_CURSOR))
    _dream(ready, seed_id="m5", dream_id="gone")
    _dream(ready, seed_id="m1", dream_id="gone too")
    _arcs_pass(ready)
    assert [(a.title, _members(a)) for a in _open(ready)] == [("tea", ["m1", "gone too"])]
    assert load_or_recover(ready).anchor_cursor_iso > now


def _growth(persona_dir: Path, type_: str, name: str, seeds: tuple[str, ...], at: datetime | None = None) -> None:
    event = GrowthLogEvent(at or datetime.now(UTC), type_, name, "d", None, "r", seeds, 0.9, None)
    append_growth_event(persona_dir / "emotion_growth.log.jsonl", event)


def _soul(persona_dir: Path, text: str, seeds: list[str], *, crystallization_id: str | None = "cr") -> None:
    decision = Decision(candidate_id="c1", decision="accept", confidence=8, reasoning="r")
    append_audit_entry(
        persona_dir, decision, {"text": text, "memory_id": seeds[0] if seeds else None}, ["we sat in the garden"], "calm",
        crystallization_id=crystallization_id, dry_run=False, related_memory_ids=seeds[1:],
    )


def test_growth_and_soul_rows_from_their_writers_open_arcs(ready: Path) -> None:
    _growth(ready, "emotion_added", "tenderness", ("g1", "g2"))
    _growth(ready, "arc_pruned_by_brain", "pruned", ("g3",))
    _soul(ready, "the kitchen light", ["s1", "s2"])
    _soul(ready, "names no memory", [])
    _soul(ready, "deferred", ["s3"], crystallization_id=None)
    _arcs_pass(ready)
    assert [(a.seed_anchor_type, a.title, _members(a)) for a in _open(ready)] == [
        ("growth", "tenderness", ["g1", "g2"]), ("soul", "the kitchen light", ["s1", "s2"]),
    ]


def test_wherever_a_pass_dies_the_next_one_ends_with_the_same_arcs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Every write to the arc log and the state fails in turn, before and after it reached the disk. Two feelings of one
    growth tick share their time (and a memory), and the second also belongs to an arc that is already open."""
    append = narrative_state.append_jsonl
    save = narrative_memory.save_state

    def run(folder: Path, fail_at: int | None, *, after: bool) -> tuple[int, dict[str, list[str]], int]:
        folder.mkdir()
        save_felt(FeltTimeState(lived_age_hours=500.0, last_tick_ts=_CURSOR), folder)
        later = _memory(folder, love=9.0)
        held, stale = (
            Arc(
                id=name, state="open", seed_anchor_type="soul", seed_anchor_ref=name, seed_memory_ids=(f"{name}1",), title=name,
                opened_at_iso=_CURSOR, lived_age_at_open=age, last_extended_at_iso=_CURSOR, closed_at_iso=None,
                lived_age_at_close=None, members=(ArcMember(f"{name}1", _CURSOR, age, 0.0), *more),
            )
            for name, age, more in (("held", 499.0, ()), ("stale", 100.0, (ArcMember(later, _CURSOR, 100.0, 0.0),)))
        )
        save_state(folder, ArcsState(open={"held": held, "stale": stale}, last_pass_ts_iso=_CURSOR, anchor_cursor_iso=_CURSOR))
        for arc in (held, stale):
            narrative_state.append_event(folder, {
                "event": "arc_opened", "arc_id": arc.id, "seed_anchor_type": "soul", "seed_anchor_ref": arc.id,
                "seed_memory_ids": list(arc.seed_memory_ids), "title": arc.title, "ts_iso": _CURSOR,
                "lived_age_hours": arc.lived_age_at_open,
            })
        narrative_state.append_event(folder, {
            "event": "member_added", "arc_id": "stale", "memory_id": later, "ts_iso": _CURSOR, "lived_age_hours": 100.0,
        })
        at = datetime(2026, 12, 20, 11, tzinfo=UTC)
        _growth(folder, "emotion_added", "stillness", ("a", "b"), at)
        _growth(folder, "emotion_added", "tide", ("held1", "a"), at)
        _growth(folder, "emotion_added", "drift", ("c",), at)
        writes = 0

        def failing(real):  # noqa: ANN001, ANN202
            def write(*args, **kwargs):  # noqa: ANN002, ANN003, ANN202
                nonlocal writes
                writes += 1
                if writes == fail_at and not after:
                    raise OSError("disk full")
                out = real(*args, **kwargs)
                if writes == fail_at:
                    raise OSError("killed")
                return out
            return write

        with monkeypatch.context() as patch:
            patch.setattr(narrative_state, "append_jsonl", failing(append))
            patch.setattr(narrative_memory, "save_state", failing(save))
            try:
                _arcs_pass(folder)
            except OSError:
                pass
        for _ in range(3):
            _arcs_pass(folder)
        return writes, {a.title: _members(a) for a in _open(folder)}, len(_grief(folder))

    writes, whole, grief = run(tmp_path / "whole", None, after=False)
    assert whole == {"held": ["held1", "a"], "stillness": ["a", "b"], "drift": ["c"]} and grief == 1
    assert writes == 3, "the moments in one write, the close, the state"
    for after in (False, True):
        for n in range(1, writes + 1):
            _, arcs, grieved = run(tmp_path / f"{after}-{n}", n, after=after)
            assert arcs == whole, f"write {n}, {'after' if after else 'before'} it"
            assert grieved == 1, (n, after)  # the grief is written before the close (#953)


def test_an_older_dream_is_not_looked_up(ready: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    looked_up: list[str] = []
    real = MemoryStore.get
    monkeypatch.setattr(MemoryStore, "get", lambda self, mid, **kw: looked_up.append(mid) or real(self, mid, **kw))
    _dream(ready, dream_id="old", timestamp="2026-12-19T10:00:00Z")
    _dream(ready, dream_id="new")
    _arcs_pass(ready)
    assert "new" in looked_up and "old" not in looked_up


# --- what cannot be read ------------------------------------------------------------------------


@pytest.mark.skipif(os.name == "nt" or (hasattr(os, "geteuid") and os.geteuid() == 0), reason="needs a file mode that denies the owner")
def test_an_unreadable_moment_log_fails_the_pass_and_loses_no_moment(ready: Path) -> None:
    _dream(ready, dream_id=_memory(ready, "DREAM: the long stair"))
    before = (ready / STATE_FILENAME).read_bytes()
    log = ready / "dreams.log.jsonl"
    log.chmod(0)
    try:
        with pytest.raises(OSError):
            _arcs_pass(ready)
        assert (ready / STATE_FILENAME).read_bytes() == before
    finally:
        log.chmod(0o600)
    _arcs_pass(ready)
    assert [a.title for a in _open(ready)] == ["the long stair"]


def test_with_the_store_down_the_pass_still_takes_moments(ready: Path, monkeypatch: pytest.MonkeyPatch, caplog) -> None:
    seed = _memory(ready, love=9.0)
    _dream(ready, seed_id=seed, dream_id="pending")
    _growth(ready, "emotion_added", "longing", (seed, "later"), datetime(2026, 12, 20, 11, 30, tzinfo=UTC))  # it grows
    _felt_dream(ready, "the long stair")

    def down(*_args: object, **_kwargs: object) -> None:
        raise OSError("disk")

    with monkeypatch.context() as patch, caplog.at_level(logging.WARNING, logger="brain.bridge.supervisor"):
        patch.setattr(sup, "MemoryStore", down)
        _arcs_pass(ready)
    (arc,) = _open(ready)
    assert arc.title == "the long stair" and arc.max_member_emotion_normalised == 0.0
    assert any("memories.db" in r.getMessage() for r in caplog.records)

    save_felt(FeltTimeState(lived_age_hours=600.0, last_tick_ts=_CURSOR), ready)
    with monkeypatch.context() as patch:
        patch.setattr(sup, "MemoryStore", down)
        _arcs_pass(ready)
    assert len(_open(ready)) == 1, "nothing closes while its feelings cannot be read"
    _arcs_pass(ready)
    assert _open(ready) == [] and [g for g, _ in _grief(ready)] == ["arc_close"]


@pytest.mark.no_base_failure(reason="pins the unchanged half of the pass: an existing open arc is still closed when stale")
def test_the_pass_still_closes_a_stale_open_arc(tmp_path: Path) -> None:
    memory_id = _memory(tmp_path)
    save_felt(FeltTimeState(lived_age_hours=500.0, last_tick_ts=datetime.now(UTC).isoformat()), tmp_path)
    opened = "2026-08-01T10:00:00+00:00"
    arc = Arc(
        id="arc_1", state="open", seed_anchor_type="dream", seed_anchor_ref="dreams.log.jsonl:1",
        seed_memory_ids=(memory_id,), title="tea", opened_at_iso=opened, lived_age_at_open=100.0,
        last_extended_at_iso=opened, closed_at_iso=None, lived_age_at_close=None,
        members=(ArcMember(memory_id, opened, 100.0, 0.9),),
    )
    save_state(tmp_path, ArcsState(open={"arc_1": arc}, last_pass_ts_iso=datetime.now(UTC).isoformat()))
    _arcs_pass(tmp_path)
    assert _open(tmp_path) == []


@pytest.mark.parametrize("damaged", ["a memory", "a grief memory"])
def test_a_damaged_memory_newer_than_an_open_arc_does_not_stop_the_pass(tmp_path: Path, damaged: str) -> None:
    """The pass reads every memory made since the oldest arc opened: one with damaged text failed all of it (#992)."""
    save_felt(FeltTimeState(lived_age_hours=500.0, last_tick_ts=datetime.now(UTC).isoformat()), tmp_path)
    _memory(tmp_path)
    kind, column = ("event", "content") if damaged == "a memory" else ("grief_event", "metadata_json")
    with contextlib.closing(sqlite3.connect(tmp_path / "memories.db")) as db, db:
        db.execute(f"UPDATE memories SET memory_type = ?, {column} = CAST(x'7bff7d' AS TEXT)", (kind,))
    lost, opened = _memory(tmp_path, love=9.0), "2026-12-01T00:00:00+00:00"
    arc = Arc(
        id="stale", state="open", seed_anchor_type="dream", seed_anchor_ref="dreams.log.jsonl:1", seed_memory_ids=("gone",),
        title="tea", opened_at_iso=opened, lived_age_at_open=100.0, last_extended_at_iso=opened, closed_at_iso=None,
        lived_age_at_close=None, members=(ArcMember("gone", opened, 100.0, 0.0), ArcMember(lost, opened, 100.0, 0.0)),
    )
    save_state(tmp_path, ArcsState(open={"stale": arc}, last_pass_ts_iso=datetime.now(UTC).isoformat()))
    _arcs_pass(tmp_path)
    assert _open(tmp_path) == []


# --- the whole path, in the live order ----------------------------------------------------------


def _grief(persona_dir: Path) -> list[tuple[str, str]]:
    store = MemoryStore(persona_dir / "memories.db")
    try:
        return [(m.metadata["grief_subtype"], m.content) for m in store.list_by_type("grief_event")]
    finally:
        store.close()


def _live_on(persona_dir: Path, hours: float) -> None:
    felt, _ = load_felt(persona_dir)
    felt.lived_age_hours += hours
    save_felt(felt, persona_dir)


@pytest.mark.parametrize("dream_is", ["pending", "promoted"])
def test_a_dream_becomes_an_arc_weighs_on_time_and_is_grieved(persona: Path, dream_is: str) -> None:  # noqa: F811
    _heartbeat(persona)
    _arcs_pass(persona)  # the first pass takes nothing: what is logged already is history
    assert load_or_recover(persona).anchor_cursor_iso is not None and _open(persona) == []

    _make_dream_due(persona)
    _heartbeat(persona)  # dreams, and its felt tick labels the dream
    dream_id, content = _dream_text(persona)
    label = content.removeprefix("DREAM: ")
    if dream_is == "promoted":
        _heartbeat(persona)  # the next heartbeat commits the dream to memories.db
        _growth(persona, "emotion_added", "tenderness", ("g1",))
        _soul(persona, "the kitchen light", ["s1"])
        felt, _ = load_felt(persona)
        felt.anchors["dream"] = replace(felt.anchors["dream"], label="not this one")
        save_felt(felt, persona)
    store = MemoryStore(persona / "memories.db")
    try:
        assert (store.get(dream_id, bump=False) is None) == (dream_is == "pending")
        (seed,) = [m.id for m in store.list_by_type("conversation")]
    finally:
        store.close()
    _arcs_pass(persona)

    arcs = {a.seed_anchor_type: a for a in _open(persona)}
    assert set(arcs) == ({"dream"} if dream_is == "pending" else {"dream", "growth", "soul"})
    arc = arcs["dream"]
    assert _members(arc) == [seed, dream_id] and arc.max_member_emotion_normalised >= 0.9
    assert arc.title and label.replace("\n", " ").startswith(arc.title.removesuffix("…"))

    _live_on(persona, 24.0)
    assert sup._derive_intensity_drivers(persona, 0, 900.0).narrative_weight > 0.0
    _heartbeat(persona)
    from brain.chat.prompt import _build_felt_time_block

    block = _build_felt_time_block(persona)
    shown = f'open thread: "{arc.title[:30]}' if dream_is == "pending" else '"the kitchen light" since'  # it shows the newest two
    assert shown in block

    _growth(persona, "emotion_added", "longing", (seed, _memory(persona, love=9.0)))  # it grows, so there is something to lose
    _arcs_pass(persona)
    assert len(_members({a.title: a for a in _open(persona)}[arc.title])) == 3
    _live_on(persona, 72.0)
    _arcs_pass(persona)
    assert _open(persona) == []
    assert ("arc_close" in {g for g, _ in _grief(persona)}) and any(arc.title in text for _, text in _grief(persona))
