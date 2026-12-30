"""#676: felt-time anchors from the real writers.

Criteria C1-C18 live in the guarded-change run for this change; each test names the
criterion it covers. Every test uses a temp persona dir; the live persona is never read.
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest

# A negative case: main reads none of the real moment logs, so it takes no row at all and
# passes these for the wrong reason. Each carries a named mutant instead (the build's mutant record).
_NEGATIVE_ON_BASE = (
    "negative case: main reads none of the real moment logs, so it passes for the wrong reason; a named mutant of the rule makes it fail (#676 criteria)"
)


def _growth(persona_dir: Path, type_: str, name: str, when: datetime) -> None:
    """One row written by the real growth writer."""
    from brain.growth.log import GrowthLogEvent, append_growth_event

    append_growth_event(
        persona_dir / "emotion_growth.log.jsonl",
        GrowthLogEvent(
            timestamp=when,
            type=type_,
            name=name,
            description="d",
            decay_half_life_days=None,
            reason="r",
            evidence_memory_ids=(),
            score=0.5,
            relational_context=None,
        ),
    )


def test_growth_added_rows_become_the_growth_anchor_labelled_by_name(tmp_path):
    """C1 (positive half): emotion_added and arc_added rows count, labelled by `name`."""
    from brain.felt_time.anchors import extract_all

    _growth(tmp_path, "emotion_added", "tenderness", datetime(2026, 5, 1, 8, tzinfo=UTC))
    _growth(tmp_path, "arc_added", "the long winter", datetime(2026, 5, 2, 8, tzinfo=UTC))
    got = [(a.type, a.label, a.ts) for a in extract_all(tmp_path) if a.type == "growth"]
    assert got == [
        ("growth", "tenderness", "2026-05-01T08:00:00Z"),
        ("growth", "the long winter", "2026-05-02T08:00:00Z"),
    ]


def test_a_pruned_growth_row_never_becomes_the_growth_anchor(tmp_path):
    """C1 (negative half): `arc_pruned_by_brain` records a loss, not a moment.
    Mutant: drop the `_added` filter."""
    from brain.felt_time.anchors import extract_all

    _growth(tmp_path, "emotion_added", "tenderness", datetime(2026, 5, 1, 8, tzinfo=UTC))
    _growth(tmp_path, "arc_pruned_by_brain", "the long winter", datetime(2026, 5, 3, 8, tzinfo=UTC))
    assert [a.label for a in extract_all(tmp_path) if a.type == "growth"] == ["tenderness"]


def _soul(
    persona_dir: Path, *, cid: object, dry_run: object = False, text: str = "the kitchen light", at: str | None = None
) -> None:
    """One row written by the real soul audit writer; `dry_run=...` (Ellipsis) drops the key,
    as a hand-written legacy row would. `at` replaces the writer's stamp (the current time),
    which a tick at a fixed earlier time would take for a clock that ran ahead (#1025)."""
    import json

    from brain.soul.audit import append_audit_entry
    from brain.soul.review import Decision

    append_audit_entry(
        persona_dir,
        Decision(candidate_id="c1", decision="accept", confidence=8, reasoning="r"),
        {"text": text},
        [],
        "calm",
        crystallization_id=cid,  # type: ignore[arg-type]
        dry_run=bool(dry_run) if dry_run is not ... else False,
    )
    if dry_run is ... or at is not None:
        path = persona_dir / "soul_audit.jsonl"
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        if dry_run is ...:
            rows[-1].pop("dry_run")
        rows[-1]["ts"] = at or rows[-1]["ts"]
        path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def test_a_crystallised_soul_row_becomes_the_soul_anchor_labelled_by_candidate_text(tmp_path):
    """C2 (positive): a non-empty string crystallization_id and dry_run false count."""
    from brain.felt_time.anchors import extract_all

    _soul(tmp_path, cid="cr-1", text="the kitchen light")
    got = [a for a in extract_all(tmp_path) if a.type == "soul"]
    assert [a.label for a in got] == ["the kitchen light"]
    assert got[0].source_ref == "soul_audit.jsonl:1"


@pytest.mark.no_base_failure(reason=_NEGATIVE_ON_BASE)
@pytest.mark.parametrize(
    "case",
    [
        {"cid": None},
        {"cid": ""},
        {"cid": "cr-1", "dry_run": True},
        {"cid": "cr-1", "dry_run": ...},
        {"cid": "cr-1", "text": ""},
    ],
    ids=["no-id", "empty-id", "dry-run", "dry-run-missing", "empty-text"],
)
def test_a_soul_row_that_did_not_crystallise_never_becomes_the_soul_anchor(tmp_path, case):
    """C2 (negatives): no id, an empty id, a dry run, a row with no dry_run key, or an empty
    candidate_text never count. Mutants: drop each predicate clause."""
    from brain.felt_time.anchors import extract_all

    _soul(tmp_path, **case)
    assert [a for a in extract_all(tmp_path) if a.type == "soul"] == []


def _dream_row(persona_dir: Path, ts: str, dream_id: object = "m-1") -> None:
    """A row in the shape `DreamEngine._log` writes (no label: the text lives in memories.db)."""
    import json

    row = {"timestamp": ts, "seed_id": "s", "neighbour_ids": [], "provider": "fake"}
    if dream_id is not ...:
        row["dream_id"] = dream_id
    with (persona_dir / "dreams.log.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")


def test_a_dream_row_counts_unlabelled_and_carries_its_dream_id_unpersisted(tmp_path):
    """Step 2 (D5, D16): extract_all stays pure: a dream anchor leaves it with an empty label,
    and its dream_id travels in a side mapping keyed by source_ref, not on the Anchor."""
    from brain.felt_time.anchors import extract_all, extract_all_with_meta

    _dream_row(tmp_path, "2026-05-31T20:00:00.5Z", dream_id="m-7")
    anchors, meta = extract_all_with_meta(tmp_path)
    dreams = [a for a in anchors if a.type == "dream"]
    assert [(a.label, a.ts, a.source_ref) for a in dreams] == [("", "2026-05-31T20:00:00.5Z", "dreams.log.jsonl:1")]
    assert meta.dream_ids == {"dreams.log.jsonl:1": "m-7"}
    assert extract_all(tmp_path) == anchors


def test_rows_order_by_parsed_time_across_z_and_offset_forms(tmp_path):
    """C7a: a `Z` dream with no fraction and a `+00:00` row half a second later in the same
    second. As text the `Z` sorts last ('Z' > '.'); by parsed time the offset row is newer.
    Mutant: sort by text."""
    from brain.felt_time.anchors import extract_all

    _dream_row(tmp_path, "2026-05-01T08:00:00Z")
    _dream_row(tmp_path, "2026-05-01T08:00:00.500000+00:00", dream_id="m-2")
    assert [a.source_ref for a in extract_all(tmp_path)] == ["dreams.log.jsonl:1", "dreams.log.jsonl:2"]


def test_scan_since_compares_parsed_times_for_mixed_stamp_forms(tmp_path):
    """C7g: half a second after a `Z` since-stamp is newer, though as text it sorts earlier.
    Mutant: string compare."""
    from brain.felt_time.anchors import scan_since

    _dream_row(tmp_path, "2026-05-01T08:00:00.500000+00:00")
    _dream_row(tmp_path, "2026-05-01T07:59:59+00:00", dream_id="m-2")
    assert [a.source_ref for a in scan_since(tmp_path, "2026-05-01T08:00:00Z")] == ["dreams.log.jsonl:1"]


def test_a_row_with_no_timezone_is_skipped(tmp_path):
    """C7b: a naive stamp is a damaged row, skipped (D10). Mutant: accept naive times."""
    from brain.felt_time.anchors import extract_all

    _dream_row(tmp_path, "2026-05-01T08:00:00")
    _dream_row(tmp_path, "2026-05-01T07:00:00Z", dream_id="m-2")
    assert [a.source_ref for a in extract_all(tmp_path)] == ["dreams.log.jsonl:2"]


def test_an_unparseable_arc_row_before_a_good_one_keeps_the_good_rows_position(tmp_path):
    """C7f: #385's arc fold reads the log position in source_ref, so the index counts every
    row the reader yields, before any time check. Mutant: index after skips."""
    import json

    from brain.felt_time.anchors import extract_all

    rows = [
        {"event": "arc_opened", "title": "broken", "ts_iso": "yesterday-ish"},
        {"event": "arc_opened", "title": "the move", "ts_iso": "2026-05-20T10:00:00+00:00"},
    ]
    (tmp_path / "arcs.log.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    assert [(a.label, a.source_ref) for a in extract_all(tmp_path)] == [("the move", "arcs.log.jsonl:2")]


# --- the tick rule (plan step 3) ---------------------------------------------------------

_T0 = "2026-10-01T10:00:00+00:00"  # the saved state's last tick


def _ctx(now_iso: str, *, heartbeats: int = 1, turns: int = 0):
    from brain.felt_time import TickContext
    from brain.felt_time.lived_age import IntensityDrivers

    return TickContext(
        now_iso=now_iso,
        heartbeats_in_tick=heartbeats,
        chat_turns_in_tick=turns,
        reflex_firings_in_tick=0,
        wall_clock_s_in_tick=900.0,
        drivers=IntensityDrivers(),
    )


def _saved(persona_dir: Path, *, anchors: dict | None = None, last_tick: str | None = _T0):
    """Persist a saved state with busy counters (so a restart is visible) and the given anchors."""
    from brain.felt_time.state import FeltTimeState, PressureCounters, persist

    state = FeltTimeState(
        lived_age_hours=500.0,
        anchors=anchors or {},
        pressure=PressureCounters(heartbeats=40, chat_turns=3, reflex_firings=1, wall_clock_s=36000.0),
        last_tick_ts=last_tick,
        first_tick_ts="2026-09-01T10:00:00+00:00" if last_tick else None,
    )
    persist(state, persona_dir)
    return state


def _old_growth_anchor():
    from brain.felt_time.state import Anchor

    return Anchor("growth", "2026-09-10T08:00:00Z", "an older growth", "emotion_growth.log.jsonl:1")


def test_older_history_fills_each_type_without_a_restart_and_a_second_tick_changes_nothing(tmp_path):
    """C5a (D7, D12): rows from before the last tick become the anchors on the next tick, but
    do not restart the stretch; ticking again changes nothing."""
    from brain.felt_time import FeltTime

    _growth(tmp_path, "emotion_added", "an older growth", datetime(2026, 9, 10, 8, tzinfo=UTC))
    _growth(tmp_path, "emotion_added", "tenderness", datetime(2026, 9, 20, 8, tzinfo=UTC))
    _dream_row(tmp_path, "2026-09-25T03:00:00Z")
    saved = _saved(tmp_path, anchors={"growth": _old_growth_anchor()})

    ft = FeltTime(persona_dir=tmp_path)
    ft.tick(_ctx("2026-10-01T10:15:00+00:00"))
    state = ft.get_state()
    assert state.anchors["growth"].label == "tenderness"
    assert state.anchors["dream"].ts == "2026-09-25T03:00:00Z"
    assert state.pressure.heartbeats == saved.pressure.heartbeats + 1  # not restarted

    ft.tick(_ctx("2026-10-01T10:30:00+00:00"))
    assert ft.get_state().anchors == state.anchors
    assert ft.get_state().pressure.heartbeats == saved.pressure.heartbeats + 2


def test_the_tick_that_first_fills_her_anchors_restarts_the_stretch_once(tmp_path):
    """C9a (D25): her saved counters were never reset, so the tick on which a dream, growth
    or soul anchor first appears restarts the stretch, even for rows older than the last
    tick; the next tick accumulates again. Mutant: drop the first-fill restart."""
    from brain.felt_time import FeltTime

    _growth(tmp_path, "emotion_added", "tenderness", datetime(2026, 9, 20, 8, tzinfo=UTC))
    _dream_row(tmp_path, "2026-09-25T03:00:00Z")  # both before the last tick: no D12 restart
    _saved(tmp_path, anchors={})

    ft = FeltTime(persona_dir=tmp_path)
    ft.tick(_ctx("2026-10-01T10:15:00+00:00"))
    assert set(ft.get_state().anchors) == {"growth", "dream"}
    assert ft.get_state().pressure.heartbeats == 0
    ft.tick(_ctx("2026-10-01T10:30:00+00:00"))
    assert ft.get_state().pressure.heartbeats == 1


def test_a_row_stamped_just_before_the_last_tick_is_taken_without_a_restart(tmp_path):
    """C5b (D7, D12): a row that arrived after the last tick read the logs, but is stamped
    half a second before it, is taken next tick and does not restart the stretch. The two
    stamps differ in form, so a text compare would call the row newer ('Z' > '.').
    Mutant: string-compare against the last tick."""
    from brain.felt_time import FeltTime

    last_tick = "2026-10-01T10:00:00.500000+00:00"
    _saved(tmp_path, anchors={"growth": _old_growth_anchor()}, last_tick=last_tick)
    _dream_row(tmp_path, "2026-10-01T10:00:00Z")

    ft = FeltTime(persona_dir=tmp_path)
    ft.tick(_ctx("2026-10-01T10:15:00+00:00"))
    assert ft.get_state().anchors["dream"].ts == "2026-10-01T10:00:00Z"
    assert ft.get_state().pressure.heartbeats == 41


def test_new_moments_after_the_last_tick_restart_the_stretch_once_and_only_on_that_tick(tmp_path):
    """C8a, C8b, C8d (D11, D12): a dream, growth and soul row stamped after the last tick
    restart the stretch, once. The soul row is stamped just after this tick's own now_iso
    (a row read in the now_iso-to-read window); it must not
    restart the stretch again on the next tick. Mutants: no restart; restart on any row
    after the last tick."""
    from brain.felt_time import FeltTime

    _saved(tmp_path, anchors={"growth": _old_growth_anchor()})
    _dream_row(tmp_path, "2026-10-01T10:05:00Z")
    _growth(tmp_path, "emotion_added", "tenderness", datetime(2026, 10, 1, 10, 6, tzinfo=UTC))
    _soul(tmp_path, cid="cr-1", at="2026-10-01T10:15:01+00:00")

    ft = FeltTime(persona_dir=tmp_path)
    ft.tick(_ctx("2026-10-01T10:15:00+00:00"))
    assert {t: a.label for t, a in ft.get_state().anchors.items()} == {
        "dream": "",
        "growth": "tenderness",
        "soul": "the kitchen light",
    }
    assert ft.get_state().pressure.heartbeats == 0
    ft.tick(_ctx("2026-10-01T10:30:00+00:00"))
    assert ft.get_state().pressure.heartbeats == 1


def test_on_equal_parsed_times_the_later_row_in_the_file_is_the_anchor(tmp_path):
    """C7c (D22): two dream rows naming one instant in two forms; the later row wins.
    Mutant: the earlier row wins a tie."""
    from brain.felt_time import FeltTime

    _saved(tmp_path, anchors={"growth": _old_growth_anchor()})
    _dream_row(tmp_path, "2026-09-25T03:00:00+00:00", dream_id="m-1")
    _dream_row(tmp_path, "2026-09-25T03:00:00Z", dream_id="m-2")
    ft = FeltTime(persona_dir=tmp_path)
    ft.tick(_ctx("2026-10-01T10:15:00+00:00"))
    assert ft.get_state().anchors["dream"].source_ref == "dreams.log.jsonl:2"


def test_a_stored_anchor_whose_ts_no_longer_parses_is_replaced_and_is_not_a_first_fill(tmp_path):
    """C7d, C9 note (D22, D25): a stored growth anchor with a damaged ts counts as absent, so
    an older real row replaces it next tick; she already held a moment, so no restart.
    Mutant: keep an unparseable stored anchor."""
    from brain.felt_time import FeltTime
    from brain.felt_time.state import Anchor

    damaged = Anchor("growth", "sometime in spring", "damaged", "emotion_growth.log.jsonl:9")
    _saved(tmp_path, anchors={"growth": damaged})
    _growth(tmp_path, "emotion_added", "tenderness", datetime(2026, 9, 20, 8, tzinfo=UTC))
    ft = FeltTime(persona_dir=tmp_path)
    ft.tick(_ctx("2026-10-01T10:15:00+00:00"))
    assert ft.get_state().anchors["growth"].label == "tenderness"
    assert ft.get_state().pressure.heartbeats == 41


def test_a_fresh_personas_first_tick_restarts_once_then_follows_the_last_tick_rule(tmp_path):
    """C9b (D12, D25): with no saved state there is no last tick, so D12 restarts nothing;
    the first fill restarts once. After that, only rows after the last tick restart it."""
    from brain.felt_time import FeltTime

    _dream_row(tmp_path, "2026-09-25T03:00:00Z")
    ft = FeltTime(persona_dir=tmp_path)
    ft.tick(_ctx("2026-10-01T10:00:00+00:00", heartbeats=5))
    assert ft.get_state().pressure.heartbeats == 0
    _growth(tmp_path, "emotion_added", "older than the tick", datetime(2026, 9, 30, 8, tzinfo=UTC))
    ft.tick(_ctx("2026-10-01T10:15:00+00:00"))
    assert ft.get_state().anchors["growth"].label == "older than the tick"
    assert ft.get_state().pressure.heartbeats == 1
    _growth(tmp_path, "emotion_added", "newer", datetime(2026, 10, 1, 10, 20, tzinfo=UTC))
    ft.tick(_ctx("2026-10-01T10:30:00+00:00"))
    assert ft.get_state().pressure.heartbeats == 0


# --- the dream label (plan step 4) -------------------------------------------------------


def _last_dream(persona_dir: Path, when: datetime, summary: str) -> None:
    """daemon_state.json's last_dream record, as the heartbeat writes it after a dream."""
    from brain.engines.daemon_state import DaemonFireEntry, DaemonState, save_daemon_state

    save_daemon_state(
        persona_dir,
        DaemonState(last_dream=DaemonFireEntry(when, "calm", 5, summary[:80], summary)),
    )


def _no_store(monkeypatch) -> list:
    """Record every MemoryStore construction (and refuse it); the test asserts the list is empty.
    Recorded, not only raised: the tick path's label lookup catches an open that raises."""
    import brain.memory.store as store_mod

    opened: list = []

    def boom(*a, **_k):
        opened.append(a[1:] if len(a) > 1 else a)
        raise AssertionError("felt time opened memories.db")

    monkeypatch.setattr(store_mod.MemoryStore, "__init__", boom)
    return opened


def test_a_current_last_dream_record_labels_the_dream_without_opening_the_store(tmp_path, monkeypatch):
    """C3a (D26, D24): when daemon_state's last_dream is at or after the newest dream row, its
    summary is the label, minus a leading `DREAM: `, and memories.db is never opened.
    Mutant: ignore daemon_state."""
    from brain.felt_time import FeltTime

    _saved(tmp_path, anchors={"growth": _old_growth_anchor()})
    _dream_row(tmp_path, "2026-10-01T10:05:00.100000Z")
    _last_dream(tmp_path, datetime(2026, 10, 1, 10, 5, 0, 200000, tzinfo=UTC), "DREAM: the boat came back")
    opened = _no_store(monkeypatch)
    ft = FeltTime(persona_dir=tmp_path)
    ft.tick(_ctx("2026-10-01T10:15:00+00:00"))
    assert ft.get_state().anchors["dream"].label == "the boat came back"
    assert opened == []


def _dream_memory(persona_dir: Path, content: str = "DREAM: the river ran uphill") -> str:
    """A committed dream memory in memories.db; returns its id."""
    from brain.memory.store import Memory, MemoryStore

    store = MemoryStore(persona_dir / "memories.db")
    try:
        mem = Memory.create_new(content=content, memory_type="dream", domain="us")
        store.create(mem)
        return mem.id
    finally:
        store.close()


def _recall_count(persona_dir: Path, memory_id: str) -> float:
    from brain.memory.store import MemoryStore

    store = MemoryStore(persona_dir / "memories.db")
    try:
        return store.get(memory_id, bump=False).recall_count
    finally:
        store.close()


def test_with_no_current_record_the_dream_memory_labels_the_dream_without_a_recall(tmp_path):
    """C3, C4e (D5, D20, D24, D26): no last_dream record at or after the row, so the label is
    the dream memory's content, read with bump=False (recall count unchanged), minus `DREAM: `.
    Mutant: never look the memory up."""
    from brain.felt_time import FeltTime

    _saved(tmp_path, anchors={"growth": _old_growth_anchor()})
    mid = _dream_memory(tmp_path)
    before = _recall_count(tmp_path, mid)
    _dream_row(tmp_path, "2026-10-01T10:05:00Z", dream_id=mid)
    _last_dream(tmp_path, datetime(2026, 10, 1, 9, 0, tzinfo=UTC), "an older dream (a CLI dream since)")
    ft = FeltTime(persona_dir=tmp_path)
    ft.tick(_ctx("2026-10-01T10:15:00+00:00"))
    assert ft.get_state().anchors["dream"].label == "the river ran uphill"
    assert _recall_count(tmp_path, mid) == before


def test_a_dream_row_with_no_dream_id_counts_unlabelled_and_opens_no_store(tmp_path, monkeypatch):
    """C4f (D6, D20): mutant: open the store without a dream_id."""
    from brain.felt_time import FeltTime

    _saved(tmp_path, anchors={"growth": _old_growth_anchor()})
    _dream_memory(tmp_path)
    _dream_row(tmp_path, "2026-10-01T10:05:00Z", dream_id=...)
    opened = _no_store(monkeypatch)
    ft = FeltTime(persona_dir=tmp_path)
    ft.tick(_ctx("2026-10-01T10:15:00+00:00"))
    assert ft.get_state().anchors["dream"].label == ""
    assert opened == []


def test_with_memories_db_absent_the_dream_counts_unlabelled_and_no_file_is_created(tmp_path):
    """C4c (D6, D20): a missing store is never created. Mutant: open the store unconditionally."""
    from brain.felt_time import FeltTime

    _saved(tmp_path, anchors={"growth": _old_growth_anchor()})
    _dream_row(tmp_path, "2026-10-01T10:05:00Z")
    ft = FeltTime(persona_dir=tmp_path)
    ft.tick(_ctx("2026-10-01T10:15:00+00:00"))
    assert ft.get_state().anchors["dream"].label == ""
    assert not (tmp_path / "memories.db").exists()


def test_a_dream_whose_memory_is_gone_keeps_an_empty_label(tmp_path):
    """C4a (D6, D23): a deleted (or deduplication-dropped) memory: `get` returns None, so the
    dream stays unlabelled, retried each tick while it is the newest."""
    from brain.felt_time import FeltTime

    _saved(tmp_path, anchors={"growth": _old_growth_anchor()})
    _dream_memory(tmp_path)  # memories.db exists, but holds a different memory
    _dream_row(tmp_path, "2026-10-01T10:05:00Z", dream_id="never-committed")
    ft = FeltTime(persona_dir=tmp_path)
    ft.tick(_ctx("2026-10-01T10:15:00+00:00"))
    ft.tick(_ctx("2026-10-01T10:30:00+00:00"))
    assert ft.get_state().anchors["dream"].label == ""


def test_an_unopenable_store_warns_and_the_label_fills_once_it_recovers(tmp_path, monkeypatch, caplog):
    """C4b (D6, D16, D23): with memories.db unopenable the dream is stored unlabelled and a
    warning is logged; once the store opens again, the next tick fills the label while the
    dream is still the newest, without restarting the stretch. Mutant: never retry."""
    import logging

    import brain.memory.store as store_mod
    import brain.utils.log_throttle as throttle
    from brain.felt_time import FeltTime

    monkeypatch.setattr(throttle, "_last", {})  # the warning is throttled; an earlier test may have used the key
    _saved(tmp_path, anchors={"growth": _old_growth_anchor()})
    mid = _dream_memory(tmp_path)
    _dream_row(tmp_path, "2026-10-01T10:05:00Z", dream_id=mid)
    real_init = store_mod.MemoryStore.__init__

    def locked(*_a, **_k):
        raise store_mod.sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(store_mod.MemoryStore, "__init__", locked)
    ft = FeltTime(persona_dir=tmp_path)
    with caplog.at_level(logging.WARNING, logger="brain.felt_time"):
        ft.tick(_ctx("2026-10-01T10:15:00+00:00"))
    assert ft.get_state().anchors["dream"].label == ""
    assert any("memories.db could not be opened" in r.getMessage() for r in caplog.records)
    after_take = ft.get_state().pressure

    monkeypatch.setattr(store_mod.MemoryStore, "__init__", real_init)
    ft.tick(_ctx("2026-10-01T10:30:00+00:00"))
    assert ft.get_state().anchors["dream"].label == "the river ran uphill"
    assert ft.get_state().pressure.heartbeats == after_take.heartbeats + 1


@pytest.mark.no_base_failure(reason=_NEGATIVE_ON_BASE)
def test_only_the_newest_dream_row_is_ever_looked_up(tmp_path):
    """C4d (D23): a dream is relabelled only while it is the newest row. Here the stored dream
    anchor (unlabelled) is newer than every row left in the log, e.g. after the active file
    rotated; the older row's memory exists, and its text must never become the stored
    anchor's label. Mutant: retry older dreams (drop the same-row check)."""
    from brain.felt_time import FeltTime
    from brain.felt_time.state import Anchor

    old_id = _dream_memory(tmp_path, "DREAM: the older one")
    _dream_row(tmp_path, "2026-09-25T03:00:00Z", dream_id=old_id)
    newer = Anchor("dream", "2026-09-30T03:00:00Z", "", "dreams.log.jsonl:7")
    _saved(tmp_path, anchors={"dream": newer})
    ft = FeltTime(persona_dir=tmp_path)
    ft.tick(_ctx("2026-10-01T10:15:00+00:00"))
    ft.tick(_ctx("2026-10-01T10:30:00+00:00"))
    assert ft.get_state().anchors["dream"] == newer


def test_a_label_fill_for_a_dream_stamped_after_the_last_tick_does_not_restart_again(tmp_path):
    """C3b, C8d (D12, D23): a dream stamped after the previous tick but read by this one
    restarts the stretch here, unlabelled (its memory not yet committed). On the next tick it
    is still stamped after that tick's own now_iso, which is now the last tick, so a fill
    counted as a taken row would pass the D12 filter; the fill is not a new moment and must
    not restart the stretch again. Mutant: count the fill as a taken row."""
    from brain.felt_time import FeltTime

    _saved(tmp_path, anchors={"growth": _old_growth_anchor()}, last_tick="2026-10-01T10:00:00+00:00")
    # Stamped after the 10:15 tick's now_iso, read by it (the now_iso-to-read window).
    _dream_row(tmp_path, "2026-10-01T10:15:00.300000Z", dream_id="m-late")
    ft = FeltTime(persona_dir=tmp_path)
    ft.tick(_ctx("2026-10-01T10:15:00+00:00"))
    assert ft.get_state().anchors["dream"].label == ""
    assert ft.get_state().pressure.heartbeats == 0  # restarted on the taking tick

    from brain.memory.store import Memory, MemoryStore

    store = MemoryStore(tmp_path / "memories.db")
    try:
        mem = Memory.create_new(content="DREAM: a late train", memory_type="dream", domain="us")
        mem.id = "m-late"
        store.create(mem)
    finally:
        store.close()
    ft.tick(_ctx("2026-10-01T10:30:00+00:00"))
    assert ft.get_state().anchors["dream"].label == "a late train"
    assert ft.get_state().pressure.heartbeats == 1  # accumulating: the fill restarted nothing


def test_a_faded_dream_memory_labels_the_dream_with_what_get_returns(tmp_path):
    """C3c (D20): forgetting fades a memory to a summary; the label is whatever `get` returns."""
    from brain.felt_time import FeltTime
    from brain.memory.store import MemoryStore

    _saved(tmp_path, anchors={"growth": _old_growth_anchor()})
    mid = _dream_memory(tmp_path)
    store = MemoryStore(tmp_path / "memories.db")
    try:
        store.update(mid, content="a river, faded")
        faded = store.get(mid, bump=False).content
    finally:
        store.close()
    _dream_row(tmp_path, "2026-10-01T10:05:00Z", dream_id=mid)
    ft = FeltTime(persona_dir=tmp_path)
    ft.tick(_ctx("2026-10-01T10:15:00+00:00"))
    assert ft.get_state().anchors["dream"].label == faded == "a river, faded"


# --- rebuild from logs (plan step 5) -----------------------------------------------------


def test_with_no_state_file_real_dream_rows_rebuild_instead_of_cold_starting(tmp_path, monkeypatch):
    """C11a, C12 (D15, D16): the rebuild trigger reads the real sources; the rebuild stores no
    dream, growth or soul anchor and never constructs MemoryStore; the next tick fills them."""
    from brain.felt_time import FeltTime
    from brain.felt_time.state import load_or_recover

    mid = _dream_memory(tmp_path)
    _dream_row(tmp_path, "2026-09-25T03:00:00Z", dream_id=mid)
    _growth(tmp_path, "emotion_added", "tenderness", datetime(2026, 9, 20, 8, tzinfo=UTC))
    _soul(tmp_path, cid="cr-1", at="2026-09-28T09:00:00+00:00")
    import brain.memory.store as store_mod

    real_init = store_mod.MemoryStore.__init__
    opened = _no_store(monkeypatch)
    state, recovered = load_or_recover(tmp_path)
    assert recovered is True and state.replayed is True
    assert state.anchors == {}
    assert opened == []

    monkeypatch.setattr(store_mod.MemoryStore, "__init__", real_init)
    ft = FeltTime(persona_dir=tmp_path)
    ft.tick(_ctx("2026-10-01T10:15:00+00:00"))
    got = {t: a.label for t, a in ft.get_state().anchors.items()}
    assert got == {"dream": "the river ran uphill", "growth": "tenderness", "soul": "the kitchen light"}


def test_a_rebuild_keeps_the_last_twenty_arc_events_written_and_the_next_tick_folds_none_back(tmp_path):
    """C7h (D27): 22 arc events; the last written is an arc_opened stamped with its seed's
    time, earlier than every other row. The rebuild keeps the last 20 by write position and
    takes the last written as the arc anchor, so the next tick has nothing to fold back.
    Mutants: keep by timestamp (as on #385); keep arc_anchors in write order but leave
    anchors["arc"] the newest by timestamp."""
    import json

    from brain.felt_time import FeltTime, _replay_from_logs

    rows = [
        {"event": "arc_opened", "title": f"thread {i}", "ts_iso": f"2026-09-{i + 1:02d}T10:00:00+00:00"}
        for i in range(21)
    ]
    rows.append({"event": "arc_opened", "title": "seeded late", "ts_iso": "2026-08-01T10:00:00+00:00"})
    (tmp_path / "arcs.log.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")

    rebuilt = _replay_from_logs(tmp_path)
    labels = [a.label for a in rebuilt.arc_anchors]
    assert labels == [f"thread {i}" for i in range(2, 21)] + ["seeded late"]
    assert rebuilt.anchors["arc"].label == "seeded late"

    ft = FeltTime(persona_dir=tmp_path)  # no state file or backups: the loader rebuilds
    assert ft.get_state().arc_anchors == rebuilt.arc_anchors
    ft.tick(_ctx("2026-10-01T10:15:00+00:00"))
    assert [a.label for a in ft.get_state().arc_anchors] == labels
    assert ft.get_state().anchors["arc"].label == "seeded late"


@pytest.mark.no_base_failure(reason=_NEGATIVE_ON_BASE)
def test_a_growth_log_of_prunings_alone_cold_starts(tmp_path):
    """C11b (D15): the trigger counts rows under each source's rules. Mutant: drop the
    `_added` filter in the trigger."""
    from brain.felt_time.state import FeltTimeState, load_or_recover

    _growth(tmp_path, "arc_pruned_by_brain", "the long winter", datetime(2026, 9, 20, 8, tzinfo=UTC))
    state, recovered = load_or_recover(tmp_path)
    assert (state, recovered) == (FeltTimeState.cold_start(), True)


def test_an_arcs_only_persona_rebuilds_with_its_arc_anchors(tmp_path):
    """C11c (D15): arcs count for the trigger. Mutant: exclude arc from the trigger."""
    import json

    from brain.felt_time.state import load_or_recover

    row = {"event": "arc_opened", "title": "the move", "ts_iso": "2026-09-20T10:00:00+00:00"}
    (tmp_path / "arcs.log.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
    state, recovered = load_or_recover(tmp_path)
    assert recovered is True and state.replayed is True
    assert [a.label for a in state.arc_anchors] == ["the move"]
    assert state.anchors["arc"].label == "the move"


@pytest.mark.no_base_failure(
    reason="pins #385's arc copy check, which already compares timestamp text; guards that #676's parsed times do not leak into it (D28)"
)
def test_the_arc_copy_check_compares_timestamp_text_so_another_form_of_one_instant_is_folded(tmp_path):
    """C7i, second half (D28): a held arc event and a later row with the same event type and
    label whose timestamp names the same instant as `Z` instead of `+00:00` is a different
    row, and is folded. (The first half, a byte-identical shifted row, is pinned by
    test_felt_time.py::test_nul_repair_of_the_arc_log_does_not_fold_an_arc_twice.)
    Mutant: the copy check compares parsed times."""
    import json

    from brain.felt_time import FeltTime

    log = tmp_path / "arcs.log.jsonl"
    row = {"event": "arc_closed", "title": "the move", "ts_iso": "2026-09-20T10:00:00+00:00"}
    log.write_text(json.dumps(row) + "\n", encoding="utf-8")
    ft = FeltTime(persona_dir=tmp_path)
    ft.tick(_ctx("2026-10-01T10:00:00+00:00"))
    with log.open("a", encoding="utf-8") as f:
        f.write(json.dumps({**row, "ts_iso": "2026-09-20T10:00:00Z"}) + "\n")
    ft.tick(_ctx("2026-10-01T10:15:00+00:00"))
    assert [a.ts for a in ft.get_state().arc_anchors] == ["2026-09-20T10:00:00+00:00", "2026-09-20T10:00:00Z"]


# --- the prompt block (plan step 6) ------------------------------------------------------

_NOW = datetime(2026, 6, 1, 12, 0, tzinfo=UTC)


def _block_state(**anchors):
    from brain.felt_time.state import FeltTimeState, PressureCounters

    return FeltTimeState(
        lived_age_hours=40.0,
        anchors=anchors,
        pressure=PressureCounters(heartbeats=60, chat_turns=6, reflex_firings=1, wall_clock_s=1.0),
        last_tick_ts="2026-06-01T11:45:00+00:00",
    )


def test_an_unlabelled_dream_renders_with_no_dash_and_no_quotes():
    """C10 carve-out (D6): exactly `  last dream: <ago>`."""
    from brain.felt_time.prompt import render_prompt_context
    from brain.felt_time.state import Anchor

    s = _block_state(dream=Anchor("dream", "2026-06-01T07:00:00Z", "", "dreams.log.jsonl:1"))
    lines = render_prompt_context(s, now=_NOW).splitlines()
    assert "  last dream: 5 hours ago" in lines


def test_a_label_with_line_breaks_renders_on_one_line_before_the_cut():
    """C10 carve-out (D21): `\\r\\n`, `\\n` and `\\r` become spaces before the 40-character cut,
    on the dream, growth and soul lines; arc lines are unchanged."""
    from brain.felt_time.prompt import render_prompt_context
    from brain.felt_time.state import Anchor

    s = _block_state(
        soul=Anchor("soul", "2026-05-30T12:00:00+00:00", "the kitchen\r\nlight\nat\rdusk", "soul_audit.jsonl:1")
    )
    lines = render_prompt_context(s, now=_NOW).splitlines()
    assert '  last soul moment: 48 hours ago — "the kitchen light at dusk"' in lines


def test_a_stored_anchor_whose_ts_does_not_parse_is_skipped_and_the_block_still_renders():
    """C7e (D22, L4): the damaged growth line and its part in the `since the …` pick are
    skipped; the dream line and the stretch line still render. Mutant: no skip."""
    from brain.felt_time.prompt import render_prompt_context
    from brain.felt_time.state import Anchor

    s = _block_state(
        dream=Anchor("dream", "2026-06-01T07:00:00Z", "the boat", "dreams.log.jsonl:1"),
        growth=Anchor("growth", "sometime in spring", "damaged", "emotion_growth.log.jsonl:1"),
    )
    lines = render_prompt_context(s, now=_NOW).splitlines()
    assert lines == [
        "felt time",
        "  lived age: 40 hours (~1.7 lived-days; baseline pace)",
        '  last dream: 5 hours ago — "the boat"',
        "  current stretch (since the dream): steady — 60 heartbeats, 6 chat turns, 1 reflexes",
    ]


def _full_block_state():
    """A state with every line the block can render; shared with the assembled-tail test."""
    from brain.felt_time.state import Anchor, FeltTimeState, HorizonBucket, PressureCounters

    return FeltTimeState(
        lived_age_hours=1234.5,
        anchors={
            "dream": Anchor("dream", "2026-05-31T20:00:00Z", "the boat one", "dreams.log.jsonl:4"),
            "growth": Anchor("growth", "2026-05-28T18:00:00.250000Z", "the way you ask", "emotion_growth.log.jsonl:2"),
            "soul": Anchor(
                "soul",
                "2026-05-20T22:00:00.123456+00:00",
                "a long soul label that runs well past forty characters",
                "soul_audit.jsonl:9",
            ),
            "arc": Anchor("arc", "2026-05-30T09:00:00+00:00", "the move", "arcs.log.jsonl:3", "arc_opened"),
        },
        pressure=PressureCounters(heartbeats=120, chat_turns=7, reflex_firings=2, wall_clock_s=54000.0),
        last_tick_ts="2026-06-01T11:45:00+00:00",
        horizon_pressure={
            "week": HorizonBucket(
                counters=PressureCounters(chat_turns=80),
                prev_counters=PressureCounters(chat_turns=20),
                period_start_ts="2026-05-28T00:00:00+00:00",
            )
        },
        arc_anchors=[
            Anchor("arc", "2026-05-25T09:00:00+00:00", "the move", "arcs.log.jsonl:1", "arc_opened"),
            Anchor("arc", "2026-05-29T09:00:00+00:00", "the garden", "arcs.log.jsonl:2", "arc_opened"),
            Anchor("arc", "2026-05-27T09:00:00+00:00", "the old flat", "arcs.log.jsonl:3", "arc_closed"),
        ],
    )


# Rendered by the merge-base code (7e763153) at build start, before any edit (plan "Where and when").
_OLD_FULL = (
    "felt time\n"
    "  lived age: 1234 hours (~51.4 lived-days; baseline pace)\n"
    '  last dream: 16 hours ago — "the boat one"\n'
    '  last crystallization: 4 days ago — "the way you ask"\n'
    '  last soul moment: 12 days ago — "a long soul label that runs well past f…"\n'
    "  current stretch (since the dream): steady — 120 heartbeats, 7 chat turns, 2 reflexes\n"
    "  this stretch has been denser than it was recently\n"
    '  open threads (2): "the garden" since 3 days ago; "the move" since 7 days ago\n'
    "  one thread closed recently"
)
_OLD_GROWTH_ONLY = (
    "felt time\n"
    "  lived age: 40 hours (~1.7 lived-days; baseline pace)\n"
    '  last crystallization: 31 days ago — "tenderness"\n'
    "  current stretch (since the crystallization): dense — 300 heartbeats, 2 chat turns, 0 reflexes"
)


@pytest.mark.no_base_failure(reason="pins unchanged block text (C10): this PR must render these states exactly as main does")
def test_the_block_text_for_fixed_states_is_unchanged():
    """C10 (D13): byte for byte, OLD vs NEW, including the cold-start canary (b02df20a)."""
    from brain.felt_time.prompt import render_prompt_context
    from brain.felt_time.state import Anchor, FeltTimeState, PressureCounters

    growth_only = FeltTimeState(
        lived_age_hours=40.0,
        anchors={"growth": Anchor("growth", "2026-05-01T08:00:00Z", "tenderness", "emotion_growth.log.jsonl:1")},
        pressure=PressureCounters(heartbeats=300, chat_turns=2, reflex_firings=0, wall_clock_s=1.0),
        last_tick_ts="2026-06-01T11:45:00+00:00",
    )
    assert render_prompt_context(_full_block_state(), now=_NOW) == _OLD_FULL
    assert render_prompt_context(growth_only, now=_NOW) == _OLD_GROWTH_ONLY
    assert render_prompt_context(FeltTimeState.cold_start(), now=_NOW) == "felt time: no duration tracked yet."


# --- the felt_time_now tool (plan step 7) ------------------------------------------------


def test_felt_time_now_omits_an_anchor_whose_ts_does_not_parse_and_keeps_its_shape(tmp_path):
    """C18 (D10): hours_ago comes from parsed time; a damaged stored anchor is omitted rather
    than failing the whole tool. Keys and shapes are OLD's. Mutant: drop the unparseable skip."""
    from brain.felt_time.state import Anchor
    from brain.felt_time.tool import felt_time_now

    _saved(
        tmp_path,
        anchors={
            "dream": Anchor("dream", "2026-10-01T09:00:00Z", "", "dreams.log.jsonl:1"),
            "growth": Anchor("growth", "sometime in spring", "damaged", "emotion_growth.log.jsonl:1"),
        },
    )
    out = felt_time_now(persona_dir=tmp_path)
    assert set(out) == {"lived_age_hours", "anchors", "pressure_since_last_anchor", "arc_anchors"}
    assert set(out["anchors"]) == {"dream"}
    assert set(out["anchors"]["dream"]) == {"ts", "label", "hours_ago"}
    assert out["anchors"]["dream"]["label"] == ""
    assert isinstance(out["anchors"]["dream"]["hours_ago"], float)


# --- persisted shape (C14) ---------------------------------------------------------------

# felt_time_state.json as the merge-base code writes it (an OLD brain's file).
_OLD_STATE_FILE = {
    "lived_age_hours": 812.5,
    "anchors": {
        "arc": {"type": "arc", "ts": "2026-09-20T10:00:00+00:00", "label": "the move",
                "source_ref": "arcs.log.jsonl:1", "event_type": "arc_opened"},
    },
    "pressure": {"heartbeats": 40, "chat_turns": 3, "reflex_firings": 1, "wall_clock_s": 36000.0},
    "last_tick_ts": "2026-10-01T10:00:00+00:00",
    "first_tick_ts": "2026-09-01T10:00:00+00:00",
    "weather_baselines": {},
    "replayed": False,
    "horizon_pressure": {},
    "arc_anchors": [
        {"type": "arc", "ts": "2026-09-20T10:00:00+00:00", "label": "the move",
         "source_ref": "arcs.log.jsonl:1", "event_type": "arc_opened"},
    ],
}


_ENERGY_FIELDS = ["energy_level", "energy_long_avg", "energy_long_weight", "energy_feelings"]


def test_the_persisted_shape_is_unchanged_and_an_old_file_loads_and_ticks(tmp_path):
    """C14 (D7, D8, I5): FeltTimeState and Anchor keep OLD's field sets, and a file an OLD
    brain wrote loads cleanly and ticks. Mutant: add a field."""
    import dataclasses
    import json

    from brain.felt_time import FeltTime
    from brain.felt_time.state import Anchor, FeltTimeState

    # The anchor work (#676) adds no field of its own; the three energy fields and the saved feelings are body energy's (#650).
    # `extra` holds what a newer version wrote (#838) and is never a key of the file.
    assert [f.name for f in dataclasses.fields(FeltTimeState)] == [*_OLD_STATE_FILE, *_ENERGY_FIELDS, "extra"]
    assert [f.name for f in dataclasses.fields(Anchor)] == ["type", "ts", "label", "source_ref", "event_type", "extra"]

    (tmp_path / "felt_time_state.json").write_text(json.dumps(_OLD_STATE_FILE), encoding="utf-8")
    _growth(tmp_path, "emotion_added", "tenderness", datetime(2026, 9, 20, 8, tzinfo=UTC))
    ft = FeltTime(persona_dir=tmp_path)
    assert ft.recovered_from_logs is False
    ft.tick(_ctx("2026-10-01T10:15:00+00:00"))
    on_disk = json.loads((tmp_path / "felt_time_state.json").read_text(encoding="utf-8"))
    # `energy_feelings` is written only once a heartbeat has saved it (this tick carries no energy inputs).
    assert list(on_disk) == [*_OLD_STATE_FILE, *_ENERGY_FIELDS[:-1]]
    assert on_disk["anchors"]["growth"]["label"] == "tenderness"
    assert on_disk["lived_age_hours"] > 812.5


# --- instrumentation (plan "Instrumentation") --------------------------------------------


def test_an_anchor_change_logs_one_info_line_with_no_labels_or_ids(tmp_path, caplog):
    """Plan instrumentation: `felt_time: anchor <type> updated (restart=…, label=…)`, plus the
    count of rows skipped for an unparseable time when non-zero; no label and no id."""
    import logging

    from brain.felt_time import FeltTime

    _saved(tmp_path, anchors={"growth": _old_growth_anchor()})
    _dream_row(tmp_path, "2026-10-01T10:05:00Z", dream_id="m-secret")
    _dream_row(tmp_path, "not a time", dream_id="m-2")
    ft = FeltTime(persona_dir=tmp_path)
    with caplog.at_level(logging.INFO, logger="brain.felt_time"):
        ft.tick(_ctx("2026-10-01T10:15:00+00:00"))
    msgs = [r.getMessage() for r in caplog.records if r.levelno == logging.INFO]
    assert msgs == ["felt_time: anchor dream updated (restart=True, label=empty, skipped_rows=1)"]


def test_a_lookup_that_finds_no_memory_is_counted_at_info(tmp_path, caplog, monkeypatch):
    """Plan concurrency note (stage-6 review): a retried lookup that opens the store and finds
    nothing is visible, as a throttled INFO count with no label or id."""
    import logging

    import brain.utils.log_throttle as throttle
    from brain.felt_time import FeltTime

    monkeypatch.setattr(throttle, "_last", {})  # earlier tests in this process used the key

    _saved(tmp_path, anchors={"growth": _old_growth_anchor()})
    _dream_memory(tmp_path)
    _dream_row(tmp_path, "2026-10-01T10:05:00Z", dream_id="m-secret-id")
    ft = FeltTime(persona_dir=tmp_path)
    with caplog.at_level(logging.INFO, logger="brain.felt_time"):
        ft.tick(_ctx("2026-10-01T10:15:00+00:00"))
    msgs = [r.getMessage() for r in caplog.records if "not found yet" in r.getMessage()]
    assert len(msgs) == 1 and "m-secret-id" not in msgs[0]
    assert msgs[0].startswith("felt_time: dream memory not found yet; looked up again while it is the newest dream")


def test_an_unopenable_store_warns_once_per_interval_not_every_tick(tmp_path, caplog, monkeypatch):
    """Stage-6 round 2 (N2, #367): while memories.db stays unopenable and the dream is the newest,
    the lookup runs every tick; it warns once, then only at DEBUG until the throttle interval
    (log_throttle.INTERVAL_S) is up."""
    import logging

    import brain.memory.store as store_mod
    import brain.utils.log_throttle as throttle
    from brain.felt_time import FeltTime

    monkeypatch.setattr(throttle, "_last", {})
    _saved(tmp_path, anchors={"growth": _old_growth_anchor()})
    _dream_row(tmp_path, "2026-10-01T10:05:00Z", dream_id=_dream_memory(tmp_path))

    def locked(*_a, **_k):
        raise store_mod.sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(store_mod.MemoryStore, "__init__", locked)
    ft = FeltTime(persona_dir=tmp_path)
    with caplog.at_level(logging.DEBUG, logger="brain.felt_time"):
        for minute in ("15", "30", "45"):
            ft.tick(_ctx(f"2026-10-01T10:{minute}:00+00:00"))
    opens = [r for r in caplog.records if "could not be opened" in r.getMessage()]
    assert [r.levelno for r in opens] == [logging.WARNING, logging.DEBUG, logging.DEBUG]


def test_parse_ts_reads_z_and_offset_stamps_as_the_same_utc_instant():
    """C7a/C7b: `Z` and `+00:00` parse to one aware UTC instant; a naive stamp is skipped."""
    from brain.felt_time.anchors import _parse_ts

    z = _parse_ts("2026-05-31T20:00:00Z")
    off = _parse_ts("2026-05-31T20:00:00.000001+00:00")
    assert z == datetime(2026, 5, 31, 20, 0, tzinfo=UTC)
    assert z.tzinfo is not None and z < off
    assert _parse_ts("2026-05-31T21:00:00+01:00") == z
    assert _parse_ts("2026-05-31T20:00:00") is None  # naive: skipped (D10)
    assert _parse_ts("not a time") is None
    assert _parse_ts(1767225600) is None
    assert _parse_ts(None) is None
