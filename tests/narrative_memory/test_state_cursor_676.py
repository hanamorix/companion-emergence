"""The moment cursor and the rebuild after a pass that failed halfway (#676: C4, C16, C21)."""

from __future__ import annotations

import dataclasses
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from brain.narrative_memory.arc import Arc, ArcMember
from brain.narrative_memory.state import (
    LOG_FILENAME,
    RECENTLY_CLOSED_CAP,
    STATE_FILENAME,
    ArcsState,
    append_event,
    append_events,
    load_or_recover,
    save_state,
)

_LATE = "2026-12-24T12:00:00+00:00"
_EARLY = "2026-12-20T10:00:00.000000Z"
_CURSOR_TIME = "2026-12-21T10:00:00+00:00"


def _opened(arc_id: str, ts: str = "2026-12-20T10:00:00.000000Z", title: str = "tea") -> dict:
    return {
        "event": "arc_opened", "arc_id": arc_id, "seed_anchor_type": "dream", "seed_anchor_ref": f"dreams.log.jsonl:{arc_id}",
        "seed_memory_ids": ["m1"], "title": title, "ts_iso": ts, "lived_age_hours": 5.0,
    }


def _closed(arc_id: str, ts: str = _LATE, **extra: object) -> dict:
    return {"event": "arc_closed", "arc_id": arc_id, "title": "tea", "ts_iso": ts, "lived_age_hours": 9.0, "reason": "stale_72h", **extra}


def _arc(arc_id: str) -> Arc:
    opened = "2026-12-20T10:00:00.000000Z"
    return Arc(
        id=arc_id, state="open", seed_anchor_type="dream", seed_anchor_ref=f"dreams.log.jsonl:{arc_id}", seed_memory_ids=("m1",),
        title="tea", opened_at_iso=opened, lived_age_at_open=5.0, last_extended_at_iso=opened, closed_at_iso=None,
        lived_age_at_close=None, members=(ArcMember("m1", opened, 5.0, 0.0),), max_member_emotion_normalised=0.8,
    )


def test_the_cursor_round_trips_and_an_old_file_has_none(tmp_path: Path) -> None:
    save_state(tmp_path, ArcsState(last_pass_ts_iso=_LATE, anchor_cursor_iso=_LATE))
    assert json.loads((tmp_path / STATE_FILENAME).read_text(encoding="utf-8"))["anchor_cursor_iso"] == _LATE
    assert load_or_recover(tmp_path).anchor_cursor_iso == _LATE
    (tmp_path / STATE_FILENAME).write_text(json.dumps({"open": {}, "recently_closed": [], "last_pass_ts_iso": _LATE}), encoding="utf-8")
    assert load_or_recover(tmp_path).anchor_cursor_iso is None
    (tmp_path / STATE_FILENAME).write_text(
        json.dumps({"open": {}, "recently_closed": [], "last_pass_ts_iso": _LATE, "anchor_cursor_iso": 7, "from_a_newer_brain": 1}),
        encoding="utf-8",
    )
    assert load_or_recover(tmp_path).anchor_cursor_iso is None


def test_the_state_gains_only_the_cursor() -> None:
    assert {f.name for f in dataclasses.fields(ArcsState)} == {
        "open", "recently_closed", "last_pass_ts_iso", "replayed", "anchor_cursor_iso",
        "extra",  # #838 3.13: saved names this app does not know
    }


def test_a_rebuild_takes_the_latest_time_not_the_largest_text(tmp_path: Path) -> None:
    """`...10:00:00Z` sorts after `...10:00:00.5+00:00` as text and is half a second earlier."""
    append_event(tmp_path, _opened("a", ts="2026-12-20T10:00:00Z"))
    append_event(tmp_path, _opened("b", ts="2026-12-20T10:00:00.500000+00:00"))
    append_event(tmp_path, _opened("c", ts="not a time"))
    state = load_or_recover(tmp_path)
    assert state.replayed
    assert state.anchor_cursor_iso == "2026-12-20T10:00:00.500000+00:00"


@pytest.mark.no_base_failure(reason="an empty log already gave an empty state; pins that it carries no cursor, so the next pass is a cutover")
@pytest.mark.parametrize("log", [None, ""])
def test_no_log_means_no_cursor(tmp_path: Path, log: str | None) -> None:
    if log is not None:
        (tmp_path / LOG_FILENAME).write_text(log, encoding="utf-8")
    assert getattr(load_or_recover(tmp_path), "anchor_cursor_iso", None) is None


def test_an_arc_the_log_opened_and_the_state_lacks_is_rebuilt(tmp_path: Path) -> None:
    """A pass that raised after `arc_opened`: the event carries the moment's time, older than the last saved pass."""
    save_state(tmp_path, ArcsState(last_pass_ts_iso=_LATE))
    append_event(tmp_path, _opened("a"))
    state = load_or_recover(tmp_path)
    assert state.replayed and set(state.open) == {"a"}


def test_an_arc_the_log_closed_and_the_state_holds_open_is_rebuilt_closed(tmp_path: Path) -> None:
    append_event(tmp_path, _opened("a"))
    append_event(tmp_path, _closed("a", ts="2026-12-24T11:00:00+00:00"))
    save_state(tmp_path, ArcsState(open={"a": _arc("a")}, last_pass_ts_iso=_LATE))
    state = load_or_recover(tmp_path)
    assert state.open == {} and [a.id for a in state.recently_closed] == ["a"]


@pytest.mark.no_base_failure(reason="pins what must not rebuild: base compares times only, so it never rebuilt here either")
def test_what_never_forces_a_rebuild(tmp_path: Path) -> None:
    # closed arcs beyond the kept 20 are in the log only
    for i in range(RECENTLY_CLOSED_CAP + 5):
        append_event(tmp_path, _opened(f"old{i}"))
        append_event(tmp_path, _closed(f"old{i}", ts="2026-12-21T10:00:00+00:00"))
    append_event(tmp_path, _opened("a"))
    # and `b` is open in the state while the log does not know it
    save_state(tmp_path, ArcsState(open={"a": _arc("a"), "b": _arc("b")}, last_pass_ts_iso=_LATE))
    state = load_or_recover(tmp_path)
    assert not state.replayed and set(state.open) == {"a", "b"}
    (tmp_path / LOG_FILENAME).write_text("", encoding="utf-8")
    assert set(load_or_recover(tmp_path).open) == {"a", "b"}


def test_a_rebuilt_closed_arc_keeps_its_weight(tmp_path: Path) -> None:
    append_event(tmp_path, _opened("a"))
    append_event(tmp_path, _closed("a", max_member_emotion_normalised=0.8, dominant_non_grief_emotion=["love", 8.0]))
    append_event(tmp_path, _opened("b"))
    append_event(tmp_path, _closed("b"))  # an event an older brain wrote
    weights = {a.id: (a.max_member_emotion_normalised, a.dominant_non_grief_emotion) for a in load_or_recover(tmp_path).recently_closed}
    assert weights == {"a": (0.8, ("love", 8.0)), "b": (0.0, None)}


def test_a_closed_arc_keeps_whether_it_had_something_to_lose(tmp_path: Path) -> None:
    """Through the state file and through a rebuild; a file or event from before the field says no."""
    for arc_id, extra in {"yes": {"had_loss": True}, "no": {"had_loss": False}, "old": {}, "damaged": {"had_loss": "true"}}.items():
        append_event(tmp_path, _opened(arc_id))
        append_event(tmp_path, _closed(arc_id, **extra))
    rebuilt = load_or_recover(tmp_path)
    assert {a.id: a.had_loss for a in rebuilt.recently_closed} == {"yes": True, "no": False, "old": False, "damaged": False}

    save_state(tmp_path, dataclasses.replace(rebuilt, last_pass_ts_iso=datetime.now(UTC).isoformat()))
    saved = load_or_recover(tmp_path)
    assert not saved.replayed and [a.had_loss for a in saved.recently_closed] == [True, False, False, False]
    raw = json.loads((tmp_path / STATE_FILENAME).read_text(encoding="utf-8"))
    del raw["recently_closed"][0]["had_loss"]
    (tmp_path / STATE_FILENAME).write_text(json.dumps(raw), encoding="utf-8")
    assert load_or_recover(tmp_path).recently_closed[0].had_loss is False


@pytest.mark.no_base_failure(reason="pins that the rebuild does not raise on a damaged weight; base ignored the keys")
@pytest.mark.parametrize("dominant", ["love", ["love"], ["love", "much"], 3, {"love": 8}])
def test_a_damaged_weight_on_a_close_event_is_dropped(tmp_path: Path, dominant: object) -> None:
    append_event(tmp_path, _opened("a"))
    append_event(tmp_path, _closed("a", max_member_emotion_normalised="big", dominant_non_grief_emotion=dominant))
    (arc,) = load_or_recover(tmp_path).recently_closed
    assert (arc.max_member_emotion_normalised, arc.dominant_non_grief_emotion) == (0.0, None)


def test_a_field_a_newer_brain_added_does_not_lose_the_state(tmp_path: Path) -> None:
    save_state(tmp_path, ArcsState(open={"a": _arc("a")}, last_pass_ts_iso=_LATE, anchor_cursor_iso=_LATE))
    raw = json.loads((tmp_path / STATE_FILENAME).read_text(encoding="utf-8"))
    (tmp_path / STATE_FILENAME).write_text(json.dumps({**raw, "from_a_newer_brain": 1}), encoding="utf-8")
    loaded = load_or_recover(tmp_path)
    assert (list(loaded.open), loaded.anchor_cursor_iso, loaded.replayed) == (["a"], _LATE, False)


def test_a_moment_from_a_clock_that_ran_ahead_neither_forces_rebuilds_nor_moves_the_cursor(tmp_path: Path) -> None:
    ahead = (datetime.now(UTC) + timedelta(hours=5)).isoformat()
    append_event(tmp_path, _opened("a", ts=_EARLY))
    append_event(tmp_path, _opened("b", ts=ahead))
    assert load_or_recover(tmp_path).anchor_cursor_iso == _EARLY
    save_state(tmp_path, ArcsState(open={"a": _arc("a"), "b": _arc("b")}, last_pass_ts_iso=datetime.now(UTC).isoformat()))
    assert not load_or_recover(tmp_path).replayed


def test_an_event_newer_than_the_state_still_forces_a_rebuild(tmp_path: Path) -> None:
    """An extension the state never saved leaves the open arcs the same, so only its time tells."""
    append_event(tmp_path, _opened("a", ts=_EARLY))
    save_state(tmp_path, ArcsState(open={"a": _arc("a")}, last_pass_ts_iso="2026-12-20T11:00:00+00:00"))
    append_event(tmp_path, {"event": "member_added", "arc_id": "a", "memory_id": "m2", "ts_iso": "2026-12-20T12:00:00Z", "lived_age_hours": 6.0})
    state = load_or_recover(tmp_path)
    assert state.replayed and [m.memory_id for m in state.open["a"].members] == ["m1", "m2"]


def test_a_damaged_seed_list_in_the_log_does_not_stop_the_load(tmp_path: Path) -> None:
    damaged = {"mixed": [["x"], {"i": 1}, 1, None, "m"], "text": "abc", "none": None, "number": 5}
    for arc_id, seeds in damaged.items():
        append_event(tmp_path, {**_opened(arc_id), "seed_memory_ids": seeds})
    found = {arc_id: [m.memory_id for m in arc.members] for arc_id, arc in load_or_recover(tmp_path).open.items()}
    assert found == {"mixed": ["m"], "text": [], "none": [], "number": []}


# --- a write cut short (#955) -------------------------------------------------------------------


def test_events_written_together_carry_their_place(tmp_path: Path) -> None:
    append_events(tmp_path, [_opened("a"), _opened("b")])
    append_event(tmp_path, _opened("alone"))
    rows = [json.loads(line) for line in (tmp_path / LOG_FILENAME).read_text(encoding="utf-8").splitlines()]
    assert [r.get("batch") for r in rows] == [[0, 2], [1, 2], None]


def test_a_batch_without_its_last_line_counts_as_never_written(tmp_path: Path) -> None:
    log = tmp_path / LOG_FILENAME
    append_events(tmp_path, [_opened("a"), _opened("b"), _opened("c")])
    first, second, third = log.read_bytes().splitlines(keepends=True)
    append_event(tmp_path, _opened("alone"))
    alone = log.read_bytes()[len(first + second + third) :]

    def held(*lines: bytes) -> list[str]:
        log.write_bytes(b"".join(lines))
        return sorted(load_or_recover(tmp_path).open)

    assert held(first) == held(first, second) == held(second) == held(first, second, third[:9]) == []
    assert held(alone, first, second) == held(first, second, alone) == ["alone"], "the end of the log, or lines after it"
    assert held(first, first, second, third) == ["a", "b", "c"], "taken again whole"
    assert held(first, b"damaged\n", third) == ["a", "c"], "it was written whole: one bad line costs only itself"
    assert held(first, second, b"damaged\n", second, third) == ["b", "c"], "nor does it bring back the lines cut short"


@pytest.mark.no_base_failure(reason="holds on main too: guards the states saved before #955, which carry no count")
def test_a_state_without_a_count_that_is_up_to_date_is_not_rebuilt(tmp_path: Path) -> None:
    append_event(tmp_path, _opened("a"))
    save_state(tmp_path, ArcsState(open={"a": _arc("a")}, last_pass_ts_iso=_CURSOR_TIME, anchor_cursor_iso=_CURSOR_TIME))
    raw = json.loads((tmp_path / STATE_FILENAME).read_text(encoding="utf-8"))
    raw.pop("log_events", None)
    (tmp_path / STATE_FILENAME).write_text(json.dumps(raw), encoding="utf-8")
    assert not load_or_recover(tmp_path).replayed


def test_a_repaired_state_is_rebuilt_whatever_it_counted(tmp_path: Path) -> None:
    """A repair writes the last pass as null (#838 3.8): an entry it dropped is only in the log. A damaged log line does
    not keep the count, and so the state, from being saved."""
    append_event(tmp_path, _closed("a"))
    with (tmp_path / LOG_FILENAME).open("ab") as log:
        log.write(b"damaged\n")
    save_state(tmp_path, ArcsState(last_pass_ts_iso=None))
    assert load_or_recover(tmp_path).replayed


def test_the_state_counts_the_log_it_holds(tmp_path: Path) -> None:
    """The count tells what the state has not seen; a time can come from a clock that ran ahead (#955)."""
    held = ArcsState(open={"a": _arc("a")}, last_pass_ts_iso=_CURSOR_TIME, anchor_cursor_iso=_CURSOR_TIME)
    added = {"event": "member_added", "arc_id": "a", "memory_id": "m2", "lived_age_hours": 6.0}
    append_events(tmp_path, [_opened("a"), {**added, "ts_iso": _LATE}])
    save_state(tmp_path, held)
    raw = json.loads((tmp_path / STATE_FILENAME).read_text(encoding="utf-8"))
    assert raw["log_events"] == 2
    assert not load_or_recover(tmp_path).replayed, "a line dated after the pass, but the state has seen it"

    append_event(tmp_path, {**added, "memory_id": "m3", "ts_iso": _EARLY})
    assert load_or_recover(tmp_path).replayed, "a line dated before the pass that the state has not seen"

    del raw["log_events"]  # as a brain that did not count left it: only the times can tell
    (tmp_path / STATE_FILENAME).write_text(json.dumps(raw), encoding="utf-8")
    assert load_or_recover(tmp_path).replayed
