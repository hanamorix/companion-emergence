"""#1025: after the computer's clock ran ahead, no time she reads about is negative and no time from the future is the newest."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from brain.engines.daemon_state import (
    DaemonFireEntry,
    DaemonState,
    get_residue_context,
    save_daemon_state,
)
from brain.felt_time import FeltTime, IntensityDrivers, TickContext
from brain.felt_time.pressure import TickInput, apply_horizon_tick
from brain.felt_time.prompt import render_prompt_context
from brain.felt_time.state import Anchor, FeltTimeState, HorizonBucket, PressureCounters
from brain.felt_time.tool import _serialise_state
from brain.health.json_io import append_jsonl
from brain.ingest.buffer import last_user_turn_ts
from brain.initiate.user_pattern import compute_user_presence
from brain.utils.memory import days_since_human

NOW = datetime.now(UTC)
HOUR = timedelta(hours=1)
YEAR = timedelta(days=365)


def _arc(event: str, title: str, at: datetime, position: int) -> Anchor:
    return Anchor(type="arc", ts=at.isoformat(), label=title, source_ref=f"arcs.log.jsonl:{position}", event_type=event)


def _tick(felt: FeltTime, at: datetime) -> FeltTimeState:
    felt.tick(
        TickContext(
            now_iso=at.isoformat(), heartbeats_in_tick=1, chat_turns_in_tick=0, reflex_firings_in_tick=0,
            wall_clock_s_in_tick=900.0, drivers=IntensityDrivers(),
        )
    )
    return felt.get_state()


def _user_turn(persona_dir: Path, file: str, at: datetime) -> None:
    append_jsonl(persona_dir / file, {"speaker": "user", "text": "hello", "ts": at.isoformat()})


def test_only_a_time_more_than_two_days_ahead_is_from_a_wrong_clock() -> None:
    from brain.utils.time import too_far_ahead

    assert too_far_ahead(NOW + timedelta(hours=48, seconds=1), NOW)
    assert not too_far_ahead(NOW + timedelta(hours=48), NOW) and not too_far_ahead(NOW - YEAR, NOW)


def test_felt_time_says_zero_hours_in_her_prompt_and_in_the_tool() -> None:
    """A little ahead can be a clock that was set back by a few hours: it still counts, as just now."""
    ahead = NOW + 3 * HOUR
    dream = Anchor(type="dream", ts=ahead.isoformat(), label="the lake", source_ref="dreams.log.jsonl:1")
    state = FeltTimeState(lived_age_hours=5.0, anchors={"dream": dream}, arc_anchors=[_arc("arc_opened", "the garden", ahead, 1)])
    text = render_prompt_context(state, now=NOW)
    assert 'last dream: 0 hours ago — "the lake"' in text and 'open thread: "the garden" since 0 hours ago' in text
    assert _serialise_state(state)["anchors"]["dream"]["hours_ago"] == 0.0


def test_a_dream_from_the_future_is_not_her_newest(tmp_path: Path) -> None:
    """Through the tick: a heartbeat under the wrong clock stores it, the first one after that goes back to the real newest."""
    log = tmp_path / "dreams.log.jsonl"
    append_jsonl(log, {"timestamp": (NOW - 10 * HOUR).isoformat(), "dream_id": "real"})
    append_jsonl(log, {"timestamp": (NOW + YEAR).isoformat(), "dream_id": "ahead"})
    felt = FeltTime(persona_dir=tmp_path)
    assert _tick(felt, NOW + YEAR + HOUR).anchors["dream"].source_ref == "dreams.log.jsonl:2"

    state = _tick(felt, NOW)
    assert state.anchors["dream"].source_ref == "dreams.log.jsonl:1"
    assert "last dream: 10 hours ago" in render_prompt_context(state, now=NOW)

    append_jsonl(log, {"timestamp": (NOW + HOUR).isoformat(), "dream_id": "new"})
    state = _tick(felt, NOW + 2 * HOUR)
    assert state.anchors["dream"].source_ref == "dreams.log.jsonl:3"
    assert state.pressure.heartbeats == 0, "a new dream starts a new stretch again"


def test_the_real_dream_does_not_get_the_text_of_the_one_from_the_future(tmp_path: Path) -> None:
    """The heartbeat's record of its last dream is still the one from the future until she dreams again."""
    append_jsonl(tmp_path / "dreams.log.jsonl", {"timestamp": (NOW - 10 * HOUR).isoformat(), "dream_id": "real"})
    last = DaemonFireEntry(timestamp=NOW + YEAR, dominant_emotion="calm", intensity=3, theme="t", summary="the lake")
    save_daemon_state(tmp_path, DaemonState(last_dream=last))
    assert _tick(FeltTime(persona_dir=tmp_path), NOW).anchors["dream"].label == ""


def test_a_stored_moment_from_the_future_is_left_out_of_what_she_reads() -> None:
    """When no real one can take its place, or before the next heartbeat, there is nothing true to say about when it was."""
    ahead = Anchor(type="dream", ts=(NOW + YEAR).isoformat(), label="the lake", source_ref="dreams.log.jsonl:1")
    real = Anchor(type="soul", ts=(NOW - 5 * HOUR).isoformat(), label="the oath", source_ref="soul_audit.jsonl:1")
    state = FeltTimeState(lived_age_hours=5.0, anchors={"dream": ahead, "soul": real})
    text = render_prompt_context(state, now=NOW)
    assert "last dream" not in text and "current stretch (since the soul moment)" in text
    assert list(_serialise_state(state)["anchors"]) == ["soul"]


def test_threads_from_the_future_do_not_stand_in_front_of_the_real_ones() -> None:
    events = [
        _arc("arc_opened", "the garden", NOW - 50 * HOUR, 1),
        _arc("arc_opened", "the lake", NOW + YEAR, 2),
        _arc("arc_opened", "the move", NOW + YEAR, 3),
        _arc("arc_closed", "the move", NOW - HOUR, 4),
    ]
    text = render_prompt_context(FeltTimeState(lived_age_hours=5.0, arc_anchors=events), now=NOW)
    assert 'open thread: "the garden" since 50 hours ago' in text, "the lake has no true time, the move was closed"
    assert "one thread closed recently" in text


def test_a_week_that_began_in_the_future_begins_again_now() -> None:
    """Its start would hold it open for a year, and she would read the whole time that this stretch is denser."""
    last_week = PressureCounters(chat_turns=70)
    ahead = HorizonBucket(PressureCounters(chat_turns=500), last_week, (NOW + YEAR).isoformat())
    tick = TickInput(heartbeats=1, chat_turns=2, reflex_firings=0, wall_clock_s_delta=900.0)
    week = apply_horizon_tick({"week": ahead}, tick=tick, now_ts=NOW.isoformat())["week"]
    assert (week.period_start_ts, week.counters.chat_turns, week.prev_counters) == (NOW.isoformat(), 2, last_week)


@pytest.mark.parametrize(
    ("ahead", "expected"),
    [(timedelta(hours=3), 'Previous dream (0h ago): "a lake"'), (timedelta(hours=47), 'Previous dream (0h ago): "a lake"'), (YEAR, "")],
    ids=["three hours", "just inside two days", "a year"],
)
def test_recent_activity_is_not_from_the_future(ahead: timedelta, expected: str) -> None:
    """Older than two days is left out of her prompt, and so is a time that far ahead: it can't be real."""
    fire = DaemonFireEntry(timestamp=NOW + ahead, dominant_emotion="calm", intensity=3, theme="t", summary="a lake")
    assert get_residue_context(DaemonState(last_dream=fire), now=NOW) == expected


def test_how_long_activity_is_recent_does_not_move_the_limit_for_a_wrong_clock(monkeypatch: pytest.MonkeyPatch) -> None:
    """Two limits that are both 48 hours: a shorter one for what is recent leaves a time a little ahead alone."""
    monkeypatch.setattr("brain.engines.daemon_state._RESIDUE_WINDOW_HOURS", 1)
    fire = DaemonFireEntry(timestamp=NOW + 3 * HOUR, dominant_emotion="joy", intensity=5, theme="t", summary="The sea.")
    assert get_residue_context(DaemonState(last_dream=fire), now=NOW) == 'Previous dream (0h ago): "The sea."'


def test_the_user_last_wrote_zero_days_ago_not_minus_three_hours(tmp_path: Path) -> None:
    _user_turn(tmp_path, "active_conversations/s1.jsonl", NOW + 3 * HOUR)
    assert days_since_human(NOW, persona_dir=tmp_path) == 0.0


@pytest.mark.parametrize("folder", ["active_conversations", "archived_conversations"])
def test_a_message_from_the_future_is_not_the_users_last(tmp_path: Path, folder: str) -> None:
    """Neither in its own conversation nor in front of another one; both readers of the days of silence go by the real one."""
    real = NOW - timedelta(days=4)
    _user_turn(tmp_path, f"{folder}/s1.jsonl", NOW - timedelta(days=9))
    _user_turn(tmp_path, f"{folder}/s1.jsonl", NOW + YEAR)
    _user_turn(tmp_path, f"{folder}/s2.jsonl", real)
    assert last_user_turn_ts(tmp_path) == real
    assert days_since_human(NOW, persona_dir=tmp_path) == pytest.approx(4.0)
    assert compute_user_presence(tmp_path, _now=NOW).silence_days == pytest.approx(4.0)


@pytest.mark.parametrize("folder", ["active_conversations", "archived_conversations"])
def test_a_real_message_before_the_one_from_the_future_in_the_same_conversation_counts(tmp_path: Path, folder: str) -> None:
    _user_turn(tmp_path, f"{folder}/s1.jsonl", NOW - timedelta(days=4))
    _user_turn(tmp_path, f"{folder}/s1.jsonl", NOW + YEAR)
    assert days_since_human(NOW, persona_dir=tmp_path) == pytest.approx(4.0)


@pytest.mark.parametrize("folder", ["active_conversations", "archived_conversations"])
def test_a_user_who_only_wrote_under_the_wrong_clock_did_write(tmp_path: Path, folder: str) -> None:
    """Not 999 days, which means never: the companion would be told she was left alone, and start to act on it."""
    _user_turn(tmp_path, f"{folder}/s1.jsonl", NOW + YEAR)
    assert days_since_human(NOW, persona_dir=tmp_path) == 0.0
