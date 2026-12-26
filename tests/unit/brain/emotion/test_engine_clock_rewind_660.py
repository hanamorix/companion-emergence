"""#660: a clock set forward and then corrected. The rewind brings the open day and `saved_at` back to the real clock.

Design: `docs/source-spec/2026-11-27-660-clock-forward-unfreeze-design.md`. Times are local noon of a civil day (`local_noon`),
so no test depends on the host's time zone.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path

import pytest

from brain.emotion import engine_files, engine_rebuild
from brain.emotion.engine_utils import (
    Average,
    EmotionState,
    EngineState,
    Event,
    SnapshotDay,
    rewind_due,
    rewind_future_day,
)
from brain.memory.store import Memory
from tests.unit.brain.emotion._engine_support import (
    change,
    install,
    local_day,
    local_noon,
    make_persona,
    row,
    save,
    save_as_backup,
    showing,
    simple_state,
    state_of,
)


@pytest.fixture
def persona(tmp_path: Path) -> Path:
    return make_persona(tmp_path / "persona")


def _day(n: int) -> str:
    return local_day(n).isoformat()


def _snap(n: int) -> SnapshotDay:
    return SnapshotDay(_day(n), 4.0, 4.0, True, None)


def _state(active: int, snapshot_days: list[int], last_entry: int | None) -> EngineState:
    return EngineState(
        active_day=_day(active),
        emotions={
            "joy": EmotionState(
                short=Average(4.0, 1.0),
                long=Average(4.0, 1.0),
                last_entry_day=None if last_entry is None else _day(last_entry),
                snapshot=[_snap(n) for n in snapshot_days],
            )
        },
    )


# --- the pure rewind ------------------------------------------------------------------------------------------------


def test_a_corrected_clock_drops_the_future_days_and_moves_the_open_day_back() -> None:
    # Real days 1-10 closed; the clock jumped to day 20 (closing day 10 early), ran past two wrong midnights (days 20, 21
    # closed), then was corrected to day 11.
    state = _state(active=22, snapshot_days=[8, 9, 10, 20, 21], last_entry=22)
    assert rewind_future_day(state, local_noon(local_day(11))) is True
    joy = state.emotions["joy"]
    assert [d.day for d in joy.snapshot] == [_day(8), _day(9), _day(10)]
    assert state.active_day == _day(11)
    assert joy.last_entry_day == _day(11)


def test_a_same_day_correction_leaves_the_open_day_at_tomorrow_and_counts_as_no_change() -> None:
    # The jump closed day 10 early and set the open day to day 20; corrected on day 10 itself. Day 10 has a snapshot, so the
    # open day can come back only to day 11, and once it is there a second pass that day changes nothing.
    state = _state(active=20, snapshot_days=[9, 10], last_entry=20)
    clock = local_noon(local_day(10))
    assert rewind_future_day(state, clock) is True
    assert state.active_day == _day(11) and state.emotions["joy"].last_entry_day == _day(11)
    assert rewind_due(state, clock) is False
    assert rewind_future_day(state, clock) is False
    assert state.active_day == _day(11) and [d.day for d in state.emotions["joy"].snapshot] == [_day(9), _day(10)]


def test_with_no_snapshot_left_the_open_day_comes_back_to_the_clocks_day() -> None:
    state = _state(active=30, snapshot_days=[], last_entry=30)
    assert rewind_future_day(state, local_noon(local_day(12))) is True
    assert state.active_day == _day(12) and state.emotions["joy"].snapshot == []
    assert state.emotions["joy"].last_entry_day == _day(12)


def test_a_clock_on_or_after_the_open_day_is_no_rewind() -> None:
    for clock_day in (10, 11):
        state = _state(active=10, snapshot_days=[8, 9], last_entry=10)
        assert rewind_due(state, local_noon(local_day(clock_day))) is False
        assert rewind_future_day(state, local_noon(local_day(clock_day))) is False
        assert state.active_day == _day(10) and len(state.emotions["joy"].snapshot) == 2
    assert rewind_future_day(EngineState(), local_noon(local_day(3))) is False  # no open day yet


def test_an_earlier_last_entry_day_is_kept() -> None:
    state = _state(active=20, snapshot_days=[9], last_entry=8)
    assert rewind_future_day(state, local_noon(local_day(10))) is True
    assert state.active_day == _day(10) and state.emotions["joy"].last_entry_day == _day(8)


def test_a_clock_earlier_than_every_snapshot_day_is_no_rewind() -> None:
    # A dead battery boots to a date long before her snapshots: it looks like a corrected clock, but she never lived that day.
    state = _state(active=30, snapshot_days=[28, 29], last_entry=30)
    clock = local_noon(local_day(27))
    assert rewind_due(state, clock) is False
    assert rewind_future_day(state, clock) is False
    assert state.active_day == _day(30) and [d.day for d in state.emotions["joy"].snapshot] == [_day(28), _day(29)]


@pytest.mark.parametrize(("before", "after"), [(22, 11), (9, 9)], ids=["a future last update", "an earlier last update"])
def test_the_rewind_pulls_back_only_a_future_last_update(before: int, after: int) -> None:
    state = _state(active=22, snapshot_days=[9, 10, 20, 21], last_entry=22)
    state.last_update = local_noon(local_day(before))
    assert rewind_future_day(state, local_noon(local_day(11))) is True
    assert state.last_update == local_noon(local_day(after))


# --- through the drain ----------------------------------------------------------------------------------------------


def _forward_state(*, real: int, wrong_until: int) -> EngineState:
    """A state a clock set forward left behind: real days up to `real` closed, the clock jumped to day 20 (closing `real`
    early) and kept running, closing days 20 to `wrong_until - 1`; saved and open on day `wrong_until`."""
    saved_at = local_noon(local_day(wrong_until))
    state = simple_state(saved_at=saved_at, day=_day(wrong_until))
    state.emotions["joy"].snapshot = [_snap(n) for n in (*range(real - 2, real + 1), *range(20, wrong_until))]
    return state


def test_the_drain_rewinds_a_corrected_clock_and_day_closes_resume(persona: Path) -> None:
    save(persona, _forward_state(real=10, wrong_until=22))
    clock = local_noon(local_day(11))
    install(persona, now=clock).note_active(clock)
    state = state_of(persona)  # it reloads: the rewound state passes validation
    assert state.active_day == _day(11)
    assert state.saved_at == clock
    assert [d.day for d in state.emotions["joy"].snapshot] == [_day(8), _day(9), _day(10)]

    later = local_noon(local_day(12))
    install(persona, now=later).note_active(later)
    assert [d.day for d in state_of(persona).emotions["joy"].snapshot] == [_day(8), _day(9), _day(10), _day(11)]


def test_the_quick_skip_does_not_hide_a_due_rewind(persona: Path) -> None:
    save(persona, _forward_state(real=10, wrong_until=22))
    wrong = local_noon(local_day(22))
    engine = install(persona, now=wrong)
    engine.note_active(wrong)  # a clean drain at the wrong clock: nothing to do, the queue key is remembered
    assert engine._can_skip(wrong)  # the control: an unchanged idle persona is skipped
    clock = local_noon(local_day(11))
    engine._now = lambda: clock  # the clock is corrected
    engine.note_active(clock)
    assert state_of(persona).active_day == _day(11)


def test_a_rewinding_drain_deletes_no_change_log_file(persona: Path) -> None:
    # The wrong clock ran to day 50: a prune anchored on day 50 would delete every file before day 20, all of these.
    save(persona, _forward_state(real=10, wrong_until=50))
    folder = engine_files.changes_dir(persona)
    folder.mkdir(parents=True)
    names = [f"{_day(n)}.jsonl" for n in (2, 6, 10)]
    for name in names:
        (folder / name).write_text("", encoding="utf-8")
    clock = local_noon(local_day(11))
    install(persona, now=clock).note_active(clock)
    assert state_of(persona).active_day == _day(11)
    assert sorted(p.name for p in folder.iterdir()) == names


def test_after_a_rewind_quiet_days_lower_a_feeling(persona: Path) -> None:
    # The wrong clock ran to day 200 and left `last_update` there. Four days with nothing felt are four entries of 0 against
    # one entry of 4; dated against a last update 189 days later they would weigh nothing and joy would stay at 4.
    save(persona, _forward_state(real=10, wrong_until=200))
    for n in range(11, 16):
        clock = local_noon(local_day(n))
        install(persona, now=clock).note_active(clock)
    assert state_of(persona).emotions["joy"].short.avg < 1.0


@pytest.mark.no_base_failure(
    reason="#660 pins that a clock wrongly set back wipes no history; the base code has no rewind, so it passes there"
)
def test_a_clock_wrongly_set_back_keeps_the_snapshot_history(persona: Path) -> None:
    state = simple_state(saved_at=local_noon(local_day(30)), day=_day(30))
    state.emotions["joy"].snapshot = [_snap(n) for n in range(1, 30)]
    save(persona, state)
    dead_battery = local_noon(date(2020, 1, 1))
    install(persona, now=dead_battery).note_active(dead_battery)
    assert state_of(persona).active_day == _day(30)
    fixed = local_noon(local_day(31))
    install(persona, now=fixed).note_active(fixed)
    assert [d.day for d in state_of(persona).emotions["joy"].snapshot] == [_day(n) for n in range(1, 31)]


# --- a backup recovery after a rewind -------------------------------------------------------------------------------

_CORRECTED = local_noon(local_day(11)) + timedelta(hours=1)  # the clock at the recovery
_WRONG = local_noon(local_day(22)) - timedelta(hours=1)  # when the entries below were made, on the wrong clock


def _backup_after_the_rewind() -> EngineState:
    state = simple_state(saved_at=local_noon(local_day(11)), day=_day(11))
    state.emotions["joy"].snapshot = [_snap(n) for n in (8, 9, 10)]
    return state


_BACKUPS = {
    "a backup from after the correction": _backup_after_the_rewind,
    "a backup from during the jump": lambda: _forward_state(real=10, wrong_until=22),
}


def _recover(root: Path, backup: EngineState, rows: list[Memory] | None = None, changes: list[Event] | None = None) -> Average:
    """Recover a persona whose only usable state is `backup`, on the corrected clock; joy's short average after it."""
    persona = make_persona(root, rows or [])
    save_as_backup(persona, backup)
    for event in changes or []:
        assert engine_files.append_change(persona, event)
    install(persona, now=_CORRECTED).note_active(_CORRECTED)
    assert engine_files.read_state(persona).caught_up
    return state_of(persona).emotions["joy"].short


@pytest.mark.large_grid(
    reason="#660: each kind of future entry (memory, showing, mood change) must stay out of the catch-up from a backup "
    "saved after the correction and from one saved during the jump; the design first got the second case wrong",
    ids=6,
)
@pytest.mark.parametrize("backup", _BACKUPS.values(), ids=_BACKUPS)
@pytest.mark.parametrize(
    ("rows", "changes"),
    [
        ([row(_WRONG, mid="m")], []),
        ([row(local_noon(local_day(5)), accessed=_WRONG, mid="m")], []),
        ([], [change(_WRONG)]),
    ],
    ids=["a memory", "a showing", "a mood change"],
)
def test_a_recovery_after_a_corrected_clock_does_not_count_a_future_entry_again(
    tmp_path: Path, backup: Callable[[], EngineState], rows: list[Memory], changes: list[Event]
) -> None:
    # The entry was made on the wrong clock and folded then, so the backup holds it already.
    assert _recover(tmp_path / "entry", backup(), rows, changes) == _recover(tmp_path / "control", backup())


@pytest.mark.no_base_failure(reason="#660 pins that a real showing of a memory dated later than now still folds; it does on base too")
def test_a_recovery_still_counts_a_showing_at_the_real_time_of_a_memory_dated_later_than_now(tmp_path: Path) -> None:
    shown = row(_WRONG, accessed=_CORRECTED - timedelta(minutes=30), mid="m")
    control = _recover(tmp_path / "control", _backup_after_the_rewind())
    assert _recover(tmp_path / "shown", _backup_after_the_rewind(), [shown]).weight > control.weight + 0.5


def _local_midnight(n: int) -> datetime:
    return datetime.combine(local_day(n), time.min).astimezone(UTC)


@pytest.mark.no_base_failure(
    reason="#660 pins the lock-wait race the rewind must leave alone; the base code has no rewind, so it passes there"
)
@pytest.mark.parametrize("present", [True, False], ids=["a present emotion", "no present emotion"])
def test_a_drain_that_read_its_clock_before_another_pass_closed_the_day_does_not_rewind(persona: Path, present: bool) -> None:
    # Another pass closed day 10 one second after midnight: open day 11, saved at 00:00:01. This drain read its clock at
    # 23:59:59 on day 10, before waiting for the lock; under the lock the clock reads 00:00:02.
    saved = _local_midnight(11) + timedelta(seconds=1)
    state = simple_state(saved_at=saved, day=_day(11))
    if present:
        state.emotions["joy"].snapshot = [_snap(10)]
    else:
        state.emotions = {}  # no present emotion: the close appended no snapshot
    save(persona, state)
    install(persona, now=saved + timedelta(seconds=1)).note_active(_local_midnight(11) - timedelta(seconds=1))
    after = state_of(persona)
    assert after.active_day == _day(11)
    assert after.saved_at >= saved


def test_the_direct_apply_rewinds_too(persona: Path) -> None:
    save(persona, _forward_state(real=10, wrong_until=22))
    clock = local_noon(local_day(11))
    install(persona, now=clock)._apply_direct([showing("m1", clock, {"joy": 5.0})])
    state = state_of(persona)
    assert state.active_day == _day(11) and state.saved_at == clock
    assert state.emotions["joy"].last_entry_day == _day(11)


@pytest.mark.no_base_failure(
    reason="#660 pins that a rebuild after a corrected clock needs no rewind: it starts from a fresh state, so it passes on base"
)
def test_a_recovery_rebuild_after_a_corrected_clock_has_no_future_day(tmp_path: Path) -> None:
    persona = make_persona(tmp_path / "persona", [row(local_noon(local_day(9)), emotions={"joy": 6.0}, mid="a")])
    forward = _forward_state(real=10, wrong_until=22)
    forward.switch_over_at = local_noon(local_day(0))  # a recovery carries the switch-over time from the state it replaces
    save(persona, forward)
    clock = local_noon(local_day(11))
    engine_rebuild.rebuild(persona, "recovery", clock, faded_emotions_of=engine_rebuild._stored_emotions, modifier_of=lambda _m: 1.0)
    state = state_of(persona)
    assert state.active_day == _day(11)
    assert all(d.day <= _day(11) for e in state.emotions.values() for d in e.snapshot)


@pytest.mark.parametrize(
    ("clock_day", "copy_day", "copy_snapshots", "main_snapshots", "kept"),
    [(10, 70, (68, 69), (8, 9), ()), (3, 10, (8, 9), (8, 9), (8, 9)), (3, 10, (8, 9), (), (8, 9))],
    ids=["copy-far-ahead", "clock-set-back", "clock-set-back-main-with-no-day"],
)
def test_a_feeling_from_a_copy_saved_far_ahead_brings_the_open_day_no_further_than_tomorrow(
    tmp_path: Path,
    clock_day: int,
    copy_day: int,
    copy_snapshots: tuple[int, ...],
    main_snapshots: tuple[int, ...],
    kept: tuple[int, ...],
) -> None:
    # The main state is open on day 10 and one feeling comes from its only other copy. A main state that is right makes a copy
    # holding only future days follow the clock; with the clock set back behind both, the copy keeps its history.
    persona = make_persona(tmp_path / "persona")
    clock = local_noon(local_day(clock_day))
    ahead = simple_state(saved_at=local_noon(local_day(copy_day)), day=_day(copy_day), switch_over_at=local_noon(local_day(0)))
    ahead.emotions["joy"].snapshot = [_snap(n) for n in copy_snapshots]
    main = simple_state(saved_at=local_noon(local_day(10)), day=_day(10), switch_over_at=local_noon(local_day(0)))
    main.emotions["joy"].snapshot = [_snap(n) for n in main_snapshots]
    save(persona, ahead)
    save(persona, main)  # rotates `ahead` into .bak1
    path = engine_files.state_path(persona)
    data = json.loads(path.read_text(encoding="utf-8"))
    data["emotions"]["joy"] = "not a feeling"
    path.write_text(json.dumps(data), encoding="utf-8")
    engine_rebuild.rebuild(persona, "recovery", clock, faded_emotions_of=engine_rebuild._stored_emotions, modifier_of=lambda _m: 1.0)
    state = state_of(persona)
    assert state.active_day == _day(10)
    assert [d.day for d in state.emotions["joy"].snapshot] == [_day(n) for n in kept]
    later = local_noon(local_day(12))
    install(persona, now=later).note_active(later)
    assert state_of(persona).active_day == _day(12)


@pytest.mark.parametrize(
    ("damage", "corrected"),
    [("one bad feeling in the main file", 11), ("a main file that does not parse", 11), ("its only feeling bad in the main file", 10)],
    ids=["one-bad-feeling", "unparsable", "only-feeling-bad-same-day"],
)
def test_a_repair_from_copies_after_a_corrected_clock_neither_freezes_nor_counts_twice(
    tmp_path: Path, damage: str, corrected: int
) -> None:
    # #660 with #838: the copies were saved on the wrong clock and have counted the row made then already.
    persona = make_persona(tmp_path / "persona", [row(_WRONG, emotions={"joy": 9.0}, mid="m")])
    saved = _forward_state(real=10, wrong_until=22)
    saved.switch_over_at = local_noon(local_day(0))
    save(persona, saved)
    save(persona, saved)  # the second save rotates the first into .bak1
    main = engine_files.state_path(persona)
    if damage == "one bad feeling in the main file":
        data = json.loads(main.read_text(encoding="utf-8"))
        data["emotions"]["grief"] = "not a feeling"
        main.write_text(json.dumps(data), encoding="utf-8")
    elif damage == "its only feeling bad in the main file":
        data = json.loads(main.read_text(encoding="utf-8"))
        data["emotions"]["joy"] = "not a feeling"
        main.write_text(json.dumps(data), encoding="utf-8")
    else:
        main.write_bytes(b"\x00 not json")
    clock = local_noon(local_day(corrected))
    engine_rebuild.rebuild(persona, "recovery", clock, faded_emotions_of=engine_rebuild._stored_emotions, modifier_of=lambda _m: 1.0)
    state = state_of(persona)
    joy = state.emotions["joy"]
    assert state.active_day == _day(11)  # day 10 has its snapshot, so the open day comes back to day 11 at the earliest
    assert [d.day for d in joy.snapshot] == [_day(8), _day(9), _day(10)]
    assert joy.short.avg <= 4.0
    later = local_noon(local_day(12))
    install(persona, now=later).note_active(later)
    assert state_of(persona).active_day == _day(12)
