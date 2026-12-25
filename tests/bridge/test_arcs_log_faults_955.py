"""#955: a write cut short, or a clock that ran ahead, costs the arcs no moment. Through the supervisor's pass."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

import brain.narrative_memory as narrative_memory
import brain.narrative_memory.state as narrative_state
from brain.bridge.central_cadence import GatedJob, JobOutcome, run_central_pass
from brain.narrative_memory.arc import Arc, ArcMember
from brain.narrative_memory.state import STATE_FILENAME, ArcsState, load_or_recover, save_state
from tests.bridge.test_narrative_pass_moments_676 import (
    _CURSOR,
    _arcs_pass,
    _growth,
    _members,
    _memory,
    _open,
    ready,  # noqa: F401 - the fixture
)

_TEN = datetime(2026, 12, 20, 10, tzinfo=UTC)  # the fixture's cursor


def _arcs(persona_dir: Path) -> list[tuple[str, list[str]]]:
    return sorted((a.title, _members(a)) for a in _open(persona_dir))


def _hold(persona_dir: Path, name: str, *, age: float) -> None:
    """An open arc, in the state and in the log."""
    held = Arc(
        id=name, state="open", seed_anchor_type="soul", seed_anchor_ref=name, seed_memory_ids=(f"{name}1",), title=name,
        opened_at_iso=_CURSOR, lived_age_at_open=age, last_extended_at_iso=_CURSOR, closed_at_iso=None,
        lived_age_at_close=None, members=(ArcMember(f"{name}1", _CURSOR, age, 0.0),),
    )
    narrative_state.append_event(persona_dir, {
        "event": "arc_opened", "arc_id": name, "seed_anchor_type": "soul", "seed_anchor_ref": name,
        "seed_memory_ids": [f"{name}1"], "title": name, "ts_iso": _CURSOR, "lived_age_hours": age,
    })
    save_state(persona_dir, ArcsState(open={name: held}, last_pass_ts_iso=_CURSOR, anchor_cursor_iso=_CURSOR))


def _pass_cut_short(persona_dir: Path, monkeypatch: pytest.MonkeyPatch, lines: int, fragment: int) -> None:
    """A pass whose write leaves only its first lines, and part of the one after them, on the disk."""
    append = narrative_state.append_jsonl

    def cut(path: Path, records: list[dict], **kwargs: object) -> None:
        before = path.stat().st_size
        append(path, records, **kwargs)
        rows = path.read_bytes()[before:].splitlines(keepends=True)
        assert len(rows) == 7, "the whole write: an arc and its two, one joining, an arc and its one, and the extension"
        with path.open("rb+") as f:
            f.truncate(before + sum(map(len, rows[:lines])) + fragment)
        raise OSError(28, "No space left on device")

    with monkeypatch.context() as patch:
        patch.setattr(narrative_state, "append_jsonl", cut)
        with pytest.raises(OSError):
            _arcs_pass(persona_dir)


@pytest.mark.parametrize(
    ("lines", "fragment"),
    [pytest.param(0, 9, marks=pytest.mark.no_base_failure(reason="main never counted a lone fragment either")), (1, 0), (3, 9), (4, 0), (6, 0), (6, 9)],
)
def test_a_write_cut_short_is_taken_again_whole(
    ready: Path, monkeypatch: pytest.MonkeyPatch, lines: int, fragment: int  # noqa: F811
) -> None:
    """Feelings of one growth tick share their time, so the time of the last line that got through says nothing."""
    _hold(ready, "held", age=499.0)
    at = _TEN + timedelta(hours=1)
    _growth(ready, "emotion_added", "stillness", ("a", "b"), at)
    _growth(ready, "emotion_added", "tide", ("held1", "z"), at)
    _growth(ready, "emotion_added", "drift", ("c",), at)
    _growth(ready, "emotion_added", "again", ("c", "d"), at)
    _pass_cut_short(ready, monkeypatch, lines, fragment)
    for _ in range(2):
        _arcs_pass(ready)
    arcs = [("drift", ["c", "d"]), ("held", ["held1", "z"]), ("stillness", ["a", "b"])]
    assert _arcs(ready) == arcs
    assert not load_or_recover(ready).replayed, "the lines cut short do not count as news"
    for saved in ready.glob(f"{STATE_FILENAME}*"):
        saved.unlink()
    assert _arcs(ready) == arcs, "rebuilt from the log, where the cut-short lines still are"


def _pass_at(persona_dir: Path, monkeypatch: pytest.MonkeyPatch, clock: datetime) -> None:
    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):  # noqa: ANN001, ANN206
            return clock

    with monkeypatch.context() as patch:
        patch.setattr(narrative_memory, "datetime", Clock)
        patch.setattr(narrative_state, "datetime", Clock)
        _arcs_pass(persona_dir)


@pytest.mark.parametrize("ahead", [3, 5, 48])
def test_a_moment_after_a_pass_whose_clock_ran_ahead_is_taken(ready: Path, monkeypatch: pytest.MonkeyPatch, ahead: int) -> None:  # noqa: F811
    """Under the maintenance job's own schedule: its next run is saved ahead too, so it comes after the time that pass saw."""
    _memory(ready)
    _hold(ready, "stale", age=100.0)  # closed by the first pass: a line dated ahead
    _growth(ready, "emotion_added", "before", ("a",), _TEN + timedelta(minutes=30))
    cadence = ready / "cadence" / "maintenance_cadence.json"
    cadence.parent.mkdir(exist_ok=True)
    cadence.write_text(json.dumps({"next_at": _TEN.isoformat()}), encoding="utf-8")

    def look(wall: datetime) -> bool:
        ran = []

        def job() -> JobOutcome:
            _pass_at(ready, monkeypatch, wall)
            ran.append(wall)
            return JobOutcome.COMPLETED

        jobs = [GatedJob("maintenance", run=job, cadence_file=cadence.name, interval_s=6 * 3600.0)]
        run_central_pass(ready, jobs, is_idle=lambda: True, slot_available=lambda: True, now_wall=lambda: wall)
        return bool(ran)

    assert look(_TEN + timedelta(hours=1 + ahead)) and _arcs(ready) == [("before", ["a"])]
    _growth(ready, "emotion_added", "after", ("b",), _TEN + timedelta(hours=2))  # the clock is right again
    runs = [hour for hour in range(2, 1 + ahead + 8) if look(_TEN + timedelta(hours=hour))]
    assert runs == [1 + ahead + 6]
    assert _arcs(ready) == [("after", ["b"]), ("before", ["a"])]


def test_the_place_kept_is_the_last_moment_read(ready: Path) -> None:  # noqa: F811
    for minutes, name in ((10, "first"), (40, "last")):
        _growth(ready, "emotion_added", name, (name,), _TEN + timedelta(minutes=minutes))
    _arcs_pass(ready)
    kept = load_or_recover(ready).anchor_cursor_iso
    assert kept is not None and datetime.fromisoformat(kept) == _TEN + timedelta(minutes=40)


@pytest.mark.no_base_failure(reason="holds on main too; guards against finding the place in the log again, as the first version of #991 did")
def test_a_moment_that_added_nothing_is_not_taken_again(ready: Path, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    """It leaves no line in the log. Taken again after its arc closed, it would open a second one."""
    _memory(ready)
    _hold(ready, "stale", age=100.0)
    _growth(ready, "emotion_added", "again", ("stale1",), _TEN + timedelta(minutes=30))
    _pass_at(ready, monkeypatch, _TEN + timedelta(hours=6))
    _pass_at(ready, monkeypatch, _TEN + timedelta(hours=2))
    _pass_at(ready, monkeypatch, _TEN + timedelta(hours=7))
    assert _arcs(ready) == []
