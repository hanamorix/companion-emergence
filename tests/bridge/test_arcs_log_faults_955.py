"""#955: a write cut short, or a clock that ran ahead, costs the arcs no moment. Through the supervisor's pass."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

import brain.narrative_memory as narrative_memory
import brain.narrative_memory.state as narrative_state
from brain.narrative_memory.arc import Arc, ArcMember
from brain.narrative_memory.state import LOG_FILENAME, ArcsState, save_state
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


_NOT_A_WHOLE_LINE = pytest.mark.no_base_failure(reason="main never counted a lone fragment either; guards the clean-up")


@pytest.mark.parametrize(
    ("lines", "fragment"), [pytest.param(0, 9, marks=_NOT_A_WHOLE_LINE), (1, 0), (3, 9), (4, 0), (6, 0), (6, 9)]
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
    assert _arcs(ready) == [("drift", ["c", "d"]), ("held", ["held1", "z"]), ("stillness", ["a", "b"])]
    rows = [json.loads(r) for r in (ready / LOG_FILENAME).read_text(encoding="utf-8").splitlines() if r.endswith("}")]
    assert [r["title"] for r in rows if r["event"] == "arc_opened"] == ["held", "stillness", "drift"], "none logged twice"


def _pass_at(persona_dir: Path, monkeypatch: pytest.MonkeyPatch, clock: datetime) -> None:
    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):  # noqa: ANN001, ANN206
            return clock

    with monkeypatch.context() as patch:
        patch.setattr(narrative_memory, "datetime", Clock)
        patch.setattr(narrative_state, "datetime", Clock)
        _arcs_pass(persona_dir)


def _one_pass_five_hours_ahead(persona_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """At 11:00 the clock says 16:00. That pass takes a moment, and closes an arc: a line dated 16:00."""
    _memory(persona_dir)
    _hold(persona_dir, "stale", age=100.0)
    _growth(persona_dir, "emotion_added", "before", ("a",), _TEN + timedelta(minutes=30))
    _pass_at(persona_dir, monkeypatch, _TEN + timedelta(hours=6))
    assert _arcs(persona_dir) == [("before", ["a"])]


def test_a_moment_after_a_pass_whose_clock_ran_ahead_is_taken(ready: Path, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    _one_pass_five_hours_ahead(ready, monkeypatch)
    _growth(ready, "emotion_added", "after", ("b",), _TEN + timedelta(hours=1, minutes=30))
    _pass_at(ready, monkeypatch, _TEN + timedelta(hours=2))
    assert _arcs(ready) == [("after", ["b"]), ("before", ["a"])]


def test_a_moment_is_taken_when_the_time_reaches_a_line_dated_ahead(ready: Path, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    _one_pass_five_hours_ahead(ready, monkeypatch)
    _pass_at(ready, monkeypatch, _TEN + timedelta(hours=5))
    _growth(ready, "emotion_added", "after", ("b",), _TEN + timedelta(hours=5, minutes=30))
    _pass_at(ready, monkeypatch, _TEN + timedelta(hours=7))
    assert _arcs(ready) == [("after", ["b"]), ("before", ["a"])]
