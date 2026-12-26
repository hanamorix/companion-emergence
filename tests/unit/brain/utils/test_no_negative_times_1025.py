"""#1025: what she reads about when something happened is never negative after the computer's clock ran ahead."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from brain.engines.daemon_state import DaemonFireEntry, DaemonState, get_residue_context
from brain.felt_time.prompt import render_prompt_context
from brain.felt_time.state import Anchor, FeltTimeState
from brain.felt_time.tool import _serialise_state
from brain.health.json_io import append_jsonl
from brain.utils.memory import days_since_human

NOW = datetime.now(UTC)
YEAR = timedelta(days=365)


def test_felt_time_says_zero_hours_in_her_prompt_and_in_the_tool() -> None:
    ahead = (NOW + YEAR).isoformat()
    dream = Anchor(type="dream", ts=ahead, label="the lake", source_ref="dreams.log.jsonl:1")
    opened = Anchor(type="arc", ts=ahead, label="the garden", source_ref="arcs.jsonl:1", event_type="arc_opened")
    state = FeltTimeState(lived_age_hours=5.0, anchors={"dream": dream}, arc_anchors=[opened])
    text = render_prompt_context(state, now=NOW)
    assert 'last dream: 0 hours ago — "the lake"' in text and 'open thread: "the garden" since 0 hours ago' in text
    assert _serialise_state(state)["anchors"]["dream"]["hours_ago"] == 0.0


@pytest.mark.parametrize(
    ("ahead", "expected"),
    [(timedelta(hours=3), 'Previous dream (0h ago): "a lake"'), (timedelta(hours=47), 'Previous dream (0h ago): "a lake"'), (YEAR, "")],
    ids=["three hours", "just inside two days", "a year"],
)
def test_recent_activity_is_not_from_the_future(ahead: timedelta, expected: str) -> None:
    """Older than two days is left out of her prompt, and so is a time that far ahead: it can't be real."""
    fire = DaemonFireEntry(timestamp=NOW + ahead, dominant_emotion="calm", intensity=3, theme="t", summary="a lake")
    assert get_residue_context(DaemonState(last_dream=fire), now=NOW) == expected


def test_the_user_last_wrote_zero_days_ago_not_minus_a_year(tmp_path: Path) -> None:
    turn = {"speaker": "user", "text": "hello", "ts": (NOW + YEAR).isoformat()}
    append_jsonl(tmp_path / "active_conversations" / "s1.jsonl", turn)
    assert days_since_human(NOW, persona_dir=tmp_path) == 0.0
