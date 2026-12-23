"""#907: a voice-edit proposal reaches the app whole, and accept applies exactly what the app was given."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock
from zoneinfo import ZoneInfo

import pytest
from fastapi.testclient import TestClient

from brain.bridge import events
from brain.bridge.server import build_app
from brain.initiate.audit import append_audit_row, iter_initiate_audit_full
from brain.initiate.review import run_initiate_review_tick
from brain.initiate.schemas import AuditRow
from brain.initiate.voice_reflection import run_voice_reflection_tick
from brain.soul.store import SoulStore
from tests.unit.brain.initiate.test_review import _promote_all_reflection_run

_NOON = datetime(2026, 5, 16, 14, 0, tzinfo=ZoneInfo("America/Los_Angeles"))
_VOICE = "start\none\ntwo\n\n- a bullet\nend\n"


@pytest.fixture
def persona(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr("brain.initiate.review.reflection_run", _promote_all_reflection_run)
    persona_dir = tmp_path / "p"
    persona_dir.mkdir()
    (persona_dir / "voice.md").write_text(_VOICE, encoding="utf-8")
    return persona_dir


def _propose(persona: Path, **answer: Any) -> dict[str, Any]:
    """Run the model's answer through the reflection and review ticks; return the event the app gets."""
    reflection = json.dumps(
        {"should_propose": True, "rationale": "it no longer fits", "evidence": ["a", "b", "c"], **answer}
    )
    run_voice_reflection_tick(
        persona,
        provider=MagicMock(complete=MagicMock(return_value=reflection)),
        crystallizations=[],
        dreams=[],
        companion_name="Nell",
    )
    captured: list[dict[str, Any]] = []
    events.set_publisher(captured.append)  # autouse conftest resets after the test
    run_initiate_review_tick(
        persona,
        provider=MagicMock(complete=MagicMock(return_value='{"decision": "send_quiet", "reasoning": "yes"}')),
        voice_template=_VOICE,
        now=_NOON,
    )
    [event] = [e for e in captured if e["type"] == "initiate_delivered"]
    return event


def _accept(persona: Path, audit_id: str, with_edits: str | None = None):
    with TestClient(build_app(persona_dir=persona, client_origin="tests")) as client:
        return client.post("/initiate/voice-edit/accept", json={"audit_id": audit_id, "with_edits": with_edits})


def _voice(persona: Path) -> str:
    return (persona / "voice.md").read_text(encoding="utf-8")


def _evolutions(persona: Path) -> list[tuple[str, str]]:
    store = SoulStore(str(persona / "crystallizations.db"))
    try:
        return [(e.old_text, e.new_text) for e in store.list_voice_evolution()]
    finally:
        store.close()


@pytest.mark.parametrize(
    "diff",
    ["- one\n- two\n+ ONE\n+ TWO", "-one\n+ONE", ""],
    ids=["several-lines", "standard-diff", "no-diff"],
)
def test_the_app_gets_the_whole_edit_and_accept_applies_it(persona: Path, diff: str) -> None:
    """The model's own old and new text count, whatever its diff looks like."""
    event = _propose(persona, diff=diff, old_text="one\ntwo", new_text="ONE\nTWO\nTHREE")

    assert (event["old_text"], event["new_text"]) == ("one\ntwo", "ONE\nTWO\nTHREE")
    assert event["cannot_apply"] is None

    r = _accept(persona, event["audit_id"])
    assert r.status_code == 200, r.text
    assert _voice(persona) == _VOICE.replace("one\ntwo", "ONE\nTWO\nTHREE")
    assert _evolutions(persona) == [("one\ntwo", "ONE\nTWO\nTHREE")]


@pytest.mark.parametrize(
    "answer",
    [
        {"diff": "+ only added", "old_text": "", "new_text": "only added"},
        {"diff": "- one\n+ ONE", "old_text": "one", "new_text": None},
        {"diff": "- gone\n+ here", "old_text": "gone", "new_text": "here"},
    ],
    ids=["only-added", "new-text-not-a-string", "old-text-not-in-voice"],
)
def test_an_edit_accept_would_refuse_reaches_the_app_with_the_reason(persona: Path, answer: dict[str, Any]) -> None:
    """The event and the accept route give the same answer, and a refused accept changes nothing."""
    event = _propose(persona, **answer)
    assert event["cannot_apply"]

    r = _accept(persona, event["audit_id"])
    assert (r.status_code, r.json()["detail"]) == (409, event["cannot_apply"])
    assert _voice(persona) == _VOICE
    assert _evolutions(persona) == []
    row = next(r for r in iter_initiate_audit_full(persona) if r.audit_id == event["audit_id"])
    assert row.delivery is not None and row.delivery["current_state"] == "delivered"


def _seed_old_row(persona: Path, diff: str) -> str:
    """An audit row as brains before #907 wrote it: the diff and nothing else about the edit."""
    row = AuditRow(
        audit_id="ia_old",
        candidate_id="ic_old",
        ts="2026-05-11T14:47:09+00:00",
        kind="voice_edit_proposal",
        subject="an edit",
        tone_rendered="an edit",
        decision="send_quiet",
        decision_reasoning="seen three times",
        gate_check={"allowed": True, "reason": None},
        diff=diff,
    )
    row.record_transition("delivered", "2026-05-11T14:47:09+00:00")
    append_audit_row(persona, row)
    return row.audit_id


@pytest.mark.parametrize(
    ("diff", "old_text", "new_text"),
    [
        ("- one\n- two\n+ ONE\n+ TWO", "one\ntwo", "ONE\nTWO"),
        ("-one\n+ONE", "one", "ONE"),
        ("--- a/voice.md\n+++ b/voice.md\n@@ -1,3 +1,3 @@\n start\n-one\n+ONE\n two\n", "one", "ONE"),
        ("-one\n two\n \n-- a bullet\n+ONE\n+- b bullet\n", "one\ntwo\n\n- a bullet", "two\n\nONE\n- b bullet"),
        ("- two\n-\n- - a bullet\n+ TWO\n+\n+ - b bullet", "two\n\n- a bullet", "TWO\n\n- b bullet"),
        ("- one\n  two\n+ ONE", "one\ntwo", "two\nONE"),
        ("-end\n\\ No newline at end of file\n+END\n", "end", "END"),
    ],
    ids=["several-lines", "standard-diff", "headers", "context-and-bullet", "spaced-blank-line", "spaced-context", "no-newline"],
)
def test_an_old_row_with_only_a_diff_is_applied_whole(persona: Path, diff: str, old_text: str, new_text: str) -> None:
    r = _accept(persona, _seed_old_row(persona, diff))
    assert r.status_code == 200, r.text
    assert _voice(persona) == _VOICE.replace(old_text, new_text, 1)
    assert _evolutions(persona) == [(old_text, new_text)]


@pytest.mark.parametrize(
    "diff",
    ["+ only added", "@@ -2 +2 @@\n-one\n+ONE\n@@ -6 +6 @@\n-end\n+END"],
    ids=["only-added", "two-places"],
)
def test_an_old_row_that_names_no_single_passage_is_refused_whole(persona: Path, diff: str) -> None:
    """Applying only the first of two places would drop the second without telling anyone."""
    r = _accept(persona, _seed_old_row(persona, diff))
    assert (r.status_code, r.json()["detail"]) == (409, "It doesn't say which existing text it would replace.")
    assert _voice(persona) == _VOICE


def test_accept_with_edits_replaces_the_whole_passage(persona: Path) -> None:
    event = _propose(persona, diff="", old_text="one\ntwo", new_text="ONE\nTWO")
    r = _accept(persona, event["audit_id"], with_edits="uno\ndos")
    assert r.status_code == 200 and r.json()["user_modified"] is True, r.text
    assert _voice(persona) == _VOICE.replace("one\ntwo", "uno\ndos")
    assert _evolutions(persona) == [("one\ntwo", "uno\ndos")]
