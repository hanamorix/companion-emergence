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
_VOICE = "start\none\ntwo\n\n- a bullet\n  - nested\nend\nagain\nagain\nagain\n"

# The sentences the user reads after "This edit can't be applied."
_NO_PASSAGE = "It doesn't say which existing text it would replace."
_NO_REPLACEMENT = "It doesn't say what the new text would be."
_NOT_FOUND = "The text it would replace isn't in the voice file."
_REPEATED = "The text it would replace appears more than once in the voice file."
_ALREADY_THERE = "The new text is already in the voice file."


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
    ["- one\n- two\n+ ONE\n+ TWO", "-one\n+ONE", "", ["- one", "+ ONE"]],
    ids=["several-lines", "standard-diff", "no-diff", "diff-not-a-string"],
)
def test_the_app_gets_the_whole_edit_and_accept_applies_it(persona: Path, diff: Any) -> None:
    """The model's own old and new text count, whatever its diff looks like."""
    event = _propose(persona, diff=diff, old_text="one\ntwo", new_text="ONE\nTWO\nTHREE")

    assert (event["old_text"], event["new_text"]) == ("one\ntwo", "ONE\nTWO\nTHREE")
    assert event["cannot_apply"] is None

    r = _accept(persona, event["audit_id"])
    assert r.status_code == 200, r.text
    assert _voice(persona) == _VOICE.replace("one\ntwo", "ONE\nTWO\nTHREE")
    assert _evolutions(persona) == [("one\ntwo", "ONE\nTWO\nTHREE")]


@pytest.mark.parametrize(
    ("answer", "reason"),
    [
        ({"diff": "+ only added", "old_text": "", "new_text": "only added"}, _NO_PASSAGE),
        ({"diff": "- one\n+ ONE", "old_text": "one"}, _NO_REPLACEMENT),
        ({"diff": "- gone\n+ here", "old_text": "gone", "new_text": "here"}, _NOT_FOUND),
        ({"diff": "- one\n+ ONE", "old_text": "one", "new_text": ""}, _NO_REPLACEMENT),
        ({"diff": "", "old_text": "one", "new_text": "  "}, _NO_REPLACEMENT),
        ({"diff": "", "old_text": "again\nagain", "new_text": "once"}, _REPEATED),
        ({"diff": "", "old_text": "one"}, _NO_REPLACEMENT),
    ],
    ids=[
        "only-added", "new-text-missing", "old-text-not-in-voice", "new-text-only-in-the-diff", "new-text-blank",
        "repeated", "new-text-missing-and-no-diff",
    ],
)
def test_an_edit_accept_would_refuse_reaches_the_app_with_the_reason(
    persona: Path, answer: dict[str, Any], reason: str
) -> None:
    """The event and the accept route give the same answer, and a refused accept changes nothing."""
    event = _propose(persona, **answer)
    assert event["cannot_apply"] == reason

    r = _accept(persona, event["audit_id"])
    assert (r.status_code, r.json()["detail"]) == (409, event["cannot_apply"])
    assert _voice(persona) == _VOICE
    assert _evolutions(persona) == []
    row = next(r for r in iter_initiate_audit_full(persona) if r.audit_id == event["audit_id"])
    assert row.delivery is not None and row.delivery["current_state"] == "delivered"


@pytest.mark.parametrize(
    ("old_text", "new_text", "shown_old", "shown_new"),
    [
        ("one\n", "ONE", "one", "ONE"),
        ("\none\n  \n","ONE\r\nTWO\r\n", "one", "ONE\nTWO"),
        ("  - nested", "    - NESTED  ", "  - nested", "    - NESTED  "),
        ("one", "", "one", ""),
    ],
    ids=["newline-on-one-side", "blank-edges-and-crlf", "indentation-is-kept", "removal"],
)
def test_the_edges_of_both_texts_never_join_lines(
    persona: Path, old_text: str, new_text: str, shown_old: str, shown_new: str
) -> None:
    """Blank lines at either end are dropped before the app sees the edit; the spaces of a line are its own."""
    event = _propose(persona, diff="", old_text=old_text, new_text=new_text)
    assert (event["old_text"], event["new_text"]) == (shown_old, shown_new)
    r = _accept(persona, event["audit_id"])
    assert r.status_code == 200, r.text
    assert _voice(persona) == _VOICE.replace(shown_old, shown_new)


def test_accepting_twice_applies_the_edit_once(persona: Path) -> None:
    """`two` is still in the file after the first accept, so only the saved voice evolution tells them apart."""
    event = _propose(persona, diff="", old_text="two", new_text="two\nadded line")
    first = _accept(persona, event["audit_id"], with_edits="two\nmy line")
    again = _accept(persona, event["audit_id"])
    assert (first.status_code, again.status_code) == (200, 200), again.text
    assert again.json() == first.json()
    assert _voice(persona) == _VOICE.replace("two", "two\nmy line")
    assert _evolutions(persona) == [("two", "two\nmy line")]


def test_an_edit_whose_evolution_was_never_saved_is_not_applied_twice(
    persona: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """What a crash (or a failed save) after the file write leaves: the edit in the file and no evolution. The next accept
    is refused, because the new text is already there."""
    event = _propose(persona, diff="", old_text="two", new_text="two\nadded line")

    def fail(self: SoulStore, ev: object) -> None:
        raise OSError("not saved")

    with monkeypatch.context() as m:
        m.setattr(SoulStore, "save_voice_evolution", fail)
        _accept(persona, event["audit_id"])
    assert _evolutions(persona) == []
    once = _VOICE.replace("two", "two\nadded line")
    assert _voice(persona) == once

    r = _accept(persona, event["audit_id"])
    assert (r.status_code, r.json()["detail"]) == (409, _ALREADY_THERE)
    assert _voice(persona) == once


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


@pytest.mark.parametrize(
    "diff",
    ["-  - nested\n+  - NESTED\n+  - more", "-one\n-\n+ONE"],
    ids=["indentation-read-as-the-signs-space", "a-blank-line-the-file-does-not-have"],
)
def test_an_old_row_whose_diff_is_not_whole_lines_of_the_file_is_refused(persona: Path, diff: str) -> None:
    """A misread diff can still match part of a line; applying it would lose indentation or join two lines."""
    r = _accept(persona, _seed_old_row(persona, diff))
    assert (r.status_code, r.json()["detail"]) == (409, _NOT_FOUND)
    assert _voice(persona) == _VOICE


def test_accept_with_edits_replaces_the_whole_passage(persona: Path) -> None:
    event = _propose(persona, diff="", old_text="one\ntwo", new_text="ONE\nTWO")
    r = _accept(persona, event["audit_id"], with_edits="uno\ndos")
    assert r.status_code == 200 and r.json()["user_modified"] is True, r.text
    assert _voice(persona) == _VOICE.replace("one\ntwo", "uno\ndos")
    assert _evolutions(persona) == [("one\ntwo", "uno\ndos")]
