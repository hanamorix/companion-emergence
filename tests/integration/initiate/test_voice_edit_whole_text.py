"""#907: a voice-edit proposal reaches the app whole, and accept applies exactly what the app was given."""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock
from zoneinfo import ZoneInfo

import pytest
from fastapi.testclient import TestClient

from brain.bridge import events, shutdown_progress
from brain.bridge.server import build_app
from brain.health import json_io
from brain.initiate import presence_state
from brain.initiate.audit import append_audit_row, iter_initiate_audit_full
from brain.initiate.gates import check_send_allowed
from brain.initiate.review import run_initiate_review_tick
from brain.initiate.schemas import AuditRow
from brain.initiate.user_pattern import compute_user_presence
from brain.initiate.voice_edit import waiting_proposals
from brain.initiate.voice_reflection import run_voice_reflection_tick
from brain.memory.store import MemoryStore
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
_DAMAGED = "The voice file is damaged, so this change cannot be made."
_UNREADABLE = "The voice file cannot be read, so this change cannot be made."


@pytest.fixture
def persona(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr("brain.initiate.review.reflection_run", _promote_all_reflection_run)
    persona_dir = tmp_path / "p"
    persona_dir.mkdir()
    (persona_dir / "voice.md").write_text(_VOICE, encoding="utf-8")
    return persona_dir


def _propose(persona: Path, **answer: Any) -> dict[str, Any]:
    """Run the model's answer through the reflection and review ticks; return the event the app gets."""
    [event] = _review(persona, '{"decision": "send_quiet", "reasoning": "yes"}', **answer)
    return event


def _review(persona: Path, answer_of_review: str | Exception, **answer: Any) -> list[dict[str, Any]]:
    """The same two ticks with any review answer; the events the app gets, none when the proposal isn't sent."""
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
        provider=MagicMock(complete=MagicMock(side_effect=[answer_of_review])),
        voice_template=_VOICE,
        now=_NOON,
    )
    return [e for e in captured if e["type"] == "initiate_delivered"]


def _accept(persona: Path, audit_id: str, with_edits: str | None = None):
    with TestClient(build_app(persona_dir=persona, client_origin="tests")) as client:
        return client.post("/initiate/voice-edit/accept", json={"audit_id": audit_id, "with_edits": with_edits})


def _reject(persona: Path, audit_id: str):
    with TestClient(build_app(persona_dir=persona, client_origin="tests")) as client:
        return client.post("/initiate/voice-edit/reject", json={"audit_id": audit_id})


def _voice(persona: Path) -> str:
    return (persona / "voice.md").read_text(encoding="utf-8")


def _evolutions(persona: Path) -> list[tuple[str, str]]:
    store = SoulStore(str(persona / "crystallizations.db"))
    try:
        return [(e.old_text, e.new_text) for e in store.list_voice_evolution()]
    finally:
        store.close()


def _recorded(persona: Path) -> tuple[object, ...]:
    """Everything an answer can write: the voice file, the audit log, the evolutions and the memories."""
    store = MemoryStore(persona / "memories.db")
    try:
        memories = [m.content for m in store.list_active()]
    finally:
        store.close()
    audit = (persona / "initiate_audit.jsonl").read_text(encoding="utf-8")
    return _voice(persona), audit, _evolutions(persona), memories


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
    ("break_voice", "arrives", "reason"),
    [
        ("damaged-before-it-arrives", _DAMAGED, _DAMAGED),
        ("damaged-before-accept", None, _DAMAGED),
        ("unreadable-before-accept", None, _UNREADABLE),
    ],
)
def test_a_voice_file_that_cannot_be_used_is_named_as_the_reason(
    persona: Path, monkeypatch: pytest.MonkeyPatch, break_voice: str, arrives: str | None, reason: str
) -> None:
    """#838 B72: not "the text isn't in the file". Damaged: no backup copy to read instead."""
    voice = persona / "voice.md"
    answer = {"diff": "- one\n+ ONE", "old_text": "one", "new_text": "ONE"}
    if break_voice == "damaged-before-it-arrives":
        voice.write_bytes(b"\x00")
    event = _propose(persona, **answer)
    assert event["cannot_apply"] == arrives

    if break_voice == "damaged-before-accept":
        voice.write_bytes(b"\x00")
    if break_voice == "unreadable-before-accept":
        real = json_io.read_bytes_stat

        def held(path):
            if Path(path) == voice:
                raise PermissionError("held by another program")
            return real(path)

        monkeypatch.setattr(json_io, "read_bytes_stat", held)
    before = voice.read_bytes()
    r = _accept(persona, event["audit_id"])
    assert (r.status_code, r.json()["detail"]) == (409, reason)
    assert voice.read_bytes() == before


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
        ({"diff": "", "old_text": "aga", "new_text": "x"}, _REPEATED),
        ({"diff": "", "old_text": "tar", "new_text": "start"}, _ALREADY_THERE),
    ],
    ids=[
        "only-added", "new-text-missing", "old-text-not-in-voice", "new-text-only-in-the-diff", "new-text-blank",
        "repeated", "new-text-missing-and-no-diff", "part-of-a-line-repeated", "part-of-a-line-already-there",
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
        ("one", "end", "one", "end"),
    ],
    ids=["newline-on-one-side", "blank-edges-and-crlf", "indentation-is-kept", "removal", "new-text-also-elsewhere"],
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


def test_half_an_emoji_is_shown_and_applied_the_same(persona: Path) -> None:
    """A model's JSON escape can leave half an emoji in her words; no file or answer can hold one."""
    event = _propose(persona, old_text="two", new_text="TWO \ud83d", rationale="because \ud83d")
    with TestClient(build_app(persona_dir=persona, client_origin="tests")) as client:
        (waiting,) = client.get("/persona/state").json()["voice_edits_waiting"]
    assert (waiting["new_text"], waiting["cannot_apply"]) == ("TWO ?", None)
    r = _accept(persona, event["audit_id"])
    assert (r.status_code, r.json()["applied"]) == (200, "TWO ?")
    assert _evolutions(persona) == [("two", "TWO ?")]


def test_accepting_twice_applies_the_edit_once(persona: Path) -> None:
    """`two` is still in the file after the first accept, so only the saved voice evolution tells them apart."""
    event = _propose(persona, diff="", old_text="two", new_text="two\nadded line")
    first = _accept(persona, event["audit_id"], with_edits="two\nmy line")
    again = _accept(persona, event["audit_id"])
    assert (first.status_code, again.status_code) == (200, 200), again.text
    assert again.json() == first.json()
    assert _voice(persona) == _VOICE.replace("two", "two\nmy line")
    assert _evolutions(persona) == [("two", "two\nmy line")]


def test_other_words_for_an_edit_already_applied_are_refused_not_dropped(persona: Path) -> None:
    """An "ok" would close the panel with the user's own words in it, as if they had been saved."""
    event = _propose(persona, diff="", old_text="two", new_text="TWO")
    assert _accept(persona, event["audit_id"]).status_code == 200
    r = _accept(persona, event["audit_id"], with_edits="my own words")
    assert (r.status_code, r.json().get("detail")) == (409, "It was already applied, with other text.")
    assert _accept(persona, event["audit_id"], with_edits="TWO").status_code == 200
    assert _voice(persona) == _VOICE.replace("two", "TWO")
    assert _evolutions(persona) == [("two", "TWO")]


def test_reject_after_an_edit_was_applied_changes_nothing(persona: Path) -> None:
    """The edit is in the voice file, so the memory must not say it was turned away."""
    event = _propose(persona, diff="", old_text="two", new_text="TWO")
    _accept(persona, event["audit_id"])

    before = _recorded(persona)
    assert _reject(persona, event["audit_id"]).json() == {"ok": True}
    assert _recorded(persona) == before


@pytest.mark.parametrize("action", ["accept", "reject"])
def test_nothing_is_changed_when_the_saved_evolutions_cannot_be_read(persona: Path, action: str) -> None:
    """Then nobody knows whether the edit was applied before. The app tells the user that it failed."""
    event = _propose(persona, diff="", old_text="two", new_text="TWO")
    (persona / "crystallizations.db").write_bytes(b"not a database" * 100)
    app = build_app(persona_dir=persona, client_origin="tests")
    with TestClient(app, raise_server_exceptions=False) as client:
        r = client.post(f"/initiate/voice-edit/{action}", json={"audit_id": event["audit_id"]})
    assert r.status_code == 500
    assert _voice(persona) == _VOICE
    row = next(r for r in iter_initiate_audit_full(persona) if r.audit_id == event["audit_id"])
    assert row.delivery is not None and row.delivery["current_state"] == "delivered"


@pytest.mark.parametrize("new_text", ["two\nadded line", "TWO"], ids=["old-text-still-there", "old-text-gone"])
def test_an_edit_whose_evolution_was_never_saved_is_not_applied_twice(
    persona: Path, monkeypatch: pytest.MonkeyPatch, new_text: str
) -> None:
    """What a crash (or a failed save) after the file write leaves: the edit in the file and no evolution. The next accept
    is refused, and the reason says the edit may be in already: nothing on disk proves that this edit put it there."""
    event = _propose(persona, diff="", old_text="two", new_text=new_text)

    def fail(self: SoulStore, ev: object) -> None:
        raise OSError("not saved")

    with monkeypatch.context() as m:
        m.setattr(SoulStore, "save_voice_evolution", fail)
        _accept(persona, event["audit_id"])
    assert _evolutions(persona) == []
    once = _VOICE.replace("two", new_text)
    assert _voice(persona) == once

    r = _accept(persona, event["audit_id"])
    assert (r.status_code, r.json()["detail"]) == (409, "An earlier Accept may have applied it already.")
    assert _voice(persona) == once


@pytest.mark.parametrize(
    ("old_text", "new_text", "shown_old", "shown_new"),
    [
        ("tar", "- TAR", "start", "s- TARt"),
        ("ne\nt", "X", "one\ntwo", "oXwo"),
        ("- nested", "", "  - nested", ""),
    ],
    ids=["one-line", "two-lines", "only-the-indentation-would-be-left"],
)
def test_part_of_a_line_is_shown_and_replaced_as_the_whole_line(
    persona: Path, old_text: str, new_text: str, shown_old: str, shown_new: str
) -> None:
    """Shown as `- tar` / `+ - TAR`, the first edit would read as two whole lines and give `s- TARt`."""
    event = _propose(persona, diff="", old_text=old_text, new_text=new_text)
    assert (event["old_text"], event["new_text"], event["cannot_apply"]) == (shown_old, shown_new, None)
    r = _accept(persona, event["audit_id"])
    assert r.status_code == 200, r.text
    assert _voice(persona) == _VOICE.replace(shown_old, shown_new)
    assert _evolutions(persona) == [(shown_old, shown_new)]


def test_part_of_the_last_line_of_a_file_with_windows_line_ends(persona: Path) -> None:
    (persona / "voice.md").write_bytes(b"first\r\nthe last")
    event = _propose(persona, diff="", old_text="last", new_text="LAST\r\nmore")
    assert (event["old_text"], event["new_text"], event["cannot_apply"]) == ("the last", "the LAST\nmore", None)
    assert _accept(persona, event["audit_id"]).status_code == 200
    assert _voice(persona) == "first\nthe LAST\nmore"


def test_an_edit_is_refused_when_the_voice_file_is_gone(persona: Path) -> None:
    event = _propose(persona, diff="", old_text="one", new_text="ONE")
    (persona / "voice.md").unlink()
    r = _accept(persona, event["audit_id"])
    assert (r.status_code, r.json().get("detail")) == (409, _NOT_FOUND)
    assert not (persona / "voice.md").exists()


def test_an_edit_is_refused_when_its_line_has_grown_since_it_was_shown(persona: Path) -> None:
    """The user agreed to `one` becoming `ONE`, not to `ONE and more`."""
    event = _propose(persona, diff="", old_text="one", new_text="ONE")
    grown = _VOICE.replace("one", "one and more")
    (persona / "voice.md").write_text(grown, encoding="utf-8")
    r = _accept(persona, event["audit_id"])
    assert (r.status_code, r.json().get("detail")) == (409, _NOT_FOUND)
    assert _voice(persona) == grown


def test_the_users_own_words_are_not_put_in_twice_after_a_crash(
    persona: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The check looks for the words that would be written, not for the proposed ones."""
    event = _propose(persona, diff="", old_text="two", new_text="two\nadded line")
    with monkeypatch.context() as m:
        m.setattr(SoulStore, "save_voice_evolution", MagicMock(side_effect=OSError("not saved")))
        _accept(persona, event["audit_id"], with_edits="two\nmy line")
    r = _accept(persona, event["audit_id"], with_edits="two\nmy line")
    assert r.status_code == 409, r.text
    assert _voice(persona) == _VOICE.replace("two", "two\nmy line")


def _seed_old_row(persona: Path, diff: str, audit_id: str = "ia_old", kind: Any = "voice_edit_proposal") -> str:
    """An audit row as brains before #907 wrote it: the diff and nothing else about the edit."""
    row = AuditRow(
        audit_id=audit_id,
        candidate_id="ic_old",
        ts="2026-05-11T14:47:09+00:00",
        kind=kind,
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
        ("-one\r\n-two\r\n+ONE\r\n", "one\ntwo", "ONE"),
    ],
    ids=[
        "several-lines", "standard-diff", "headers", "context-and-bullet", "spaced-blank-line", "spaced-context", "no-newline",
        "windows-line-ends",
    ],
)
def test_an_old_row_with_only_a_diff_is_applied_whole(persona: Path, diff: str, old_text: str, new_text: str) -> None:
    r = _accept(persona, _seed_old_row(persona, diff))
    assert r.status_code == 200, r.text
    assert _voice(persona) == _VOICE.replace(old_text, new_text, 1)
    assert _evolutions(persona) == [(old_text, new_text)]


def test_a_removed_line_that_starts_with_dashes_is_not_read_as_a_header(persona: Path) -> None:
    (persona / "voice.md").write_text("start\n-- a dash\nend\n", encoding="utf-8")
    r = _accept(persona, _seed_old_row(persona, "--- a dash\n-end\n+END"))
    assert r.status_code == 200, r.text
    assert _voice(persona) == "start\nEND\n"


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


@pytest.mark.parametrize(
    ("later_state", "with_edits"),
    [(None, None), (None, "my own words"), ("read", None), ("replied_explicit", "my own words")],
    ids=["as-proposed", "with-edits", "read-later", "replied-later-with-edits"],
)
def test_a_rejected_edit_is_not_applied_by_a_later_accept(
    persona: Path, later_state: str | None, with_edits: str | None
) -> None:
    """#926: a second window, or a late click. Another state recorded after the "no" doesn't take it back."""
    event = _propose(persona, diff="", old_text="two", new_text="TWO")
    assert _reject(persona, event["audit_id"]).status_code == 200
    if later_state is not None:
        with TestClient(build_app(persona_dir=persona, client_origin="tests")) as client:
            client.post("/initiate/state", json={"audit_id": event["audit_id"], "new_state": later_state})
    before = _recorded(persona)

    r = _accept(persona, event["audit_id"], with_edits)
    assert (r.status_code, r.json().get("detail")) == (409, "You already rejected it.")
    assert _recorded(persona) == before


@pytest.mark.parametrize(
    ("answer", "decision"),
    [
        ('{"decision": "hold", "reasoning": "not now"}', "hold"),
        ('{"decision": "drop", "reasoning": "no"}', "drop"),
        (OSError("no answer"), "error"),
    ],
    ids=["held", "dropped", "failed"],
)
def test_an_edit_that_was_never_shown_cannot_be_answered(persona: Path, answer: Any, decision: str) -> None:
    """#926: accept is refused. Reject has nothing to turn away, and a memory of the user dismissing it would be untrue."""
    assert _review(persona, answer, diff="", old_text="two", new_text="TWO") == []
    [row] = iter_initiate_audit_full(persona)
    assert (row.decision, row.delivery) == (decision, None)
    before = _recorded(persona)

    r = _accept(persona, row.audit_id, "my own words")
    assert (r.status_code, r.json().get("detail")) == (409, "It was never shown to you.")
    assert _reject(persona, row.audit_id).json() == {"ok": True}
    assert _recorded(persona) == before


@pytest.mark.no_base_failure(reason="#926's refusals must not reach a sent proposal whose delivery was not written down")
def test_a_sent_edit_without_a_delivery_record_can_be_accepted(persona: Path) -> None:
    """The decision to send says that it was shown: the event goes out even when the delivery could not be written."""
    audit_id = _seed_old_row(persona, "- two\n+ TWO")
    path = persona / "initiate_audit.jsonl"
    row = json.loads(path.read_text(encoding="utf-8"))
    del row["delivery"]
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    r = _accept(persona, audit_id)
    assert r.status_code == 200, r.text
    assert _voice(persona) == _VOICE.replace("two", "TWO")


def _waiting(persona: Path) -> list[dict[str, Any]]:
    """The proposals a freshly started bridge gives a freshly opened app (#925)."""
    shutdown_progress.reset_for_tests()  # the bridge stopped before this one was another process
    with TestClient(build_app(persona_dir=persona, client_origin="tests")) as client:
        r = client.get("/persona/state")
    assert r.status_code == 200, r.text
    return r.json()["voice_edits_waiting"]


def test_an_unanswered_edit_is_given_to_the_app_again_as_it_was_shown(persona: Path) -> None:
    """#925: the same fields with the same values as the event, however often the app asks, and asking writes nothing."""
    event = _propose(persona, diff="- one\n+ ONE", old_text="one", new_text="ONE")
    before = _recorded(persona)
    shown = {k: event[k] for k in ("audit_id", "body", "diff", "old_text", "new_text", "cannot_apply")}
    assert _waiting(persona) == [shown]
    assert _waiting(persona) == [shown]
    assert _recorded(persona) == before


def test_only_unanswered_edits_wait_the_oldest_first(persona: Path) -> None:
    """A state that is no answer, `read`, leaves an edit waiting. A reach-out message is not an edit."""
    ids = [_propose(persona, diff="", old_text=t, new_text=t.upper())["audit_id"] for t in ("one", "two", "start", "end")]
    _review(persona, '{"decision": "hold", "reasoning": "not now"}', diff="", old_text="one", new_text="1")
    message = _seed_old_row(persona, "", audit_id="ia_message", kind="message")
    assert [w["audit_id"] for w in _waiting(persona)] == ids
    assert message not in ids

    assert _accept(persona, ids[0]).status_code == 200
    assert _reject(persona, ids[2]).status_code == 200
    with TestClient(build_app(persona_dir=persona, client_origin="tests")) as client:
        for audit_id in (ids[1], ids[2]):
            client.post("/initiate/state", json={"audit_id": audit_id, "new_state": "read"})
    assert [w["audit_id"] for w in _waiting(persona)] == [ids[1], ids[3]]


def test_a_waiting_edit_that_no_longer_fits_the_file_comes_with_the_reason(persona: Path) -> None:
    event = _propose(persona, diff="", old_text="one", new_text="ONE")
    (persona / "voice.md").write_text("start\nend\n", encoding="utf-8")
    [waiting] = _waiting(persona)
    assert (waiting["old_text"], waiting["cannot_apply"]) == ("one", _NOT_FOUND)
    assert _accept(persona, event["audit_id"]).json()["detail"] == _NOT_FOUND


def test_a_waiting_edit_from_before_the_two_texts_is_read_from_its_diff(persona: Path) -> None:
    """And a row that can't be read doesn't hide the ones after it."""
    with (persona / "initiate_audit.jsonl").open("w", encoding="utf-8") as f:
        f.write('{"kind": "voice_edit_proposal", "audit_id": "ia_broken"}\n')
    _seed_old_row(persona, "- one\n- two\n+ ONE")
    [waiting] = _waiting(persona)
    assert (waiting["audit_id"], waiting["old_text"], waiting["new_text"], waiting["cannot_apply"]) == (
        "ia_old", "one\ntwo", "ONE", None,
    )


@pytest.mark.parametrize("held", [False, True], ids=["damaged", "held-by-another-program"])
def test_a_voice_file_that_cannot_be_used_does_not_take_the_state_down(
    persona: Path, monkeypatch: pytest.MonkeyPatch, held: bool
) -> None:
    """A damaged file with no copy: the edit waits with the reason Accept gives (#838 B72). One that cannot be read at all:
    no edit waits, and the state still answers."""
    voice = persona / "voice.md"
    _propose(persona, diff="", old_text="one", new_text="ONE")
    if held:
        real = json_io.read_bytes_stat

        def refused(path):
            if Path(path) == voice:
                raise PermissionError("held by another program")
            return real(path)

        monkeypatch.setattr(json_io, "read_bytes_stat", refused)
    else:
        voice.write_bytes(b"\xff\xfe\xff")
    assert [w["cannot_apply"] for w in _waiting(persona)] == ([] if held else [_DAMAGED])


def _seed_reply_average(persona: Path) -> None:
    """Fifty replies after ten minutes each. The first presence read is the one that seeds from the log, so it goes first."""
    compute_user_presence(persona)
    for _ in range(50):
        presence_state.fold_reply_lag(persona, 600.0)


def _reach_out_after_90_minutes(persona: Path) -> tuple[bool, str | None]:
    """The gate for a quiet reach-out 90 minutes after the last: open at the normal gap (1 h), closed at a widened one (2 h, 6 h)."""
    now = datetime.now(UTC)
    row = AuditRow(
        audit_id="ia_last", candidate_id="ic_last", ts=(now - timedelta(minutes=90)).isoformat(), kind="message",
        subject="hi", tone_rendered="hi", decision="send_quiet", decision_reasoning="", gate_check={},
    )
    append_audit_row(persona, row)
    return check_send_allowed(persona, urgency="quiet", now=now, user_presence=compute_user_presence(persona))


def test_accepting_an_old_edit_is_not_a_slow_reply(persona: Path) -> None:
    """The user answered a request, months later. That says nothing about how fast they reply to her."""
    _seed_reply_average(persona)
    assert _accept(persona, _seed_old_row(persona, "- two\n+ TWO")).status_code == 200
    assert compute_user_presence(persona).response_lag_p50 == 600.0
    assert _reach_out_after_90_minutes(persona) == (True, None)


def test_rejecting_old_edits_is_not_ignoring_her(persona: Path) -> None:
    """Six ignored messages in a row would hold her back for six hours; six answers must not."""
    for n in range(6):
        assert _reject(persona, _seed_old_row(persona, "- two\n+ TWO", audit_id=f"ia_{n}")).status_code == 200
    assert compute_user_presence(persona).ignore_streak == 0
    assert _reach_out_after_90_minutes(persona) == (True, None)


@pytest.mark.no_base_failure(reason="the counterpart of the two tests above: messages count as they did")
def test_a_late_reply_and_ignored_messages_still_hold_her_back(persona: Path) -> None:
    _seed_reply_average(persona)
    ids = [_seed_old_row(persona, "", audit_id=f"ia_{n}", kind="message") for n in range(7)]
    with TestClient(build_app(persona_dir=persona, client_origin="tests")) as client:
        for audit_id in ids[:6]:
            client.post("/initiate/state", json={"audit_id": audit_id, "new_state": "dismissed"})
        assert compute_user_presence(persona).ignore_streak == 6
        assert _reach_out_after_90_minutes(persona) == (False, "quiet_min_gap_not_met")
        client.post("/initiate/state", json={"audit_id": ids[6], "new_state": "replied_explicit"})
    lag = compute_user_presence(persona).response_lag_p50
    assert lag is not None and lag > 14400


def _write_log(persona: Path, *rows: tuple[str, str, timedelta]) -> None:
    """One sent row an hour, oldest first: its kind, the state it ended in and how long after the send."""
    for n, (kind, state, after) in enumerate(rows):
        ts = datetime(2026, 5, 11, 12, 0, tzinfo=UTC) + timedelta(hours=n)
        row = AuditRow(
            audit_id=f"ia_{n}", candidate_id=f"ic_{n}", ts=ts.isoformat(), kind=kind,  # type: ignore[arg-type]
            subject="", tone_rendered="", decision="send_quiet", decision_reasoning="", gate_check={},
        )
        row.record_transition(state, (ts + after).isoformat())  # type: ignore[arg-type]
        append_audit_row(persona, row)


def test_the_first_reply_average_from_the_log_leaves_accepted_edits_out(persona: Path) -> None:
    reply = ("message", "replied_explicit", timedelta(minutes=1))
    _write_log(persona, reply, ("voice_edit_proposal", "replied_explicit", timedelta(days=120)), reply, reply)
    assert compute_user_presence(persona).response_lag_p50 == 60.0


def test_a_rejected_edit_neither_adds_to_the_ignored_messages_nor_ends_them(persona: Path) -> None:
    """An edit that was never answered counts, as before."""
    soon = timedelta(minutes=1)
    _write_log(
        persona, ("message", "replied_explicit", soon), ("message", "dismissed", soon),
        ("voice_edit_proposal", "dismissed", soon), ("message", "dismissed", soon), ("voice_edit_proposal", "unanswered", soon),
    )
    assert compute_user_presence(persona).ignore_streak == 3


def test_a_damaged_log_line_is_reported_once_and_never_quoted(persona: Path, caplog: pytest.LogCaptureFixture) -> None:
    """The app asks every five seconds. The lines round the damaged one still count."""
    _seed_old_row(persona, "- one\n+ ONE", audit_id="ia_before")
    with (persona / "initiate_audit.jsonl").open("a", encoding="utf-8") as f:
        f.write('{"subject": "private words\n')
    _seed_old_row(persona, "- two\n+ TWO", audit_id="ia_after")
    with caplog.at_level(logging.WARNING):
        for _ in range(3):
            assert [w["audit_id"] for w in waiting_proposals(persona)] == ["ia_before", "ia_after"]
    assert len(caplog.records) == 1
    assert "private words" not in caplog.text


def test_an_applied_edit_does_not_wait_when_its_answer_was_not_written_down(
    persona: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed audit write is only logged. Reject does nothing for an applied edit, so its panel would come back for good."""
    applied = _seed_old_row(persona, "- one\n+ ONE", audit_id="ia_applied")
    other = _seed_old_row(persona, "- two\n+ TWO", audit_id="ia_other")
    with monkeypatch.context() as m:
        m.setattr("brain.initiate.audit.write_jsonl", lambda *a, **k: False)
        assert _accept(persona, applied).status_code == 200
    assert "ONE" in _voice(persona)
    assert [w["audit_id"] for w in _waiting(persona)] == [other]


def test_the_soul_store_is_left_alone_when_nothing_waits(persona: Path) -> None:
    _reject(persona, _seed_old_row(persona, "- one\n+ ONE"))
    (persona / "crystallizations.db").unlink()
    assert waiting_proposals(persona) == []
    assert not (persona / "crystallizations.db").exists()


@pytest.mark.parametrize(
    "damage",
    [
        {"delivery": "x"}, {"delivery": {"state_transitions": 5}}, {"old_text": 5}, {"old_text": "one", "new_text": 5},
        {"diff": 5}, {"tone_rendered": {"a": 1}}, {"audit_id": None},
    ],
    ids=lambda d: "-".join(d),
)
def test_a_row_with_a_wrong_field_leaves_out_only_itself(persona: Path, damage: dict[str, Any]) -> None:
    _seed_old_row(persona, "- one\n+ ONE", audit_id="ia_before")
    _seed_old_row(persona, "- end\n+ END", audit_id="ia_damaged")
    path = persona / "initiate_audit.jsonl"
    good, bad = path.read_text(encoding="utf-8").splitlines()
    path.write_text(good + "\n" + json.dumps({**json.loads(bad), **damage}) + "\n", encoding="utf-8")
    _seed_old_row(persona, "- two\n+ TWO", audit_id="ia_after")
    assert [w["audit_id"] for w in _waiting(persona)] == ["ia_before", "ia_after"]
