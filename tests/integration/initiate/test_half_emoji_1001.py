"""Half an emoji (a lone surrogate, from a model's JSON escape) can't be stored or sent. It is read as "?", and nothing is lost (#1001)."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from brain.bridge import events
from brain.bridge.server import build_app
from brain.initiate.audit import append_audit_row
from brain.initiate.emit import emit_initiate_candidate, read_candidates
from brain.initiate.reflection import demote_to_draft_space, parse_structured_response
from brain.initiate.review import run_initiate_review_tick
from brain.initiate.schemas import AuditRow, SemanticContext
from brain.initiate.voice_reflection import run_voice_reflection_tick
from brain.maker.maker import parse_making
from brain.maker.persist import persist_making
from brain.memory.store import MemoryStore
from brain.notes.compose import parse_note
from brain.notes.write import commit_note
from brain.works.store import WorksStore
from tests.unit.brain.initiate.test_review import _promote_all_reflection_run

HALF = "\ud83d"
NOON = datetime(2026, 5, 16, 14, 0, tzinfo=UTC)
SEND = json.dumps({"decision": "send_quiet", "reasoning": f"yes {HALF}"})


@pytest.fixture
def persona(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr("brain.initiate.review.reflection_run", _promote_all_reflection_run)
    (tmp_path / "voice.md").write_text("one\ntwo\n", encoding="utf-8")
    return tmp_path


def _review(persona: Path, *answers: str) -> tuple[dict[str, Any], list[str]]:
    """One review tick with these model answers: the event the app gets, and her memories of it."""
    sent: list[dict[str, Any]] = []
    events.set_publisher(sent.append)  # autouse conftest resets after the test
    run_initiate_review_tick(
        persona, provider=MagicMock(complete=MagicMock(side_effect=answers)), voice_template="v", now=NOON
    )
    with_store = MemoryStore(persona / "memories.db")
    try:
        memories = [m.content for m in with_store.list_active()]
    finally:
        with_store.close()
    [event] = [e for e in sent if e["type"] == "initiate_delivered"]
    json.dumps(event, ensure_ascii=False).encode("utf-8")  # what the /events socket does with it
    return event, memories


def test_a_message_reaches_the_app_and_her_memory(persona: Path) -> None:
    emit_initiate_candidate(
        persona, kind="message", source="dream", source_id="d1", semantic_context=SemanticContext(), now=NOON
    )
    event, memories = _review(persona, f"the sea {HALF}", f"I dreamt of the sea {HALF}", SEND)
    assert event["body"] == "I dreamt of the sea ?"
    assert len(memories) == 1 and "I dreamt of the sea ?" in memories[0]


def test_a_voice_edit_reaches_the_app_and_her_memory(persona: Path) -> None:
    answer = {
        "should_propose": True, "rationale": f"it fits {HALF}", "evidence": ["a", "b", "c"],
        "diff": f"- two\n+ TWO {HALF}", "old_text": "two", "new_text": f"TWO {HALF}",
    }
    run_voice_reflection_tick(
        persona, provider=MagicMock(complete=MagicMock(return_value=json.dumps(answer))),
        crystallizations=[], dreams=[], companion_name="Nell",
    )
    event, memories = _review(persona, SEND)
    assert (event["new_text"], event["diff"], event["cannot_apply"]) == ("TWO ?", "- two\n+ TWO ?", None)
    assert len(memories) == 1 and "it fits ?" in memories[0]


def test_the_journal_shows_a_message_logged_with_half_an_emoji(persona: Path) -> None:
    row = AuditRow(
        audit_id="ia_old", candidate_id="c", ts=NOON.isoformat(), kind="message", subject="s",
        tone_rendered=f"I dreamt of the sea {HALF}", decision="send_quiet", decision_reasoning="r", gate_check={},
    )
    row.record_transition("delivered", NOON.isoformat())
    append_audit_row(persona, row)
    with TestClient(build_app(persona_dir=persona, client_origin="tests")) as client:
        answer = client.get("/persona/feed")
    assert answer.status_code == 200
    assert [e["body"] for e in answer.json()["entries"] if e["type"] == "outreach"] == ["I dreamt of the sea ?"]


def test_an_idea_she_holds_back_reaches_her_drafts(persona: Path) -> None:
    emit_initiate_candidate(
        persona, kind="message", source="dream", source_id="d1", semantic_context=SemanticContext(), now=NOON
    )
    answer = {"candidate_index": 1, "decision": "filter", "reason": f"not now {HALF}", "confidence": "high"}
    [decision] = parse_structured_response(json.dumps({"decisions": [answer]})).decisions
    [candidate] = read_candidates(persona)
    demote_to_draft_space(persona, candidate=candidate, decision=decision, now=NOON)
    assert 'd_reason: "not now ?"' in (persona / "draft_space.md").read_text(encoding="utf-8")


def test_a_note_reaches_the_folder(persona: Path, tmp_path_factory: pytest.TempPathFactory) -> None:
    folder = tmp_path_factory.mktemp("notes")
    note = parse_note(json.dumps({"subject": f"the sea {HALF}", "body": f"I dreamt of it {HALF}"}))
    path = commit_note(persona, folder, note, now=NOON)
    assert path is not None and "I dreamt of it ?" in Path(path).read_text(encoding="utf-8")


def test_a_making_is_kept(persona: Path) -> None:
    answer = {
        "type": "poem", "title": f"sea {HALF}", "content": f"waves {HALF}",
        "disposition": "private", "private_reason": f"mine {HALF}",
    }
    works = WorksStore(persona / "works.db")
    try:
        work = works.get(persist_making(persona, works, parse_making(json.dumps(answer)), charge_sources=[], now=NOON))
    finally:
        works.close()
    assert work is not None and (work.title, work.private_reason) == ("sea ?", "mine ?")
