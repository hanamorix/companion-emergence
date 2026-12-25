"""#941: a message she sent on her own that the user saw and passed over counts as ignored after a day. Driven through the
supervisor's real initiate-review tick, with the conversation files and the real answer routes."""

from __future__ import annotations

from contextlib import closing
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from brain.bridge.provider import FakeProvider
from brain.bridge.server import build_app
from brain.bridge.supervisor import _run_initiate_review_tick
from brain.health.json_io import append_jsonl
from brain.ingest.buffer import append_archive, ingest_turn
from brain.initiate import silence
from brain.initiate.ambient import build_outbound_recall_block
from brain.initiate.audit import iter_initiate_audit_full
from brain.initiate.memory import write_initiate_memory
from brain.initiate.user_pattern import compute_user_presence
from brain.memory.store import MemoryStore


class _Bus:
    def publish(self, event: dict) -> None:
        pass


def _ago(hours: float) -> str:
    return (datetime.now(UTC) - timedelta(hours=hours)).isoformat()


def _sent(persona: Path, audit_id: str, *, sent: float, seen: float | None, kind: str = "message", then: str = "") -> None:
    """A message she sent ``sent`` hours ago, on the screen ``seen`` hours ago, with the memory of it."""
    steps = [{"to": "delivered", "at": _ago(sent)}]
    if seen is not None:
        steps.append({"to": "read", "at": _ago(seen)})
    if then:
        steps.append({"to": then, "at": _ago(seen or sent)})
    append_jsonl(persona / "initiate_audit.jsonl", {
        "audit_id": audit_id, "candidate_id": audit_id, "ts": _ago(sent), "kind": kind, "subject": "the lake",
        "tone_rendered": "I keep thinking of the lake.", "decision": "send_quiet", "decision_reasoning": "r", "gate_check": {},
        "delivery": {"delivered_at": _ago(sent), "current_state": steps[-1]["to"], "state_transitions": steps},
    })
    with closing(MemoryStore(persona / "memories.db")) as store:
        write_initiate_memory(
            store, audit_id=audit_id, subject="the lake", message="I keep thinking of the lake.", state="read", ts=_ago(sent)
        )


def _chat(persona: Path, hours_ago: float, *, speaker: str = "user") -> None:
    ingest_turn(persona, {"session_id": "s1", "speaker": speaker, "text": "hello", "ts": _ago(hours_ago)})


def _tick(persona: Path) -> None:
    _run_initiate_review_tick(persona, FakeProvider(), _Bus())


def _state(persona: Path, audit_id: str = "ia_1") -> str:
    (row,) = [r for r in iter_initiate_audit_full(persona) if r.audit_id == audit_id]
    assert row.delivery is not None
    return row.delivery["current_state"]


def _remembers(persona: Path) -> str:
    with closing(MemoryStore(persona / "memories.db")) as store:
        (memory,) = store.list_by_type("initiate_outbound")
    return memory.content


def test_a_message_passed_over_for_a_day_counts_as_ignored(tmp_path: Path) -> None:
    _sent(tmp_path, "ia_1", sent=26, seen=25)
    _chat(tmp_path, 20)
    _tick(tmp_path)
    assert _state(tmp_path) == "unanswered"
    assert "hasn't said anything about it" in _remembers(tmp_path) or "haven't said anything about it" in _remembers(tmp_path)


def test_an_answer_in_the_chat_within_the_hour_is_unclear_and_she_hears_so_the_same_day(tmp_path: Path) -> None:
    _sent(tmp_path, "ia_1", sent=3, seen=2)
    _chat(tmp_path, 1.5)
    _tick(tmp_path)
    assert _state(tmp_path) == "acknowledged_unclear"
    assert "I can't tell if" in _remembers(tmp_path)
    assert "Pending uncertainty" in (build_outbound_recall_block(tmp_path) or "")


@pytest.mark.parametrize(
    ("sent", "seen", "chat"),
    [
        pytest.param(20, 19, 10, id="the day is not over"),
        pytest.param(80, 79, 50, id="away that day, back the next"),
        pytest.param(50, 49, None, id="away ever since"),
        pytest.param(50, None, 40, id="never on the screen"),
        pytest.param(50, 49, 49.5, id="the only chat was before it was seen"),
        pytest.param(24 * 9, 24 * 9 - 1, 24 * 9 - 5, id="older than a week"),
    ],
)
@pytest.mark.no_base_failure(reason="guards the cases that must not count; before #941 nothing counted")
def test_what_does_not_count(tmp_path: Path, sent: float, seen: float | None, chat: float | None) -> None:
    _sent(tmp_path, "ia_1", sent=sent, seen=seen)
    if chat is not None:
        _chat(tmp_path, chat)
    before = (tmp_path / "initiate_audit.jsonl").read_text(encoding="utf-8")
    _tick(tmp_path)
    assert (tmp_path / "initiate_audit.jsonl").read_text(encoding="utf-8") == before


@pytest.mark.no_base_failure(reason="guards what must not count; before #941 nothing counted")
def test_her_own_lines_a_voice_edit_and_an_answered_message_do_not_count(tmp_path: Path) -> None:
    _sent(tmp_path, "ia_answered", sent=30, seen=29, then="replied_explicit")
    _sent(tmp_path, "ia_closed", sent=30, seen=29, then="dismissed")
    _sent(tmp_path, "ia_edit", sent=30, seen=29, kind="voice_edit_proposal")
    _chat(tmp_path, 20)
    _sent(tmp_path, "ia_hers", sent=4, seen=3)
    _chat(tmp_path, 2.5, speaker="assistant")
    _tick(tmp_path)
    assert [_state(tmp_path, f"ia_{n}") for n in ("answered", "closed", "edit", "hers")] == [
        "replied_explicit", "dismissed", "read", "read",
    ]


def test_a_chat_that_has_been_closed_and_archived_is_found(tmp_path: Path) -> None:
    _sent(tmp_path, "ia_1", sent=26, seen=25)
    append_archive(tmp_path, "s0", [{"session_id": "s0", "speaker": "user", "text": "hello", "ts": _ago(20)}])
    _tick(tmp_path)
    assert _state(tmp_path) == "unanswered"


def test_three_in_a_row_make_her_wait_longer_and_a_late_reply_resets_it(tmp_path: Path) -> None:
    for i, hours in enumerate((80, 54, 28)):
        _sent(tmp_path, f"ia_{i}", sent=hours, seen=hours - 1)
        _chat(tmp_path, hours - 5)
    _tick(tmp_path)
    assert compute_user_presence(tmp_path).ignore_streak == 3
    with TestClient(build_app(persona_dir=tmp_path, client_origin="tests")) as client:
        done = client.post("/initiate/state", json={"audit_id": "ia_2", "new_state": "replied_explicit"})
    assert done.status_code == 200
    _tick(tmp_path)
    assert _state(tmp_path, "ia_2") == "replied_explicit"
    assert compute_user_presence(tmp_path).ignore_streak == 0


def test_an_answer_that_comes_while_the_tick_runs_stands(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _sent(tmp_path, "ia_1", sent=26, seen=25)
    _chat(tmp_path, 20)
    look = silence._user_chats_since

    def answered_meanwhile(persona_dir: Path, since: datetime) -> list[datetime]:
        chats = look(persona_dir, since)
        with TestClient(build_app(persona_dir=persona_dir, client_origin="tests")) as client:
            client.post("/initiate/state", json={"audit_id": "ia_1", "new_state": "replied_explicit"})
        return chats

    monkeypatch.setattr(silence, "_user_chats_since", answered_meanwhile)
    _tick(tmp_path)
    assert _state(tmp_path) == "replied_explicit"
    assert "answered" in _remembers(tmp_path)


@pytest.mark.no_base_failure(reason="guards the review tick against a failure in the new step (#941)")
def test_a_conversation_that_cannot_be_read_does_not_stop_the_review(tmp_path: Path) -> None:
    _sent(tmp_path, "ia_1", sent=26, seen=25)
    _chat(tmp_path, 20)
    (tmp_path / "active_conversations" / "broken.jsonl").mkdir()
    published: list[str] = []

    class Bus:
        def publish(self, event: dict) -> None:
            published.append(event["type"])

    _run_initiate_review_tick(tmp_path, FakeProvider(), Bus())
    assert published == ["initiate_review_tick"]
    assert _state(tmp_path) == "read", "not guessed at while a conversation is out of reach"
