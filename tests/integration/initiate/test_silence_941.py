"""#941: a message she sent on her own that the user saw and passed over counts as ignored after a day. Driven through the
supervisor's real initiate-review tick, with the conversation files and the real answer routes."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from brain.bridge import supervisor
from brain.bridge.provider import FakeProvider
from brain.bridge.server import build_app
from brain.bridge.supervisor import _run_initiate_review_tick
from brain.health import json_io
from brain.health.json_io import append_jsonl
from brain.ingest.buffer import append_archive, ingest_turn
from brain.initiate import silence
from brain.initiate.adaptive import CalibrationRow, append_calibration_row, build_calibration_block
from brain.initiate.ambient import build_outbound_recall_block
from brain.initiate.audit import iter_initiate_audit_full, read_recent_audit
from brain.initiate.memory import write_initiate_memory
from brain.initiate.user_pattern import compute_user_presence
from brain.memory.store import MemoryStore
from brain.pronouns import resolve, to_dict
from brain.utils.time import local_display


class _Bus:
    def publish(self, event: dict) -> None:
        pass


def _ago(hours: float) -> str:
    return (datetime.now(UTC) - timedelta(hours=hours)).isoformat()


def _sent(persona: Path, audit_id: str, *, sent: float, seen: float | None, kind: str = "message", then: str = "",
          then_at: float | None = None) -> None:
    """A message she sent ``sent`` hours ago, on the screen ``seen`` hours ago, with the memory of it."""
    steps = [{"to": "delivered", "at": _ago(sent)}]
    if seen is not None:
        steps.append({"to": "read", "at": _ago(seen)})
    if then:
        steps.append({"to": then, "at": _ago(then_at or seen or sent)})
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
        pytest.param(24.5, 23.9, 20, id="the day is nearly over"),
        pytest.param(50, 49, 24.9, id="the first chat came just after the day"),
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


@pytest.mark.parametrize(("chat", "state"), [(24.05, "acknowledged_unclear"), (23.95, "unanswered"), (1.1, "unanswered")])
def test_the_hour_and_the_day_start_when_it_was_first_seen(tmp_path: Path, chat: float, state: str) -> None:
    _sent(tmp_path, "ia_1", sent=30, seen=25, then="read", then_at=12)  # seen again after a restart of the app
    _chat(tmp_path, chat)
    _tick(tmp_path)
    assert _state(tmp_path) == state


def test_she_remembers_it_with_the_users_name(tmp_path: Path) -> None:
    config = {"user_name": "Robin", "user_pronouns": to_dict(resolve("he/him"))}
    (tmp_path / "persona_config.json").write_text(json.dumps(config), encoding="utf-8")
    _sent(tmp_path, "ia_1", sent=26, seen=25)
    _chat(tmp_path, 20)
    _tick(tmp_path)
    assert "I reached out to Robin" in _remembers(tmp_path)
    assert "He hasn't said anything about it" in _remembers(tmp_path)


def test_a_chat_that_has_been_closed_and_archived_is_found(tmp_path: Path) -> None:
    _sent(tmp_path, "ia_1", sent=26, seen=25)
    append_archive(tmp_path, "s0", [{"session_id": "s0", "speaker": "user", "text": "hello", "ts": _ago(20)}])
    _tick(tmp_path)
    assert _state(tmp_path) == "unanswered"


def test_three_in_a_row_make_her_wait_longer_and_a_late_reply_resets_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for i, hours in enumerate((80, 54, 28)):
        _sent(tmp_path, f"ia_{i}", sent=hours, seen=hours - 1)
        _chat(tmp_path, hours - 5)
    given: list[int] = []
    real = supervisor.run_initiate_review_tick
    monkeypatch.setattr(
        supervisor, "run_initiate_review_tick", lambda *a, **k: (given.append(k["user_presence"].ignore_streak), real(*a, **k))
    )
    _tick(tmp_path)
    assert given == [3], "the same review already counts them"
    assert compute_user_presence(tmp_path).ignore_streak == 3
    with TestClient(build_app(persona_dir=tmp_path, client_origin="tests")) as client:
        done = client.post("/initiate/state", json={"audit_id": "ia_2", "new_state": "replied_explicit"})
    assert done.status_code == 200
    _tick(tmp_path)
    assert _state(tmp_path, "ia_2") == "replied_explicit"
    assert compute_user_presence(tmp_path).ignore_streak == 0


def test_new_year_does_not_raise_the_count(tmp_path: Path) -> None:
    """The yearly rotation archives the message that was answered and leaves the ones passed over in the live log."""
    for n, hours in enumerate((150, 145, 140, 135, 130, 125)):
        _sent(tmp_path, f"ia_{n}", sent=hours, seen=hours)
        _chat(tmp_path, hours - 2)
    _sent(tmp_path, "ia_answered", sent=90, seen=90, then="replied_explicit")
    _sent(tmp_path, "ia_last", sent=50, seen=50)
    _chat(tmp_path, 48)
    _tick(tmp_path)
    assert compute_user_presence(tmp_path).ignore_streak == 1

    next_year = datetime(datetime.now(UTC).year + 1, 1, 1, 1, tzinfo=UTC)
    supervisor._run_log_rotation_tick(tmp_path, _Bus(), now=next_year)

    live = {row["audit_id"] for row in json_io.read_jsonl(tmp_path / "initiate_audit.jsonl")}
    assert live == {*(f"ia_{n}" for n in range(6)), "ia_last"}
    assert compute_user_presence(tmp_path).ignore_streak == 1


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


def test_an_archive_that_cannot_be_read_is_not_taken_for_silence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _sent(tmp_path, "ia_1", sent=26, seen=25)
    _chat(tmp_path, 10)
    append_archive(tmp_path, "s0", [{"session_id": "s0", "speaker": "user", "text": "hello", "ts": _ago(24.8)}])
    (archive,) = (tmp_path / "archived_conversations").glob("s0*.jsonl")

    def refused(path: Any, *args: Any, **kwargs: Any) -> Any:
        if Path(path) == archive:
            raise PermissionError(13, "in use", str(path))
        return open(path, *args, **kwargs)

    with monkeypatch.context() as patched:
        patched.setattr(json_io, "open", refused, raising=False)
        _tick(tmp_path)
    _tick(tmp_path)
    assert _state(tmp_path) == "acknowledged_unclear"


def test_a_memory_store_that_cannot_be_opened_leaves_it_for_the_next_review(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _sent(tmp_path, "ia_1", sent=26, seen=25)
    _chat(tmp_path, 20)

    def locked(*_a: Any, **_k: Any) -> None:
        raise sqlite3.OperationalError("database is locked")

    with monkeypatch.context() as patched:
        patched.setattr(silence, "MemoryStore", locked)
        _tick(tmp_path)
    assert _state(tmp_path) == "read"
    _tick(tmp_path)
    assert _state(tmp_path) == "unanswered"
    assert "said anything about it" in _remembers(tmp_path)


@pytest.mark.parametrize(("config", "who"), [({"user_name": "Robin"}, "Robin"), (None, "the user")])
def test_her_prompt_says_what_happened_after_an_unclear_answer(tmp_path: Path, config: dict | None, who: str) -> None:
    if config:
        (tmp_path / "persona_config.json").write_text(json.dumps(config), encoding="utf-8")
    _sent(tmp_path, "ia_1", sent=3, seen=2)
    _chat(tmp_path, 1.5)
    _tick(tmp_path)
    block = build_outbound_recall_block(tmp_path)
    assert block is not None
    (row,) = [r for r in read_recent_audit(tmp_path, window_hours=24) if r.audit_id == "ia_1"]
    assert block.endswith(
        f'\nPending uncertainty:\n- {local_display(row.ts)}: "{row.subject}", acknowledged_unclear '
        f"({who} wrote in the chat within an hour of seeing it; it may or may not have been an answer)"
    )


def test_her_memory_of_an_unclear_answer_says_only_what_was_checked(tmp_path: Path) -> None:
    _sent(tmp_path, "ia_1", sent=3, seen=2)
    _chat(tmp_path, 1.5)
    _tick(tmp_path)
    assert _remembers(tmp_path).endswith(
        " seen it. They wrote in the chat within an hour. "
        "I can't tell if they were responding to my message or moving on."
    )


def test_her_track_record_counts_the_messages_passed_over(tmp_path: Path) -> None:
    for n in range(3):
        append_calibration_row(
            tmp_path,
            CalibrationRow(
                ts_decision=_ago(30), ts_closed=_ago(1), candidate_id=f"c{n}", source="dream", decision="promote",
                confidence="high", model_tier="haiku", promoted_to_state="unanswered", filtered_recurred=None,
                reason_short="",
            ),
        )
    block = build_calibration_block(tmp_path, user_name="Robin")
    assert "\n    • 3 reached unanswered  ← Robin saw it and said nothing about it\n" in block
