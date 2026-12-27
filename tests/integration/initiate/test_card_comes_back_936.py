"""#936: a reload keeps the card of a message she sent on her own until it is answered, closed, or a day old. Through the real
`/persona/state` and `/initiate/state` routes the app uses."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from brain.bridge.server import build_app
from brain.health.json_io import append_jsonl, read_jsonl
from brain.initiate.audit import waiting_messages
from tests.integration.initiate.test_late_answers_935 import _rotate


def _row(audit_id: str, hours_ago: float, **over: Any) -> dict[str, Any]:
    at = (datetime.now(UTC) - timedelta(hours=hours_ago)).isoformat()
    return {
        "audit_id": audit_id, "candidate_id": audit_id, "ts": at, "kind": "message", "subject": "s",
        "tone_rendered": f"hello from {audit_id}", "decision": "send_quiet", "decision_reasoning": "r", "gate_check": {},
        "delivery": {
            "delivered_at": at, "current_state": "delivered", "state_transitions": [{"to": "delivered", "at": at}],
        },
        **over,
    }


@pytest.fixture
def persona(tmp_path: Path) -> Path:
    return tmp_path


def _waiting(client: TestClient) -> list[dict[str, Any]]:
    answer = client.get("/persona/state")
    assert answer.status_code == 200
    return answer.json()["messages_waiting"]


def _say(client: TestClient, audit_id: str, state: str) -> None:
    assert client.post("/initiate/state", json={"audit_id": audit_id, "new_state": state}).status_code == 200


def test_her_unanswered_messages_come_back_for_a_day_oldest_first(persona: Path) -> None:
    rows = [
        _row("ia_yesterday", 24.1),
        _row("ia_first", 23.9, decision="send_notify"),
        _row("ia_held", 5, decision="hold", delivery=None),
        _row("ia_edit", 4, kind="voice_edit_proposal"),
        _row("ia_damaged", 3, ts=None),
        _row("ia_second", 2),
    ]
    for row in rows:
        append_jsonl(persona / "initiate_audit.jsonl", row)
    with TestClient(build_app(persona_dir=persona, client_origin="tests")) as client:
        assert _waiting(client) == [
            {"audit_id": "ia_first", "body": "hello from ia_first", "urgency": "notify", "state": "delivered",
             "timestamp": rows[1]["ts"]},
            {"audit_id": "ia_second", "body": "hello from ia_second", "urgency": "quiet", "state": "delivered",
             "timestamp": rows[5]["ts"]},
        ]


@pytest.mark.parametrize(
    ("states", "comes_back"),
    [
        (["read"], True),
        (["read", "acknowledged_unclear"], True),
        (["read", "replied_explicit"], False),
        (["read", "dismissed"], False),
        (["dismissed", "read"], False),
    ],
)
def test_only_an_answer_or_the_close_button_ends_it(persona: Path, states: list[str], comes_back: bool) -> None:
    append_jsonl(persona / "initiate_audit.jsonl", _row("ia_1", 2))
    with TestClient(build_app(persona_dir=persona, client_origin="tests")) as client:
        for state in states:
            _say(client, "ia_1", state)
        assert [(w["audit_id"], w["state"]) for w in _waiting(client)] == ([("ia_1", states[-1])] if comes_back else [])


def test_half_an_emoji_in_her_words_does_not_break_the_state(persona: Path) -> None:
    append_jsonl(persona / "initiate_audit.jsonl", _row("ia_1", 2, tone_rendered="hi \ud83d"))
    edit = _row("ia_2", 1, kind="voice_edit_proposal", tone_rendered="shall I? \ud83d", diff="- a\n+ b", decision="send_notify")
    append_jsonl(persona / "initiate_audit.jsonl", edit)
    with TestClient(build_app(persona_dir=persona, client_origin="tests")) as client:
        assert [w["body"] for w in _waiting(client)] == ["hi ?"]
        assert [w["body"] for w in client.get("/persona/state").json()["voice_edits_waiting"]] == ["shall I? ?"]


@pytest.mark.parametrize("damage", [{"tone_rendered": {"x": 1}}, {"tone_rendered": None}, {"audit_id": 7}])
def test_a_row_whose_text_is_not_text_is_left_out(persona: Path, damage: dict[str, Any]) -> None:
    append_jsonl(persona / "initiate_audit.jsonl", _row("ia_1", 3))
    append_jsonl(persona / "initiate_audit.jsonl", {**_row("ia_2", 2), **damage})
    with TestClient(build_app(persona_dir=persona, client_origin="tests")) as client:
        assert [w["audit_id"] for w in _waiting(client)] == ["ia_1"]


def test_the_yearly_rotation_takes_no_card_away(persona: Path) -> None:
    """The rotation of 1 January archives last year's rows (#975), except those still waiting for an answer (#935)."""
    evening = {"ts": "2026-12-31T23:00:00+00:00"}
    answered = {"current_state": "dismissed", "state_transitions": [{"to": "dismissed", "at": evening["ts"]}]}
    append_jsonl(persona / "initiate_audit.jsonl", _row("ia_closed", 2, **evening, delivery=answered))
    append_jsonl(persona / "initiate_audit.jsonl", _row("ia_waits", 2, **evening))
    _rotate(persona)
    assert [r["audit_id"] for r in read_jsonl(persona / "initiate_audit.2026.jsonl.gz")] == ["ia_closed"]
    assert [m["audit_id"] for m in waiting_messages(persona, now=datetime(2027, 1, 1, 1, tzinfo=UTC))] == ["ia_waits"]
