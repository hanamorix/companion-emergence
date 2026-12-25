"""#936: a reload keeps the card of a message she sent on her own until it is answered, closed, or a day old. Through the real
`/persona/state` and `/initiate/state` routes the app uses."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from brain.bridge.server import build_app
from brain.health.json_io import append_jsonl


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
