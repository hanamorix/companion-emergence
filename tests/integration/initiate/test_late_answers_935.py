"""#935: what she sent and the user has not answered stays in the live log over the yearly rotation, because an answer can
only be recorded there. Driven through the supervisor's real rotation tick and the real answer routes."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from brain.bridge.server import build_app
from brain.bridge.supervisor import _run_log_rotation_tick
from brain.health.json_io import append_jsonl, read_jsonl
from brain.initiate.audit import iter_initiate_audit_full
from brain.initiate.voice_edit import waiting_proposals
from tests.integration.initiate.test_voice_edit_whole_text import (
    _VOICE,
    _accept,
    _propose,
    _reject,
    _voice,
)
from tests.integration.initiate.test_voice_edit_whole_text import (
    persona as persona,  # the shared fixture
)


class _Bus:
    def publish(self, event: dict) -> None:
        pass


def _rotate(persona_dir: Path) -> None:
    _run_log_rotation_tick(persona_dir, _Bus(), now=datetime(2027, 1, 1, 1, tzinfo=UTC))


def _row(audit_id: str, decision: str, delivery: Any, ts: str = "2026-12-30T10:00:00+00:00") -> dict[str, Any]:
    return {
        "audit_id": audit_id, "candidate_id": audit_id, "ts": ts, "kind": "message", "subject": "s",
        "tone_rendered": "hello", "decision": decision, "decision_reasoning": "r", "gate_check": {}, "delivery": delivery,
    }


def _states(*states: str) -> dict[str, Any]:
    return {
        "delivered_at": "2026-12-30T10:00:00+00:00", "current_state": states[-1],
        "state_transitions": [{"to": s, "at": "2026-12-30T10:00:00+00:00"} for s in states],
    }


def _live(persona_dir: Path) -> list[str]:
    return [r["audit_id"] for r in read_jsonl(persona_dir / "initiate_audit.jsonl")]


def test_a_waiting_voice_edit_can_still_be_turned_down_in_the_new_year(persona: Path) -> None:
    audit_id = _propose(persona, old_text="one", new_text="uno")["audit_id"]
    _rotate(persona)
    assert [w["audit_id"] for w in waiting_proposals(persona)] == [audit_id], "a restarted app shows it again"
    assert _reject(persona, audit_id).status_code == 200
    assert waiting_proposals(persona) == []
    assert _accept(persona, audit_id).status_code == 409, "the no was recorded, so it stands"
    assert _voice(persona) == _VOICE


def test_a_reply_after_the_rotation_is_recorded_and_the_row_goes_at_the_next_one(tmp_path: Path) -> None:
    append_jsonl(tmp_path / "initiate_audit.jsonl", _row("ia_1", "send_notify", _states("delivered", "read")))
    _rotate(tmp_path)
    with TestClient(build_app(persona_dir=tmp_path, client_origin="tests")) as client:
        assert client.post("/initiate/state", json={"audit_id": "ia_1", "new_state": "replied_explicit"}).status_code == 200
    (row,) = iter_initiate_audit_full(tmp_path)
    assert row.delivery is not None and row.delivery["current_state"] == "replied_explicit"
    _rotate(tmp_path)
    assert _live(tmp_path) == []
    (row,) = iter_initiate_audit_full(tmp_path)
    assert row.delivery is not None and row.delivery["current_state"] == "replied_explicit"


@pytest.mark.parametrize(
    ("decision", "delivery", "stays"),
    [
        ("send_quiet", _states("delivered"), True),
        ("send_notify", None, True),  # it is sent even when the delivery could not be written
        ("send_notify", _states("delivered", "unanswered"), True),  # a late reply is still a reply
        ("send_notify", _states("delivered", "replied_explicit", "read"), False),  # answered, wherever it stands
        ("send_notify", _states("delivered", "dismissed"), False),
        ("hold", None, False),
        ("send_notify", "damaged", False),
        ("send_notify", {"current_state": ["x"], "state_transitions": [3]}, False),
    ],
)
def test_only_what_was_sent_and_has_no_answer_stays(tmp_path: Path, decision: str, delivery: Any, stays: bool) -> None:
    log = tmp_path / "initiate_audit.jsonl"
    append_jsonl(log, _row("old", decision, delivery))
    append_jsonl(log, _row("new", "hold", None, ts="2027-01-01T00:30:00+00:00"))
    _rotate(tmp_path)
    assert _live(tmp_path) == (["old", "new"] if stays else ["new"])
    archive = tmp_path / "initiate_audit.2026.jsonl.gz"
    assert [r["audit_id"] for r in (read_jsonl(archive) if archive.exists() else [])] == ([] if stays else ["old"])


def test_the_soul_log_is_still_archived_whole(tmp_path: Path) -> None:
    append_jsonl(tmp_path / "soul_audit.jsonl", _row("old", "send_notify", None))
    _rotate(tmp_path)
    assert json.dumps(read_jsonl(tmp_path / "soul_audit.jsonl")) == "[]"


@pytest.mark.parametrize("damage", [{"decision": ["x"]}, {"decision": None}, {"delivery": 5}, {"delivery": {"state_transitions": 7}}])
def test_a_damaged_row_waits_for_nothing_and_never_stops_the_rotation(damage: dict[str, Any]) -> None:
    from brain.initiate.audit import awaits_answer

    whole = _row("ia_1", "send_notify", _states("delivered"))
    assert awaits_answer(whole)
    assert not awaits_answer({**whole, **damage})
