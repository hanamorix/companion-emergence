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
from brain.initiate.audit import iter_initiate_audit_full, update_audit_state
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


def _rotated(persona_dir: Path, decision: str, delivery: Any) -> tuple[list[str], list[str]]:
    """An old row with this decision and delivery and a new one, rotated: the live log and the archive."""
    append_jsonl(persona_dir / "initiate_audit.jsonl", _row("old", decision, delivery))
    append_jsonl(persona_dir / "initiate_audit.jsonl", _row("new", "hold", None, ts="2027-01-01T00:30:00+00:00"))
    _rotate(persona_dir)
    return _live(persona_dir), [r["audit_id"] for r in read_jsonl(persona_dir / "initiate_audit.2026.jsonl.gz")]


@pytest.mark.parametrize(
    ("decision", "delivery"),
    [
        ("send_quiet", _states("delivered")),
        ("send_notify", None),  # it is sent even when the delivery could not be written
        ("send_notify", _states("delivered", "unanswered")),  # a late reply is still a reply
    ],
)
def test_what_was_sent_and_has_no_answer_stays(tmp_path: Path, decision: str, delivery: Any) -> None:
    assert _rotated(tmp_path, decision, delivery) == (["old", "new"], [])


@pytest.mark.no_base_failure(reason="every old row was archived before #935; this holds that these still are")
@pytest.mark.parametrize(
    ("decision", "delivery"),
    [
        ("send_notify", _states("delivered", "replied_explicit", "read")),  # answered, wherever it stands
        ("send_notify", _states("delivered", "dismissed")),
        ("hold", None),
        ("send_notify", "damaged"),
        ("send_notify", {"current_state": ["x"], "state_transitions": [3]}),
    ],
)
def test_everything_else_is_archived_as_before(tmp_path: Path, decision: str, delivery: Any) -> None:
    assert _rotated(tmp_path, decision, delivery) == (["new"], ["old"])


@pytest.mark.no_base_failure(reason="the soul log was archived whole before #935; this holds that it still is")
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


def test_a_sent_row_that_cannot_be_read_whole_goes_into_the_archive(tmp_path: Path) -> None:
    """No answer can be recorded on a row that cannot be read, so it does not wait for one."""
    from brain.initiate.audit import awaits_answer

    row = _row("ia_1", "send_notify", _states("delivered"))
    del row["subject"]
    assert not awaits_answer(row)
    append_jsonl(tmp_path / "initiate_audit.jsonl", row)
    _rotate(tmp_path)
    assert read_jsonl(tmp_path / "initiate_audit.2026.jsonl.gz") == [row]


def test_a_damaged_line_is_kept_aside_and_the_waiting_row_beside_it_can_still_be_answered(tmp_path: Path) -> None:
    """#838 4.1: the rotation neither stops at the line nor drops it."""
    live = tmp_path / "initiate_audit.jsonl"
    append_jsonl(live, _row("answered", "send_notify", _states("delivered", "replied_explicit")))
    with live.open("ab") as f:
        f.write(b'{"audit_id": "torn\n')
    append_jsonl(live, _row("waits", "send_notify", _states("delivered")))
    _rotate(tmp_path)
    assert _live(tmp_path) == ["waits"]
    (kept,) = (tmp_path / "damaged_files").rglob("initiate_audit.damaged.jsonl")
    assert "torn" in kept.read_text(encoding="utf-8")
    assert update_audit_state(tmp_path, audit_id="waits", new_state="replied_explicit", at="2027-01-01T02:00:00+00:00")
