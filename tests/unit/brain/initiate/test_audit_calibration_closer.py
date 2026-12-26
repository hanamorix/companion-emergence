"""The reach-out gate's track record (#979): what became of what it let through, and of what it held back.

Every row here is written by the real review tick; before #979 the closer looked for rows that nothing wrote.
"""

from __future__ import annotations

import contextlib
import json
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest

from brain.health.json_io import JsonFileError
from brain.initiate.adaptive import (
    CalibrationRow,
    build_calibration_block,
    read_recent_calibration_rows,
)
from brain.initiate.audit import (
    append_d_call_row,
    read_recent_audit,
    read_recent_d_calls,
    run_calibration_closer_tick,
    update_audit_state,
)
from brain.initiate.emit import emit_initiate_candidate, read_candidates
from brain.initiate.review import run_initiate_review_tick
from brain.initiate.schemas import SemanticContext

_NOW = datetime(2026, 11, 28, 10, 0, tzinfo=UTC)
Tick = Callable[..., None]


@pytest.fixture
def tick(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Tick:
    """Run one real review tick in which the gate answers with `decisions`; only the model calls are canned."""

    def run(*decisions: tuple[int, str], at: datetime = _NOW, decision: str = "send_quiet", raw: str | None = None) -> None:
        items = [{"candidate_index": i, "decision": d, "reason": "because", "confidence": "high"} for i, d in decisions]
        reply = raw if raw is not None else json.dumps({"decisions": items, "tick_note": None})
        gate = SimpleNamespace(generate=lambda *_a, **_k: run.calls.append("gate") or reply)
        monkeypatch.setattr("brain.bridge.model_tier.build_tier_provider", lambda *_a, **_k: gate)
        monkeypatch.setattr("brain.initiate.review.compose_subject", lambda *_a, **_k: run.calls.append("compose") or "subject")
        monkeypatch.setattr("brain.initiate.review.compose_tone", lambda *_a, **_k: "hello")
        monkeypatch.setattr(
            "brain.initiate.review.compose_decision", lambda *_a, **_k: SimpleNamespace(decision=decision, reasoning="r")
        )
        monkeypatch.setattr("brain.initiate.review.check_send_allowed", lambda *_a, **_k: (True, None))
        run_initiate_review_tick(tmp_path, provider=gate, voice_template="", now=at)

    run.calls = []  # what was asked of the models
    return run


def _emit(persona: Path, source_id: str, at: datetime = _NOW) -> str:
    emit_initiate_candidate(
        persona, kind="message", source="dream", source_id=source_id, semantic_context=SemanticContext(), now=at
    )
    return read_candidates(persona)[-1].candidate_id


def _answer(persona: Path, state: str, at: datetime) -> None:
    (row,) = read_recent_audit(persona, window_hours=24, now=at)
    update_audit_state(persona, audit_id=row.audit_id, new_state=state, at=at.isoformat())


def _closed(persona: Path) -> list[CalibrationRow]:
    return list(read_recent_calibration_rows(persona, limit=10))


def test_a_message_the_gate_let_through_counts_once_it_is_answered(tmp_path: Path, tick: Tick) -> None:
    candidate_id = _emit(tmp_path, "d1")
    tick((1, "promote"))
    tick(at=_NOW + timedelta(minutes=15))
    assert _closed(tmp_path) == []  # not answered yet

    answered = _NOW + timedelta(minutes=20)
    _answer(tmp_path, "replied_explicit", answered)
    tick(at=_NOW + timedelta(minutes=30))
    tick(at=_NOW + timedelta(minutes=45))  # a second pass adds nothing
    assert _closed(tmp_path) == [
        CalibrationRow(
            ts_decision=_NOW.isoformat(), ts_closed=answered.isoformat(), candidate_id=candidate_id, source="dream",
            decision="promote", confidence="high", model_tier="haiku", promoted_to_state="replied_explicit",
            filtered_recurred=None, reason_short="because",
        )
    ]


@pytest.mark.parametrize(("again_after", "recurred"), [(None, False), (12, True), (60, False)])
def test_an_impulse_the_gate_held_back_counts_after_two_days(
    tmp_path: Path, tick: Tick, again_after: int | None, recurred: bool
) -> None:
    held = _emit(tmp_path, "d1")
    tick((1, "filter"))
    assert read_candidates(tmp_path) == []
    if again_after is not None:  # it comes up again and is handled, so it is not waiting when the count is made
        again = _NOW + timedelta(hours=again_after)
        _emit(tmp_path, "d1", again)
        tick((1, "promote"), at=again, decision="hold")
    if again_after != 60:
        tick(at=_NOW + timedelta(hours=47))
        assert _closed(tmp_path) == []

    tick(at=_NOW + timedelta(hours=61))
    (row,) = _closed(tmp_path)
    assert (row.candidate_id, row.decision, row.source, row.filtered_recurred) == (held, "filter", "dream", recurred)


def test_an_impulse_still_waiting_counts_as_come_up_again(tmp_path: Path, tick: Tick) -> None:
    _emit(tmp_path, "d1")
    tick((1, "filter"))
    _emit(tmp_path, "d1", _NOW + timedelta(hours=12))
    tick(raw="not json", at=_NOW + timedelta(hours=49))
    assert [r.filtered_recurred for r in _closed(tmp_path)] == [True]


@pytest.mark.parametrize("answer", [{"raw": "not json"}, {}], ids=["unreadable", "none for it"])
def test_an_impulse_that_came_up_again_without_a_decision_counts_as_come_up_again(
    tmp_path: Path, tick: Tick, answer: dict
) -> None:
    held = _emit(tmp_path, "d1")
    tick((1, "filter"))
    again = _NOW + timedelta(hours=12)
    _emit(tmp_path, "d1", again)
    for i in range(3):  # an unreadable answer is tried three times before the candidate goes through
        tick(at=again + timedelta(minutes=15 * i), decision="hold", **answer)
    assert read_candidates(tmp_path) == []
    tick(at=_NOW + timedelta(hours=61))
    assert [(r.candidate_id, r.filtered_recurred) for r in _closed(tmp_path)] == [(held, True)]


def test_another_source_with_the_same_id_is_not_the_same_impulse(tmp_path: Path, tick: Tick) -> None:
    _emit(tmp_path, "d1")
    tick((1, "filter"))
    emit_initiate_candidate(
        tmp_path, kind="message", source="reflex_firing", source_id="d1", semantic_context=SemanticContext(),
        now=_NOW + timedelta(hours=12),
    )
    run_calibration_closer_tick(tmp_path, now=_NOW + timedelta(hours=49))
    assert [r.filtered_recurred for r in _closed(tmp_path)] == [False]


def test_an_answer_weeks_later_counts(tmp_path: Path, tick: Tick) -> None:
    _emit(tmp_path, "d1")
    tick((1, "promote"))
    _answer(tmp_path, "replied_explicit", _NOW + timedelta(minutes=5))
    run_calibration_closer_tick(tmp_path, now=_NOW + timedelta(days=30))
    assert [r.promoted_to_state for r in _closed(tmp_path)] == ["replied_explicit"]


def test_the_last_decision_for_a_candidate_counts(tmp_path: Path, tick: Tick) -> None:
    """One that stays queued because a chat began is decided on again."""
    _emit(tmp_path, "d1")
    tick((1, "promote"))
    log = tmp_path / "initiate_d_calls.jsonl"
    row = json.loads(log.read_text(encoding="utf-8"))
    later = {**row, "ts": (_NOW + timedelta(hours=1)).isoformat()}
    later["decisions"] = [{**row["decisions"][0], "decision": "filter"}]
    log.write_text("".join(json.dumps(r) + "\n" for r in (row, later)), encoding="utf-8")
    run_calibration_closer_tick(tmp_path, now=_NOW + timedelta(hours=60))
    assert [r.decision for r in _closed(tmp_path)] == ["filter"]


def test_no_decision_is_counted_twice_however_many_there_are(tmp_path: Path, tick: Tick) -> None:
    for i in range(24):
        _emit(tmp_path, f"d{i}")
    for i in range(8):
        tick(*((n, "filter") for n in (1, 2, 3)), at=_NOW + timedelta(minutes=i))
    assert read_candidates(tmp_path) == []
    for hours in (49, 50):
        run_calibration_closer_tick(tmp_path, now=_NOW + timedelta(hours=hours))
    assert len(list(read_recent_calibration_rows(tmp_path, limit=100))) == 24


def test_an_impulse_held_back_before_a_week_away_still_counts(tmp_path: Path, tick: Tick) -> None:
    _emit(tmp_path, "d1")
    tick((1, "filter"))
    tick(at=_NOW + timedelta(days=7))
    assert len(_closed(tmp_path)) == 1


def test_only_the_decisions_that_were_followed_are_recorded(tmp_path: Path, tick: Tick) -> None:
    first, second = _emit(tmp_path, "d1"), _emit(tmp_path, "d2")
    tick((1, "filter"), (1, "promote"), (7, "filter"), decision="hold")  # a repeat, a number that is not there, none for d2
    (call,) = read_recent_d_calls(tmp_path, window_hours=1, now=_NOW)
    assert [(d["candidate_id"], d["decision"]) for d in call.decisions] == [(first, "filter"), (second, None)]
    assert [r.candidate_id for r in read_recent_audit(tmp_path, window_hours=1, now=_NOW)] == [second]


def test_a_row_from_before_this_and_a_damaged_one_are_read(tmp_path: Path, tick: Tick) -> None:
    _emit(tmp_path, "d1")
    tick((1, "filter"))
    log = tmp_path / "initiate_d_calls.jsonl"
    row = json.loads(log.read_text(encoding="utf-8"))
    old = {k: v for k, v in row.items() if k != "decisions"}
    odd = [{"ts": None}, {"ts": "2026-11-28T10:00:00"}, {"decisions": [{"candidate_id": ["x"], "decision": "filter"}]}]
    lines = [old, {**row, "decisions": 5}, {**row, "decisions": [None, {"decision": "filter"}]}, row]
    lines += [{**row, **o} for o in odd]
    log.write_text("".join(json.dumps(r) + "\n" for r in lines), encoding="utf-8")
    tick(at=_NOW + timedelta(hours=49))
    assert len(_closed(tmp_path)) == 1


def test_the_gate_is_shown_its_track_record(tmp_path: Path, tick: Tick) -> None:
    _emit(tmp_path, "d1")
    _emit(tmp_path, "d2")
    tick((1, "promote"), (2, "filter"))
    _answer(tmp_path, "dismissed", _NOW + timedelta(minutes=5))
    tick(at=_NOW + timedelta(hours=49))
    block = build_calibration_block(tmp_path, user_name="Sam")
    assert "1 reached dismissed" in block
    assert "1 stayed silent in draft" in block
    assert "0 reached replied_explicit" in block


@pytest.mark.parametrize("silence", ["acknowledged_unclear", "unanswered"])
def test_a_reply_after_the_message_was_closed_counts_as_a_reply(tmp_path: Path, tick: Tick, silence: str) -> None:
    """#999: it counts once, as the reply, and is then closed for good."""
    _emit(tmp_path, "d1")
    tick((1, "promote"))
    _answer(tmp_path, silence, _NOW + timedelta(hours=1))
    log = tmp_path / "d_calibration.jsonl"
    for minutes in (0, 15, 30):  # the message is looked at each time, and written down once
        tick(at=_NOW + timedelta(hours=2, minutes=minutes))
    assert [r.promoted_to_state for r in _closed(tmp_path)] == [silence]
    assert len(log.read_text(encoding="utf-8").splitlines()) == 1

    replied = _NOW + timedelta(hours=3)
    _answer(tmp_path, "replied_explicit", replied)
    _answer(tmp_path, "read", replied + timedelta(minutes=1))  # the app can say this after an answer
    for hours in (4, 5):
        tick(at=_NOW + timedelta(hours=hours))
    assert [(r.promoted_to_state, r.ts_closed) for r in _closed(tmp_path)] == [("replied_explicit", replied.isoformat())]
    assert len(log.read_text(encoding="utf-8").splitlines()) == 2
    block = build_calibration_block(tmp_path, user_name="Sam")
    assert "1 reached replied_explicit" in block
    assert f"0 reached {silence}" in block


def test_read_recent_calibration_rows_gives_one_row_per_message(tmp_path: Path, tick: Tick) -> None:
    """The number of rows asked for counts messages, and the one answered last is the newest."""
    first = _emit(tmp_path, "d1")
    tick((1, "promote"))
    _answer(tmp_path, "unanswered", _NOW + timedelta(hours=1))
    second = _emit(tmp_path, "d2")
    tick((1, "filter"), at=_NOW + timedelta(hours=2))
    tick(at=_NOW + timedelta(hours=51))
    (row,) = read_recent_audit(tmp_path, window_hours=72, now=_NOW + timedelta(hours=52))
    update_audit_state(
        tmp_path, audit_id=row.audit_id, new_state="replied_explicit", at=(_NOW + timedelta(hours=52)).isoformat()
    )
    tick(at=_NOW + timedelta(hours=53))
    for limit in (2, 3):
        assert [r.candidate_id for r in read_recent_calibration_rows(tmp_path, limit=limit)] == [first, second]


@pytest.mark.parametrize("steps", [None, [None, "read", 5]], ids=["none", "no objects"])
def test_a_message_with_damaged_steps_counts_as_it_stands_and_stops_nothing(tmp_path: Path, tick: Tick, steps: object) -> None:
    _emit(tmp_path, "d1")
    _emit(tmp_path, "d2")
    tick((1, "promote"), (2, "filter"))
    log = tmp_path / "initiate_audit.jsonl"
    row = json.loads(log.read_text(encoding="utf-8"))
    row["delivery"] = {"current_state": "unanswered", "state_transitions": steps}
    log.write_text(json.dumps(row) + "\n", encoding="utf-8")
    run_calibration_closer_tick(tmp_path, now=_NOW + timedelta(hours=49))
    assert [(r.decision, r.promoted_to_state) for r in _closed(tmp_path)] == [("filter", None), ("promote", "unanswered")]


def test_a_waiting_impulse_with_a_damaged_time_stops_nothing(tmp_path: Path, tick: Tick) -> None:
    _emit(tmp_path, "d1")
    tick((1, "filter"))
    _emit(tmp_path, "d2")
    queue = tmp_path / "initiate_candidates.jsonl"
    queue.write_text(json.dumps({**json.loads(queue.read_text(encoding="utf-8")), "ts": "soon"}) + "\n", encoding="utf-8")
    run_calibration_closer_tick(tmp_path, now=_NOW + timedelta(hours=49))
    assert len(_closed(tmp_path)) == 1


def test_a_track_record_that_cannot_be_kept_stops_no_message(
    tmp_path: Path, tick: Tick, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def fail(*_a: object, **_k: object) -> None:
        raise OSError("disk full")

    monkeypatch.setattr("brain.initiate.review.run_calibration_closer_tick", fail)
    _emit(tmp_path, "d1")
    tick((1, "promote"))
    assert read_candidates(tmp_path) == []
    assert "track record" in caplog.text


@pytest.mark.parametrize(
    ("breaks", "calls"),
    [
        pytest.param(
            "before", [], marks=pytest.mark.no_base_failure(reason="main stopped here too; the first version of #979 did not")
        ),
        ("during the gate's answer", ["gate"]),
    ],
)
def test_a_message_log_that_cannot_be_read_costs_her_no_impulse(
    tmp_path: Path, tick: Tick, monkeypatch: pytest.MonkeyPatch, breaks: str, calls: list[str]
) -> None:
    """What she sent before decides on what she sends now, so without it nothing is written and nothing is asked again."""
    log = tmp_path / "initiate_audit.jsonl"
    if breaks == "before":
        log.mkdir()
    else:
        monkeypatch.setattr("brain.initiate.review.append_d_call_row", lambda *_a, **_k: log.mkdir())
    candidate = _emit(tmp_path, "d1")
    with contextlib.suppress(JsonFileError):  # the central pass logs it and runs the job again
        tick((1, "promote"))
    assert [c.candidate_id for c in read_candidates(tmp_path)] == [candidate]
    assert tick.calls == calls
    log.rmdir()
    monkeypatch.setattr("brain.initiate.review.append_d_call_row", append_d_call_row)
    tick((1, "promote"))
    assert read_candidates(tmp_path) == []
    assert [r.decision for r in read_recent_audit(tmp_path, window_hours=24, now=_NOW)] == ["send_quiet"]
