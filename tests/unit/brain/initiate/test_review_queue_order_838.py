"""#838 2.3, A-65, build answer B24: a queue entry the review cannot use, and the order of a send (out of the queue, then the
audit row, then the send), driven through the real review tick. The persona is synthetic.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from brain.bridge import events
from brain.initiate import audit, emit, gates, review
from brain.initiate.compose import DecisionResult
from brain.initiate.emit import emit_initiate_candidate, read_candidates
from brain.initiate.reflection import DDecision, DReflectionResult
from brain.initiate.schemas import SemanticContext
from brain.utils import damaged_files, log_throttle, unreadable_marks
from tests import deep_nesting
from tests.unit.brain.initiate.test_review import _promote_all_reflection_run

deep_is_unloadable = deep_nesting.deep_is_unloadable


@pytest.fixture(autouse=True)
def _setup(monkeypatch):
    monkeypatch.setattr(log_throttle, "_last", {})
    monkeypatch.setattr(review, "reflection_run", _promote_all_reflection_run)
    monkeypatch.setattr(review, "check_send_allowed", lambda *_a, **_k: (True, None))
    monkeypatch.setattr(review, "compose_subject", lambda *_a, **_k: "subject")
    monkeypatch.setattr(review, "compose_tone", lambda *_a, **_k: "body")
    yield
    for path in unreadable_marks.noted():
        unreadable_marks.forget(path)


@pytest.fixture
def composed() -> list[str]:
    """One item per decision composition reached."""
    return []


@pytest.fixture
def decision(monkeypatch, composed):
    """The decision composition reaches, for a message and for a voice proposal."""
    chosen = ["send_quiet"]

    def decide(*_args, **_kwargs):
        composed.append(chosen[0])
        return DecisionResult(chosen[0], "x")

    for name in ("compose_decision", "compose_decision_voice_edit"):
        monkeypatch.setattr(review, name, decide)
    return chosen


@pytest.fixture
def sent(monkeypatch) -> list[str]:
    """The kind of every outreach published to the app window."""
    out: list[str] = []
    monkeypatch.setattr(events, "publish", lambda name, **data: out.append(data["kind"]) if name == "initiate_delivered" else None)
    return out


def _emit(persona: Path, source_id: str = "a", kind: str = "message", **kwargs) -> None:
    proposal = {"old_text": "a", "new_text": "b", "rationale": "r", "diff": "d"} if kind == "voice_edit_proposal" else None
    emit_initiate_candidate(
        persona, kind=kind, source="dream", source_id=source_id, proposal=proposal,
        semantic_context=SemanticContext(linked_memory_ids=[], topic_tags=["dream"]), **kwargs,
    )


def _tick(persona: Path) -> None:
    review.run_initiate_review_tick(persona, provider=MagicMock(), voice_template="x", cap_per_tick=10)


def _queue(persona: Path) -> Path:
    return persona / "initiate_candidates.jsonl"


def _lines(path: Path) -> list[str]:
    return path.read_text().splitlines() if path.exists() else []


def _reported(persona: Path) -> set[tuple[str, str]]:
    rows = [json.loads(line) for line in _lines(persona / "heartbeats.log.jsonl")]
    return {(a["file"], a["kind"]) for row in rows for a in row["anomalies"]}


def _full_disk(*_args, **_kwargs):
    raise OSError(28, "No space left on device")


@pytest.mark.parametrize(
    "bad",
    [
        {"source_id": [1]},
        {"source_id": {"k": 1}},
        {"candidate_id": [1]},
        {"leftover": 5},
        {"ts": "2026-01-01T00:00:00"},
        {"ts": 5},
        {"semantic_context": {"linked_memory_ids": None}},
        {"semantic_context": {"linked_memory_ids": [], "source_meta": [1]}},
        {"emotional_snapshot": {
            "vector": {}, "rolling_baseline_mean": 0, "rolling_baseline_stdev": 0, "current_resonance": 0, "delta_sigma": None,
        }},
        {"emotional_snapshot": {
            "vector": {}, "rolling_baseline_mean": 0, "rolling_baseline_stdev": 0, "current_resonance": 0,
            "delta_sigma": 10**400,
        }},
    ],
    ids=["list-id", "object-id", "list-candidate-id", "mark", "no-zone", "number-ts", "no-links", "list-meta", "no-delta", "huge"],
)
def test_an_entry_the_review_cannot_use_is_reported_and_kept_and_the_others_are_sent(tmp_path, decision, sent, bad) -> None:
    _emit(tmp_path, "good")
    row = json.loads(_lines(_queue(tmp_path))[0]) | {"candidate_id": "bad-one", "source_id": "bad"} | bad
    with _queue(tmp_path).open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row) + "\n")

    _tick(tmp_path)

    assert sent == ["message"]
    assert [json.loads(line) for line in _lines(_queue(tmp_path))] == [row]
    assert (_queue(tmp_path).name, "schema_mismatch") in _reported(tmp_path)


def test_a_mark_survives_a_later_take_in_so_three_faults_send_nothing_twice(tmp_path, monkeypatch, decision, sent) -> None:
    _emit(tmp_path)
    first = damaged_files.move_aside(_queue(tmp_path), tmp_path, "2026-12-01T00-00-00Z", flat=True)
    with monkeypatch.context() as held:
        held.setattr(emit, "delete_file", _full_disk)  # fault 1: the first file cannot be deleted
        emit.take_in_leftover_candidates(tmp_path)
    damaged_files.move_aside(_queue(tmp_path), tmp_path, "2026-12-02T00-00-00Z", flat=True)  # fault 2: moved again
    real = emit.iter_jsonl_raw

    def first_unreadable(path, **kwargs):
        if path == first:
            raise PermissionError(13, "locked")
        return real(path, **kwargs)

    with monkeypatch.context() as locked:
        locked.setattr(emit, "iter_jsonl_raw", first_unreadable)  # fault 3: the first file cannot be read
        _tick(tmp_path)
    assert sent == []

    _tick(tmp_path)
    _tick(tmp_path)

    assert sent == ["message"]


@pytest.mark.parametrize(
    ("kind", "chosen"),
    [("message", "send_quiet"), ("message", "send_notify"), ("voice_edit_proposal", "send_quiet")],
    ids=["quiet", "notify", "voice-proposal"],
)
def test_an_entry_that_cannot_be_taken_out_is_not_sent_and_the_next_run_sends_it_once(
    tmp_path, monkeypatch, decision, composed, sent, kind, chosen
) -> None:
    decision[0] = chosen
    _emit(tmp_path, "a", kind)
    _emit(tmp_path, "b", kind)
    with monkeypatch.context() as full:
        full.setattr(emit, "rewrite_jsonl_lines", _full_disk)
        _tick(tmp_path)

    assert sent == [] and _lines(tmp_path / "initiate_audit.jsonl") == []
    assert len(composed) == 1  # the run took no further entry
    assert len(read_candidates(tmp_path)) == 2
    assert (_queue(tmp_path).name, "io_fault") in _reported(tmp_path)

    _tick(tmp_path)
    _tick(tmp_path)

    assert sent == [kind, kind] and read_candidates(tmp_path) == []


def test_a_line_that_cannot_be_loaded_stays_and_the_entries_around_it_are_each_sent_once(
    tmp_path, monkeypatch, decision, sent, deep_is_unloadable
) -> None:
    monkeypatch.setattr(review, "check_send_allowed", gates.check_send_allowed)  # the real pause between two sends
    bad = deep_nesting.DEEP_MARKER.encode() + b"\n"
    _emit(tmp_path, "a")
    with _queue(tmp_path).open("ab") as fh:
        fh.write(bad)
    _emit(tmp_path, "b")  # the line does not stop the next emit

    start = datetime.now(UTC)
    for hours in (0, 6, 12):
        review.run_initiate_review_tick(
            tmp_path, provider=MagicMock(), voice_template="x", cap_per_tick=1, now=start + timedelta(hours=hours)
        )

    assert sent == ["message", "message"]
    assert _queue(tmp_path).read_bytes() == bad and read_candidates(tmp_path) == []
    assert (_queue(tmp_path).name, "schema_mismatch") in _reported(tmp_path)


@pytest.mark.parametrize("gone", ["entry", "file"])
def test_an_entry_that_left_the_queue_while_it_was_composed_is_not_sent(tmp_path, monkeypatch, decision, sent, gone) -> None:
    _emit(tmp_path)

    def composing(*_args, **_kwargs):
        if gone == "file":
            _queue(tmp_path).unlink()
        else:
            _queue(tmp_path).write_bytes(b"")
        return "body"

    monkeypatch.setattr(review, "compose_tone", composing)

    _tick(tmp_path)

    assert sent == [] and _lines(tmp_path / "initiate_audit.jsonl") == []
    assert (_queue(tmp_path).name, "io_fault") in _reported(tmp_path)


@pytest.mark.parametrize("fault", ["row-not-written", "mark-raises", "mark-not-written"])
def test_once_the_entry_is_out_a_failing_audit_row_does_not_stop_the_send(tmp_path, monkeypatch, decision, sent, fault) -> None:
    _emit(tmp_path)
    if fault == "row-not-written":
        monkeypatch.setattr(audit, "append_jsonl", lambda *_a, **_k: None)
    elif fault == "mark-raises":
        monkeypatch.setattr(audit, "iter_jsonl_raw", _full_disk)
    else:
        monkeypatch.setattr(audit, "write_jsonl", lambda *_a, **_k: False)

    _tick(tmp_path)
    _tick(tmp_path)

    assert sent == ["message"]
    assert ("initiate_audit.jsonl", "io_fault") in _reported(tmp_path)


def _filters(failure: str | None):
    def run(candidates, *, deps):
        _result, call = _promote_all_reflection_run(candidates, deps=deps)
        if failure is None:
            decisions = [DDecision(i, "filter", "no", "high") for i in range(1, len(candidates) + 1)]
            return DReflectionResult(decisions, None), call
        call.failure_type = failure
        return DReflectionResult([], None), call

    return run


@pytest.mark.parametrize("failure", [None, "rate_limit"], ids=["filtered", "over-the-limit"])
def test_a_draft_is_written_only_once_its_entry_is_out(tmp_path, monkeypatch, sent, failure) -> None:
    monkeypatch.setattr(review, "reflection_run", _filters(failure))
    _emit(tmp_path)
    draft = tmp_path / "draft_space.md"
    with monkeypatch.context() as full:
        full.setattr(emit, "rewrite_jsonl_lines", _full_disk)
        _tick(tmp_path)

    assert not draft.exists() and len(read_candidates(tmp_path)) == 1

    _tick(tmp_path)
    _tick(tmp_path)

    assert draft.read_text().count("demoted_by") == 1 and read_candidates(tmp_path) == [] and sent == []


def test_after_three_gate_failures_one_entry_that_fails_does_not_stop_the_others(tmp_path, monkeypatch, decision, sent) -> None:
    monkeypatch.setattr(review, "reflection_run", _filters("provider_error"))
    monkeypatch.setattr(review, "read_recent_d_calls", lambda *_a, **_k: [SimpleNamespace(failure_type="timeout")] * 3)
    checks: list[int] = []

    def fails_once(*_args, **_kwargs):
        checks.append(1)
        if len(checks) == 1:
            raise OSError("the audit log cannot be read")
        return True, None

    monkeypatch.setattr(review, "check_send_allowed", fails_once)
    _emit(tmp_path, "a")
    _emit(tmp_path, "b")

    _tick(tmp_path)

    assert sent == ["message"] and [c.source_id for c in read_candidates(tmp_path)] == ["a"]


def test_a_twin_the_review_cannot_use_does_not_stand_in_for_a_set_aside_entry(tmp_path) -> None:
    _emit(tmp_path)
    aside = damaged_files.move_aside(_queue(tmp_path), tmp_path, "2026-12-01T00-00-00Z", flat=True)
    row = json.loads(_lines(aside)[0]) | {"candidate_id": "unusable", "ts": 5}
    _queue(tmp_path).write_text(json.dumps(row) + "\n")

    emit.take_in_leftover_candidates(tmp_path)

    assert aside.exists()  # the only usable copy of that outreach


def test_of_two_entries_for_the_same_outreach_the_newer_one_stays(tmp_path, decision, sent) -> None:
    for stamp in ("2026-12-01T00-00-00Z", "2026-12-02T00-00-00Z"):
        _emit(tmp_path, candidate_id=stamp)
        damaged_files.move_aside(_queue(tmp_path), tmp_path, stamp, flat=True)

    emit.take_in_leftover_candidates(tmp_path)

    assert [c.candidate_id for c in read_candidates(tmp_path)] == ["2026-12-02T00-00-00Z"]
    assert list(tmp_path.glob("damaged_files/initiate_candidates.jsonl.*")) == []
