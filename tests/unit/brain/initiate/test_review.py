"""Tests for brain.initiate.review — orchestrator tick."""

from __future__ import annotations

import contextlib
import json
import sqlite3
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import MagicMock, patch
from zoneinfo import ZoneInfo

import pytest

from brain.bridge import cli_throttle, provider_auth
from brain.bridge.cli_throttle import ShutdownDeferred, ThrottleDeferred
from brain.bridge.provider_auth import ProviderAuthDeferred
from brain.initiate.emit import emit_initiate_candidate, read_candidates
from brain.initiate.review import run_initiate_review_tick
from brain.initiate.schemas import EmotionalSnapshot, SemanticContext
from brain.memory.store import Memory, MemoryStore

# A fixed non-UTC zone (not the host's OS timezone): check_send_allowed treats a
# non-zero offset as already user-local and reads the wall-clock hour directly,
# whereas tzinfo=UTC is re-converted via .astimezone() to whatever timezone the
# test host runs in — so a "safe noon" could land inside the 23-07 blackout on
# a UTC+12..+14 or UTC-10..-12 runner (#143, same pattern as #142).
_LOCAL = ZoneInfo("America/Los_Angeles")



def _snap() -> EmotionalSnapshot:
    return EmotionalSnapshot(
        vector={"longing": 7},
        rolling_baseline_mean=5.0,
        rolling_baseline_stdev=1.0,
        current_resonance=7.4,
        delta_sigma=2.4,
    )


def _ctx() -> SemanticContext:
    return SemanticContext(linked_memory_ids=["m_xyz"], topic_tags=["dream"])


def _fake_provider(decision: str = "send_quiet") -> MagicMock:
    """Provider that returns canned outputs for subject/tone/decision."""
    provider = MagicMock()
    responses = [
        "the dream from this morning",  # subject
        "the dream from this morning landed somewhere",  # tone
        f'{{"decision": "{decision}", "reasoning": "x"}}',  # decision
    ]
    provider.complete = MagicMock(side_effect=responses)
    return provider


def _promote_all_reflection_run(candidates, *, deps):
    """Stub for reflection_run that promotes every candidate unconditionally.

    Used by existing tests that pre-date D-reflection wiring so they
    continue to exercise composition behaviour without hitting real LLMs.
    """
    from brain.initiate.d_call_schema import DCallRow, make_d_call_id
    from brain.initiate.reflection import DDecision, DReflectionResult

    decisions = [DDecision(i, "promote", "test stub", "high") for i in range(1, len(candidates) + 1)]
    result = DReflectionResult(decisions=decisions, tick_note=None)
    dcall = DCallRow(
        d_call_id=make_d_call_id(deps.now),
        ts=deps.now.isoformat(),
        tick_id=deps.tick_id,
        model_tier_used="haiku",
        candidates_in=len(candidates),
        promoted_out=len(candidates),
        filtered_out=0,
        latency_ms=0,
        tokens_input=0,
        tokens_output=0,
    )
    return result, dcall


def test_review_tick_processes_queued_candidate_writes_audit(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr("brain.initiate.review.reflection_run", _promote_all_reflection_run)
    emit_initiate_candidate(
        tmp_path,
        kind="message",
        source="dream",
        source_id="dream_abc",
        emotional_snapshot=_snap(),
        semantic_context=_ctx(),
    )
    run_initiate_review_tick(
        tmp_path,
        provider=_fake_provider("send_quiet"),
        voice_template="be warm",
        cap_per_tick=3,
    )
    audit_path = tmp_path / "initiate_audit.jsonl"
    assert audit_path.exists()
    lines = audit_path.read_text().splitlines()
    assert len(lines) == 1
    assert '"decision": "send_quiet"' in lines[0]


def test_review_tick_removes_processed_candidate_from_queue(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr("brain.initiate.review.reflection_run", _promote_all_reflection_run)
    emit_initiate_candidate(
        tmp_path,
        kind="message",
        source="dream",
        source_id="dream_abc",
        emotional_snapshot=_snap(),
        semantic_context=_ctx(),
    )
    run_initiate_review_tick(
        tmp_path,
        provider=_fake_provider(),
        voice_template="x",
        cap_per_tick=3,
    )
    assert read_candidates(tmp_path) == []


def test_review_tick_respects_cap_per_tick(tmp_path: Path, monkeypatch) -> None:
    """Only `cap_per_tick` candidates are processed in one call."""
    monkeypatch.setattr("brain.initiate.review.reflection_run", _promote_all_reflection_run)
    for i in range(5):
        emit_initiate_candidate(
            tmp_path,
            kind="message",
            source="dream",
            source_id=f"dream_{i}",
            emotional_snapshot=_snap(),
            semantic_context=_ctx(),
        )
    provider = MagicMock()
    canned = ["subject", "tone", '{"decision": "send_quiet", "reasoning": "x"}'] * 3
    provider.complete = MagicMock(side_effect=canned)
    run_initiate_review_tick(
        tmp_path,
        provider=provider,
        voice_template="x",
        cap_per_tick=3,
    )
    # 5 emitted, 3 processed, 2 remaining
    assert len(read_candidates(tmp_path)) == 2
    audit_lines = (tmp_path / "initiate_audit.jsonl").read_text().splitlines()
    assert len(audit_lines) == 3


def test_review_tick_gate_blocks_send_records_hold(tmp_path: Path, monkeypatch) -> None:
    """When decision = send_notify but gate denies (blackout), audit shows hold."""
    monkeypatch.setattr("brain.initiate.review.reflection_run", _promote_all_reflection_run)
    emit_initiate_candidate(
        tmp_path,
        kind="message",
        source="dream",
        source_id="dream_abc",
        emotional_snapshot=_snap(),
        semantic_context=_ctx(),
    )
    provider = _fake_provider("send_notify")
    # A fixed non-UTC offset (not the host's OS timezone) so the gate takes
    # its "already user-local" branch deterministically — see
    # `check_send_allowed`'s tzinfo/utcoffset() branch in brain/initiate/gates.py
    # and the same pattern in test_gates.py::test_check_send_allowed_blocks_notify_in_blackout.
    # A tzinfo=UTC value here would be re-converted via `.astimezone()` to
    # whatever local timezone the test happens to run in, making the
    # blackout check (and thus this test) pass or fail depending on the
    # host machine's configured timezone/DST offset for this date.
    blackout_time = datetime(2026, 5, 11, 1, 30, tzinfo=ZoneInfo("America/Los_Angeles"))
    with patch("brain.initiate.review.datetime") as mock_dt:
        mock_dt.now = MagicMock(return_value=blackout_time)
        mock_dt.fromisoformat = datetime.fromisoformat
        run_initiate_review_tick(
            tmp_path,
            provider=provider,
            voice_template="x",
            cap_per_tick=3,
            now=blackout_time,
        )
    audit_line = (tmp_path / "initiate_audit.jsonl").read_text().strip()
    assert '"decision": "hold"' in audit_line
    assert "blackout" in audit_line


def test_review_tick_handles_compose_exception_as_error_decision(
    tmp_path: Path, monkeypatch
) -> None:
    """A composition failure produces decision=error, candidate not requeued."""
    monkeypatch.setattr("brain.initiate.review.reflection_run", _promote_all_reflection_run)
    emit_initiate_candidate(
        tmp_path,
        kind="message",
        source="dream",
        source_id="dream_abc",
        emotional_snapshot=_snap(),
        semantic_context=_ctx(),
    )
    provider = MagicMock(complete=MagicMock(side_effect=RuntimeError("boom")))
    # generate() is called by D's LLMCall wrapper; complete() by composition.
    # We want generate to succeed (so D promotes) but complete to fail (so
    # composition errors). Provide generate as a pass-through that returns
    # canned JSON so D doesn't escalate, then composition errors via complete.
    provider.generate = MagicMock(return_value='{"decisions":[]}')
    run_initiate_review_tick(
        tmp_path,
        provider=provider,
        voice_template="x",
        cap_per_tick=3,
    )
    audit_line = (tmp_path / "initiate_audit.jsonl").read_text().strip()
    assert '"decision": "error"' in audit_line
    # Candidate is dropped from the queue (the fresh emission next event
    # will rejoin if still relevant).
    assert read_candidates(tmp_path) == []


@pytest.mark.parametrize(("refusal", "calls_before_it"), [(ShutdownDeferred, 1), (ProviderAuthDeferred, 0)])
def test_a_refused_call_keeps_every_reach_out_for_the_next_run(
    tmp_path: Path, monkeypatch, refusal: type[Exception], calls_before_it: int
) -> None:
    """#1014: "not now" (the bridge is stopping, the login expired) is no failed composition: the refusal goes on to the
    central pass, which runs the job again, and nothing is written or removed."""
    monkeypatch.setattr("brain.initiate.review.reflection_run", _promote_all_reflection_run)
    for i in range(2):
        emit_initiate_candidate(
            tmp_path, kind="message", source="dream", source_id=f"dream_{i}", emotional_snapshot=_snap(), semantic_context=_ctx()
        )
    waiting = [c.candidate_id for c in read_candidates(tmp_path)]
    provider = MagicMock(complete=MagicMock(side_effect=["a subject"] * calls_before_it + [refusal("not now")] * 2))
    with pytest.raises(refusal):
        run_initiate_review_tick(tmp_path, provider=provider, voice_template="x", cap_per_tick=3)
    assert provider.complete.call_count == calls_before_it + 1  # the second one is not tried either
    assert [c.candidate_id for c in read_candidates(tmp_path)] == waiting
    assert not (tmp_path / "initiate_audit.jsonl").exists()

    answers = ["subject", "tone", '{"decision": "send_quiet", "reasoning": "x"}'] * 2
    run_initiate_review_tick(
        tmp_path, provider=MagicMock(complete=MagicMock(side_effect=answers)), voice_template="x", cap_per_tick=3
    )
    assert read_candidates(tmp_path) == []
    rows = (tmp_path / "initiate_audit.jsonl").read_text(encoding="utf-8").splitlines()
    assert [json.loads(row)["candidate_id"] for row in rows] == waiting


@pytest.mark.no_base_failure(reason="guards #1014 on the promote-all loop, which lets a refusal through on main")
def test_a_refusal_after_d_failed_three_times_goes_on_to_the_central_pass_too(tmp_path: Path, monkeypatch) -> None:
    def _d_timed_out(candidates, *, deps):
        result, dcall = _promote_all_reflection_run(candidates, deps=deps)
        return replace(result, decisions=[]), replace(dcall, failure_type="timeout")

    monkeypatch.setattr("brain.initiate.review.reflection_run", _d_timed_out)
    monkeypatch.setattr(
        "brain.initiate.review.read_recent_d_calls",
        lambda *_a, **_k: [MagicMock(failure_type="timeout")] * 3,
    )
    emit_initiate_candidate(
        tmp_path, kind="message", source="dream", source_id="dream_abc", emotional_snapshot=_snap(), semantic_context=_ctx()
    )
    provider = MagicMock(complete=MagicMock(side_effect=ProviderAuthDeferred("not now")))
    with pytest.raises(ProviderAuthDeferred):
        run_initiate_review_tick(tmp_path, provider=provider, voice_template="x", cap_per_tick=3)
    assert len(read_candidates(tmp_path)) == 1


@pytest.mark.parametrize(("stopping", "failure", "kept"), [
    (False, "OAuth session expired", 1),
    (True, "exit 143", 1),
    pytest.param(False, "Not logged in", 0, marks=pytest.mark.no_base_failure(
        reason="guards that a sign the login may be gone, which the provider has not confirmed, is not retried every minute"
    )),
])
def test_the_call_that_runs_into_it_keeps_its_reach_out_too(
    tmp_path: Path, monkeypatch, stopping: bool, failure: str, kept: int
) -> None:
    """#1014: the call that finds the login expired, or that the stopping bridge cuts off, fails instead of being refused."""
    monkeypatch.setattr("brain.initiate.review.reflection_run", _promote_all_reflection_run)
    emit_initiate_candidate(
        tmp_path, kind="message", source="dream", source_id="dream_abc", emotional_snapshot=_snap(), semantic_context=_ctx()
    )

    def _fails(_prompt: str) -> str:
        if stopping:
            cli_throttle.request_shutdown()
        provider_auth.note_cli_failure(failure)  # as the real provider does with every failure text
        raise RuntimeError(failure)

    with contextlib.suppress(ThrottleDeferred):
        run_initiate_review_tick(tmp_path, provider=MagicMock(complete=_fails), voice_template="x", cap_per_tick=3)
    expired = provider_auth.login_expired()
    assert (stopping or expired) is bool(kept)
    assert len(read_candidates(tmp_path)) == kept, f"stopping={stopping}, provider_auth.login_expired()={expired}"
    assert (tmp_path / "initiate_audit.jsonl").exists() is not bool(kept)


@pytest.mark.parametrize(("first_answer", "recalls"), [
    (RuntimeError("boom"), 0),
    pytest.param("a subject", 1, marks=pytest.mark.no_base_failure(reason="guards that a written reach-out still counts")),
])
def test_a_memory_counts_as_recalled_once_the_model_has_answered(
    tmp_path: Path, monkeypatch, first_answer: str | Exception, recalls: int
) -> None:
    """#1014: like a dream or a research run (#587), a call that fails showed her no memory."""
    monkeypatch.setattr("brain.initiate.review.reflection_run", _promote_all_reflection_run)
    with contextlib.closing(MemoryStore(tmp_path / "memories.db")) as store:
        memory = Memory.create_new(content="the harbour at dusk", memory_type="conversation", domain="us", emotions={"love": 5.0})
        store.create(memory)
    emit_initiate_candidate(
        tmp_path, kind="message", source="dream", source_id="dream_abc", emotional_snapshot=_snap(),
        semantic_context=SemanticContext(linked_memory_ids=[memory.id], topic_tags=["dream"]),
    )
    provider = MagicMock(complete=MagicMock(side_effect=[first_answer, "tone", '{"decision": "hold", "reasoning": "x"}']))
    run_initiate_review_tick(tmp_path, provider=provider, voice_template="x", cap_per_tick=3)
    assert "the harbour at dusk" in provider.complete.call_args_list[0].args[0]
    with contextlib.closing(MemoryStore(tmp_path / "memories.db")) as store:
        assert store.get(memory.id, bump=False).recall_count == recalls


@pytest.mark.no_base_failure(reason="guards the count of #1014: there was no count after the answer before")
def test_a_recall_that_cannot_be_counted_does_not_cost_the_message(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr("brain.initiate.review.reflection_run", _promote_all_reflection_run)
    with contextlib.closing(MemoryStore(tmp_path / "memories.db")) as store:
        memory = Memory.create_new(content="the harbour at dusk", memory_type="conversation", domain="us", emotions={"love": 5.0})
        store.create(memory)
    emit_initiate_candidate(
        tmp_path, kind="message", source="dream", source_id="dream_abc", emotional_snapshot=_snap(),
        semantic_context=SemanticContext(linked_memory_ids=[memory.id], topic_tags=["dream"]),
    )

    real_get = MemoryStore.get

    def _locked_when_counting(self, memory_id, *, bump=True):
        if bump:
            raise sqlite3.OperationalError("database is locked")
        return real_get(self, memory_id, bump=bump)

    monkeypatch.setattr(MemoryStore, "get", _locked_when_counting)
    run_initiate_review_tick(tmp_path, provider=_fake_provider("hold"), voice_template="x", cap_per_tick=3)
    row = json.loads((tmp_path / "initiate_audit.jsonl").read_text(encoding="utf-8"))
    assert row["decision"] == "hold", row["decision_reasoning"]


def test_review_tick_no_op_when_queue_empty(tmp_path: Path) -> None:
    """Empty queue → no audit writes, no errors, no LLM calls."""
    provider = MagicMock(complete=MagicMock())
    run_initiate_review_tick(
        tmp_path,
        provider=provider,
        voice_template="x",
        cap_per_tick=3,
    )
    assert not (tmp_path / "initiate_audit.jsonl").exists()
    provider.complete.assert_not_called()


def test_review_tick_publishes_initiate_delivered_on_send(tmp_path: Path, monkeypatch) -> None:
    """When the decision is to send, the review tick MUST publish an
    ``initiate_delivered`` event so the frontend banner pipeline wakes up.

    The frontend ChatPanel subscribes to this event on the bridge /events
    stream; without the publish, the brain's outreach is invisible to the
    user even though the audit row says "delivered".

    Time is pinned to a known non-blackout hour because send_notify gates
    through the 23:00–07:00 user-local blackout window. Without this pin,
    the test silently flipped to ``decision="hold"`` whenever the suite
    ran past 11 PM local — see ``test_review_tick_gate_blocks_send_records_hold``
    for the inverse case that proves the gate.
    """
    from brain.bridge import events

    daytime = datetime(2026, 5, 16, 14, 0, tzinfo=_LOCAL)  # 14:00 local — well outside blackout
    monkeypatch.setattr("brain.initiate.review.reflection_run", _promote_all_reflection_run)
    emit_initiate_candidate(
        tmp_path,
        kind="message",
        source="dream",
        source_id="dream_abc",
        emotional_snapshot=_snap(),
        semantic_context=_ctx(),
    )

    captured: list[dict] = []
    events.set_publisher(captured.append)  # autouse conftest resets after the test
    run_initiate_review_tick(
        tmp_path,
        provider=_fake_provider("send_notify"),
        voice_template="be warm",
        cap_per_tick=3,
        now=daytime,
    )

    delivered = [e for e in captured if e.get("type") == "initiate_delivered"]
    assert len(delivered) == 1, f"expected 1 initiate_delivered event, got: {captured}"
    event = delivered[0]
    assert event["urgency"] == "notify"
    assert event["state"] == "delivered"
    assert event["audit_id"].startswith("ia_")
    assert isinstance(event["body"], str) and event["body"]
    assert isinstance(event["timestamp"], str) and event["timestamp"]


def test_review_tick_does_not_publish_on_hold(tmp_path: Path, monkeypatch) -> None:
    """Hold decisions must NOT publish initiate_delivered — the user
    should only see banners for outreach the brain actually committed to."""
    from brain.bridge import events

    monkeypatch.setattr("brain.initiate.review.reflection_run", _promote_all_reflection_run)
    emit_initiate_candidate(
        tmp_path,
        kind="message",
        source="dream",
        source_id="dream_abc",
        emotional_snapshot=_snap(),
        semantic_context=_ctx(),
    )

    captured: list[dict] = []
    events.set_publisher(captured.append)  # autouse conftest resets after the test
    run_initiate_review_tick(
        tmp_path,
        provider=_fake_provider("hold"),
        voice_template="be warm",
        cap_per_tick=3,
    )

    delivered = [e for e in captured if e.get("type") == "initiate_delivered"]
    assert delivered == []


def test_run_initiate_review_tick_skips_d_when_queue_empty(tmp_path: Path, monkeypatch) -> None:
    """No candidates → no D call, no composition."""
    called = {"d": 0}

    def fake_run(candidates, *, deps):
        called["d"] += 1
        raise AssertionError("D should not be called on empty queue")

    monkeypatch.setattr("brain.initiate.review.reflection_run", fake_run)
    persona = tmp_path / "persona"
    persona.mkdir()
    provider = MagicMock()
    run_initiate_review_tick(persona, provider=provider, voice_template="x", cap_per_tick=3)
    assert called["d"] == 0


def test_run_initiate_review_tick_demotes_filtered_to_draft(tmp_path: Path, monkeypatch) -> None:
    """D-filter decision → candidate goes to draft_space.md, NOT composition."""
    from brain.initiate.d_call_schema import DCallRow, make_d_call_id
    from brain.initiate.reflection import DDecision, DReflectionResult

    persona = tmp_path / "p"
    now = datetime(2026, 5, 12, 10, 0, 0, tzinfo=UTC)
    emit_initiate_candidate(
        persona,
        kind="message",
        source="dream",
        source_id="d_x",
        semantic_context=SemanticContext(),
        now=now,
    )

    def fake_reflection_run(candidates, *, deps):
        result = DReflectionResult(
            decisions=[DDecision(1, "filter", "private weather", "high")],
            tick_note=None,
        )
        dcall = DCallRow(
            d_call_id=make_d_call_id(now),
            ts=now.isoformat(),
            tick_id=deps.tick_id,
            model_tier_used="haiku",
            candidates_in=1,
            promoted_out=0,
            filtered_out=1,
            latency_ms=10,
            tokens_input=10,
            tokens_output=10,
        )
        return result, dcall

    compose_called: list = []

    def fake_process_one(persona_dir, candidate, *, provider, voice_template, now, user_name="my user", companion_name="Nell", user_presence=None):
        compose_called.append(candidate.candidate_id)

    monkeypatch.setattr("brain.initiate.review.reflection_run", fake_reflection_run)
    monkeypatch.setattr("brain.initiate.review._process_one_candidate", fake_process_one)

    provider = MagicMock()
    run_initiate_review_tick(
        persona, provider=provider, voice_template="x", cap_per_tick=3, now=now
    )

    assert read_candidates(persona) == []
    assert (persona / "draft_space.md").exists()
    assert compose_called == []


def test_three_consecutive_failures_promote_all_fallback(tmp_path, monkeypatch):
    """After 3 consecutive timeout/provider_error failures across the same
    candidate cohort, fall through to 'promote all' so candidates aren't stranded."""
    from datetime import UTC, datetime, timedelta

    from brain.initiate.d_call_schema import DCallRow
    from brain.initiate.emit import emit_initiate_candidate, read_candidates
    from brain.initiate.reflection import DReflectionResult
    from brain.initiate.review import run_initiate_review_tick
    from brain.initiate.schemas import SemanticContext

    persona = tmp_path / "p"
    base_time = datetime(2026, 5, 12, 10, 0, 0, tzinfo=UTC)

    emit_initiate_candidate(
        persona,
        kind="message",
        source="dream",
        source_id="d_pf",
        semantic_context=SemanticContext(),
        now=base_time,
    )

    invocation_count = {"n": 0}

    def fake_reflection_run(candidates, *, deps):
        invocation_count["n"] += 1
        return (
            DReflectionResult(decisions=[], tick_note=None),
            DCallRow(
                d_call_id=f"dc_{invocation_count['n']}",
                ts=deps.now.isoformat(),
                tick_id=f"t_{invocation_count['n']}",
                model_tier_used="haiku",
                candidates_in=1,
                promoted_out=0,
                filtered_out=0,
                latency_ms=30000,
                tokens_input=0,
                tokens_output=0,
                failure_type="timeout",
            ),
        )

    compose_calls: list[str] = []

    def fake_compose(persona_dir, candidate, *, provider, voice_template, now, user_name="my user", companion_name="Nell", user_presence=None):
        compose_calls.append(candidate.candidate_id)

    monkeypatch.setattr("brain.initiate.review.reflection_run", fake_reflection_run)
    monkeypatch.setattr("brain.initiate.review._process_one_candidate", fake_compose)

    # Tick 1 and 2: only 2 consecutive failures — candidates remain in queue.
    tick1_time = base_time + timedelta(minutes=1)
    tick2_time = base_time + timedelta(minutes=2)
    tick3_time = base_time + timedelta(minutes=3)

    run_initiate_review_tick(
        persona, provider=MagicMock(), voice_template="x", cap_per_tick=3, now=tick1_time
    )
    run_initiate_review_tick(
        persona, provider=MagicMock(), voice_template="x", cap_per_tick=3, now=tick2_time
    )
    assert len(read_candidates(persona)) == 1
    assert compose_calls == []

    # Tick 3: third consecutive failure — fall through to promote-all.
    run_initiate_review_tick(
        persona, provider=MagicMock(), voice_template="x", cap_per_tick=3, now=tick3_time
    )
    assert len(compose_calls) == 1
    assert "ic_" in compose_calls[0]  # candidate_id is always ic_<timestamp>_<rand>


def _fake_voice_edit_provider(decision: str = "send_quiet") -> MagicMock:
    """Provider for voice_edit_proposal — compose_decision_voice_edit calls
    provider.complete exactly once, returning the decision JSON directly."""
    provider = MagicMock()
    provider.complete = MagicMock(
        return_value=f'{{"decision": "{decision}", "reasoning": "evidence is strong"}}'
    )
    return provider


def test_initiate_delivered_event_carries_kind_and_diff(tmp_path: Path, monkeypatch) -> None:
    """initiate_delivered event must carry kind + diff.

    - voice_edit_proposal candidate → kind='voice_edit_proposal', diff is the
      diff string from the proposal.
    - plain message candidate → kind='message', diff is None.

    The frontend ChatPanel branches on event.kind to decide whether to render
    VoiceEditPanel (inline diff UI) or the generic InitiateBanner.
    """
    from brain.bridge import events

    daytime = datetime(2026, 5, 16, 14, 0, tzinfo=_LOCAL)  # see _LOCAL
    monkeypatch.setattr("brain.initiate.review.reflection_run", _promote_all_reflection_run)

    # Set up persona subdirectory so review.py can look for voice.md / crystallizations.db
    persona = tmp_path / "persona"
    persona.mkdir()

    # --- voice_edit_proposal candidate ---
    emit_initiate_candidate(
        persona,
        kind="voice_edit_proposal",
        source="voice_reflection",
        source_id="vr_kind_diff_test",
        semantic_context=_ctx(),
        proposal={
            "diff": "- old line\n+ new line",
            "old_text": "old line",
            "new_text": "new line",
            "rationale": "felt too clipped",
            "evidence": ["e1", "e2", "e3"],
        },
    )

    captured: list[dict] = []
    events.set_publisher(captured.append)  # autouse conftest resets after the test
    run_initiate_review_tick(
        persona,
        provider=_fake_voice_edit_provider("send_quiet"),
        voice_template="be warm",
        cap_per_tick=3,
        now=daytime,
    )

    delivered = [e for e in captured if e.get("type") == "initiate_delivered"]
    assert len(delivered) == 1, f"expected 1 initiate_delivered, got: {captured}"
    ve_event = delivered[0]
    assert ve_event["kind"] == "voice_edit_proposal", f"kind wrong: {ve_event}"
    assert isinstance(ve_event["diff"], str) and ve_event["diff"], f"diff missing: {ve_event}"

    # --- plain message candidate (fresh persona dir — no prior send so gate passes) ---
    persona2 = tmp_path / "persona2"
    persona2.mkdir()
    emit_initiate_candidate(
        persona2,
        kind="message",
        source="dream",
        source_id="dream_kind_diff_test",
        emotional_snapshot=_snap(),
        semantic_context=_ctx(),
    )

    captured2: list[dict] = []
    events.set_publisher(captured2.append)  # autouse conftest resets after the test
    run_initiate_review_tick(
        persona2,
        provider=_fake_provider("send_quiet"),
        voice_template="be warm",
        cap_per_tick=3,
        now=daytime,
    )

    delivered2 = [e for e in captured2 if e.get("type") == "initiate_delivered"]
    assert len(delivered2) == 1, f"expected 1 initiate_delivered for message, got: {captured2}"
    msg_event = delivered2[0]
    assert msg_event["kind"] == "message", f"kind wrong for message: {msg_event}"
    assert msg_event["diff"] is None, f"diff should be None for message: {msg_event}"


def test_run_initiate_review_tick_emits_drift_alert(tmp_path, monkeypatch):
    """When detect_drift returns a DriftAlert, the review tick should
    emit a structured supervisor event."""
    from datetime import UTC, datetime

    from brain.initiate.adaptive import DriftAlert
    from brain.initiate.d_call_schema import DCallRow
    from brain.initiate.emit import emit_initiate_candidate
    from brain.initiate.reflection import DDecision, DReflectionResult
    from brain.initiate.review import run_initiate_review_tick
    from brain.initiate.schemas import SemanticContext

    persona = tmp_path / "p"
    now = datetime(2026, 5, 13, 10, 0, 0, tzinfo=UTC)
    emit_initiate_candidate(
        persona,
        kind="message",
        source="dream",
        source_id="d1",
        semantic_context=SemanticContext(),
        now=now,
    )

    def fake_reflection_run(candidates, *, deps):
        return (
            DReflectionResult(
                decisions=[DDecision(1, "promote", "x", "high")],
                tick_note=None,
            ),
            DCallRow(
                d_call_id="dc",
                ts=now.isoformat(),
                tick_id="t",
                model_tier_used="haiku",
                candidates_in=1,
                promoted_out=1,
                filtered_out=0,
                latency_ms=10,
                tokens_input=10,
                tokens_output=10,
            ),
        )

    def fake_detect_drift(persona_dir):
        return DriftAlert(
            current_rate=0.9,
            historical_median=0.3,
            delta_sigma=3.0,
        )

    captured_events: list[dict] = []

    def fake_emit_supervisor_event(event: dict) -> None:
        captured_events.append(event)

    monkeypatch.setattr("brain.initiate.review.reflection_run", fake_reflection_run)
    monkeypatch.setattr("brain.initiate.review.detect_drift", fake_detect_drift)
    monkeypatch.setattr("brain.initiate.review._emit_supervisor_event", fake_emit_supervisor_event)
    monkeypatch.setattr("brain.initiate.review._process_one_candidate", lambda *a, **k: None)

    run_initiate_review_tick(
        persona, provider=MagicMock(), voice_template="x", cap_per_tick=3, now=now
    )

    assert len(captured_events) == 1
    event = captured_events[0]
    assert event["type"] == "d_reflection_drift_detected"
    assert event["current_rate"] == 0.9
    assert event["delta_sigma"] == 3.0


def test_run_initiate_review_tick_calls_calibration_closer(tmp_path, monkeypatch):
    """run_initiate_review_tick should call run_calibration_closer_tick
    at the start of every pass."""
    from brain.initiate.review import run_initiate_review_tick

    closer_calls: list = []

    def fake_closer(persona_dir, *, now=None):
        closer_calls.append(persona_dir)

    monkeypatch.setattr("brain.initiate.review.run_calibration_closer_tick", fake_closer)
    persona = tmp_path / "p"
    persona.mkdir()
    run_initiate_review_tick(persona, provider=MagicMock(), voice_template="test")
    assert len(closer_calls) == 1
    assert closer_calls[0] == persona


def test_run_initiate_review_tick_calls_resonance_tick(tmp_path, monkeypatch):
    """run_initiate_review_tick should call run_resonance_tick on every pass."""
    from brain.initiate.review import run_initiate_review_tick

    resonance_calls: list = []

    def fake_resonance(persona_dir, *, now=None, is_rest_state=False):
        resonance_calls.append(persona_dir)

    monkeypatch.setattr("brain.initiate.review.run_resonance_tick", fake_resonance)
    monkeypatch.setattr(
        "brain.initiate.review.run_calibration_closer_tick",
        lambda *args, **kwargs: None,
    )
    persona = tmp_path / "p"
    persona.mkdir()
    run_initiate_review_tick(persona, provider=MagicMock(), voice_template="test")
    assert len(resonance_calls) == 1
    assert resonance_calls[0] == persona


# ---------------------------------------------------------------------------
# B7 — soft body-energy rest gate on recall-resonance outbound (fail-open)
# ---------------------------------------------------------------------------

def test_review_tick_passes_rest_state_through(tmp_path: Path, monkeypatch) -> None:
    """run_initiate_review_tick(..., is_rest_state=True) must forward the flag
    to run_resonance_tick so the recall-resonance source is suppressed."""
    from brain.initiate.review import run_initiate_review_tick

    captured: dict[str, object] = {}

    def fake_resonance(persona_dir, *, now=None, is_rest_state=False):
        captured["is_rest_state"] = is_rest_state

    monkeypatch.setattr("brain.initiate.review.run_resonance_tick", fake_resonance)
    monkeypatch.setattr(
        "brain.initiate.review.run_calibration_closer_tick",
        lambda *args, **kwargs: None,
    )
    persona = tmp_path / "p"
    persona.mkdir()

    run_initiate_review_tick(persona, provider=MagicMock(), voice_template="x", is_rest_state=True)
    assert captured.get("is_rest_state") is True, (
        f"is_rest_state not forwarded: captured={captured}"
    )


def test_review_tick_passes_rest_state_false_by_default(tmp_path: Path, monkeypatch) -> None:
    """Default (no is_rest_state kwarg) should pass False to run_resonance_tick."""
    from brain.initiate.review import run_initiate_review_tick

    captured: dict[str, object] = {}

    def fake_resonance(persona_dir, *, now=None, is_rest_state=False):
        captured["is_rest_state"] = is_rest_state

    monkeypatch.setattr("brain.initiate.review.run_resonance_tick", fake_resonance)
    monkeypatch.setattr(
        "brain.initiate.review.run_calibration_closer_tick",
        lambda *args, **kwargs: None,
    )
    persona = tmp_path / "p"
    persona.mkdir()

    run_initiate_review_tick(persona, provider=MagicMock(), voice_template="x")
    assert captured.get("is_rest_state") is False


def test_rest_energy_threshold_constant_exists() -> None:
    """_REST_ENERGY_THRESHOLD must be a public constant on the review module."""
    from brain.initiate import review  # noqa: F401

    assert hasattr(review, "_REST_ENERGY_THRESHOLD"), (
        "_REST_ENERGY_THRESHOLD not found on brain.initiate.review"
    )
    threshold = review._REST_ENERGY_THRESHOLD  # type: ignore[attr-defined]
    assert isinstance(threshold, int), f"expected int, got {type(threshold)}"
    assert 1 <= threshold <= 5, f"threshold {threshold} outside expected 1-5 range"


def test_rest_state_from_energy_low_is_true() -> None:
    """_rest_state_from_energy with low energy must return True."""
    from brain.initiate.review import (  # type: ignore[attr-defined]
        _REST_ENERGY_THRESHOLD,
        _rest_state_from_energy,
    )

    assert _rest_state_from_energy(_REST_ENERGY_THRESHOLD) is True
    assert _rest_state_from_energy(1) is True


def test_rest_state_from_energy_active_is_false() -> None:
    """_rest_state_from_energy with energy > threshold must return False."""
    from brain.initiate.review import (  # type: ignore[attr-defined]
        _REST_ENERGY_THRESHOLD,
        _rest_state_from_energy,
    )

    assert _rest_state_from_energy(_REST_ENERGY_THRESHOLD + 1) is False
    assert _rest_state_from_energy(10) is False


@pytest.mark.no_base_failure(
    reason=(
        "the function compares whatever number it is given, on the base commit as well; what #650 changed is that every "
        "caller now passes the unrounded saved level, which tests/unit/brain/test_energy_readers_one_level.py proves "
        "through the real reader and which does fail on the base"
    )
)
def test_rest_state_from_energy_compares_the_unrounded_level() -> None:
    """Spec 4: on at 3.0 or below, off at 3.4 (it was on below 3.5 when the level was rounded first)."""
    from brain.initiate.review import _rest_state_from_energy  # type: ignore[attr-defined]

    assert _rest_state_from_energy(3.0) is True
    assert _rest_state_from_energy(2.999) is True
    assert _rest_state_from_energy(3.0001) is False
    assert _rest_state_from_energy(3.4) is False
    assert _rest_state_from_energy(3.5) is False


def test_rest_state_from_energy_none_is_false() -> None:
    """_rest_state_from_energy(None) must return False — fail-open on unreadable body."""
    from brain.initiate.review import _rest_state_from_energy  # type: ignore[attr-defined]

    assert _rest_state_from_energy(None) is False


# ---------------------------------------------------------------------------
# W8 — delivered reach-out moves felt state by source (T3)
# ---------------------------------------------------------------------------


def test_delivered_reach_out_writes_source_emotions(tmp_path: Path, monkeypatch) -> None:
    """When a candidate is DELIVERED, write_initiate_memory must be called with
    reach_emotions=reach_emotions_for(candidate.source).

    For source="dream", reach_emotions_for returns:
      {"tenderness": 0.15, "vulnerability": 0.10}
    so the persisted initiate-outbound memory must carry tenderness > 0.
    """
    from brain.memory.store import MemoryStore

    daytime = datetime(2026, 5, 16, 14, 0, tzinfo=_LOCAL)  # see _LOCAL
    monkeypatch.setattr("brain.initiate.review.reflection_run", _promote_all_reflection_run)

    emit_initiate_candidate(
        tmp_path,
        kind="message",
        source="dream",
        source_id="dream_w8_test",
        emotional_snapshot=_snap(),
        semantic_context=_ctx(),
    )

    run_initiate_review_tick(
        tmp_path,
        provider=_fake_provider("send_quiet"),
        voice_template="be warm",
        cap_per_tick=3,
        now=daytime,
    )

    store = MemoryStore(tmp_path / "memories.db")
    try:
        mems = store.list_active(limit=20)
        initiate_mems = [m for m in mems if "initiate" in (m.tags or [])]
        assert initiate_mems, "no initiate-tagged memory was written"
        delivered = [m for m in initiate_mems if "delivered" in (m.tags or [])]
        assert delivered, f"no delivered-tagged memory; initiate_mems={initiate_mems}"
        m = delivered[0]
        assert m._stored_emotions.get("tenderness", 0) > 0, (
            f"tenderness missing or zero in emotions: {m._stored_emotions}"
        )
    finally:
        store.close()


def test_process_one_candidate_passes_user_name_to_compose_tone(tmp_path, monkeypatch):
    """_process_one_candidate must pass user_name to compose_tone, not hardcode 'Hana'."""
    import json
    from dataclasses import asdict

    from brain.initiate.review import _process_one_candidate
    from brain.initiate.schemas import EmotionalSnapshot, InitiateCandidate, SemanticContext

    captured_kwargs: list[dict] = []

    def fake_compose_tone(provider, *, subject, candidate, voice_template, user_name="my user", companion_name="Nell", persona_dir=None):
        captured_kwargs.append({"user_name": user_name})
        return "rendered"

    monkeypatch.setattr("brain.initiate.review.compose_tone", fake_compose_tone)
    monkeypatch.setattr("brain.initiate.review.compose_subject", lambda *a, **kw: "the subject")
    monkeypatch.setattr(
        "brain.initiate.review.compose_decision",
        lambda *a, **kw: MagicMock(decision="hold", reasoning="test"),
    )

    cand = InitiateCandidate(
        candidate_id="ic_test",
        ts="2026-05-28T00:00:00+00:00",
        kind="message",
        source="dream",
        source_id="dr_001",
        emotional_snapshot=EmotionalSnapshot(
            vector={"longing": 5},
            rolling_baseline_mean=4.0,
            rolling_baseline_stdev=1.0,
            current_resonance=6.0,
            delta_sigma=2.0,
        ),
        semantic_context=SemanticContext(linked_memory_ids=[], topic_tags=[]),
    )
    # Write the candidate to the queue so remove_candidate doesn't error.
    queue_path = tmp_path / "initiate_queue.jsonl"
    queue_path.write_text(json.dumps(asdict(cand)) + "\n")

    _process_one_candidate(
        tmp_path,
        cand,
        provider=MagicMock(),
        voice_template="warm",
        now=datetime(2026, 5, 28, 0, 0, tzinfo=UTC),
        user_name="Henryk",
        companion_name="Nell",
    )

    assert captured_kwargs, "compose_tone was not called"
    assert captured_kwargs[0]["user_name"] == "Henryk"


def test_process_one_candidate_passes_companion_name_to_compose_subject(tmp_path, monkeypatch):
    """_process_one_candidate must pass companion_name to compose_subject."""
    import json
    from dataclasses import asdict

    from brain.initiate.review import _process_one_candidate
    from brain.initiate.schemas import EmotionalSnapshot, InitiateCandidate, SemanticContext

    captured: list[dict] = []

    def fake_compose_subject(provider, candidate, semantic_memory_excerpts, companion_name="Nell"):
        captured.append({"companion_name": companion_name})
        return "the subject"

    monkeypatch.setattr("brain.initiate.review.compose_subject", fake_compose_subject)
    monkeypatch.setattr(
        "brain.initiate.review.compose_tone",
        lambda *a, **kw: "rendered",
    )
    monkeypatch.setattr(
        "brain.initiate.review.compose_decision",
        lambda *a, **kw: MagicMock(decision="hold", reasoning="test"),
    )

    cand = InitiateCandidate(
        candidate_id="ic_test2",
        ts="2026-05-29T00:00:00+00:00",
        kind="message",
        source="dream",
        source_id="dr_002",
        emotional_snapshot=EmotionalSnapshot(
            vector={"longing": 5},
            rolling_baseline_mean=4.0,
            rolling_baseline_stdev=1.0,
            current_resonance=6.0,
            delta_sigma=2.0,
        ),
        semantic_context=SemanticContext(linked_memory_ids=[], topic_tags=[]),
    )
    queue_path = tmp_path / "initiate_queue.jsonl"
    queue_path.write_text(json.dumps(asdict(cand)) + "\n")

    _process_one_candidate(
        tmp_path,
        cand,
        provider=MagicMock(),
        voice_template="warm",
        now=datetime(2026, 5, 29, 0, 0, tzinfo=UTC),
        user_name="Henryk",
        companion_name="Mira",
    )

    assert captured, "compose_subject was not called"
    assert captured[0]["companion_name"] == "Mira"


def test_run_initiate_review_tick_threads_companion_name_to_process_one(tmp_path, monkeypatch):
    """run_initiate_review_tick must pass persona_dir.name as companion_name."""
    from brain.initiate.review import run_initiate_review_tick

    captured: list[dict] = []

    def fake_process(persona_dir, candidate, *, provider, voice_template, now,
                     user_name="my user", companion_name="Nell", user_presence=None):
        captured.append({"companion_name": companion_name})

    monkeypatch.setattr("brain.initiate.review._process_one_candidate", fake_process)
    monkeypatch.setattr("brain.initiate.review.reflection_run", _promote_all_reflection_run)

    persona = tmp_path / "Mira"
    persona.mkdir()
    emit_initiate_candidate(
        persona,
        kind="message",
        source="dream",
        source_id="dr_001",
        emotional_snapshot=_snap(),
        semantic_context=_ctx(),
    )

    run_initiate_review_tick(persona, provider=MagicMock(), voice_template="x")

    assert captured, "_process_one_candidate was not called"
    assert captured[0]["companion_name"] == "Mira"


def test_run_initiate_review_tick_reads_voice_md_not_nell_voice_md(tmp_path, monkeypatch):
    """run_initiate_review_tick must load voice.md (canonical), not nell-voice.md."""
    from brain.initiate.review import run_initiate_review_tick

    (tmp_path / "voice.md").write_text("canonical voice", encoding="utf-8")

    templates_seen: list[str] = []

    def fake_process(persona_dir, candidate, *, provider, voice_template, now,
                     user_name="my user", companion_name="Nell", user_presence=None):
        templates_seen.append(voice_template)

    monkeypatch.setattr("brain.initiate.review._process_one_candidate", fake_process)
    monkeypatch.setattr("brain.initiate.review.reflection_run", _promote_all_reflection_run)

    emit_initiate_candidate(
        tmp_path, kind="message", source="dream", source_id="dr_v",
        emotional_snapshot=_snap(), semantic_context=_ctx(),
    )

    run_initiate_review_tick(tmp_path, provider=MagicMock(), voice_template="")

    assert templates_seen, "_process_one_candidate was not called"
    assert templates_seen[0] == "canonical voice", (
        f"Expected 'canonical voice' from voice.md, got {templates_seen[0]!r}"
    )


def test_process_one_candidate_keeps_an_unparseable_decision_in_the_persona_log(tmp_path):
    """#364 through the review path: compose's parse failure lands in this persona's log."""
    import json
    from dataclasses import asdict

    from brain.health.parse_failures import PARSE_FAILURE_LOG
    from brain.initiate.review import _process_one_candidate
    from brain.initiate.schemas import InitiateCandidate, SemanticContext

    cand = InitiateCandidate(
        candidate_id="ic_voice",
        ts="2026-05-28T00:00:00+00:00",
        kind="voice_edit_proposal",
        source="voice_reflection",
        source_id="vr_001",
        emotional_snapshot=None,
        semantic_context=SemanticContext(linked_memory_ids=[], topic_tags=[]),
        proposal={"old_text": "a", "new_text": "b", "rationale": "r", "evidence": []},
    )
    (tmp_path / "initiate_queue.jsonl").write_text(json.dumps(asdict(cand)) + "\n")

    _process_one_candidate(
        tmp_path, cand, provider=MagicMock(complete=MagicMock(return_value="not a decision")),
        voice_template="warm", now=datetime(2026, 5, 28, 0, 0, tzinfo=UTC),
        companion_name="Nell",
    )

    rows = [json.loads(line) for line in (tmp_path / PARSE_FAILURE_LOG).read_text(encoding="utf-8").splitlines()]
    assert [(r["site"], r["raw"]) for r in rows] == [("initiate_voice_edit", "not a decision")]


# ---- emotion rework B1 PR 3: the reach-out nudge is on the 0-10 scale once the engine is live ----


def _delivered_emotions(
    tmp_path: Path, monkeypatch, *, live: bool, ruin: bool = False, progress: int = 0
) -> dict[str, float]:
    """`live` switches the persona over; `ruin` then leaves its state unreadable; `progress` is the x10 fix's note (B1 PR 7)."""
    from brain.memory.store import Memory, MemoryStore
    from tests.unit.brain.emotion._engine_support import make_live, ruin_the_state

    seed_store = MemoryStore(tmp_path / "memories.db")
    try:
        seed_store.set_x10_progress(progress)
        if live:  # a live persona with no state file applies nothing, so seed a memory first, then record the switch-over
            seed_store.create(Memory.create_new(content="seed", memory_type="conversation", domain="us", emotions={"joy": 5.0}))
    finally:
        seed_store.close()
    if live:
        make_live(tmp_path, datetime.now(UTC))
    if ruin:
        ruin_the_state(tmp_path)
    monkeypatch.setattr("brain.initiate.review.reflection_run", _promote_all_reflection_run)
    emit_initiate_candidate(
        tmp_path, kind="message", source="dream", source_id="dream_b1_pr3", emotional_snapshot=_snap(), semantic_context=_ctx()
    )
    run_initiate_review_tick(
        tmp_path,
        provider=_fake_provider("send_quiet"),
        voice_template="be warm",
        cap_per_tick=3,
        now=datetime(2026, 5, 16, 14, 0, tzinfo=_LOCAL),
    )
    store = MemoryStore(tmp_path / "memories.db")
    try:
        delivered = [m for m in store.list_active(limit=20) if "delivered" in (m.tags or [])]
    finally:
        store.close()
    assert len(delivered) == 1
    return delivered[0]._stored_emotions


def test_delivered_reach_out_stores_the_nudge_ten_times_when_live(tmp_path: Path, monkeypatch) -> None:
    assert _delivered_emotions(tmp_path, monkeypatch, live=True) == pytest.approx({"tenderness": 1.5, "vulnerability": 1.0})


@pytest.mark.no_base_failure(reason="pins today's small reach-out nudge with the switch off (B1 PR 3); main stores it too")
def test_delivered_reach_out_keeps_todays_nudge_when_off(tmp_path: Path, monkeypatch) -> None:
    assert _delivered_emotions(tmp_path, monkeypatch, live=False) == pytest.approx({"tenderness": 0.15, "vulnerability": 0.10})


# ---- B1 PR 7: the scale follows the switch-over, then the x10 fix's progress (cut 1, a row written to memories.db) ----


def test_delivered_reach_out_is_on_the_engine_scale_when_switched_over_but_state_unreadable(tmp_path: Path, monkeypatch) -> None:
    emotions = _delivered_emotions(tmp_path, monkeypatch, live=True, ruin=True, progress=1)
    assert emotions == pytest.approx({"tenderness": 1.5, "vulnerability": 1.0})


@pytest.mark.no_base_failure(reason="B1 PR 7 pins the accepted edge (#633): switched, state unreadable, progress 0 stays small")
def test_delivered_reach_out_keeps_todays_scale_when_switched_state_unreadable_and_progress_zero(
    tmp_path: Path, monkeypatch
) -> None:
    emotions = _delivered_emotions(tmp_path, monkeypatch, live=True, ruin=True, progress=0)
    assert emotions == pytest.approx({"tenderness": 0.15, "vulnerability": 0.10})
