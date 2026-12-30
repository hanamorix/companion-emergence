"""Tests for brain.initiate.schemas — candidate + audit dataclasses."""

from __future__ import annotations

import re
from datetime import UTC, datetime

import pytest

from brain.initiate.schemas import (
    AuditRow,
    EmotionalSnapshot,
    InitiateCandidate,
    SemanticContext,
)


def test_emotional_snapshot_round_trips_to_dict():
    snap = EmotionalSnapshot(
        vector={"joy": 4, "longing": 7},
        rolling_baseline_mean=5.1,
        rolling_baseline_stdev=1.3,
        current_resonance=7.4,
        delta_sigma=1.77,
    )
    d = snap.to_dict()
    assert d["vector"] == {"joy": 4, "longing": 7}
    assert d["delta_sigma"] == 1.77
    assert EmotionalSnapshot.from_dict(d) == snap


def test_initiate_candidate_round_trips_to_jsonl():
    ts = "2026-05-11T14:32:04.123456+00:00"
    cand = InitiateCandidate(
        candidate_id="ic_2026-05-11T14-32-04_a3f1",
        ts=ts,
        kind="message",
        source="dream",
        source_id="dream_abc123",
        emotional_snapshot=EmotionalSnapshot(
            vector={"longing": 7},
            rolling_baseline_mean=5.0,
            rolling_baseline_stdev=1.0,
            current_resonance=7.4,
            delta_sigma=2.4,
        ),
        semantic_context=SemanticContext(
            linked_memory_ids=["m_xyz"],
            topic_tags=["dream", "workshop"],
        ),
        claimed_at=None,
    )
    line = cand.to_jsonl()
    reconstructed = InitiateCandidate.from_jsonl(line)
    assert reconstructed == cand


def test_audit_row_state_transitions_append():
    row = AuditRow(
        audit_id="ia_xyz",
        candidate_id="ic_abc",
        ts="2026-05-11T14:47:09+00:00",
        kind="message",
        subject="the dream",
        tone_rendered="the dream from this morning landed somewhere",
        decision="send_quiet",
        decision_reasoning="resonance is real but hour is late",
        gate_check={"allowed": True, "reason": None},
        delivery=None,
    )
    row.record_transition("delivered", "2026-05-11T14:47:09.5+00:00")
    row.record_transition("read", "2026-05-11T18:34:21+00:00")
    assert row.delivery is not None
    assert row.delivery["current_state"] == "read"
    assert len(row.delivery["state_transitions"]) == 2
    assert row.delivery["state_transitions"][0]["to"] == "delivered"


def test_initiate_candidate_round_trips_with_none_snapshot():
    """v0.0.9: emotional_snapshot is Optional (voice-reflection emits with None)."""
    ts = "2026-05-11T14:32:04.123456+00:00"
    cand = InitiateCandidate(
        candidate_id="ic_2026-05-11T14-32-04_a3f1",
        ts=ts,
        kind="voice_edit_proposal",
        source="voice_reflection",
        source_id="vr_001",
        emotional_snapshot=None,
        semantic_context=SemanticContext(),
        proposal={"old_text": "a", "new_text": "b", "evidence": ["1", "2", "3"]},
    )
    line = cand.to_jsonl()
    # JSON should carry "emotional_snapshot": null (not omitted, not zeros).
    assert '"emotional_snapshot": null' in line
    reconstructed = InitiateCandidate.from_jsonl(line)
    assert reconstructed == cand
    assert reconstructed.emotional_snapshot is None


def test_initiate_candidate_id_generation():
    """candidate_id must be sortable and unique."""
    from brain.initiate.schemas import make_candidate_id

    a = make_candidate_id(datetime(2026, 5, 11, 14, 32, 4, tzinfo=UTC))
    b = make_candidate_id(datetime(2026, 5, 11, 14, 32, 5, tzinfo=UTC))
    assert a < b  # sortable
    assert a != b  # unique
    assert a.startswith("ic_")


def test_candidate_source_includes_new_sources():
    from brain.initiate.schemas import CandidateSource

    # CandidateSource is a Literal — validate by trying to assign each value.
    valid: CandidateSource
    valid = "reflex_firing"
    assert valid == "reflex_firing"
    valid = "research_completion"
    assert valid == "research_completion"


def test_decision_includes_new_d_values():
    from brain.initiate.schemas import Decision

    for v in [
        "promoted_by_d",
        "filtered_pre_compose_low_confidence",
        "filtered_d_budget",
        "promoted_by_d_malformed_fallback",
        "d_passthrough_retry",
        "promoted_by_d_after_3_failures",
    ]:
        d: Decision = v  # type: ignore[assignment]
        assert d == v


def test_semantic_context_source_meta_field():
    from brain.initiate.schemas import SemanticContext

    sc = SemanticContext(
        linked_memory_ids=["m1"],
        topic_tags=["x"],
        source_meta={"pattern_id": "p1", "confidence": 0.8},
    )
    rt = SemanticContext.from_dict(sc.to_dict())
    assert rt.source_meta == {"pattern_id": "p1", "confidence": 0.8}


def test_semantic_context_source_meta_optional_back_compat():
    from brain.initiate.schemas import SemanticContext

    sc = SemanticContext.from_dict({"linked_memory_ids": [], "topic_tags": []})
    assert sc.source_meta is None


def test_candidate_source_includes_recall_resonance():
    from brain.initiate.schemas import CandidateSource

    valid: CandidateSource = "recall_resonance"  # type: ignore[assignment]
    assert valid == "recall_resonance"


@pytest.mark.parametrize("make", ["make_candidate_id", "make_audit_id"])
def test_ids_from_the_same_second_have_eight_random_digits(make: str) -> None:
    """With four, two impulses of one second got the same id once in 65,536 times, and one was counted as the other (#1057)."""
    from brain.initiate import schemas

    made = getattr(schemas, make)(datetime(2026, 5, 11, 14, 32, 4, tzinfo=UTC))
    assert re.fullmatch(r"i[ac]_2026-05-11T14-32-04_[0-9a-f]{8}", made)
