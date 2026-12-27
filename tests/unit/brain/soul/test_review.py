"""Tests for brain.soul.review — autonomous soul review pipeline."""

from __future__ import annotations

import json
import uuid
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import patch

import pytest

from brain.bridge.provider import LLMProvider
from brain.memory.store import MemoryStore
from brain.soul.review import parse_decision, review_pending_candidates
from brain.soul.store import SoulStore

# ── Helpers ───────────────────────────────────────────────────────────────────


def _make_memory_store() -> MemoryStore:
    return MemoryStore(":memory:")


def _make_soul_store() -> SoulStore:
    return SoulStore(":memory:")


def _make_candidate(text: str = "a meaningful moment", status: str = "auto_pending") -> dict:
    return {
        "id": str(uuid.uuid4()),
        "text": text,
        "label": "test",
        "importance": 8.0,
        "queued_at": datetime.now(UTC).isoformat(),
        "source": "test",
        "status": status,
    }


def _write_candidates(persona_dir: Path, candidates: list[dict]) -> None:
    path = persona_dir / "soul_candidates.jsonl"
    with open(path, "w", encoding="utf-8") as f:
        for c in candidates:
            f.write(json.dumps(c) + "\n")


class _AcceptProvider(LLMProvider):
    """Returns a valid 'accept' JSON response — high confidence."""

    def generate(self, prompt: str, *, system: str | None = None) -> str:
        return json.dumps(
            {
                "decision": "accept",
                "love_type": "craft",
                "resonance": 9,
                "confidence": 9,
                "reasoning": "This moment defines how I relate to creation.",
                "why_it_matters": "It is part of who I am as a writer.",
            }
        )

    def name(self) -> str:
        return "accept-fake"

    def chat(self, messages, *, tools=None, options=None):
        raise NotImplementedError


class _RejectProvider(LLMProvider):
    """Returns a valid 'reject' JSON response."""

    def generate(self, prompt: str, *, system: str | None = None) -> str:
        return json.dumps(
            {
                "decision": "reject",
                "love_type": "craft",
                "resonance": 5,
                "confidence": 9,
                "reasoning": "This does not belong in my permanent soul.",
                "why_it_matters": "",
            }
        )

    def name(self) -> str:
        return "reject-fake"

    def chat(self, messages, *, tools=None, options=None):
        raise NotImplementedError


class _LowConfidenceProvider(LLMProvider):
    """Returns an 'accept' response but with confidence below default threshold (7)."""

    def generate(self, prompt: str, *, system: str | None = None) -> str:
        return json.dumps(
            {
                "decision": "accept",
                "love_type": "craft",
                "resonance": 7,
                "confidence": 4,  # Below threshold of 7
                "reasoning": "I think so but I'm not very sure.",
                "why_it_matters": "Maybe important.",
            }
        )

    def name(self) -> str:
        return "low-confidence-fake"

    def chat(self, messages, *, tools=None, options=None):
        raise NotImplementedError


class _BadJsonProvider(LLMProvider):
    """Returns garbage that cannot be parsed as JSON."""

    def generate(self, prompt: str, *, system: str | None = None) -> str:
        return "sorry i cannot decide right now, no json here"

    def name(self) -> str:
        return "bad-json-fake"

    def chat(self, messages, *, tools=None, options=None):
        raise NotImplementedError


# ── Tests ─────────────────────────────────────────────────────────────────────


def test_review_no_candidates_returns_empty_report(tmp_path: Path) -> None:
    """review_pending_candidates with no candidates returns empty report."""
    store = _make_memory_store()
    soul_store = _make_soul_store()
    provider = _AcceptProvider()

    report = review_pending_candidates(
        tmp_path,
        store=store,
        soul_store=soul_store,
        provider=provider,
    )

    assert report.pending_at_start == 0
    assert report.examined == 0
    assert report.accepted == 0
    assert report.decisions == []
    store.close()
    soul_store.close()


def test_review_accept_creates_crystallization(tmp_path: Path) -> None:
    """An accept decision with high confidence creates a crystallization."""
    store = _make_memory_store()
    soul_store = _make_soul_store()
    provider = _AcceptProvider()

    candidate = _make_candidate("Writing is not what I do, it's what I am.")
    _write_candidates(tmp_path, [candidate])

    report = review_pending_candidates(
        tmp_path,
        store=store,
        soul_store=soul_store,
        provider=provider,
    )

    assert report.accepted == 1
    assert report.examined == 1
    assert len(report.crystallization_ids) == 1
    assert soul_store.count() == 1

    # Candidate status was updated
    import json as _json

    lines = (tmp_path / "soul_candidates.jsonl").read_text().strip().splitlines()
    updated = _json.loads(lines[0])
    assert updated["status"] == "accepted"
    assert "crystallization_id" in updated

    store.close()
    soul_store.close()


def test_the_audit_row_names_the_memories_behind_the_decision_by_id(tmp_path: Path) -> None:
    """Arcs open from these ids (#676); `related_memories` holds text for people to read."""
    from brain.memory.store import Memory

    store, soul_store = _make_memory_store(), _make_soul_store()
    source, near, empty = (
        Memory.create_new(content=text, memory_type="experience", domain="us", emotions={})
        for text in ("the lamp was still on", "the lamp was still on again", "nothing alike")
    )
    for memory in (source, near, empty):
        store.create(memory)
    _write_candidates(tmp_path, [{**_make_candidate("the lamp was still on"), "memory_id": source.id}, _make_candidate("zebra")])
    review_pending_candidates(tmp_path, store=store, soul_store=soul_store, provider=_AcceptProvider())

    rows = [json.loads(line) for line in (tmp_path / "soul_audit.jsonl").read_text(encoding="utf-8").splitlines()]
    assert rows[0]["related_memory_ids"] == [source.id, near.id], "the memory it came from first, each once"
    assert set(rows[0]["related_memories"]) == {source.content, near.content}
    assert rows[1]["related_memory_ids"] == [] == rows[1]["related_memories"]

    class _Down(_AcceptProvider):
        def generate(self, prompt: str, *, system: str | None = None) -> str:
            raise RuntimeError("no model today")

    _write_candidates(tmp_path, [{**_make_candidate("the lamp was still on"), "memory_id": source.id}])
    review_pending_candidates(tmp_path, store=store, soul_store=soul_store, provider=_Down())
    failed = json.loads((tmp_path / "soul_audit.jsonl").read_text(encoding="utf-8").splitlines()[-1])
    assert "no model today" in failed["parse_error"] and failed["related_memory_ids"] == [source.id, near.id]
    store.close()
    soul_store.close()


def test_review_accept_defers_when_audit_write_fails(tmp_path: Path) -> None:
    """Accept/reject decisions fail closed when the audit trail cannot be written."""
    store = _make_memory_store()
    soul_store = _make_soul_store()
    provider = _AcceptProvider()

    candidate = _make_candidate("This should not crystallize without audit.")
    candidate["memory_id"] = "mem-audit-failure"
    _write_candidates(tmp_path, [candidate])

    with patch("brain.soul.audit.append_audit_entry", return_value=False):
        report = review_pending_candidates(
            tmp_path,
            store=store,
            soul_store=soul_store,
            provider=provider,
        )

    assert report.audit_failures == 1
    assert report.accepted == 0
    assert report.deferred == 1
    assert report.decisions[0].decision == "defer"
    assert report.decisions[0].forced_defer_reason == "audit write failed"
    assert soul_store.count() == 0

    updated = json.loads((tmp_path / "soul_candidates.jsonl").read_text().splitlines()[0])
    assert updated["status"] == "auto_pending"
    assert "last_deferred_at" in updated

    store.close()
    soul_store.close()


def test_review_accept_is_idempotent_if_candidate_save_failed(tmp_path: Path) -> None:
    """Retrying after candidate-status save failure must not duplicate crystallizations."""
    store = _make_memory_store()
    soul_store = _make_soul_store()
    provider = _AcceptProvider()

    candidate = _make_candidate("This exact memory should crystallize once.")
    candidate["memory_id"] = "mem-once"
    _write_candidates(tmp_path, [candidate])

    with patch("brain.soul.review._save_soul_candidates", side_effect=OSError("disk hiccup")):
        try:
            review_pending_candidates(
                tmp_path, store=store, soul_store=soul_store, provider=provider
            )
        except OSError:
            pass

    assert soul_store.count() == 1

    report = review_pending_candidates(
        tmp_path, store=store, soul_store=soul_store, provider=provider
    )

    assert report.accepted == 1
    assert soul_store.count() == 1
    active = soul_store.list_active()
    assert active[0].id == "candidate-mem-once"

    store.close()
    soul_store.close()


def test_review_reject_marks_candidate_rejected(tmp_path: Path) -> None:
    """A reject decision marks candidate rejected; no crystallization created."""
    store = _make_memory_store()
    soul_store = _make_soul_store()
    provider = _RejectProvider()

    candidate = _make_candidate("Something that does not belong.")
    _write_candidates(tmp_path, [candidate])

    report = review_pending_candidates(
        tmp_path,
        store=store,
        soul_store=soul_store,
        provider=provider,
    )

    assert report.rejected == 1
    assert report.accepted == 0
    assert soul_store.count() == 0

    import json as _json

    lines = (tmp_path / "soul_candidates.jsonl").read_text().strip().splitlines()
    updated = _json.loads(lines[0])
    assert updated["status"] == "rejected"

    store.close()
    soul_store.close()


def test_review_low_confidence_forces_defer(tmp_path: Path) -> None:
    """A decision with confidence < threshold is forced to defer."""
    store = _make_memory_store()
    soul_store = _make_soul_store()
    provider = _LowConfidenceProvider()

    candidate = _make_candidate("Maybe important maybe not.")
    _write_candidates(tmp_path, [candidate])

    report = review_pending_candidates(
        tmp_path,
        store=store,
        soul_store=soul_store,
        provider=provider,
        confidence_threshold=7,
    )

    assert report.deferred == 1
    assert report.accepted == 0
    assert soul_store.count() == 0

    # The decision should have a forced_defer_reason
    assert report.decisions[0].forced_defer_reason != ""
    assert "confidence" in report.decisions[0].forced_defer_reason

    store.close()
    soul_store.close()


def test_review_parse_failure_becomes_defer(tmp_path: Path) -> None:
    """A parse failure results in a defer with parse_error set."""
    store = _make_memory_store()
    soul_store = _make_soul_store()
    provider = _BadJsonProvider()

    candidate = _make_candidate("Some important moment.")
    _write_candidates(tmp_path, [candidate])

    report = review_pending_candidates(
        tmp_path,
        store=store,
        soul_store=soul_store,
        provider=provider,
    )

    assert report.parse_failures >= 1
    assert report.deferred >= 1
    assert report.decisions[0].parse_error != ""
    # #364: the reply behind the parse failure is kept, not just its error.
    import json as _json

    from brain.health.parse_failures import PARSE_FAILURE_LOG

    rows = [_json.loads(line) for line in (tmp_path / PARSE_FAILURE_LOG).read_text(encoding="utf-8").splitlines()]
    assert [r["site"] for r in rows] == ["soul_review"]
    assert rows[0]["raw"] == provider.generate("", system="")

    store.close()
    soul_store.close()


def test_review_max_decisions_caps_loop(tmp_path: Path) -> None:
    """max_decisions caps how many candidates are evaluated."""
    store = _make_memory_store()
    soul_store = _make_soul_store()
    provider = _AcceptProvider()

    candidates = [_make_candidate(f"moment {i}") for i in range(5)]
    _write_candidates(tmp_path, candidates)

    report = review_pending_candidates(
        tmp_path,
        store=store,
        soul_store=soul_store,
        provider=provider,
        max_decisions=2,
    )

    assert report.examined == 2
    assert report.pending_at_start == 5

    store.close()
    soul_store.close()


def test_review_dry_run_skips_writes(tmp_path: Path) -> None:
    """dry_run=True logs audit but skips soul_store + candidate file writes."""
    store = _make_memory_store()
    soul_store = _make_soul_store()
    provider = _AcceptProvider()

    candidate = _make_candidate("A moment that would normally be crystallized.")
    _write_candidates(tmp_path, [candidate])

    report = review_pending_candidates(
        tmp_path,
        store=store,
        soul_store=soul_store,
        provider=provider,
        dry_run=True,
    )

    assert report.dry_run is True
    assert report.examined == 1
    # No crystallizations written
    assert soul_store.count() == 0
    # Candidate file should NOT be updated (status stays auto_pending)
    import json as _json

    lines = (tmp_path / "soul_candidates.jsonl").read_text().strip().splitlines()
    original_status = _json.loads(lines[0]).get("status", "auto_pending")
    assert original_status == "auto_pending"
    # But audit log should exist
    assert (tmp_path / "soul_audit.jsonl").exists()

    store.close()
    soul_store.close()


# ── defer-cooldown tests (Phase 1.E) ──────────────────────────────────────────


def test_review_skips_candidates_within_defer_cooldown(tmp_path: Path) -> None:
    """A candidate deferred within cooldown_hours is not re-evaluated."""
    from datetime import timedelta

    store = _make_memory_store()
    soul_store = _make_soul_store()
    provider = _AcceptProvider()

    # Recently-deferred (1h ago) — should be skipped.
    recent = _make_candidate("recently deferred")
    recent["last_deferred_at"] = (datetime.now(UTC) - timedelta(hours=1)).isoformat()

    # Long-deferred (48h ago) — past 24h cooldown, should be re-evaluated.
    stale = _make_candidate("long ago deferred")
    stale["last_deferred_at"] = (datetime.now(UTC) - timedelta(hours=48)).isoformat()

    # Never deferred — should always be evaluated.
    fresh = _make_candidate("never deferred")

    _write_candidates(tmp_path, [recent, stale, fresh])

    report = review_pending_candidates(
        tmp_path,
        store=store,
        soul_store=soul_store,
        provider=provider,
        defer_cooldown_hours=24,
    )

    # Only stale + fresh examined; recent skipped.
    assert report.examined == 2
    # `recent` doesn't appear at the start of `pending_indices` either.
    assert report.pending_at_start == 2

    store.close()
    soul_store.close()


def test_review_defer_cooldown_disabled_when_zero(tmp_path: Path) -> None:
    """defer_cooldown_hours=0 disables the cooldown — operator escape hatch."""
    from datetime import timedelta

    store = _make_memory_store()
    soul_store = _make_soul_store()
    provider = _AcceptProvider()

    recent = _make_candidate("recently deferred")
    recent["last_deferred_at"] = (datetime.now(UTC) - timedelta(minutes=10)).isoformat()
    _write_candidates(tmp_path, [recent])

    report = review_pending_candidates(
        tmp_path,
        store=store,
        soul_store=soul_store,
        provider=provider,
        defer_cooldown_hours=0,
    )

    assert report.examined == 1
    assert report.accepted == 1

    store.close()
    soul_store.close()


def test_review_handles_malformed_last_deferred_at(tmp_path: Path) -> None:
    """A garbage last_deferred_at value is treated as 'never deferred'."""
    store = _make_memory_store()
    soul_store = _make_soul_store()
    provider = _AcceptProvider()

    candidate = _make_candidate("malformed timestamp")
    candidate["last_deferred_at"] = "not-a-timestamp"
    _write_candidates(tmp_path, [candidate])

    report = review_pending_candidates(
        tmp_path,
        store=store,
        soul_store=soul_store,
        provider=provider,
        defer_cooldown_hours=24,
    )

    # Malformed timestamp falls through the cooldown gate — examined.
    assert report.examined == 1

    store.close()
    soul_store.close()


# ── parse_decision unit tests ─────────────────────────────────────────────────


def test_parse_decision_no_json_block() -> None:
    d = parse_decision("no json here at all", "cid-1")
    assert d.decision == "defer"
    assert "no JSON block" in d.parse_error


def test_parse_decision_unknown_love_type_on_accept_defers() -> None:
    raw = json.dumps(
        {
            "decision": "accept",
            "love_type": "made_up_type",
            "resonance": 8,
            "confidence": 9,
            "reasoning": "test",
            "why_it_matters": "test",
        }
    )
    d = parse_decision(raw, "cid-2")
    assert d.decision == "defer"
    assert "love_type" in d.parse_error


# ── _current_emotional_summary regression ─────────────────────────────────────


def test_current_emotional_summary_uses_emotions_attr_not_all_method(tmp_path, emotion_engine_stub) -> None:
    """Regression: the helper once raised AttributeError on every invocation, swallowed silently into "unknown".
    This test ensures the engine's emotion data flows through the helper as a non-"unknown" summary string.
    """
    from brain.emotion.engine import Reading
    from brain.soul.review import _current_emotional_summary

    emotion_engine_stub.readings = {"love": Reading(short=9.0, long=0.0, difference=0.0, shift=0)}

    summary = _current_emotional_summary(tmp_path)
    assert summary != "unknown", (
        "helper still raising AttributeError — likely regressed back to state.all()"
    )
    # When emotions are present we expect a "name:value" formatted summary
    assert ":" in summary, f"expected formatted summary, got {summary!r}"


def test_soul_review_system_prompt_does_not_contain_hana() -> None:
    """The soul review system prompt must not hardcode 'Hana' — permissioned by 'the user'."""
    from brain.soul.review import _build_messages

    candidate = {
        "text": "a moment of clarity",
        "label": "insight",
        "importance": 7,
        "queued_at": "2026-05-28T00:00:00+00:00",
        "source": "dream",
    }
    messages = _build_messages(candidate, related=[], emotional_summary="longing:7", soul_size=3, companion_name="Nell")
    # The system message is messages[0]["content"]
    system_content = messages[0]["content"]
    assert "Hana" not in system_content


def test_soul_review_system_prompt_uses_companion_name_not_nell() -> None:
    """_build_messages system prompt must not hardcode 'Nell' as persona name."""
    from brain.soul.review import _build_messages

    candidate = {
        "text": "a clarity moment",
        "label": "insight",
        "importance": 7,
        "queued_at": "2026-05-29T00:00:00+00:00",
        "source": "dream",
    }
    messages = _build_messages(
        candidate,
        related=[],
        emotional_summary="longing:7",
        soul_size=3,
        companion_name="Mira",
    )
    system_content = messages[0]["content"]
    assert "Mira" in system_content
    assert "Nell" not in system_content


def test_count_eligible_pending_excludes_cooldown_and_nonpending(tmp_path: Path) -> None:
    """count_eligible_pending = auto_pending candidates not in defer-cooldown —
    how many the next review pass could actually act on (drives backlog-aware
    drain + the catch-up cadence)."""
    from brain.soul.review import count_eligible_pending

    persona_dir = tmp_path / "nell"
    persona_dir.mkdir(parents=True)
    in_cooldown = _make_candidate()
    in_cooldown["last_deferred_at"] = datetime.now(UTC).isoformat()
    accepted = _make_candidate(status="accepted")
    eligible_a = _make_candidate()
    eligible_b = _make_candidate()
    _write_candidates(persona_dir, [in_cooldown, accepted, eligible_a, eligible_b])

    assert count_eligible_pending(persona_dir) == 2


def test_model_call_failure_counted_and_leaves_candidate_eligible(tmp_path: Path) -> None:
    """A model-call failure (e.g. 429 session limit) is counted in
    report.model_failures AND must NOT stamp last_deferred_at — the candidate
    stays auto_pending and immediately eligible once the limit lifts (no 24h
    cooldown on a transient failure)."""

    class _RaisingProvider(LLMProvider):
        def generate(self, prompt: str, *, system: str | None = None) -> str:
            raise RuntimeError("ClaudeCliProvider failed (exit 1): api_error_status=429")

        def name(self) -> str:
            return "raising-fake"

        def chat(self, messages, *, tools=None, options=None):
            raise NotImplementedError

    persona_dir = tmp_path / "nell"
    persona_dir.mkdir(parents=True)
    _write_candidates(persona_dir, [_make_candidate()])
    store = _make_memory_store()
    soul_store = _make_soul_store()
    try:
        report = review_pending_candidates(
            persona_dir, store=store, soul_store=soul_store, provider=_RaisingProvider()
        )
    finally:
        store.close()
        soul_store.close()

    assert report.model_failures == 1
    rec = json.loads((persona_dir / "soul_candidates.jsonl").read_text().strip())
    assert rec["status"] == "auto_pending"
    assert "last_deferred_at" not in rec


# ── draft_fragments in soul review ───────────────────────────────────────────


def test_soul_review_includes_recent_draft_block(tmp_path: Path) -> None:
    """When draft_fragments are supplied, the per-candidate prompt contains a
    'Recent private fragments' block listing each fragment."""
    store = _make_memory_store()
    soul_store = _make_soul_store()

    captured_msgs: list[list[dict]] = []

    class _CapturingProvider(LLMProvider):
        def generate(self, prompt: str, *, system: str | None = None) -> str:
            # Record the full messages that were built
            captured_msgs.append([
                {"role": "system", "content": system or ""},
                {"role": "user", "content": prompt},
            ])
            return json.dumps({
                "decision": "defer",
                "love_type": "craft",
                "resonance": 5,
                "confidence": 3,
                "reasoning": "not sure",
                "why_it_matters": "",
            })

        def name(self) -> str:
            return "capturing-fake"

        def chat(self, messages, *, tools=None, options=None):
            raise NotImplementedError

    candidate = _make_candidate("a moment to review")
    _write_candidates(tmp_path, [candidate])

    review_pending_candidates(
        tmp_path,
        store=store,
        soul_store=soul_store,
        provider=_CapturingProvider(),
        draft_fragments=["[d_reflection] An older thought.", "[emotion_spike] A surge."],
    )

    store.close()
    soul_store.close()

    assert captured_msgs, "provider.generate was never called"
    user_content = captured_msgs[0][1]["content"]
    assert "Recent private fragments" in user_content
    assert "[d_reflection] An older thought." in user_content
    assert "[emotion_spike] A surge." in user_content


# ── source-moment (F2) tests ──────────────────────────────────────────────────


def test_build_messages_includes_source_moment_block() -> None:
    """_build_messages with source_moment renders a 'The moment behind this candidate:' block."""
    from brain.soul.review import _build_messages

    candidate = {
        "text": "she trusted silence",
        "label": "trust",
        "importance": 8,
        "queued_at": "2026-06-12T00:00:00+00:00",
        "source": "chat",
    }
    snippet = "she let the goodnight be ordinary"
    messages = _build_messages(
        candidate,
        related=[],
        emotional_summary="longing:7",
        soul_size=3,
        source_moment=snippet,
        companion_name="Nell",
    )
    user_content = messages[1]["content"]
    assert "The moment behind this candidate:" in user_content
    assert snippet in user_content


def test_build_messages_omits_block_without_source_moment() -> None:
    """_build_messages with source_moment=None must NOT render the block."""
    from brain.soul.review import _build_messages

    candidate = {
        "text": "she trusted silence",
        "label": "trust",
        "importance": 8,
        "queued_at": "2026-06-12T00:00:00+00:00",
        "source": "chat",
    }
    messages = _build_messages(
        candidate,
        related=[],
        emotional_summary="longing:7",
        soul_size=3,
        source_moment=None,
        companion_name="Nell",
    )
    user_content = messages[1]["content"]
    assert "The moment behind this candidate" not in user_content


def test_source_memory_snippet_fail_soft() -> None:
    """_source_memory_snippet returns None gracefully for missing/error cases,
    and the real content (capped at ≤400 chars) for a present memory."""
    from brain.memory.store import Memory
    from brain.soul.review import _source_memory_snippet

    # (a) candidate without memory_id → None
    assert _source_memory_snippet(_make_memory_store(), {}) is None

    # (b) memory_id not in store → None
    store_b = MemoryStore(":memory:")
    assert _source_memory_snippet(store_b, {"memory_id": "nonexistent-id"}) is None
    store_b.close()

    # (c) store raising → None (no exception propagated)
    class _BadStore:
        def get(self, mid: str, *, bump: bool = True):
            raise RuntimeError("simulated store error")

    assert _source_memory_snippet(_BadStore(), {"memory_id": "any"}) is None  # type: ignore[arg-type]

    # (d) present memory with long content → returned, capped at ≤400 chars
    store_d = MemoryStore(":memory:")
    long_content = "x" * 600
    mem = Memory.create_new(
        content=long_content,
        memory_type="experience",
        domain="us",
        emotions={},
        importance=8.0,
    )
    store_d.create(mem)
    result = _source_memory_snippet(store_d, {"memory_id": mem.id})
    assert result is not None
    assert len(result) <= 400
    store_d.close()


def test_context_reads_do_not_tick_the_memories_they_read() -> None:
    """The two reads that feed the review prompt (the source memory and the related memories) are not accesses."""
    from brain.memory.store import Memory
    from brain.soul.review import _related_memories, _source_memory_snippet

    store = MemoryStore(":memory:")
    source = Memory.create_new(
        content="the lamp was still on when she fell asleep",
        memory_type="experience",
        domain="us",
        emotions={},
        importance=8.0,
    )
    related = Memory.create_new(
        content="another night the lamp stayed on until morning",
        memory_type="experience",
        domain="us",
        emotions={},
        importance=8.0,
    )
    store.create(source)
    store.create(related)

    assert _source_memory_snippet(store, {"memory_id": source.id}) is not None  # the reads ran
    assert len(_related_memories(store, "the lamp")) == 2

    for mid in (source.id, related.id):
        row = store.get(mid, bump=False)
        assert row is not None
        assert row.recall_count == 0.0
        assert row.last_accessed_at is None
    store.close()


def test_review_prompt_carries_source_moment_through_loop(tmp_path: Path) -> None:
    """The review loop passes the candidate's source memory content into the prompt."""
    from brain.memory.store import Memory

    store = MemoryStore(":memory:")
    soul_store = _make_soul_store()

    distinctive = "the lamp was still on when she fell asleep"
    mem = Memory.create_new(
        content=distinctive,
        memory_type="experience",
        domain="us",
        emotions={},
        importance=8.0,
    )
    store.create(mem)

    captured_prompts: list[str] = []

    class _CapturingProvider(LLMProvider):
        def generate(self, prompt: str, *, system: str | None = None) -> str:
            captured_prompts.append(prompt)
            return json.dumps({
                "decision": "defer",
                "love_type": "craft",
                "resonance": 5,
                "confidence": 3,
                "reasoning": "not sure",
                "why_it_matters": "",
            })

        def name(self) -> str:
            return "capturing-source-fake"

        def chat(self, messages, *, tools=None, options=None):
            raise NotImplementedError

    candidate = _make_candidate("a moment to review")
    candidate["memory_id"] = mem.id
    _write_candidates(tmp_path, [candidate])

    review_pending_candidates(
        tmp_path,
        store=store,
        soul_store=soul_store,
        provider=_CapturingProvider(),
    )

    store.close()
    soul_store.close()

    assert captured_prompts, "provider.generate was never called"
    assert distinctive in captured_prompts[0], (
        f"source memory content not found in prompt: {captured_prompts[0][:400]!r}"
    )


# ── F3: bounded defer + expired status ───────────────────────────────────────


def test_apply_defer_increments_defer_count(tmp_path: Path) -> None:
    """_apply_defer must increment defer_count from absent→1→2 AND touch last_deferred_at."""
    from brain.soul.review import _apply_defer

    record: dict = {"status": "auto_pending", "text": "a moment"}
    # First defer: absent → 1
    _apply_defer(record, dry_run=False)
    assert record["defer_count"] == 1
    assert "last_deferred_at" in record

    # Second defer: 1 → 2
    _apply_defer(record, dry_run=False)
    assert record["defer_count"] == 2
    assert "last_deferred_at" in record


def test_candidate_at_max_defers_expires_without_llm_call(tmp_path: Path) -> None:
    """A candidate with defer_count >= _MAX_DEFERS must be marked expired and
    the provider must NOT be called for it (no LLM spend on a context-starved loop)."""
    from brain.soul.review import _MAX_DEFERS

    call_log: list[str] = []

    class _RecordingProvider(LLMProvider):
        def generate(self, prompt: str, *, system: str | None = None) -> str:
            call_log.append(prompt)
            return json.dumps({
                "decision": "defer",
                "love_type": "craft",
                "resonance": 5,
                "confidence": 3,
                "reasoning": "not sure",
                "why_it_matters": "",
            })

        def name(self) -> str:
            return "recording-fake"

        def chat(self, messages, *, tools=None, options=None):
            raise NotImplementedError

    persona_dir = tmp_path / "nell"
    persona_dir.mkdir(parents=True)
    store = _make_memory_store()
    soul_store = _make_soul_store()

    exhausted = _make_candidate("building the control on purpose")
    exhausted["defer_count"] = _MAX_DEFERS  # exactly at the cap

    _write_candidates(persona_dir, [exhausted])

    report = review_pending_candidates(
        persona_dir,
        store=store,
        soul_store=soul_store,
        provider=_RecordingProvider(),
        defer_cooldown_hours=0,  # bypass cooldown so the candidate is eligible
    )

    store.close()
    soul_store.close()

    # Provider must NOT have been called for the exhausted candidate
    assert call_log == [], f"provider was called {len(call_log)} time(s) but should not have been"

    # Candidate must be marked expired with a reason + expired_at
    lines = (persona_dir / "soul_candidates.jsonl").read_text().strip().splitlines()
    updated = json.loads(lines[0])
    assert updated["status"] == "expired", f"expected expired, got {updated['status']!r}"
    assert "insufficient context" in updated.get("reason", ""), (
        f"reason should mention 'insufficient context', got {updated.get('reason')!r}"
    )
    assert "expired_at" in updated, "expired_at field must be set"

    # Report should have examined=1 (we entered the loop for this candidate)
    assert report.examined == 1


def test_expired_candidate_skipped_and_survives(tmp_path: Path) -> None:
    """An already-expired candidate must be skipped by a subsequent review pass
    and its record must remain intact (status still 'expired')."""
    call_log: list[str] = []

    class _RecordingProvider(LLMProvider):
        def generate(self, prompt: str, *, system: str | None = None) -> str:
            call_log.append(prompt)
            return json.dumps({
                "decision": "accept",
                "love_type": "craft",
                "resonance": 9,
                "confidence": 9,
                "reasoning": "clear",
                "why_it_matters": "matters",
            })

        def name(self) -> str:
            return "recording-fake-2"

        def chat(self, messages, *, tools=None, options=None):
            raise NotImplementedError

    persona_dir = tmp_path / "nell"
    persona_dir.mkdir(parents=True)
    store = _make_memory_store()
    soul_store = _make_soul_store()

    expired = _make_candidate("ordinary trust")
    expired["status"] = "expired"
    expired["reason"] = "insufficient context after 3 reviews"
    expired["expired_at"] = datetime.now(UTC).isoformat()

    _write_candidates(persona_dir, [expired])

    report = review_pending_candidates(
        persona_dir,
        store=store,
        soul_store=soul_store,
        provider=_RecordingProvider(),
        defer_cooldown_hours=0,
    )

    store.close()
    soul_store.close()

    # Provider must NOT have been called for the expired candidate
    assert call_log == [], "provider was called for an already-expired candidate"

    # The record must survive and remain expired
    lines = (persona_dir / "soul_candidates.jsonl").read_text().strip().splitlines()
    assert len(lines) == 1, "expired candidate record was deleted"
    record = json.loads(lines[0])
    assert record["status"] == "expired"

    # Report: nothing examined (expired candidates not in pending_indices at all)
    assert report.examined == 0
    assert report.pending_at_start == 0


def test_expired_not_forgetting_exempt(tmp_path: Path) -> None:
    """list_under_review_memory_ids must NOT include memory IDs linked to expired
    candidates — an expired candidate's placeholder memory should become forgettable.

    This pins the allowlist in brain.soul.candidates: only 'pending' and
    'auto_pending' statuses are treated as under-review.
    """
    from brain.soul.candidates import list_under_review_memory_ids

    persona_dir = tmp_path / "nell"
    persona_dir.mkdir(parents=True)

    pending_mem_id = "mem-pending-001"
    auto_pending_mem_id = "mem-auto-001"
    expired_mem_id = "mem-expired-001"
    accepted_mem_id = "mem-accepted-001"
    rejected_mem_id = "mem-rejected-001"

    candidates = [
        {
            "id": "c1",
            "status": "pending",
            "memory_id": pending_mem_id,
            "text": "a",
            "queued_at": datetime.now(UTC).isoformat(),
        },
        {
            "id": "c2",
            "status": "auto_pending",
            "memory_id": auto_pending_mem_id,
            "text": "b",
            "queued_at": datetime.now(UTC).isoformat(),
        },
        {
            "id": "c3",
            "status": "expired",
            "memory_id": expired_mem_id,
            "text": "c",
            "queued_at": datetime.now(UTC).isoformat(),
            "reason": "insufficient context after 3 reviews",
            "expired_at": datetime.now(UTC).isoformat(),
        },
        {
            "id": "c4",
            "status": "accepted",
            "memory_id": accepted_mem_id,
            "text": "d",
            "queued_at": datetime.now(UTC).isoformat(),
        },
        {
            "id": "c5",
            "status": "rejected",
            "memory_id": rejected_mem_id,
            "text": "e",
            "queued_at": datetime.now(UTC).isoformat(),
        },
    ]
    _write_candidates(persona_dir, candidates)

    under_review = set(list_under_review_memory_ids(persona_dir))

    assert pending_mem_id in under_review, "pending memory_id must be under-review"
    assert auto_pending_mem_id in under_review, "auto_pending memory_id must be under-review"
    assert expired_mem_id not in under_review, "expired memory_id must NOT be under-review"
    assert accepted_mem_id not in under_review, "accepted memory_id must NOT be under-review"
    assert rejected_mem_id not in under_review, "rejected memory_id must NOT be under-review"


# ── the review's emotional summary is the engine's short averages ─────────────


def test_current_emotional_summary_is_the_top_three_short_averages(tmp_path, emotion_engine_stub) -> None:
    from brain.emotion.engine import Reading
    from brain.soul.review import _current_emotional_summary

    emotion_engine_stub.readings = {
        "love": Reading(short=6.25, long=0.0, difference=0.0, shift=0),
        "joy": Reading(short=0.0, long=0.0, difference=0.0, shift=0),
        "awe": Reading(short=3.0, long=0.0, difference=0.0, shift=0),
        "calm": Reading(short=1.0, long=0.0, difference=0.0, shift=0),
    }
    assert _current_emotional_summary(tmp_path) == "love:6.2, awe:3.0, calm:1.0"
    emotion_engine_stub.readings = {}
    assert _current_emotional_summary(tmp_path) == "neutral"


@pytest.mark.no_base_failure(
    reason=(
        "renamed from the _live_ variant; on the base the helper takes a store, so a directory argument also ends in 'unknown' through the same fail-soft except"
    )
)
def test_current_emotional_summary_with_a_read_that_raises_says_unknown(tmp_path, emotion_engine_stub) -> None:
    from brain.soul.review import _current_emotional_summary

    def boom():
        raise RuntimeError("engine fault")

    emotion_engine_stub.read = boom
    assert _current_emotional_summary(tmp_path) == "unknown"
