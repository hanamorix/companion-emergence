"""Representative test: background engines yield to active chat via cli_throttle.

Drives DreamEngine and ReflexEngine to assert:
  - when mark_interactive_active() is recent, provider.generate is NOT called
    and a no-result value is returned.
  - after cli_throttle.reset(), generate IS called and a real result is returned.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from brain.bridge import cli_throttle
from brain.bridge.chat import ChatMessage, ChatResponse
from brain.bridge.provider import LLMProvider
from brain.engines.dream import DreamEngine, DreamResult
from brain.engines.reflex import ReflexEngine, ReflexResult
from brain.engines.research import ResearchEngine, ResearchResult
from brain.initiate.emit import emit_initiate_candidate
from brain.initiate.review import run_initiate_review_tick
from brain.initiate.schemas import EmotionalSnapshot, SemanticContext
from brain.initiate.voice_reflection import run_voice_reflection_tick
from brain.memory.hebbian import HebbianMatrix
from brain.memory.store import Memory, MemoryStore
from brain.search.base import NoopWebSearcher
from brain.soul.review import review_pending_candidates
from brain.soul.store import SoulStore


class _RecordingProvider(LLMProvider):
    """Records calls to generate; returns a valid DREAM: string."""

    def __init__(self) -> None:
        self.call_count = 0

    def generate(self, prompt: str, *, system: str | None = None) -> str:
        self.call_count += 1
        return "DREAM: recorded response"

    def name(self) -> str:
        return "recording-fake"

    def chat(self, messages: list[ChatMessage], *, tools=None, options=None) -> ChatResponse:
        return ChatResponse(content="", tool_calls=())


def _mem(content: str, importance: float = 5.0) -> Memory:
    m = Memory.create_new(content=content, memory_type="conversation", domain="us")
    m.importance = importance
    return m


@pytest.fixture(autouse=True)
def reset_throttle():
    """Ensure cli_throttle global state is clean before and after each test."""
    cli_throttle.reset()
    yield
    cli_throttle.reset()


@pytest.fixture
def store(tmp_path: Path) -> MemoryStore:
    s = MemoryStore(tmp_path / "memories.db")
    # Need at least one conversation memory for DreamEngine to pick a seed.
    s.create(_mem("a memory about writing and late nights"))
    return s


@pytest.fixture
def hebbian() -> HebbianMatrix:
    return HebbianMatrix(db_path=":memory:")


def _make_engine(store: MemoryStore, hebbian: HebbianMatrix, provider: LLMProvider, tmp_path: Path) -> DreamEngine:
    return DreamEngine(
        store=store,
        hebbian=hebbian,
        provider=provider,
        log_path=tmp_path / "dreams.log.jsonl",
        persona_name="Nell",
        persona_system_prompt=(
            "You are Nell. Reflect in first person, 2-3 sentences, starting with 'DREAM: '."
        ),
    )


def test_dream_defers_when_chat_active(store, hebbian, tmp_path):
    """With interactive-active set, DreamEngine must NOT call provider.generate."""
    provider = _RecordingProvider()
    engine = _make_engine(store, hebbian, provider, tmp_path)

    cli_throttle.mark_interactive_active()  # simulate recent chat turn

    result = engine.run_cycle()

    assert provider.call_count == 0, "provider.generate must not be called while chat is active"
    assert isinstance(result, DreamResult)
    assert result.dream_text is None
    assert result.memory is None
    assert result.strengthened_edges == 0


def test_dream_fires_when_chat_idle(store, hebbian, tmp_path):
    """With throttle reset (no recent chat), DreamEngine must call provider.generate."""
    provider = _RecordingProvider()
    engine = _make_engine(store, hebbian, provider, tmp_path)

    # autouse fixture already called cli_throttle.reset() — no recent interactive mark

    result = engine.run_cycle()

    assert provider.call_count == 1, "provider.generate must be called when chat is idle"
    assert isinstance(result, DreamResult)
    assert result.dream_text is not None
    assert result.memory is not None


# ---------------------------------------------------------------------------
# ReflexEngine
# ---------------------------------------------------------------------------

def _find_repo_root() -> Path:
    here = Path(__file__).resolve()
    for candidate in (here, *here.parents):
        if (candidate / "pyproject.toml").exists():
            return candidate
    raise RuntimeError(f"Could not find pyproject.toml above {here}")


_DEFAULT_ARCS_PATH = _find_repo_root() / "brain" / "engines" / "default_reflex_arcs.json"


def _write_triggerable_arc(path: Path) -> None:
    arc = {
        "name": "test_arc",
        "description": "test",
        "trigger": {"love": 5},
        "days_since_human_min": 0,
        "cooldown_hours": 1.0,
        "action": "generate_journal",
        "output_memory_type": "reflex_journal",
        "prompt_template": "You are {persona_name}. Write something.",
    }
    path.write_text(json.dumps({"version": 1, "arcs": [arc]}, indent=2), encoding="utf-8")


def _seed_reflex_emotion(store: MemoryStore) -> None:
    mem = Memory.create_new(
        content="seed",
        memory_type="observation",
        domain="brain",
        emotions={"love": 8.0},
        metadata={"source_summary": "conversation:test_seed"},
    )
    store.create(mem)


def test_reflex_defers_when_chat_active(tmp_path):
    """ReflexEngine.run_tick must NOT call provider.generate while chat is active."""
    provider = _RecordingProvider()
    arcs_path = tmp_path / "arcs.json"
    _write_triggerable_arc(arcs_path)

    store = MemoryStore(":memory:")
    try:
        _seed_reflex_emotion(store)
        engine = ReflexEngine(
            store=store,
            provider=provider,
            persona_name="Nell",
            persona_system_prompt="You are Nell.",
            arcs_path=arcs_path,
            log_path=tmp_path / "log.json",
            default_arcs_path=_DEFAULT_ARCS_PATH,
        )

        cli_throttle.mark_interactive_active()

        result = engine.run_tick(trigger="manual", dry_run=False)

        assert provider.call_count == 0, "provider.generate must not be called while chat is active"
        assert isinstance(result, ReflexResult)
        assert result.arcs_fired == ()
    finally:
        store.close()


# ---------------------------------------------------------------------------
# ResearchEngine
# ---------------------------------------------------------------------------

_DEFAULT_INTERESTS_PATH = _find_repo_root() / "brain" / "engines" / "default_interests.json"


def _write_eligible_interest(path: Path) -> None:
    interest = {
        "id": "i1",
        "topic": "marine bioluminescence",
        "pull_score": 9.0,
        "scope": "either",
        "related_keywords": ["bioluminescence"],
        "notes": "",
        "first_seen": "2025-01-01T00:00:00+00:00",
        "last_fed": "2025-01-01T00:00:00+00:00",
        "last_researched_at": None,
        "feed_count": 5,
        "source_types": ["conversation"],
    }
    path.write_text(json.dumps({"version": 1, "interests": [interest]}, indent=2), encoding="utf-8")


def test_research_defers_when_chat_active(tmp_path):
    """ResearchEngine.run_tick must NOT call provider.generate while chat is active."""
    provider = _RecordingProvider()

    store = MemoryStore(":memory:")
    try:
        interests_path = tmp_path / "interests.json"
        _write_eligible_interest(interests_path)

        engine = ResearchEngine(
            store=store,
            provider=provider,
            searcher=NoopWebSearcher(),
            persona_name="Nell",
            persona_system_prompt="You are Nell.",
            interests_path=interests_path,
            research_log_path=tmp_path / "research_log.json",
            default_interests_path=_DEFAULT_INTERESTS_PATH,
        )

        cli_throttle.mark_interactive_active()

        result = engine.run_tick(
            trigger="manual",
            dry_run=False,
            days_since_human_override=2.0,  # opens the default gate (1.5 days)
        )

        assert provider.call_count == 0, "provider.generate must not be called while chat is active"
        assert isinstance(result, ResearchResult)
        assert result.fired is None
    finally:
        store.close()


# ---------------------------------------------------------------------------
# soul/review.py  (_run_review_body via review_pending_candidates)
# ---------------------------------------------------------------------------


def _make_soul_candidate(text: str = "a meaningful moment") -> dict:
    import uuid
    from datetime import UTC, datetime

    return {
        "id": str(uuid.uuid4()),
        "text": text,
        "label": "test",
        "importance": 8.0,
        "queued_at": datetime.now(UTC).isoformat(),
        "source": "test",
        "status": "auto_pending",
    }


def test_soul_review_defers_when_chat_active(tmp_path):
    """soul review loop must NOT call provider.generate while chat is active."""
    import json

    provider = _RecordingProvider()
    # Write one pending candidate
    candidates_path = tmp_path / "soul_candidates.jsonl"
    candidates_path.write_text(
        json.dumps(_make_soul_candidate()) + "\n", encoding="utf-8"
    )

    store = MemoryStore(":memory:")
    soul_store = SoulStore(":memory:")
    try:
        cli_throttle.mark_interactive_active()

        report = review_pending_candidates(
            tmp_path,
            store=store,
            soul_store=soul_store,
            provider=provider,
            max_decisions=5,
        )

        assert provider.call_count == 0, "provider.generate must not be called while chat is active"
        # examined was incremented before the defer-break, so it may be 0 or 1
        # depending on exact placement; the key invariant is no model call.
        assert report.accepted == 0
        assert report.rejected == 0
    finally:
        store.close()
        soul_store.close()


def test_soul_review_mid_batch_yield(tmp_path):
    """Chat arriving mid-batch stops the loop: candidate 1 is processed,
    candidate 2 is NOT (provider.generate called exactly once)."""
    import json

    # Two pending candidates
    candidates_path = tmp_path / "soul_candidates.jsonl"
    candidates_path.write_text(
        json.dumps(_make_soul_candidate("first moment")) + "\n"
        + json.dumps(_make_soul_candidate("second moment")) + "\n",
        encoding="utf-8",
    )

    call_count = 0

    class _ChatArrivesAfterFirst(LLMProvider):
        """Generates a valid soul JSON for the first call, then marks chat active."""

        def generate(self, prompt: str, *, system: str | None = None) -> str:
            nonlocal call_count
            call_count += 1
            # After first call, simulate a chat turn arriving
            cli_throttle.mark_interactive_active()
            return json.dumps({
                "decision": "defer",
                "love_type": "craft",
                "resonance": 5,
                "confidence": 3,
                "reasoning": "not sure yet",
                "why_it_matters": "unclear",
            })

        def name(self) -> str:
            return "chat-arrives-after-first"

        def chat(self, messages, *, tools=None, options=None):
            return ChatResponse(content="", tool_calls=())

    store = MemoryStore(":memory:")
    soul_store = SoulStore(":memory:")
    try:
        provider = _ChatArrivesAfterFirst()

        report = review_pending_candidates(
            tmp_path,
            store=store,
            soul_store=soul_store,
            provider=provider,
            max_decisions=5,
        )

        assert call_count == 1, (
            f"expected exactly 1 model call (candidate 1 processed, candidate 2 mid-batch yielded); got {call_count}"
        )
        assert report.examined == 1
    finally:
        store.close()
        soul_store.close()


# ---------------------------------------------------------------------------
# initiate/review.py  (run_initiate_review_tick)
# ---------------------------------------------------------------------------


def _promote_all(candidates, *, deps):
    """Stub for reflection_run that promotes every candidate."""
    from brain.initiate.d_call_schema import DCallRow, make_d_call_id
    from brain.initiate.reflection import DDecision, DReflectionResult

    decisions = [DDecision(i, "promote", "stub", "high") for i in range(1, len(candidates) + 1)]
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


def test_initiate_review_defers_when_chat_active(tmp_path, monkeypatch):
    """run_initiate_review_tick must NOT call provider.complete while chat is active."""
    monkeypatch.setattr("brain.initiate.review.reflection_run", _promote_all)

    snap = EmotionalSnapshot(
        vector={"longing": 7},
        rolling_baseline_mean=5.0,
        rolling_baseline_stdev=1.0,
        current_resonance=7.4,
        delta_sigma=2.4,
    )
    emit_initiate_candidate(
        tmp_path,
        kind="message",
        source="dream",
        source_id="dream_abc",
        emotional_snapshot=snap,
        semantic_context=SemanticContext(linked_memory_ids=["m_xyz"], topic_tags=["dream"]),
    )

    provider = _CompleteRecordingProvider()
    cli_throttle.mark_interactive_active()

    run_initiate_review_tick(
        tmp_path,
        provider=provider,
        voice_template="be warm",
        cap_per_tick=3,
    )

    assert provider.call_count == 0, "provider.complete must not be called while chat is active"


# ---------------------------------------------------------------------------
# initiate/voice_reflection.py
# ---------------------------------------------------------------------------


class _CompleteRecordingProvider:
    """Records calls to provider.complete (voice_reflection uses complete, not generate)."""

    def __init__(self) -> None:
        self.call_count = 0

    def complete(self, prompt: str) -> str:
        self.call_count += 1
        return '{"should_propose": false, "reason": "nothing to change"}'

    def name(self) -> str:
        return "complete-recording-fake"


def test_voice_reflection_defers_when_chat_active(tmp_path):
    """run_voice_reflection_tick must NOT call provider.complete while chat is active."""
    provider = _CompleteRecordingProvider()

    cli_throttle.mark_interactive_active()

    with pytest.raises(cli_throttle.ThrottleDeferred):  # #849: tells the supervisor this was not a run
        run_voice_reflection_tick(
            tmp_path,
            provider=provider,
            crystallizations=[],
            dreams=[],
            companion_name="Nell",
        )

    assert provider.call_count == 0, "provider.complete must not be called while chat is active"
