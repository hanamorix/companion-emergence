"""Unit tests for brain.engines.research — scaffold + types."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from brain.bridge.provider import FakeProvider
from brain.engines._interests import InterestSet
from brain.engines.consolidation import Decision, run_consolidation
from brain.engines.research import RESEARCH_SCHEMA_VERSION, ResearchEngine
from brain.engines.research_notes import read_notes_tail
from brain.memory.pending import PendingQueue
from brain.memory.store import Memory, MemoryStore
from brain.search.base import NoopWebSearcher
from tests.home_support import home_is_tmp_path  # noqa: F401  (a fixture, used by name)

pytestmark = pytest.mark.usefixtures("home_is_tmp_path")  # a heal applies 5.1's root order: the test's files are under the data home

# memory-consolidation migration: the "research" memory_type is GATED, so the
# engine's route_write enqueues a candidate instead of writing to memories.db.
# Tests that assert the end-state DB memory promote the queue with a promote-all
# classifier (candidate id preserved), keeping their store.get() assertions.
_PROMOTE_ALL = lambda _c, _ctx: Decision("new")  # noqa: E731

DEFAULT_INTERESTS_PATH = Path(__file__).parents[4] / "brain" / "engines" / "default_interests.json"


# ---- run_tick ----


def _build_engine(
    tmp_path: Path, store: MemoryStore, provider=None, searcher=None, **fields
) -> ResearchEngine:
    return ResearchEngine(
        store=store,
        provider=provider or FakeProvider(),
        searcher=searcher or NoopWebSearcher(),
        persona_name="Nell",
        persona_system_prompt="You are Nell.",
        interests_path=tmp_path / "interests.json",
        research_log_path=tmp_path / "research_log.json",
        default_interests_path=DEFAULT_INTERESTS_PATH,
        **fields,
    )


def _write_interests(path: Path, interests: list[dict]) -> None:
    path.write_text(json.dumps({"version": 1, "interests": interests}, indent=2), encoding="utf-8")


def _seed_conversation_memory(
    store: MemoryStore, content: str, emotions: dict[str, float] | None = None
) -> str:
    mem = Memory.create_new(
        content=content,
        memory_type="conversation",
        domain="us",
        emotions=emotions or {},
    )
    store.create(mem)
    return mem.id


def _interest_dict(**overrides) -> dict:
    base = {
        "id": "i1",
        "topic": "marine bioluminescence",
        "pull_score": 7.0,
        "scope": "either",
        "related_keywords": ["marine", "bioluminescence", "ocean"],
        "notes": "",
        "first_seen": "2026-04-01T10:00:00Z",
        "last_fed": "2026-04-15T10:00:00Z",
        "last_researched_at": None,
        "feed_count": 3,
        "source_types": ["manual"],
    }
    base.update(overrides)
    return base


class ScriptedProvider(FakeProvider):
    """Returns replies from a fixed script, in call order.

    Task 6's firing block makes two provider.generate() calls per fire (select,
    then the research session) — tests script both. Calls past the end of the
    script repeat the last reply.
    """

    def __init__(self, replies: list[str]) -> None:
        self._replies = list(replies)
        self.calls: list[tuple[str, str | None]] = []

    def generate(self, prompt: str, *, system: str | None = None) -> str:
        self.calls.append((prompt, system))
        idx = min(len(self.calls) - 1, len(self._replies) - 1)
        return self._replies[idx]


def test_run_tick_no_interests_defined(tmp_path: Path):
    _write_interests(tmp_path / "interests.json", [])
    store = MemoryStore(":memory:")
    try:
        engine = _build_engine(tmp_path, store)
        result = engine.run_tick(trigger="manual", dry_run=False, days_since_human_override=5.0)
        assert result.fired is None
        assert result.reason == "no_interests_defined"
    finally:
        store.close()


def test_run_tick_not_due_returns_reason(tmp_path: Path):
    _write_interests(tmp_path / "interests.json", [_interest_dict()])
    store = MemoryStore(":memory:")
    try:
        engine = _build_engine(tmp_path, store)
        # Low days + no emotion signal provided → not due
        result = engine.run_tick(
            trigger="manual",
            dry_run=False,
            days_since_human_override=0.0,
            emotion_state_override=None,
        )
        assert result.fired is None
        assert result.reason == "not_due"
    finally:
        store.close()


def test_run_tick_days_since_human_triggers(tmp_path: Path):
    _write_interests(tmp_path / "interests.json", [_interest_dict()])
    store = MemoryStore(":memory:")
    try:
        engine = _build_engine(tmp_path, store)
        result = engine.run_tick(
            trigger="days_since_human", dry_run=False, days_since_human_override=5.0
        )
        # Now eligible + selected + fired
        assert result.fired is not None
        assert result.fired.topic == "marine bioluminescence"
    finally:
        store.close()


def test_run_tick_gate_reads_the_configured_days_since_human_min(tmp_path: Path):
    """Below the configured minimum the tick is not due; at it, the tick would fire."""
    _write_interests(tmp_path / "interests.json", [_interest_dict()])
    store = MemoryStore(":memory:")
    try:
        engine = _build_engine(tmp_path, store, research_days_since_human_min=3.0)
        below = engine.run_tick(dry_run=True, days_since_human_override=2.0)
        assert below.reason == "not_due"
        assert below.would_fire is None
        at = engine.run_tick(dry_run=True, days_since_human_override=3.0)
        assert at.would_fire == "marine bioluminescence"
    finally:
        store.close()


def test_run_tick_gate_opens_earlier_when_the_configured_minimum_is_lowered(tmp_path: Path):
    _write_interests(tmp_path / "interests.json", [_interest_dict()])
    store = MemoryStore(":memory:")
    try:
        engine = _build_engine(tmp_path, store, research_days_since_human_min=0.5)
        result = engine.run_tick(dry_run=True, days_since_human_override=1.0)
        assert result.would_fire == "marine bioluminescence"
    finally:
        store.close()


def test_research_engine_default_minimum_is_the_heartbeat_config_default():
    import dataclasses

    from brain.engines.heartbeat import HeartbeatConfig

    defaults = {f.name: f.default for f in dataclasses.fields(ResearchEngine)}
    assert (
        defaults["research_days_since_human_min"]
        == HeartbeatConfig().research_days_since_human_min
    )


def test_run_tick_emotion_high_triggers(tmp_path: Path, emotion_engine_stub):
    from brain.emotion.state import EmotionalState

    emotion_engine_stub.high = {"curiosity"}  # the engine calls curiosity high: the gate holds no level of its own
    _write_interests(tmp_path / "interests.json", [_interest_dict()])
    store = MemoryStore(":memory:")
    try:
        engine = _build_engine(tmp_path, store)
        es = EmotionalState()
        es.set("curiosity", 8.0)
        result = engine.run_tick(
            trigger="emotion_high",
            dry_run=False,
            days_since_human_override=0.0,
            emotion_state_override=es,
        )
        assert result.fired is not None
    finally:
        store.close()


def test_run_tick_emotion_override_above_the_old_level_does_not_open_the_gate_unless_the_engine_says_high(
    tmp_path: Path, emotion_engine_stub
):
    """The gate holds no level of its own: a high-looking override with no feeling the engine calls high stays closed."""
    from brain.emotion.state import EmotionalState

    _write_interests(tmp_path / "interests.json", [_interest_dict()])
    store = MemoryStore(":memory:")
    try:
        engine = _build_engine(tmp_path, store)
        es = EmotionalState()
        es.set("curiosity", 9.0)
        emotion_engine_stub.high = set()
        result = engine.run_tick(
            trigger="emotion_high",
            dry_run=False,
            days_since_human_override=0.0,
            emotion_state_override=es,
        )
        assert result.fired is None
        assert result.reason == "not_due"
    finally:
        store.close()


def test_run_tick_pull_threshold_filters(tmp_path: Path):
    _write_interests(
        tmp_path / "interests.json", [_interest_dict(pull_score=5.0)]
    )  # below threshold 6.0
    store = MemoryStore(":memory:")
    try:
        engine = _build_engine(tmp_path, store)
        result = engine.run_tick(days_since_human_override=5.0)
        assert result.fired is None
        assert result.reason == "no_eligible_interest"
    finally:
        store.close()


def test_run_tick_cooldown_filters(tmp_path: Path):
    now = datetime.now(UTC)
    recent = (now - timedelta(hours=1)).isoformat().replace("+00:00", "Z")
    _write_interests(tmp_path / "interests.json", [_interest_dict(last_researched_at=recent)])
    store = MemoryStore(":memory:")
    try:
        engine = _build_engine(tmp_path, store)
        result = engine.run_tick(days_since_human_override=5.0)
        assert result.fired is None
        assert result.reason == "no_eligible_interest"
    finally:
        store.close()


def test_run_tick_ranks_highest_pull(tmp_path: Path):
    _write_interests(
        tmp_path / "interests.json",
        [
            _interest_dict(id="low", topic="Topic A", pull_score=6.5, related_keywords=["a"]),
            _interest_dict(id="high", topic="Topic B", pull_score=8.0, related_keywords=["b"]),
        ],
    )
    store = MemoryStore(":memory:")
    try:
        engine = _build_engine(tmp_path, store)
        result = engine.run_tick(days_since_human_override=5.0)
        assert result.fired is not None
        assert result.fired.topic == "Topic B"
    finally:
        store.close()


def test_run_tick_dry_run_reports_would_fire(tmp_path: Path):
    _write_interests(tmp_path / "interests.json", [_interest_dict()])
    store = MemoryStore(":memory:")
    try:
        engine = _build_engine(tmp_path, store)
        result = engine.run_tick(dry_run=True, days_since_human_override=5.0)
        assert result.dry_run is True
        assert result.would_fire == "marine bioluminescence"
        assert result.fired is None
        # No memory written
        assert store.count() == 0
        # No log file
        assert not (tmp_path / "research_log.json").exists()
    finally:
        store.close()


def test_run_tick_fire_writes_research_memory(tmp_path: Path):
    _write_interests(tmp_path / "interests.json", [_interest_dict()])
    store = MemoryStore(tmp_path / "memories.db")
    try:
        # Scripted: select call chooses i1, session call returns a real MEMORY
        # section so a memory actually gets created (the old flow persisted
        # the raw reply unconditionally; the new one only persists on MEMORY).
        provider = ScriptedProvider(
            [
                '{"choice": "i1", "why": "it connects"}',
                "NOTES:\nfound things\n\nMEMORY:\nI explored bioluminescence today.\n\n"
                "VERDICT:\ncontinue",
            ]
        )
        engine = _build_engine(tmp_path, store, provider=provider)
        result = engine.run_tick(days_since_human_override=5.0)
        assert result.fired is not None
        run_consolidation(store, persona_dir=store.persona_dir, classifier=_PROMOTE_ALL)
        mem = store.get(result.fired.output_memory_id)
        assert mem is not None
        assert mem.memory_type == "research"
        assert mem.metadata["interest_topic"] == "marine bioluminescence"
        assert mem.metadata["web_used"] is False  # Noop searcher returns []
    finally:
        store.close()


def test_run_tick_fire_stamps_research_schema_version(tmp_path: Path):
    """Research memories carry schema_version so the dedup pass can tell a
    redesigned-engine memory from a pre-redesign vignette (absent => v1).

    Requested by ThinkerOfThoughts for the issue #66 memory-system work.
    """
    _write_interests(tmp_path / "interests.json", [_interest_dict()])
    store = MemoryStore(tmp_path / "memories.db")
    try:
        provider = ScriptedProvider(
            [
                '{"choice": "i1", "why": "it connects"}',
                "NOTES:\nfound things\n\nMEMORY:\nI explored bioluminescence today.\n\n"
                "VERDICT:\ncontinue",
            ]
        )
        engine = _build_engine(tmp_path, store, provider=provider)
        result = engine.run_tick(days_since_human_override=5.0)
        assert result.fired is not None
        run_consolidation(store, persona_dir=store.persona_dir, classifier=_PROMOTE_ALL)
        mem = store.get(result.fired.output_memory_id)
        assert mem is not None
        assert mem.metadata["schema_version"] == RESEARCH_SCHEMA_VERSION
        assert RESEARCH_SCHEMA_VERSION >= 2  # 1 == the pre-redesign vignette engine
    finally:
        store.close()


def test_run_tick_fire_updates_interest_last_researched_at(tmp_path: Path):
    _write_interests(tmp_path / "interests.json", [_interest_dict()])
    store = MemoryStore(":memory:")
    try:
        engine = _build_engine(tmp_path, store)
        engine.run_tick(days_since_human_override=5.0)
        # Reload interests and verify last_researched_at was updated
        reloaded = InterestSet.load(
            tmp_path / "interests.json", default_path=DEFAULT_INTERESTS_PATH
        )
        assert reloaded.interests[0].last_researched_at is not None
    finally:
        store.close()


def test_run_tick_fire_appends_to_log(tmp_path: Path):
    _write_interests(tmp_path / "interests.json", [_interest_dict()])
    store = MemoryStore(":memory:")
    try:
        engine = _build_engine(tmp_path, store)
        engine.run_tick(days_since_human_override=5.0)
        log_data = json.loads((tmp_path / "research_log.json").read_text(encoding="utf-8"))
        assert len(log_data["fires"]) == 1
        assert log_data["fires"][0]["topic"] == "marine bioluminescence"
    finally:
        store.close()


def test_run_tick_keeps_aside_a_log_damaged_during_the_model_call(tmp_path: Path):
    """The append reads the log again after the model call (#604): damage found by that read is kept aside and repaired."""
    _write_interests(tmp_path / "interests.json", [_interest_dict()])
    store = MemoryStore(":memory:")

    class DamagingProvider(FakeProvider):
        def generate(self, prompt, *, system=None):
            (tmp_path / "research_log.json").write_bytes(b"{not json")
            return super().generate(prompt, system=system)

    try:
        _build_engine(tmp_path, store, provider=DamagingProvider()).run_tick(days_since_human_override=5.0)
    finally:
        store.close()
    assert [p.read_bytes() for p in tmp_path.glob("damaged_files/*/research_log.json")] == [b"{not json"]
    assert len(json.loads((tmp_path / "research_log.json").read_text(encoding="utf-8"))["fires"]) == 1


def test_run_tick_internal_scope_skips_searcher(tmp_path: Path):
    _write_interests(tmp_path / "interests.json", [_interest_dict(scope="internal")])
    store = MemoryStore(":memory:")

    class TrackingSearcher(NoopWebSearcher):
        calls = 0

        def search(self, query: str, *, limit: int = 5):
            TrackingSearcher.calls += 1
            return []

    ts = TrackingSearcher()
    try:
        engine = _build_engine(tmp_path, store, searcher=ts)
        result = engine.run_tick(days_since_human_override=5.0)
        assert result.fired is not None
        assert TrackingSearcher.calls == 0
        assert result.fired.web_used is False
    finally:
        store.close()


def test_research_does_not_fetch_when_chat_active(tmp_path: Path):
    """Throttle gate fires BEFORE the web search: a deferred tick must not call
    self.searcher.search at all, and must return reason='deferred_chat_active'."""
    from brain.bridge import cli_throttle

    _write_interests(tmp_path / "interests.json", [_interest_dict()])
    store = MemoryStore(":memory:")

    search_calls: list[str] = []

    class SpySearcher(NoopWebSearcher):
        def search(self, query: str, *, limit: int = 5):
            search_calls.append(query)
            return []

    cli_throttle.reset()
    cli_throttle.mark_interactive_active()  # chat is active → slot yields False
    try:
        engine = _build_engine(tmp_path, store, searcher=SpySearcher())
        result = engine.run_tick(days_since_human_override=5.0)
        assert result.fired is None
        assert result.reason == "deferred_chat_active"
        assert search_calls == [], (
            "searcher.search must NOT be called when the throttle gate defers"
        )
    finally:
        cli_throttle.reset()
        store.close()


def test_run_tick_llm_failure_does_not_touch_files(tmp_path: Path):
    _write_interests(tmp_path / "interests.json", [_interest_dict()])
    store = MemoryStore(":memory:")

    class FailingProvider(FakeProvider):
        def generate(self, prompt, *, system=None):
            raise RuntimeError("simulated LLM failure")

    try:
        engine = _build_engine(tmp_path, store, provider=FailingProvider())
        with pytest.raises(RuntimeError):
            engine.run_tick(days_since_human_override=5.0)
        # No memory, no log
        assert store.count() == 0
        assert not (tmp_path / "research_log.json").exists()
        # last_researched_at still None
        reloaded = InterestSet.load(
            tmp_path / "interests.json", default_path=DEFAULT_INTERESTS_PATH
        )
        assert reloaded.interests[0].last_researched_at is None
    finally:
        store.close()


def test_run_tick_renders_prompt_with_context(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(
        "brain.engines.research._compute_topic_overlap_via_haiku",
        lambda **kwargs: 1.0,
    )
    _write_interests(tmp_path / "interests.json", [_interest_dict()])
    store = MemoryStore(":memory:")
    _seed_conversation_memory(store, "I love how deep-sea creatures make their own light.")

    captured = {}

    class CapturingProvider(FakeProvider):
        def generate(self, prompt, *, system=None):
            captured["prompt"] = prompt
            captured["system"] = system
            return "I spent some time today exploring marine bioluminescence..."

    try:
        engine = _build_engine(tmp_path, store, provider=CapturingProvider())
        engine.run_tick(days_since_human_override=5.0)
    finally:
        store.close()

    assert "marine bioluminescence" in captured["prompt"]
    assert "Nell" in (captured["system"] or "")


# ---- Task 6: select call, notes-cumulative sessions, verdict lifecycle ----


def test_select_declines_ends_tick_without_cooldown(tmp_path: Path):
    _write_interests(tmp_path / "interests.json", [_interest_dict()])
    store = MemoryStore(":memory:")
    try:
        provider = ScriptedProvider(['{"choice": null, "why": "nothing pulls"}'])
        engine = _build_engine(tmp_path, store, provider=provider)
        res = engine.run_tick(trigger="manual", days_since_human_override=5.0)
        assert res.reason == "declined" and res.fired is None
        saved = InterestSet.load(engine.interests_path, default_path=DEFAULT_INTERESTS_PATH)
        assert all(i.last_researched_at is None for i in saved.interests)
    finally:
        store.close()


def test_fire_appends_notes_creates_memory_updates_cooldown(tmp_path: Path):
    _write_interests(tmp_path / "interests.json", [_interest_dict()])
    store = MemoryStore(tmp_path / "memories.db")
    try:
        provider = ScriptedProvider(
            [
                '{"choice": "i1", "why": "it connects"}',
                "NOTES:\nfound X\n\nMEMORY:\nI liked it.\n\nVERDICT:\ncontinue",
            ]
        )
        engine = _build_engine(tmp_path, store, provider=provider)
        res = engine.run_tick(trigger="manual", days_since_human_override=5.0)
        assert res.fired is not None
        assert "found X" in read_notes_tail(engine.interests_path.parent, res.fired.interest_id)
        run_consolidation(store, persona_dir=store.persona_dir, classifier=_PROMOTE_ALL)
        mem = store.get(res.fired.output_memory_id)
        assert mem.content == "I liked it."
        saved = InterestSet.load(engine.interests_path, default_path=DEFAULT_INTERESTS_PATH)
        assert saved.interests[0].last_researched_at is not None
    finally:
        store.close()


def test_memory_create_failure_does_not_abort_tick_burns_cooldown(
    tmp_path: Path, caplog
) -> None:
    """§5.3 fail-soft: store.create raising (SQLite lock, disk full, ...) must not
    abort the tick. Cooldown still burns (last_researched_at updates) so the same
    interest doesn't re-fire + duplicate on the next cadence tick, and the fire
    correctly records no memory was persisted.

    Migration note: "research" is a gated type, so the write goes through
    route_write → PendingQueue.enqueue, not store.create. The failure is injected
    at enqueue (the real write point); the rest of the tick is unchanged."""
    import logging
    from unittest.mock import patch

    def _raise_enqueue(self, mem, *, source):
        raise RuntimeError("simulated disk full")

    _write_interests(tmp_path / "interests.json", [_interest_dict()])
    store = MemoryStore(tmp_path / "memories.db")
    try:
        provider = ScriptedProvider(
            [
                '{"choice": "i1", "why": "it connects"}',
                "NOTES:\nfound X\n\nMEMORY:\nI liked it.\n\nVERDICT:\ncontinue",
            ]
        )
        engine = _build_engine(tmp_path, store, provider=provider)
        caplog.set_level(logging.WARNING)

        with patch.object(PendingQueue, "enqueue", _raise_enqueue):
            res = engine.run_tick(trigger="manual", days_since_human_override=5.0)

        # (a) exception did not propagate out of run_tick
        assert res.fired is not None
        # (c) no research memory exists
        assert res.fired.output_memory_id is None
        assert store.count() == 0
        # (b) cooldown burned — won't re-fire + duplicate next tick
        saved = InterestSet.load(engine.interests_path, default_path=DEFAULT_INTERESTS_PATH)
        assert saved.interests[0].last_researched_at is not None
        assert any(
            "research memory create failed" in r.getMessage() for r in caplog.records
        ), "expected a logged warning naming the failed step"
    finally:
        store.close()


def test_close_verdict_marks_dormant(tmp_path: Path):
    _write_interests(tmp_path / "interests.json", [_interest_dict()])
    store = MemoryStore(tmp_path / "memories.db")
    try:
        provider = ScriptedProvider(
            [
                '{"choice": "i1", "why": "curious"}',
                "NOTES:\nwrapped up\n\nMEMORY:\nFelt done with this.\n\nVERDICT:\nclose",
            ]
        )
        engine = _build_engine(tmp_path, store, provider=provider)
        engine.run_tick(trigger="manual", days_since_human_override=5.0)
        saved = InterestSet.load(engine.interests_path, default_path=DEFAULT_INTERESTS_PATH)
        assert saved.interests[0].status == "dormant"
    finally:
        store.close()


def test_spawn_verdict_creates_capped_deduped_interests(tmp_path: Path):
    # Existing interest topic is mixed-case; the spawn verdict names it back in
    # lowercase — proves the dedup match is casefolded, not exact-string.
    _write_interests(
        tmp_path / "interests.json", [_interest_dict(topic="Marine Bioluminescence")]
    )
    store = MemoryStore(tmp_path / "memories.db")
    try:
        provider = ScriptedProvider(
            [
                '{"choice": "i1", "why": "curious"}',
                "NOTES:\nfound stuff\n\nMEMORY:\nGood session.\n\n"
                "VERDICT:\nspawn: brand new topic; marine bioluminescence",
            ]
        )
        engine = _build_engine(tmp_path, store, provider=provider)
        engine.run_tick(trigger="manual", days_since_human_override=5.0)
        saved = InterestSet.load(engine.interests_path, default_path=DEFAULT_INTERESTS_PATH)
        spawned = [i for i in saved.interests if i.origin == "side_quest"]
        assert len(spawned) == 1 and spawned[0].pull_score == engine.pull_threshold - 1.0
        assert spawned[0].topic == "brand new topic"
    finally:
        store.close()


def test_select_parse_failure_falls_back_to_mechanical_winner(tmp_path: Path):
    _write_interests(tmp_path / "interests.json", [_interest_dict()])
    store = MemoryStore(tmp_path / "memories.db")
    try:
        provider = ScriptedProvider(
            [
                "not json at all, just rambling prose",
                "NOTES:\nfound stuff\n\nMEMORY:\nSession happened.\n\nVERDICT:\ncontinue",
            ]
        )
        engine = _build_engine(tmp_path, store, provider=provider)
        res = engine.run_tick(trigger="manual", days_since_human_override=5.0)
        assert res.fired is not None  # highest-pull fallback fired
        assert res.fired.topic == "marine bioluminescence"
    finally:
        store.close()


def test_degraded_reply_appends_notes_but_no_memory(tmp_path: Path):
    _write_interests(tmp_path / "interests.json", [_interest_dict()])
    store = MemoryStore(":memory:")
    try:
        provider = ScriptedProvider(
            [
                '{"choice": "i1", "why": "curious"}',
                "just some rambling prose with no markers at all",
            ]
        )
        engine = _build_engine(tmp_path, store, provider=provider)
        res = engine.run_tick(trigger="manual", days_since_human_override=5.0)
        assert res.fired is not None and res.fired.output_memory_id is None
        assert store.count() == 0
    finally:
        store.close()


# ---- ResearchLog unit tests ----


def test_research_log_load_missing_returns_empty(tmp_path: Path) -> None:
    from brain.engines.research import ResearchLog

    log = ResearchLog.load(tmp_path / "nope.json")
    assert log.fires == ()


def test_research_log_load_corrupt_quarantines_and_warns(tmp_path: Path, caplog) -> None:
    """Corrupt primary is quarantined and a WARNING is emitted."""
    import logging

    from brain.engines.research import ResearchLog

    caplog.set_level(logging.WARNING)
    path = tmp_path / "research_log.json"
    path.write_text("{{{not json", encoding="utf-8")
    log = ResearchLog.load(path)
    assert log.fires == ()  # healed to an empty log
    # no persona folder is passed yet (#838 5.1): nothing is kept aside, and nothing beside the file
    assert not list(tmp_path.glob("research_log.json.corrupt-*")) and not (tmp_path / "damaged_files").exists()
    warn_msgs = [r.getMessage() for r in caplog.records if "ResearchLog anomaly" in r.getMessage()]
    assert len(warn_msgs) == 1


def test_research_log_load_heals_from_bak(tmp_path: Path) -> None:
    """When primary is corrupt, load restores the most recent valid .bak."""
    from brain.engines.research import ResearchFire, ResearchLog

    fire = ResearchFire(
        interest_id="i1",
        topic="marine bioluminescence",
        fired_at=datetime.now(UTC),
        trigger="days_since_human",
        web_used=False,
        web_result_count=0,
        output_memory_id="mem-1",
    )
    good_payload = {"version": 1, "fires": [fire.to_dict()]}
    path = tmp_path / "research_log.json"
    bak1 = tmp_path / "research_log.json.bak1"
    bak1.write_text(json.dumps(good_payload), encoding="utf-8")
    path.write_text("{{{not json", encoding="utf-8")
    log = ResearchLog.load(path)
    assert len(log.fires) == 1
    assert log.fires[0].topic == "marine bioluminescence"


# ---- D-reflection Task 18: research_completion initiate candidate emission ----


def test_research_fire_emits_initiate_candidate_when_maturity_passes(
    tmp_path: Path, monkeypatch
) -> None:
    """A matured research fire emits a research_completion candidate using real overlap plumbing.

    pull_score=8.0 → maturity_score=0.8 ≥ default threshold 0.75, so the gate passes.
    The overlap helper is stubbed to isolate the engine path and prove the hardcode is gone.
    """
    from brain.initiate.emit import read_candidates

    overlap_calls: list[dict] = []

    def fake_overlap(**kwargs):
        overlap_calls.append(kwargs)
        return 0.5

    monkeypatch.setattr(
        "brain.engines.research._compute_topic_overlap_via_haiku",
        fake_overlap,
    )

    _write_interests(tmp_path / "interests.json", [_interest_dict(pull_score=8.0)])
    store = MemoryStore(tmp_path / "memories.db")
    try:
        # Scripted: select chooses i1, session returns a real MEMORY section —
        # candidate emission is gated on a memory existing (mem_id is not None).
        provider = ScriptedProvider(
            [
                '{"choice": "i1", "why": "it connects"}',
                "NOTES:\nfound things\n\nMEMORY:\nI explored bioluminescence today.\n\n"
                "VERDICT:\ncontinue",
            ]
        )
        engine = _build_engine(tmp_path, store, provider=provider)
        result = engine.run_tick(
            trigger="days_since_human", dry_run=False, days_since_human_override=5.0
        )
        assert result.fired is not None, "Expected research to fire"

        candidates = read_candidates(tmp_path)
        research_candidates = [c for c in candidates if c.source == "research_completion"]
        assert len(research_candidates) == 1
        rc = research_candidates[0]
        assert rc.source_id == result.fired.output_memory_id
        assert rc.semantic_context.source_meta is not None
        assert rc.semantic_context.source_meta["thread_topic"] == "marine bioluminescence"
        assert rc.semantic_context.source_meta["topic_overlap_score"] == 0.5
        assert len(overlap_calls) == 1
        assert overlap_calls[0]["thread_topic"] == "marine bioluminescence"
        assert overlap_calls[0]["recent_conversation_excerpt"] == ""
    finally:
        store.close()


def test_research_fire_does_not_emit_candidate_when_maturity_fails(
    tmp_path: Path, monkeypatch
) -> None:
    """A low-pull-score fire (pull_score=6.0 → maturity=0.60 < 0.75 threshold) does not emit.

    The maturity_min gate should reject and write a gate rejection row instead,
    without spending a topic-overlap LLM call on an already-failed thread.
    """
    from brain.initiate.emit import read_candidates

    overlap_calls: list[dict] = []

    def fake_overlap(**kwargs):
        overlap_calls.append(kwargs)
        return 1.0

    monkeypatch.setattr(
        "brain.engines.research._compute_topic_overlap_via_haiku",
        fake_overlap,
    )

    # pull_score=6.0 → maturity_score=0.60, which is below the default 0.75 threshold
    _write_interests(tmp_path / "interests.json", [_interest_dict(pull_score=6.0)])
    store = MemoryStore(tmp_path / "memories.db")
    try:
        # Scripted: select chooses i1, session returns a real MEMORY section —
        # a memory must exist for the gate path (and its rejection write) to run.
        provider = ScriptedProvider(
            [
                '{"choice": "i1", "why": "it connects"}',
                "NOTES:\nfound things\n\nMEMORY:\nI explored bioluminescence today.\n\n"
                "VERDICT:\ncontinue",
            ]
        )
        engine = _build_engine(tmp_path, store, provider=provider)
        result = engine.run_tick(
            trigger="days_since_human", dry_run=False, days_since_human_override=5.0
        )
        assert result.fired is not None, "Expected research to fire (engine gate passed)"

        candidates = read_candidates(tmp_path)
        research_candidates = [c for c in candidates if c.source == "research_completion"]
        assert len(research_candidates) == 0, (
            "Low-maturity fire must NOT emit a research_completion candidate"
        )

        # Confirm gate rejection was recorded
        rejection_path = tmp_path / "gate_rejections.jsonl"
        assert rejection_path.exists(), (
            "gate_rejections.jsonl should exist after maturity gate rejection"
        )
        rows = [
            json.loads(line)
            for line in rejection_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        assert any(
            r["gate_name"] == "maturity_min" and r["source"] == "research_completion" for r in rows
        )
        assert overlap_calls == []
    finally:
        store.close()


# ---- v0.0.11 topic overlap scoring ----


def test_compute_topic_overlap_via_haiku_happy_path() -> None:
    from brain.engines.research import _compute_topic_overlap_via_haiku

    class FakeTopicProvider:
        def generate(self, prompt, *, system=None):
            assert "quiet rivers" in prompt
            assert "Hana" in system
            return '{"score": 0.7}'

    score = _compute_topic_overlap_via_haiku(
        thread_topic="quiet rivers",
        thread_summary="A study of slow water and patience.",
        recent_conversation_excerpt="[2026-05-13T10:00] We talked about flow",
        provider=FakeTopicProvider(),
        user_name="Hana",
    )

    assert score == 0.7


def test_compute_topic_overlap_clamps_out_of_range() -> None:
    from brain.engines.research import _compute_topic_overlap_via_haiku

    class FakeTopicProvider:
        def generate(self, prompt, *, system=None):
            return '{"score": 1.5}'

    score = _compute_topic_overlap_via_haiku(
        thread_topic="x",
        thread_summary="",
        recent_conversation_excerpt="",
        provider=FakeTopicProvider(),
        user_name="Hana",
    )

    assert score == 1.0


def test_compute_topic_overlap_returns_zero_on_malformed() -> None:
    from brain.engines.research import _compute_topic_overlap_via_haiku

    class FakeTopicProvider:
        def generate(self, prompt, *, system=None):
            return "not even close to JSON"

    score = _compute_topic_overlap_via_haiku(
        thread_topic="x",
        thread_summary="",
        recent_conversation_excerpt="",
        provider=FakeTopicProvider(),
        user_name="Hana",
    )

    assert score == 0.0


def test_compute_topic_overlap_returns_zero_on_provider_error() -> None:
    from brain.engines.research import _compute_topic_overlap_via_haiku

    class FakeTopicProvider:
        def generate(self, prompt, *, system=None):
            raise OSError("boom")

    score = _compute_topic_overlap_via_haiku(
        thread_topic="x",
        thread_summary="",
        recent_conversation_excerpt="",
        provider=FakeTopicProvider(),
        user_name="Hana",
    )

    assert score == 0.0


# ── #364: the raw reply survives a failed parse ───────────────────────────────
def _pf_sites(persona_dir: Path) -> list[tuple[str, str]]:
    import json as _json

    from brain.health.parse_failures import PARSE_FAILURE_LOG

    path = persona_dir / PARSE_FAILURE_LOG
    if not path.exists():
        return []
    return [(r["site"], r["raw"]) for r in map(_json.loads, path.read_text(encoding="utf-8").splitlines())]


def test_compute_topic_overlap_records_a_malformed_reply(tmp_path: Path) -> None:
    from brain.engines.research import _compute_topic_overlap_via_haiku

    class P:
        def generate(self, prompt, *, system=None):
            return "not even close to JSON"

    score = _compute_topic_overlap_via_haiku(
        thread_topic="x", thread_summary="", recent_conversation_excerpt="",
        provider=P(), user_name="Hana", persona_dir=tmp_path,
    )
    assert score == 0.0
    assert _pf_sites(tmp_path) == [("research_topic_overlap", "not even close to JSON")]


def test_compute_topic_overlap_provider_error_is_not_a_parse_failure(tmp_path: Path) -> None:
    from brain.engines.research import _compute_topic_overlap_via_haiku

    class P:
        def generate(self, prompt, *, system=None):
            raise OSError("cli gone")

    assert _compute_topic_overlap_via_haiku(
        thread_topic="x", thread_summary="", recent_conversation_excerpt="",
        provider=P(), user_name="Hana", persona_dir=tmp_path,
    ) == 0.0
    assert _pf_sites(tmp_path) == []


def test_select_parse_failure_is_recorded_in_the_persona_log(tmp_path: Path):
    _write_interests(tmp_path / "interests.json", [_interest_dict()])
    store = MemoryStore(tmp_path / "memories.db")
    try:
        provider = ScriptedProvider(
            [
                "not json at all, just rambling prose",
                "NOTES:\nfound stuff\n\nMEMORY:\nSession happened.\n\nVERDICT:\ncontinue",
            ]
        )
        engine = _build_engine(tmp_path, store, provider=provider)
        engine.run_tick(trigger="manual", days_since_human_override=5.0)
    finally:
        store.close()
    assert ("research_select", "not json at all, just rambling prose") in _pf_sites(tmp_path)


def test_compute_topic_overlap_provider_keyerror_still_scores_zero(tmp_path: Path) -> None:
    """#364 review: the old except covered KeyError/TypeError from the provider call too."""
    from brain.engines.research import _compute_topic_overlap_via_haiku

    class P:
        def generate(self, prompt, *, system=None):
            raise KeyError("model")

    assert _compute_topic_overlap_via_haiku(
        thread_topic="x", thread_summary="", recent_conversation_excerpt="",
        provider=P(), user_name="Hana", persona_dir=tmp_path,
    ) == 0.0
    assert _pf_sites(tmp_path) == []


# ── #591: a marker and its text on one line ─────────────────────────────────────────────────────────────────────────
_SELECT_I1 = '{"choice": "i1", "why": "curious"}'


def _fire_with_reply(tmp_path: Path, reply: str, *, interests: list[dict] | None = None):
    _write_interests(tmp_path / "interests.json", interests or [_interest_dict()])
    store = MemoryStore(tmp_path / "memories.db")
    try:
        engine = _build_engine(tmp_path, store, provider=ScriptedProvider([_SELECT_I1, reply]))
        result = engine.run_tick(trigger="manual", days_since_human_override=5.0)
        if result.fired is not None:
            run_consolidation(store, persona_dir=store.persona_dir, classifier=_PROMOTE_ALL)
        memory = store.get(result.fired.output_memory_id) if result.fired and result.fired.output_memory_id else None
        return engine, result, memory
    finally:
        store.close()


def _session_rows(persona_dir: Path) -> list[str]:
    return [raw for site, raw in _pf_sites(persona_dir) if site == "research_session"]


def _session_errors(persona_dir: Path) -> list[str]:
    import json as _json

    from brain.health.parse_failures import PARSE_FAILURE_LOG

    path = persona_dir / PARSE_FAILURE_LOG
    if not path.exists():
        return []
    rows = map(_json.loads, path.read_text(encoding="utf-8").splitlines())
    return [r["error"] for r in rows if r["site"] == "research_session"]


def test_inline_reply_creates_the_memory_applies_close_and_saves_clean_notes(tmp_path: Path):
    reply = (
        "NOTES:\nread two papers about light\nsecond finding\n"
        "MEMORY: It felt like watching the sea answer back.\nVERDICT: close\n"
    )
    engine, result, memory = _fire_with_reply(tmp_path, reply)
    assert result.fired is not None and result.fired.output_memory_id is not None
    assert memory is not None and memory.memory_type == "research"
    assert memory.content == "It felt like watching the sea answer back."
    saved = InterestSet.load(engine.interests_path, default_path=DEFAULT_INTERESTS_PATH)
    assert saved.interests[0].status == "dormant"
    notes = read_notes_tail(tmp_path, "i1")
    assert "read two papers about light" in notes and "second finding" in notes
    assert "MEMORY:" not in notes and "VERDICT:" not in notes
    assert _session_rows(tmp_path) == []


def test_inline_spawn_verdict_creates_side_quest_interests(tmp_path: Path):
    reply = "NOTES:\nfound stuff\nMEMORY: Good session.\nVERDICT: spawn: brand new topic; another new topic; a third topic\n"
    engine, result, memory = _fire_with_reply(tmp_path, reply)
    assert memory is not None and memory.content == "Good session."
    saved = InterestSet.load(engine.interests_path, default_path=DEFAULT_INTERESTS_PATH)
    spawned = sorted(i.topic for i in saved.interests if i.origin == "side_quest")
    assert spawned == ["another new topic", "brand new topic"]
    assert saved.interests[0].status == "active"


@pytest.mark.parametrize(
    "reply",
    [
        "just some rambling prose with no markers at all",
        "NOTES:\nfound stuff\n\nVERDICT:\ncontinue",
        "NOTES:\nfound stuff\n\nMEMORY:\n\nVERDICT:\ncontinue",
        "NOTES:\nfound stuff\n\nMEMORY:\nI explored it today.",
        "NOTES:\nfound stuff\nMEMORY: I explored it today.\nVERDICT: maybe later\nand a closing remark\n",
    ],
    ids=["degraded", "no-memory", "empty-memory", "no-verdict", "inline-verdict-line-not-taken"],
)
def test_a_reply_the_parser_could_not_read_is_recorded_as_a_parse_failure(tmp_path: Path, reply: str):
    _engine, result, _memory = _fire_with_reply(tmp_path, reply)
    assert result.fired is not None  # the fire itself is unchanged
    assert _session_rows(tmp_path) == [reply]
    (error,) = _session_errors(tmp_path)
    if "NOTES:" in reply:
        assert error.startswith("no readable ") and error.endswith(" section in the reply")
    else:
        assert error == "no NOTES marker, reply kept as notes"


@pytest.mark.parametrize(
    ("reply", "error"),
    [
        ("notes:\n__MEMORY:__\nVerdict: close\nprose", "no readable MEMORY section in the reply"),
        ("\n", "no readable MEMORY or VERDICT section in the reply"),
    ],
    ids=["empty-notes", "blank-reply"],
)
def test_a_reply_with_empty_notes_and_a_missing_section_is_recorded_too(tmp_path: Path, reply: str, error: str):
    _engine, result, memory = _fire_with_reply(tmp_path, reply)
    assert result.fired is not None and memory is None
    assert _session_rows(tmp_path) == [reply]
    assert _session_errors(tmp_path) == [error]
    assert read_notes_tail(tmp_path, "i1") == ""  # nothing to keep, so no notes were written


def test_the_parse_failure_error_names_the_missing_section(tmp_path: Path):
    _fire_with_reply(tmp_path, "NOTES:\nfound stuff\n\nVERDICT:\ncontinue")
    assert _session_errors(tmp_path) == ["no readable MEMORY section in the reply"]


@pytest.mark.no_base_failure(
    reason="negative arm of the #591 parse-failure record: on the old code nothing is recorded for a well-formed reply "
    "either, so it passes by design"
)
@pytest.mark.parametrize(
    "reply",
    [
        "NOTES:\nfound stuff\n\nMEMORY:\nI explored it today.\n\nVERDICT:\ncontinue",
        "NOTES:\nfound stuff\n\nMEMORY:\nI explored it today.\n\nVERDICT:\nmaybe??",
    ],
    ids=["well-formed", "unknown-verdict-value"],
)
def test_a_readable_reply_records_no_parse_failure(tmp_path: Path, reply: str):
    _engine, result, memory = _fire_with_reply(tmp_path, reply)
    assert result.fired is not None and memory is not None
    assert _session_rows(tmp_path) == []


# ── the research gate asks the engine whether a feeling is high ──


def _live_gate_reason(
    tmp_path: Path,
    stub,
    readings: dict[str, float],
    *,
    stored: dict[str, float],
    high: set[str] | None = None,
    days_since: float = 0.0,
) -> str | None:
    from brain.emotion.engine import Reading

    _write_interests(tmp_path / "interests.json", [_interest_dict()])
    stub.live = True
    stub.high = set(high or ())
    stub.readings = {
        n: Reading(short=v, long=0.0, difference=0.0, shift=0) for n, v in readings.items()
    }
    store = MemoryStore(tmp_path / "memories.db")
    try:
        if stored:
            store.create(Memory.create_new(content="x", memory_type="fact", domain="us", emotions=stored))
        runner = _build_engine(tmp_path, store)
        result = runner.run_tick(
            trigger="manual", dry_run=True, days_since_human_override=days_since, emotion_state_override=None
        )
    finally:
        store.close()
    return result.reason


def test_live_gate_opens_on_a_feeling_the_engine_calls_high_whatever_its_value_and_the_store(
    tmp_path: Path, emotion_engine_stub
):
    reason = _live_gate_reason(tmp_path, emotion_engine_stub, {"awe": 0.5}, stored={}, high={"awe"})
    assert reason != "not_due"


def test_live_gate_stays_closed_while_the_engine_calls_nothing_high_at_any_value(
    tmp_path: Path, emotion_engine_stub
):
    reason = _live_gate_reason(
        tmp_path, emotion_engine_stub, {"awe": 10.0, "grief": 9.0}, stored={"awe": 9.5}
    )
    assert reason == "not_due"


def test_live_gate_only_asks_about_feelings_the_read_returned(tmp_path: Path, emotion_engine_stub):
    # stored grief at 9.5 would open the gate through the old peak test; the live gate must ignore the store
    reason = _live_gate_reason(
        tmp_path, emotion_engine_stub, {"awe": 10.0}, stored={"grief": 9.5}, high={"grief"}
    )
    assert reason == "not_due"


def test_live_gate_with_an_empty_read_is_closed(tmp_path: Path, emotion_engine_stub):
    reason = _live_gate_reason(tmp_path, emotion_engine_stub, {}, stored={"awe": 9.5}, high={"awe"})
    assert reason == "not_due"


# ── the feeling half: opposing feelings never open it and raise the bar for the others (#651) ──
# The stub's `feels_high` answers from its `high` set whatever the values, so each case sets the readings AND the set.


def _gate(tmp_path: Path, stub, readings: dict[str, float], high: set[str], **kw) -> bool:
    """True when the feeling half (or silence, if `days_since` is passed) opened the gate."""
    return _live_gate_reason(tmp_path, stub, readings, stored={}, high=high, **kw) != "not_due"


@pytest.mark.parametrize("name", ["shame", "comfort_seeking", "rest_need", "grief"])
def test_gate_an_opposing_feeling_never_opens_it(tmp_path: Path, emotion_engine_stub, name: str):
    assert _gate(tmp_path, emotion_engine_stub, {name: 9.0}, {name}) is False


@pytest.mark.no_base_failure(reason="regression guard: the old any-feeling gate also opens here (high, above the bar); the new gate must keep it open. The threshold bites in the 'at the threshold' test")
def test_gate_opening_feeling_above_the_threshold_opens_it(tmp_path: Path, emotion_engine_stub):
    # grief 2.0 -> T = 5.0; awe 6.0 is above it
    assert _gate(tmp_path, emotion_engine_stub, {"awe": 6.0, "grief": 2.0}, {"awe"}) is True


def test_gate_opening_feeling_at_the_threshold_does_not_open_it(tmp_path: Path, emotion_engine_stub):
    assert _gate(tmp_path, emotion_engine_stub, {"awe": 5.0, "grief": 2.0}, {"awe"}) is False


@pytest.mark.no_base_failure(reason="spec A4: with no opposing feeling the new gate must give today's answer, so the old any-feeling gate passes it by design")
def test_gate_without_opposing_feelings_todays_test_decides(tmp_path: Path, emotion_engine_stub):
    """T(0) is 0, so any value above 0 that the engine calls high opens it (the real engine's own floor of 1.0 comes first)."""
    assert _gate(tmp_path, emotion_engine_stub, {"awe": 0.5}, {"awe"}) is True
    assert _gate(tmp_path, emotion_engine_stub, {"awe": 9.0}, set()) is False


@pytest.mark.parametrize("readings", [{"grief": 3.0, "shame": 1.0}, {"shame": 1.0, "grief": 3.0}], ids=["grief first", "shame first"])
def test_gate_opp_is_the_highest_opposing_value_in_either_order(tmp_path: Path, emotion_engine_stub, readings):
    # max is 3.0 -> T = 5.3, so 5.5 opens; a sum (4.0 -> 5.55), a mean or the lower value (T 4.0, would open anyway) would differ
    assert _gate(tmp_path, emotion_engine_stub, {"awe": 5.5, **readings}, {"awe"}) is True
    # and 5.2 stays closed under max (T 5.3); the lowest value alone (T 4.0) would open it
    assert _gate(tmp_path, emotion_engine_stub, {"awe": 5.2, **readings}, {"awe"}) is False


def test_gate_opp_counts_an_opposing_feeling_the_engine_does_not_call_high(tmp_path: Path, emotion_engine_stub):
    # rest_need 7.0 is not in `high`, but it still raises the bar to T(7) = 6.5, so awe at 6.0 stays closed
    assert _gate(tmp_path, emotion_engine_stub, {"awe": 6.0, "rest_need": 7.0}, {"awe"}) is False
    assert _gate(tmp_path, emotion_engine_stub, {"awe": 6.6, "rest_need": 7.0}, {"awe"}) is True


@pytest.mark.no_base_failure(reason="regression guard: the engine's own high test still decides which feelings count; the old gate already behaves this way")
def test_gate_only_the_opening_feeling_must_be_high(tmp_path: Path, emotion_engine_stub):
    assert _gate(tmp_path, emotion_engine_stub, {"awe": 9.0, "joy": 9.0}, {"joy"}) is True
    assert _gate(tmp_path, emotion_engine_stub, {"awe": 9.0, "joy": 9.0}, set()) is False


def test_gate_silence_half_opens_with_only_an_opposing_feeling_high(tmp_path: Path, emotion_engine_stub):
    assert _gate(tmp_path, emotion_engine_stub, {"grief": 9.0}, {"grief"}, days_since=0.0) is False
    assert _gate(tmp_path, emotion_engine_stub, {"grief": 9.0}, {"grief"}, days_since=30.0) is True
    assert _gate(tmp_path, emotion_engine_stub, {}, set(), days_since=30.0) is True


def test_gate_follows_the_curve_constant(tmp_path: Path, emotion_engine_stub, monkeypatch):
    from brain import dev_constants

    readings = {"awe": 6.0, "grief": 2.0}  # T(2) is 5.0 on the owner's curve: opens
    assert _gate(tmp_path, emotion_engine_stub, readings, {"awe"}) is True
    monkeypatch.setattr(dev_constants, "RESEARCH_GATE_OPPOSING_CURVE", ((0.0, 0.0), (1.0, 7.0), (10.0, 8.0)))  # T(2) is above 7
    assert _gate(tmp_path, emotion_engine_stub, readings, {"awe"}) is False


def test_gate_follows_the_names_constant(tmp_path: Path, emotion_engine_stub, monkeypatch):
    from brain import dev_constants

    assert _gate(tmp_path, emotion_engine_stub, {"grief": 9.0}, {"grief"}) is False
    monkeypatch.setattr(dev_constants, "RESEARCH_GATE_OPPOSING_FEELINGS", frozenset({"shame"}))
    assert _gate(tmp_path, emotion_engine_stub, {"grief": 9.0}, {"grief"}) is True


def test_opposing_threshold_at_the_curve_points_and_the_stated_value():
    from brain import dev_constants
    from brain.engines.research import opposing_threshold

    for x, y in dev_constants.RESEARCH_GATE_OPPOSING_CURVE:
        assert opposing_threshold(x) == pytest.approx(y, abs=1e-12)
    assert opposing_threshold(0.5) == pytest.approx(2.5, abs=0.05)


def test_opposing_threshold_is_built_from_the_constant(monkeypatch):
    from brain import dev_constants
    from brain.engines.research import opposing_threshold

    monkeypatch.setattr(dev_constants, "RESEARCH_GATE_OPPOSING_CURVE", ((0.0, 1.0), (10.0, 3.0)))
    assert opposing_threshold(5.0) == pytest.approx(2.0)


def test_the_opposing_names_are_baseline_vocabulary_names():
    """A typo in the constant would silently never oppose: every name must be in the baseline vocabulary."""
    from brain import dev_constants
    from brain.emotion import vocabulary

    baseline = {e.name for e in vocabulary._BASELINE}
    assert dev_constants.RESEARCH_GATE_OPPOSING_FEELINGS == {"shame", "comfort_seeking", "rest_need", "grief"}
    assert dev_constants.RESEARCH_GATE_OPPOSING_FEELINGS <= baseline


# ── feeling_half_passes: the one function the gate and the measuring script share (#651 S30) ──


def _high_set(*names: str):
    return set(names).__contains__


@pytest.mark.parametrize("name", ["shame", "comfort_seeking", "rest_need", "grief"])
def test_feeling_half_passes_an_opposing_feeling_never_opens_it(name: str):
    from brain.engines.research import feeling_half_passes

    assert feeling_half_passes({name: 10.0}, _high_set(name)) is False


def test_feeling_half_passes_above_the_threshold_opens_and_at_it_does_not():
    from brain.engines.research import feeling_half_passes, opposing_threshold

    t = opposing_threshold(2.0)
    assert feeling_half_passes({"grief": 2.0, "love": t + 0.01}, _high_set("love")) is True
    assert feeling_half_passes({"grief": 2.0, "love": t}, _high_set("love")) is False
    assert feeling_half_passes({"grief": 2.0, "love": t + 1.0}, _high_set()) is False  # above T but not high


def test_feeling_half_passes_opp_is_the_max_of_the_opposing_values_present():
    from brain.engines.research import feeling_half_passes

    # max(3, 1) = 3 gives T 5.3 (5.5 opens); a sum (4) would give T 5.55 and close it
    assert feeling_half_passes({"grief": 3.0, "shame": 1.0, "love": 5.5}, _high_set("love")) is True
    assert feeling_half_passes({"shame": 1.0, "grief": 3.0, "love": 5.5}, _high_set("love")) is True
    # an opposing feeling that is present but not high still sets opp (T(7) = 6.5)
    assert feeling_half_passes({"grief": 7.0, "love": 6.0}, _high_set("love")) is False


def test_feeling_half_passes_a_missing_opposing_feeling_counts_as_zero_and_empty_is_false():
    from brain.engines.research import feeling_half_passes

    assert feeling_half_passes({"love": 0.5}, _high_set("love")) is True  # opp 0, T 0
    assert feeling_half_passes({}, _high_set("love")) is False


def test_feeling_half_passes_asks_feels_high_only_about_names_above_the_threshold():
    from brain.engines.research import feeling_half_passes

    asked: list[str] = []

    def high(name: str) -> bool:
        asked.append(name)
        return True

    # grief 5 gives T 5.8: joy 6.0 is above it and is asked; love 5.0 is not and never is; grief is opposing, never asked
    assert feeling_half_passes({"grief": 5.0, "love": 5.0, "joy": 6.0}, high) is True
    assert asked == ["joy"]


def test_run_tick_gate_calls_feeling_half_passes_with_the_read_and_the_engines_test(
    tmp_path: Path, emotion_engine_stub, monkeypatch
):
    from brain.engines import research

    calls: list[tuple[dict[str, float], bool, bool]] = []

    def fake(values, feels_high):
        # what the engine's own test says at call time (the stub's high set is {"awe"} in the first call, empty in the second)
        calls.append((dict(values), feels_high("awe"), feels_high("grief")))
        return fake.answer

    monkeypatch.setattr(research, "feeling_half_passes", fake)
    readings = {"awe": 9.0}
    # the real rule would pass (awe high, opp 0): the patched answer closes the gate; and the other way round
    fake.answer = False
    assert _gate(tmp_path, emotion_engine_stub, readings, {"awe"}) is False
    fake.answer = True
    assert _gate(tmp_path, emotion_engine_stub, {"awe": 0.5}, set()) is True  # the real rule: nothing high, closed
    assert calls == [({"awe": 9.0}, True, False), ({"awe": 0.5}, False, False)]


# ---- B1 PR 4: a live fire carries its own feelings and rating ----

_FELT_REPLY = 'NOTES:\nn\n\nMEMORY:\nm\n\nVERDICT:\nclose\n\nEMOTIONS: {"awe": 8}\nENGAGEMENT: 6/10'


def _go_live(persona_dir: Path, store: MemoryStore) -> None:
    """A live persona with no state file applies nothing, so seed a memory first, then record the switch-over in its state."""
    from tests.unit.brain.emotion._engine_support import make_live

    store.create(Memory.create_new(content="seed", memory_type="conversation", domain="us", emotions={"joy": 5.0}))
    make_live(persona_dir, datetime.now(UTC))


def _fire_with(tmp_path: Path, store: MemoryStore, reply: str):
    _write_interests(tmp_path / "interests.json", [_interest_dict()])
    provider = ScriptedProvider(['{"choice": "i1", "why": "it connects"}', reply])
    result = _build_engine(tmp_path, store, provider=provider).run_tick(days_since_human_override=5.0)
    memory = PendingQueue(tmp_path).read_recent("research", limit=1)[0]  # research is a gated type
    return result, memory


def test_live_fire_stores_feelings_and_rating(tmp_path: Path):
    store = MemoryStore(tmp_path / "memories.db")
    try:
        _go_live(tmp_path, store)
        result, memory = _fire_with(tmp_path, store, _FELT_REPLY)
    finally:
        store.close()
    assert result.fired is not None
    assert memory._stored_emotions == {"awe": 8.0}
    assert memory.metadata["engagement_rating"] == 6.0
    interests = json.loads((tmp_path / "interests.json").read_text(encoding="utf-8"))["interests"]
    assert interests[0]["status"] == "dormant"  # the verdict still reads "close" with the felt lines after it


def test_live_fire_holds_a_negative_feeling_to_zero_and_keeps_zeros(tmp_path: Path):
    """A 0 counts as an entry in the engine's averages and a dropped value doesn't, so a negative or a given 0 is kept."""
    reply = 'NOTES:\nn\n\nMEMORY:\nm\n\nVERDICT:\nclose\n\nEMOTIONS: {"awe": 8, "fear": -2, "joy": 0}\nENGAGEMENT: 6'
    store = MemoryStore(tmp_path / "memories.db")
    try:
        _go_live(tmp_path, store)
        result, memory = _fire_with(tmp_path, store, reply)
    finally:
        store.close()
    assert result.fired is not None
    assert memory._stored_emotions == {"awe": 8.0, "fear": 0.0, "joy": 0.0}


def test_live_fire_with_only_the_three_markers_keeps_the_memory_and_logs(tmp_path: Path):
    store = MemoryStore(tmp_path / "memories.db")
    try:
        _go_live(tmp_path, store)
        result, memory = _fire_with(tmp_path, store, "NOTES:\nn\n\nMEMORY:\nm\n\nVERDICT:\ncontinue")
    finally:
        store.close()
    assert result.fired is not None and memory.content == "m"
    assert memory._stored_emotions == {}
    assert "engagement_rating" not in memory.metadata
    rows = (tmp_path / "parse_failures.jsonl").read_text(encoding="utf-8").splitlines()
    assert [json.loads(row)["site"] for row in rows] == ["research_felt"]


def test_live_system_prompt_asks_for_the_felt_lines_and_off_does_not(tmp_path: Path):
    store = MemoryStore(tmp_path / "memories.db")
    try:
        engine = _build_engine(tmp_path, store)
        live = engine._render_system_prompt(live=True)
        off = engine._render_system_prompt()
    finally:
        store.close()
    assert 'EMOTIONS: {"<emotion name>": <0-10>}' in live and "ENGAGEMENT: <0-10>" in live
    assert "—" not in live.replace(off, "")  # new prompt text has no em-dashes
    assert "ENGAGEMENT" not in off


def test_live_fire_sends_both_prompts_asking_for_the_felt_lines(tmp_path: Path):
    _write_interests(tmp_path / "interests.json", [_interest_dict()])
    store = MemoryStore(tmp_path / "memories.db")
    try:
        _go_live(tmp_path, store)
        provider = ScriptedProvider(['{"choice": "i1", "why": "it connects"}', _FELT_REPLY])
        _build_engine(tmp_path, store, provider=provider).run_tick(days_since_human_override=5.0)
    finally:
        store.close()
    prompt, system = provider.calls[1]
    assert "ENGAGEMENT: <0-10>" in system
    assert prompt.rstrip().endswith("Write NOTES / MEMORY / VERDICT, then EMOTIONS and ENGAGEMENT, now.")


@pytest.mark.no_base_failure(reason="pins today's path with the switch off, which this PR must not change")
def test_off_fire_is_unchanged_and_leaves_felt_lines_to_the_old_parser(tmp_path: Path):
    store = MemoryStore(tmp_path / "memories.db")
    try:
        result, memory = _fire_with(tmp_path, store, _FELT_REPLY)
    finally:
        store.close()
    assert result.fired is not None
    assert memory._stored_emotions == {}
    assert "engagement_rating" not in memory.metadata
    assert not (tmp_path / "parse_failures.jsonl").exists()


# ---- #587: only what research puts in front of her counts as a recall ----


def test_a_declined_selection_ticks_no_memories(tmp_path: Path):
    """#587: picking among interests reads each one's memories, but none is researched, so none ticks."""
    _write_interests(tmp_path / "interests.json", [_interest_dict()])
    store = MemoryStore(":memory:")
    try:
        mem_id = _seed_conversation_memory(store, "a marine creature glowing in the dark ocean")
        provider = ScriptedProvider(['{"choice": null, "why": "nothing pulls"}'])
        res = _build_engine(tmp_path, store, provider=provider).run_tick(
            trigger="manual", days_since_human_override=5.0
        )
        assert res.reason == "declined"
        row = store.get(mem_id, bump=False)
        assert (row.recall_count, row.last_accessed_at) == (0.0, None)
    finally:
        store.close()


def test_a_fire_ticks_each_memory_it_shows_once(tmp_path: Path):
    """#587: a memory matched by two keywords is in the research prompt once, so it gains 1.0 once."""
    _write_interests(tmp_path / "interests.json", [_interest_dict()])
    store = MemoryStore(tmp_path / "memories.db")
    try:
        mem_id = _seed_conversation_memory(store, "a marine creature glowing in the dark ocean")
        provider = ScriptedProvider(
            ['{"choice": "i1", "why": "it connects"}', "NOTES:\nfound X\n\nMEMORY:\nI liked it.\n\nVERDICT:\ncontinue"]
        )
        res = _build_engine(tmp_path, store, provider=provider).run_tick(
            trigger="manual", days_since_human_override=5.0
        )
        assert res.fired is not None
        assert "a marine creature glowing" in provider.calls[1][0]  # it really was in front of her
        row = store.get(mem_id, bump=False)
        assert row.recall_count == 1.0 and row.last_accessed_at is not None
    finally:
        store.close()


def test_a_research_session_that_fails_ticks_no_memories(tmp_path: Path):
    """#587: the memories tick once the session has run; a session that raises never reached her."""
    _write_interests(tmp_path / "interests.json", [_interest_dict()])
    store = MemoryStore(":memory:")

    class SelectsThenFails(ScriptedProvider):
        def generate(self, prompt, *, system=None):
            if self.calls:
                raise RuntimeError("simulated session failure")
            return super().generate(prompt, system=system)

    try:
        mem_id = _seed_conversation_memory(store, "a marine creature glowing in the dark ocean")
        engine = _build_engine(tmp_path, store, provider=SelectsThenFails(['{"choice": "i1", "why": "it connects"}']))
        with pytest.raises(RuntimeError, match="simulated session failure"):
            engine.run_tick(trigger="manual", days_since_human_override=5.0)
        row = store.get(mem_id, bump=False)
        assert (row.recall_count, row.last_accessed_at) == (0.0, None)
    finally:
        store.close()


def test_a_failed_recall_tick_does_not_cost_the_fire(tmp_path: Path, monkeypatch):
    """#587: the tick comes after the fire's writes and is fail-soft, so a store error there loses nothing paid for."""
    _write_interests(tmp_path / "interests.json", [_interest_dict()])
    store = MemoryStore(tmp_path / "memories.db")
    try:
        _seed_conversation_memory(store, "a marine creature glowing in the dark ocean")
        real_get = store.get

        def _get(memory_id, *, bump=True):
            if bump is True:
                raise RuntimeError("simulated tick failure")
            return real_get(memory_id, bump=bump)

        monkeypatch.setattr(store, "get", _get)
        provider = ScriptedProvider(
            ['{"choice": "i1", "why": "it connects"}', "NOTES:\nfound X\n\nMEMORY:\nI liked it.\n\nVERDICT:\ncontinue"]
        )
        engine = _build_engine(tmp_path, store, provider=provider)
        res = engine.run_tick(trigger="manual", days_since_human_override=5.0)
        assert res.fired is not None and res.fired.output_memory_id is not None
        assert (tmp_path / "research_log.json").exists()
    finally:
        store.close()


@pytest.mark.no_base_failure(
    reason="keeps _build_memory_context's str return, which main already has, for the callers on open emotion-rework branches (#587)"
)
def test_build_memory_context_still_returns_text_and_ticks_nothing(tmp_path: Path):
    """#587: open branches call ``_build_memory_context`` and format its str; a tuple would reach the prompt silently."""
    _write_interests(tmp_path / "interests.json", [_interest_dict()])
    store = MemoryStore(":memory:")
    try:
        mem_id = _seed_conversation_memory(store, "a marine creature glowing in the dark ocean")
        engine = _build_engine(tmp_path, store)
        interest = InterestSet.load(engine.interests_path, default_path=DEFAULT_INTERESTS_PATH).interests[0]
        text = engine._build_memory_context(interest)
        assert isinstance(text, str) and "a marine creature glowing" in text
        row = store.get(mem_id, bump=False)
        assert (row.recall_count, row.last_accessed_at) == (0.0, None)
    finally:
        store.close()


def test_a_declined_selection_with_no_keywords_ticks_no_memories(tmp_path: Path):
    """#587: an interest with no keywords is matched by its topic; that search shows her nothing either."""
    _write_interests(tmp_path / "interests.json", [_interest_dict(related_keywords=[])])
    store = MemoryStore(":memory:")
    try:
        mem_id = _seed_conversation_memory(store, "notes on marine bioluminescence at night")
        provider = ScriptedProvider(['{"choice": null, "why": "nothing pulls"}'])
        res = _build_engine(tmp_path, store, provider=provider).run_tick(
            trigger="manual", days_since_human_override=5.0
        )
        assert res.reason == "declined"
        assert "notes on marine bioluminescence" in provider.calls[0][0]  # the topic search did find it
        row = store.get(mem_id, bump=False)
        assert (row.recall_count, row.last_accessed_at) == (0.0, None)
    finally:
        store.close()


def test_a_short_keyword_brings_no_unrelated_memory_into_research(tmp_path: Path):
    """#887 review: "art" and "tea" are inside "party", "heart", "team" and "stay steady". Those memories must reach neither
    the prompt nor a recall tick, and must not crowd out an older memory that really mentions the topic."""
    _write_interests(tmp_path / "interests.json", [_interest_dict(topic="the art of tea", related_keywords=["art", "tea"])])
    store = MemoryStore(":memory:")
    try:
        real = _seed_conversation_memory(store, "Hana brewed tea the slow way")
        unrelated = [
            _seed_conversation_memory(store, text)
            for text in ("the party was loud", "the team met", "stay steady", "my heart sank", "steam on the window")
        ]
        provider = ScriptedProvider(
            ['{"choice": "i1", "why": "it connects"}', "NOTES:\nfound X\n\nMEMORY:\nI liked it.\n\nVERDICT:\ncontinue"]
        )
        res = _build_engine(tmp_path, store, provider=provider).run_tick(trigger="manual", days_since_human_override=5.0)

        assert res.fired is not None
        prompt = provider.calls[1][0]
        assert "Hana brewed tea the slow way" in prompt
        assert [t for t in ("party", "team", "steady", "heart", "steam") if t in prompt] == []
        assert store.get(real, bump=False).recall_count > 0
        assert [store.get(m, bump=False).recall_count for m in unrelated] == [0.0] * 5
    finally:
        store.close()
