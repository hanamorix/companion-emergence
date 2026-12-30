"""Tests for brain.engines.heartbeat — event-driven orchestrator tick."""

from __future__ import annotations

import json
import logging
import os
import re
import sqlite3
from contextlib import closing
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import patch

import pytest

from brain.bridge.provider import FakeProvider
from brain.engines.consolidation import Decision, run_consolidation
from brain.engines.heartbeat import (
    HeartbeatConfig,
    HeartbeatEngine,
    HeartbeatResult,
    HeartbeatState,
)
from brain.ingest.buffer import ingest_turn
from brain.memory.hebbian import HebbianMatrix
from brain.memory.store import Memory, MemoryStore
from tests.home_support import home_is_tmp_path  # noqa: F401  (a fixture, used by name)
from tests.unit.brain.memory.test_hebbian import _log_rows, _log_without_room

pytestmark = pytest.mark.usefixtures("home_is_tmp_path")  # a heal applies 5.1's root order: the test's files are under the data home


def _user_wrote_days_ago(persona_dir: Path, days: int) -> None:
    ts = (datetime.now(UTC) - timedelta(days=days)).isoformat()
    ingest_turn(persona_dir, {"speaker": "user", "text": "hi", "ts": ts})


def _find_repo_root() -> Path:
    here = Path(__file__).resolve()
    for candidate in (here, *here.parents):
        if (candidate / "pyproject.toml").exists():
            return candidate
    raise RuntimeError(f"Could not find pyproject.toml above {here}")


DEFAULT_REFLEX_ARCS_PATH = _find_repo_root() / "brain" / "engines" / "default_reflex_arcs.json"
DEFAULT_INTERESTS_PATH = _find_repo_root() / "brain" / "engines" / "default_interests.json"


@pytest.fixture(autouse=True)
def _safe_tier_provider_default(monkeypatch: pytest.MonkeyPatch) -> None:
    """Prevent heartbeat.py's tier-routed calls (#154: dream/reflex/research —
    `TIER_BACKGROUND_GENERATIVE`; heartbeat-memory/draft-compose —
    `TIER_BACKGROUND_HOUSEKEEPING`) from constructing a real `ClaudeCliProvider`
    in this file's tests, almost all of which use a bare `tmp_path` persona with
    no `persona_config.json` (`build_tier_provider` would otherwise fall back to
    `DEFAULT_PROVIDER="claude-cli"` and attempt a genuine `claude` CLI subprocess
    call, discarding whatever fake the test injected into the engine).

    Default: a plain `FakeProvider()` — safe for the majority of tests here,
    which construct `HeartbeatEngine(provider=FakeProvider(), ...)` and don't
    care which instance the generative/housekeeping tier calls use, since
    `FakeProvider` is a stateless, deterministic hash-echo (identical output
    regardless of instance identity).

    Tests that inject a CUSTOM provider subclass (`FailingProvider`,
    `CapturingProvider`, `ScriptedProvider`, ...) to observe or control what
    dream/reflex/research/heartbeat-memory/draft-compose actually does
    re-patch `brain.engines.heartbeat.build_tier_provider` themselves, later in
    the same test body — that per-test patch simply takes over from this one,
    since both use the same `monkeypatch` fixture instance (mirrors the
    established pattern in `tests/unit/brain/chat/conftest.py`).
    """
    monkeypatch.setattr(
        "brain.engines.heartbeat.build_tier_provider",
        lambda persona_dir, tier: FakeProvider(),
    )


def test_heartbeat_config_defaults() -> None:
    """HeartbeatConfig has sensible defaults per spec."""
    c = HeartbeatConfig()
    assert c.dream_every_hours == 24.0
    assert c.decay_rate_per_tick == 0.01
    assert c.gc_threshold == 0.01
    assert c.emit_memory == "conditional"


def test_heartbeat_config_load_missing_file_returns_defaults(tmp_path: Path) -> None:
    """Missing config file → defaults-populated config."""
    c = HeartbeatConfig.load(tmp_path / "does_not_exist.json")
    assert c.dream_every_hours == 24.0
    assert c.emit_memory == "conditional"


def test_heartbeat_config_save_and_reload_round_trips(tmp_path: Path) -> None:
    """save() then load() preserves all fields."""
    original = HeartbeatConfig(
        dream_every_hours=6.0,
        decay_rate_per_tick=0.05,
        gc_threshold=0.02,
        emit_memory="always",
    )
    path = tmp_path / "cfg.json"
    original.save(path)
    restored = HeartbeatConfig.load(path)
    assert restored == original


def test_heartbeat_config_load_tolerates_unknown_fields(tmp_path: Path) -> None:
    """Forward-compat: unknown fields in config JSON are ignored."""
    path = tmp_path / "cfg.json"
    path.write_text(
        json.dumps(
            {
                "dream_every_hours": 12.0,
                "unknown_future_field": "abc",
            }
        )
    )
    c = HeartbeatConfig.load(path)
    assert c.dream_every_hours == 12.0


def test_heartbeat_config_old_research_emotion_threshold_key_loads_and_is_carried(
    tmp_path: Path,
) -> None:
    """The research emotion setting is gone (the engine's own "high" level is the gate's); an old file holding it still loads,
    and a save carries it as it does any setting the app does not know (#838 3.13)."""
    path = tmp_path / "cfg.json"
    path.write_text(
        json.dumps({"research_days_since_human_min": 4.0, "research_emotion_threshold": 7.0})
    )
    c = HeartbeatConfig.load(path)
    assert c.research_days_since_human_min == 4.0
    assert not hasattr(c, "research_emotion_threshold")
    c.save(path)
    saved = json.loads(path.read_text())
    assert saved["research_emotion_threshold"] == 7.0
    assert saved["research_days_since_human_min"] == 4.0


def test_heartbeat_config_invalid_emit_memory_falls_back_to_default(tmp_path: Path) -> None:
    """Invalid emit_memory value falls back to 'conditional' (safe default)."""
    path = tmp_path / "cfg.json"
    path.write_text(json.dumps({"emit_memory": "nonsense"}))
    c = HeartbeatConfig.load(path)
    assert c.emit_memory == "conditional"


# ---- Phase 2a T5: growth_enabled / growth_every_hours / last_growth_at ----


def test_heartbeat_config_has_growth_defaults() -> None:
    """HeartbeatConfig has growth_enabled=True + growth_every_hours=168.0 (weekly)."""
    c = HeartbeatConfig()
    assert c.growth_enabled is True
    assert c.growth_every_hours == 168.0


def test_heartbeat_config_round_trip_preserves_growth(tmp_path: Path) -> None:
    """save() then load() preserves growth fields."""
    original = HeartbeatConfig(growth_enabled=False, growth_every_hours=24.0)
    path = tmp_path / "cfg.json"
    original.save(path)
    restored = HeartbeatConfig.load(path)
    assert restored.growth_enabled is False
    assert restored.growth_every_hours == 24.0


def test_heartbeat_config_back_compat_missing_growth_fields(tmp_path: Path) -> None:
    """Old config files without growth_* fields load with defaults."""
    path = tmp_path / "cfg.json"
    path.write_text(json.dumps({"dream_every_hours": 12.0}), encoding="utf-8")
    c = HeartbeatConfig.load(path)
    assert c.growth_enabled is True
    assert c.growth_every_hours == 168.0


def test_heartbeat_state_includes_last_growth_at() -> None:
    """HeartbeatState.fresh() initialises last_growth_at = now."""
    s = HeartbeatState.fresh(trigger="open")
    assert s.last_growth_at is not None
    assert s.last_growth_at.tzinfo is not None  # tz-aware


def test_heartbeat_state_round_trips_last_growth_at(tmp_path: Path) -> None:
    s = HeartbeatState.fresh(trigger="open")
    path = tmp_path / "state.json"
    s.save(path)
    restored = HeartbeatState.load(path)
    assert restored is not None
    assert restored.last_growth_at == s.last_growth_at


def test_heartbeat_state_back_compat_missing_last_growth_at(tmp_path: Path) -> None:
    """Old state files without last_growth_at load with last_growth_at=now (delays
    first growth tick by growth_every_hours, which is the safe back-compat default)."""
    path = tmp_path / "state.json"
    path.write_text(
        json.dumps(
            {
                "last_tick_at": "2026-04-20T10:00:00Z",
                "last_dream_at": "2026-04-20T10:00:00Z",
                "last_research_at": "2026-04-20T10:00:00Z",
                "tick_count": 5,
                "last_trigger": "open",
            }
        ),
        encoding="utf-8",
    )
    s = HeartbeatState.load(path)
    assert s is not None
    assert s.last_growth_at is not None  # backfilled to now-ish on load
    assert s.last_growth_at.tzinfo is not None


def test_heartbeat_result_default_growth_emotions_added_is_zero() -> None:
    """HeartbeatResult.growth_emotions_added defaults to 0."""
    r = HeartbeatResult(
        trigger="manual",
        elapsed_seconds=0.0,
        edges_pruned=0,
        dream_id=None,
        dream_gated_reason=None,
        research_deferred=False,
        heartbeat_memory_id=None,
        initialized=False,
    )
    assert r.growth_emotions_added == 0


# ---- PR-C: user_preferences.json merges over heartbeat_config.json ----


def test_user_preferences_overrides_dream_every_hours(tmp_path: Path) -> None:
    """When user_preferences.json sets dream_every_hours, it wins over heartbeat_config.json."""
    cfg_path = tmp_path / "heartbeat_config.json"
    cfg_path.write_text(json.dumps({"dream_every_hours": 24.0}))
    (tmp_path / "user_preferences.json").write_text(json.dumps({"dream_every_hours": 6.0}))
    c = HeartbeatConfig.load(cfg_path)
    assert c.dream_every_hours == 6.0


def test_user_preferences_missing_falls_back_to_heartbeat_config(tmp_path: Path) -> None:
    """No user_preferences.json → heartbeat_config.json's value stands (back-compat)."""
    cfg_path = tmp_path / "heartbeat_config.json"
    cfg_path.write_text(json.dumps({"dream_every_hours": 8.0}))
    c = HeartbeatConfig.load(cfg_path)
    assert c.dream_every_hours == 8.0


def test_user_preferences_present_but_omits_field(tmp_path: Path) -> None:
    """user_preferences.json without dream_every_hours doesn't shadow heartbeat_config.json.

    Critical for back-compat: a future user_preferences.json with new fields
    must not silently reset dream_every_hours to the default.
    """
    cfg_path = tmp_path / "heartbeat_config.json"
    cfg_path.write_text(json.dumps({"dream_every_hours": 8.0}))
    (tmp_path / "user_preferences.json").write_text(json.dumps({"some_future_field": "x"}))
    c = HeartbeatConfig.load(cfg_path)
    assert c.dream_every_hours == 8.0


def test_user_preferences_only_no_heartbeat_config(tmp_path: Path) -> None:
    """user_preferences.json drives dream_every_hours when heartbeat_config.json is absent."""
    (tmp_path / "user_preferences.json").write_text(json.dumps({"dream_every_hours": 12.0}))
    c = HeartbeatConfig.load(tmp_path / "heartbeat_config.json")  # path doesn't exist
    assert c.dream_every_hours == 12.0


def test_user_preferences_corrupt_does_not_break_load(tmp_path: Path) -> None:
    """Corrupt user_preferences.json doesn't crash HeartbeatConfig.load()."""
    cfg_path = tmp_path / "heartbeat_config.json"
    cfg_path.write_text(json.dumps({"dream_every_hours": 8.0}))
    (tmp_path / "user_preferences.json").write_text("not json")
    c = HeartbeatConfig.load(cfg_path)
    assert c.dream_every_hours == 8.0  # falls back to heartbeat_config.json


def test_heartbeat_state_load_missing_file_returns_none(tmp_path: Path) -> None:
    """HeartbeatState.load() returns None for first-ever tick detection."""
    assert HeartbeatState.load(tmp_path / "state.json") is None


def test_heartbeat_state_fresh_creates_baseline() -> None:
    """HeartbeatState.fresh() returns a state with all timestamps=now, tick_count=0."""
    s = HeartbeatState.fresh(trigger="init")
    assert s.tick_count == 0
    assert s.last_trigger == "init"
    now = datetime.now(UTC)
    assert abs((now - s.last_tick_at).total_seconds()) < 5
    assert abs((now - s.last_dream_at).total_seconds()) < 5


def test_heartbeat_state_save_and_load_round_trips(tmp_path: Path) -> None:
    """State JSON round-trips: ISO8601 Z-suffix timestamps parse cleanly."""
    when = datetime(2026, 4, 23, 10, 0, 0, tzinfo=UTC)
    original = HeartbeatState(
        last_tick_at=when,
        last_dream_at=when - timedelta(hours=6),
        last_research_at=when,
        last_growth_at=when,
        tick_count=5,
        last_trigger="open",
    )
    path = tmp_path / "state.json"
    original.save(path)

    loaded = HeartbeatState.load(path)
    assert loaded is not None
    assert loaded.tick_count == 5
    assert loaded.last_trigger == "open"
    assert loaded.last_tick_at == when


def test_the_time_the_links_are_faded_up_to_round_trips(tmp_path: Path) -> None:
    path = tmp_path / "state.json"
    state = HeartbeatState.fresh(trigger="open")
    state.last_decay_at = datetime(2026, 4, 23, 10, 0, 0, tzinfo=UTC)
    state.save(path)
    loaded = HeartbeatState.load(path)
    assert loaded is not None
    assert loaded.last_decay_at == state.last_decay_at


@pytest.mark.parametrize("damaged", ["garbage", 5, [1]])
def test_a_damaged_time_the_links_are_faded_up_to_costs_only_itself(tmp_path: Path, damaged: object) -> None:
    path = tmp_path / "state.json"
    HeartbeatState.fresh(trigger="open").save(path)
    path.write_text(json.dumps({**json.loads(path.read_text()), "tick_count": 77, "last_decay_at": damaged}))
    before = datetime.now(UTC)
    loaded = HeartbeatState.load(path, persona_dir=tmp_path)
    assert loaded is not None
    assert loaded.tick_count == 77
    assert loaded.last_decay_at >= before  # repaired: nothing before now is faded


def test_heartbeat_state_save_is_atomic(tmp_path: Path) -> None:
    """save() writes to <path>.new then renames — no partial writes on crash."""
    path = tmp_path / "state.json"
    s = HeartbeatState.fresh(trigger="init")
    s.save(path)
    assert path.exists()
    # per-save temp files (*.new) must be cleaned up
    assert not list(path.parent.glob("*.new"))


def test_heartbeat_state_save_overwrites_existing(tmp_path: Path) -> None:
    """Saving over an existing state file succeeds (atomic rename overwrites)."""
    path = tmp_path / "state.json"
    HeartbeatState.fresh(trigger="init").save(path)
    updated = HeartbeatState.fresh(trigger="close")
    updated.save(path)
    loaded = HeartbeatState.load(path)
    assert loaded is not None
    assert loaded.last_trigger == "close"


def test_heartbeat_result_fields() -> None:
    """HeartbeatResult is a frozen dataclass with the expected fields."""
    r = HeartbeatResult(
        trigger="open",
        elapsed_seconds=3600.0,
        edges_pruned=2,
        dream_id=None,
        dream_gated_reason="not_due",
        research_deferred=True,
        heartbeat_memory_id=None,
        initialized=False,
    )
    assert r.trigger == "open"
    assert r.initialized is False
    with pytest.raises(Exception):  # noqa: B017 — frozen dataclass raises FrozenInstanceError, not a specific public exception
        r.trigger = "close"  # type: ignore[misc]


def test_heartbeat_engine_construction(tmp_path: Path) -> None:
    """HeartbeatEngine constructs from store + hebbian + provider + paths."""
    from brain.bridge.provider import FakeProvider
    from brain.memory.hebbian import HebbianMatrix
    from brain.memory.store import MemoryStore

    store = MemoryStore(":memory:")
    hebbian = HebbianMatrix(":memory:")
    engine = HeartbeatEngine(
        store=store,
        hebbian=hebbian,
        provider=FakeProvider(),
        state_path=tmp_path / "hb_state.json",
        config_path=tmp_path / "hb_config.json",
        dream_log_path=tmp_path / "dreams.log.jsonl",
        heartbeat_log_path=tmp_path / "heartbeats.log.jsonl",
        persona_name="Nell",
        persona_system_prompt="You are Nell.",
    )
    assert engine.store is store
    assert engine.hebbian is hebbian
    store.close()
    hebbian.close()


def test_heartbeat_config_load_wrong_type_value_returns_defaults(tmp_path: Path) -> None:
    """Hand-edited config with wrong-type values (dream_every_hours={} etc.)
    must NOT crash the CLI with TypeError. Graceful degrade to defaults.
    """
    path = tmp_path / "cfg.json"
    path.write_text(json.dumps({"dream_every_hours": {}}))
    c = HeartbeatConfig.load(path)
    assert c.dream_every_hours == 24.0


def test_heartbeat_state_load_missing_keys_keeps_what_reads(tmp_path: Path) -> None:
    """A state file missing keys keeps the ones it has; the others get their default (#838 3.15)."""
    path = tmp_path / "state.json"
    path.write_text(json.dumps({"tick_count": 5}))
    assert HeartbeatState.load(path, persona_dir=tmp_path).tick_count == 5


def test_heartbeat_state_save_rejects_naive_datetime(tmp_path: Path) -> None:
    """Naive datetime in HeartbeatState.save raises — contract is tz-aware only."""
    path = tmp_path / "state.json"
    naive_dt = datetime(2026, 4, 23, 10, 0, 0)
    s = HeartbeatState(
        last_tick_at=naive_dt,
        last_dream_at=naive_dt,
        last_research_at=naive_dt,
        last_growth_at=naive_dt,
        tick_count=0,
        last_trigger="init",
    )
    with pytest.raises(ValueError, match="tz-aware"):
        s.save(path)


@pytest.fixture
def live_engine(tmp_path: Path) -> HeartbeatEngine:
    """Engine with an on-disk store + in-memory hebbian and tmp log/state paths.

    The store is on-disk (not ":memory:") so store.persona_dir == tmp_path,
    matching the persona_dir the in-tick consolidation gate uses. Gated
    candidates (dream/research/heartbeat) then land in tmp_path's pending queue
    rather than leaking to the CWD.
    """
    store = MemoryStore(tmp_path / "memories.db")
    hebbian = HebbianMatrix(":memory:")
    return HeartbeatEngine(
        store=store,
        hebbian=hebbian,
        provider=FakeProvider(),
        state_path=tmp_path / "hb_state.json",
        config_path=tmp_path / "hb_config.json",
        dream_log_path=tmp_path / "dreams.log.jsonl",
        heartbeat_log_path=tmp_path / "heartbeats.log.jsonl",
        persona_name="Nell",
        persona_system_prompt="You are Nell.",
    )


# memory-consolidation migration: dream/research/heartbeat are gated types. The
# generative engines enqueue candidates; the in-tick consolidation gate runs
# BEFORE they fire, so a candidate produced this tick is only promoted next tick.
# Tests that inspect the end-state DB memory promote the queue explicitly with a
# promote-all classifier (candidate id preserved).
def _promote_queue(engine) -> None:
    run_consolidation(
        engine.store,
        persona_dir=engine.store.persona_dir,
        classifier=lambda _c, _ctx: Decision("new"),
    )


def _seed_conversation(store: MemoryStore, content: str, importance: float = 5.0) -> Memory:
    m = Memory.create_new(
        content=content,
        memory_type="conversation",
        domain="us",
        emotions={"love": 9.0, "tenderness": 5.0},
    )
    m.importance = importance
    store.create(m)
    return m


def test_first_tick_initializes_and_defers_work(live_engine: HeartbeatEngine) -> None:
    """First-ever tick returns initialized=True, writes state, does no work."""
    _seed_conversation(live_engine.store, "seed")

    result = live_engine.run_tick(trigger="open")
    assert result.initialized is True
    assert result.edges_pruned == 0
    assert result.dream_id is None
    assert result.dream_gated_reason == "first_tick"
    assert live_engine.state_path.exists()

    second = live_engine.run_tick(trigger="close")
    assert second.initialized is False


def test_second_tick_leaves_stored_emotions_as_written(live_engine: HeartbeatEngine) -> None:
    """A tick 48 h later does not rewrite a memory's stored emotions: the engine fades a value when it is read."""
    m = _seed_conversation(live_engine.store, "seed")
    live_engine.run_tick(trigger="open")  # init

    state = HeartbeatState.load(live_engine.state_path)
    assert state is not None
    state.last_tick_at = state.last_tick_at - timedelta(hours=48)
    state.last_dream_at = state.last_dream_at - timedelta(hours=48)
    state.save(live_engine.state_path)

    result = live_engine.run_tick(trigger="close")
    assert result.initialized is False
    assert result.elapsed_seconds >= 48 * 3600 - 10

    reloaded = live_engine.store.get(m.id)
    assert reloaded is not None
    # tenderness has a 7-day half-life: the old per-memory pass dropped it from 5.0 after 48 h.
    assert reloaded._stored_emotions == {"love": 9.0, "tenderness": 5.0}


@pytest.mark.parametrize(
    ("days_away", "left"),
    [
        pytest.param(6, 0.83, marks=pytest.mark.no_base_failure(reason="a gap under the limit fades in full, as before")),
        (8, 0.82),
        (90, 0.82),
        (3650, 0.82),
    ],
)
def test_one_gap_fades_the_links_by_a_week_at_most(live_engine: HeartbeatEngine, days_away: int, left: float) -> None:
    """#1025: links lose 0.01 a day, so a hundred days with the app closed, or one tick under a clock that was wrong,
    took every one of 1 or less. The owner chose the limit: one gap counts for seven days at most."""
    live_engine.hebbian.strengthen("a", "b", delta=0.89)
    HeartbeatConfig(dream_every_hours=99999, emit_memory="never").save(live_engine.config_path)
    live_engine.run_tick(trigger="open")  # init
    state = HeartbeatState.load(live_engine.state_path)
    assert state is not None
    state.last_tick_at -= timedelta(days=days_away)
    state.save(live_engine.state_path)

    live_engine.run_tick(trigger="open")
    assert live_engine.hebbian.weight("a", "b") == pytest.approx(left, abs=1e-4)
    live_engine.run_tick(trigger="close")  # what the limit left out is not taken off later
    assert live_engine.hebbian.weight("a", "b") == pytest.approx(left, abs=1e-4)


def test_dream_gate_respects_config(live_engine: HeartbeatEngine) -> None:
    """dream_every_hours config gates dream firing."""
    _seed_conversation(live_engine.store, "seed", importance=9.0)
    cfg = HeartbeatConfig(dream_every_hours=0.001)
    cfg.save(live_engine.config_path)

    live_engine.run_tick(trigger="open")  # init, no dream
    state = HeartbeatState.load(live_engine.state_path)
    assert state is not None
    state.last_dream_at = state.last_dream_at - timedelta(hours=1)
    state.save(live_engine.state_path)

    result = live_engine.run_tick(trigger="close")
    assert result.dream_id is not None
    assert result.dream_gated_reason is None


def test_dream_gated_when_not_due(live_engine: HeartbeatEngine) -> None:
    """Dream does not fire when last_dream_at + dream_every_hours > now."""
    _seed_conversation(live_engine.store, "seed", importance=9.0)
    live_engine.run_tick(trigger="open")  # init, no dream

    result = live_engine.run_tick(trigger="close")
    assert result.dream_id is None
    assert result.dream_gated_reason == "not_due"


def test_hebbian_gc_prunes_weak_edges(live_engine: HeartbeatEngine) -> None:
    """decay_all + gc removes weak edges."""
    live_engine.hebbian.strengthen("a", "b", delta=0.005)
    live_engine.hebbian.strengthen("c", "d", delta=0.5)
    live_engine.run_tick(trigger="open")
    state = HeartbeatState.load(live_engine.state_path)
    assert state is not None
    state.last_tick_at = state.last_tick_at - timedelta(hours=48)
    state.save(live_engine.state_path)

    result = live_engine.run_tick(trigger="close")
    assert result.edges_pruned >= 1
    assert live_engine.hebbian.weight("a", "b") == 0.0
    assert live_engine.hebbian.weight("c", "d") > 0.0


def _links_on_disk(engine: HeartbeatEngine) -> Path:
    """Give ``engine`` a recorded link store with one link, and take its first tick."""
    links = engine.state_path.parent / "hebbian.db"
    engine.hebbian = HebbianMatrix(links)
    engine.hebbian.strengthen("c", "d", delta=0.5)
    engine.run_tick(trigger="open")
    return links


def _tick_48h_late(engine: HeartbeatEngine) -> datetime:
    """Set the saved tick 48 hours back and return it."""
    state = HeartbeatState.load(engine.state_path)
    assert state is not None
    state.last_tick_at = state.last_decay_at = state.last_tick_at - timedelta(hours=48)
    state.save(engine.state_path)
    return state.last_tick_at


def test_a_tick_that_ends_in_the_decay_leaves_its_span_out(
    live_engine: HeartbeatEngine,
) -> None:
    links = _links_on_disk(live_engine)
    saved_at = _tick_48h_late(live_engine)
    live_engine.hebbian._conn.execute("PRAGMA busy_timeout = 0")
    with closing(sqlite3.connect(links, isolation_level=None)) as holder:
        holder.execute("BEGIN IMMEDIATE")
        with pytest.raises(sqlite3.OperationalError, match="locked"):
            live_engine.run_tick(trigger="close")
    assert HeartbeatState.load(live_engine.state_path).last_tick_at == saved_at
    assert live_engine.hebbian.weight("c", "d") == 0.5

    live_engine.run_tick(trigger="close")

    # the time was saved before the decay (#960): the span is left out, never taken twice
    assert live_engine.hebbian.weight("c", "d") == pytest.approx(0.5, abs=1e-4)
    assert [op for _, op, _ in _log_rows(links.parent)] == ["insert", "decay"]
    live_engine.hebbian.close()


@pytest.mark.skipif(os.name == "nt", reason="no file-size limit on Windows")
def test_ticks_with_a_log_that_cannot_grow_take_one_span_off_each(live_engine: HeartbeatEngine, caplog) -> None:
    links = _links_on_disk(live_engine)
    with caplog.at_level(logging.DEBUG, logger="brain.memory.hebbian"), _log_without_room(live_engine.hebbian):
        for tick in range(1, 5):
            late = _tick_48h_late(live_engine)
            live_engine.run_tick(trigger="close")
            assert HeartbeatState.load(live_engine.state_path).last_tick_at > late
            assert live_engine.hebbian.weight("c", "d") == pytest.approx(0.5 - 0.02 * tick, abs=1e-4)
    assert sum("change log" in r.getMessage() for r in caplog.records if r.name == "brain.memory.hebbian") == 4
    assert [op for _, op, _ in _log_rows(links.parent)] == ["insert"]
    live_engine.hebbian.close()


@pytest.mark.parametrize("damage", ["a wrong value", "torn before the value"])
def test_a_repaired_fade_time_takes_no_span_again(live_engine: HeartbeatEngine, damage: str) -> None:
    _links_on_disk(live_engine)
    _tick_48h_late(live_engine)  # this file is the backup of the next save: its times are old
    state = HeartbeatState.load(live_engine.state_path)
    assert state is not None
    state.last_decay_at = datetime.now(UTC)  # faded up to here, by a tick that ended early
    state.save(live_engine.state_path)
    text = live_engine.state_path.read_text()
    if damage == "a wrong value":
        live_engine.state_path.write_text(json.dumps({**json.loads(text), "last_decay_at": 5}))
    else:
        live_engine.state_path.write_text(text[: text.index('"last_decay_at"')])

    assert not live_engine.run_tick(trigger="close").initialized

    assert live_engine.hebbian.weight("c", "d") == pytest.approx(0.5, abs=1e-4)
    live_engine.hebbian.close()


@pytest.mark.parametrize("broken", ["heartbeat memory", "state file"])
def test_a_tick_cut_short_does_not_fade_the_same_time_again(
    live_engine: HeartbeatEngine, monkeypatch: pytest.MonkeyPatch, broken: str
) -> None:
    """#960: the fading was stored at once and the time it counts from only at the end of the tick, so every tick that
    broke off in between made the next one take the same time off again."""
    from brain.engines import heartbeat

    live_engine.hebbian.strengthen("a", "b", delta=0.5)
    HeartbeatConfig(dream_every_hours=999, emit_memory="always").save(live_engine.config_path)
    live_engine.run_tick(trigger="open")  # init
    state = HeartbeatState.load(live_engine.state_path)
    assert state is not None
    state.last_tick_at -= timedelta(hours=48)
    state.save(live_engine.state_path)

    def fail(*_a, **_k):
        raise OSError("broken")

    with monkeypatch.context() as m:
        m.setattr(heartbeat, *(("write_json", fail) if broken == "state file" else ("build_tier_provider", fail)))
        for _ in range(3):
            with pytest.raises(OSError, match="broken"):
                live_engine.run_tick(trigger="close")
    live_engine.run_tick(trigger="close")

    # two days at 0.01 a day, once
    assert live_engine.hebbian.weight("a", "b") == pytest.approx(0.48, abs=1e-4)


def test_a_time_that_cannot_be_saved_leaves_the_fading_for_the_next_tick(
    live_engine: HeartbeatEngine, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The rest of the tick still runs: it is the only thing that takes chat memories out of the pending queue."""
    live_engine.hebbian.strengthen("a", "b", delta=0.5)
    HeartbeatConfig(dream_every_hours=999, emit_memory="never").save(live_engine.config_path)
    live_engine.run_tick(trigger="open")  # init
    state = HeartbeatState.load(live_engine.state_path)
    assert state is not None
    state.last_tick_at -= timedelta(hours=48)
    state.save(live_engine.state_path)

    real_save, saves = HeartbeatState.save, []

    def fail_once(self: HeartbeatState, path: Path, **kwargs: object) -> None:
        saves.append(path)
        if len(saves) == 1:
            raise PermissionError("locked by a virus scanner")
        real_save(self, path, **kwargs)

    monkeypatch.setattr(HeartbeatState, "save", fail_once)
    live_engine.run_tick(trigger="close")
    assert live_engine.hebbian.weight("a", "b") == 0.5
    live_engine.run_tick(trigger="close")
    assert live_engine.hebbian.weight("a", "b") == pytest.approx(0.48, abs=1e-4)


@pytest.mark.no_base_failure(reason="guards the new early save: a dry run must not write it; nothing wrote it before")
def test_a_dry_run_leaves_the_fading_for_the_next_tick(live_engine: HeartbeatEngine) -> None:
    live_engine.run_tick(trigger="open")  # init
    before = live_engine.state_path.read_bytes()
    live_engine.run_tick(trigger="manual", dry_run=True)
    assert live_engine.state_path.read_bytes() == before


def test_research_always_deferred(live_engine: HeartbeatEngine) -> None:
    """research_deferred=True on every non-init tick (engine not built yet)."""
    _seed_conversation(live_engine.store, "seed")
    live_engine.run_tick(trigger="open")  # init
    result = live_engine.run_tick(trigger="close")
    assert result.research_deferred is True


def test_dry_run_does_not_mutate_store_or_state(live_engine: HeartbeatEngine) -> None:
    """--dry-run: no state file written, no stored emotions changed, no dream."""
    m = _seed_conversation(live_engine.store, "seed", importance=9.0)
    live_engine.run_tick(trigger="manual", dry_run=True)

    assert not live_engine.state_path.exists()
    reloaded = live_engine.store.get(m.id)
    assert reloaded is not None
    assert reloaded._stored_emotions.get("love", 0.0) == 9.0


def test_heartbeats_log_has_init_entry(live_engine: HeartbeatEngine) -> None:
    """First tick writes a JSONL entry marked initialized=true."""
    live_engine.run_tick(trigger="open")
    text = live_engine.heartbeat_log_path.read_text().strip()
    line = json.loads(text.splitlines()[-1])
    assert line["initialized"] is True
    assert line["trigger"] == "open"


def test_heartbeats_log_has_tick_entry(live_engine: HeartbeatEngine) -> None:
    """Second tick writes a JSONL entry with elapsed/edges_pruned/etc. and no count of decayed memories."""
    _seed_conversation(live_engine.store, "seed")
    live_engine.run_tick(trigger="open")
    live_engine.run_tick(trigger="close")

    lines = live_engine.heartbeat_log_path.read_text().strip().splitlines()
    assert len(lines) == 2
    tick = json.loads(lines[-1])
    assert tick["trigger"] == "close"
    assert tick.get("initialized") is False
    assert "elapsed_seconds" in tick
    assert "edges_pruned" in tick
    assert "memories_decayed" not in tick
    assert "tick_count" in tick


def test_heartbeat_memory_emitted_when_always_mode(live_engine: HeartbeatEngine) -> None:
    """emit_memory='always' → every non-init tick writes a heartbeat memory."""
    _seed_conversation(live_engine.store, "seed")
    HeartbeatConfig(dream_every_hours=999, emit_memory="always").save(live_engine.config_path)
    live_engine.run_tick(trigger="open")  # init, no memory
    live_engine.run_tick(trigger="close")

    _promote_queue(live_engine)  # promote the heartbeat candidate into memories.db
    hb_memories = live_engine.store.list_by_type("heartbeat")
    assert len(hb_memories) == 1
    assert hb_memories[0].content.startswith("HEARTBEAT:")


def test_heartbeat_memory_skipped_when_never_mode(live_engine: HeartbeatEngine) -> None:
    """emit_memory='never' → no heartbeat memory regardless of tick outcome."""
    _seed_conversation(live_engine.store, "seed", importance=9.0)
    HeartbeatConfig(dream_every_hours=0.001, emit_memory="never").save(live_engine.config_path)
    live_engine.run_tick(trigger="open")
    live_engine.run_tick(trigger="close")

    hb_memories = live_engine.store.list_by_type("heartbeat")
    assert len(hb_memories) == 0


def test_the_heartbeat_result_has_no_count_of_decayed_memories() -> None:
    import dataclasses

    assert "memories_decayed" not in {f.name for f in dataclasses.fields(HeartbeatResult)}


@pytest.mark.parametrize(
    ("mode", "dream_id", "edges_pruned", "expected"),
    [
        ("conditional", None, 0, False),
        ("conditional", None, 10, False),
        ("conditional", None, 11, True),
        ("conditional", "dream-1", 0, True),
        ("always", None, 0, True),
        ("never", "dream-1", 99, False),
    ],
)
def test_should_emit_memory_depends_on_a_dream_or_pruned_edges_only(
    live_engine: HeartbeatEngine, mode: str, dream_id: str | None, edges_pruned: int, expected: bool
) -> None:
    config = HeartbeatConfig(emit_memory=mode)  # type: ignore[arg-type]
    assert live_engine._should_emit_memory(config, dream_id, edges_pruned) is expected


def test_many_emotioned_memories_no_longer_make_a_conditional_tick_write_a_heartbeat_memory(
    live_engine: HeartbeatEngine,
) -> None:
    """The old pass touched almost every emotioned row each tick, so it nearly always counted more than 20 and a
    conditional heartbeat wrote a memory; with the pass gone only a dream or more than 10 pruned edges does."""
    for i in range(25):
        _seed_conversation(live_engine.store, f"seed {i}")
    HeartbeatConfig(dream_every_hours=999, emit_memory="conditional").save(live_engine.config_path)
    live_engine.run_tick(trigger="open")  # init
    state = HeartbeatState.load(live_engine.state_path)
    assert state is not None
    state.last_tick_at = state.last_tick_at - timedelta(hours=48)
    state.save(live_engine.state_path)

    result = live_engine.run_tick(trigger="close")

    assert result.heartbeat_memory_id is None
    _promote_queue(live_engine)
    assert live_engine.store.list_by_type("heartbeat") == []


def test_the_heartbeat_memory_prompt_names_no_decay_pass(
    live_engine: HeartbeatEngine, monkeypatch: pytest.MonkeyPatch
) -> None:
    from brain.bridge.provider import FakeProvider as _Fake

    captured: dict[str, str] = {}

    class CapturingProvider(_Fake):
        def generate(self, prompt, *, system=None):
            captured["prompt"] = prompt
            captured["system"] = system or ""
            return "HEARTBEAT: tended"

    monkeypatch.setattr("brain.engines.heartbeat.build_tier_provider", lambda persona_dir, tier: CapturingProvider())
    _seed_conversation(live_engine.store, "seed")
    HeartbeatConfig(dream_every_hours=999, emit_memory="always").save(live_engine.config_path)
    live_engine.run_tick(trigger="open")
    live_engine.run_tick(trigger="close")

    assert re.fullmatch(r"elapsed=\d+\.\dh, edges_pruned=0, dream_fired=no", captured["prompt"])
    assert "decay" not in captured["system"].lower()
    assert "—" not in captured["system"]
    assert captured["system"].startswith("You are Nell. You just finished a background heartbeat cycle")


def test_the_tick_after_a_clock_that_ran_ahead_counts_no_negative_time(
    live_engine: HeartbeatEngine, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#994: that tick dreams, so it also writes a heartbeat memory; the last tick was "a year from now" then."""
    prompts: list[str] = []

    class CapturingProvider(FakeProvider):
        def generate(self, prompt, *, system=None):
            prompts.append(prompt)
            return super().generate(prompt, system=system)

    monkeypatch.setattr("brain.engines.heartbeat.build_tier_provider", lambda persona_dir, tier: CapturingProvider())
    _seed_conversation(live_engine.store, "seed", importance=9.0)
    live_engine.run_tick(trigger="open")  # init
    state = HeartbeatState.load(live_engine.state_path)
    state.last_tick_at = state.last_dream_at = state.last_tick_at + timedelta(days=365)
    state.save(live_engine.state_path)

    result = live_engine.run_tick(trigger="close")

    assert result.dream_id is not None and result.heartbeat_memory_id is not None
    assert [p for p in prompts if p.startswith("elapsed=")] == ["elapsed=0.0h, edges_pruned=0, dream_fired=yes"]
    assert result.elapsed_seconds == 0.0
    row = json.loads(live_engine.heartbeat_log_path.read_text(encoding="utf-8").splitlines()[-1])
    assert row["elapsed_seconds"] == 0.0


def test_a_heartbeat_state_file_with_a_decay_cursor_from_an_older_build_still_loads_and_carries_it(
    tmp_path: Path,
) -> None:
    path = tmp_path / "state.json"
    HeartbeatState.fresh("open").save(path)
    data = json.loads(path.read_text())
    assert "decay_cursor" not in data
    for cursor in (
        {"tick_at": "2026-01-01T00:00:00+00:00", "created_at": "2026-01-01T00:00:00+00:00", "id": "x"},
        "not an object",
    ):
        path.write_text(json.dumps({**data, "decay_cursor": cursor}))
        loaded = HeartbeatState.load(path)
        assert loaded is not None
        assert loaded.tick_count == 0
        loaded.save(path)
        assert json.loads(path.read_text())["decay_cursor"] == cursor


def test_dry_run_dream_eligible_returns_would_fire_reason(
    live_engine: HeartbeatEngine,
) -> None:
    """dry_run=True when dream gate is open reports 'would_fire_but_dry_run'."""
    _seed_conversation(live_engine.store, "seed", importance=9.0)
    HeartbeatConfig(dream_every_hours=0.001).save(live_engine.config_path)
    live_engine.run_tick(trigger="open")  # init
    state = HeartbeatState.load(live_engine.state_path)
    assert state is not None
    state.last_dream_at = state.last_dream_at - timedelta(hours=1)
    state.save(live_engine.state_path)

    result = live_engine.run_tick(trigger="close", dry_run=True)
    assert result.dream_gated_reason == "would_fire_but_dry_run"
    assert result.dream_id is None


def test_heartbeat_memory_metadata_links_to_dream_id(
    live_engine: HeartbeatEngine,
) -> None:
    """The heartbeat memory's metadata.dream_id links back to the dream that
    prompted it — the chain that consumers will traverse to find which
    associative event triggered the meta-reflection.
    """
    _seed_conversation(live_engine.store, "seed", importance=9.0)
    HeartbeatConfig(dream_every_hours=0.001, emit_memory="always").save(live_engine.config_path)
    live_engine.run_tick(trigger="open")  # init
    state = HeartbeatState.load(live_engine.state_path)
    assert state is not None
    state.last_dream_at = state.last_dream_at - timedelta(hours=1)
    state.save(live_engine.state_path)

    result = live_engine.run_tick(trigger="close")
    assert result.dream_id is not None
    assert result.heartbeat_memory_id is not None

    _promote_queue(live_engine)  # promote dream + heartbeat candidates (ids kept)
    hb_mem = live_engine.store.get(result.heartbeat_memory_id)
    assert hb_mem is not None
    assert hb_mem.metadata.get("dream_id") == result.dream_id


def test_dream_gate_no_seed_reason_does_not_poison(live_engine: HeartbeatEngine) -> None:
    """If the dream gate is open but NoSeedAvailable fires (no conversation
    memories), dream_gated_reason='no_seed_available' and last_dream_at is
    NOT advanced — so the next tick tries again instead of being silently
    suppressed for 24h.
    """
    # NO conversation memory seeded; only a non-conversation memory that
    # can't be selected as a dream seed.
    other = Memory.create_new(
        content="dream: an old dream",
        memory_type="dream",
        domain="us",
        emotions={"love": 8.0},
    )
    live_engine.store.create(other)

    HeartbeatConfig(dream_every_hours=0.001).save(live_engine.config_path)
    live_engine.run_tick(trigger="open")  # init
    state_before = HeartbeatState.load(live_engine.state_path)
    assert state_before is not None
    state_before.last_dream_at = state_before.last_dream_at - timedelta(hours=1)
    state_before.save(live_engine.state_path)
    dream_at_before = state_before.last_dream_at

    result = live_engine.run_tick(trigger="close")
    assert result.dream_id is None
    assert result.dream_gated_reason == "no_seed_available"

    # last_dream_at NOT advanced by failed dream attempt
    state_after = HeartbeatState.load(live_engine.state_path)
    assert state_after is not None
    # last_tick_at advanced (every tick does), but last_dream_at stayed put
    assert state_after.last_dream_at == dream_at_before


def _engine_reads_high_love(stub) -> None:
    """The emotion engine reads love at 8.0 and calls it high (what an arc triggered on love needs to fire)."""
    from brain.emotion.engine import Reading

    stub.readings = {"love": Reading(short=8.0, long=8.0, difference=0.0, shift=0)}
    stub.high = {"love"}


def test_heartbeat_runs_reflex_when_enabled(tmp_path: Path, emotion_engine_stub) -> None:
    """Heartbeat fires reflex arc when enabled and trigger met."""
    _engine_reads_high_love(emotion_engine_stub)
    from brain.bridge.provider import FakeProvider
    from brain.engines.heartbeat import HeartbeatConfig, HeartbeatEngine, HeartbeatState
    from brain.memory.hebbian import HebbianMatrix
    from brain.memory.store import Memory, MemoryStore

    # Write a single easy-to-trigger arc
    arcs_path = tmp_path / "reflex_arcs.json"
    arc = {
        "name": "test_arc",
        "description": "d",
        "trigger": {"love": 5},
        "days_since_human_min": 0,
        "cooldown_hours": 1.0,
        "action": "a",
        "output_memory_type": "reflex_journal",
        "prompt_template": "Hi {persona_name}.",
    }
    arcs_path.write_text(json.dumps({"version": 1, "arcs": [arc]}), encoding="utf-8")

    # Enable reflex in heartbeat config
    config_path = tmp_path / "heartbeat_config.json"
    HeartbeatConfig(reflex_enabled=True).save(config_path)

    store = MemoryStore(tmp_path / "memories.db")
    hm = HebbianMatrix(":memory:")
    try:
        store.create(
            Memory.create_new(
                content="s",
                memory_type="conversation",
                domain="us",
                emotions={"love": 8.0},
            )
        )
        # Pre-seed state so run_tick skips the first-tick-defer path and
        # actually runs reflex + decay this iteration.
        HeartbeatState.fresh("manual").save(tmp_path / "heartbeat_state.json")

        engine = HeartbeatEngine(
            store=store,
            hebbian=hm,
            provider=FakeProvider(),
            state_path=tmp_path / "heartbeat_state.json",
            config_path=config_path,
            dream_log_path=tmp_path / "dreams.log.jsonl",
            heartbeat_log_path=tmp_path / "heartbeats.log.jsonl",
            reflex_arcs_path=arcs_path,
            reflex_log_path=tmp_path / "reflex_log.json",
            reflex_default_arcs_path=DEFAULT_REFLEX_ARCS_PATH,
            persona_name="Nell",
            persona_system_prompt="You are Nell.",
        )
        result = engine.run_tick(trigger="manual", dry_run=False)
        assert result.reflex_fired == ("test_arc",)
    finally:
        store.close()
        hm.close()


def test_heartbeat_skips_reflex_when_disabled(tmp_path: Path) -> None:
    from brain.bridge.provider import FakeProvider
    from brain.engines.heartbeat import HeartbeatConfig, HeartbeatEngine, HeartbeatState
    from brain.memory.hebbian import HebbianMatrix
    from brain.memory.store import Memory, MemoryStore

    arcs_path = tmp_path / "reflex_arcs.json"
    arc = {
        "name": "test_arc",
        "description": "d",
        "trigger": {"love": 5},
        "days_since_human_min": 0,
        "cooldown_hours": 1.0,
        "action": "a",
        "output_memory_type": "reflex_journal",
        "prompt_template": "Hi.",
    }
    arcs_path.write_text(json.dumps({"version": 1, "arcs": [arc]}), encoding="utf-8")

    config_path = tmp_path / "heartbeat_config.json"
    HeartbeatConfig(reflex_enabled=False).save(config_path)

    store = MemoryStore(":memory:")
    hm = HebbianMatrix(":memory:")
    try:
        store.create(
            Memory.create_new(
                content="s",
                memory_type="conversation",
                domain="us",
                emotions={"love": 8.0},
            )
        )
        # Pre-seed state so run_tick skips the first-tick-defer path and
        # actually runs reflex + decay this iteration.
        HeartbeatState.fresh("manual").save(tmp_path / "heartbeat_state.json")

        engine = HeartbeatEngine(
            store=store,
            hebbian=hm,
            provider=FakeProvider(),
            state_path=tmp_path / "heartbeat_state.json",
            config_path=config_path,
            dream_log_path=tmp_path / "dreams.log.jsonl",
            heartbeat_log_path=tmp_path / "heartbeats.log.jsonl",
            reflex_arcs_path=arcs_path,
            reflex_log_path=tmp_path / "reflex_log.json",
            reflex_default_arcs_path=DEFAULT_REFLEX_ARCS_PATH,
            persona_name="Nell",
            persona_system_prompt="You are Nell.",
        )
        result = engine.run_tick(trigger="manual", dry_run=False)
        assert result.reflex_fired == ()
    finally:
        store.close()
        hm.close()


def test_heartbeat_isolates_reflex_llm_failure(
    tmp_path: Path, caplog, monkeypatch: pytest.MonkeyPatch, emotion_engine_stub
) -> None:
    """Reflex LLM failure is isolated from the tick — decay/state still run."""
    _engine_reads_high_love(emotion_engine_stub)
    import logging

    from brain.bridge.provider import FakeProvider
    from brain.engines.heartbeat import HeartbeatConfig, HeartbeatEngine, HeartbeatState
    from brain.memory.hebbian import HebbianMatrix
    from brain.memory.store import Memory, MemoryStore

    arcs_path = tmp_path / "reflex_arcs.json"
    arc = {
        "name": "test_arc",
        "description": "d",
        "trigger": {"love": 5},
        "days_since_human_min": 0,
        "cooldown_hours": 1.0,
        "action": "a",
        "output_memory_type": "reflex_journal",
        "prompt_template": "Hi.",
    }
    arcs_path.write_text(json.dumps({"version": 1, "arcs": [arc]}), encoding="utf-8")

    config_path = tmp_path / "heartbeat_config.json"
    HeartbeatConfig(reflex_enabled=True).save(config_path)

    class FailingProvider(FakeProvider):
        def generate(self, prompt, *, system=None):
            raise RuntimeError("simulated LLM failure")

    failing_provider = FailingProvider()
    # Reflex (background-generative tier, #154) must see THIS instance so its
    # failure actually reaches the tick — override the file's default-FakeProvider
    # tier stand-in.
    monkeypatch.setattr(
        "brain.engines.heartbeat.build_tier_provider",
        lambda persona_dir, tier: failing_provider,
    )

    store = MemoryStore(":memory:")
    hm = HebbianMatrix(":memory:")
    try:
        store.create(
            Memory.create_new(
                content="s",
                memory_type="conversation",
                domain="us",
                emotions={"love": 8.0},
            )
        )
        # Pre-seed state so run_tick skips the first-tick-defer path and
        # actually runs reflex + decay this iteration.
        HeartbeatState.fresh("manual").save(tmp_path / "heartbeat_state.json")

        engine = HeartbeatEngine(
            store=store,
            hebbian=hm,
            provider=failing_provider,
            state_path=tmp_path / "heartbeat_state.json",
            config_path=config_path,
            dream_log_path=tmp_path / "dreams.log.jsonl",
            heartbeat_log_path=tmp_path / "heartbeats.log.jsonl",
            reflex_arcs_path=arcs_path,
            reflex_log_path=tmp_path / "reflex_log.json",
            reflex_default_arcs_path=DEFAULT_REFLEX_ARCS_PATH,
            persona_name="Nell",
            persona_system_prompt="You are Nell.",
        )
        with caplog.at_level(logging.WARNING, logger="brain.engines.heartbeat"):
            result = engine.run_tick(trigger="manual", dry_run=False)
        # Tick completed successfully despite reflex failure
        assert result.reflex_fired == ()
        # Warning was logged
        assert any("reflex tick raised" in r.message for r in caplog.records)
        # The rest of the tick still ran (the Hebbian pass reports its count)
        assert result.edges_pruned >= 0
    finally:
        store.close()
        hm.close()


def test_heartbeat_runs_research_when_enabled(tmp_path: Path) -> None:
    """Heartbeat fires research when interest is eligible + trigger signal present."""
    import json

    from brain.bridge.provider import FakeProvider
    from brain.engines.heartbeat import HeartbeatConfig, HeartbeatEngine, HeartbeatState
    from brain.memory.hebbian import HebbianMatrix
    from brain.memory.store import Memory, MemoryStore
    from brain.search.base import NoopWebSearcher

    interests_path = tmp_path / "interests.json"
    interests_path.write_text(
        json.dumps(
            {
                "version": 1,
                "interests": [
                    {
                        "id": "i1",
                        "topic": "marine bio",
                        "pull_score": 8.0,
                        "scope": "either",
                        "related_keywords": ["marine", "bio"],
                        "notes": "",
                        "first_seen": "2026-01-01T00:00:00Z",
                        "last_fed": "2026-01-01T00:00:00Z",
                        "last_researched_at": None,
                        "feed_count": 1,
                        "source_types": ["manual"],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    config_path = tmp_path / "heartbeat_config.json"
    HeartbeatConfig(
        reflex_enabled=False,
        research_enabled=True,
        research_days_since_human_min=1.5,
    ).save(config_path)

    from datetime import UTC, datetime, timedelta

    store = MemoryStore(":memory:")
    hm = HebbianMatrix(":memory:")
    try:
        old_mem = Memory.create_new(
            content="Hana and I talked long ago",
            memory_type="conversation",
            domain="us",
            emotions={},
        )
        store.create(old_mem)
        store._conn.execute(  # type: ignore[attr-defined]
            "UPDATE memories SET created_at = ? WHERE id = ?",
            ((datetime.now(UTC) - timedelta(days=3)).isoformat(), old_mem.id),
        )
        store._conn.commit()  # type: ignore[attr-defined]
        _user_wrote_days_ago(tmp_path, 3)

        HeartbeatState.fresh("manual").save(tmp_path / "heartbeat_state.json")

        engine = HeartbeatEngine(
            store=store,
            hebbian=hm,
            provider=FakeProvider(),
            state_path=tmp_path / "heartbeat_state.json",
            config_path=config_path,
            dream_log_path=tmp_path / "dreams.log.jsonl",
            heartbeat_log_path=tmp_path / "heartbeats.log.jsonl",
            reflex_arcs_path=tmp_path / "reflex_arcs.json",
            reflex_log_path=tmp_path / "reflex_log.json",
            reflex_default_arcs_path=DEFAULT_REFLEX_ARCS_PATH,
            searcher=NoopWebSearcher(),
            interests_path=interests_path,
            research_log_path=tmp_path / "research_log.json",
            default_interests_path=DEFAULT_INTERESTS_PATH,
            persona_name="Nell",
            persona_system_prompt="You are Nell.",
        )
        result = engine.run_tick(trigger="manual", dry_run=False)
        assert result.research_fired == "marine bio"
    finally:
        store.close()
        hm.close()


def test_heartbeat_research_gate_reads_the_configured_days_since_human_min(tmp_path: Path) -> None:
    """A persona's research_days_since_human_min reaches the research gate: the user last wrote 10 days ago, a 1000-day minimum."""
    from brain.search.base import NoopWebSearcher

    interests_path = tmp_path / "interests.json"
    interests_path.write_text(
        json.dumps(
            {
                "version": 1,
                "interests": [
                    {
                        "id": "i1",
                        "topic": "marine bio",
                        "pull_score": 8.0,
                        "scope": "either",
                        "related_keywords": ["marine", "bio"],
                        "notes": "",
                        "first_seen": "2026-01-01T00:00:00Z",
                        "last_fed": "2026-01-01T00:00:00Z",
                        "last_researched_at": None,
                        "feed_count": 1,
                        "source_types": ["manual"],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    config_path = tmp_path / "heartbeat_config.json"
    HeartbeatConfig(
        reflex_enabled=False, research_enabled=True, research_days_since_human_min=1000.0
    ).save(config_path)
    _user_wrote_days_ago(tmp_path, 10)

    store = MemoryStore(":memory:")
    hm = HebbianMatrix(":memory:")
    try:
        HeartbeatState.fresh("manual").save(tmp_path / "heartbeat_state.json")
        engine = HeartbeatEngine(
            store=store,
            hebbian=hm,
            provider=FakeProvider(),
            state_path=tmp_path / "heartbeat_state.json",
            config_path=config_path,
            dream_log_path=tmp_path / "dreams.log.jsonl",
            heartbeat_log_path=tmp_path / "heartbeats.log.jsonl",
            reflex_arcs_path=tmp_path / "reflex_arcs.json",
            reflex_log_path=tmp_path / "reflex_log.json",
            reflex_default_arcs_path=DEFAULT_REFLEX_ARCS_PATH,
            searcher=NoopWebSearcher(),
            interests_path=interests_path,
            research_log_path=tmp_path / "research_log.json",
            default_interests_path=DEFAULT_INTERESTS_PATH,
            persona_name="Nell",
            persona_system_prompt="You are Nell.",
        )
        result = engine.run_tick(trigger="manual", dry_run=False)
        assert result.research_fired is None
        assert result.research_gated_reason == "not_due"
    finally:
        store.close()
        hm.close()


def test_heartbeat_reflex_wins_tie_over_research(tmp_path: Path, emotion_engine_stub) -> None:
    """When both reflex and research eligible, reflex fires, research skipped."""
    _engine_reads_high_love(emotion_engine_stub)
    import json

    from brain.bridge.provider import FakeProvider
    from brain.engines.heartbeat import HeartbeatConfig, HeartbeatEngine, HeartbeatState
    from brain.memory.hebbian import HebbianMatrix
    from brain.memory.store import Memory, MemoryStore
    from brain.search.base import NoopWebSearcher

    arcs_path = tmp_path / "reflex_arcs.json"
    arcs_path.write_text(
        json.dumps(
            {
                "version": 1,
                "arcs": [
                    {
                        "name": "test_arc",
                        "description": "d",
                        "trigger": {"love": 5},
                        "days_since_human_min": 0,
                        "cooldown_hours": 1.0,
                        "action": "a",
                        "output_memory_type": "reflex_journal",
                        "prompt_template": "Hi.",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    interests_path = tmp_path / "interests.json"
    interests_path.write_text(
        json.dumps(
            {
                "version": 1,
                "interests": [
                    {
                        "id": "i1",
                        "topic": "marine bio",
                        "pull_score": 8.0,
                        "scope": "either",
                        "related_keywords": ["marine"],
                        "notes": "",
                        "first_seen": "2026-01-01T00:00:00Z",
                        "last_fed": "2026-01-01T00:00:00Z",
                        "last_researched_at": None,
                        "feed_count": 1,
                        "source_types": ["manual"],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    config_path = tmp_path / "heartbeat_config.json"
    HeartbeatConfig(
        reflex_enabled=True,
        research_enabled=True,
    ).save(config_path)

    store = MemoryStore(tmp_path / "memories.db")
    hm = HebbianMatrix(":memory:")
    try:
        store.create(
            Memory.create_new(
                content="s",
                memory_type="conversation",
                domain="us",
                emotions={"love": 8.0},
            )
        )
        HeartbeatState.fresh("manual").save(tmp_path / "heartbeat_state.json")

        engine = HeartbeatEngine(
            store=store,
            hebbian=hm,
            provider=FakeProvider(),
            state_path=tmp_path / "heartbeat_state.json",
            config_path=config_path,
            dream_log_path=tmp_path / "dreams.log.jsonl",
            heartbeat_log_path=tmp_path / "heartbeats.log.jsonl",
            reflex_arcs_path=arcs_path,
            reflex_log_path=tmp_path / "reflex_log.json",
            reflex_default_arcs_path=DEFAULT_REFLEX_ARCS_PATH,
            searcher=NoopWebSearcher(),
            interests_path=interests_path,
            research_log_path=tmp_path / "research_log.json",
            default_interests_path=DEFAULT_INTERESTS_PATH,
            persona_name="Nell",
            persona_system_prompt="You are Nell.",
        )
        result = engine.run_tick(trigger="manual", dry_run=False)
        assert result.reflex_fired == ("test_arc",)
        assert result.research_fired is None
        assert result.research_gated_reason == "reflex_won_tie"
    finally:
        store.close()
        hm.close()


def test_heartbeat_interest_bump_hook(tmp_path: Path) -> None:
    """Conversation memory with matching keyword bumps interest pull_score."""
    import json

    from brain.bridge.provider import FakeProvider
    from brain.engines._interests import InterestSet
    from brain.engines.heartbeat import HeartbeatConfig, HeartbeatEngine, HeartbeatState
    from brain.memory.hebbian import HebbianMatrix
    from brain.memory.store import Memory, MemoryStore
    from brain.search.base import NoopWebSearcher

    interests_path = tmp_path / "interests.json"
    interests_path.write_text(
        json.dumps(
            {
                "version": 1,
                "interests": [
                    {
                        "id": "i1",
                        "topic": "lispector",
                        "pull_score": 5.0,
                        "scope": "either",
                        "related_keywords": ["lispector", "clarice"],
                        "notes": "",
                        "first_seen": "2026-01-01T00:00:00Z",
                        "last_fed": "2026-01-01T00:00:00Z",
                        "last_researched_at": None,
                        "feed_count": 3,
                        "source_types": ["manual"],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    config_path = tmp_path / "heartbeat_config.json"
    HeartbeatConfig(
        reflex_enabled=False,
        research_enabled=False,
        interest_bump_per_match=0.5,
    ).save(config_path)

    from datetime import UTC, datetime, timedelta

    store = MemoryStore(":memory:")
    hm = HebbianMatrix(":memory:")
    try:
        # Backdate state.last_tick_at to 1h ago so the memory seeded "now"
        # qualifies as "conversation since last tick" for the ingestion hook.
        prior_state = HeartbeatState.fresh("manual")
        prior_state.last_tick_at = datetime.now(UTC) - timedelta(hours=1)
        prior_state.save(tmp_path / "heartbeat_state.json")

        mem = Memory.create_new(
            content="Hana sent me a passage about clarice lispector today",
            memory_type="fact",
            domain="brain",
            emotions={},
            tags=["auto_ingest", "conversation", "fact"],
            metadata={"source_summary": "conversation:sess-bump"},
        )
        # A minute before the tick: the bump's window ends at the tick's start (#887), and Windows' ~15 ms clock can
        # give a row made just before run_tick the same timestamp as the tick, which leaves it for the next tick.
        mem.created_at = datetime.now(UTC) - timedelta(minutes=1)
        store.create(mem)

        engine = HeartbeatEngine(
            store=store,
            hebbian=hm,
            provider=FakeProvider(),
            state_path=tmp_path / "heartbeat_state.json",
            config_path=config_path,
            dream_log_path=tmp_path / "dreams.log.jsonl",
            heartbeat_log_path=tmp_path / "heartbeats.log.jsonl",
            reflex_arcs_path=tmp_path / "reflex_arcs.json",
            reflex_log_path=tmp_path / "reflex_log.json",
            reflex_default_arcs_path=DEFAULT_REFLEX_ARCS_PATH,
            searcher=NoopWebSearcher(),
            interests_path=interests_path,
            research_log_path=tmp_path / "research_log.json",
            default_interests_path=DEFAULT_INTERESTS_PATH,
            persona_name="Nell",
            persona_system_prompt="You are Nell.",
        )
        result = engine.run_tick(trigger="manual", dry_run=False)
        assert result.interests_bumped == 1
        reloaded = InterestSet.load(interests_path, default_path=DEFAULT_INTERESTS_PATH)
        assert reloaded.interests[0].pull_score == 5.5
        assert reloaded.interests[0].feed_count == 4
    finally:
        store.close()
        hm.close()


def test_heartbeat_isolates_research_failure(
    tmp_path: Path, caplog, monkeypatch: pytest.MonkeyPatch, emotion_engine_stub
) -> None:
    """Research LLM failure is isolated — tick completes."""
    _engine_reads_high_love(emotion_engine_stub)
    import json
    import logging

    from brain.bridge.provider import FakeProvider
    from brain.engines.heartbeat import HeartbeatConfig, HeartbeatEngine, HeartbeatState
    from brain.memory.hebbian import HebbianMatrix
    from brain.memory.store import Memory, MemoryStore
    from brain.search.base import NoopWebSearcher

    interests_path = tmp_path / "interests.json"
    interests_path.write_text(
        json.dumps(
            {
                "version": 1,
                "interests": [
                    {
                        "id": "i1",
                        "topic": "t",
                        "pull_score": 8.0,
                        "scope": "either",
                        "related_keywords": ["t"],
                        "notes": "",
                        "first_seen": "2026-01-01T00:00:00Z",
                        "last_fed": "2026-01-01T00:00:00Z",
                        "last_researched_at": None,
                        "feed_count": 1,
                        "source_types": ["manual"],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    config_path = tmp_path / "heartbeat_config.json"
    HeartbeatConfig(reflex_enabled=False, research_enabled=True).save(config_path)

    class FailingProvider(FakeProvider):
        def generate(self, prompt, *, system=None):
            raise RuntimeError("simulated LLM failure")

    failing_provider = FailingProvider()
    # Research (background-generative tier, #154) must see THIS instance so
    # its failure actually reaches the tick — override the file's
    # default-FakeProvider tier stand-in.
    monkeypatch.setattr(
        "brain.engines.heartbeat.build_tier_provider",
        lambda persona_dir, tier: failing_provider,
    )

    store = MemoryStore(":memory:")
    hm = HebbianMatrix(":memory:")
    try:
        store.create(
            Memory.create_new(
                content="s",
                memory_type="conversation",
                domain="us",
                emotions={"love": 8.0},
            )
        )
        HeartbeatState.fresh("manual").save(tmp_path / "heartbeat_state.json")

        engine = HeartbeatEngine(
            store=store,
            hebbian=hm,
            provider=failing_provider,
            state_path=tmp_path / "heartbeat_state.json",
            config_path=config_path,
            dream_log_path=tmp_path / "dreams.log.jsonl",
            heartbeat_log_path=tmp_path / "heartbeats.log.jsonl",
            reflex_arcs_path=tmp_path / "reflex_arcs.json",
            reflex_log_path=tmp_path / "reflex_log.json",
            reflex_default_arcs_path=DEFAULT_REFLEX_ARCS_PATH,
            searcher=NoopWebSearcher(),
            interests_path=interests_path,
            research_log_path=tmp_path / "research_log.json",
            default_interests_path=DEFAULT_INTERESTS_PATH,
            persona_name="Nell",
            persona_system_prompt="You are Nell.",
        )
        with caplog.at_level(logging.WARNING, logger="brain.engines.heartbeat"):
            result = engine.run_tick(trigger="manual", dry_run=False)
        assert result.research_fired is None
        assert result.research_gated_reason == "research_raised"
        assert any("research tick raised" in r.message for r in caplog.records)
    finally:
        store.close()
        hm.close()


def test_heartbeat_memory_uses_persona_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """_emit_heartbeat_memory must render persona name into system prompt,
    not hardcode 'Nell'.
    """
    from brain.bridge.provider import FakeProvider
    from brain.engines.heartbeat import HeartbeatConfig, HeartbeatEngine, HeartbeatState
    from brain.memory.hebbian import HebbianMatrix
    from brain.memory.store import Memory, MemoryStore

    captured = {}

    class CapturingProvider(FakeProvider):
        def generate(self, prompt, *, system=None):
            captured["system"] = system
            return "HEARTBEAT: tended"

    capturing_provider = CapturingProvider()
    # _emit_heartbeat_memory (background-housekeeping tier, #154) must see
    # THIS instance so its captured system prompt is the one this test
    # inspects — override the file's default-FakeProvider tier stand-in.
    monkeypatch.setattr(
        "brain.engines.heartbeat.build_tier_provider",
        lambda persona_dir, tier: capturing_provider,
    )

    config_path = tmp_path / "heartbeat_config.json"
    HeartbeatConfig(
        reflex_enabled=False,
        research_enabled=False,
        emit_memory="always",
    ).save(config_path)

    store = MemoryStore(tmp_path / "memories.db")
    hm = HebbianMatrix(":memory:")
    try:
        store.create(
            Memory.create_new(
                content="s",
                memory_type="conversation",
                domain="us",
                emotions={"love": 5.0},
            )
        )
        prior = HeartbeatState.fresh("manual")
        prior.last_tick_at = datetime.now(UTC) - timedelta(hours=1)
        prior.save(tmp_path / "heartbeat_state.json")

        engine = HeartbeatEngine(
            store=store,
            hebbian=hm,
            provider=capturing_provider,
            state_path=tmp_path / "heartbeat_state.json",
            config_path=config_path,
            dream_log_path=tmp_path / "dreams.log.jsonl",
            heartbeat_log_path=tmp_path / "heartbeats.log.jsonl",
            persona_name="Iris",
            persona_system_prompt="You are Iris.",
        )
        engine.run_tick(trigger="manual", dry_run=False)

        assert captured.get("system") is not None
        assert "Iris" in captured["system"]
        assert "Nell" not in captured["system"]
    finally:
        store.close()
        hm.close()


def test_emit_heartbeat_memory_resolves_haiku_via_the_tier_accessor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C6/C7 (oracle able to fail + honest usage-log label): _emit_heartbeat_memory
    is background-housekeeping tier (#154, a real Sonnet->Haiku change, not
    routing-only) — the persisted memory's metadata.provider must name Haiku,
    not whatever model the persona's OWN persona_config.json specifies for its
    (Sonnet) interactive-chat/background-generative tiers.

    Oracle: this test calls through the REAL model-tier accessor (not a
    monkeypatched stand-in) against a persona_dir with a real
    persona_config.json pinning provider="claude-cli", model="sonnet" — so it
    fails against the pre-#154-completion source (which reused self.provider,
    i.e. whatever model the engine was constructed with) and passes only once
    _emit_heartbeat_memory routes through build_tier_provider(...,
    TIER_BACKGROUND_HOUSEKEEPING). Does not call .generate() for real —
    monkeypatches ClaudeCliProvider.generate directly (construction-only
    assertion, mirrors test_model_tier.py's RTS style) so no subprocess spawns.
    """
    from brain.bridge.model_tier import build_tier_provider as _real_build_tier_provider
    from brain.bridge.provider import ClaudeCliProvider

    # This test is specifically ABOUT the real tier-routing mechanism (the
    # whole point of the C6/C7 oracle) — undo the file's default autouse
    # FakeProvider stand-in (see _safe_tier_provider_default above) so the
    # REAL build_tier_provider (and hence the real haiku job model) runs.
    monkeypatch.setattr("brain.engines.heartbeat.build_tier_provider", _real_build_tier_provider)
    monkeypatch.setattr(ClaudeCliProvider, "generate", lambda self, *a, **k: "HEARTBEAT: tended")

    persona_dir = tmp_path / "persona"
    persona_dir.mkdir()
    (persona_dir / "persona_config.json").write_text(
        '{"provider": "claude-cli", "model": "sonnet"}'
    )

    store = MemoryStore(persona_dir / "memories.db")
    hm = HebbianMatrix(":memory:")
    try:
        store.create(
            Memory.create_new(
                content="s", memory_type="conversation", domain="us", emotions={"love": 5.0}
            )
        )
        HeartbeatConfig(
            reflex_enabled=False, research_enabled=False, emit_memory="always"
        ).save(persona_dir / "heartbeat_config.json")
        prior = HeartbeatState.fresh("manual")
        prior.last_tick_at = datetime.now(UTC) - timedelta(hours=1)
        prior.save(persona_dir / "heartbeat_state.json")

        engine = HeartbeatEngine(
            store=store,
            hebbian=hm,
            provider=FakeProvider(),  # the AMBIENT (Sonnet-tier) provider — must NOT be used here
            state_path=persona_dir / "heartbeat_state.json",
            config_path=persona_dir / "heartbeat_config.json",
            dream_log_path=persona_dir / "dreams.log.jsonl",
            heartbeat_log_path=persona_dir / "heartbeats.log.jsonl",
            interests_path=persona_dir / "interests.json",
            research_log_path=persona_dir / "research_log.json",
            default_interests_path=DEFAULT_INTERESTS_PATH,
            persona_name="Nell",
            persona_system_prompt="You are Nell.",
        )
        import json as _json

        (persona_dir / "interests.json").write_text(
            _json.dumps({"version": 1, "interests": []}), encoding="utf-8"
        )

        result = engine.run_tick(trigger="manual", dry_run=False)
        assert result.heartbeat_memory_id is not None

        from brain.memory.pending import PendingQueue

        queue = PendingQueue(persona_dir)
        candidates = queue.read_recent("heartbeat", limit=1)
        assert len(candidates) == 1
        assert candidates[0].metadata.get("provider") == "claude-cli:haiku"
    finally:
        store.close()
        hm.close()


def test_heartbeat_engine_empty_persona_raises() -> None:
    """HeartbeatEngine must reject empty persona_name / persona_system_prompt
    to force callers to be explicit rather than silently get defaults.
    """
    from pathlib import Path as _Path

    import pytest

    from brain.bridge.provider import FakeProvider
    from brain.engines.heartbeat import HeartbeatEngine
    from brain.memory.hebbian import HebbianMatrix
    from brain.memory.store import MemoryStore

    store = MemoryStore(":memory:")
    hm = HebbianMatrix(":memory:")
    try:
        with pytest.raises(ValueError, match="persona_name"):
            HeartbeatEngine(
                store=store,
                hebbian=hm,
                provider=FakeProvider(),
                state_path=_Path("/tmp/a"),
                config_path=_Path("/tmp/b"),
                dream_log_path=_Path("/tmp/c"),
                heartbeat_log_path=_Path("/tmp/d"),
                # persona_name omitted → should raise
            )
    finally:
        store.close()
        hm.close()


def test_heartbeat_config_save_is_atomic(tmp_path: Path) -> None:
    """HeartbeatConfig.save must use .new + os.replace so a crash mid-write
    leaves either the old valid file or the new valid file — never a
    partial write. Corruption would silently revert to defaults on reload,
    losing user-tuned values.
    """
    path = tmp_path / "cfg.json"
    HeartbeatConfig(dream_every_hours=12.0, reflex_enabled=False).save(path)
    assert path.exists()
    # per-save temp files (*.new) must not linger after save
    assert not list(path.parent.glob("*.new"))
    # Reloads cleanly with tuned values preserved
    loaded = HeartbeatConfig.load(path)
    assert loaded.dream_every_hours == 12.0
    assert loaded.reflex_enabled is False


# ---- Phase 2a T6: _try_run_growth + heartbeat tick wiring ----


def test_heartbeat_run_tick_calls_growth_after_research(tmp_path: Path) -> None:
    """Growth tick fires when due; heartbeat reports the count."""
    from unittest.mock import patch

    from brain.emotion import vocabulary

    vocabulary.set_bridge_owner(True)  # the heartbeat of the bridge, the owner: only it adds a name (tests/conftest.py restores the flag)

    from brain.engines.heartbeat import HeartbeatEngine
    from brain.memory.hebbian import HebbianMatrix
    from brain.memory.store import MemoryStore

    persona_dir = tmp_path / "persona"
    persona_dir.mkdir()
    # Seed a vocabulary so the scheduler has somewhere to write.
    (persona_dir / "emotion_vocabulary.json").write_text(
        json.dumps({"version": 1, "emotions": []}), encoding="utf-8"
    )

    store = MemoryStore(":memory:")
    hebbian = HebbianMatrix(":memory:")
    try:
        engine = HeartbeatEngine(
            store=store,
            hebbian=hebbian,
            provider=FakeProvider(),
            state_path=persona_dir / "heartbeat_state.json",
            config_path=persona_dir / "heartbeat_config.json",
            dream_log_path=persona_dir / "dreams.log.jsonl",
            heartbeat_log_path=persona_dir / "heartbeats.log.jsonl",
            interests_path=persona_dir / "interests.json",
            research_log_path=persona_dir / "research_log.json",
            default_interests_path=DEFAULT_INTERESTS_PATH,
            persona_name="test",
            persona_system_prompt="You are test.",
        )

        # First tick — initializes state, defers all work.
        engine.run_tick(trigger="open")

        # Force last_growth_at older than 168h so growth is due.
        from brain.engines.heartbeat import HeartbeatState

        state = HeartbeatState.load(persona_dir / "heartbeat_state.json")
        assert state is not None
        old = datetime.now(UTC) - timedelta(hours=200)
        state.last_growth_at = old
        state.last_tick_at = old
        state.save(persona_dir / "heartbeat_state.json")

        # Inject a fake crystallizer that returns one proposal.
        from brain.growth.proposal import EmotionProposal

        proposal = EmotionProposal(
            name="lingering",
            description="x",
            decay_half_life_days=None,
            evidence_memory_ids=(),
            score=0.5,
            relational_context=None,
        )
        with patch(
            "brain.growth.scheduler.crystallize_vocabulary",
            return_value=[proposal],
        ):
            result = engine.run_tick(trigger="manual")

        assert result.growth_emotions_added == 1

        # Audit log entry has growth sub-object
        log_lines = (persona_dir / "heartbeats.log.jsonl").read_text(encoding="utf-8").splitlines()
        last_entry = json.loads(log_lines[-1])
        assert "growth" in last_entry
        assert last_entry["growth"]["enabled"] is True
        assert last_entry["growth"]["ran"] is True
        assert last_entry["growth"]["emotions_added"] == 1
    finally:
        store.close()
        hebbian.close()


def test_heartbeat_growth_disabled_skips_growth_tick(tmp_path: Path) -> None:
    """growth_enabled=False short-circuits before scheduler runs."""
    persona_dir = tmp_path / "persona"
    persona_dir.mkdir()
    cfg_path = persona_dir / "heartbeat_config.json"
    cfg_path.write_text(json.dumps({"growth_enabled": False}), encoding="utf-8")

    from brain.engines.heartbeat import HeartbeatEngine, HeartbeatState
    from brain.memory.hebbian import HebbianMatrix
    from brain.memory.store import MemoryStore

    store = MemoryStore(":memory:")
    hebbian = HebbianMatrix(":memory:")
    try:
        engine = HeartbeatEngine(
            store=store,
            hebbian=hebbian,
            provider=FakeProvider(),
            state_path=persona_dir / "heartbeat_state.json",
            config_path=cfg_path,
            dream_log_path=persona_dir / "dreams.log.jsonl",
            heartbeat_log_path=persona_dir / "heartbeats.log.jsonl",
            interests_path=persona_dir / "interests.json",
            research_log_path=persona_dir / "research_log.json",
            default_interests_path=DEFAULT_INTERESTS_PATH,
            persona_name="test",
            persona_system_prompt="You are test.",
        )
        engine.run_tick(trigger="open")  # init
        # Push state back so growth would otherwise be due.
        s = HeartbeatState.load(persona_dir / "heartbeat_state.json")
        assert s is not None
        s.last_growth_at = datetime.now(UTC) - timedelta(hours=200)
        s.last_tick_at = datetime.now(UTC) - timedelta(hours=200)
        s.save(persona_dir / "heartbeat_state.json")

        result = engine.run_tick(trigger="manual")
        assert result.growth_emotions_added == 0

        # Hardening: audit log must record growth.enabled=False so a forensic
        # reader can distinguish "disabled" from "not due" from "no persona dir".
        audit_lines = (
            (persona_dir / "heartbeats.log.jsonl").read_text(encoding="utf-8").splitlines()
        )
        last_audit = json.loads(audit_lines[-1])
        assert last_audit["growth"]["enabled"] is False
        assert last_audit["growth"]["ran"] is False
        assert last_audit["growth"]["emotions_added"] == 0
    finally:
        store.close()
        hebbian.close()


def test_heartbeat_growth_not_due_returns_zero(tmp_path: Path) -> None:
    """Within growth_every_hours window, growth tick returns zero."""
    persona_dir = tmp_path / "persona"
    persona_dir.mkdir()

    from brain.engines.heartbeat import HeartbeatEngine
    from brain.memory.hebbian import HebbianMatrix
    from brain.memory.store import MemoryStore

    store = MemoryStore(":memory:")
    hebbian = HebbianMatrix(":memory:")
    try:
        engine = HeartbeatEngine(
            store=store,
            hebbian=hebbian,
            provider=FakeProvider(),
            state_path=persona_dir / "heartbeat_state.json",
            config_path=persona_dir / "heartbeat_config.json",
            dream_log_path=persona_dir / "dreams.log.jsonl",
            heartbeat_log_path=persona_dir / "heartbeats.log.jsonl",
            interests_path=persona_dir / "interests.json",
            research_log_path=persona_dir / "research_log.json",
            default_interests_path=DEFAULT_INTERESTS_PATH,
            persona_name="test",
            persona_system_prompt="You are test.",
        )
        engine.run_tick(trigger="open")  # init
        result = engine.run_tick(trigger="manual")  # not 168h later
        assert result.growth_emotions_added == 0
    finally:
        store.close()
        hebbian.close()


def test_heartbeat_growth_fault_isolated(tmp_path: Path) -> None:
    """If the growth tick raises, heartbeat continues — count is 0."""
    persona_dir = tmp_path / "persona"
    persona_dir.mkdir()

    from unittest.mock import patch

    from brain.engines.heartbeat import HeartbeatEngine, HeartbeatState
    from brain.memory.hebbian import HebbianMatrix
    from brain.memory.store import MemoryStore

    store = MemoryStore(":memory:")
    hebbian = HebbianMatrix(":memory:")
    try:
        engine = HeartbeatEngine(
            store=store,
            hebbian=hebbian,
            provider=FakeProvider(),
            state_path=persona_dir / "heartbeat_state.json",
            config_path=persona_dir / "heartbeat_config.json",
            dream_log_path=persona_dir / "dreams.log.jsonl",
            heartbeat_log_path=persona_dir / "heartbeats.log.jsonl",
            interests_path=persona_dir / "interests.json",
            research_log_path=persona_dir / "research_log.json",
            default_interests_path=DEFAULT_INTERESTS_PATH,
            persona_name="test",
            persona_system_prompt="You are test.",
        )
        engine.run_tick(trigger="open")
        s = HeartbeatState.load(persona_dir / "heartbeat_state.json")
        assert s is not None
        s.last_growth_at = datetime.now(UTC) - timedelta(hours=200)
        s.last_tick_at = datetime.now(UTC) - timedelta(hours=200)
        s.save(persona_dir / "heartbeat_state.json")

        with patch(
            "brain.growth.scheduler.run_growth_tick",
            side_effect=RuntimeError("simulated crash"),
        ):
            result = engine.run_tick(trigger="manual")
        assert result.growth_emotions_added == 0
        # Heartbeat tick still completed
        assert not result.initialized
    finally:
        store.close()
        hebbian.close()


# ---- Task 9: json_io HEAL wiring for HeartbeatConfig + HeartbeatState ----


def test_heartbeat_config_load_corrupt_file_quarantines_and_resets(tmp_path: Path) -> None:
    """Corrupt heartbeat_config.json → defaults returned + quarantine file present."""
    path = tmp_path / "heartbeat_config.json"
    path.write_text("{corrupt json{{", encoding="utf-8")

    cfg, anomaly = HeartbeatConfig._load_internal_with_anomaly(path)

    assert cfg.dream_every_hours == 24.0
    assert cfg.emit_memory == "conditional"
    assert anomaly is not None
    assert anomaly.kind == "json_parse_error"
    # no persona folder is passed yet (#838 5.1): nothing is kept aside, and nothing beside the file
    assert not list(tmp_path.glob("heartbeat_config.json.corrupt-*")) and not (tmp_path / "damaged_files").exists()


def test_heartbeat_config_load_corrupt_file_restores_from_bak(tmp_path: Path) -> None:
    """Valid .bak1 + corrupt live heartbeat_config.json → .bak1 content returned."""
    path = tmp_path / "heartbeat_config.json"
    bak1 = tmp_path / "heartbeat_config.json.bak1"
    bak1.write_text(
        json.dumps({"dream_every_hours": 6.0, "emit_memory": "always"}), encoding="utf-8"
    )
    path.write_text("{corrupt", encoding="utf-8")

    cfg, anomaly = HeartbeatConfig._load_internal_with_anomaly(path)

    assert cfg.dream_every_hours == 6.0
    assert cfg.emit_memory == "always"
    assert anomaly is not None
    assert "bak1" in anomaly.action


def test_heartbeat_state_load_corrupt_file_quarantines_and_resets(tmp_path: Path, caplog) -> None:
    """Corrupt heartbeat_state.json → None returned + quarantine file present; the public `load` returns None
    too and logs the anomaly."""
    path = tmp_path / "heartbeat_state.json"
    path.write_text("{corrupt json{{", encoding="utf-8")

    state, anomaly = HeartbeatState.load_with_anomaly(path)

    assert state is None
    assert anomaly is not None
    assert anomaly.kind == "json_parse_error"
    assert not list(tmp_path.glob("heartbeat_state.json.corrupt-*")) and not (tmp_path / "damaged_files").exists()  # as above

    public = tmp_path / "public" / "heartbeat_state.json"
    public.parent.mkdir()
    public.write_text("not json", encoding="utf-8")
    with caplog.at_level("WARNING"):
        assert HeartbeatState.load(public) is None
    assert any("HeartbeatState anomaly detected" in r.getMessage() for r in caplog.records)


def test_heartbeat_state_load_corrupt_file_restores_from_bak(tmp_path: Path) -> None:
    """Valid .bak1 + corrupt live heartbeat_state.json → .bak1 content returned."""
    path = tmp_path / "heartbeat_state.json"
    bak1 = tmp_path / "heartbeat_state.json.bak1"
    valid_state = {
        "last_tick_at": "2026-04-25T10:00:00Z",
        "last_dream_at": "2026-04-25T10:00:00Z",
        "last_research_at": "2026-04-25T10:00:00Z",
        "last_growth_at": "2026-04-25T10:00:00Z",
        "tick_count": 3,
        "last_trigger": "open",
    }
    bak1.write_text(json.dumps(valid_state), encoding="utf-8")
    path.write_text("{corrupt", encoding="utf-8")

    state, anomaly = HeartbeatState.load_with_anomaly(path)

    assert state is not None
    assert state.tick_count == 3
    assert state.last_trigger == "open"
    assert anomaly is not None
    assert "bak1" in anomaly.action


# ---- Task 12: anomaly aggregation in heartbeat tick ----


def test_heartbeat_audit_log_anomalies_field_always_present(live_engine: HeartbeatEngine) -> None:
    """Every audit entry has 'anomalies' key (empty list on clean tick)."""
    _seed_conversation(live_engine.store, "seed")
    live_engine.run_tick(trigger="open")  # init tick
    live_engine.run_tick(trigger="close")  # real tick

    lines = live_engine.heartbeat_log_path.read_text().strip().splitlines()
    for line in lines:
        entry = json.loads(line)
        assert "anomalies" in entry, f"Missing 'anomalies' key in audit entry: {entry}"
        assert isinstance(entry["anomalies"], list)
    # Clean tick: anomalies should be empty
    tick_entry = json.loads(lines[-1])
    assert tick_entry["anomalies"] == []
    assert "pending_alarms_count" in tick_entry
    assert tick_entry["pending_alarms_count"] == 0


def test_heartbeat_corrupt_state_file_self_heals_and_records(tmp_path: Path) -> None:
    """Corrupting heartbeat_state.json triggers heal + anomaly entry in audit log + result."""
    store = MemoryStore(":memory:")
    hebbian = HebbianMatrix(":memory:")
    try:
        engine = HeartbeatEngine(
            store=store,
            hebbian=hebbian,
            provider=FakeProvider(),
            state_path=tmp_path / "heartbeat_state.json",
            config_path=tmp_path / "heartbeat_config.json",
            dream_log_path=tmp_path / "dreams.log.jsonl",
            heartbeat_log_path=tmp_path / "heartbeats.log.jsonl",
            persona_name="Nell",
            persona_system_prompt="You are Nell.",
        )
        # Corrupt the state file — will trigger load_with_anomaly to return an anomaly
        state_path = tmp_path / "heartbeat_state.json"
        # Write a valid state first so the file exists
        HeartbeatState.fresh("manual").save(state_path)
        # Now corrupt it
        state_path.write_text("{corrupt json{{{", encoding="utf-8")

        result = engine.run_tick(trigger="manual")
        # Corrupt state → engine treats as first-tick (initialized=True)
        # and should record the anomaly
        assert result.initialized is True
        # The anomaly should be in the result
        assert len(result.anomalies) >= 1
        anomaly_kinds = [a.kind for a in result.anomalies]
        assert "json_parse_error" in anomaly_kinds

        # The alarm log has the repair once: the read's own row, and the tick's row leaves it out (B5Q3)
        entries = [json.loads(line) for line in engine.heartbeat_log_path.read_text().strip().splitlines()]
        rowed = [a["kind"] for entry in entries for a in entry["anomalies"]]
        assert rowed == ["json_parse_error"]
        assert entries[-1]["anomalies"] == []
    finally:
        store.close()
        hebbian.close()


def test_heartbeat_multi_anomaly_tick_triggers_walk(tmp_path: Path) -> None:
    """>=2 anomalies trigger cross-file walk; merged into audit entry."""
    persona_dir = tmp_path / "persona"
    persona_dir.mkdir()

    store = MemoryStore(":memory:")
    hebbian = HebbianMatrix(":memory:")
    try:
        engine = HeartbeatEngine(
            store=store,
            hebbian=hebbian,
            provider=FakeProvider(),
            state_path=persona_dir / "heartbeat_state.json",
            config_path=persona_dir / "heartbeat_config.json",
            dream_log_path=persona_dir / "dreams.log.jsonl",
            heartbeat_log_path=persona_dir / "heartbeats.log.jsonl",
            persona_name="Nell",
            persona_system_prompt="You are Nell.",
        )
        # Corrupt BOTH config and state to generate 2 anomalies
        (persona_dir / "heartbeat_config.json").write_text("{bad json{", encoding="utf-8")
        (persona_dir / "heartbeat_state.json").write_text("{bad state{", encoding="utf-8")

        from unittest.mock import patch

        walk_calls = []

        def fake_walk(d: Path) -> list:
            walk_calls.append(d)
            return []

        with patch("brain.engines.heartbeat.walk_persona", side_effect=fake_walk):
            result = engine.run_tick(trigger="manual")

        # walk_persona must have been called because we had >=2 anomalies
        assert len(walk_calls) >= 1
        # Result should have >=2 anomalies
        assert len(result.anomalies) >= 2
    finally:
        store.close()
        hebbian.close()


def test_heartbeat_alarm_increments_pending_alarms_count(tmp_path: Path) -> None:
    """An identity-file reset_to_default → pending_alarms_count >= 1."""
    from datetime import UTC, datetime
    from unittest.mock import patch

    from brain.health.anomaly import AlarmEntry

    persona_dir = tmp_path / "persona"
    persona_dir.mkdir()

    store = MemoryStore(":memory:")
    hebbian = HebbianMatrix(":memory:")
    try:
        engine = HeartbeatEngine(
            store=store,
            hebbian=hebbian,
            provider=FakeProvider(),
            state_path=persona_dir / "heartbeat_state.json",
            config_path=persona_dir / "heartbeat_config.json",
            dream_log_path=persona_dir / "dreams.log.jsonl",
            heartbeat_log_path=persona_dir / "heartbeats.log.jsonl",
            persona_name="Nell",
            persona_system_prompt="You are Nell.",
        )

        # Patch compute_pending_alarms to return one alarm (simulates an
        # identity-file reset_to_default becoming a pending alarm entry).
        alarm = AlarmEntry(
            file="emotion_vocabulary.json",
            kind="json_parse_error",
            first_seen_at=datetime.now(UTC),
            occurrences_in_window=1,
        )
        with patch("brain.engines.heartbeat.compute_pending_alarms", return_value=[alarm]):
            result = engine.run_tick(trigger="manual")

        assert result.pending_alarms_count >= 1
        # Audit log also has pending_alarms_count >= 1
        log_lines = engine.heartbeat_log_path.read_text().strip().splitlines()
        entry = json.loads(log_lines[-1])
        assert entry["pending_alarms_count"] >= 1
    finally:
        store.close()
        hebbian.close()


# ---- F3: growth-tick-internal anomalies surface in heartbeat audit log ----


def test_heartbeat_growth_anomaly_surfaces_in_audit_log(tmp_path: Path) -> None:
    """When growth tick reads a corrupt vocabulary file, the anomaly appears
    in the heartbeat audit log + HeartbeatResult.anomalies — not just logged
    as a warning inside growth.

    Followup F3 from the brain-health module.
    """
    from brain.emotion import vocabulary

    vocabulary.set_bridge_owner(True)  # the heartbeat of the bridge, the owner: only it heals her file (tests/conftest.py restores the flag)
    persona_dir = tmp_path / "persona"
    persona_dir.mkdir()

    # Seed an empty interests file so growth has a persona dir to work with.
    (persona_dir / "interests.json").write_text(
        json.dumps({"version": 1, "interests": []}), encoding="utf-8"
    )

    store = MemoryStore(":memory:")
    hebbian = HebbianMatrix(":memory:")
    try:
        engine = HeartbeatEngine(
            store=store,
            hebbian=hebbian,
            provider=FakeProvider(),
            state_path=persona_dir / "heartbeat_state.json",
            config_path=persona_dir / "heartbeat_config.json",
            dream_log_path=persona_dir / "dreams.log.jsonl",
            heartbeat_log_path=persona_dir / "heartbeats.log.jsonl",
            interests_path=persona_dir / "interests.json",
            research_log_path=persona_dir / "research_log.json",
            default_interests_path=DEFAULT_INTERESTS_PATH,
            persona_name="test",
            persona_system_prompt="You are test.",
        )

        # First tick initializes state — work deferred (first-tick semantics).
        engine.run_tick(trigger="open")

        # Force last_growth_at older than growth_every_hours so growth fires.
        from brain.engines.heartbeat import HeartbeatState

        s = HeartbeatState.load(persona_dir / "heartbeat_state.json")
        assert s is not None
        s.last_growth_at = datetime.now(UTC) - timedelta(hours=200)
        s.last_tick_at = datetime.now(UTC) - timedelta(hours=200)
        s.save(persona_dir / "heartbeat_state.json")

        # Corrupt vocab file (no .bak → reset_to_default fires inside growth).
        (persona_dir / "emotion_vocabulary.json").write_text("{not json", encoding="utf-8")

        # Second tick runs growth. _read_current_vocabulary_names detects the
        # corruption, heals it, and the anomaly is appended to tick_anomalies
        # via the F3 wiring.
        result = engine.run_tick(trigger="manual")

        # The anomaly from inside growth surfaces in the result + audit log.
        vocab_anomalies = [a for a in result.anomalies if a.file == "emotion_vocabulary.json"]
        assert len(vocab_anomalies) >= 1
        assert vocab_anomalies[0].action == "reset_to_default"

        # The alarm log has it once: the read's own row, and the tick's row leaves it out (B5Q3).
        log_lines = (persona_dir / "heartbeats.log.jsonl").read_text().strip().splitlines()
        rowed = [a["file"] for line in log_lines for a in json.loads(line)["anomalies"]]
        assert rowed == ["emotion_vocabulary.json"]
    finally:
        store.close()
        hebbian.close()


# ---------------------------------------------------------------------------
# SP-2 daemon_state integration tests
# ---------------------------------------------------------------------------


def _make_engine_with_persona_dir(tmp_path: Path) -> tuple[HeartbeatEngine, Path]:
    """Build a HeartbeatEngine wired to tmp_path as persona_dir.

    Persona_dir is passed via interests_path.parent so the engine knows where
    to write daemon_state.json.
    """
    interests_path = tmp_path / "interests.json"
    interests_path.write_text(json.dumps({"version": 1, "interests": []}), encoding="utf-8")
    # On-disk store so store.persona_dir == tmp_path (matches the persona_dir the
    # in-tick consolidation gate + daemon_state writes use); gated candidates
    # land in tmp_path's pending queue, not the CWD.
    store = MemoryStore(tmp_path / "memories.db")
    hm = HebbianMatrix(":memory:")
    engine = HeartbeatEngine(
        store=store,
        hebbian=hm,
        provider=FakeProvider(),
        state_path=tmp_path / "heartbeat_state.json",
        config_path=tmp_path / "heartbeat_config.json",
        dream_log_path=tmp_path / "dreams.log.jsonl",
        heartbeat_log_path=tmp_path / "heartbeats.log.jsonl",
        interests_path=interests_path,
        research_log_path=tmp_path / "research_log.json",
        default_interests_path=DEFAULT_INTERESTS_PATH,
        persona_name="Nell",
        persona_system_prompt="You are Nell.",
    )
    return engine, tmp_path


def test_daemon_state_heartbeat_entry_written_after_tick(tmp_path: Path) -> None:
    """After any non-init tick, daemon_state.json has a last_heartbeat entry."""
    from brain.engines.daemon_state import load_daemon_state

    engine, persona_dir = _make_engine_with_persona_dir(tmp_path)
    try:
        store = engine.store
        store.create(
            Memory.create_new(
                content="seed memory",
                memory_type="conversation",
                domain="us",
                emotions={"love": 8.0},
            )
        )
        engine.run_tick(trigger="open")  # init tick
        engine.run_tick(trigger="close")  # real tick

        state, anomaly = load_daemon_state(persona_dir)
        assert anomaly is None
        assert state.last_heartbeat is not None
        assert state.last_heartbeat.theme == "heartbeat tick"
    finally:
        engine.store.close()
        engine.hebbian.close()


def test_daemon_state_dream_entry_written_when_dream_fires(tmp_path: Path) -> None:
    """When a dream fires, daemon_state.json has last_dream populated.

    Regression fixed: _write_daemon_state_for_dream now reads the just-fired
    dream from the pending queue (where gated candidates live), not memories.db.
    """
    from brain.engines.daemon_state import load_daemon_state

    engine, persona_dir = _make_engine_with_persona_dir(tmp_path)
    try:
        store = engine.store
        store.create(
            Memory.create_new(
                content="a vivid conversation memory about the world",
                memory_type="conversation",
                domain="us",
                emotions={"love": 9.0, "emergence": 8.0},
                importance=9.0,
            )
        )
        HeartbeatConfig(dream_every_hours=0.001, emit_memory="never").save(engine.config_path)
        engine.run_tick(trigger="open")  # init
        state_obj = HeartbeatState.load(engine.state_path)
        assert state_obj is not None
        state_obj.last_dream_at = state_obj.last_dream_at - timedelta(hours=1)
        state_obj.save(engine.state_path)

        result = engine.run_tick(trigger="close")
        # dream_id must not be None: the seed is in the store, the time gate
        # (dream_every_hours=0.001, last_dream_at backdated 1h) is met, and
        # select_seed is deterministic (no randomness). A None here means the
        # heartbeat→dream wiring is broken — that is the regression we want to
        # catch, not skip.
        assert result.dream_id is not None, (
            f"dream should have fired but got dream_gated_reason={result.dream_gated_reason!r}"
        )

        daemon_state, anomaly = load_daemon_state(persona_dir)
        assert anomaly is None
        assert daemon_state.last_dream is not None
        assert daemon_state.last_dream.dominant_emotion != ""
    finally:
        engine.store.close()
        engine.hebbian.close()


def test_writing_down_a_stored_dream_is_not_a_recall(tmp_path: Path, monkeypatch) -> None:
    """A dream already in the memory store is read from there for daemon_state.json. That read is the brain's own
    bookkeeping: it must not count as her remembering the dream (#559)."""
    from brain.engines.daemon_state import load_daemon_state

    engine, persona_dir = _make_engine_with_persona_dir(tmp_path)
    try:
        dream = Memory.create_new(
            content="DREAM: a tide that comes in twice", memory_type="dream", domain="us", emotions={"awe": 6.0}
        )
        engine.store.create(dream)
        HeartbeatConfig(dream_every_hours=0.001, emit_memory="never").save(engine.config_path)
        engine.run_tick(trigger="open")  # init
        state = HeartbeatState.load(engine.state_path)
        assert state is not None
        state.last_dream_at -= timedelta(hours=1)
        state.save(engine.state_path)
        before = engine.store.get(dream.id, bump=False)
        monkeypatch.setattr(engine, "_try_fire_dream", lambda: dream.id)

        assert engine.run_tick(trigger="close").dream_id == dream.id

        daemon_state, _ = load_daemon_state(persona_dir)
        assert daemon_state.last_dream is not None
        assert daemon_state.last_dream.summary.startswith("DREAM: a tide")
        after = engine.store.get(dream.id, bump=False)
        assert (after.recall_count, after.last_accessed_at) == (before.recall_count, before.last_accessed_at)
    finally:
        engine.store.close()
        engine.hebbian.close()


def test_daemon_state_reflex_entry_written_when_reflex_fires(tmp_path: Path, emotion_engine_stub) -> None:
    """When a reflex arc fires, daemon_state.json has last_reflex with trigger set."""
    _engine_reads_high_love(emotion_engine_stub)
    from brain.engines.daemon_state import load_daemon_state

    arcs_path = tmp_path / "reflex_arcs.json"
    arc = {
        "name": "love_arc",
        "description": "d",
        "trigger": {"love": 5},
        "days_since_human_min": 0,
        "cooldown_hours": 1.0,
        "action": "a",
        "output_memory_type": "reflex_journal",
        "prompt_template": "Hi {persona_name}.",
    }
    arcs_path.write_text(json.dumps({"version": 1, "arcs": [arc]}), encoding="utf-8")

    interests_path = tmp_path / "interests.json"
    interests_path.write_text(json.dumps({"version": 1, "interests": []}), encoding="utf-8")
    HeartbeatConfig(reflex_enabled=True).save(tmp_path / "heartbeat_config.json")

    store = MemoryStore(tmp_path / "memories.db")
    hm = HebbianMatrix(":memory:")
    try:
        store.create(
            Memory.create_new(
                content="seed",
                memory_type="conversation",
                domain="us",
                emotions={"love": 8.0},
            )
        )
        # Pre-seed state to skip init-defer path.
        HeartbeatState.fresh("manual").save(tmp_path / "heartbeat_state.json")

        engine = HeartbeatEngine(
            store=store,
            hebbian=hm,
            provider=FakeProvider(),
            state_path=tmp_path / "heartbeat_state.json",
            config_path=tmp_path / "heartbeat_config.json",
            dream_log_path=tmp_path / "dreams.log.jsonl",
            heartbeat_log_path=tmp_path / "heartbeats.log.jsonl",
            reflex_arcs_path=arcs_path,
            reflex_log_path=tmp_path / "reflex_log.json",
            reflex_default_arcs_path=DEFAULT_REFLEX_ARCS_PATH,
            interests_path=interests_path,
            research_log_path=tmp_path / "research_log.json",
            default_interests_path=DEFAULT_INTERESTS_PATH,
            persona_name="Nell",
            persona_system_prompt="You are Nell.",
        )
        result = engine.run_tick(trigger="manual")
        assert result.reflex_fired == ("love_arc",)

        daemon_state, anomaly = load_daemon_state(tmp_path)
        assert anomaly is None
        assert daemon_state.last_reflex is not None
        assert daemon_state.last_reflex.trigger == "love_arc"
    finally:
        store.close()
        hm.close()


def test_daemon_state_dry_run_does_not_write_file(tmp_path: Path) -> None:
    """dry_run=True prevents daemon_state.json from being written."""
    engine, persona_dir = _make_engine_with_persona_dir(tmp_path)
    try:
        store = engine.store
        store.create(
            Memory.create_new(
                content="seed",
                memory_type="conversation",
                domain="us",
                emotions={"love": 7.0},
            )
        )
        engine.run_tick(trigger="manual", dry_run=True)
        assert not (persona_dir / "daemon_state.json").exists()
    finally:
        engine.store.close()
        engine.hebbian.close()


def test_daemon_state_writer_error_is_fault_isolated(tmp_path: Path, caplog) -> None:
    """A daemon_state write failure must not abort the heartbeat tick."""
    import logging

    import brain.engines.heartbeat as hb_module

    engine, persona_dir = _make_engine_with_persona_dir(tmp_path)
    try:
        store = engine.store
        store.create(
            Memory.create_new(
                content="seed",
                memory_type="conversation",
                domain="us",
                emotions={"love": 7.0},
            )
        )
        engine.run_tick(trigger="open")  # init

        # Patch update_daemon_state in the heartbeat module's namespace (where
        # it was imported via `from brain.engines.daemon_state import …`) so the
        # fault-isolation wrappers actually see the raised exception.
        with patch.object(hb_module, "update_daemon_state", side_effect=RuntimeError("boom")):
            with caplog.at_level(logging.WARNING, logger="brain.engines.heartbeat"):
                result = engine.run_tick(trigger="close")

        # Tick must have completed successfully
        assert result.initialized is False
        # Warning was emitted (at least one daemon_state write attempted)
        assert any("daemon_state write" in r.message for r in caplog.records)
    finally:
        engine.store.close()
        engine.hebbian.close()


# ---------------------------------------------------------------------------
# Task 11 — Emotion-spike initiate emitter with rolling baseline
# ---------------------------------------------------------------------------


def test_emotion_spike_above_baseline_emits_initiate_candidate(tmp_path: Path) -> None:
    """When current_resonance is >=1.5 sigma above the 24-tick rolling mean, emit."""
    from brain.initiate.emit import read_candidates

    engine, persona_dir = _make_engine_with_persona_dir(tmp_path)
    try:
        # Seed 24 historical heartbeats with resonance ~5.0 (first is init/defer).
        for i in range(24):
            engine.run_tick(trigger="close", forced_resonance=5.0 + 0.2 * (i % 3))

        # One more tick with a spike to 8.5 (well above mean ~5.2).
        engine.run_tick(trigger="close", forced_resonance=8.5)

        candidates = read_candidates(persona_dir)
        assert any(c.source == "emotion_spike" for c in candidates)
    finally:
        engine.store.close()
        engine.hebbian.close()


def test_emotion_within_baseline_does_not_emit(tmp_path: Path) -> None:
    """A normal-range tick produces no initiate candidate."""
    from brain.initiate.emit import read_candidates

    engine, persona_dir = _make_engine_with_persona_dir(tmp_path)
    try:
        for i in range(24):
            engine.run_tick(trigger="close", forced_resonance=5.0 + 0.1 * (i % 3))
        engine.run_tick(trigger="close", forced_resonance=5.1)

        assert not any(c.source == "emotion_spike" for c in read_candidates(persona_dir))
    finally:
        engine.store.close()
        engine.hebbian.close()


def test_emotion_spike_draft_is_written_in_this_personas_and_users_names(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#135: the spike-draft call passed neither name, so every persona's draft prompt said "Nell" and "my user"."""
    prompts: list[str] = []

    class _Recorder:
        def complete(self, prompt: str) -> str:
            prompts.append(prompt)
            return "a quiet note"

    monkeypatch.setattr("brain.engines.heartbeat.build_tier_provider", lambda *_a, **_k: _Recorder())
    engine, persona_dir = _make_engine_with_persona_dir(tmp_path)
    (persona_dir / "persona_config.json").write_text(json.dumps({"user_name": "Bob"}), encoding="utf-8")
    try:
        for i in range(24):
            engine.run_tick(trigger="close", forced_resonance=5.0 + 0.2 * (i % 3))
        engine.run_tick(trigger="close", forced_resonance=5.4)  # the draft band, as in the test below
    finally:
        engine.store.close()
        engine.hebbian.close()

    drafts = [p for p in prompts if "emotion_spike" in p]
    assert drafts, "the spike tick never composed a draft"
    assert persona_dir.name in drafts[-1] and "Nell" not in drafts[-1]
    assert "Bob" in drafts[-1] and "my user" not in drafts[-1]


def test_emotion_subthreshold_writes_draft_not_initiate(tmp_path: Path) -> None:
    """A 0.5σ ≤ delta < 1.5σ spike writes a draft fragment, not an initiate."""
    from brain.initiate.emit import read_candidates

    engine, persona_dir = _make_engine_with_persona_dir(tmp_path)
    try:
        # Seed 24 ticks with mild jitter so the baseline has a realistic
        # standard deviation; then fire one tick whose delta_sigma falls in
        # [0.5, 1.5) — above the draft floor, below the initiate ceiling.
        for i in range(24):
            engine.run_tick(trigger="close", forced_resonance=5.0 + 0.2 * (i % 3))
        # Spike to 5.4 -> delta_sigma ~1.13 (verified analytically).
        engine.run_tick(trigger="close", forced_resonance=5.4)

        # No initiate candidate from emotion_spike.
        assert not any(c.source == "emotion_spike" for c in read_candidates(persona_dir))
        # A draft entry exists and references the emotion_spike source.
        draft_path = persona_dir / "draft_space.md"
        assert draft_path.exists()
        content = draft_path.read_text(encoding="utf-8")
        assert "emotion_spike" in content
    finally:
        engine.store.close()
        engine.hebbian.close()


def test_emotion_spike_draft_compose_resolves_haiku_via_the_tier_accessor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C6/C7 oracle for the OTHER newly-decided Haiku tier (#154): the
    emotion-spike draft-compose call must run on Haiku, not whatever model the
    the chat model's own tunables line says for the Sonnet tiers.

    Oracle: monkeypatches ClaudeCliProvider.generate to return a model-
    conditional marker (raises for any model other than "haiku"), against a
    REAL persona_config.json pinning provider="claude-cli" and a chat model
    line set to Opus — so it fails against the pre-#154-completion source (self.provider, i.e.
    whatever ambient model the engine holds) and passes only once the
    emotion-spike path routes through build_tier_provider(...,
    TIER_BACKGROUND_HOUSEKEEPING). Restores the real build_tier_provider for
    this test only, undoing the file's default autouse FakeProvider stand-in.
    """
    from brain.bridge.model_tier import build_tier_provider as _real_build_tier_provider
    from brain.bridge.provider import ClaudeCliProvider
    from brain.initiate.emit import read_candidates
    from brain.memory.store import MemoryStore

    monkeypatch.setattr("brain.engines.heartbeat.build_tier_provider", _real_build_tier_provider)

    def _model_conditional_generate(self, prompt, *, system=None):
        if self._cli_model() != "haiku":
            raise AssertionError(f"expected haiku, draft-compose ran on {self._cli_model()!r}")
        return "a quiet fragment"

    monkeypatch.setattr(ClaudeCliProvider, "generate", _model_conditional_generate)

    persona_dir = tmp_path / "persona"
    persona_dir.mkdir()
    (persona_dir / "persona_config.json").write_text('{"provider": "claude-cli"}')
    from brain.bridge.model_tier import TIER_INTERACTIVE_CHAT, set_job_models

    set_job_models({TIER_INTERACTIVE_CHAT: "opus"})  # the chat model is NOT what the housekeeping job runs
    store = MemoryStore(persona_dir / "memories.db")
    hm = HebbianMatrix(":memory:")
    engine = HeartbeatEngine(
        store=store,
        hebbian=hm,
        provider=FakeProvider(),  # the AMBIENT (Sonnet-tier) provider — must NOT be used here
        state_path=persona_dir / "hb_state.json",
        config_path=persona_dir / "hb_config.json",
        dream_log_path=persona_dir / "dreams.log.jsonl",
        heartbeat_log_path=persona_dir / "heartbeats.log.jsonl",
        persona_name="Nell",
        persona_system_prompt="You are Nell.",
    )
    try:
        for i in range(24):
            engine.run_tick(trigger="close", forced_resonance=5.0 + 0.2 * (i % 3))
        engine.run_tick(trigger="close", forced_resonance=5.4)  # delta_sigma ~1.13

        assert not any(c.source == "emotion_spike" for c in read_candidates(persona_dir))
        draft_path = persona_dir / "draft_space.md"
        assert draft_path.exists()
        assert "a quiet fragment" in draft_path.read_text(encoding="utf-8")
    finally:
        store.close()
        hm.close()


def test_try_fire_dream_passes_soul_store(live_engine: HeartbeatEngine) -> None:
    """The heartbeat's dream tick constructs DreamEngine with a SoulStore so
    crystallization identity congruence can fire in production."""
    import brain.engines.dream as dream_mod

    _seed_conversation(live_engine.store, "a memory worth dreaming about")

    captured: dict[str, object] = {}
    real_init = dream_mod.DreamEngine.__post_init__

    def spy(self: dream_mod.DreamEngine) -> None:
        captured["soul_store"] = self.soul_store
        real_init(self)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(dream_mod.DreamEngine, "__post_init__", spy)
        live_engine._try_fire_dream()

    assert captured["soul_store"] is not None


def test_research_fire_through_heartbeat_appends_notes_and_memory_and_verdict_canary(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """ORGAN-DOD CANARY: one heartbeat-driven research fire must (1) append the
    notes file, (2) create the research memory, (3) apply the verdict. If this
    fails, the engine has regressed to a vignette generator (ToT triage 2026-07-13).
    """
    import json

    from brain.bridge.provider import FakeProvider
    from brain.engines._interests import InterestSet
    from brain.engines.heartbeat import HeartbeatConfig, HeartbeatEngine, HeartbeatState
    from brain.engines.research_notes import read_notes_tail
    from brain.memory.hebbian import HebbianMatrix
    from brain.memory.store import Memory, MemoryStore
    from brain.search.base import NoopWebSearcher

    class ScriptedProvider(FakeProvider):
        """Select-JSON on call 1, session marker reply on call 2 (repeats after)."""

        def __init__(self, replies: list[str]) -> None:
            self._replies = list(replies)
            self.calls: list[tuple[str, str | None]] = []

        def generate(self, prompt: str, *, system: str | None = None) -> str:
            self.calls.append((prompt, system))
            idx = min(len(self.calls) - 1, len(self._replies) - 1)
            return self._replies[idx]

    interest_id = "i1"
    interests_path = tmp_path / "interests.json"
    interests_path.write_text(
        json.dumps(
            {
                "version": 1,
                "interests": [
                    {
                        "id": interest_id,
                        "topic": "marine bio",
                        "pull_score": 8.0,
                        "scope": "either",
                        "related_keywords": ["marine", "bio"],
                        "notes": "",
                        "first_seen": "2026-01-01T00:00:00Z",
                        "last_fed": "2026-01-01T00:00:00Z",
                        "last_researched_at": None,
                        "feed_count": 1,
                        "source_types": ["manual"],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    config_path = tmp_path / "heartbeat_config.json"
    HeartbeatConfig(
        reflex_enabled=False,
        research_enabled=True,
        research_days_since_human_min=1.5,
    ).save(config_path)

    provider = ScriptedProvider(
        [
            f'{{"choice": "{interest_id}", "why": "it connects"}}',
            "NOTES:\ncanary fact\n\nMEMORY:\nI followed the thread.\n\nVERDICT:\nclose",
        ]
    )
    # Research (background-generative tier, #154) must see THIS instance so
    # its scripted, ordered replies (select-interest, then research-fire)
    # actually drive the tick — override the file's default-FakeProvider tier
    # stand-in.
    monkeypatch.setattr(
        "brain.engines.heartbeat.build_tier_provider",
        lambda persona_dir, tier: provider,
    )
    # The completion-candidate step builds its own classifier-tier provider (topic overlap); without this it starts the
    # real claude CLI on a machine that has it (the CI guard, tests/claude_spawn_guard.py, caught it).
    monkeypatch.setattr("brain.engines.research.build_tier_provider", lambda persona_dir, tier: FakeProvider())

    # On-disk so store.persona_dir == tmp_path (== interests_path.parent, the
    # heartbeat's persona_dir): the gated "research" candidate lands in that
    # queue and can be promoted for the end-state DB assertion below.
    store = MemoryStore(tmp_path / "memories.db")
    hm = HebbianMatrix(":memory:")
    try:
        old_mem = Memory.create_new(
            content="Hana and I talked long ago",
            memory_type="conversation",
            domain="us",
            emotions={},
        )
        store.create(old_mem)
        store._conn.execute(  # type: ignore[attr-defined]
            "UPDATE memories SET created_at = ? WHERE id = ?",
            ((datetime.now(UTC) - timedelta(days=3)).isoformat(), old_mem.id),
        )
        store._conn.commit()  # type: ignore[attr-defined]
        _user_wrote_days_ago(tmp_path, 3)

        HeartbeatState.fresh("manual").save(tmp_path / "heartbeat_state.json")

        engine = HeartbeatEngine(
            store=store,
            hebbian=hm,
            provider=provider,
            state_path=tmp_path / "heartbeat_state.json",
            config_path=config_path,
            dream_log_path=tmp_path / "dreams.log.jsonl",
            heartbeat_log_path=tmp_path / "heartbeats.log.jsonl",
            reflex_arcs_path=tmp_path / "reflex_arcs.json",
            reflex_log_path=tmp_path / "reflex_log.json",
            reflex_default_arcs_path=DEFAULT_REFLEX_ARCS_PATH,
            searcher=NoopWebSearcher(),
            interests_path=interests_path,
            research_log_path=tmp_path / "research_log.json",
            default_interests_path=DEFAULT_INTERESTS_PATH,
            persona_name="Nell",
            persona_system_prompt="You are Nell.",
        )
        result = engine.run_tick(trigger="manual", dry_run=False)
        assert result.research_fired == "marine bio"

        persona_dir = interests_path.parent
        assert "canary fact" in read_notes_tail(persona_dir, interest_id)

        # The research memory is enqueued as a gated candidate; promote it so the
        # canary's DB-visibility assertion (research really persisted, not a
        # vignette) still holds. Candidate id is preserved.
        run_consolidation(
            store,
            persona_dir=store.persona_dir,
            classifier=lambda _c, _ctx: Decision("new"),
        )
        mems = store.list_by_type("research", active_only=True, limit=5)
        assert any("followed the thread" in m.content for m in mems)

        saved = InterestSet.load(interests_path, default_path=DEFAULT_INTERESTS_PATH)
        assert saved.interests[0].status == "dormant"
    finally:
        store.close()
        hm.close()


# ── the heartbeat's emotion readers (the engine's short averages) ─────────────


def _live_reading(short: float):
    from brain.emotion.engine import Reading

    return Reading(short=short, long=0.0, difference=0.0, shift=0)


def test_live_status_summary_writes_the_short_peak_and_no_calm_default(tmp_path: Path, emotion_engine_stub) -> None:
    from brain.engines.daemon_state import load_daemon_state

    heartbeat, persona_dir = _make_engine_with_persona_dir(tmp_path)
    try:
        # The stored sum would be love 10 (clamped); the engine's short peak is joy 6.
        for value in (8.0, 7.0):
            heartbeat.store.create(
                Memory.create_new(content="seed", memory_type="conversation", domain="us", emotions={"love": value})
            )
        emotion_engine_stub.readings = {"joy": _live_reading(5.6), "love": _live_reading(2.0)}
        heartbeat._write_daemon_state_for_heartbeat(
            persona_dir, elapsed_seconds=900.0, edges_pruned=0, dream_id=None
        )
        state, _ = load_daemon_state(persona_dir)
        assert (state.last_heartbeat.dominant_emotion, state.last_heartbeat.intensity) == ("joy", 6)
    finally:
        heartbeat.store.close()
        heartbeat.hebbian.close()


def test_live_status_summary_with_an_empty_read_writes_nothing_and_keeps_the_previous_line(
    tmp_path: Path, emotion_engine_stub
) -> None:
    from brain.engines.daemon_state import load_daemon_state, update_daemon_state

    heartbeat, persona_dir = _make_engine_with_persona_dir(tmp_path)
    try:
        update_daemon_state(
            persona_dir,
            daemon_type="heartbeat",
            dominant_emotion="awe",
            intensity=4,
            theme="heartbeat tick",
            summary="Previous heartbeat",
        )
        heartbeat._write_daemon_state_for_heartbeat(
            persona_dir, elapsed_seconds=900.0, edges_pruned=0, dream_id=None
        )
        state, _ = load_daemon_state(persona_dir)
        assert (state.last_heartbeat.dominant_emotion, state.last_heartbeat.intensity) == ("awe", 4)
        assert state.last_heartbeat.summary == "Previous heartbeat"
    finally:
        heartbeat.store.close()
        heartbeat.hebbian.close()


def test_live_spike_resonance_is_zero_and_the_forced_resonance_path_is_unchanged(
    tmp_path: Path, emotion_engine_stub
) -> None:
    heartbeat, _ = _make_engine_with_persona_dir(tmp_path)
    try:
        heartbeat.store.create(
            Memory.create_new(content="seed", memory_type="conversation", domain="us", emotions={"love": 9.0})
        )
        assert heartbeat._compute_current_resonance(None) == (0.0, {})
        assert heartbeat._compute_current_resonance(6.5) == (6.5, {"forced": 6.5})
    finally:
        heartbeat.store.close()
        heartbeat.hebbian.close()


def test_the_fired_row_peak_helper_uses_the_faded_value(tmp_path: Path, emotion_engine_stub) -> None:
    """`_faded_emotions` (shared by the dream, reflex and research daemon-state writes) fades through the engine."""
    mem = Memory.create_new(
        content="a dream", memory_type="dream", domain="us", emotions={"love": 9.0, "joy": 6.0}
    )
    emotion_engine_stub.faded = {(mem.id, "love"): 2.0, (mem.id, "joy"): 5.0}
    assert HeartbeatEngine._peak_emotion(HeartbeatEngine._faded_emotions(tmp_path, mem)) == ("joy", 5)


def test_the_reflex_daemon_state_entry_takes_its_peak_from_the_faded_values(tmp_path: Path, emotion_engine_stub) -> None:
    """`_write_daemon_state_for_reflex` reads the fired row's FADED emotions (the dream and research writes share the
    one `_faded_emotions` call)."""
    from brain.engines.daemon_state import load_daemon_state

    heartbeat, persona_dir = _make_engine_with_persona_dir(tmp_path)
    try:
        row = Memory.create_new(
            content="a reflex journal", memory_type="reflex_journal", domain="us", emotions={"love": 9.0, "joy": 6.0}
        )
        heartbeat.store.create(row)
        emotion_engine_stub.faded = {(row.id, "love"): 2.0, (row.id, "joy"): 5.0}
        heartbeat._write_daemon_state_for_reflex(persona_dir, ("an_arc",))
        state, _ = load_daemon_state(persona_dir)
        entry = state.last_reflex
        assert (entry.dominant_emotion, entry.intensity) == ("joy", 5)
    finally:
        heartbeat.store.close()
        heartbeat.hebbian.close()


@pytest.mark.parametrize("fault", ["denied", "folder"])
def test_the_tick_goes_on_when_user_preferences_cannot_be_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, deny, fault: str
) -> None:
    """#838 B60: the tick runs as if the file were not there; heartbeat_config.json and persona_config.json still stop."""
    from brain.bridge.model_tier import TIER_BACKGROUND_CLASSIFIER
    from brain.memory.pending import PendingQueue
    from brain.persona_config import PersonaConfig

    persona = tmp_path / "bob"
    persona.mkdir()
    prefs = persona / "user_preferences.json"
    if fault == "folder":
        prefs.mkdir()
    else:
        prefs.write_text('{"dream_every_hours": 1000}')
        deny(prefs.name)
    # No classifier provider: the real gate takes every queued memory in.
    monkeypatch.setattr(
        "brain.engines.heartbeat.build_tier_provider",
        lambda persona_dir, tier: None if tier == TIER_BACKGROUND_CLASSIFIER else FakeProvider(),
    )
    config = persona / "heartbeat_config.json"
    state_path = persona / "heartbeat_state.json"

    def a_day_later(dream_every_hours: float) -> datetime:
        HeartbeatConfig(dream_every_hours=dream_every_hours, reflex_enabled=False, research_enabled=False).save(config)
        state = HeartbeatState.fresh("manual")
        state.last_tick_at = state.last_dream_at = datetime.now(UTC) - timedelta(hours=30)
        state.save(state_path)
        return state.last_tick_at

    queued = Memory.create_new(content="Bob planted a pear tree", memory_type="conversation", domain="us", emotions={})
    PendingQueue(persona).enqueue(queued, source="test")
    store = MemoryStore(persona / "memories.db")
    hebbian = HebbianMatrix(":memory:")
    try:
        hebbian.strengthen("a", "b", 0.5)
        engine = HeartbeatEngine(
            store=store,
            hebbian=hebbian,
            provider=FakeProvider(),
            state_path=state_path,
            config_path=config,
            dream_log_path=persona / "dreams.log.jsonl",
            heartbeat_log_path=persona / "heartbeats.log.jsonl",
            persona_name="Bob",
            persona_system_prompt="You are Bob.",
        )
        before = a_day_later(24.0)

        result = engine.run_tick(trigger="manual")

        assert store.get(queued.id) is not None
        assert hebbian.weight("a", "b") < 0.5
        saved = HeartbeatState.load(state_path)
        assert saved.tick_count == 1 and saved.last_tick_at > before
        assert result.dream_gated_reason != "not_due"  # 24 hours, the config's value: the user's 1000 is not in use
        assert prefs.is_dir() if fault == "folder" else prefs.read_bytes() == b'{"dream_every_hours": 1000}'

        a_day_later(1000.0)
        assert engine.run_tick(trigger="manual").dream_gated_reason == "not_due"  # the config's value again
        rows = [
            row
            for line in (persona / "heartbeats.log.jsonl").read_text().splitlines()
            for row in json.loads(line).get("anomalies", [])
            if row["file"] == prefs.name
        ]
        assert [row["kind"] for row in rows] == ["io_fault"]  # one row for two faulted reads

        deny.clear()
        if fault == "folder":
            prefs.rmdir()
            prefs.write_text('{"dream_every_hours": 1000}')
        a_day_later(24.0)
        assert engine.run_tick(trigger="manual").dream_gated_reason == "not_due"  # the user's value counts again

        deny(config.name)
        with pytest.raises(OSError):
            engine.run_tick(trigger="manual")
        (persona / "persona_config.json").write_text("{}")
        deny("persona_config.json")
        with pytest.raises(OSError):
            PersonaConfig.load(persona / "persona_config.json", persona_dir=persona)
    finally:
        store.close()
        hebbian.close()
