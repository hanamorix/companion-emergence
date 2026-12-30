"""Unit tests for brain.engines.reflex — types, loaders, scaffold."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from brain.bridge.provider import FakeProvider
from brain.engines.consolidation import Decision, run_consolidation
from brain.engines.reflex import (
    ArcFire,
    ArcSkipped,
    ReflexArc,
    ReflexArcSet,
    ReflexEngine,
    ReflexLog,
    ReflexResult,
)
from brain.memory.store import Memory, MemoryStore
from tests.home_support import home_is_tmp_path  # noqa: F401  (a fixture, used by name)

pytestmark = pytest.mark.usefixtures("home_is_tmp_path")  # a heal applies 5.1's root order: the test's files are under the data home


def _find_repo_root() -> Path:
    here = Path(__file__).resolve()
    for candidate in (here, *here.parents):
        if (candidate / "pyproject.toml").exists():
            return candidate
    raise RuntimeError(f"Could not find pyproject.toml above {here}")


DEFAULT_ARCS_PATH = _find_repo_root() / "brain" / "engines" / "default_reflex_arcs.json"


def _valid_arc_dict() -> dict:
    return {
        "name": "test_arc",
        "description": "desc",
        "trigger": {"love": 5},
        "days_since_human_min": 0,
        "cooldown_hours": 1.0,
        "action": "generate_journal",
        "output_memory_type": "reflex_journal",
        "prompt_template": "hi {persona_name}",
    }


# ---- ReflexArc ----


def test_reflex_arc_from_dict_valid():
    arc = ReflexArc.from_dict(_valid_arc_dict())
    assert arc.name == "test_arc"
    assert arc.trigger == {"love": 5.0}
    assert arc.cooldown_hours == 1.0


def test_reflex_arc_from_dict_missing_key_raises():
    bad = _valid_arc_dict()
    del bad["trigger"]
    with pytest.raises((KeyError, ValueError)):
        ReflexArc.from_dict(bad)


# ---- ArcSkipped / ReflexResult ----


def test_arc_skipped_and_reflex_result_construction():
    """ArcSkipped and ReflexResult are constructible with expected fields."""
    skip = ArcSkipped(arc_name="test", reason="trigger_not_met")
    assert skip.arc_name == "test"
    assert skip.reason == "trigger_not_met"

    result = ReflexResult(
        arcs_fired=(),
        arcs_skipped=(skip,),
        would_fire=None,
        dry_run=True,
        evaluated_at=datetime.now(UTC),
    )
    assert result.dry_run is True
    assert len(result.arcs_skipped) == 1
    assert result.arcs_skipped[0].arc_name == "test"


# ---- ReflexArcSet ----


def test_reflex_arc_set_load_missing_falls_back_to_defaults(tmp_path: Path, register_feelings):
    register_feelings("creative_hunger", persona_dir=tmp_path)  # the default `creative_pitch` arc triggers on it; her vocabulary (file) holds it
    missing = tmp_path / "nope.json"
    loaded = ReflexArcSet.load(missing, default_path=DEFAULT_ARCS_PATH)
    assert len(loaded.arcs) == 4
    assert {a.name for a in loaded.arcs} == {
        "creative_pitch",
        "loneliness_journal",
        "self_check",
        "defiance_burst",
    }


def test_reflex_arc_set_load_missing_logs_info_not_warning(tmp_path: Path, caplog) -> None:
    """Missing reflex_arcs.json logs at INFO (expected on fresh persona), not WARNING."""
    import logging

    missing = tmp_path / "reflex_arcs.json"
    with caplog.at_level(logging.INFO, logger="brain.engines.reflex"):
        ReflexArcSet.load(missing, default_path=DEFAULT_ARCS_PATH)

    defaults_records = [
        r for r in caplog.records if "using defaults" in r.getMessage()
    ]
    assert len(defaults_records) >= 1, "Expected at least one 'using defaults' log record"
    for record in defaults_records:
        assert record.levelname == "INFO", (
            f"Expected INFO but got {record.levelname}: {record.getMessage()}"
        )


def test_reflex_arc_set_load_valid_file(tmp_path: Path):
    path = tmp_path / "arcs.json"
    path.write_text(
        json.dumps({"version": 1, "arcs": [_valid_arc_dict()]}),
        encoding="utf-8",
    )
    loaded = ReflexArcSet.load(path, default_path=DEFAULT_ARCS_PATH)
    assert len(loaded.arcs) == 1
    assert loaded.arcs[0].name == "test_arc"


def test_reflex_arc_set_load_bad_arc_skipped_good_kept(tmp_path: Path):
    path = tmp_path / "arcs.json"
    payload = {
        "version": 1,
        "arcs": [
            _valid_arc_dict(),
            {"name": "broken"},  # missing many required keys
        ],
    }
    path.write_text(json.dumps(payload), encoding="utf-8")
    loaded = ReflexArcSet.load(path, default_path=DEFAULT_ARCS_PATH)
    names = {a.name for a in loaded.arcs}
    assert "test_arc" in names
    assert "broken" not in names


# ---- Health T10: json_io HEAL wiring ----


def test_reflex_arc_set_load_corrupt_quarantines_restores_from_bak(tmp_path: Path):
    """Corrupt live arcs file + valid .bak1 → restore .bak1, return its arcs, anomaly set."""
    path = tmp_path / "reflex_arcs.json"
    bak1 = tmp_path / "reflex_arcs.json.bak1"

    bak1.write_text(json.dumps({"version": 1, "arcs": [_valid_arc_dict()]}), encoding="utf-8")
    path.write_text("{corrupt{{", encoding="utf-8")

    result, anomaly = ReflexArcSet.load_with_anomaly(path, default_path=DEFAULT_ARCS_PATH)

    assert anomaly is not None
    assert "bak1" in anomaly.action
    assert len(result.arcs) == 1
    assert result.arcs[0].name == "test_arc"
    # no persona folder is passed yet (#838 5.1): nothing is kept aside, and nothing beside the file
    assert not list(tmp_path.glob("reflex_arcs.json.corrupt-*")) and not (tmp_path / "damaged_files").exists()


def test_reflex_arc_set_load_corrupt_no_bak_uses_defaults(tmp_path: Path, caplog, register_feelings):
    """Corrupt arcs file + no .bak → falls back to default_path arcs, anomaly with reset_to_default; the public
    `load` returns the same default arcs and logs the anomaly."""
    register_feelings("creative_hunger", persona_dir=tmp_path)
    path = tmp_path / "reflex_arcs.json"
    path.write_text("{corrupt{{", encoding="utf-8")

    result, anomaly = ReflexArcSet.load_with_anomaly(path, default_path=DEFAULT_ARCS_PATH)

    assert anomaly is not None
    assert anomaly.action == "reset_to_default"
    # default_path arcs loaded (4 OG arcs)
    assert len(result.arcs) == 4

    public = tmp_path / "public" / "reflex_arcs.json"
    public.parent.mkdir()
    register_feelings("creative_hunger", persona_dir=public.parent)  # the arcs file's folder is the persona folder the names are read from
    public.write_text("not valid json{{{", encoding="utf-8")
    with caplog.at_level("WARNING"):
        loaded = ReflexArcSet.load(public, default_path=DEFAULT_ARCS_PATH)
    assert len(loaded.arcs) == 4
    assert any("ReflexArcSet anomaly detected" in r.getMessage() for r in caplog.records)


def test_reflex_log_save_with_backup_creates_bak(tmp_path: Path):
    """save() via json_io.write_json creates .bak1 on second write."""
    path = tmp_path / "reflex_log.json"
    fire = ArcFire(
        arc_name="test_arc",
        fired_at=datetime.now(UTC),
        trigger_state={"love": 6.0},
        output_memory_id="mem-1",
    )
    log = ReflexLog(fires=(fire,))
    log.save(path)
    log.save(path)  # second write should rotate the first into .bak1
    bak1 = tmp_path / "reflex_log.json.bak1"
    assert bak1.exists()


# ---- ReflexLog ----


def test_reflex_log_load_missing_returns_empty(tmp_path: Path):
    log = ReflexLog.load(tmp_path / "nope.json")
    assert log.fires == ()


def test_reflex_log_load_corrupt_quarantines_and_warns(tmp_path: Path, caplog) -> None:
    """Corrupt file is quarantined and WARNING is emitted (json_io HEAL path)."""
    import logging

    caplog.set_level(logging.WARNING)
    path = tmp_path / "log.json"
    path.write_text("{{{not json", encoding="utf-8")
    log = ReflexLog.load(path)
    assert log.fires == ()
    # no persona folder is passed yet (#838 5.1): nothing is kept aside, and nothing beside the file
    assert not list(tmp_path.glob("log.json.corrupt-*")) and not (tmp_path / "damaged_files").exists()
    # Warning logged
    warn_msgs = [r.getMessage() for r in caplog.records if "ReflexLog anomaly" in r.getMessage()]
    assert len(warn_msgs) == 1


def test_reflex_log_load_heals_from_bak(tmp_path: Path) -> None:
    """When primary file is corrupt, load restores from .bak1."""
    fire = ArcFire(
        arc_name="restored_arc",
        fired_at=datetime.now(UTC),
        trigger_state={},
        output_memory_id=None,
    )
    good_payload = {"version": 1, "fires": [fire.to_dict()]}
    path = tmp_path / "log.json"
    bak1 = tmp_path / "log.json.bak1"
    import json

    bak1.write_text(json.dumps(good_payload), encoding="utf-8")
    path.write_text("{{{not json", encoding="utf-8")  # corrupt primary
    log = ReflexLog.load(path)
    assert len(log.fires) == 1
    assert log.fires[0].arc_name == "restored_arc"


def test_reflex_log_save_atomic(tmp_path: Path):
    path = tmp_path / "log.json"
    fire = ArcFire(
        arc_name="test_arc",
        fired_at=datetime.now(UTC),
        trigger_state={"love": 6.0},
        output_memory_id="mem-1",
    )
    log = ReflexLog(fires=(fire,))
    log.save(path)
    reloaded = ReflexLog.load(path)
    assert len(reloaded.fires) == 1
    assert reloaded.fires[0].arc_name == "test_arc"
    assert reloaded.fires[0].output_memory_id == "mem-1"


def test_reflex_log_last_fire_for_arc_returns_most_recent(tmp_path: Path):
    now = datetime.now(UTC)
    log = ReflexLog(
        fires=(
            ArcFire(
                arc_name="a",
                fired_at=now - timedelta(hours=5),
                trigger_state={},
                output_memory_id=None,
            ),
            ArcFire(
                arc_name="a",
                fired_at=now - timedelta(hours=1),
                trigger_state={},
                output_memory_id=None,
            ),
            ArcFire(
                arc_name="b",
                fired_at=now - timedelta(hours=2),
                trigger_state={},
                output_memory_id=None,
            ),
        )
    )
    latest = log.last_fire_for_arc("a")
    assert latest is not None
    assert latest == now - timedelta(hours=1)
    assert log.last_fire_for_arc("nonexistent") is None


# ---- Engine scaffold ----


def test_reflex_engine_construction(tmp_path: Path):
    store = MemoryStore(":memory:")
    try:
        engine = ReflexEngine(
            store=store,
            provider=FakeProvider(),
            persona_name="TestPersona",
            persona_system_prompt="You are TestPersona.",
            arcs_path=tmp_path / "arcs.json",
            log_path=tmp_path / "log.json",
            default_arcs_path=DEFAULT_ARCS_PATH,
        )
        assert engine.persona_name == "TestPersona"
    finally:
        store.close()


# ---- run_tick ----


def _build_engine(tmp_path: Path, store: MemoryStore) -> ReflexEngine:
    return ReflexEngine(
        store=store,
        provider=FakeProvider(),
        persona_name="Nell",
        persona_system_prompt="You are Nell.",
        arcs_path=tmp_path / "arcs.json",
        log_path=tmp_path / "log.json",
        default_arcs_path=DEFAULT_ARCS_PATH,
    )


def _engine_reads(stub, emotions: dict[str, float], *, high: set[str]) -> None:
    """What the engine reads (short averages) and which of those feelings it calls high."""
    from brain.emotion.engine import Reading

    stub.readings = {n: Reading(short=v, long=v, difference=0.0, shift=0) for n, v in emotions.items()}
    stub.high = set(high)


def _write_single_arc(
    path: Path,
    *,
    trigger: dict,
    cooldown_hours: float = 1.0,
    days_since_human_min: float = 0.0,
    name: str = "test_arc",
) -> None:
    arc = {
        "name": name,
        "description": "test",
        "trigger": trigger,
        "days_since_human_min": days_since_human_min,
        "cooldown_hours": cooldown_hours,
        "action": "generate_journal",
        "output_memory_type": "reflex_journal",
        "prompt_template": "You are {persona_name}. Write something.",
    }
    path.write_text(json.dumps({"version": 1, "arcs": [arc]}, indent=2), encoding="utf-8")


def _seed_emotion_memory(store: MemoryStore, emotions: dict[str, float]) -> str:
    """Seed a memory with the metadata shape production actually writes.

    The ingest pipeline tags each extracted memory with
    `metadata.source_summary = "conversation:<sid>"` (see
    brain/ingest/commit.py). Not memory_type="conversation", which no
    production code path writes. days_since_human does not read memories:
    a test that wants "the user spoke recently" writes a user turn into
    `active_conversations/` instead.
    """
    mem = Memory.create_new(
        content="seed",
        memory_type="observation",
        domain="brain",
        emotions=emotions,
        metadata={"source_summary": "conversation:test_seed"},
    )
    store.create(mem)
    return mem.id


def test_run_tick_returns_no_arcs_defined_when_empty(tmp_path: Path):
    path = tmp_path / "arcs.json"
    path.write_text(json.dumps({"version": 1, "arcs": []}), encoding="utf-8")

    store = MemoryStore(":memory:")
    try:
        engine = _build_engine(tmp_path, store)
        engine.arcs_path = path
        result = engine.run_tick(trigger="manual", dry_run=False)
        assert result.arcs_fired == ()
        assert len(result.arcs_skipped) == 1
        assert result.arcs_skipped[0].reason == "no_arcs_defined"
    finally:
        store.close()


def test_run_tick_skips_when_trigger_not_met(tmp_path: Path, emotion_engine_stub):
    arcs_path = tmp_path / "arcs.json"
    _write_single_arc(arcs_path, trigger={"love": 8})

    store = MemoryStore(":memory:")
    try:
        _seed_emotion_memory(store, {"love": 2.0})
        _engine_reads(emotion_engine_stub, {"love": 2.0}, high=set())
        engine = _build_engine(tmp_path, store)
        engine.arcs_path = arcs_path
        result = engine.run_tick(dry_run=False)
        assert result.arcs_fired == ()
        assert any(s.reason == "trigger_not_met" for s in result.arcs_skipped)
    finally:
        store.close()


def test_run_tick_fires_arc_when_trigger_met(tmp_path: Path, emotion_engine_stub):
    arcs_path = tmp_path / "arcs.json"
    _write_single_arc(arcs_path, trigger={"love": 5})

    # On-disk so store.persona_dir == tmp_path: the reflex arc output type
    # "reflex_journal" is gated (only journal_entry bypasses), so it is enqueued
    # as a candidate; promote it to satisfy the store.get() end-state assertion.
    store = MemoryStore(tmp_path / "memories.db")
    try:
        _seed_emotion_memory(store, {"love": 8.0})
        _engine_reads(emotion_engine_stub, {"love": 8.0}, high={"love"})
        engine = _build_engine(tmp_path, store)
        engine.arcs_path = arcs_path
        result = engine.run_tick(dry_run=False)
        assert len(result.arcs_fired) == 1
        assert result.arcs_fired[0].arc_name == "test_arc"
        # Memory was written (as a gated candidate → promote it into memories.db).
        run_consolidation(
            store,
            persona_dir=store.persona_dir,
            classifier=lambda _c, _ctx: Decision("new"),
        )
        mem = store.get(result.arcs_fired[0].output_memory_id)
        assert mem is not None
        assert mem.memory_type == "reflex_journal"
    finally:
        store.close()


def test_run_tick_dry_run_reports_would_fire(tmp_path: Path, emotion_engine_stub):
    arcs_path = tmp_path / "arcs.json"
    _write_single_arc(arcs_path, trigger={"love": 5})

    store = MemoryStore(":memory:")
    try:
        _seed_emotion_memory(store, {"love": 8.0})
        _engine_reads(emotion_engine_stub, {"love": 8.0}, high={"love"})
        engine = _build_engine(tmp_path, store)
        engine.arcs_path = arcs_path
        result = engine.run_tick(dry_run=True)
        assert result.dry_run is True
        assert result.would_fire == "test_arc"
        assert result.arcs_fired == ()
        # No memory written beyond the seed
        assert store.count() == 1
        # No log file written
        assert not (tmp_path / "log.json").exists()
    finally:
        store.close()


def test_run_tick_respects_cooldown(tmp_path: Path, emotion_engine_stub):
    arcs_path = tmp_path / "arcs.json"
    _write_single_arc(arcs_path, trigger={"love": 5}, cooldown_hours=24.0)

    # Pre-populate log with a recent fire
    log_path = tmp_path / "log.json"
    recent = datetime.now(UTC) - timedelta(hours=1)
    log = ReflexLog(
        fires=(
            ArcFire(
                arc_name="test_arc",
                fired_at=recent,
                trigger_state={"love": 8.0},
                output_memory_id="prev",
            ),
        )
    )
    log.save(log_path)

    store = MemoryStore(":memory:")
    try:
        _seed_emotion_memory(store, {"love": 8.0})
        _engine_reads(emotion_engine_stub, {"love": 8.0}, high={"love"})
        engine = _build_engine(tmp_path, store)
        engine.arcs_path = arcs_path
        result = engine.run_tick(dry_run=False)
        assert result.arcs_fired == ()
        assert any(s.reason == "cooldown_active" for s in result.arcs_skipped)
    finally:
        store.close()


def test_run_tick_ranks_highest_threshold_excess(tmp_path: Path, emotion_engine_stub):
    # Two eligible arcs; the one whose trigger is most exceeded wins.
    arcs_path = tmp_path / "arcs.json"
    payload = {
        "version": 1,
        "arcs": [
            {
                "name": "low_excess",
                "description": "d",
                "trigger": {"love": 5},
                "days_since_human_min": 0,
                "cooldown_hours": 1.0,
                "action": "a",
                "output_memory_type": "reflex_journal",
                "prompt_template": "t",
            },
            {
                "name": "high_excess",
                "description": "d",
                "trigger": {"defiance": 3},
                "days_since_human_min": 0,
                "cooldown_hours": 1.0,
                "action": "a",
                "output_memory_type": "reflex_journal",
                "prompt_template": "t",
            },
        ],
    }
    arcs_path.write_text(json.dumps(payload), encoding="utf-8")

    store = MemoryStore(tmp_path / "memories.db")
    try:
        _seed_emotion_memory(store, {"love": 6.0, "defiance": 9.0})
        _engine_reads(emotion_engine_stub, {"love": 6.0, "defiance": 9.0}, high={"love", "defiance"})
        engine = _build_engine(tmp_path, store)
        engine.arcs_path = arcs_path
        result = engine.run_tick(dry_run=False)
        # love excess = 6-5 = 1; defiance excess = 9-3 = 6 — defiance wins
        assert len(result.arcs_fired) == 1
        assert result.arcs_fired[0].arc_name == "high_excess"
        assert any(
            s.arc_name == "low_excess" and s.reason == "single_fire_cap"
            for s in result.arcs_skipped
        )
    finally:
        store.close()


def test_run_tick_llm_failure_does_not_poison_cooldown(tmp_path: Path, emotion_engine_stub):
    arcs_path = tmp_path / "arcs.json"
    _write_single_arc(arcs_path, trigger={"love": 5})

    class FailingProvider(FakeProvider):
        def generate(self, prompt, *, system=None):
            raise RuntimeError("simulated LLM failure")

    store = MemoryStore(":memory:")
    try:
        _seed_emotion_memory(store, {"love": 8.0})
        _engine_reads(emotion_engine_stub, {"love": 8.0}, high={"love"})
        engine = ReflexEngine(
            store=store,
            provider=FailingProvider(),
            persona_name="Nell",
            persona_system_prompt="",
            arcs_path=arcs_path,
            log_path=tmp_path / "log.json",
            default_arcs_path=DEFAULT_ARCS_PATH,
        )
        with pytest.raises(RuntimeError):
            engine.run_tick(dry_run=False)
        # Log file NOT written — next tick can retry
        assert not (tmp_path / "log.json").exists()
    finally:
        store.close()


def test_run_tick_template_missing_key_substitutes_zero(tmp_path: Path, emotion_engine_stub):
    arcs_path = tmp_path / "arcs.json"
    arc = {
        "name": "test_arc",
        "description": "d",
        "trigger": {"love": 5},
        "days_since_human_min": 0,
        "cooldown_hours": 1.0,
        "action": "a",
        "output_memory_type": "reflex_journal",
        "prompt_template": "Unknown: {undefined_var} Love: {love}",
    }
    arcs_path.write_text(json.dumps({"version": 1, "arcs": [arc]}), encoding="utf-8")

    captured: list[str] = []

    class CapturingProvider(FakeProvider):
        def generate(self, prompt, *, system=None):
            captured.append(prompt)
            return "ok"

    store = MemoryStore(tmp_path / "memories.db")
    try:
        _seed_emotion_memory(store, {"love": 7.0})
        _engine_reads(emotion_engine_stub, {"love": 7.0}, high={"love"})
        engine = ReflexEngine(
            store=store,
            provider=CapturingProvider(),
            persona_name="Nell",
            persona_system_prompt="",
            arcs_path=arcs_path,
            log_path=tmp_path / "log.json",
            default_arcs_path=DEFAULT_ARCS_PATH,
        )
        result = engine.run_tick(dry_run=False)
        assert len(result.arcs_fired) == 1
        assert captured[0] == "Unknown: 0 Love: 7.0"
    finally:
        store.close()


def test_run_tick_days_since_human_gate(tmp_path: Path, emotion_engine_stub):
    arcs_path = tmp_path / "arcs.json"
    _write_single_arc(arcs_path, trigger={"love": 5}, days_since_human_min=5.0)

    store = MemoryStore(":memory:")
    try:
        # The user spoke a moment ago: a user turn in the conversation files of the directory the engine reads
        # (log_path's folder), so days_since_human is ~0. The memory only makes the emotion trigger true.
        _seed_emotion_memory(store, {"love": 8.0})
        _engine_reads(emotion_engine_stub, {"love": 8.0}, high={"love"})
        active = tmp_path / "active_conversations"
        active.mkdir()
        (active / "sess_recent.jsonl").write_text(
            json.dumps({"speaker": "user", "text": "hi", "ts": datetime.now(UTC).isoformat()}) + "\n",
            encoding="utf-8",
        )
        engine = _build_engine(tmp_path, store)
        engine.arcs_path = arcs_path
        result = engine.run_tick(dry_run=False)
        assert result.arcs_fired == ()
        assert any(s.reason == "days_since_human_too_low" for s in result.arcs_skipped)
    finally:
        store.close()


# ---- ReflexArc provenance (Phase 2) ----


def test_reflex_arc_has_created_by_field():
    arc = ReflexArc(
        name="creative_pitch",
        description="creative hunger overwhelmed",
        trigger={"creative_hunger": 8.0},
        days_since_human_min=0.0,
        cooldown_hours=48.0,
        action="generate_pitch",
        output_memory_type="reflex_pitch",
        prompt_template="...",
        created_by="brain_emergence",
        created_at=datetime(2026, 4, 28, tzinfo=UTC),
    )
    assert arc.created_by == "brain_emergence"
    assert arc.created_at == datetime(2026, 4, 28, tzinfo=UTC)


def test_reflex_arc_from_dict_backward_compat_no_created_by():
    """Loading an arc from old persona file (pre-Phase-2): missing created_by
    defaults to 'og_migration', missing created_at defaults to epoch sentinel."""
    arc = ReflexArc.from_dict(
        {
            "name": "x",
            "description": "y",
            "trigger": {"e": 5.0},
            "days_since_human_min": 0.0,
            "cooldown_hours": 12.0,
            "action": "z",
            "output_memory_type": "reflex_x",
            "prompt_template": "t",
        }
    )
    assert arc.created_by == "og_migration"
    assert arc.created_at == datetime(1970, 1, 1, tzinfo=UTC)


def test_reflex_arc_from_dict_with_created_by():
    arc = ReflexArc.from_dict(
        {
            "name": "x",
            "description": "y",
            "trigger": {"e": 5.0},
            "days_since_human_min": 0.0,
            "cooldown_hours": 12.0,
            "action": "z",
            "output_memory_type": "reflex_x",
            "prompt_template": "t",
            "created_by": "brain_emergence",
            "created_at": "2026-04-28T10:00:00+00:00",
        }
    )
    assert arc.created_by == "brain_emergence"
    assert arc.created_at == datetime(2026, 4, 28, 10, 0, 0, tzinfo=UTC)


def test_reflex_arc_from_dict_rejects_invalid_created_by():
    with pytest.raises(ValueError, match="created_by"):
        ReflexArc.from_dict(
            {
                "name": "x",
                "description": "y",
                "trigger": {"e": 5.0},
                "days_since_human_min": 0.0,
                "cooldown_hours": 12.0,
                "action": "z",
                "output_memory_type": "reflex_x",
                "prompt_template": "t",
                "created_by": "alien_source",  # not in allowed enum
                "created_at": "2026-04-28T10:00:00+00:00",
            }
        )


# ---- behavioral_log emission from _fire ----


def test_reflex_fire_emits_behavioral_log_for_journal_arcs(tmp_path: Path):
    """When a reflex arc with output_memory_type='journal_entry' fires, a
    journal_entry_added entry must appear in <persona>/behavioral_log.jsonl
    with source='reflex_arc' and reflex_arc_name set.

    Arcs with non-journal output types (reflex_pitch, reflex_gift) do NOT
    write to behavioral_log — those are creative outputs, not journal entries.
    """
    from datetime import UTC, datetime

    from brain.behavioral.log import read_behavioral_log
    from brain.bridge.chat import ChatResponse
    from brain.bridge.provider import LLMProvider
    from brain.engines.reflex import ReflexArc, ReflexEngine
    from brain.memory.store import MemoryStore

    class _FakeProvider(LLMProvider):
        def name(self):
            return "fake"

        def generate(self, prompt, *, system=None):
            return "a brief journal-like reply"

        def chat(self, messages, *, tools=None, options=None):
            return ChatResponse(content="a brief journal-like reply", tool_calls=[])

    arc = ReflexArc(
        name="self_check",
        description="vulnerability check",
        trigger={"vulnerability": 8.0},
        days_since_human_min=0.0,
        cooldown_hours=12.0,
        action="generate_journal",
        output_memory_type="journal_entry",
        prompt_template="vulnerability is {vulnerability}, write briefly.",
    )

    store = MemoryStore(tmp_path / "memories.db")
    try:
        engine = ReflexEngine(
            store=store,
            provider=_FakeProvider(),
            persona_name="testpersona",
            persona_system_prompt="You are testpersona.",
            arcs_path=tmp_path / "reflex_arcs.json",
            log_path=tmp_path / "reflex_log.json",
            default_arcs_path=tmp_path / "default_arcs.json",
        )
        emotion_state = {"vulnerability": 9.0}
        fire = engine._fire(arc, emotion_state, 0.0, [], datetime.now(UTC), dry_run=False)
        assert fire.output_memory_id is not None

        entries = read_behavioral_log(tmp_path / "behavioral_log.jsonl")
        assert len(entries) == 1
        e = entries[0]
        assert e["kind"] == "journal_entry_added"
        assert e["name"] == fire.output_memory_id
        assert e["source"] == "reflex_arc"
        assert e["reflex_arc_name"] == "self_check"
    finally:
        store.close()


def test_reflex_fire_does_not_log_for_non_journal_arcs(tmp_path: Path):
    """Arcs with output_memory_type other than 'journal_entry' do NOT
    write a behavioral_log entry."""
    from datetime import UTC, datetime

    from brain.behavioral.log import read_behavioral_log
    from brain.bridge.chat import ChatResponse
    from brain.bridge.provider import LLMProvider
    from brain.engines.reflex import ReflexArc, ReflexEngine
    from brain.memory.store import MemoryStore

    class _FakeProvider(LLMProvider):
        def name(self):
            return "fake"

        def generate(self, prompt, *, system=None):
            return "story pitch text"

        def chat(self, messages, *, tools=None, options=None):
            return ChatResponse(content="story pitch text", tool_calls=[])

    arc = ReflexArc(
        name="creative_pitch",
        description="creative hunger",
        trigger={"creative_hunger": 8.0},
        days_since_human_min=0.0,
        cooldown_hours=48.0,
        action="generate_pitch",
        output_memory_type="reflex_pitch",  # NOT journal_entry
        prompt_template="creative hunger {creative_hunger}",
    )

    store = MemoryStore(tmp_path / "memories.db")
    try:
        engine = ReflexEngine(
            store=store,
            provider=_FakeProvider(),
            persona_name="testpersona",
            persona_system_prompt="You are testpersona.",
            arcs_path=tmp_path / "reflex_arcs.json",
            log_path=tmp_path / "reflex_log.json",
            default_arcs_path=tmp_path / "default_arcs.json",
        )
        engine._fire(arc, {"creative_hunger": 9.0}, 0.0, [], datetime.now(UTC), dry_run=False)

        # behavioral_log file should not exist (no entries written)
        log_file = tmp_path / "behavioral_log.jsonl"
        assert not log_file.exists() or read_behavioral_log(log_file) == []
    finally:
        store.close()


def test_reflex_dry_run_does_not_emit_behavioral_log(tmp_path: Path):
    """dry_run=True must not write to behavioral_log even for journal arcs."""
    from datetime import UTC, datetime

    from brain.behavioral.log import read_behavioral_log
    from brain.bridge.chat import ChatResponse
    from brain.bridge.provider import LLMProvider
    from brain.engines.reflex import ReflexArc, ReflexEngine
    from brain.memory.store import MemoryStore

    class _FakeProvider(LLMProvider):
        def name(self):
            return "fake"

        def generate(self, prompt, *, system=None):
            return "x"

        def chat(self, messages, *, tools=None, options=None):
            return ChatResponse(content="x", tool_calls=[])

    arc = ReflexArc(
        name="self_check",
        description="d",
        trigger={"vulnerability": 8.0},
        days_since_human_min=0.0,
        cooldown_hours=12.0,
        action="generate_journal",
        output_memory_type="journal_entry",
        prompt_template="t",
    )

    store = MemoryStore(tmp_path / "memories.db")
    try:
        engine = ReflexEngine(
            store=store,
            provider=_FakeProvider(),
            persona_name="t",
            persona_system_prompt="You are t.",
            arcs_path=tmp_path / "reflex_arcs.json",
            log_path=tmp_path / "reflex_log.json",
            default_arcs_path=tmp_path / "default_arcs.json",
        )
        engine._fire(arc, {"vulnerability": 9.0}, 0.0, [], datetime.now(UTC), dry_run=True)
        log_file = tmp_path / "behavioral_log.jsonl"
        assert not log_file.exists() or read_behavioral_log(log_file) == []
    finally:
        store.close()


# ---- Task 17: reflex_firing initiate candidate emission ----


def test_reflex_firing_above_threshold_emits_initiate_candidate(tmp_path: Path):
    """A qualifying reflex arc fire emits a reflex_firing candidate to the
    initiate queue. Confidence is always 1.0 (threshold-based, deterministic),
    and flinch_intensity maps to the max trigger_state value. The gate defaults
    require flinch_intensity >= 0.60, which 8.0 satisfies easily."""
    from brain.bridge.chat import ChatResponse
    from brain.bridge.provider import LLMProvider
    from brain.initiate.emit import read_candidates

    class _FakeProvider(LLMProvider):
        def name(self):
            return "fake"

        def generate(self, prompt, *, system=None):
            return "reflex output"

        def chat(self, messages, *, tools=None, options=None):
            return ChatResponse(content="reflex output", tool_calls=[])

    arc = ReflexArc(
        name="loneliness_journal",
        description="loneliness overwhelmed",
        trigger={"loneliness": 7.0},
        days_since_human_min=0.0,
        cooldown_hours=12.0,
        action="generate_journal",
        output_memory_type="reflex_journal",
        prompt_template="loneliness is {loneliness}, write.",
    )

    store = MemoryStore(tmp_path / "memories.db")
    try:
        engine = ReflexEngine(
            store=store,
            provider=_FakeProvider(),
            persona_name="testpersona",
            persona_system_prompt="You are testpersona.",
            arcs_path=tmp_path / "reflex_arcs.json",
            log_path=tmp_path / "reflex_log.json",
            default_arcs_path=tmp_path / "default_arcs.json",
        )
        fire = engine._fire(arc, {"loneliness": 8.0}, 0.0, [], datetime.now(UTC), dry_run=False)
        assert fire.output_memory_id is not None

        candidates = read_candidates(tmp_path)
        reflex_candidates = [c for c in candidates if c.source == "reflex_firing"]
        assert len(reflex_candidates) == 1
        c = reflex_candidates[0]
        assert c.source_id == fire.output_memory_id
        meta = c.semantic_context.source_meta or {}
        assert meta.get("pattern_id") == "loneliness_journal"
        assert meta.get("confidence") == 1.0
        assert meta.get("flinch_intensity") == 8.0
    finally:
        store.close()


def test_reflex_firing_below_threshold_does_not_emit_candidate(tmp_path: Path):
    """A reflex arc fire where flinch_intensity is below the gate threshold
    (default 0.60) does NOT emit a candidate. We set the threshold very high
    via gate_thresholds.json so even a moderate trigger_state is blocked."""
    import json as _json

    from brain.bridge.chat import ChatResponse
    from brain.bridge.provider import LLMProvider
    from brain.initiate.emit import read_candidates

    # Set reflex_flinch_intensity_min to 999.0 so any real arc trigger fails.
    thresholds_file = tmp_path / "gate_thresholds.json"
    thresholds_file.write_text(
        _json.dumps({"reflex_flinch_intensity_min": 999.0}), encoding="utf-8"
    )

    class _FakeProvider(LLMProvider):
        def name(self):
            return "fake"

        def generate(self, prompt, *, system=None):
            return "reflex output"

        def chat(self, messages, *, tools=None, options=None):
            return ChatResponse(content="reflex output", tool_calls=[])

    arc = ReflexArc(
        name="defiance_burst",
        description="defiance overwhelmed",
        trigger={"defiance": 5.0},
        days_since_human_min=0.0,
        cooldown_hours=12.0,
        action="generate_journal",
        output_memory_type="reflex_journal",
        prompt_template="defiance is {defiance}, write.",
    )

    store = MemoryStore(tmp_path / "memories.db")
    try:
        engine = ReflexEngine(
            store=store,
            provider=_FakeProvider(),
            persona_name="testpersona",
            persona_system_prompt="You are testpersona.",
            arcs_path=tmp_path / "reflex_arcs.json",
            log_path=tmp_path / "reflex_log.json",
            default_arcs_path=tmp_path / "default_arcs.json",
        )
        fire = engine._fire(arc, {"defiance": 7.0}, 0.0, [], datetime.now(UTC), dry_run=False)
        assert fire.output_memory_id is not None

        # The reflex fire itself succeeds, but the initiate candidate queue stays empty.
        candidates = read_candidates(tmp_path)
        reflex_candidates = [c for c in candidates if c.source == "reflex_firing"]
        assert len(reflex_candidates) == 0

        # A gate rejection entry must have been recorded.
        rejection_file = tmp_path / "gate_rejections.jsonl"
        assert rejection_file.exists()
        lines = [ln for ln in rejection_file.read_text().splitlines() if ln.strip()]
        assert len(lines) >= 1
        row = _json.loads(lines[0])
        assert row["source"] == "reflex_firing"
        assert row["gate_name"] == "flinch_intensity_min"
    finally:
        store.close()


# ---- spelling variants of an emotion name in an arc ----


def _variant_arc_dict(name: str, trigger: dict, template: str = "t") -> dict:
    return {
        "name": name,
        "description": "d",
        "trigger": trigger,
        "days_since_human_min": 0,
        "cooldown_hours": 1.0,
        "action": "a",
        "output_memory_type": "reflex_journal",
        "prompt_template": template,
    }


def test_reflex_arc_from_dict_keys_trigger_by_canonical_name(tmp_path: Path, register_feelings):
    register_feelings("not_a_real_emotion", persona_dir=tmp_path)  # her vocabulary (file) holds it, so the load keeps the arc
    trigger = {"comfort-seeking": 5, "not_a_real_emotion": 6}
    expected = {"comfort_seeking": 5.0, "not_a_real_emotion": 6.0}  # an unknown name in canonical form is kept as is

    assert ReflexArc.from_dict(_variant_arc_dict("a", trigger)).trigger == expected

    path = tmp_path / "arcs.json"
    path.write_text(json.dumps({"version": 1, "arcs": [_variant_arc_dict("a", trigger)]}), encoding="utf-8")
    before = path.read_bytes()
    loaded = ReflexArcSet.load(path, default_path=DEFAULT_ARCS_PATH)

    assert loaded.arcs[0].trigger == expected
    assert path.read_bytes() == before  # the user's file keeps their spelling


@pytest.mark.parametrize(
    ("trigger", "expected"),
    [
        ({"comfort-seeking": 5, "Comfort_Seeking": 8}, 8.0),
        ({"Comfort_Seeking": 8, "comfort-seeking": 5}, 8.0),
        ({"comfort-seeking": 6, "Comfort_Seeking": 6}, 6.0),
    ],
)
def test_reflex_arc_trigger_spelling_variants_keep_the_higher_threshold(trigger, expected):
    arc = ReflexArc.from_dict(_variant_arc_dict("a", trigger))

    assert arc.trigger == {"comfort_seeking": expected}


@pytest.mark.parametrize("arc_spelling", ["comfort-seeking", "Comfort_Seeking"])
def test_run_tick_fires_a_variant_triggered_arc_on_the_canonical_channel(
    tmp_path: Path, emotion_engine_stub, arc_spelling: str
):
    arcs_path = tmp_path / "arcs.json"
    payload = {
        "version": 1,
        "arcs": [
            _variant_arc_dict("variant_arc", {arc_spelling: 5}),
            # an unregistered look-alike of a registered name must not merge into the channel
            _variant_arc_dict("look_alike_arc", {"comfort": 5}),
        ],
    }
    arcs_path.write_text(json.dumps(payload), encoding="utf-8")
    arcs_before = arcs_path.read_bytes()

    store = MemoryStore(tmp_path / "memories.db")
    try:
        _engine_reads(emotion_engine_stub, {"comfort_seeking": 8.0}, high={"comfort_seeking"})
        engine = _build_engine(tmp_path, store)
        engine.arcs_path = arcs_path
        result = engine.run_tick(dry_run=False)

        assert [f.arc_name for f in result.arcs_fired] == ["variant_arc"]
        assert result.arcs_fired[0].trigger_state == {"comfort_seeking": 8.0}
        # the look-alike's trigger name is not in her vocabulary: the arc is left out of the load (it could not fire), not merged
        assert all(s.arc_name != "look_alike_arc" for s in result.arcs_skipped)
        assert arcs_path.read_bytes() == arcs_before  # arcs file untouched
    finally:
        store.close()


def test_run_tick_prompt_resolves_variant_spelled_placeholders(tmp_path: Path, emotion_engine_stub):
    """A variant spelling of a present channel reads its value, `{no_such_field}` (not an emotion) stays "0", and an arc
    whose template names a registered emotion with no value does not fire."""
    (tmp_path / "present").mkdir()
    (tmp_path / "absent").mkdir()
    present, captured = _live_reflex(
        tmp_path / "present",
        emotion_engine_stub,
        {"comfort_seeking": 8.0},
        [_variant_arc_dict("a", {"comfort_seeking": 5}, "{comfort-seeking}|{Comfort_Seeking}|{no_such_field}")],
        stored={},
    )
    assert len(present.arcs_fired) == 1
    assert captured[0] == "8.0|8.0|0"

    absent, captured = _live_reflex(
        tmp_path / "absent",
        emotion_engine_stub,
        {"comfort_seeking": 8.0},
        [_variant_arc_dict("b", {"comfort_seeking": 5}, "{comfort-seeking}|{love}")],
        stored={},
    )
    assert absent.arcs_fired == ()
    assert any(s.arc_name == "b" and s.reason == "template_emotion_absent" for s in absent.arcs_skipped)
    assert captured == []


# ── arcs read the engine's short averages ─────────────────────────────────────
#
# Each case seeds the file-backed store with values that CONTRADICT the stub's read, so an arc evaluated from the
# store would give a different answer. What fires an arc is `engine.feels_high` (the stub's `high` set), never a number:
# `high` defaults to every name in `readings`, and a case that wants "present but not high" passes `high=set()`.


def _live_reflex(
    tmp_path: Path,
    stub,
    readings: dict[str, float],
    arcs: list[dict],
    *,
    stored: dict[str, float],
    high: set[str] | None = None,
):
    from brain.emotion.engine import Reading

    arcs_path = tmp_path / "arcs.json"
    arcs_path.write_text(json.dumps({"version": 1, "arcs": arcs}), encoding="utf-8")
    captured: list[str] = []

    class CapturingProvider(FakeProvider):
        def generate(self, prompt, *, system=None):
            captured.append(prompt)
            return "ok"

    stub.high = set(readings) if high is None else set(high)
    stub.readings = {
        n: Reading(short=v, long=0.0, difference=0.0, shift=0) for n, v in readings.items()
    }
    store = MemoryStore(tmp_path / "memories.db")
    try:
        _seed_emotion_memory(store, stored)
        runner = ReflexEngine(
            store=store,
            provider=CapturingProvider(),
            persona_name="Nell",
            persona_system_prompt="",
            arcs_path=arcs_path,
            log_path=tmp_path / "log.json",
            default_arcs_path=DEFAULT_ARCS_PATH,
        )
        result = runner.run_tick(dry_run=False)
    finally:
        store.close()
    return result, captured


def _arc(name="live_arc", trigger=None, template="Love: {love}") -> dict:
    return {
        "name": name,
        "description": "d",
        "trigger": trigger if trigger is not None else {"love": 5},
        "days_since_human_min": 0,
        "cooldown_hours": 1.0,
        "action": "a",
        "output_memory_type": "reflex_journal",
        "prompt_template": template,
    }


def test_live_an_absent_emotion_fails_the_trigger_and_ranks_nothing(tmp_path: Path, emotion_engine_stub):
    result, captured = _live_reflex(
        tmp_path, emotion_engine_stub, {"grief": 6.0}, [_arc()], stored={"love": 9.0}
    )
    assert result.arcs_fired == ()
    assert [(s.arc_name, s.reason) for s in result.arcs_skipped] == [("live_arc", "trigger_not_met")]
    assert captured == []


def test_live_the_arcs_own_threshold_number_is_not_compared(tmp_path: Path, emotion_engine_stub):
    """A present value far above the arc's threshold does not fire it unless the engine calls the feeling high, and a
    value far below the threshold fires it when the engine does."""
    cases = {
        "above_threshold_not_high": ({"love": 10.0}, set(), 0),
        "below_threshold_high": ({"love": 0.5}, {"love"}, 1),
        "zero_threshold_present_not_high": ({"love": 0.0}, set(), 0),
        "zero_threshold_absent": ({"grief": 3.0}, {"love"}, 0),
    }
    for label, (readings, high, expected_fired) in cases.items():
        run_dir = tmp_path / label
        run_dir.mkdir()
        threshold = 0 if label.startswith("zero") else 5
        result, _ = _live_reflex(
            run_dir,
            emotion_engine_stub,
            readings,
            [_arc(trigger={"love": threshold})],
            stored={"love": 9.0},
            high=high,
        )
        assert len(result.arcs_fired) == expected_fired, label


def test_live_every_emotion_a_trigger_names_must_be_high(tmp_path: Path, emotion_engine_stub):
    arc = _arc(trigger={"love": 5, "grief": 5}, template="{love}|{grief}")
    (tmp_path / "both").mkdir()
    both, _ = _live_reflex(
        tmp_path / "both",
        emotion_engine_stub,
        {"love": 0.5, "grief": 0.5},
        [arc],
        stored={},
        high={"love", "grief"},
    )
    assert len(both.arcs_fired) == 1
    (tmp_path / "one").mkdir()
    one, _ = _live_reflex(
        tmp_path / "one",
        emotion_engine_stub,
        {"love": 10.0, "grief": 10.0},
        [arc],
        stored={},
        high={"love"},
    )
    assert one.arcs_fired == ()


@pytest.mark.parametrize(
    "arc_name", ["creative_pitch", "loneliness_journal", "self_check", "defiance_burst"]
)
def test_live_each_default_arc_fires_on_the_engine_saying_high_not_on_a_level(
    tmp_path: Path, emotion_engine_stub, arc_name: str, register_feelings
):
    arcs = [
        a
        for a in json.loads(DEFAULT_ARCS_PATH.read_text(encoding="utf-8"))["arcs"]
        if a["name"] == arc_name
    ]
    assert len(arcs) == 1
    register_feelings(*arcs[0]["trigger"], persona_dir=tmp_path)  # her vocabulary (file) holds the arc's trigger names
    arcs[0]["days_since_human_min"] = 0  # the day-count gate is not what is under test
    emotion = next(iter(arcs[0]["trigger"]))
    (tmp_path / "low").mkdir()
    register_feelings(*arcs[0]["trigger"], persona_dir=tmp_path / "low")
    fired, _ = _live_reflex(
        tmp_path / "low", emotion_engine_stub, {emotion: 0.5}, arcs, stored={}, high={emotion}
    )
    assert [f.arc_name for f in fired.arcs_fired] == [arc_name]
    (tmp_path / "top").mkdir()
    register_feelings(*arcs[0]["trigger"], persona_dir=tmp_path / "top")
    quiet, _ = _live_reflex(
        tmp_path / "top", emotion_engine_stub, {emotion: 10.0}, arcs, stored={}, high=set()
    )
    assert quiet.arcs_fired == ()


def test_live_a_template_naming_an_emotion_with_no_value_does_not_fire(
    tmp_path: Path, emotion_engine_stub
):
    result, captured = _live_reflex(
        tmp_path,
        emotion_engine_stub,
        {"love": 7.0},
        [_arc(template="Grief: {grief} Love: {love}")],
        stored={"love": 7.0, "grief": 8.0},
    )
    assert result.arcs_fired == ()
    assert [(s.arc_name, s.reason) for s in result.arcs_skipped] == [("live_arc", "template_emotion_absent")]
    assert captured == []
    assert not (tmp_path / "log.json").exists()


def test_live_a_template_whose_placeholders_are_all_present_fires_and_a_present_zero_renders_as_0_0(
    tmp_path: Path, emotion_engine_stub
):
    result, captured = _live_reflex(
        tmp_path,
        emotion_engine_stub,
        {"love": 7.0, "grief": 0.0},
        [_arc(template="Grief: {grief} Love: {love} Other: {no_such_field}")],
        stored={"love": 1.0},
    )
    assert len(result.arcs_fired) == 1
    assert captured == ["Grief: 0.0 Love: 7.0 Other: 0"]


def test_live_a_variant_spelling_of_a_present_emotion_fires_and_renders_its_value(
    tmp_path: Path, emotion_engine_stub
):
    result, captured = _live_reflex(
        tmp_path,
        emotion_engine_stub,
        {"love": 7.0, "comfort_seeking": 4.0},
        [_arc(template="{Love}|{comfort-seeking}")],
        stored={"love": 1.0},
    )
    assert len(result.arcs_fired) == 1
    assert captured == ["7.0|4.0"]


def test_live_ranking_and_trigger_state_use_the_engine_values(tmp_path: Path, emotion_engine_stub):
    arcs = [_arc(name="low", trigger={"love": 5}), _arc(name="high", trigger={"grief": 5})]
    result, _ = _live_reflex(
        tmp_path, emotion_engine_stub, {"love": 6.0, "grief": 9.0}, arcs, stored={"love": 10.0}
    )
    assert [f.arc_name for f in result.arcs_fired] == ["high"]
    assert result.arcs_fired[0].trigger_state == {"grief": 9.0}


def test_live_ranking_orders_by_value_minus_the_arcs_own_threshold(tmp_path: Path, emotion_engine_stub):
    """Both arcs fire (the engine calls both feelings high). S52 and S53 change when an arc fires, not how eligible arcs are
    ordered: the ranking stays the sum of value minus the arc's own threshold. `a` wins (6.0 - 5 = +1 against 8.0 - 9 = -1);
    ranked by the short averages alone, `b` would win (8.0 against 6.0)."""
    arcs = [_arc(name="a", trigger={"love": 5}), _arc(name="b", trigger={"grief": 9})]
    result, _ = _live_reflex(
        tmp_path, emotion_engine_stub, {"love": 6.0, "grief": 8.0}, arcs, stored={}
    )
    assert [f.arc_name for f in result.arcs_fired] == ["a"]


# ── the tick loads only the memories the prompt prints ────────────────────────
#
# The arc prompt's `memory_summary` prints the first 140 characters of the three newest active memories. The tick
# reads those three rows, and only when it is about to render a prompt; it never loads the whole store.


def _spied_reflex(tmp_path: Path, stub, *, high: set[str], count: int = 5):
    """A reflex engine on a file-backed store of `count` active memories (oldest first, distinct times), with the
    store's `list_active` recorded. Returns (runner, store, calls, prompts, newest_first_contents)."""
    from dataclasses import replace

    from brain.emotion.engine import Reading

    stub.high = set(high)
    stub.readings = {"love": Reading(short=8.0, long=0.0, difference=0.0, shift=0)}
    arcs_path = tmp_path / "arcs.json"
    arcs_path.write_text(
        json.dumps(
            {
                "version": 1,
                "arcs": [
                    {
                        "name": "spy_arc",
                        "description": "d",
                        "trigger": {"love": 5},
                        "days_since_human_min": 0,
                        "cooldown_hours": 1.0,
                        "action": "a",
                        "output_memory_type": "reflex_journal",
                        "prompt_template": "Recent:\n{memory_summary}",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    prompts: list[str] = []

    class CapturingProvider(FakeProvider):
        def generate(self, prompt, *, system=None):
            prompts.append(prompt)
            return "ok"

    store = MemoryStore(tmp_path / "memories.db")
    base = datetime(2026, 1, 1, tzinfo=UTC)
    contents = []
    for i in range(count):
        content = f"memory number {i} " + "x" * 200
        contents.append(content)
        mem = Memory.create_new(content=content, memory_type="observation", domain="brain")
        store.create(replace(mem, created_at=base + timedelta(hours=i)))
    for i in range(4):  # newer, of a type no prompt is shown (#550)
        mem = Memory.create_new(content=f"trace {i}", memory_type="monologue_trace", domain="brain")
        store.create(replace(mem, created_at=base + timedelta(hours=count + i)))

    calls: list[int | None] = []
    real_list_active = store.list_active

    def spy(limit=None, **kw):
        calls.append(limit)
        return real_list_active(limit=limit, **kw)

    store.list_active = spy  # type: ignore[method-assign]
    runner = ReflexEngine(
        store=store,
        provider=CapturingProvider(),
        persona_name="Nell",
        persona_system_prompt="",
        arcs_path=arcs_path,
        log_path=tmp_path / "log.json",
        default_arcs_path=DEFAULT_ARCS_PATH,
    )
    return runner, store, calls, prompts, list(reversed(contents))


def test_a_fired_tick_loads_only_the_three_newest_memories_and_prints_the_same_lines(
    tmp_path: Path, emotion_engine_stub
):
    runner, store, calls, prompts, newest_first = _spied_reflex(tmp_path, emotion_engine_stub, high={"love"})
    try:
        result = runner.run_tick(dry_run=False)
    finally:
        store.close()
    assert len(result.arcs_fired) == 1
    assert calls == [3]
    assert prompts == ["Recent:\n" + "\n".join(f"- {c[:140]}" for c in newest_first[:3])]


def test_a_tick_with_no_eligible_arc_loads_no_memories(tmp_path: Path, emotion_engine_stub):
    runner, store, calls, prompts, _ = _spied_reflex(tmp_path, emotion_engine_stub, high=set())
    try:
        result = runner.run_tick(dry_run=False)
    finally:
        store.close()
    assert result.arcs_fired == ()
    assert calls == []
    assert prompts == []


def test_a_dry_run_loads_no_memories(tmp_path: Path, emotion_engine_stub):
    runner, store, calls, _, _ = _spied_reflex(tmp_path, emotion_engine_stub, high={"love"})
    try:
        result = runner.run_tick(dry_run=True)
    finally:
        store.close()
    assert result.would_fire == "spy_arc"
    assert calls == []


def test_a_tick_that_gets_no_background_slot_loads_no_memories(tmp_path: Path, emotion_engine_stub, monkeypatch):
    from brain.bridge import cli_throttle

    monkeypatch.setattr(cli_throttle, "acquire_background", lambda **_kw: False)
    runner, store, calls, prompts, _ = _spied_reflex(tmp_path, emotion_engine_stub, high={"love"})
    try:
        result = runner.run_tick(dry_run=False)
    finally:
        store.close()
    assert result.arcs_fired == ()
    assert calls == []
    assert prompts == []


# ---- #801 section 6: trigger names are checked when the arcs are read ----


def test_an_arc_with_a_trigger_name_her_vocabulary_lacks_is_left_out_of_the_load_and_the_file_is_not_rewritten(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    import logging

    path = tmp_path / "arcs.json"
    payload = {"version": 1, "arcs": [_variant_arc_dict("known", {"Joy": 5}), _variant_arc_dict("stray", {"joy": 5, "stray_zz_word": 4})]}
    path.write_text(json.dumps(payload), encoding="utf-8")
    before = path.read_bytes()
    with caplog.at_level(logging.WARNING, logger="brain.engines.reflex"):
        loaded = ReflexArcSet.load(path, default_path=DEFAULT_ARCS_PATH)
    assert [a.name for a in loaded.arcs] == ["known"]
    assert any("stray" in r.getMessage() and "stray_zz_word" in r.getMessage() for r in caplog.records)
    assert path.read_bytes() == before
    assert sorted(p.name for p in tmp_path.iterdir()) == ["arcs.json"]  # reading the arcs added no name to her vocabulary


def test_reading_the_arcs_never_adds_a_name_even_in_the_owner(tmp_path: Path) -> None:
    from brain.emotion import vocabulary

    vocabulary.set_bridge_owner(True)  # tests/conftest.py puts the flag back
    path = tmp_path / "arcs.json"
    path.write_text(json.dumps({"version": 1, "arcs": [_variant_arc_dict("stray", {"stray_zz_word": 4})]}), encoding="utf-8")
    assert ReflexArcSet.load(path, default_path=DEFAULT_ARCS_PATH).arcs == ()
    assert vocabulary.get("stray_zz_word") is None
    assert not (tmp_path / "emotion_vocabulary.json").exists()
