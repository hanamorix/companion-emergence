"""#994: a job that ran while the computer's clock was ahead isn't held back by it once the clock is right again."""

from __future__ import annotations

from contextlib import closing
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from brain.bridge import central_cadence, model_tier, persisted_cadence
from brain.bridge.cli_throttle import ThrottleDeferred
from brain.bridge.provider import FakeProvider
from brain.engines.heartbeat import (
    HeartbeatConfig,
    HeartbeatEngine,
    HeartbeatResult,
    HeartbeatState,
)
from brain.growth.arc_storage import append_removed_arc
from brain.growth.crystallizers.reflex import _build_corpus
from brain.growth.scheduler import GrowthTickResult
from brain.initiate.emit import emit_initiate_candidate
from brain.initiate.review import run_initiate_review_tick
from brain.initiate.schemas import SemanticContext
from brain.initiate.user_pattern import compute_user_presence
from brain.kindled_link.cadence import save_tick_cadence, tick_is_due
from brain.kindled_link.relationship import reflection_is_due, save_reflection_cadence
from brain.memory.hebbian import HebbianMatrix
from brain.memory.store import MemoryStore
from brain.self_model import cadence as self_model_cadence
from brain.soul import cadence as soul_cadence

NOW = datetime(2026, 12, 25, 12, tzinfo=UTC)
HOUR = 3600.0


def _central(persona: Path, ran_at: datetime, now: datetime) -> bool:
    runs: list[datetime] = []
    clock = {"now": ran_at}
    job = central_cadence.GatedJob(
        "maintenance", run=lambda: runs.append(clock["now"]), cadence_file="maintenance_cadence.json", interval_s=6 * HOUR
    )

    def one_pass() -> None:
        central_cadence.run_central_pass(
            persona, [job], is_idle=lambda: True, slot_available=lambda: True, now_wall=lambda: clock["now"]
        )

    persisted_cadence.save_cadence(persona, "maintenance_cadence.json", persisted_cadence.CadenceState(next_at=ran_at))
    one_pass()
    assert runs == [ran_at]
    clock["now"] = now
    one_pass()
    return len(runs) == 2


def _soul(persona: Path, ran_at: datetime, now: datetime) -> bool:
    ran = soul_cadence.compute_next_state(
        now=ran_at, model_failures=0, eligible_pending=0, normal_interval_s=6 * HOUR, prev_failures=0
    )
    soul_cadence.save_cadence_state(persona, ran)
    return soul_cadence.is_due(soul_cadence.load_cadence_state(persona), now=now, normal_interval_s=6 * HOUR)


def _self_model(persona: Path, ran_at: datetime, now: datetime) -> bool:
    start = self_model_cadence.SelfModelCadenceState(next_reflection_at=None, consecutive_failures=0)
    self_model_cadence.save(persona, self_model_cadence.compute_next_state(start, outcome="clean", now=ran_at))
    return self_model_cadence.is_due(self_model_cadence.load(persona), now=now)


def _daily_presence(persona: Path, ran_at: datetime, now: datetime) -> bool:
    def next_run(at: datetime) -> datetime | None:
        compute_user_presence(persona, _now=at)
        return persisted_cadence.load_cadence(persona, "presence_daily_cadence.json").next_at

    ran_at = now + 4 * (ran_at - now)  # this one has a fixed interval of a day
    assert next_run(ran_at) == ran_at + timedelta(days=1)
    return next_run(now) == now + timedelta(days=1)


def _heartbeat(persona: Path, ran_at: datetime, now: datetime) -> tuple[HeartbeatResult, bool]:
    """A dry tick after a dream and a growth check at `ran_at`, both every six hours; the second value: did growth run. The
    tick reads the real clock, so the times move along with it."""
    real = datetime.now(UTC)
    HeartbeatConfig(dream_every_hours=6, growth_every_hours=6).save(persona / "heartbeat_config.json")
    state = HeartbeatState.fresh("open")
    state.last_dream_at = state.last_growth_at = real + (ran_at - now)
    state.save(persona / "heartbeat_state.json")
    grown = MagicMock(return_value=GrowthTickResult(emotions_added=0, proposals_seen=0, proposals_rejected=0))
    with (
        closing(MemoryStore(persona / "memories.db")) as store,
        closing(HebbianMatrix(":memory:")) as hebbian,
        patch("brain.growth.scheduler.run_growth_tick", grown),
    ):
        result = HeartbeatEngine(
            store=store, hebbian=hebbian, provider=FakeProvider(), persona_name="Nell", persona_system_prompt="You are Nell.",
            state_path=persona / "heartbeat_state.json", config_path=persona / "heartbeat_config.json",
            dream_log_path=persona / "dreams.log.jsonl", heartbeat_log_path=persona / "heartbeats.log.jsonl",
            interests_path=persona / "interests.json",
        ).run_tick(trigger="manual", dry_run=True)
    return result, grown.called


def _dream(persona: Path, ran_at: datetime, now: datetime) -> bool:
    return _heartbeat(persona, ran_at, now)[0].dream_gated_reason != "not_due"


def _growth(persona: Path, ran_at: datetime, now: datetime) -> bool:
    return _heartbeat(persona, ran_at, now)[1]


def _kindled_tick(persona: Path, ran_at: datetime, now: datetime) -> bool:
    save_tick_cadence(persona, ran_at)
    return tick_is_due(persona, now, interval_minutes=360)


def _kindled_reflection(persona: Path, ran_at: datetime, now: datetime) -> bool:
    save_reflection_cadence(persona, "peer", ran_at)
    return reflection_is_due(persona, "peer", now, interval_hours=6)


every_schedule = pytest.mark.parametrize(
    "due_after_running_at",
    [_central, _soul, _self_model, _daily_presence, _dream, _growth, _kindled_tick, _kindled_reflection],
)


def _due_with_the_clock_ahead_by(tmp_path: Path, due_after_running_at, *ahead: timedelta) -> list[bool]:
    due = []
    for n, by in enumerate(ahead):
        persona = tmp_path / str(n)
        persona.mkdir()
        due.append(due_after_running_at(persona, NOW + by, NOW))
    return due


@every_schedule
def test_a_job_is_due_again_once_the_clock_is_right(tmp_path: Path, due_after_running_at) -> None:
    ahead = timedelta(hours=6, minutes=1), timedelta(days=365)
    assert _due_with_the_clock_ahead_by(tmp_path, due_after_running_at, *ahead) == [True, True]


@pytest.mark.no_base_failure(reason="keeps what already works: a small correction of the clock must not run every job twice")
@every_schedule
def test_a_clock_set_back_a_little_does_not_run_a_job_twice(tmp_path: Path, due_after_running_at) -> None:
    ahead = timedelta(seconds=2), timedelta(hours=5, minutes=59)
    assert _due_with_the_clock_ahead_by(tmp_path, due_after_running_at, *ahead) == [False, False]


def test_the_reach_out_gate_reads_no_negative_age(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The review is due at once after such a clock, with an impulse in its queue that was written under it."""
    asked: list[str] = []

    class _Gate(FakeProvider):
        def generate(self, prompt: str, *, system: str | None = None) -> str:
            asked.append(prompt)
            raise ThrottleDeferred("not now")

    monkeypatch.setattr(model_tier, "build_tier_provider", lambda *_a, **_k: _Gate())
    emit_initiate_candidate(
        tmp_path, kind="message", source="dream", source_id="d1", semantic_context=SemanticContext(), now=NOW + timedelta(days=365)
    )
    run_initiate_review_tick(tmp_path, provider=FakeProvider(), voice_template="", now=NOW)
    assert len(asked) == 1 and "ts: 0 min ago" in asked[0]


def test_the_growth_check_reads_no_more_days_than_there_are(tmp_path: Path) -> None:
    arc = SimpleNamespace(name="old_arc", trigger={}, description="d", prompt_template="p")
    append_removed_arc(tmp_path, arc=arc, removed_at=NOW + timedelta(days=365), removed_by="user_edit", reasoning=None)
    with closing(MemoryStore(tmp_path / "memories.db")) as store:
        corpus = _build_corpus(
            store=store, persona_dir=tmp_path, persona_name="Canary", persona_pronouns=None, current_arcs=[],
            removed_arc_names={"old_arc"}, emotion_vocabulary=[], now=NOW, look_back_days=30,
        )
    assert [removed["days_remaining_in_graveyard"] for removed in corpus["recently_removed_arcs"]] == [15]
