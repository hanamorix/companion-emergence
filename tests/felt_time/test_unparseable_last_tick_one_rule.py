"""A saved last tick that does not parse counts as none, in every place the tick reads it (#676 D12 with #650 spec 2.4, 2.8).

One rule (`anchors._parse_ts`): the interval start, the energy step's interval, the daily +2, the lived-age step and the
felt-time start anchor (`first_tick_ts`) all see "no last tick". Two forms: a garbage string (only reachable in memory, the
loader rejects it) and a naive ISO stamp (which the loader accepts and `_parse_ts` rejects, so a real file can carry it).
"""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from brain.body import energy
from brain.body.energy import EnergyInputs
from brain.emotion import engine_utils
from brain.felt_time import FeltTime, TickContext
from brain.felt_time.lived_age import _MIGRATION_SEED_RATE, IntensityDrivers
from brain.felt_time.state import FeltTimeState, persist

T0 = datetime(2026, 11, 26, 12, 0, tzinfo=UTC)
WALL_S = 900.0
BIG_BEAT = 10**6  # no caught-up heartbeats, so one tick is one step


def _ft_with_last_tick(persona_dir: Path, last_tick_ts: str, *, level: float = 3.0, via_file: bool) -> FeltTime:
    state = replace(FeltTimeState.cold_start(), energy_level=level, last_tick_ts=last_tick_ts, lived_age_hours=10.0)
    if via_file:
        persist(state, persona_dir)
        return FeltTime(persona_dir=persona_dir)
    ft = FeltTime(persona_dir=persona_dir)
    ft._state = state
    return ft


def _inputs(start: datetime, engine_day: str | None) -> EnergyInputs:
    extra = {} if engine_day is None else {"engine_day": engine_day}
    return EnergyInputs(
        interval_start=start,
        heartbeat_s=BIG_BEAT,
        short={},
        long={},
        high=frozenset(),
        messages=(),
        persona_start_at=None,
        **extra,
    )


def _ctx(energy_inputs: EnergyInputs | None) -> TickContext:
    return TickContext(
        now_iso=T0.isoformat(),
        heartbeats_in_tick=1,
        chat_turns_in_tick=0,
        reflex_firings_in_tick=0,
        wall_clock_s_in_tick=WALL_S,
        drivers=IntensityDrivers(),
        energy=energy_inputs,
    )


def _drift_only(level: float) -> float:
    return energy.step_heartbeat(level, short={}, high=frozenset(), messages=(), lh=0.0, dh=0.0, multipliers=energy.UsedTo())


FORMS = pytest.mark.parametrize(
    ("last_tick_ts", "via_file"),
    [("not a time", False), ("2026-11-25T12:00:00", True)],
    ids=["garbage-in-memory", "naive-stamp-from-file"],
)


@FORMS
def test_the_interval_starts_wall_seconds_before_now(tmp_path, last_tick_ts, via_file):
    ft = _ft_with_last_tick(tmp_path, last_tick_ts, via_file=via_file)
    assert ft.interval_start(T0, 600.0) == T0 - timedelta(seconds=600)


@FORMS
def test_the_tick_with_energy_inputs_runs_and_takes_the_plain_drift_and_no_daily_raise(tmp_path, last_tick_ts, via_file):
    ft = _ft_with_last_tick(tmp_path, last_tick_ts, via_file=via_file)
    # An engine day later than any day: with a parseable last tick on an earlier day this would add the capped +2.
    later_day = engine_utils.day_of(T0)
    ft.tick(_ctx(_inputs(ft.interval_start(T0, WALL_S), later_day)))
    assert ft.get_state().energy_level == pytest.approx(_drift_only(3.0), abs=1e-12)  # no +2: no last tick means no close
    assert ft.get_state().last_tick_ts == T0.isoformat()  # the tick saved, and the next one has a good last tick


@FORMS
def test_lived_age_advances_by_the_wall_seconds_like_a_missing_last_tick(tmp_path, last_tick_ts, via_file):
    ft = _ft_with_last_tick(tmp_path, last_tick_ts, via_file=via_file)
    control = _ft_with_last_tick(tmp_path / "control", T0.isoformat(), via_file=False)
    control._state = replace(control._state, last_tick_ts=None)
    ft.tick(_ctx(None))
    control.tick(_ctx(None))
    assert ft.get_state().lived_age_hours == pytest.approx(control.get_state().lived_age_hours, abs=1e-12)
    assert ft.get_state().lived_age_hours > 10.0


@FORMS
def test_the_start_anchor_is_now_like_a_missing_last_tick_not_back_dated_from_lived_age(tmp_path, last_tick_ts, via_file):
    ft = _ft_with_last_tick(tmp_path, last_tick_ts, via_file=via_file)  # lived age 10 h, no first_tick_ts
    ft.tick(_ctx(None))
    assert ft.get_state().first_tick_ts == T0.isoformat()
    # The control: a last tick that parses is the persona that predates the anchor, and is back-dated from its lived age.
    control = _ft_with_last_tick(tmp_path / "control", (T0 - timedelta(seconds=WALL_S)).isoformat(), via_file=False)
    control.tick(_ctx(None))
    assert control.get_state().first_tick_ts == (T0 - timedelta(hours=10.0 / _MIGRATION_SEED_RATE)).isoformat()
