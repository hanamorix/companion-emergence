"""The pure body energy step (#650 spec section 2): the curve, the used-to multipliers and their week gate, mood, the message
bracket, the drift, the single hold, the long-average fold and the caught-up heartbeats. The worked numbers are the spec's
section 8 values."""

from __future__ import annotations

import math
import random
from datetime import UTC, datetime, timedelta

import pytest

from brain import dev_constants
from brain.body import energy
from brain.body.energy import EnergyCarry, EnergyInputs, EnergyMessage, UsedTo
from brain.emotion import engine_utils

HER = EnergyMessage(weight=1.0, length_factor=1.0)
USER = EnergyMessage(weight=0.5, length_factor=1.0)
T0 = datetime(2026, 11, 26, 12, 0, tzinfo=UTC)
# The week weight at the supervisor's 900 s heartbeat (spec 2.2, A12).
WEEK_900 = 620.5469
BASELINE_CURVE = 0.96049  # m(6.5), spec A4


def _step(level, *, short=None, high=(), messages=(), x=0.0, multipliers=None):
    return energy.step_heartbeat(
        level,
        short=short or {},
        high=frozenset(high),
        messages=tuple(messages),
        x=x,
        multipliers=multipliers or UsedTo(),
    )


def _no_drift(monkeypatch):
    monkeypatch.setattr(dev_constants, "BODY_ENERGY_DRIFT_STEP", 0.0)


# ── A4 the curve ────────────────────────────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("level", "want"),
    [(1.0, 0.2), (2.0, 0.51605), (4.0, 0.91111), (5.5, 1.0), (6.5, 0.96049), (8.0, 0.75309), (10.0, 0.2)],
)
def test_the_curve_has_the_spec_values(level, want):
    assert energy.curve(level) == pytest.approx(want, abs=5e-6)


def test_the_curve_follows_the_end_value_and_the_scale_limits(monkeypatch):
    monkeypatch.setattr(dev_constants, "BODY_ENERGY_CURVE_END", 0.5)
    assert energy.curve(1.0) == pytest.approx(0.5, abs=1e-12)
    assert energy.curve(10.0) == pytest.approx(0.5, abs=1e-12)
    assert energy.curve(5.5) == pytest.approx(1.0, abs=1e-12)
    monkeypatch.setattr(dev_constants, "BODY_ENERGY_MIN", 0.0)
    monkeypatch.setattr(dev_constants, "BODY_ENERGY_MAX", 8.0)
    assert energy.curve(4.0) == pytest.approx(1.0, abs=1e-12)  # the middle of the new scale
    assert energy.curve(0.0) == pytest.approx(0.5, abs=1e-12)


def test_a_rise_and_a_drop_use_the_same_curve_and_differ_only_by_u(monkeypatch):
    _no_drift(monkeypatch)
    cost = dev_constants.BODY_ENERGY_STEP
    # A message at 6.5 drops by cost x m; with U_drop 2 it drops twice as far. A lift at 6.5 (x big) rises by the bracket x m.
    assert _step(6.5, messages=[HER]) == pytest.approx(6.5 - cost * energy.curve(6.5), abs=1e-12)
    assert _step(6.5, messages=[HER], multipliers=UsedTo(u_drop=2.0)) == pytest.approx(
        6.5 - 2.0 * cost * energy.curve(6.5), abs=1e-12
    )
    assert _step(6.5, x=1.0, messages=[HER]) == pytest.approx(6.5 + (1.0 - cost) * energy.curve(6.5), abs=1e-12)
    assert _step(6.5, x=1.0, messages=[HER], multipliers=UsedTo(u_rise=2.0)) == pytest.approx(
        6.5 + 2.0 * (1.0 - cost) * energy.curve(6.5), abs=1e-12
    )


# ── A5, A6, A19 the drift ───────────────────────────────────────────────────────────────────────────────────────────


def _drift_steps(start, n, short=None):
    level = start
    for _ in range(n):
        level = _step(level, short=short)
    return level


@pytest.mark.parametrize(
    ("start", "steps", "want"),
    [
        (1.0, 47, 6.3297),
        (1.0, 48, 6.5),
        (10.0, 36, 6.5722),
        (10.0, 37, 6.5),
        (4.0, 14, 6.3919),
        (4.0, 15, 6.5),
    ],
)
def test_drift_alone_reaches_the_baseline_and_stops(start, steps, want):
    assert _drift_steps(start, steps) == pytest.approx(want, abs=5e-5)


def test_the_drift_step_is_the_spec_value_on_the_curve():
    assert dev_constants.BODY_ENERGY_DRIFT_STEP == 0.1753
    assert _step(1.0) == pytest.approx(1.0 + 0.1753 * 0.2, abs=1e-12)  # one step from 1: step x m(1)
    assert _step(4.0) == pytest.approx(4.0 + 0.1753 * 0.91111, abs=1e-5)
    assert _step(8.0) == pytest.approx(8.0 - 0.1753 * 0.75309, abs=1e-5)


def test_drift_never_passes_the_baseline_and_stays():
    assert _drift_steps(1.0, 200) == 6.5
    assert _drift_steps(10.0, 200) == 6.5
    assert _step(6.45) == 6.5  # the last step is cut at the baseline
    assert _step(6.5) == 6.5


def test_drift_with_peace_8_is_paced_by_the_strongest_calm_feeling():
    assert _step(1.0, short={"peace": 8.0}) == pytest.approx(1.0 + 0.1753 * 1.8 * 0.2, abs=1e-12)
    assert _step(5.0, short={"peace": 8.0}) == pytest.approx(5.0 + 0.1753 * 1.8 * energy.curve(5.0), abs=1e-12)
    assert _step(5.0, short={"peace": 8.0, "calm": 3.0}) == pytest.approx(
        5.0 + 0.1753 * 1.8 * energy.curve(5.0), abs=1e-12
    )
    assert _drift_steps(1.0, 27, {"peace": 8.0}) == pytest.approx(6.4955, abs=5e-5)
    assert _drift_steps(1.0, 28, {"peace": 8.0}) == 6.5


def test_drift_acts_in_a_heartbeat_with_messages_and_in_one_without():
    drift_only = _step(4.0)
    assert drift_only == pytest.approx(4.0 + 0.1753 * 0.91111, abs=1e-5)
    with_message = _step(4.0, messages=[HER])
    assert with_message == pytest.approx(
        4.0 + 0.1753 * energy.curve(4.0) - 0.375 * energy.curve(4.0), abs=1e-12
    )


# ── A7 mood ─────────────────────────────────────────────────────────────────────────────────────────────────────────


def test_mood_lift_and_drain_at_level_4(monkeypatch):
    _no_drift(monkeypatch)
    short = {"joy": 8.0, "grief": 5.0}
    m4 = energy.curve(4.0)
    assert _step(4.0, short={"joy": 8.0}, high={"joy"}) == pytest.approx(4.0 + 0.3 * m4, abs=1e-12)
    assert _step(4.0, short={"joy": 8.0}, high={"joy"}) == pytest.approx(4.0 + 0.3 * 0.91111, abs=1e-5)
    assert _step(4.0, short={"grief": 5.0}, high={"grief"}) == pytest.approx(4.0 - 0.1875 * m4, abs=1e-12)
    assert _step(4.0, short=short, high={"joy", "grief"}) == pytest.approx(4.0 + (0.3 - 0.1875) * m4, abs=1e-12)


def test_mood_at_the_baseline():
    assert _step(6.5, short={"joy": 8.0}, high={"joy"}) == pytest.approx(6.5 + 0.3 * BASELINE_CURVE, abs=1e-5)
    assert _step(6.5, short={"grief": 6.0}, high={"grief"}) == pytest.approx(6.5 - 0.225 * BASELINE_CURVE, abs=1e-5)


def test_a_feeling_that_is_not_high_contributes_nothing():
    assert _step(6.5, short={"joy": 9.0, "grief": 9.0}, high=()) == 6.5


def test_feelings_on_neither_list_contribute_nothing():
    short = {"anger": 9.0, "nostalgia": 9.0, "fear": 9.0, "contentment": 0.0}
    assert _step(6.5, short=short, high=set(short)) == 6.5


def test_the_lists_are_exactly_the_owner_set():
    assert dev_constants.BODY_ENERGY_LIFT_FEELINGS == ("joy", "love", "gratitude", "belonging", "defiance")
    for name in ("anger", "nostalgia", "fear", "contentment"):
        assert name not in dev_constants.BODY_ENERGY_LIFT_FEELINGS + dev_constants.BODY_ENERGY_DRAIN_FEELINGS


# ── A8, A21 length factor and the base cost ─────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(("ratio", "want"), [(0.25, 0.25), (0.5, 0.5), (1.0, 1.0), (2.0, 1.5), (4.0, 2.5)])
def test_length_factor(ratio, want):
    assert energy.length_factor(int(ratio * 40), 40.0) == pytest.approx(want, abs=1e-12)


def test_a_speaker_with_no_earlier_message_or_an_average_of_zero_gets_one():
    assert energy.length_factor(120, 0.0) == 1.0
    assert energy.length_factor(0, 0.0) == 1.0


def test_base_cost_at_the_baseline_with_no_feeling_effect():
    m = energy.curve(6.5)
    assert _step(6.5, messages=[HER]) == pytest.approx(6.5 - 0.375 * m, abs=1e-12)
    assert _step(6.5, messages=[HER]) == pytest.approx(6.5 - 0.375 * BASELINE_CURVE, abs=1e-5)
    assert _step(6.5, messages=[USER]) == pytest.approx(6.5 - 0.1875 * m, abs=1e-12)
    long_one = EnergyMessage(weight=1.0, length_factor=1.5)
    assert _step(6.5, messages=[long_one]) == pytest.approx(6.5 - 0.5625 * m, abs=1e-12)
    assert _step(6.5, messages=[HER, USER]) == pytest.approx(6.5 - 0.5625 * m, abs=1e-12)


def test_a_busy_heartbeat_follows_the_worked_numbers():
    m = energy.curve(6.5)
    assert _step(6.5, messages=[HER, USER] * 3) == pytest.approx(6.5 - 0.375 * 1.5 * 3 * m, abs=1e-12)
    assert _step(6.5, messages=[HER, USER] * 10) == pytest.approx(6.5 - 0.375 * 1.5 * 10 * m, abs=1e-12)


def test_the_hold_is_applied_once_to_the_sum_not_to_each_term():
    # The messages alone would take her far below 1, the mood adds a little back: one hold on the sum gives exactly 1.0,
    # a hold after each term would give more.
    result = _step(1.5, short={"joy": 8.0}, high={"joy"}, messages=[HER] * 20)
    assert result == energy.hold(1.0)
    assert result == 1.0


def test_a_sum_that_would_dip_below_one_in_the_middle_is_not_held_there():
    # Messages alone (-3 x 0.375 x m) would take 1.2 below 1, the mood (+0.375 x m for joy 10) and the drift bring it back
    # above: one hold on the sum leaves the exact sum; a hold after the messages would give 1.0 first and end higher.
    m = energy.curve(1.2)
    drift = 0.1753 * m
    result = _step(1.2, short={"joy": 10.0}, high={"joy"}, messages=[HER] * 3)
    exact = 1.2 + 0.375 * m - 3 * 0.375 * m + drift
    assert result == pytest.approx(exact, abs=1e-9)
    assert 1.0 < exact < 10.0  # the sum itself is on the scale: this is not the floor or the cap
    assert result != pytest.approx(1.0 + 0.375 * m + drift, abs=1e-6)  # what a hold after the messages would give


def test_the_level_stays_on_the_scale_and_a_stored_level_off_the_scale_is_held_first():
    assert _step(50.0, short={"joy": 9.0}, high={"joy"}) <= 10.0
    assert _step(0.0, messages=[HER]) == 1.0  # held to 1 first: the curve never goes negative
    assert _step(-3.0) >= 1.0
    # Exact values: the stored level is held to the scale before anything is worked out (a negative curve would show here).
    assert _step(50.0) == pytest.approx(10.0 - 0.1753 * 0.2, abs=1e-12)
    assert _step(-3.0) == pytest.approx(1.0 + 0.1753 * 0.2, abs=1e-12)
    # Each use site of the curve works from the held level: a rise bracket, a mood lift and a drop bracket, to exact values.
    assert _step(-3.0, x=1.0, messages=[HER]) == pytest.approx(1.0 + (1.0 - 0.375) * 0.2 + 0.1753 * 0.2, abs=1e-12)
    assert _step(-3.0, short={"joy": 8.0}, high={"joy"}) == pytest.approx(1.0 + 0.3 * 0.2 + 0.1753 * 0.2, abs=1e-12)
    assert _step(100.0, messages=[HER]) == pytest.approx(10.0 - 0.375 * 0.2 - 0.1753 * 0.2, abs=1e-12)


# ── A9, A23 the feeling movement X ─────────────────────────────────────────────────────────────────────────────────


def test_x_is_lift_moves_minus_drain_moves_over_ten():
    saved = {"joy": 4.0, "love": 1.0, "grief": 2.0}
    short = {"joy": 6.0, "love": 1.0, "grief": 5.0, "calm": 9.0}
    assert energy.feeling_movement(short, saved) == pytest.approx((2.0 - 3.0) / 10.0, abs=1e-12)


def test_x_is_zero_without_saved_values_or_a_reading():
    assert energy.feeling_movement({"joy": 9.0}, None) == 0.0
    assert energy.feeling_movement({}, {"joy": 9.0}) == 0.0


def test_x_counts_a_feeling_absent_on_one_side_as_zero():
    assert energy.feeling_movement({"joy": 3.0}, {}) == pytest.approx(0.3, abs=1e-12)
    assert energy.feeling_movement({}, {"joy": 3.0}) == 0.0  # nothing readable: no movement
    assert energy.feeling_movement({"love": 1.0}, {"joy": 3.0}) == pytest.approx((1.0 - 3.0) / 10.0, abs=1e-12)


def test_no_listed_feeling_moved_gives_the_base_cost_only():
    saved = {"joy": 4.0}
    assert energy.feeling_movement({"joy": 4.0}, saved) == 0.0
    assert _step(6.5, messages=[HER]) == pytest.approx(6.5 - 0.375 * energy.curve(6.5), abs=1e-12)


# ── A24 the bracket ─────────────────────────────────────────────────────────────────────────────────────────────────


def test_bracket_scaled_by_the_curve_by_its_sign_at_the_baseline():
    m = energy.curve(6.5)
    assert _step(6.5, x=0.3, messages=[HER]) == pytest.approx(6.5 - 0.075 * m, abs=1e-12)
    assert _step(6.5, x=0.3, messages=[HER]) == pytest.approx(6.5 - 0.075 * BASELINE_CURVE, abs=1e-5)
    assert _step(6.5, x=0.3, messages=[USER]) == pytest.approx(6.5 - 0.0375 * m, abs=1e-12)
    assert _step(6.5, x=0.3, messages=[HER, USER]) == pytest.approx(6.5 - 0.1125 * m, abs=1e-12)
    assert _step(6.5, x=0.5, messages=[HER]) == pytest.approx(6.5 + 0.125 * m, abs=1e-12)
    assert _step(6.5, x=0.5, messages=[HER, USER]) == pytest.approx(6.5 + 0.1875 * m, abs=1e-12)


def test_bracket_at_level_8():
    # The drift (a drop toward 6.5) is part of the step, so take it out.
    m8 = energy.curve(8.0)
    drift = 0.1753 * m8
    assert _step(8.0, x=0.3, messages=[HER]) == pytest.approx(8.0 - 0.075 * m8 - drift, abs=1e-12)
    assert _step(8.0, x=0.3, messages=[USER]) == pytest.approx(8.0 - 0.0375 * m8 - drift, abs=1e-12)
    assert _step(8.0, x=0.3, messages=[HER]) == pytest.approx(8.0 - 0.075 * 0.75309 - 0.1753 * 0.75309, abs=1e-5)


def test_bracket_with_the_feeling_part_shaped_by_r_only():
    m = energy.curve(6.5)
    used_to_positive = UsedTo(k=4.0, positive=True)
    # Used to positive, k 4: a lift of 0.6 counts 0.15 (then 0.375 comes off: a drop); a drain of 0.6 is weakened to 0.3.
    assert _step(6.5, x=0.6, messages=[HER], multipliers=used_to_positive) == pytest.approx(
        6.5 + (0.15 - 0.375) * m, abs=1e-12
    )
    assert _step(6.5, x=-0.6, messages=[HER], multipliers=used_to_positive) == pytest.approx(
        6.5 + (-0.3 - 0.375) * m, abs=1e-12
    )
    # Used to negative (the mirror): the lift is weakened to 0.3, the drain counts at 1 / k.
    used_to_negative = UsedTo(k=4.0, positive=False)
    assert _step(6.5, x=0.6, messages=[HER], multipliers=used_to_negative) == pytest.approx(
        6.5 + (0.3 - 0.375) * m, abs=1e-12
    )
    assert _step(6.5, x=-0.6, messages=[HER], multipliers=used_to_negative) == pytest.approx(
        6.5 + (-0.15 - 0.375) * m, abs=1e-12
    )
    # At k = 1 (the default) the feeling part is X itself.
    assert _step(6.5, x=0.6, messages=[HER]) == pytest.approx(6.5 + (0.6 - 0.375) * m, abs=1e-12)


def test_the_curve_acts_on_the_feeling_total_by_its_sign(monkeypatch):
    monkeypatch.setattr(dev_constants, "BODY_ENERGY_STEP", 0.0)
    _no_drift(monkeypatch)
    assert _step(3.0, x=0.1, messages=[HER]) == pytest.approx(3.0 + 0.1 * energy.curve(3.0), abs=1e-12)
    assert _step(8.0, x=0.1, messages=[HER]) == pytest.approx(8.0 + 0.1 * energy.curve(8.0), abs=1e-12)
    # X below 0 uses the same curve, with R's mirror weakening a lift side or counting a drain at 1 / k.
    assert _step(8.0, x=-0.1, messages=[HER], multipliers=UsedTo(k=4.0, positive=False)) == pytest.approx(
        8.0 - 0.1 / 4.0 * energy.curve(8.0), abs=1e-12
    )


# ── A25 which multiplier scales what ───────────────────────────────────────────────────────────────────────────────


def test_u_scales_the_drift_and_the_base_cost_but_k_does_not():
    # k and the side belong to R, which never touches the drift step or the base cost: a large k changes neither.
    for mult in (UsedTo(u_rise=2.0, u_drop=3.0, k=7.0, positive=False), UsedTo(u_rise=2.0, u_drop=3.0, k=7.0, positive=True)):
        assert _step(4.0, multipliers=mult) == pytest.approx(4.0 + 0.1753 * energy.curve(4.0) * 2.0, abs=1e-12)  # U_rise only
        assert _step(9.0, multipliers=mult) == pytest.approx(9.0 - 0.1753 * energy.curve(9.0) * 3.0, abs=1e-12)
        cost = 0.375 * energy.curve(6.5) * 3.0
        assert _step(6.5, messages=[HER], multipliers=mult) == pytest.approx(6.5 - cost, abs=1e-12)  # base cost: U_drop only


def test_mood_takes_u_on_each_sum_and_then_r():
    m = energy.curve(6.5)
    positive = UsedTo(u_rise=1.2, u_drop=0.9, k=4.0, positive=True)
    # Used to positive, k 4: the lift sum (with U_rise) counts at 1 / 4; the drain sum (with U_drop) is weakened by k^0.5 = 2.
    assert _step(6.5, short={"joy": 8.0}, high={"joy"}, multipliers=positive) == pytest.approx(
        6.5 + 0.3 * m * 1.2 / 4.0, abs=1e-12
    )
    assert _step(6.5, short={"grief": 6.0}, high={"grief"}, multipliers=positive) == pytest.approx(
        6.5 - 0.225 * m * 0.9 / 2.0, abs=1e-12
    )
    negative = UsedTo(u_rise=1.2, u_drop=0.9, k=4.0, positive=False)
    assert _step(6.5, short={"joy": 8.0}, high={"joy"}, multipliers=negative) == pytest.approx(
        6.5 + 0.3 * m * 1.2 / 2.0, abs=1e-12
    )
    assert _step(6.5, short={"grief": 6.0}, high={"grief"}, multipliers=negative) == pytest.approx(
        6.5 - 0.225 * m * 0.9 / 4.0, abs=1e-12
    )
    # With both high at k 4 used to positive the drain (halved) is cancelled by the lift first.
    both = _step(6.5, short={"joy": 8.0, "grief": 6.0}, high={"joy", "grief"}, multipliers=positive)
    lift, drain = 0.3 * m * 1.2, 0.225 * m * 0.9
    # drain' = drain / 2 is all cancelled (it costs the lift drain' / 2 = drain / 4 of its raw size); the leftover lift counts at 1 / 4.
    assert both == pytest.approx(6.5 + (lift - drain / 4.0) / 4.0, abs=1e-12)


def test_mood_at_k_4_with_nothing_else_is_the_spec_worked_number(monkeypatch):
    _no_drift(monkeypatch)
    # C6: E 6.5, joy 8 high alone, used to positive k 4: 0.3 x m(6.5) / 4 = 0.07204 (k = 1: 0.28815).
    assert _step(6.5, short={"joy": 8.0}, high={"joy"}, multipliers=UsedTo(k=4.0)) == pytest.approx(6.5 + 0.07204, abs=1e-5)
    assert _step(6.5, short={"joy": 8.0}, high={"joy"}) == pytest.approx(6.5 + 0.28815, abs=1e-5)


def test_both_callers_go_through_the_one_rule_function(monkeypatch):
    calls = []
    real = UsedTo.rule

    def spy(self, lift, drain):
        calls.append((lift, drain))
        return real(self, lift, drain)

    monkeypatch.setattr(UsedTo, "rule", spy)
    _step(6.5, short={"joy": 8.0}, high={"joy"}, x=0.6, messages=[HER])
    # The mood term once (the two high-feeling sums) and the bracket once (the net X split by its sign).
    assert len(calls) == 2
    assert calls[0] == pytest.approx((0.3 * energy.curve(6.5), 0.0), abs=1e-12)
    assert calls[1] == pytest.approx((0.6, 0.0), abs=1e-12)


# ── A10, A12, A27 the used-to multipliers and the week gate ─────────────────────────────────────────────────────────


def test_gate_closed_all_multipliers_are_one():
    assert energy.used_to(8.0, 1.0, {"grief": 9.0}, gate_open=False, week_weight=1.0) == UsedTo()
    # Closed even with the long weight far above the week weight.
    assert energy.used_to(8.0, 5000.0, {"grief": 9.0}, gate_open=False, week_weight=WEEK_900) == UsedTo()


def test_u_follows_the_long_average_once_the_gate_is_open_and_the_week_weight_is_reached():
    first = energy.used_to(8.0, WEEK_900, {}, gate_open=True, week_weight=WEEK_900)
    assert first.u_drop == pytest.approx(0.8125, abs=1e-12)
    assert first.u_rise == pytest.approx(1.2308, abs=5e-5)
    second = energy.used_to(5.0, WEEK_900, {}, gate_open=True, week_weight=WEEK_900)
    assert second.u_drop == pytest.approx(1.3, abs=1e-12)
    assert second.u_rise == pytest.approx(0.7692, abs=5e-5)


def test_u_is_one_below_the_week_weight_and_acts_at_it_with_no_tolerance():
    week = energy.used_to_week_weight(900.0)
    below = energy.used_to(5.0, math.nextafter(week, 0.0), {}, gate_open=True, week_weight=week)
    assert (below.u_rise, below.u_drop) == (1.0, 1.0)
    at = energy.used_to(5.0, week, {}, gate_open=True, week_weight=week)
    assert at.u_rise == pytest.approx(0.7692, abs=5e-5)


def test_the_week_gate_leaves_k_to_the_30_day_gate_alone():
    long = dict.fromkeys(dev_constants.BODY_ENERGY_DRAIN_FEELINGS, 5.0)
    long.update(dict.fromkeys(dev_constants.BODY_ENERGY_LIFT_FEELINGS, 2.0))
    young_average = energy.used_to(5.0, 1.0, long, gate_open=True, week_weight=WEEK_900)
    assert (young_average.u_rise, young_average.u_drop) == (1.0, 1.0)
    assert young_average.k == pytest.approx(2.5, abs=1e-12)
    assert young_average.positive is False


def test_gate_open_with_no_long_average_yet_u_is_one_and_the_unset_average_is_not_read():
    result = energy.used_to(float("nan"), 0.0, {}, gate_open=True, week_weight=WEEK_900)
    assert (result.u_rise, result.u_drop) == (1.0, 1.0)


def _long(drain, lift):
    long = dict.fromkeys(dev_constants.BODY_ENERGY_DRAIN_FEELINGS, drain)
    long.update(dict.fromkeys(dev_constants.BODY_ENERGY_LIFT_FEELINGS, lift))
    return long


def test_k_is_the_larger_floored_mean_over_the_smaller_and_the_larger_side_is_the_one_she_is_used_to():
    negative = energy.used_to(6.5, 1.0, _long(drain=5.0, lift=2.0), gate_open=True, week_weight=1.0)
    assert (negative.k, negative.positive) == (pytest.approx(2.5, abs=1e-12), False)
    positive = energy.used_to(6.5, 1.0, _long(drain=2.0, lift=5.0), gate_open=True, week_weight=1.0)
    assert (positive.k, positive.positive) == (pytest.approx(2.5, abs=1e-12), True)
    # A mean below the floor counts as the floor: drain 0.5 -> 1, so k = 2 / 1.
    floored = energy.used_to(6.5, 1.0, _long(drain=0.5, lift=2.0), gate_open=True, week_weight=1.0)
    assert (floored.k, floored.positive) == (pytest.approx(2.0, abs=1e-12), True)


def test_k_is_one_when_the_means_are_equal_or_both_below_the_floor():
    assert energy.used_to(6.5, 1.0, _long(drain=3.0, lift=3.0), gate_open=True, week_weight=1.0).k == 1.0
    assert energy.used_to(6.5, 1.0, _long(drain=0.5, lift=0.2), gate_open=True, week_weight=1.0).k == 1.0
    assert energy.used_to(6.5, 1.0, {}, gate_open=True, week_weight=1.0).k == 1.0


def test_a_feeling_the_kindled_lacks_counts_zero_in_the_means():
    # Only grief present with long 8: the drain mean is 8 / 8 = 1 (the floor), the lift mean 0 floors to 1: k 1.
    assert energy.used_to(6.5, 1.0, {"grief": 8.0}, gate_open=True, week_weight=1.0).k == pytest.approx(1.0, abs=1e-12)
    # All eight drain feelings at 10 and nothing lifts: mean 10 / floor 1, used to negative.
    full = energy.used_to(6.5, 1.0, dict.fromkeys(dev_constants.BODY_ENERGY_DRAIN_FEELINGS, 10.0), gate_open=True, week_weight=1.0)
    assert (full.k, full.positive) == (pytest.approx(10.0, abs=1e-12), False)
    # Three of the five lift feelings at 10 (mean 6) against none: k 6, used to positive.
    some = energy.used_to(6.5, 1.0, {"joy": 10.0, "love": 10.0, "gratitude": 10.0}, gate_open=True, week_weight=1.0)
    assert (some.k, some.positive) == (pytest.approx(6.0, abs=1e-12), True)


def test_k_is_one_while_the_30_day_gate_is_closed():
    closed = energy.used_to(6.5, 5000.0, _long(drain=9.0, lift=1.0), gate_open=False, week_weight=WEEK_900)
    assert (closed.k, closed.u_rise, closed.u_drop) == (1.0, 1.0, 1.0)


# ── A11 the used-to-feelings rule R ─────────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("k", "lift", "drain", "want"),
    [
        (4.0, 0.2, 0.3, 0.03125),
        (4.0, 0.0, 0.3, -0.15),
        (4.0, 0.2, 0.0, 0.05),
        (2.0, 0.2, 0.5, -0.07071),
    ],
)
def test_the_rule_used_to_positive_worked_numbers(k, lift, drain, want):
    assert UsedTo(k=k, positive=True).rule(lift, drain) == pytest.approx(want, abs=5e-6)


@pytest.mark.parametrize(
    ("k", "lift", "drain", "want"),
    [
        (4.0, 0.3, 0.0, 0.15),
        (4.0, 0.0, 0.2, -0.05),
        (4.0, 0.3, 0.2, -0.03125),
        (2.0, 0.5, 0.2, 0.07071),
    ],
)
def test_the_rule_used_to_negative_is_the_mirror_worked_numbers(k, lift, drain, want):
    assert UsedTo(k=k, positive=False).rule(lift, drain) == pytest.approx(want, abs=5e-6)


@pytest.mark.parametrize("positive", [True, False])
def test_the_rule_at_k_1_is_lift_minus_drain_including_random_pairs(positive):
    neutral = UsedTo(k=1.0, positive=positive)
    assert neutral.rule(0.3, 0.1) == pytest.approx(0.2, abs=1e-12)
    rng = random.Random(650)
    for _ in range(200):
        lift, drain = rng.uniform(0.0, 3.0), rng.uniform(0.0, 3.0)
        assert neutral.rule(lift, drain) == pytest.approx(lift - drain, abs=1e-12)
    assert UsedTo().rule(0.4, 0.15) == pytest.approx(0.25, abs=1e-12)  # the default is the neutral rule


def test_the_rules_two_exponents_are_the_named_constants(monkeypatch):
    # Weakening exponent 1 (k 4): a drain of 0.4 is weakened to 0.1 instead of 0.2.
    monkeypatch.setattr(dev_constants, "BODY_ENERGY_USED_TO_DRAIN_POWER", 1.0)
    assert UsedTo(k=4.0, positive=True).rule(0.0, 0.4) == pytest.approx(-0.1, abs=1e-12)
    monkeypatch.setattr(dev_constants, "BODY_ENERGY_USED_TO_DRAIN_POWER", 0.5)
    # Counter exponent 1 (k 4): drain' 0.15 is cancelled, costing the lift 0.15 / 4; the leftover 0.1625 counts at 1 / 4.
    monkeypatch.setattr(dev_constants, "BODY_ENERGY_USED_TO_COUNTER_POWER", 1.0)
    assert UsedTo(k=4.0, positive=True).rule(0.2, 0.3) == pytest.approx(0.040625, abs=1e-12)
    # The mirror reads the same two constants (the counter exponent is still 1 here): drain exponent 1 weakens a lift of 0.4
    # to 0.1; and with both exponents at 1, k 4, lift 0.2 / drain 0.3: lift' 0.05 is cancelled (costing the drain 0.05 / 4),
    # the leftover drain 0.2875 counts at 1 / 4.
    monkeypatch.setattr(dev_constants, "BODY_ENERGY_USED_TO_DRAIN_POWER", 1.0)
    assert UsedTo(k=4.0, positive=False).rule(0.4, 0.0) == pytest.approx(0.1, abs=1e-12)
    assert UsedTo(k=4.0, positive=False).rule(0.2, 0.3) == pytest.approx(-0.071875, abs=1e-12)


def test_the_week_weight_is_620_5469_at_900_s():
    assert energy.used_to_week_weight(900.0) == pytest.approx(WEEK_900, abs=5e-5)


def _closed_form(beats, heartbeat_s, half_life_days):
    """The geometric sum of `beats` folds, each aged by one heartbeat first: an independent route to the same weight."""
    keep = 0.5 ** ((heartbeat_s / 3600.0) / (half_life_days * 24.0))
    return (1.0 - keep**beats) / (1.0 - keep)


def test_the_week_weight_is_worked_out_from_the_heartbeat_length_and_the_constants(monkeypatch):
    # 7 x 86400 / heartbeat_s heartbeats, each aged by its own length: half the length is twice the heartbeats.
    assert energy.used_to_week_weight(450.0) == pytest.approx(_closed_form(1344, 450.0, 30.0), rel=1e-9)
    assert energy.used_to_week_weight(450.0) == pytest.approx(1241.0191, abs=5e-5)
    # A week that does not divide into whole heartbeats rounds up: 1000 s is 604.8, so 605 heartbeats.
    assert energy.used_to_week_weight(1000.0) == pytest.approx(_closed_form(605, 1000.0, 30.0), rel=1e-9)
    # 1900 s is 318.3: up to 319, not to the nearest 318.
    assert energy.used_to_week_weight(1900.0) == pytest.approx(_closed_form(319, 1900.0, 30.0), rel=1e-9)
    monkeypatch.setattr(dev_constants, "BODY_ENERGY_USED_TO_WAIT_DAYS", 1)
    assert energy.used_to_week_weight(900.0) == pytest.approx(_closed_form(96, 900.0, 30.0), rel=1e-9)
    monkeypatch.setattr(dev_constants, "BODY_ENERGY_USED_TO_WAIT_DAYS", 7)
    monkeypatch.setattr(dev_constants, "EMOTION_LONG_HALF_LIFE_D", 3000.0)
    assert energy.used_to_week_weight(900.0) == pytest.approx(_closed_form(672, 900.0, 3000.0), rel=1e-9)


@pytest.mark.parametrize("heartbeat_s", [0.0, -900.0, float("nan"), float("inf"), 5e-324])
def test_the_week_weight_of_an_interval_that_is_not_a_positive_finite_number_is_never_reached(heartbeat_s):
    assert energy.used_to_week_weight(heartbeat_s) == math.inf
    assert energy.used_to(5.0, 1e9, {}, gate_open=True, week_weight=energy.used_to_week_weight(heartbeat_s)).u_rise == 1.0


def test_the_week_weight_is_at_least_one_heartbeat(monkeypatch):
    monkeypatch.setattr(dev_constants, "BODY_ENERGY_USED_TO_WAIT_DAYS", 0)
    assert energy.used_to_week_weight(900.0) == 1.0  # one fold from 0: never a threshold of 0 (U is never read at weight 0)


def test_the_week_weight_and_the_live_fold_share_one_helper(monkeypatch):
    calls = []
    real = energy._fold_beat

    def spy(average, weight, level, hours):
        calls.append((average, weight, level, hours))
        return real(average, weight, level, hours)

    monkeypatch.setattr(energy, "_fold_beat", spy)
    energy.used_to_week_weight(900.0)
    assert len(calls) == 672 and all(c[3] == 0.25 for c in calls)
    calls.clear()
    energy.advance_energy(EnergyCarry(6.5, 6.5, 2.0), prev_feelings=None, inputs=_inputs(), now=T0 + timedelta(seconds=900))
    # one for the week weight's 672 folds and one for the heartbeat's own fold
    assert len(calls) == 672 + 1


def test_the_live_weight_after_a_week_of_beats_is_exactly_the_week_weight():
    carry = EnergyCarry(5.0, 5.0, 0.0)
    inputs = _inputs()
    week = energy.used_to_week_weight(900.0)
    for k in range(1, 673):
        carry = energy._beat(
            carry, inputs=inputs, at=T0 + timedelta(seconds=900 * k), hours=0.25, messages=(), x=0.0, week_weight=week
        )
        if k == 671:
            assert carry.long_weight < week
    assert carry.long_weight == week  # exact: the same fold arithmetic, no tolerance


def test_u_is_one_for_heartbeats_1_to_672_and_acts_from_the_673rd(monkeypatch):
    _no_drift(monkeypatch)  # the level stays 5.0, so the long average stays 5.0
    seen = []
    real = energy.used_to

    def spy(long_avg, long_weight, long, gate_open, week_weight):
        result = real(long_avg, long_weight, long, gate_open, week_weight)
        seen.append(result.u_rise)
        return result

    monkeypatch.setattr(energy, "used_to", spy)
    carry = EnergyCarry(5.0, 5.0, 0.0)
    inputs = _inputs(persona_start_at=T0 - timedelta(days=60))  # the 30-day gate is open throughout
    week = energy.used_to_week_weight(900.0)
    for k in range(1, 674):
        carry = energy._beat(
            carry, inputs=inputs, at=T0 + timedelta(seconds=900 * k), hours=0.25, messages=(), x=0.0, week_weight=week
        )
    assert seen[:672] == [1.0] * 672
    assert seen[672] == pytest.approx(5.0 / 6.5, abs=1e-12)  # 0.769 from the 673rd


def test_advance_energy_hands_the_week_weight_from_its_own_heartbeat_length_to_every_beat(monkeypatch):
    seen = []
    real = energy.used_to

    def spy(long_avg, long_weight, long, gate_open, week_weight):
        seen.append((long_weight, week_weight))
        return real(long_avg, long_weight, long, gate_open, week_weight)

    monkeypatch.setattr(energy, "used_to", spy)
    old = T0 - timedelta(days=60)
    # Carried weight at the 900 s threshold, a closure of two caught-up heartbeats: every beat reads the same week weight.
    energy.advance_energy(
        EnergyCarry(5.0, 5.0, WEEK_900),
        prev_feelings=None,
        inputs=_inputs(persona_start_at=old),
        now=T0 + timedelta(seconds=2700),
    )
    assert len(seen) == 3 and all(w == pytest.approx(WEEK_900, abs=5e-5) for _, w in seen)
    seen.clear()
    # A different heartbeat length in the inputs moves the week weight (450 s: 1241.02).
    energy.advance_energy(
        EnergyCarry(5.0, 5.0, WEEK_900),
        prev_feelings=None,
        inputs=_inputs(persona_start_at=old, heartbeat_s=450.0),
        now=T0 + timedelta(seconds=450),
    )
    assert len(seen) == 1 and seen[0][1] == pytest.approx(1241.0191, abs=5e-5)


def test_through_advance_energy_u_acts_once_the_carried_weight_reaches_the_week_weight():
    old = T0 - timedelta(days=60)
    now = T0 + timedelta(seconds=900)
    level = 8.0
    at_weight = energy.advance_energy(
        EnergyCarry(level, 8.0, WEEK_900 + 1.0), prev_feelings=None, inputs=_inputs(persona_start_at=old), now=now
    )
    young = energy.advance_energy(
        EnergyCarry(level, 8.0, WEEK_900 - 1.0), prev_feelings=None, inputs=_inputs(persona_start_at=old), now=now
    )
    # Above 6.5 the drift drops her: with U_drop 0.8125 (L = 8) it drops less than with U_drop 1.
    assert young.carry.level == pytest.approx(8.0 - 0.1753 * energy.curve(8.0), abs=1e-12)
    assert at_weight.carry.level == pytest.approx(8.0 - 0.1753 * energy.curve(8.0) * 0.8125, abs=1e-12)


# ── the long-average fold and the caught-up heartbeats (A17) ────────────────────────────────────────────────────────


def _inputs(*, start=T0, short=None, long=None, high=(), messages=(), persona_start_at=None, heartbeat_s=900.0):
    return EnergyInputs(
        interval_start=start,
        heartbeat_s=heartbeat_s,
        short=short or {},
        long=long or {},
        high=frozenset(high),
        messages=tuple(messages),
        persona_start_at=persona_start_at,
    )


def _spy_beats(monkeypatch):
    calls = []
    real = energy._beat

    def spy(carry, *, inputs, at, hours, messages, x, week_weight):
        calls.append({"at": at, "hours": hours, "messages": messages, "x": x})
        return real(carry, inputs=inputs, at=at, hours=hours, messages=messages, x=x, week_weight=week_weight)

    monkeypatch.setattr(energy, "_beat", spy)
    return calls


@pytest.mark.parametrize(
    ("elapsed_s", "caught_up"),
    [(0, 0), (-5000, 0), (600, 0), (899, 0), (905, 0), (1799, 0), (1800, 1), (2700, 2), (8 * 3600, 31)],
)
def test_the_caught_up_count_is_whole_intervals_less_the_current_heartbeat(monkeypatch, elapsed_s, caught_up):
    calls = _spy_beats(monkeypatch)
    energy.advance_energy(
        EnergyCarry(6.5, 0.0, 0.0),
        prev_feelings=None,
        inputs=_inputs(),
        now=T0 + timedelta(seconds=elapsed_s),
    )
    assert len(calls) == caught_up + 1


@pytest.mark.parametrize(
    ("heartbeat_s", "elapsed_s", "caught_up"),
    [(450.0, 905, 1), (450.0, 1800, 3), (450.0, 2700, 5), (450.0, 449, 0), (1800.0, 2700, 0), (1800.0, 3600, 1)],
)
def test_the_caught_up_count_counts_closed_time_in_the_supervisors_own_heartbeat_length(
    monkeypatch, heartbeat_s, elapsed_s, caught_up
):
    """One value: the length handed in with the inputs (the supervisor's `heartbeat_interval_s`), not a copy of 900."""
    calls = _spy_beats(monkeypatch)
    energy.advance_energy(
        EnergyCarry(6.5, 0.0, 0.0),
        prev_feelings=None,
        inputs=_inputs(heartbeat_s=heartbeat_s),
        now=T0 + timedelta(seconds=elapsed_s),
    )
    assert len(calls) == caught_up + 1
    for k, call in enumerate(calls[:-1], start=1):
        assert call["at"] == T0 + timedelta(seconds=k * heartbeat_s)
        assert call["hours"] == pytest.approx(heartbeat_s / 3600.0)


@pytest.mark.parametrize("heartbeat_s", [0.0, -900.0])
def test_a_heartbeat_length_of_zero_or_less_has_no_caught_up_heartbeats_and_no_division(monkeypatch, heartbeat_s):
    calls = _spy_beats(monkeypatch)
    energy.advance_energy(
        EnergyCarry(6.5, 0.0, 0.0),
        prev_feelings=None,
        inputs=_inputs(heartbeat_s=heartbeat_s),
        now=T0 + timedelta(hours=8),
    )
    assert len(calls) == 1


def test_caught_up_heartbeats_have_no_messages_and_no_x_and_the_current_one_has_both(monkeypatch):
    calls = _spy_beats(monkeypatch)
    energy.advance_energy(
        EnergyCarry(6.5, 0.0, 0.0),
        prev_feelings={"joy": 0.0},
        inputs=_inputs(short={"joy": 5.0}, messages=[HER]),
        now=T0 + timedelta(seconds=2700),
    )
    assert [c["messages"] for c in calls] == [(), (), (HER,)]
    assert [c["x"] for c in calls] == [0.0, 0.0, 0.5]


def test_each_caught_up_heartbeat_has_its_own_time_and_folds_at_one_heartbeat_of_ageing(monkeypatch):
    calls = _spy_beats(monkeypatch)
    energy.advance_energy(
        EnergyCarry(6.5, 0.0, 0.0),
        prev_feelings=None,
        inputs=_inputs(),
        now=T0 + timedelta(seconds=2700 + 100),
    )
    assert [c["at"] for c in calls[:2]] == [T0 + timedelta(seconds=900), T0 + timedelta(seconds=1800)]
    assert [c["hours"] for c in calls[:2]] == [0.25, 0.25]
    assert calls[2]["hours"] == pytest.approx((2800 - 1800) / 3600.0, abs=1e-12)


def test_the_gate_uses_each_heartbeats_own_time(monkeypatch):
    seen = []
    real = energy.used_to

    def spy(long_avg, long_weight, long, gate_open, week_weight):
        seen.append(gate_open)
        return real(long_avg, long_weight, long, gate_open, week_weight)

    monkeypatch.setattr(energy, "used_to", spy)
    # 30 days old at +1800 s: closed at +900 s, open at +1800 s (the caught-up heartbeat) and at now.
    start = T0 - timedelta(days=30) + timedelta(seconds=1000)
    energy.advance_energy(
        EnergyCarry(6.5, 0.0, 0.0),
        prev_feelings=None,
        inputs=_inputs(persona_start_at=start),
        now=T0 + timedelta(seconds=2700),
    )
    assert seen == [False, True, True]


def test_a_gap_over_six_hours_is_not_skipped_and_there_is_no_cap(monkeypatch):
    # Drift only from 1.0: 8 hours is 31 caught-up heartbeats plus the current one: 32 drift steps.
    result = energy.advance_energy(
        EnergyCarry(1.0, 0.0, 0.0),
        prev_feelings=None,
        inputs=_inputs(),
        now=T0 + timedelta(hours=8),
    )
    assert result.carry.level == pytest.approx(_drift_steps(1.0, 32), abs=1e-12)
    assert result.carry.level == pytest.approx(3.7878, abs=5e-5)


def test_closed_time_mood_acts_in_every_caught_up_heartbeat_and_can_lower_her():
    # Grief high all the time she was away: each heartbeat drains, the drift only returns her to the baseline.
    inputs = _inputs(short={"grief": 9.0}, high={"grief"})
    result = energy.advance_energy(
        EnergyCarry(6.5, 0.0, 0.0), prev_feelings=None, inputs=inputs, now=T0 + timedelta(hours=6)
    )
    assert result.carry.level < 6.5


def test_the_first_fold_sets_the_average_to_the_level_and_the_weight_to_one():
    result = energy.advance_energy(EnergyCarry(6.5, 0.0, 0.0), prev_feelings=None, inputs=_inputs(), now=T0 + timedelta(seconds=901))
    assert result.carry.long_avg == pytest.approx(result.carry.level, abs=1e-12)
    assert result.carry.long_weight == 1.0


def test_a_later_fold_ages_the_weight_by_the_engines_decay_in_hours():
    half_life_hours = dev_constants.EMOTION_LONG_HALF_LIFE_D * 24.0
    result = energy.advance_energy(
        EnergyCarry(6.5, 6.5, 2.0), prev_feelings=None, inputs=_inputs(), now=T0 + timedelta(seconds=900)
    )
    # elapsed 900 s: one whole interval less the current heartbeat = 0 caught up; the average is aged 0.25 h and folded.
    assert result.carry.long_weight == pytest.approx(2.0 * engine_utils.decay(0.25, half_life_hours) + 1.0, abs=1e-12)


def test_the_ageing_never_grows_the_weight_when_the_clock_stepped_back():
    result = energy.advance_energy(
        EnergyCarry(6.5, 6.5, 2.0), prev_feelings=None, inputs=_inputs(), now=T0 - timedelta(hours=5)
    )
    assert result.carry.long_weight == pytest.approx(3.0, abs=1e-12)


def test_the_saved_feelings_are_the_lift_and_drain_short_averages_only():
    short = {"joy": 3.5, "grief": 2.25, "peace": 8.0, "anger": 1.0}
    result = energy.advance_energy(
        EnergyCarry(6.5, 0.0, 0.0), prev_feelings=None, inputs=_inputs(short=short), now=T0 + timedelta(seconds=901)
    )
    assert result.feelings == {"joy": 3.5, "grief": 2.25}


def test_nothing_readable_leaves_the_saved_feelings_alone_and_x_is_zero():
    result = energy.advance_energy(
        EnergyCarry(6.5, 0.0, 0.0), prev_feelings={"joy": 9.0}, inputs=_inputs(messages=[HER]), now=T0 + timedelta(seconds=901)
    )
    assert result.feelings is None
    assert result.carry.level == pytest.approx(6.5 - 0.375 * energy.curve(6.5), abs=1e-12)


def test_no_energy_code_reads_the_change_log_or_the_shift_and_difference():
    import inspect

    from brain.body import energy_inputs

    for module in (energy, energy_inputs):
        source = inspect.getsource(module)
        for banned in ("read_changes", ".shift", ".difference", "BODY_ENERGY_HIGH_COUNT"):
            assert banned not in source, (module.__name__, banned)
