"""The pure body energy step (#650 spec section 2): the curve, the used-to multipliers and their week gate, the message
modifier, the drift, the single hold, the long-average fold and the caught-up heartbeats. The worked numbers are the spec's
section 8 values."""

from __future__ import annotations

import inspect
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


def _step(level, *, short=None, messages=(), lh=0.0, dh=0.0, multipliers=None):
    return energy.step_heartbeat(
        level,
        short=short or {},
        messages=tuple(messages),
        lh=lh,
        dh=dh,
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
    cost = dev_constants.BODY_ENERGY_MESSAGE_COST
    # A message at 6.5 drops by cost x m; with U_drop 2 it drops twice as far. With lh 0.3 (M -2) it rises by 2 x cost x m.
    assert _step(6.5, messages=[HER]) == pytest.approx(6.5 - cost * energy.curve(6.5), abs=1e-12)
    assert _step(6.5, messages=[HER], multipliers=UsedTo(u_drop=2.0)) == pytest.approx(
        6.5 - 2.0 * cost * energy.curve(6.5), abs=1e-12
    )
    assert _step(6.5, lh=0.3, messages=[HER]) == pytest.approx(6.5 + 2.0 * cost * energy.curve(6.5), abs=1e-12)
    assert _step(6.5, lh=0.3, messages=[HER], multipliers=UsedTo(u_rise=2.0)) == pytest.approx(
        6.5 + 2.0 * 2.0 * cost * energy.curve(6.5), abs=1e-12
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
        4.0 + 0.1753 * energy.curve(4.0) - 0.075 * energy.curve(4.0), abs=1e-12
    )


# ── A34 no per-heartbeat feelings term ──────────────────────────────────────────────────────────────────────────────


def test_feelings_alone_add_nothing_each_heartbeat_there_is_no_mood_term():
    # The levels of the feelings are not an input of a heartbeat's step at all (only their rises, through the messages).
    assert _step(6.5, short={"joy": 9.0, "grief": 9.0, "anger": 9.0}) == 6.5
    assert "high" not in inspect.signature(energy.step_heartbeat).parameters
    level = 6.5
    for _ in range(96):  # a day of heartbeats with grief high and nothing else
        level = _step(level, short={"grief": 8.0})
    assert level == 6.5


def test_high_draining_feelings_do_not_lower_her_through_advance_energy():
    # Grief is high the whole time (the `high` set is gathered as before), no message, no rise: 96 heartbeats (95 caught up
    # and the current one) leave the level at 6.5.
    inputs = _inputs(short={"grief": 8.0}, high={"grief"})
    result = energy.advance_energy(
        EnergyCarry(6.5, 0.0, 0.0), prev_feelings={"grief": 8.0}, inputs=inputs, now=T0 + timedelta(seconds=96 * 900)
    )
    assert result.carry.level == 6.5
    assert result.carry.long_weight > 90.0  # all 96 heartbeats ran and folded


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


def test_base_cost_at_the_baseline_with_nothing_risen():
    m = energy.curve(6.5)
    assert _step(6.5, messages=[HER]) == pytest.approx(6.5 - 0.075 * m, abs=1e-12)
    assert _step(6.5, messages=[HER]) == pytest.approx(6.5 - 0.07204, abs=5e-6)  # spec A8: hers
    assert _step(6.5, messages=[USER]) == pytest.approx(6.5 - 0.0375 * m, abs=1e-12)
    assert _step(6.5, messages=[USER]) == pytest.approx(6.5 - 0.03602, abs=5e-6)  # spec A8: user
    long_one = EnergyMessage(weight=1.0, length_factor=1.5)
    assert _step(6.5, messages=[long_one]) == pytest.approx(6.5 - 0.1125 * m, abs=1e-12)
    assert _step(6.5, messages=[long_one]) == pytest.approx(6.5 - 0.10806, abs=5e-6)  # spec A8: hers at 2x her average
    assert _step(6.5, messages=[HER, USER]) == pytest.approx(6.5 - 0.1125 * m, abs=1e-12)
    assert _step(6.5, messages=[HER, USER]) == pytest.approx(6.5 - 0.10805, abs=1e-5)  # spec A8: an exchange


def test_base_cost_at_other_levels_is_the_spec_value_on_the_curve(monkeypatch):
    _no_drift(monkeypatch)
    assert _step(8.0, messages=[HER]) == pytest.approx(8.0 - 0.05648, abs=5e-6)
    assert _step(4.0, messages=[HER]) == pytest.approx(4.0 - 0.06833, abs=5e-6)


def test_with_nothing_risen_m_is_exactly_one_and_the_change_is_the_plain_drain(monkeypatch):
    _no_drift(monkeypatch)
    for level in (2.0, 4.0, 6.5, 8.0, 9.5):
        for msg in (HER, USER, EnergyMessage(weight=1.0, length_factor=2.5)):
            drain = 0.075 * msg.length_factor * msg.weight * energy.curve(level)
            assert _step(level, messages=[msg]) == pytest.approx(level - drain, abs=1e-12)


def test_a_busy_heartbeat_follows_the_worked_numbers():
    m = energy.curve(6.5)
    assert _step(6.5, messages=[HER, USER] * 3) == pytest.approx(6.5 - 0.075 * 1.5 * 3 * m, abs=1e-12)
    assert _step(6.5, messages=[HER, USER] * 10) == pytest.approx(6.5 - 0.075 * 1.5 * 10 * m, abs=1e-12)


def test_per_message_and_per_heartbeat_total_give_the_same_result(monkeypatch):
    _no_drift(monkeypatch)
    # All messages share lh, dh and M: the step with both equals the changes of each alone added up.
    for lh, dh in ((0.0, 0.0), (0.3, 0.0), (0.0, 0.2), (0.05, 0.0)):
        both = _step(6.5, messages=[HER, USER], lh=lh, dh=dh)
        her = _step(6.5, messages=[HER], lh=lh, dh=dh)
        user = _step(6.5, messages=[USER], lh=lh, dh=dh)
        assert both - 6.5 == pytest.approx((her - 6.5) + (user - 6.5), abs=1e-12)


def test_the_message_cost_and_the_modifier_size_are_the_named_constants(monkeypatch):
    _no_drift(monkeypatch)
    m = energy.curve(6.5)
    monkeypatch.setattr(dev_constants, "BODY_ENERGY_MESSAGE_COST", 0.2)
    assert _step(6.5, messages=[HER]) == pytest.approx(6.5 - 0.2 * m, abs=1e-12)
    monkeypatch.setattr(dev_constants, "BODY_ENERGY_MODIFIER_SIZE", 4)
    # lh 0.3 at s = 4: M = 1 - 1.2 = -0.2, n = +0.04
    assert _step(6.5, lh=0.3, messages=[HER]) == pytest.approx(6.5 + 0.2 * 0.2 * m, abs=1e-12)


def test_the_hold_is_applied_once_to_the_sum_not_to_each_term():
    # From 1.2 twenty messages alone would take her to 0.796, the drift lifts it by 0.047: the sum 0.843 is held once and
    # ends exactly 1.0. A hold after the messages (1.0) and then the drift would end at 1.047.
    m = energy.curve(1.2)
    assert 1.2 - 20 * 0.075 * m + 0.1753 * m < 1.0
    result = _step(1.2, messages=[HER] * 20)
    assert result == energy.hold(1.0)
    assert result == 1.0


def test_the_hold_is_applied_once_at_the_top_too():
    # From 9.8 ten of her messages with lh 0.3 (M -2) rise by 10 x 0.15 x m(9.8) = 0.2.. each; the drift takes 0.047 off.
    # The sum is above 10 and is held once: exactly 10.0. A hold after the messages would then take the drift off 10.
    m = energy.curve(9.8)
    assert 9.8 + 10 * 0.15 * m - 0.1753 * m > 10.0
    result = _step(9.8, lh=0.3, messages=[HER] * 10)
    assert result == 10.0
    assert 10.0 - 0.1753 * m < 10.0  # what a hold after the messages and then the drift would end at is lower


def test_a_sum_that_dips_below_one_in_the_middle_and_comes_back_is_not_held_there():
    # Messages alone take 1.2 (twelve of them) to 0.9..: the drift brings the sum back above 1, so one hold on the sum leaves
    # the exact sum, while a hold after the messages would give 1.0 first and end higher.
    m = energy.curve(1.2)
    messages = [HER] * 12
    after_messages = 1.2 - 12 * 0.075 * m
    assert after_messages < 1.0
    exact = after_messages + 0.1753 * m
    assert 1.0 < exact < 10.0  # the sum itself is on the scale: this is not the floor or the cap
    result = _step(1.2, messages=messages)
    assert result == pytest.approx(exact, abs=1e-12)
    assert result != pytest.approx(1.0 + 0.1753 * m, abs=1e-3)  # a hold after the messages would end here (1.047)


def test_the_level_stays_on_the_scale_and_a_stored_level_off_the_scale_is_held_first():
    assert _step(50.0, lh=0.3, messages=[HER]) <= 10.0
    assert _step(0.0, messages=[HER] * 20) == 1.0  # held to 1 first: the curve never goes negative
    assert _step(-3.0) >= 1.0
    # Exact values: the stored level is held to the scale before anything is worked out (a negative curve would show here).
    assert _step(50.0) == pytest.approx(10.0 - 0.1753 * 0.2, abs=1e-12)
    assert _step(-3.0) == pytest.approx(1.0 + 0.1753 * 0.2, abs=1e-12)
    # Each use site of the curve works from the held level: a rise and a drop of a message, to exact values.
    assert _step(-3.0, lh=0.3, messages=[HER]) == pytest.approx(1.0 + 0.15 * 0.2 + 0.1753 * 0.2, abs=1e-12)
    assert _step(-3.0, messages=[HER]) == pytest.approx(1.0 - 0.075 * 0.2 + 0.1753 * 0.2, abs=1e-12)
    assert _step(100.0, messages=[HER]) == pytest.approx(10.0 - 0.075 * 0.2 - 0.1753 * 0.2, abs=1e-12)


# ── A9 the feeling rises lh and dh ──────────────────────────────────────────────────────────────────────────────────


def test_lh_and_dh_are_the_rises_of_each_listed_feeling_over_ten_and_a_fall_counts_nothing():
    # joy 6 -> 8 and love 5 -> 4: love's fall is not netted against joy's rise (spec A9).
    assert energy.feeling_movement({"joy": 8.0, "love": 4.0}, {"joy": 6.0, "love": 5.0}) == pytest.approx((0.2, 0.0), abs=1e-12)
    saved = {"joy": 4.0, "love": 1.0, "grief": 2.0, "guilt": 1.0}
    short = {"joy": 6.0, "love": 1.0, "grief": 5.0, "guilt": 2.5, "calm": 9.0}
    lh, dh = energy.feeling_movement(short, saved)
    assert lh == pytest.approx(0.2, abs=1e-12)
    assert dh == pytest.approx((3.0 + 1.5) / 10.0, abs=1e-12)  # two drain feelings rose: summed
    # A feeling that fell alone gives nothing, and a fall offsets no rise.
    assert energy.feeling_movement({"joy": 2.0}, {"joy": 9.0}) == (0.0, 0.0)
    assert energy.feeling_movement({"grief": 2.0, "shame": 3.0}, {"grief": 4.0, "shame": 1.0}) == pytest.approx((0.0, 0.2), abs=1e-12)


def test_lh_and_dh_are_zero_without_saved_values_or_a_reading():
    assert energy.feeling_movement({"joy": 9.0}, None) == (0.0, 0.0)
    assert energy.feeling_movement({}, {"joy": 9.0}) == (0.0, 0.0)  # the engine's read() answered {}: nothing rose


def test_lh_counts_a_feeling_absent_on_one_side_as_zero():
    assert energy.feeling_movement({"joy": 3.0}, {}) == pytest.approx((0.3, 0.0), abs=1e-12)  # absent from saved: 0 saved
    assert energy.feeling_movement({"love": 1.0}, {"joy": 3.0}) == pytest.approx((0.1, 0.0), abs=1e-12)  # joy absent now: 0


def test_nothing_risen_gives_zero_and_the_plain_drain():
    saved = {"joy": 4.0}
    assert energy.feeling_movement({"joy": 4.0}, saved) == (0.0, 0.0)
    assert _step(6.5, messages=[HER]) == pytest.approx(6.5 - 0.075 * energy.curve(6.5), abs=1e-12)


# ── A10, A11, A20 the message modifier ──────────────────────────────────────────────────────────────────────────────


def test_the_modifier_worked_numbers_at_the_baseline(monkeypatch):
    _no_drift(monkeypatch)
    m = energy.curve(6.5)
    # lh 0.3 (joy +3 points): M -2.0, n +0.15, a small rise
    assert _step(6.5, lh=0.3, messages=[HER]) == pytest.approx(6.5 + 0.14407, abs=5e-6)
    assert _step(6.5, lh=0.3, messages=[HER]) == pytest.approx(6.5 + 0.15 * m, abs=1e-12)
    # lh 0.05: M 0.5, still a drop, half of it
    assert _step(6.5, lh=0.05, messages=[HER]) == pytest.approx(6.5 - 0.03602, abs=5e-6)
    # lh 0.1: M exactly 0: the message changes nothing
    assert _step(6.5, lh=0.1, messages=[HER]) == 6.5
    # dh 0.2: M 3.0
    assert _step(6.5, dh=0.2, messages=[HER]) == pytest.approx(6.5 - 0.21611, abs=5e-6)
    # lh 0.2 and dh 0.3: R -0.1, M 2.0
    assert _step(6.5, lh=0.2, dh=0.3, messages=[HER]) == pytest.approx(6.5 - 0.14407, abs=5e-6)
    assert _step(6.5, lh=0.2, dh=0.3, messages=[HER]) == pytest.approx(6.5 - 2.0 * 0.075 * m, abs=1e-12)


def test_the_modifier_at_other_speakers_lengths_and_levels(monkeypatch):
    _no_drift(monkeypatch)
    assert _step(8.0, lh=0.3, messages=[HER]) == pytest.approx(8.0 + 0.11296, abs=5e-6)  # 0.15 x m(8)
    assert _step(6.5, lh=0.3, messages=[USER]) == pytest.approx(6.5 + 0.07204, abs=5e-6)
    assert _step(6.5, lh=0.3, messages=[EnergyMessage(weight=1.0, length_factor=1.5)]) == pytest.approx(6.5 + 0.21611, abs=5e-6)


def test_the_modifier_takes_u_by_the_sign_of_the_message_change(monkeypatch):
    _no_drift(monkeypatch)
    used_to = UsedTo(u_rise=8.0 / 6.5, u_drop=6.5 / 8.0)  # the gate open, L = 8: 1.2308 and 0.8125
    m = energy.curve(6.5)
    assert _step(6.5, lh=0.3, messages=[HER], multipliers=used_to) == pytest.approx(6.5 + 0.15 * m * 8.0 / 6.5, abs=1e-12)
    assert _step(6.5, lh=0.3, messages=[HER], multipliers=used_to) == pytest.approx(6.5 + 0.17733, abs=1e-5)
    # dh 0.1: M 2, a drop, scaled by U_drop (not U_rise)
    assert _step(6.5, dh=0.1, messages=[HER], multipliers=used_to) == pytest.approx(6.5 - 0.15 * m * 6.5 / 8.0, abs=1e-12)
    assert _step(6.5, dh=0.1, messages=[HER], multipliers=used_to) == pytest.approx(6.5 - 0.11706, abs=5e-6)
    # no rise or drop at all takes neither multiplier
    assert _step(6.5, lh=0.1, messages=[HER], multipliers=UsedTo(u_rise=7.0, u_drop=9.0)) == 6.5


def test_a_message_with_m_zero_or_a_zero_length_factor_or_weight_takes_neither_branch(monkeypatch):
    _no_drift(monkeypatch)
    zero_length = EnergyMessage(weight=1.0, length_factor=0.0)
    zero_weight = EnergyMessage(weight=0.0, length_factor=1.0)
    mult = UsedTo(u_rise=3.0, u_drop=5.0)
    for level in (2.0, 6.5, 9.0):
        assert _step(level, messages=[zero_length], multipliers=mult) == level
        assert _step(level, lh=0.3, messages=[zero_weight], multipliers=mult) == level
        assert _step(level, lh=0.1, messages=[HER], multipliers=mult) == level  # M exactly 0
        assert _step(level, lh=0.1, messages=[HER, USER, zero_length], multipliers=mult) == level


@pytest.mark.parametrize(
    ("lh", "dh", "m_value", "change"),
    [
        (0.2, 0.3, 0.6875, -0.04953),
        (0.3, 0.0, 0.25, -0.01801),
        (0.0, 0.3, 2.5, -0.18009),
    ],
)
def test_the_modifier_used_to_positive_k_4_worked_numbers(monkeypatch, lh, dh, m_value, change):
    _no_drift(monkeypatch)
    used_to = UsedTo(k=4.0, positive=True)
    assert 1.0 - 10.0 * used_to.rule(lh, dh) == pytest.approx(m_value, abs=1e-12)
    assert _step(6.5, lh=lh, dh=dh, messages=[HER], multipliers=used_to) == pytest.approx(6.5 + change, abs=5e-6)


@pytest.mark.parametrize(("lh", "dh", "m_value", "change"), [(0.3, 0.0, -0.5, 0.03602), (0.0, 0.3, 1.75, -0.12606)])
def test_the_modifier_used_to_negative_k_4_worked_numbers(monkeypatch, lh, dh, m_value, change):
    _no_drift(monkeypatch)
    used_to = UsedTo(k=4.0, positive=False)
    assert 1.0 - 10.0 * used_to.rule(lh, dh) == pytest.approx(m_value, abs=1e-12)
    assert _step(6.5, lh=lh, dh=dh, messages=[HER], multipliers=used_to) == pytest.approx(6.5 + change, abs=5e-6)


def test_m_has_no_floor_and_no_ceiling(monkeypatch):
    _no_drift(monkeypatch)
    # lh 5.0 at E = 3: M = -49, n = +3.675, an exact unclamped rise 0.075 x 49 x m(3); the level stays on the scale.
    assert _step(3.0, lh=5.0, messages=[HER]) == pytest.approx(3.0 + 0.075 * 49.0 * energy.curve(3.0), abs=1e-12)
    assert _step(5.0, dh=5.0, messages=[HER]) == pytest.approx(5.0 - 0.075 * 51.0 * energy.curve(5.0), abs=1e-12)
    assert _step(9.9, lh=5.0, messages=[HER] * 3) == 10.0
    assert _step(1.5, dh=5.0, messages=[HER] * 3) == 1.0


def test_the_modifier_is_worked_out_once_per_step_from_raw_lh_and_dh(monkeypatch):
    calls = []
    real = UsedTo.rule

    def spy(self, lift, drain):
        calls.append((lift, drain))
        return real(self, lift, drain)

    monkeypatch.setattr(UsedTo, "rule", spy)
    used_to = UsedTo(u_rise=2.0, u_drop=3.0)
    _step(6.5, lh=0.3, dh=0.1, messages=[HER, USER, HER], multipliers=used_to)
    assert calls == [(0.3, 0.1)]  # once, raw (U is not folded into lh and dh), however many messages
    calls.clear()
    _step(6.5, lh=0.3, dh=0.1, multipliers=used_to)
    assert calls == []  # no messages: no modifier, the rises scale nothing


def test_the_curve_and_u_act_on_the_whole_change_once_not_per_feeling(monkeypatch):
    _no_drift(monkeypatch)
    # Two lift feelings that rose 0.1 each give the same change as one that rose 0.2: the sum meets R and M once.
    base = {"joy": 0.0, "love": 0.0}
    one = energy.feeling_movement({"joy": 2.0}, base)
    two = energy.feeling_movement({"joy": 1.0, "love": 1.0}, base)
    assert one == pytest.approx(two, abs=1e-12)
    inputs_one = _inputs(short={"joy": 2.0}, messages=[HER])
    inputs_two = _inputs(short={"joy": 1.0, "love": 1.0}, messages=[HER])
    now = T0 + timedelta(seconds=901)
    a = energy.advance_energy(EnergyCarry(6.5, 0.0, 0.0), prev_feelings=base, inputs=inputs_one, now=now)
    b = energy.advance_energy(EnergyCarry(6.5, 0.0, 0.0), prev_feelings=base, inputs=inputs_two, now=now)
    assert a.carry.level == pytest.approx(b.carry.level, abs=1e-12)
    # lh 0.2: M = -1, n = +0.075: a rise of 0.075 x m(6.5)
    assert a.carry.level == pytest.approx(6.5 + 0.075 * energy.curve(6.5), abs=1e-12)


# ── which multiplier scales what ───────────────────────────────────────────────────────────────────────────────────


def test_u_scales_the_drift_and_the_base_cost_but_k_does_not():
    # k and the side belong to R, which never touches the drift step or the base cost: a large k changes neither.
    for mult in (UsedTo(u_rise=2.0, u_drop=3.0, k=7.0, positive=False), UsedTo(u_rise=2.0, u_drop=3.0, k=7.0, positive=True)):
        assert _step(4.0, multipliers=mult) == pytest.approx(4.0 + 0.1753 * energy.curve(4.0) * 2.0, abs=1e-12)  # U_rise only
        assert _step(9.0, multipliers=mult) == pytest.approx(9.0 - 0.1753 * energy.curve(9.0) * 3.0, abs=1e-12)
        cost = 0.075 * energy.curve(6.5) * 3.0
        assert _step(6.5, messages=[HER], multipliers=mult) == pytest.approx(6.5 - cost, abs=1e-12)  # base cost: U_drop only
        # with nothing risen R is 0 at any k, so k leaves the whole step as it is at k = 1
        plain = UsedTo(u_rise=2.0, u_drop=3.0)
        assert _step(6.5, messages=[HER, USER], multipliers=mult) == _step(6.5, messages=[HER, USER], multipliers=plain)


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
            carry, inputs=inputs, at=T0 + timedelta(seconds=900 * k), hours=0.25, messages=(), lh=0.0, dh=0.0, week_weight=week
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
            carry, inputs=inputs, at=T0 + timedelta(seconds=900 * k), hours=0.25, messages=(), lh=0.0, dh=0.0, week_weight=week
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

    def spy(carry, *, inputs, at, hours, messages, lh, dh, week_weight):
        calls.append({"at": at, "hours": hours, "messages": messages, "lh": lh, "dh": dh})
        return real(carry, inputs=inputs, at=at, hours=hours, messages=messages, lh=lh, dh=dh, week_weight=week_weight)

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


def test_caught_up_heartbeats_have_no_messages_and_no_rises_and_the_current_one_has_both(monkeypatch):
    calls = _spy_beats(monkeypatch)
    energy.advance_energy(
        EnergyCarry(6.5, 0.0, 0.0),
        prev_feelings={"joy": 0.0, "grief": 4.0},
        inputs=_inputs(short={"joy": 5.0, "grief": 2.0, "shame": 1.0}, messages=[HER]),
        now=T0 + timedelta(seconds=2700),
    )
    assert [c["messages"] for c in calls] == [(), (), (HER,)]
    assert [(c["lh"], c["dh"]) for c in calls] == [(0.0, 0.0), (0.0, 0.0), (0.5, 0.1)]  # grief fell: nothing; shame rose 1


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


def test_closed_time_with_a_draining_feeling_high_leaves_her_at_the_baseline():
    # Grief high all the time she was away: no message and no per-heartbeat feelings term, so the drift (0 at 6.5) is all of it.
    inputs = _inputs(short={"grief": 9.0}, high={"grief"})
    result = energy.advance_energy(
        EnergyCarry(6.5, 0.0, 0.0), prev_feelings=None, inputs=inputs, now=T0 + timedelta(days=3)
    )
    assert result.carry.level == 6.5
    assert result.carry.long_weight > 200.0  # the 287 caught-up heartbeats and the current one all folded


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


def test_nothing_readable_leaves_the_saved_feelings_alone_and_the_message_takes_the_plain_drain():
    # The engine's read() answered {} (recovery pending, S122): lh = dh = 0, M = 1, the saved values are not overwritten.
    result = energy.advance_energy(
        EnergyCarry(6.5, 0.0, 0.0), prev_feelings={"joy": 0.0}, inputs=_inputs(messages=[HER]), now=T0 + timedelta(seconds=901)
    )
    assert result.feelings is None
    assert result.carry.level == pytest.approx(6.5 - 0.075 * energy.curve(6.5), abs=1e-12)


def test_missing_saved_values_give_the_plain_drain_and_the_step_then_writes_them():
    # A first heartbeat (or a file from before #650): lh = dh = 0, M = 1 although joy is high; the values are written.
    result = energy.advance_energy(
        EnergyCarry(6.5, 0.0, 0.0), prev_feelings=None, inputs=_inputs(short={"joy": 9.0}, messages=[HER]), now=T0 + timedelta(seconds=901)
    )
    assert result.carry.level == pytest.approx(6.5 - 0.075 * energy.curve(6.5), abs=1e-12)
    assert result.feelings == {"joy": 9.0}


def test_no_energy_code_reads_the_change_log_or_the_shift_and_difference():
    import inspect

    from brain.body import energy_inputs

    for module in (energy, energy_inputs):
        source = inspect.getsource(module)
        for banned in ("read_changes", ".shift", ".difference", "BODY_ENERGY_HIGH_COUNT"):
            assert banned not in source, (module.__name__, banned)
