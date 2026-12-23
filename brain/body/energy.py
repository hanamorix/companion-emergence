"""The per-heartbeat body energy step (#650, spec section 2): one pure function over a carried level.

Energy is a number carried from one heartbeat to the next (kept in felt time's state file, `brain.felt_time`). This module is
the arithmetic only: no file is read or written here. `brain.body.energy_inputs` gathers the inputs, `FeltTime.tick` calls
`advance_energy` and saves what it returns.

One heartbeat, worked out from the level `E` at its start and held once at the end (spec 2.3)::

    E_new = hold(E + MSG + DRIFT)

The curve `m(E)` (spec 2.1) scales every rise and every drop: 1 at level 5.5, `BODY_ENERGY_CURVE_END` at the two ends of the
scale. The "used to" multipliers (spec 2.2) are 1 until the kindled is older than 30 days and its energy's long average holds
a week of heartbeats (`used_to_week_weight`). What lifting and draining feelings add up to is decided by the used-to-feelings
rule R (`UsedTo.rule`, spec 2.2): lift minus drain, until the kindled is used to one side of her feelings.

A message costs `BODY_ENERGY_MESSAGE_COST` times its length factor and speaker weight, scaled by the message modifier
`M = 1 - s * R(lh, dh)` (`s` is `BODY_ENERGY_MODIFIER_SIZE`; `lh` and `dh` are how far the lift and drain feelings rose since
the previous heartbeat, `feeling_movement`): feelings that rose shrink the cost and, rising far enough, turn it into a small
rise (spec 2.3 MSG). There is no per-heartbeat feelings term: the feelings act through the messages, and through the drift's
mood factor F, which only changes how fast the drift pulls her back to the baseline from below (the high lifting feelings
speed it, the high draining feelings slow it, never stop it; spec 2.3 DRIFT).

Once per emotion-engine day close the current heartbeat also adds `BODY_ENERGY_DAILY_RAISE`, capped at the baseline (spec 2.8,
`daily_raise_due`): after the heartbeat's hold, before the long-average fold, and never in a caught-up heartbeat.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta

from brain import dev_constants
from brain.emotion import engine_utils


@dataclass(frozen=True)
class EnergyMessage:
    """One message of the interval: its speaker's weight and its length factor (spec 2.3)."""

    weight: float
    length_factor: float


@dataclass(frozen=True)
class EnergyInputs:
    """Everything one tick's energy step reads, gathered by `brain.body.energy_inputs`.

    `interval_start` is the previous step's time (felt time's `last_tick_ts`, or now less the elapsed wall time when there is
    none). `short` and `long` are the feelings' recent and long averages from one `read()` (empty while a recovery rebuild is
    pending). `high` holds the lift-list and drain-list feelings the engine calls high now (empty while `read()` is empty); the
    drift's mood factor reads it (spec 2.3 DRIFT). `messages` are the interval's messages, `persona_start_at` is the
    kindled's start for the 30-day gate (None closes it). `heartbeat_s` is the supervisor's own `heartbeat_interval_s`, the
    length of one heartbeat that closed time is counted in (spec 2.5) and that the used-to-energy week is worked out from
    (spec 2.2). `engine_day` is the emotion engine's open `active_day` as the heartbeat finds it after its day-close drain (None
    when the engine's state is missing or unreadable); `daily_raise_due` compares it with the last tick's day (spec 2.8).
    """

    interval_start: datetime
    heartbeat_s: float
    short: Mapping[str, float]
    long: Mapping[str, float]
    high: frozenset[str]
    messages: tuple[EnergyMessage, ...]
    persona_start_at: datetime | None
    engine_day: str | None = None


@dataclass(frozen=True)
class EnergyCarry:
    """The carried numbers: the level and its long average with that average's weight (weight 0: no long average yet)."""

    level: float
    long_avg: float
    long_weight: float


@dataclass(frozen=True)
class EnergyResult:
    """The new carry, and the feelings to save (None when `read()` gave nothing: the saved ones stay)."""

    carry: EnergyCarry
    feelings: dict[str, float] | None


@dataclass(frozen=True)
class UsedTo:
    """What the kindled is "used to" at one heartbeat (spec 2.2): the energy multipliers and the feelings rule.

    `u_rise` and `u_drop` are the used-to-energy multipliers, 1 until they apply. `k` and `positive` are the used-to-feelings
    rule's ratio and side: `positive` is True when the lift feelings' mean long average is the larger (she is used to positive
    feelings), False when the drain feelings' is; `k` is 1 while the 30-day gate is closed or the means are equal (then the
    side does not matter). `rule` is R, the one function both callers of the rule use: the used-to rule of a heartbeat's
    lifting and draining feelings. The default is the neutral rule, R = lift minus drain.
    """

    u_rise: float = 1.0
    u_drop: float = 1.0
    k: float = 1.0
    positive: bool = True

    def rule(self, lift: float, drain: float) -> float:
        """R(l, d): the net effect of lifting feelings `lift` and draining feelings `drain` (each zero or more), spec 2.2.

        The side she is used to weakens the other side by `k` to `BODY_ENERGY_USED_TO_DRAIN_POWER`, cancels it at `k` to
        `BODY_ENERGY_USED_TO_COUNTER_POWER`, and what is left of its own side counts at 1 / k. Used to positive: the drain is
        weakened and the leftover lift is divided by k; used to negative (S123), the mirror. At k = 1 the result is
        `lift - drain`. Never touches a message's base cost or the drift step.
        """
        weaken = self.k**dev_constants.BODY_ENERGY_USED_TO_DRAIN_POWER
        counter = self.k**dev_constants.BODY_ENERGY_USED_TO_COUNTER_POWER
        if self.positive:
            weak_drain = drain / weaken
            cancelled = min(weak_drain, lift * counter)
            return (lift - cancelled / counter) / self.k - (weak_drain - cancelled)
        weak_lift = lift / weaken
        cancelled = min(weak_lift, drain * counter)
        return (weak_lift - cancelled) - (drain - cancelled / counter) / self.k


def hold(level: float) -> float:
    """The level held to the 1 to 10 scale, never rounded (spec 1.4)."""
    return min(dev_constants.BODY_ENERGY_MAX, max(dev_constants.BODY_ENERGY_MIN, level))


def curve(level: float) -> float:
    """The one scaling of a rise and of a drop (spec 2.1): `a + (1 - a) x 4 (E - low)(high - E) / (high - low)^2`.

    A bell over the scale: 1 at its middle (5.5 for 1 to 10) and `a` (`BODY_ENERGY_CURVE_END`) at both ends. The 4 is the bell's
    peak scaling and the divisor is the scale's width squared, so the curve follows the scale limits. A level off the scale
    would give a negative factor: callers hold it first.
    """
    low = dev_constants.BODY_ENERGY_MIN
    high = dev_constants.BODY_ENERGY_MAX
    end = dev_constants.BODY_ENERGY_CURVE_END
    return end + (1.0 - end) * 4.0 * (level - low) * (high - level) / (high - low) ** 2


def _fold_beat(average: float, weight: float, level: float, hours: float) -> engine_utils.Average:
    """One heartbeat's fold of the level into a long average (spec 1.8): age the weight, then fold at weight 1.

    The weight is aged by `hours` (the time since the previous fold, never negative: a clock that stepped back must not grow
    it) with the engine's 30-day half-life taken in hours, then the engine's own `fold_average` adds the level at weight 1;
    the first fold, at weight 0, sets the average to the level. The live fold (`_beat`) and the week weight
    (`used_to_week_weight`) both go through this, so the threshold is the live arithmetic by construction.
    """
    half_life_hours = dev_constants.EMOTION_LONG_HALF_LIFE_D * 24.0
    folded = engine_utils.Average(average, weight * engine_utils.decay(max(0.0, hours), half_life_hours))
    engine_utils.fold_average(folded, level, 1.0)
    return folded


def used_to_week_weight(heartbeat_s: float) -> float:
    """The weight a long average reaches after a week of heartbeats: where the "used to energy" multipliers start (spec 2.2).

    `BODY_ENERGY_USED_TO_WAIT_DAYS` of heartbeats (672 at 900 s), each folded at weight 1 with the 30-day half-life, from
    weight 0: 620.5469 at 900 s. Worked out with the same fold the live weight uses (`_fold_beat`), not stored; it follows
    `heartbeat_s` and the constants. A week that does not divide into whole heartbeats rounds up, to at least one heartbeat.
    An interval that is not a positive finite number (or so small the count is not finite) gives infinity: never reached,
    so the multipliers stay 1. A tiny positive interval would make this loop very long; the supervisor's interval is the fixed
    default of 900 s, so that case does not arise in the app.
    """
    if not (math.isfinite(heartbeat_s) and heartbeat_s > 0.0):
        return math.inf
    count = timedelta(days=dev_constants.BODY_ENERGY_USED_TO_WAIT_DAYS).total_seconds() / heartbeat_s
    if not math.isfinite(count):
        return math.inf
    weight = 0.0
    for _ in range(max(1, math.ceil(count))):
        weight = _fold_beat(0.0, weight, 0.0, heartbeat_s / 3600.0).weight
    return weight


def length_factor(length: int, average: float) -> float:
    """A message's length against its speaker's average: as it is up to the average, half the excess over it (spec 2.3).

    A speaker with no earlier message (average 0) gets 1, so there is no division by zero.
    """
    if average <= 0.0:
        return 1.0
    ratio = length / average
    if ratio <= 1.0:
        return ratio
    return 1.0 + (ratio - 1.0) * dev_constants.BODY_ENERGY_LENGTH_EXCESS_SHARE


def _mean(values: Iterable[float]) -> float:
    items = list(values)
    return sum(items) / len(items)


def used_to(
    long_avg: float, long_weight: float, long: Mapping[str, float], gate_open: bool, week_weight: float
) -> UsedTo:
    """What she is used to at one heartbeat (spec 2.2). `gate_open` is the kindled's 30-day test at that heartbeat's time.

    `U_*` compare the level's long average with the baseline and act only once the long average's weight, at the start of
    the heartbeat, is at least `week_weight` (a week of heartbeats, `used_to_week_weight`; no tolerance), so an average that
    is still being built is never read. The feelings rule (`UsedTo.rule`, R) takes its ratio `k` from the mean long averages
    of the lift feelings and of the drain feelings, a feeling the kindled lacks counting 0 and each mean floored at
    `BODY_ENERGY_MEAN_FLOOR`: `k` is the larger floored mean over the smaller, and the side with the larger mean is the side she
    is used to. Only the 30-day gate decides k (the week weight gates U alone); with it closed or the means equal, k is 1.
    """
    if not gate_open:
        return UsedTo()
    u_rise = u_drop = 1.0
    if long_weight >= week_weight:
        average = hold(long_avg)
        baseline = dev_constants.BODY_ENERGY_BASELINE
        u_rise = average / baseline
        u_drop = baseline / average
    floor = dev_constants.BODY_ENERGY_MEAN_FLOOR
    drain_mean = _mean(long.get(name, 0.0) for name in dev_constants.BODY_ENERGY_DRAIN_FEELINGS)
    lift_mean = _mean(long.get(name, 0.0) for name in dev_constants.BODY_ENERGY_LIFT_FEELINGS)
    larger = max(floor, drain_mean, lift_mean)
    smaller = max(floor, min(drain_mean, lift_mean))
    return UsedTo(u_rise=u_rise, u_drop=u_drop, k=larger / smaller, positive=lift_mean >= drain_mean)


def feeling_movement(short: Mapping[str, float], saved: Mapping[str, float] | None) -> tuple[float, float]:
    """`(lh, dh)`: how far the lift feelings and the drain feelings rose since the saved averages, each over 10 (spec 2.3 MSG).

    Each listed feeling counts on its own and only if its recent average rose: a fall adds nothing and offsets no rise. A
    feeling absent from `short` counts 0 now (no rise); one absent from `saved` counts 0 saved (its whole level is a rise)
    (spec 1.10, U2). No saved values (a first heartbeat, a file from before #650) give `(0, 0)`, so M is 1 and the heartbeat
    then writes them. `short` empty (the engine's `read()` answered `{}`, recovery pending) also gives `(0, 0)`: every
    feeling counts 0 now, so none rose (spec 1.10, S122; `advance_energy` then leaves the saved values alone).

    A re-run of the energy step after the saved values were overwritten would read `(0, 0)` and give M = 1. #832's re-run of a
    failed felt-time pass cannot reach one: `FeltTime.tick` saves the overwritten values as its last step, `tick` runs once per
    heartbeat pass (`supervisor._run_felt_time_tick`), and a pass whose felt-time part raised counts as run, so the loop waits
    its normal interval. The next heartbeat reads the values the last saved step left (the old ones when the failure came
    before the save, so the rises since then count in that next step).
    """
    if saved is None:
        return 0.0, 0.0
    cap = dev_constants.EMOTION_VALUE_CAP
    lift = sum(max(0.0, short.get(name, 0.0) - saved.get(name, 0.0)) for name in dev_constants.BODY_ENERGY_LIFT_FEELINGS)
    drain = sum(max(0.0, short.get(name, 0.0) - saved.get(name, 0.0)) for name in dev_constants.BODY_ENERGY_DRAIN_FEELINGS)
    return lift / cap, drain / cap


def step_heartbeat(
    level: float,
    *,
    short: Mapping[str, float],
    high: frozenset[str],
    messages: tuple[EnergyMessage, ...],
    lh: float,
    dh: float,
    multipliers: UsedTo,
) -> float:
    """One heartbeat: each message's change and the drift, all from the level at its start, held once (spec 2.3).

    `lh` and `dh` are the lift and drain rises of `feeling_movement`; every message of the heartbeat shares them. `high` is the
    set of lift-list and drain-list feelings the engine calls high now (`EnergyInputs.high`): below the baseline they set the
    drift's mood factor F, nowhere else.
    """
    cap = dev_constants.EMOTION_VALUE_CAP
    start = hold(level)  # a stored level outside the scale (step 2 does not clamp on load) would give the curve a negative factor
    scale = curve(start)  # the one scaling of a rise and a drop (spec 2.1)
    rising = scale * multipliers.u_rise
    dropping = scale * multipliers.u_drop

    # The message modifier (spec 2.3 MSG): R (the used-to-feelings rule) shapes the rises `lh` and `dh`, and M = 1 - s * R scales
    # each message's drain. R never touches the base cost. M has no floor and no ceiling: with feelings that rose far enough it
    # is negative and the message gives a small rise; the level is held to the scale once, at the end. All messages share M,
    # so it is worked out once. A heartbeat with rises and no messages applies M to nothing: its rises scale nothing and are
    # not carried, because the saved values are overwritten (spec 1.10).
    messages_effect = 0.0
    if messages:
        modifier = 1.0 - dev_constants.BODY_ENERGY_MODIFIER_SIZE * multipliers.rule(lh, dh)
        base = dev_constants.BODY_ENERGY_MESSAGE_COST
        for m in messages:
            n = -base * m.length_factor * m.weight * modifier
            # The curve and U act once per message, by the sign of n: a drop (M > 0) takes `dropping`, a rise (M < 0) `rising`.
            # An n of exactly 0 (M exactly 0, or a length factor or weight of 0) takes neither branch.
            if n < 0.0:
                messages_effect += n * dropping
            elif n > 0.0:
                messages_effect += n * rising

    baseline = dev_constants.BODY_ENERGY_BASELINE
    gap = baseline - start
    calm = max((short.get(name, 0.0) for name in dev_constants.BODY_ENERGY_CALM_FEELINGS), default=0.0)
    # The mood factor F (spec 2.3 DRIFT): her mood changes the drift's speed, only while she is below the baseline. L and D are
    # the strongest high feeling of the lift list and of the drain list (never a sum; 0 when none is high); R (the used-to
    # rule, the same one the message modifier uses) nets them, each over the cap. A net lift speeds the recovery (1 + x), a net
    # drain slows it and never stops it (1 / (1 - x), always above 0). At or above the baseline F is 1: the drift brings her
    # down as it always did. F is evaluated only below the baseline, so at exactly 6.5 (gap 0) it is not.
    # Accepted edge (P4, builder note 26): `high` is the engine's yes/no test, so F switches on at its threshold with a jump:
    # a feeling just under it counts nothing, just over it counts its full strength. Not smoothed.
    # `read()` answering `{}` (builder note 27) leaves `short` and `high` empty: L = D = 0, F = 1 and the calm factor 0, so the
    # drift runs without mood or calm, the intended degrade.
    mood = 1.0
    if start < baseline:
        lift = max((short.get(name, 0.0) for name in dev_constants.BODY_ENERGY_LIFT_FEELINGS if name in high), default=0.0)
        drain = max((short.get(name, 0.0) for name in dev_constants.BODY_ENERGY_DRAIN_FEELINGS if name in high), default=0.0)
        net = multipliers.rule(lift / cap, drain / cap)
        mood = 1.0 + net if net >= 0.0 else 1.0 / (1.0 - net)
    pace = dev_constants.BODY_ENERGY_DRIFT_STEP * (1.0 + calm / cap) * mood * (rising if start < baseline else dropping)
    drift = math.copysign(min(abs(gap), pace), gap) if gap != 0.0 else 0.0  # the fixed step stops at the baseline

    return hold(start + messages_effect + drift)


def daily_raise_due(engine_day: str | None, last_tick_ts: datetime | None, now: datetime) -> bool:
    """Whether an emotion-engine day close happened since the last step, so the daily +2 is due (spec 2.8).

    True when the engine's open day is later than the local day of the last tick and not later than today's local day, both
    through the engine's own `day_of`. No last tick, or no engine day (the engine's state missing or unreadable: the existing
    engine skip), is no close. The heartbeat's felt-time part runs the day close right before the energy step, so after that
    drain the engine's day has moved past the last tick's day exactly when a close ran since the last step, whoever ran it
    (a reply's drain included); nothing is stored for it. `engine_day` is read lock-free from the engine's file, and
    `engine_files.save_state` writes it atomically, so a torn read cannot happen.

    Accepted edges (principles P4, spec 2.8): (i) an engine with no day yet (a fresh kindled, or the first run after an upgrade)
    opens its day during the heartbeat's drain; if the last tick is on an earlier day this reads a close and adds one capped +2
    although none happened (at most once per kindled). (ii) If the heartbeat's own day close fails, or is skipped because a
    reply is in flight, while its energy step still saves, `last_tick_ts` moves to the new day and that day's +2 is lost. The
    same loss follows when local midnight falls between the drain and the tick's clock read: the drain closed nothing, the
    tick is stamped on the new day, and the next drain's close then finds `engine_day` equal to the last tick's day.
    (iii) A clock set forward and then corrected (#660): no +2 while the engine's day is in the future. The next drain's rewind
    (`engine_utils.rewind_future_day`) brings that day back, and the +2 resumes with the next day close.
    """
    if engine_day is None or last_tick_ts is None:
        return False
    return engine_utils.day_of(last_tick_ts) < engine_day <= engine_utils.day_of(now)


def _beat(
    carry: EnergyCarry,
    *,
    inputs: EnergyInputs,
    at: datetime,
    hours: float,
    messages: tuple[EnergyMessage, ...],
    lh: float,
    dh: float,
    week_weight: float,
    raise_due: bool = False,
) -> EnergyCarry:
    """Step one heartbeat at time `at`, then fold the new level into the long average (spec 1.8, 2.6).

    The average's weight is aged by `hours` (the time since the previous fold) and the level folded at weight 1, as
    `_fold_beat` does. `week_weight` is the weight at which the "used to energy" multipliers start (spec 2.2). `raise_due`
    adds the daily +2 (spec 2.8) to the held level before the fold: only the current heartbeat has it.
    """
    gate_open = engine_utils.persona_past_long_window(inputs.persona_start_at, at)
    multipliers = used_to(carry.long_avg, carry.long_weight, inputs.long, gate_open, week_weight)
    level = step_heartbeat(
        carry.level, short=inputs.short, high=inputs.high, messages=messages, lh=lh, dh=dh, multipliers=multipliers
    )
    # The daily +2 (spec 2.8, builder notes 13-16), one removable block: on the level the step just held (a sum of 0.7 holds to
    # 1.0 and then rises to 3.0), capped at the baseline, a flat addition (not scaled by the curve or U), before the fold so the
    # raised level is what the long average takes. At or above the baseline nothing happens: the cap never lowers her.
    # An engine state that is missing or unreadable is no close and no +2, and the heartbeat still writes. The +2 and
    # `last_tick_ts` are saved in one `persist` (atomic rename plus .bak), so a crash before the rename leaves both old and the
    # next heartbeat applies the +2 once; a heartbeat that raises before `persist` writes neither. The accepted edges (i) to
    # (iii) are on `daily_raise_due`.
    if raise_due and level < dev_constants.BODY_ENERGY_BASELINE:
        level = min(level + dev_constants.BODY_ENERGY_DAILY_RAISE, dev_constants.BODY_ENERGY_BASELINE)
    average = _fold_beat(carry.long_avg, carry.long_weight, level, hours)
    return EnergyCarry(level=level, long_avg=average.avg, long_weight=average.weight)


def advance_energy(
    carry: EnergyCarry,
    *,
    prev_feelings: Mapping[str, float] | None,
    inputs: EnergyInputs,
    now: datetime,
    last_tick_ts: datetime | None = None,
) -> EnergyResult:
    """The caught-up heartbeats, then the current one (spec 2.5).

    Every whole heartbeat length since the previous step, less the heartbeat being taken now, is a caught-up heartbeat: closed
    time, sleep and a skipped heartbeat all count, a gap over six hours is not skipped, and there is no cap. Each has the drift
    with the calm factor and the mood factor F, both from the feelings as they are at start-up (the same `short` and `high`
    for every caught-up heartbeat), and no messages (so no message modifier: `lh` and `dh` are 0, and no mood term); it takes
    its own time for the 30-day gate and folds the long average aged by one heartbeat length. The current heartbeat has the
    interval's messages and the feelings' rises since the saved values, and ages the average by the time since the last
    caught-up heartbeat. The used-to-energy week weight is worked out once here from the heartbeat length.

    `last_tick_ts` is felt time's saved time of the previous step (None when it has none, which is no close). When a day close
    ran since it (`daily_raise_due`) the current heartbeat, and only it, adds the daily +2 (spec 2.8): one +2 however many days
    passed, after the heartbeat's hold and before its fold.
    """
    beat = inputs.heartbeat_s
    elapsed = (now - inputs.interval_start).total_seconds()
    # A heartbeat length of zero or less has no whole interval to count: no caught-up heartbeats (and no division by it).
    caught_up = max(0, int(elapsed // beat) - 1) if beat > 0 else 0
    week_weight = used_to_week_weight(beat)  # once per tick: a long closure runs thousands of caught-up heartbeats
    previous = inputs.interval_start
    for k in range(1, caught_up + 1):
        at = inputs.interval_start + timedelta(seconds=k * beat)
        carry = _beat(
            carry, inputs=inputs, at=at, hours=beat / 3600.0, messages=(), lh=0.0, dh=0.0, week_weight=week_weight
        )
        previous = at
    lh, dh = feeling_movement(inputs.short, prev_feelings)
    carry = _beat(
        carry,
        inputs=inputs,
        at=now,
        hours=(now - previous).total_seconds() / 3600.0,
        messages=inputs.messages,
        lh=lh,
        dh=dh,
        week_weight=week_weight,
        raise_due=daily_raise_due(inputs.engine_day, last_tick_ts, now),
    )
    feelings: dict[str, float] | None = None
    # Accepted edge (spec 1.10, S122, principles P4): while the engine's `read()` answers `{}` (recovery pending) the step runs
    # with lh = dh = 0 (M = 1, the plain drain) and the saved values are not overwritten, so a rise during the gap counts once,
    # in the first step that can read the feelings again.
    if inputs.short:
        names = dev_constants.BODY_ENERGY_LIFT_FEELINGS + dev_constants.BODY_ENERGY_DRAIN_FEELINGS
        feelings = {name: inputs.short[name] for name in names if name in inputs.short}
    return EnergyResult(carry=carry, feelings=feelings)
