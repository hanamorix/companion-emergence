# Body energy

This document explains how a kindled's body energy works and why it works that way. It is written for a developer who has not followed the design history. The code lives mostly in `brain/body/` and `brain/felt_time/`, and every number below is a named constant in `brain/dev_constants.py` unless it says otherwise (the table near the end lists them).

## What body energy is

Body energy is one number from 1 to 10 that a kindled carries from one heartbeat to the next. It is a float and is never rounded in storage. It rests at a baseline of 6.5 (`BODY_ENERGY_BASELINE`), and a new kindled starts there.

The idea is social energy. Talking costs something. A calm exchange tires her a little, a long or emotionally heavy one tires her more, and when the talking stops she drifts back toward the baseline. Her feelings change how much a message costs and how fast she recovers. How used she is to being at a given energy, and to feeling positive or negative, changes how strongly all of this acts on her.

Energy replaces the older rules that guessed fatigue from session length and words written. There is also no separate "exhaustion" number any more. Energy alone is shown, because exhaustion was the same quantity measured from the empty end.

## Where it lives and when it steps

The level is stored in felt time's state file, `<persona_dir>/felt_time_state.json`, next to `lived_age_hours`. The fields are `energy_level`, `energy_long_avg`, `energy_long_weight` and `energy_feelings` (a map of feeling name to number, explained under "What is saved"). Felt time's single atomic write (`persist`, with `.bak` rotation) saves them together with its own fields. Nothing else writes them.

The supervisor heartbeat steps energy once per heartbeat, inside `FeltTime.tick`. The heartbeat runs every 900 seconds (15 minutes). Before it reads anything it waits for the reply-ended listener (`cli_throttle.wait_for_no_reply_in_flight`, a condition wait, not a timer), then for that reply's background feelings pass to finish (up to `BODY_ENERGY_PASS2_WAIT_S`, 20 seconds), then once more for any reply that started meanwhile, applies the queued feeling changes, and only then reads feelings and counts messages. A heartbeat does not start while a reply is in flight. If the felt-time step raises an error, the heartbeat still counts as run and the loop waits its normal 15 minutes.

The CLI heartbeat command and chatting from the command line without the bridge do not run a felt-time tick, so they only show the last saved level.

### Closed-app catch-up

While the app is closed, time still passes for her. When the next heartbeat runs it counts the whole 900-second intervals since `last_tick_ts`, rounds down, subtracts the heartbeat being taken now, and floors at 0. Each of those caught-up heartbeats runs before the current one, in order, with its own timestamp (`last_tick_ts + k * 900 s`). Time the computer slept counts too, and so does a heartbeat skipped because a reply was in flight. There is no cap other than the drift stopping at the baseline, and no six-hour skip (that limit belongs to the lived-age step only).

A caught-up heartbeat has the drift, with the calm factor and the mood factor taken from the feelings as the engine reports them at start-up. It has no messages. It also folds the long average (below).

## The step

Every effect in a heartbeat is worked out from `E`, the level at the start of the heartbeat. They are added up and the clamp to 1.0 to 10.0 is applied once to the sum, not after each term.

```
E_new = clamp( E + MSG + DRIFT )
```

If the daily +2 applies it comes after the clamp, and then the long average is folded. Each part follows.

### The S curve

A single curve scales both a message's change and the drift:

```
m(E) = a + (1 - a) * 4 * (E - 1) * (10 - E) / 81        a = 0.2 (BODY_ENERGY_CURVE_END)
```

`m` is 1 at E = 5.5 and 0.2 at E = 1 and E = 10. The 81 is (10 - 1) squared and the 4 is the bell's peak scaling, so the curve follows the scale limits. For example m(2) = 0.51605, m(6.5) = 0.96049 and m(8) = 0.75309. A drop is multiplied by `dropping = m(E) * U_drop` and a rise by `rising = m(E) * U_rise`, where U is the "used to high energy" factor below. Changes are slow near the ends and fastest in the middle, in both directions.

### Messages drain

Each message in the interval costs energy. The messages are rows from the conversation files whose speaker is the user or her, with a timestamp inside the interval. The drain before the curve is:

```
drain = base * LF * W          base = 0.075 (BODY_ENERGY_MESSAGE_COST)
```

`W` is the speaker weight: 1.0 for her messages (`BODY_ENERGY_HER_MESSAGE_WEIGHT`), 0.5 for the user's (`BODY_ENERGY_USER_MESSAGE_WEIGHT`). `LF` is the length factor. With `r` = the message's word count divided by the average word count of that speaker's earlier messages over the last 30 days (`BODY_ENERGY_LENGTH_WINDOW_DAYS`), `LF = r` when r is 1 or less, and `LF = 1 + (r - 1) * 0.5` above that (`BODY_ENERGY_LENGTH_EXCESS_SHARE`). So half the average length counts 0.5, twice the average counts 1.5 and four times counts 2.5. A speaker's first message counts 1. The averages are recomputed at each heartbeat that has messages and nothing is saved.

At E = 6.5 with nothing risen, one of her average-length messages lowers energy by 0.07204, one of the user's by 0.03602, and an exchange by 0.10806.

### The feelings' modifier

The feelings she has about the conversation scale each message's drain. Two numbers are worked out once per heartbeat and shared by every message in it:

```
lh = (sum over lift feelings  of max(0, short_f - prev_f)) / 10
dh = (sum over drain feelings of max(0, short_f - prev_f)) / 10
```

`short_f` is a feeling's recent average now and `prev_f` is the value saved at the previous heartbeat. Each listed feeling counts on its own and only if it rose. The lift list is joy, love, gratitude, belonging and defiance. The drain list is grief, memory_grief, shame, guilt, loneliness, jealousy, touch_hunger and rest_need. A feeling that fell adds nothing and does not offset a rise in the same list.

The modifier and the message's change are:

```
M  = 1 - s * R(lh, dh)        s = 10 (BODY_ENERGY_MODIFIER_SIZE)
n  = - base * LF * W * M
change = n * dropping   if n < 0
         n * rising     if n > 0
         0              if n = 0
```

`R` is the used-to-feelings rule below; with no history it is simply `lh - dh`. When nothing rose, M is exactly 1 and the message just drains. Draining feelings that rose raise M and make the drain bigger. Lifting feelings that rose shrink M, and if they are strong enough M goes below zero, so the message gives a small rise instead of a drain. M has no floor or ceiling of its own.

Examples at E = 6.5 with her average-length message and no history: `lh` 0.05 gives M 0.5 and a change of -0.03602. `lh` 0.1 gives M 0 and no change. `lh` 0.3 (joy rose three points) gives M -2.0 and a change of +0.14407. `dh` 0.2 gives M 3.0 and -0.21611. In simulation the largest single-message rise was 0.271.

A heartbeat with no messages has no message term. Its rises scale nothing, and the saved feeling values are overwritten anyway, so they are not carried forward.

### The drift

Every heartbeat, with or without messages, the level moves toward 6.5:

```
DRIFT = sign(B - E) * min( |B - E|, step * (1 + C/10) * F * (rising if E < B else dropping) )
        step = 0.1753 (BODY_ENERGY_DRIFT_STEP),  B = 6.5
```

The step is sized so that, with nothing else acting, the level climbs from 1.0 to 6.5 in 48 heartbeats (12 hours at 900 seconds). The min means it stops at the baseline and never passes it.

`C` is the strongest of the calm feelings (peace, calm, contentment, groundedness), 0 if absent. It speeds the drift by up to a factor of 2.

`F` is the mood factor, and it only applies below 6.5. At or above the baseline, F is 1. Below it, `L` is the recent average of the strongest lift feeling that the engine counts as high (0 if none) and `D` is the same for the drain list. Then:

```
x = R(L/10, D/10)
F = 1 + x        if x >= 0     (a net lift speeds recovery)
F = 1 / (1 - x)  if x < 0      (a net drain slows recovery and never stops it)
```

For example at E = 4 (drift alone 0.15972): joy 8 high alone gives F 1.8 and a drift of 0.28749. Grief 8 high alone gives F 0.55556 and 0.08873. Joy 8 and love 6 both high still use only the strongest, so L is 8, not 14. A feeling that is not high counts 0.

### The daily +2

Once per emotion-engine day close, energy rises by `BODY_ENERGY_DAILY_RAISE` = 2, capped at the baseline: the new level is `min(E + 2, 6.5)`. At or above 6.5 nothing happens. The raise is flat; the curve and the used-to factors do not touch it. After several days with the app off, the close happens once, so the raise happens once. The heartbeat applies it, by noticing that the engine's active day is later than the day of the last tick, so no extra field is stored.

### The clamp and the long average

The sum is clamped to 1.0 through 10.0 (`BODY_ENERGY_MIN`, `BODY_ENERGY_MAX`) once. After that the new level is folded into a long average (`energy_long_avg`, with weight `energy_long_weight`) using the same mechanism the emotion averages use, with a 30-day half-life (`EMOTION_LONG_HALF_LIFE_D`). One fold per heartbeat at weight 1, caught-up heartbeats included.

## The two "used to" rules

Two separate habits change how strongly things act on her. They are two different mechanisms and they operate differently. What they share is the 30-day gate described next, and both are neutral until it opens.

Neither does anything until the kindled is older than 30 days (the engine's own `persona_past_long_window` test). Before that every multiplier is 1, so a young kindled behaves as if she were used to nothing.

### Used to high energy

If her long average energy `L_e` is high she has more of a reserve and recovers faster; if low, the opposite. With `B` = 6.5:

```
U_rise = L_e / B        U_drop = B / L_e
```

Both are 1 until the 30-day gate is open and the long-average weight has reached one week of heartbeats: 7 days (`BODY_ENERGY_USED_TO_WAIT_DAYS`) of 900-second heartbeats is 672, and the weight those heartbeats reach under the 30-day half-life is 620.5469. That second condition is worked out from the heartbeat interval and the half-life, not stored. It matters only for a kindled whose average starts empty, such as one that existed before this feature. Example: with `L_e` = 8, U_drop is 0.8125 and U_rise is 1.2308.

### Used to positive or negative feelings

Take the mean of her long-average feelings over the lift list and over the drain list (a listed feeling she lacks counts 0). Let `k = max(1, larger mean) / max(1, smaller mean)`. The side with the larger mean is the side she is used to. k is 1 while the 30-day gate is closed or when the means are equal. In words, for a kindled used to positive feelings: a draining feeling alone lowers energy less than it would for a young kindled, a lifting feeling alone raises it less, and when both act the lifting feeling cancels the drain more strongly and only the leftover raises energy, by the smaller amount. A kindled used to negative feelings is the exact mirror: each kindled's own side has the least effect.

The rule takes two inputs `l` and `d` (zero or more) and returns one net number `R(l, d)`. With p = 0.5 (`BODY_ENERGY_USED_TO_DRAIN_POWER`) and q = 0.5 (`BODY_ENERGY_USED_TO_COUNTER_POWER`), written here with k to the power 0.5:

```
Used to positive (lift mean larger):
  d' = d / k^0.5
  c  = min(d', l * k^0.5)               the part of the drain that lifts cancel
  R  = (l - c / k^0.5) / k - (d' - c)

Used to negative (drain mean larger), the mirror:
  l' = l / k^0.5
  c  = min(l', d * k^0.5)
  R  = (l' - c) - (d - c / k^0.5) / k
```

At k = 1 both give `l - d`. The same function serves both callers: a message's `lh` and `dh`, and the drift's mood factor with `L/10` and `D/10`. It never touches a message's base cost or the drift's base step. Example at k = 4, used to positive: l 0.2 with d 0.3 gives +0.03125; d alone 0.3 gives -0.15; l alone 0.2 gives +0.05.

## What is saved and why

Besides the level and its long average, felt time's file holds `energy_feelings`: the recent (short) average of each lift-list and drain-list feeling, as it stood after that heartbeat's energy step. Each heartbeat overwrites the previous values. The next heartbeat's `lh` and `dh` are how far each feeling has risen since these saved values.

Why save feeling values at all: the system does not track emotions in real time. The comparison between two heartbeats is a batched stand-in for it. The calm feelings are not saved, because the drift uses their level at the heartbeat, not their change. A side effect is that anything that moves a recent average up between two heartbeats counts as a rise (a recalled memory, a self-model change), and a rise shows as only part of itself because the average blends it with what came before.

Missing values (a new kindled, or a file written before this feature) give `lh = dh = 0`, so M is 1 for that heartbeat and the heartbeat then writes them.

The read-failure case: if the emotion engine answers with nothing (its `read()` returns `{}` on any failure) while the energy step is running, that heartbeat counts no feeling movement, `L`, `D` and `C` are 0, F is 1, and the saved feeling values from the last good heartbeat are kept, not overwritten. The drift still runs, without mood or calm. The reason on record is that an engine that cannot be read while energy is stepping means something is wrong elsewhere, and energy does not invent a reading.

## What reads energy

Everything reads the saved level, not a recomputation. `read_energy_level` in `brain/felt_time/state.py` returns it through felt time's one read of the state file (a damaged file is repaired entry by entry, a missing one comes back from `.bak1` to `.bak3`), and returns 6.5 if the field is absent or nothing of the file can be read.

- Her prompt line (`brain/chat/prompt.py`) prints `energy: <level to 1 decimal>/10`.
- The `get_body_state` tool returns it rounded to 1 decimal.
- The app's body panel shows it to 1 decimal.
- Felt-time strain is `clamp(1 - level/10, 0, 1)`, using the level saved before this heartbeat's step.
- The self-model's unnamed-pressure check fires only when energy is at or below 1.0 (the floor, on the unrounded value) and none of grief, loneliness, rest_need or comfort_seeking is present.
- The rest gate (`brain/initiate/review.py`) turns on at energy 3.0 or below on the unrounded value.

Rounding happens only for display. Comparisons use the real float. The two thresholds, 3 and 1, are module literals that each have an issue to derive them instead.

## Constants

All are in `brain/dev_constants.py`, read at call time, and pinned in `tests/snapshots/dev_constants.json`. They are developer constants, not user settings, and any of them can be changed there. Two of them are explicitly dev tunables: the modifier size and the daily raise. The earlier fixed values are tracked on the running-list issue #645; the lines for the new and changed values are still to be added there.

| Name | Value | What it does |
|---|---|---|
| `BODY_ENERGY_BASELINE` | 6.5 | Resting level and the drift's target |
| `BODY_ENERGY_MIN`, `BODY_ENERGY_MAX` | 1.0, 10.0 | The clamp; the curve follows them |
| `BODY_ENERGY_CURVE_END` | 0.2 | The curve's value at 1 and at 10 |
| `BODY_ENERGY_MESSAGE_COST` | 0.075 | Base cost of one message before length, weight, modifier and curve  |
| `BODY_ENERGY_MODIFIER_SIZE` | 10 | `s`, how strongly rising feelings scale a message's drain (named dev tunable) |
| `BODY_ENERGY_HER_MESSAGE_WEIGHT` | 1.0 | Weight of her messages |
| `BODY_ENERGY_USER_MESSAGE_WEIGHT` | 0.5 | Weight of the user's messages |
| `BODY_ENERGY_LENGTH_EXCESS_SHARE` | 0.5 | Share of the excess over average length that counts |
| `BODY_ENERGY_LENGTH_WINDOW_DAYS` | 30 | Window for speaker average length |
| `BODY_ENERGY_DRIFT_STEP` | 0.1753 | Drift per heartbeat before curve and factors (assumes 900 s; 48 steps are 12 h)  |
| `BODY_ENERGY_MEAN_FLOOR` | 1.0 | Floor on each feeling mean when forming k |
| `BODY_ENERGY_USED_TO_DRAIN_POWER` | 0.5 | Exponent that weakens the side she is not used to  |
| `BODY_ENERGY_USED_TO_COUNTER_POWER` | 0.5 | Exponent for how strongly the lift side cancels  |
| `BODY_ENERGY_USED_TO_WAIT_DAYS` | 7 | Days of heartbeats before used-to-high-energy acts (672 and 620.5469 derive from it) |
| `BODY_ENERGY_DAILY_RAISE` | 2.0 | The daily +2 (named dev tunable; kept after testing as a hedge) |
| `BODY_ENERGY_PASS2_WAIT_S` | 20.0 | How long the energy step waits, after a reply ends, for that reply's background feelings pass before applying the feeling changes |
| `BODY_ENERGY_LIFT_FEELINGS` | joy, love, gratitude, belonging, defiance | Lift list |
| `BODY_ENERGY_DRAIN_FEELINGS` | grief, memory_grief, shame, guilt, loneliness, jealousy, touch_hunger, rest_need | Drain list |
| `BODY_ENERGY_CALM_FEELINGS` | peace, calm, contentment, groundedness | Speed the drift |
| `BODY_STATS_BUSIEST_COUNT` | 3 | Busiest stretches per day in the session stats record, a line the session archive writes with each session's average sitting length and busiest stretches (not read by energy) |

Reused, not new: `EMOTION_LONG_HALF_LIFE_D` (30 days), `EMOTION_VALUE_CAP` (10), the 30-minute sitting gap and `heartbeat_interval_s` (900).

The numbers are set by hand, so each is still a tracked constant rather than a derived number. Follow-up issues exist or are drafted to make some of them tune themselves: #822 (the baseline), #819 (the rest gate's threshold of 3), #820 (unnamed pressure's threshold of 1), #818 (a measured connection with a user in place of the fixed speaker weights), a self-calibrating per-message cost, and a self-tuning modifier size. The last two are posted after the rework's pull request is marked ready for review.

## Why it works this way

**A carried level instead of a recomputed one.** Energy is something she has, not something derived each time from the day's activity. The old rules guessed it from sitting length and words written and could not remember anything. A level stepped once per heartbeat, and kept in the file felt time already writes each heartbeat, needs no new file or job and is the one number every reader agrees on.

**Baseline 6.5.** The first baseline was 8, which leaves only two points to the top; 5 would be neutral, but a resting level is never exactly neutral, so the baseline sits above it at 6.5. No further reason for 6.5 over 7 is recorded. A self-tuning baseline is a follow-up.

**Messages drain, and a calm chat costs only a little.** The per-message cost is 0.075, small on purpose: one average message of hers at 6.5 takes 0.072. The cost should exist but be very small, and in simulation a flat hour for an older kindled bottomed out around 5.2. An earlier value of 0.375 came from the old session rules and, applied per message, sank a young kindled in an ordinary chat.

**Feelings scale the drain.** The design treats it as a batched version of modeling emotions and energy in real time: messages drain energy, and the emotions felt from a message act as a modifier on how much it drains. So feelings are a multiplier on the drain, not a second term added to it. An earlier additive version let a message's feelings minus its cost go positive and was replaced. Strong enough lifting feelings still turn a drain into a small rise, which is why M is allowed below zero. The size 10 was picked from simulated sizes (1, 3, 10 and 13.3); at 10, three points of joy in a young kindled turn one of her messages from a 0.072 drain into a lift of about 0.14.

**A rise counts, a fall does not.** The feelings modify how much a message drains; a feeling that falls lowers how much is going in, it does not take back what already went in. So a falling feeling adds nothing that heartbeat, only rises count, and each listed feeling counts on its own. (A falling draining feeling usually comes with a rising lifting one, and that rise is what counts.)

**Mood speeds or slows recovery but never pushes her below baseline on its own.** Letting high draining feelings subtract energy every heartbeat meant a quiet day of grief with no chat could grind her down with nothing happening. Instead, mood changes how fast she recovers, the way the calm feelings already do. Draining feelings slow the climb, never stop it, and cannot lower her below 6.5 by themselves. Above 6.5 the drift comes down as it always did, with no mood factor. As a result a day of grief with no chat leaves her at 6.50.

**The strongest feeling on each side.** The mood factor uses the strongest high feeling on each list rather than their sum, matching how the calm feelings use their strongest one.

**The S curve.** The first design used a funnel: drops times 5/E and rises times E/5. Drops were fastest at the floor, so once she was low a steady drain pinned her at 1.0 and she stayed there. A bell replaced it: slow near the top, fastest in the middle, slow again near the bottom, with the same shape on rises and drops. At the floor a drop is now 20 percent of its mid-range size, so the floor is a place she can leave.

**The drift calibration of 12 hours.** The drift was first sized for 24 hours. 12 hours is faster and also makes small spacing differences between heartbeats unimportant. The drift was kept on the S curve by decision. A simulation run that took it off the curve was made with the earlier per-heartbeat mood term, so it does not show what happens with the final design.

**The daily +2.** It was added while her mood still drained her every heartbeat, as a simple way to get her off the floor. With the final design, where mood only changes the drift's speed, the +2 never applied in any of the 103 core simulation runs; in a longer extra run, one hour of hard chat at three times the usual feeling amounts left the older kindled no lower than 1.41, with no heartbeats at the floor. It remains in the design for now, and after testing it was kept as a hedge: it does no harm and guards against a problem. It is acknowledged as not an ideal solution but a straightforward one. It rides the existing day close instead of a new scheduled job, so it is one constant and one small branch. It is capped at the baseline so it can only help a low kindled, never push anyone above where she rests.

**Used to high energy: reserve and recovery.** A kindled used to high energy has more reserve, so her drops are slower and her rises faster. This is why drops are multiplied by baseline over her average and rises by her average over baseline.

**Used to feelings: both sides shrink, with a counter effect.** The intended behaviour is that being used to one kind of feeling makes it count for less, and makes the opposite kind count for less in proportion, while the familiar side still cancels the opposite side strongly. The exponents are 0.5 rather than 1 because stronger weakening of the familiar side hid her grief when joy was high (a case judged acceptable), and weaker settings brought the floor trap back. 0.5 on both was the setting that kept some response to grief with no trap. Its cost is that a hard one-hour chat recovers 1.75 hours slower to 3.0 and 2.5 hours slower to 5.0 than at an exponent of 1. Used to negative is the exact mirror.

**The 30-day gate and one-week wait.** Everything is neutral until she is older than 30 days; the 30-day gate is a design decision, and 30 days was the default already in use. The one-week condition on the energy average gives the average more data points before it acts: a kindled upgraded from the old system starts with an empty average, and its first few values would otherwise produce a large, unreliable multiplier.

**The clamp applied once.** All effects are computed from the same starting level and summed so the order of messages and drift cannot change the result, and the clamp only acts on the final sum.

**Saved feeling values.** See "What is saved". The comparison is a stand-in for tracking emotions in real time, which would be a separate and much larger system.

**No rounding.** The old whole-number rounding had no recorded reason. Each place that needs a whole number can round there.

## Known limits

- **Tuned on synthetic data.** The baseline, the speaker weights, the curve end and the daily +2 were set directly. The message cost, the modifier size, the used-to exponents and the drift step were worked out or checked in simulations with a synthetic kindled and a synthetic user in an offline harness. No real kindled was used. The numbers are defaults, tracked (or to be tracked) on #645. A test run on a synthetic persona checked them after the build; the daily +2 and the modifier's lack of a ceiling were kept as they are.
- **The mirror branch was tested offline only.** The used-to-negative half of the feelings rule was run only in the offline part of the test run (a synthetic kindled used to negative feelings), besides the k = 1 equality test and direct unit tests; the live run used a kindled used to positive feelings.
- **The high test jumps.** The mood factor counts a feeling only when the engine reports it as high. A feeling just under the threshold counts nothing and one just over counts its full strength, so F switches on with a jump. This is accepted and not smoothed, and it gets a code comment.
- **Real feeling movement per message is not simulated.** The harness folds fixed feeling amounts in before the heartbeat. The timing of the later feeling extraction is not modeled.
- **Hard chats at the extreme.** In simulation a young kindled in a three-hour hard chat can still touch 1.0 for a few heartbeats. A three-hour hard chat for an older kindled bottomed at 1.15.
- **Accepted edges.** A reply that starts in the instant between the wait returning and the apply guard makes that apply skip once. A message archived by compaction before the heartbeat that would read it is missed. For the daily +2: a kindled with no engine day yet can get one raise that did not follow a close, a close that fails, or is skipped because a reply is in flight, while the energy step still saves loses that day's raise, a local midnight that falls between the heartbeat's day-close drain and its clock read loses that day's raise, and a clock set forward and then corrected gives no raise while the engine's day is in the future. For the feelings-pass wait: a feelings pass that takes longer than 20 seconds has its changes counted at the next heartbeat, a heartbeat run between a background job's items does not wait for it, and a queue left stuck with no feelings pass coming (an item refused after the login expires, a turn that failed after queuing, a pass stopped by an error) makes each heartbeat wait the full 20 seconds until the next successful reply or app start; nothing is lost. Each gets a code comment and a commit-log note.
- **The drift beside a message can be larger than it looks.** With the calm and mood factors the drift can exceed a single message's plain drain. This is intended: the drift on its own is small, and what goes with it makes it larger.
