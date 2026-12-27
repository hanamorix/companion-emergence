# The D gate's retry runs on Sonnet and says so (#533)

Decision sheet v4, 2026-11-28 (lines S6–S20; S19–S20 are the owner's answers to the build's plan review). Every statement below cites the sheet line it comes from, or says it
describes today's code (lines S1–S5). The code named here is `main` after #842 (#841) merges, which this build waits for
[S15]. The acceptance table covers more cases than S13 lists; each extra row cites its line.

## The problem

Today's code [S1–S5]:
- **The retry.** When the outreach review's D gate gets a malformed or unsure first reply, `reflection.run` (`brain/initiate/reflection.py`) retries once with the same messages [S1].
- **The same model again.** The retry's call comes from `_make_sonnet_call` (`brain/initiate/review.py`), which wraps the same Haiku-tier gate provider as the first call [S2].
- **A false log.** The retry is logged in `initiate_d_calls.jsonl` as `model_tier_used: "sonnet"` [S3].
- **A false reason.** When both attempts are unsure, the decision is forced to filter with "ambivalent — both my fast and slow voice were uncertain", though one voice answered twice [S4].
- **Not the design.** The module docstring says the design was to escalate to Sonnet. That design is lost (#797) [S5].

## Design

### The retry [S6, S9, S16]

- **Its provider.** `run_initiate_review_tick` builds a second provider beside the gate provider: `build_tier_provider(persona_dir, TIER_BACKGROUND_GENERATIVE)`. That's the persona's background-writing model, Sonnet by default. `_make_sonnet_call` wraps it, and `_make_haiku_call` keeps the gate provider [S6, S9].
- **No new setting.** The model is whatever the existing `model.background_generative` setting names [S6, S16].
- **When it runs:** once, after a malformed first reply or one holding a low-confidence decision. The messages are the same as the first call's. That is today's behaviour, and only the provider changes [S1, S6].
- **Cost:** one call on the background-writing model, on a tick whose first reply was malformed or unsure, so at most one per 15-minute review tick [S6, S16].
- **#844.** Once #844 merges, its background-call counter counts the retry like any background call [S6, S16].
- **What stays as today [S4, S17]:**
  - A deferral on the retry (`ThrottleDeferred` or `ProviderAuthDeferred`) quietly defers the whole tick. No row is written, every candidate stays queued, and the first reply is discarded [S17].
  - A retry whose reply is still malformed promotes every candidate [S17].
  - When both attempts are unsure, the decision is forced to filter with the existing reason [S4]. With the shipped defaults that reason is now accurate. It is not when the generative tier names the gate's own model, or when the provider kind ignores the tier (`ollama`, `fake`) [S16, S18].
  - A rate-limited retry is handled by today's rule for a rate-limited D call: every queued candidate goes to draft space and leaves the queue. The row is `"sonnet"` with `rate_limit` and the retry's model [S19].
  - Deferral, malformed and rate-limit handling of the retry are revisited with #829 [S17, S19].

### The log [S7, S10, S16]

- **`model_tier_used`** keeps its role meaning [S7]:
  - `"haiku"` is a row recording the first attempt;
  - `"sonnet"` is a row recording the retry, including a retry that failed.
- **A new field, `model`,** holds the label of the provider that made the call the row records [S7, S10, S18].
- **Where the labels come from [S10, S18]:**
  - `ReflectionDeps` gains `gate_model` and `retry_model`.
  - `run_initiate_review_tick` reads both with `model_label_for_provider(provider, tier)` (`brain/bridge/model_tier.py`) when it builds the deps, just before the gate runs. The tier is `TIER_BACKGROUND_HOUSEKEEPING` for the gate provider and `TIER_BACKGROUND_GENERATIVE` for the retry provider.
  - `reflection.run` puts `gate_model` on every first-attempt row and `retry_model` on every retry row, including the rows of a call that failed. The `LLMCall` 4-tuple is unchanged.
  - It is that function's best-effort label of what the provider runs, not an echo from the response.
- **The schema.** `DCallRow` (`brain/initiate/d_call_schema.py`) gains `model: str | None = None`. `to_dict` always writes it, as null when unknown. `from_dict` reads it with `.get`, so a row without it reads as `None` and an older brain that ignores it keeps working (I5) [S7, S16, S18].

### The background slot [S8, S11, S16]

- **One slot for the tick.** `run_initiate_review_tick` takes `cli_throttle.background_slot()` once, immediately before the gate's providers are built, and holds it through every compose path [S8, S11, S18]. That is after the queue is read and found non-empty, so an empty queue takes no slot, as today [S16].
- **No second slot.** The compose loop's own `background_slot` block is removed, since the slot is not re-entrant and a second take by the same tick would be denied [S11].
- **What moves inside the slot.** Every compose path is inside it, the promote-all after three failures included. That path runs outside any slot today [S16].
- **A busy slot.** The tick returns before any D call, with every candidate still queued and nothing logged: no `initiate_d_calls.jsonl` row and no audit or draft write [S8, S18].
- **Before the slot, as today:** `run_calibration_closer_tick` and `run_resonance_tick` still run first, as today [S16].
- **Chat still pauses composing.** Inside the slot, after D and before any composing (the compose loop and the 3-failure promote-all), the tick checks whether chat became active. If it did, the tick stops with the promoted candidates left queued for the next tick, as a busy compose slot does today; the D row is still written [S20].
- **Drift history.** Rows of retried ticks enter `detect_drift`'s history like any decided row. Mixed first-attempt and retry models there are accepted [S16].

### The docstrings [S12, S16]

- **`reflection.py`:** the module docstring's "Model tier: Haiku 4.5 by default; escalates to Sonnet 4.6 on low-confidence/parse-fail" becomes "escalates to the background-writing model (Sonnet by default) on low-confidence/parse-fail".
- **`_make_sonnet_call`:** the whole docstring is rewritten to say it wraps the generative-tier provider. It drops "identical to _make_haiku_call", "Both wrappers call provider.generate() identically" and "future versions may inject separate provider instances per tier".

## Acceptance

| Sheet | Check | Before ship? |
|---|---|---|
| S6, S9, S10 | Through `run_initiate_review_tick` with fake providers, where `build_tier_provider` returns a gate fake for the housekeeping tier and a retry fake for the generative tier: a first reply holding a low-confidence decision calls the retry fake once. The row says `model_tier_used: "sonnet"` and `model` = the retry fake's label. | yes |
| S6, S9 | A malformed first reply also calls the retry fake once, with the same row fields. | yes |
| S7, S10 | A clean first reply never calls the retry fake. The row says `"haiku"` and `model` = the gate fake's label. | yes |
| S10, S16 | A retry that fails (provider error) writes a `"sonnet"` row with the retry fake's `model`. A first call that fails writes a `"haiku"` row with the gate fake's `model`. A both-low tick writes a `"sonnet"` row and a forced filter. | yes |
| S17 | A `ThrottleDeferred` from the retry writes no row and keeps every candidate queued. | yes |
| S7, S16 | An older-format row without `model` reads back with `model` None. | yes |
| S8, S11 | With the slot denied, neither fake is called, every candidate stays queued, nothing is logged and nothing is composed. With the slot granted, the slot is taken exactly once per tick, including a tick that composes and a 3-failure promote-all tick. | yes |
| S19 | A retry that is rate-limited writes a `"sonnet"` row with `rate_limit` and the retry fake's `model`, and every candidate goes to draft space. | yes |
| S20 | A chat that starts during the D call stops composing: nothing is composed, the promoted candidates stay queued, and the D row is written. | yes |
| S14, S16 | Live check on a temp `KINDLED_HOME` through `scripts/clean_shell.sh`: the first call is stubbed to an unsure reply and the retry is the real generative-tier call. One call on the background-writing model. The retry's reply parses. The row also records `"sonnet"` and the real model id, a builder check. | yes, before ready |

## Wiring

No new organ.
- **Reads:** the same candidates as today.
- **Feeds:** the same compose loop and draft space.
- **Its rows** feed `detect_drift` (The background slot).
- **Counting:** once #844 merges, its counter counts the retry.

## Invariants

| Invariant | Holds? | Where |
|---|---|---|
| I1, the user surface | holds | no new setting: the existing `model.background_generative` (S6) |
| I5, older brain reads state | holds in effect | `model` is additive with a default, and `DCallRow.from_dict` reads it with `.get`. The reader uses explicit keys, not `state_compat.from_known_fields`, so the invariant's letter is not met, but it already tolerates unknown fields (The log) |
| I7, autonomous behaviour | n.a. | not a new behaviour. The review keeps its cadence and D's existing bypass of the daily cost cap; the retry adds at most one call per tick, and the calls now take the background slot (S8, S16) |
| I12, Claude CLI on the subscription | holds | both providers come from `build_tier_provider` |
| I16, a canary for an invariant | holds | the S8/S11 test pins that the gate's calls run inside the slot |
| the others | n.a. | no store, cadence, body, gate-threshold, prompt-prefix, platform or overlay change |

## Build

- **Order:** after #842 merges, rebased on main, through guarded-change [S15].
- **Left to the builder:** the helper and fake names, and where in the tick the retry provider is built, provided it is after the queue check.
