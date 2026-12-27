# A count of every background model call (#799, step 1)

Decision sheet v3, 2026-11-28 (lines S5–S36). Every statement below cites the sheet line it comes from.

## Intent

#799's purpose is to make sure no runaway loop quietly burns calls, and to show where the calls are going in case one is [S5].

Today nothing counts the background calls (ledger Evidence, 2026-11-28):
- six features keep their own daily limits;
- about twenty call paths have none;
- `chat_usage.jsonl` gets usable rows from only two of them.

So no one can tell what a normal day looks like, or spot a runaway after the fact.

The work ships in two steps [S7]:
- **Step 1 (this spec):** counts every background call and stops nothing.
- **Step 2 (Deferred):** adds a ceiling once step 1 has data [S10].

## Design

### What is counted [S6, S18, S29, S32]

- **What a background call is.** A background model call is a call of a provider's `generate()`. `complete()` delegates to it, and chat uses `chat()` / `chat_stream()`, which are not counted [S6].
- **When a call counts.** A call counts the moment `generate()` starts the model, so a call that hangs, fails or times out has already been counted [S18]:
  - **The Claude CLI provider:** immediately before the one `subprocess.run` of `claude -p` in `ClaudeCliProvider.generate` (`brain/bridge/provider.py`).
  - **The Ollama provider:** immediately before `OllamaProvider.generate` hands off to `self.chat`.
- **One function.** The counting is one function, `count_model_start(model, persona_dir)`, in a new module `brain/bridge/call_counter.py`, which both providers call. Each provider resolves the persona (The persona) and passes the folder, or `None`. These two names are fixed, because the comment on #655 names them [S29, S34, S36].
- **Not counted:**
  - a call refused before it starts: the shutdown refusal and the expired-login skip at the top of `generate()` [S18];
  - `FakeProvider` [S18];
  - `ClaudeCliProvider.probe()`, the model check the user starts from settings [S32].
- **#655's live sessions.** ToT's open draft #655 adds `ClaudeCliProvider.open_session()`. Its `ClaudeCliSession.generate(prompt)` answers prompt after prompt without going through the provider's `generate()`. A comment on #655 asks for one `count_model_start` call per prompt the session sends. Whichever of the two PRs merges second adds that call, so no prompt goes uncounted [S29].

### The label [S17, S25, S31, S34]

- **How it is read.** `count_model_start` walks the call stack outward from its own caller. It takes the first frame whose module, `frame.f_globals["__name__"]`, starts with `brain.` and that is not skipped. A path test is not used, because it breaks on Windows separators and on the overlay layout [S17, S25, S36].
- **Skipped frames [S25, S31]:**
  - frames in `brain.bridge.provider`, `brain.bridge.model_tier` and `brain.bridge.call_counter`;
  - any frame whose function is named `generate` or `complete` and whose `self` has a `generate` method. This covers the chat server's `_StreamingProxy` (`brain/bridge/server.py`) and any future wrapper [S31, S36].
- **Its form.** The label is that module's dotted path without the `brain.` prefix, a dot, and the frame's qualified function name (`co_qualname`) [S17, S34, S36]. For example:
  - a method reads `<module>.<Class>.<method>`;
  - the memory gate's inner classifier reads `engines.consolidation._make_haiku_classifier.<locals>._classify`.
- **No brain frame.** A call with none is labelled `outside brain` [S25].
- **No call site changes** [S17].

### The persona [S20, S21, S34]

- **Its source, first one present wins [S21, S35]:**
  1. the `persona_dir` passed to `generate()`, when it is not `None`;
  2. the persona folder `build_tier_provider` attached to the provider. It is set as a plain attribute after `get_provider` returns, so the `get_provider` test seam is unchanged;
  3. otherwise `unknown`.
- **Ollama.** Its `generate` takes no `persona_dir`, so it uses the attached folder or `unknown`.
- **How it is recorded.** By the persona folder's name [S20, S34].

### The file [S19, S20, S22, S23, S30, S34]

- **Path:** `<KINDLED_HOME>/usage/background_calls.json`, one per data home, under `brain.paths.get_home()` [S20].
- **Content, per local calendar day** (keyed by the `YYYY-MM-DD` of local time) [S19, S34]:
  - a count for each (persona, label, model) triple;
  - 24 hourly totals, one per hour of the day (0–23). A clock-change day's repeated hour adds to the same slot, and its missing hour stays 0.
- **Retention:** today and the 29 days before it. The 30 is a fixed constant in `brain/dev_constants.py`, and older days are dropped whenever the file is written [S19, S34].
- **Writes [S23, S30]:** each count is a read, an increment and a write, all held under `brain.utils.file_lock.locked_within(path, seconds)`.
  - **The wait:** 2 seconds, a fixed constant in `brain/dev_constants.py`.
  - **A run-out wait** raises `LockTimeoutError` and never enters the body. That call goes ahead uncounted.
  - The bridge and a CLI process counting at the same moment lose no count.
  - The write goes through `brain.health.json_io.write_json` with no backups.
- **Never blocks a call [S22, S34]:**
  - **The read:** the counter reads with `json_io.read_json(..., expect=dict, validate=<shape check>, recover=Recovery.HEAL)`.
    - The shape check covers the days, the triple counts and the 24 hour slots.
    - With no backups, an unreadable or wrongly shaped file is set aside as `<name>.corrupt-<stamp>` and counting starts fresh.
  - **Any other error,** including a run-out lock wait, is caught. It is logged through `brain.utils.log_throttle.count_throttled` with `interval_s=3600`, so at most once an hour, and the call goes ahead [S22, S30, S36].
- **Readers (builder detail under S22 and S24).** `nell usage` and `/health` read with `Recovery.DEFAULT`, `expect=dict` and the same shape check, without the lock, so a reader never writes or waits. A shape failure reads as no data [S34, S36].

**Alternatives considered:**
- **`chat_usage.jsonl`:** it logs only two background paths, has no job field, and nothing reads it.
- **The six per-feature counts:** they give no total and each covers one feature.
- **No existing store counts every `generate()` call.**

The counter reuses `json_io` and `file_lock`, the shared accessors #465 points the six per-feature counts toward.

### What you see [S9, S24, S34]

- **`nell usage`:** prints, for today and the 13 days before it [S9, S24, S34]:
  - each day's total across the data home;
  - a row per (label, model, persona) with its count. The persona column comes from S20's tag.
- **`nell usage --hours`:** adds today's 24 hourly totals [S24].
- **`/health`:** gains `background_calls_today`, today's total across the data home. It is 0 when the file is missing or cannot be read. It is an additive field [S9, S24, S34].
- **Nothing else:** no settings page, no dashboard, and nothing the persona sees [S9].

### What step 1 does not do [S10, S14, S15, S16]

- **No ceiling:** no call is refused because of the count [S10]. A runaway is visible but not stopped [S14].
- **The six existing per-feature limits** are unchanged [S15].
- **The deferred per-minute ceiling** stays deferred unless the counts show bursts. S16's trigger is unchanged, and the hourly totals show bursts only coarsely [S16, S36].

## Wiring [S26, S33]

- **What it is:** the counter is operator tooling, not one of the persona's organs. It watches the brain's calls and takes no part in her emotional or memory life, so it feeds no loop there [S33].
- **Reads from:** every model start in `ClaudeCliProvider.generate` and `OllamaProvider.generate`, and #655's session prompts once both PRs are in.
- **Feeds:** `nell usage`, `/health` `background_calls_today`, and step 2's ceiling (Deferred).
- **Maturity:** `docs/maturity-manifest.md` lists it as tooling [S33]. The manifest has no such section yet, so the build adds one after the DORMANT / UNUSED section; the heading wording is the builder's.

## Deferred [S11, S12, S13, S27]

**Step 2, the backstop.** It is recorded here, in the deferred-items memory and in the next brainstorm [S27].

- **Trigger:** one to two weeks of step-1 counts.
- **The ceiling:** a daily ceiling in `brain/dev_constants.py`, proposed as 3× the busiest measured day. The owner chooses the real multiple then [S11].
- **Past the ceiling:**
  - further background calls that day are refused with the existing `ThrottleDeferred` "not now" signal before they start;
  - chat is never refused [S12].
- **Known, for step 2's own spec to decide** (ledger Evidence): four jobs do not take a refusal cleanly.
  - voice reflection and vocab repair advance their own schedules even on a refusal;
  - maker and notes charge their own daily count before the call.
- **How it shows:**
  - the first refusal of a day logs one warning, sends a supervisor event and shows in `/health`;
  - `nell usage` names the job that ran away;
  - nothing reaches the persona or the app's normal screens [S13].

## Acceptance

| Sheet | Check | Before ship? |
|---|---|---|
| S6, S18, S32 | A `ClaudeCliProvider.generate` call with `subprocess.run` stubbed adds 1 to today's count. It does so also when the stub raises `TimeoutExpired` or returns a non-zero exit. A call refused by the shutdown check or the expired-login skip adds nothing. `OllamaProvider.generate` with `chat` stubbed adds 1. `FakeProvider`, `chat()` and `probe()` add nothing. | yes |
| S17, S25, S31 | A call made from a function in a `brain/` module is labelled with that module and the function's qualified name. A call through `complete()`, through a provider built by `build_tier_provider`, or through the server's `_StreamingProxy` is still labelled with the real caller. A call with no brain frame is `outside brain`. | yes |
| S20, S21, S35 | A provider from `build_tier_provider(persona_dir, tier)` records `persona_dir.name`. A `ClaudeCliProvider` called with `persona_dir` records that folder's name, also when another persona is attached. A provider with neither records `unknown`. | yes |
| S19, S34 | Two calls at 09:10 and 14:30 local time give the day's triple count 2, with 1 in hour slot 9 and 1 in slot 14. A file holding a day 30 days back drops it on the next write, and keeps the day 29 days back. | yes |
| S22, S36 | An unreadable file, a file holding a JSON list, and a file whose day holds a bare number are each set aside, and counting restarts at 1. A count whose write raises lets the call go ahead, and its log line appears once over an hour of failures. | yes |
| S23 | A competing increment injected between another counter's read and write is not lost: the final count is 2. The test fails with the lock removed. | yes |
| S30 | With the lock held elsewhere, a count gives up after the 2-second wait, the call goes ahead and the miss is logged. Shown with a short wait constant in the test. | yes |
| S24, S34 | `nell usage` on a prepared file prints today and the 13 days before, with home-wide day totals and the per-row counts. `--hours` adds the 24 hourly totals. `/health` has `background_calls_today` equal to today's total, and 0 with no file or an unreadable one. | yes |
| S26, S33 | `docs/maturity-manifest.md` lists the counter as tooling. | yes |
| S18, S28 (builder verification) | A live call of the real Claude CLI from a temp `KINDLED_HOME`, through `scripts/clean_shell.sh`, adds one row with the caller's label and the resolved model. One call. | yes, before ready |

## Invariants

| Invariant | Holds? | Where |
|---|---|---|
| I1, the user surface | holds | an operator-only CLI command and a `/health` field; no settings page and nothing the persona sees |
| I2, organs read and feed the loops | n.a. | operator tooling, not an organ (Wiring, S33) |
| I3, organ promotion | n.a. | tooling; listed as tooling in the manifest (S33) |
| I5, older brain reads state | holds | a new file and an additive `/health` field; no existing field changes |
| I11, frontend through the bridge | holds | `/health` is a bridge route; `nell usage` is a CLI command, not the frontend |
| I12, Claude CLI on the subscription | holds | the provider is unchanged except for the count |
| I14, macOS, Windows and Linux | holds | `locked_within` is cross-platform, `json_io` writes UTF-8, the day is local time and a clock-change hour is defined (The file) |
| I16, a canary for an invariant | holds | the S6/S18 test counts through the real `generate()`; the S17 test covers the proxy path |
| I4, I6–I10, I13, I15, I17 | n.a. | no memory store, cadence, autonomy, body, gate, salience, prompt, overlay or tracked personal data |

## Build

- **The loop:** guarded-change [S28].
- **Overlap:**
  - ToT's #655 changes `provider.py`, near `generate()`, and also `model_tier.py`, `server.py`, `cli.py`, `dev_constants.py` and `docs/maturity-manifest.md`.
  - #803 and #656 change `server.py`, `cli.py` and `dev_constants.py`.
  - #786 and #827 change `cli.py`.
  - So whichever merges second rebases on lines near each other. S29 covers the one change in behaviour.
- **Left to the builder:**
  - the JSON layout inside a day, provided it holds the S19 counts;
  - other function names;
  - the CLI's column layout;
  - the new `dev_constants` entries (the 30-day keep, the 2-second wait), which also update `tests/snapshots/dev_constants.json`.
