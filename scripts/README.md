# Scripts — operator and contributor utilities

A handful of one-off and ongoing scripts that don't belong in the
canonical `nell` CLI. Each script is rated by **safety tier**: read
the tier before running and treat anything above tier 1 as
explicitly opt-in.

## Safety tiers

| Tier | Meaning | Examples |
| --- | --- | --- |
| **1 — Safe / CI** | Read-only or pure-temp. No live persona, no live LLM, no docs mutation. Safe to run in CI and on a contributor laptop unattended. | `smoke_test_wheel.sh`, `backfill_soul_for_persona.py --dry-run` |
| **2 — Safe with quota** | Talks to a real LLM provider via `claude-cli`. Spends real Anthropic quota but operates on a temp persona that gets torn down. | `stress_test_image.py` (set `RUN_LIVE_CLAUDE_STRESS=1`) |
| **3 — Live persona / mutating** | Reads or writes a real persona on this machine, or mutates tracked docs. Requires explicit `--live` opt-in. | `stress_test_voice.py --live`, `backfill_soul_for_persona.py` (no `--dry-run`) |

A script's docstring or `--help` is the source of truth for its tier;
this table is a quick map.

## Inventory

### `smoke_test_wheel.sh` — tier 1

Builds the wheel + sdist, installs the wheel into a fresh `uv venv`
under `mktemp`, and runs read-only `nell` invocations against the
installed package to confirm metadata / entry points are honest.
Asserts `brain.__file__` lives inside the temp venv so a working-dir
shadow can't false-positive.

```bash
bash scripts/smoke_test_wheel.sh
```

Cost: tens of seconds, network for `uv build`. No live persona. No
LLM calls. Adds the wheel + sdist to `dist/` (cleaned up on next
build).

### `check_bundled_sqlite3.py` — tier 1

Checks that the `sqlite3` program shipped beside the running Python starts, and that its `.recover` salvages a
small made-up database damaged in four ways, and that the app's own repair reads one of them with that program.
`app/build_python_runtime.sh` runs it at the end of every build that ships the program.

```bash
app/src-tauri/python-runtime/bin/python3 -B -P scripts/check_bundled_sqlite3.py
```

Cost: about a second, in a temporary folder.

### `measure_feels_high_thresholds.py` — tier 1

Copies a synthetic `memories.db` (the path is required: the database is not in the repository) into a fresh temporary directory, feeds its history through the emotion engine's own pure fold functions from an empty state, and counts, per reader condition (the body's rest need and temperature, the research gate, the reflex arcs, and the two frontend expressions), how often it fires under `engine_utils.feels_high_from`, the engine's rule, at each floor of `--floors` (default `0,0.1,0.25,0.5,1.0,2.0`; 0 is the rule without a floor). Two runs (every day active, and a fixed set of days off). It prints a host line (CPU model, architecture, AVX2, cores, RAM; the CPU model is the `model name` field of `/proc/cpuinfo` on Linux and `unknown` on any other system or when the field is missing or unreadable), the local time zone by name and UTC offset (days close on local time, so the counts depend on it), the database's sha256 and the commit, then firing counts after day 30 and over all ticks, the shift part and the range part alone, the near-zero firings, the survival floor of each floor-0 firing in buckets, how many feelings ever reach each floor, and R(F), the firings the floor removes from the reflex and temperature rows, with the plateau rule's proposal (none from a single floor). It checks its own invariants (counts never rise with the floor and the like) and exits 1 when one fails. Refuses a path under the brain's home directory, aborts on a non-empty `-wal` file, removes its copy when it ends, calls no model, no network.

```bash
bash scripts/measure_feels_high_thresholds.sh <path to memories.db> [--floors 0,0.1,0.25,0.5,1.0,2.0]
```

Cost: about 11 seconds with the 19,406-row synthetic database on a 4-core Ryzen 5 5500 host with AVX2 (6 seconds of it the measurement, the rest start-up and the database copy); a slower machine takes longer. No LLM, no live persona, no network.

### `ci_scheduled_run_alarm.py` — tier 1 in tests, writes GitHub issues in CI

Run by `.github/workflows/scheduled-run-alarm.yml` when a scheduled run of `mutation` or `timing` completes (#906). A
run that did not succeed is raised on the one open issue for that workflow (found by a hidden marker, opened if there
is none), naming the jobs that did not pass. A `mutation` run, red or green, whose `excluded-tests.txt` is not empty
is also raised in a second issue, once per list. It closes nothing. It reads `WORKFLOW_NAME`, `CONCLUSION`, `RUN_ID`, `RUN_URL` and
`REPO` from the environment and calls `gh`.

Not for running by hand: with a `GH_TOKEN` that can write, it opens and comments on real issues. The tests use a fake
`gh`. Cost: a few API calls and, for a `mutation` run, its report downloads. No LLM, no live persona.

### `report_vocabulary_changes.py` — tier 3 (reads a live persona with `--live`; writes nothing)

Reports what loading would change in a persona's `emotion_vocabulary.json`: entries changed (each field before and after), dropped or merged, added, engine half-lives that would change, entries the loader skips, unusual values in the file as written (a half-life or clamp that is not a number above 0, a null or blank description, an unknown category), whether NaN or infinity blocks every write, and how many placeholders the running app would ask the model to describe. It runs the app's own load, saved-state name check and repair on a temporary copy (with the file's backups, the repair state, the heal marker, `state/emotion_state.json` and `memories.db`) and removes the copy; the original folder is not written. For the owner to run on their own machine: the default output holds feeling names and descriptions, so never paste it; `--shapes-only` prints counts and shapes that are safe to paste in an issue. A file under the brain's home directory needs `--live`. Close the app first: with a non-empty `memories.db-wal`, or a database that cannot be read, the names from memories are not reported (and the report says so).

```bash
uv run python scripts/report_vocabulary_changes.py <path to emotion_vocabulary.json> --live --shapes-only
```

Cost: a few seconds. No LLM calls (no provider is built), no network.

### `stress_test_image.py` — tier 2

Builds a temp persona in `tempfile.mkdtemp`, starts an in-process
bridge with the real `ClaudeCliProvider`, uploads a 4×4 PNG, sends a
chat with `image_shas`, and asserts Nell's reply mentions visual
content. Tears down the temp persona on exit.

```bash
RUN_LIVE_CLAUDE_STRESS=1 uv run python scripts/stress_test_image.py
```

Cost: one live `claude --print` subprocess call (one Anthropic
API-billing event under your Claude Code subscription). The
`RUN_LIVE_CLAUDE_STRESS=1` gate exists so a contributor can't burn
quota by accident.

### `stress_test_voice.py` — tier 3 (when `--live`)

Multi-turn voice / persona stress harness. Defaults to refusing
contact with a real persona — pass `--persona-dir <path>` for an
isolated temp persona, or `--live --persona <name>` to target the
user's installed companion-emergence persona.

```bash
# tier 1 — pure dry run, no LLM, no live state
uv run python scripts/stress_test_voice.py --persona-dir /tmp/test-home/personas/test --no-write

# tier 3 — live persona, real provider, writes report
uv run python scripts/stress_test_voice.py --live --persona nell --output /tmp/voice-report.md
```

Cost (tier 3): many live provider calls; mutates the live persona's
memory store. Reports default to stdout; pass `--output <path>` for
a Markdown report. The previous version hardcoded the live Nell
persona dir + an `/audits/` doc path and overwrote a tracked file
on every run; the rewrite preserves no such defaults.

### `update.sh` — tier 3

Applies the current git state over an existing install (#179). Reads
`nell paths install_root` / `install_kind`, stops the supervisor,
updates a **source** install with `git pull --ff-only` + `uv sync`, or a
**bundled** desktop-app runtime by building a wheel from the source tree
and installing it plus locked deps into that runtime (restoring the
relocatable `bin/nell` wrapper afterwards), checks `nell --version`,
and starts the supervisor again. A failure after the stop still
restarts the brain.

```bash
bash scripts/update.sh --persona <name> --dry-run   # print the plan, run nothing
bash scripts/update.sh --persona <name>             # main; --ref <ref> for another
```

Needs `git` + `uv`. Linux `.deb` installs re-run under `sudo`; macOS
`.app` installs need `--allow-app-rewrite` (rewriting the bundle
invalidates its signature). Not on Windows (#255).

### `backfill_soul_for_persona.py` — tier 3 (when not `--dry-run`)

Re-derives soul candidate entries from the active memory store for a
persona that's missing them (e.g. a partial migration). Read-only
under `--dry-run`; writes to `<persona>/soul_candidates.jsonl` and
`<persona>/soul.json` otherwise.

```bash
# tier 1 — dry run, prints what it would do
uv run python scripts/backfill_soul_for_persona.py --persona nell --dry-run

# tier 3 — actual backfill
uv run python scripts/backfill_soul_for_persona.py --persona nell
```

The supervisor must be stopped before a non-dry-run backfill so the
JSONL append and a live soul-review pass don't race.

## Adding a new script

If you add anything here:

1. Lead the docstring with a tier line: `# Safety tier: <N>`.
2. Default to safe behavior; require an explicit flag (or env var)
   to escalate.
3. Document the cost (LLM quota, mutation surface, runtime).
4. Add an entry to this README under **Inventory**.
