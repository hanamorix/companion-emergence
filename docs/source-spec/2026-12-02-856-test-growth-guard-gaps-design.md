# Closing the test-growth guard's four gaps (#856)

The test-growth guard (#746 part 2, PR #806) runs as a report-only trial. ToT's re-review of #806 listed four gaps to
settle before it is allowed to block a merge. This change settles all four: each is fixed or recorded as an accepted
limit in CONTRIBUTING.md's "Test growth" section. Turning blocking on (`--enforce`, and removing both
`continue-on-error` settings in `test.yml`) is a separate, later PR, made once ToT's open drafts are clear and he
agrees. Owner's choice, 2026-12-02: "Settle, block later".

The four gaps, as #856 states them:

1. `large_grid` accepts any non-empty reason, and the exemption stays on a test as its grid keeps growing.
2. Not every way a test is generated is followed: helpers two levels deep and `pytest_generate_tests` aren't, so a
   grid built that way isn't seen.
3. A conftest-only change reports no test changes, even when a fixture param added there multiplies many tests.
4. A renamed test counts all its ids as new.

## Goals

- A `large_grid` exemption covers a grid only up to the size it was granted for. Growing past that size is flagged
  again, so a reviewer sees it.
- The scanner rule sees a scan however deep in the test file's own helpers it sits, and sees scans in the file's
  `pytest_generate_tests` hook and its parametrized fixtures.
- Test growth that comes from a file other than a test file (a conftest, a helper module under `tests/`) is counted
  and judged.
- A test that was only renamed or moved is not judged as a new grid. A renamed test that also grew is judged on its
  extra ids.
- CONTRIBUTING.md states what the guard still can't see, so nobody has to find the limits by surprise.

## Non-goals

- Turning blocking on. No `--enforce` in `test.yml`, and both `continue-on-error` settings stay.
- Changing the "new tests must fail on the old code" check (`scripts/new_tests_fail_on_base.py`). It has the same
  rename effect (#851 hit it there), but its `no_base_failure` marker already handles that. Its script stays imported,
  never edited, as in #746.
- Clearing ToT's drafts (#655, #656 and the drafts built on #656). Their grids are his to mark or trim.
- Following scans into helpers imported from another module.

## Anti-goals

- A guard that stalls a good PR on a guess. A rename match must be confident, and a test that isn't matched is judged
  exactly as today, never worse.
- Meaningful extra CI time. The whole suite collects in about 8 seconds (measured 2026-12-02 on main: 14,917 tests).
  Collecting it at base and head adds well under a minute to a job with a 15-minute timeout.
- A marker people fill in by rote. The `ids=` number must match what the guard counts, and the guard's summary prints
  that count.

## Constraints

- The guard's scripts are `scripts/guard_test_growth.py` (CLI), `scripts/guard_test_growth_plugin.py` (pytest plugin
  writing one JSON row per collected test) and `scripts/guard_test_growth_rules.py` (pure rules, no I/O). Keep that
  split: new logic that needs no I/O goes in the rules module.
- The scripts run with only the standard library and pytest, on Python 3.12.
- Read every text file with `encoding="utf-8"`.
- The guard's tests are in `tests/unit/scripts/test_guard_test_growth*.py` and `test_ci_test_growth_guard_746.py`.
  The CLI tests build small throw-away git repositories and are skipped on Windows.
- New tests must fail on the base code (the #540 check), and each test's CPU time stays under 2 s.

## Approaches (picked: the first option for each gap, owner's choice 2026-12-02: "Go with them")

**Gap 1, a growing justified grid.**
- **Picked: the marker records the size it was granted for**, `large_grid(reason="...", ids=12)`. A grid that grows past
  that number is flagged again until someone raises it.
- Accept it as a limit: growth is already listed under "Justified with large_grid" on every PR, but never blocks.
- The exemption counts only in the PR that adds or edits the marker, so every later growth forces a touch, even a
  growth of one.

**Gap 2, scans the guard can't see.**
- **Picked: follow the same file's helpers to any depth, and read that file's `pytest_generate_tests` hook.** Imported
  helpers and a conftest's hooks stay accepted limits.
- Also follow imports across modules under `tests/`. It catches more, at the cost of much more code.

**Gap 3, a change only to a conftest.**
- **Picked: always collect the whole suite at base and at head.**
- Collect the whole suite only when a conftest or a helper under `tests/` changes. It's faster on most PRs, but it's a
  second code path to keep right.

**Gap 4, a rename counts as all new.**
- **Picked: pair a test that disappeared with a new test whose body is nearly the same**, using the duplicate finder's
  body matching, and compare their ids as one test.
- Accept it as a limit, so a renamed big grid needs a marker.

## Design

### Gap 1: `large_grid(reason=..., ids=N)`

- The marker takes a second keyword, `ids`: the number of collected ids the test function is granted. It must be an
  `int` (not a `bool`) of at least 1. A missing or invalid `ids` is a marker problem, reported like a missing reason:
  `@pytest.mark.large_grid needs ids=N, the number of ids it is granted for`.
- The plugin records, for each row, the function mark's reason and `ids` (today it records the reasons only).
- In `build_report`, a function's flags are exempt only while its id count at head is at most `N`. When the count is
  over `N`, every flag the function raised stays a flag, and the flag's detail adds
  `; large_grid grants N ids, it has M`. The flag is listed with the other flags and blocks once the guard is
  enforced.
- The "Justified with large_grid" list shows the count against the grant, for example `6 of 12 ids`.
- As today, only functions that gained ids in the PR are judged, so a marked grid that didn't change is never looked at.
- `pyproject.toml`'s marker description changes to `large_grid(reason, ids)` and says what `ids` is.
- No test in the repository uses the marker today (checked on main 2026-12-02), so nothing needs migrating.

### Gap 2: deeper scanner detection

The scanner rule stays AST-based and looks at one test file at a time.

- **Helpers to any depth.** Today `_resolved` follows one level: a module-level name's value, or the body of a
  same-file function called by name. It now follows those links transitively: names bound at module or enclosing-class
  scope, and same-file functions (module or enclosing class) called by name, to any depth. It keeps a visited set, so a
  cycle ends.
- **Names bound inside a followed function** (builder check, my call). Inside a function the resolver follows, and
  inside the `pytest_generate_tests` hook, a name assigned directly in that function's body is resolved to its value
  before the enclosing class and module are looked at. This is the usual way the hook is written
  (`files = sorted(ROOT.rglob("*.json"))`, then `metafunc.parametrize("path", files)`). Only plain and annotated
  assignments at the function's top level count; a name bound in a loop, a `with` or a nested block is an accepted
  limit.
- **The file's `pytest_generate_tests` hook.** When the test file defines a module-level `pytest_generate_tests`,
  each `*.parametrize(argnames, argvalues, ...)` call in its body is inspected. If the values scan (resolved
  transitively, as above), each argname it parametrizes is recorded. Every test in the file whose signature takes one
  of those names is a scanner test. Argnames are read only when they're a literal: a string (split on commas) or a
  list or tuple of strings.
- **The file's parametrized fixtures** (builder's-call extension of the owner's pick, same mechanism). A
  `@pytest.fixture(params=values)` at module or class level whose values scan marks its fixture name. Every test in
  the file whose signature takes that name is a scanner test.
- **Accepted limits**, recorded in CONTRIBUTING.md:
  - a helper imported from another module;
  - a hook or fixture defined in a conftest;
  - a `pytest_generate_tests` method on a class;
  - argnames that aren't a literal;
  - a name bound in a loop, a `with` or a nested block inside a helper or the hook;
  - a fixture reached only through another fixture or `usefixtures`.

  The cross-product rule still counts all of these ids, because it reads the collected tests. Only the "scanner"
  label is missed.

### Gap 3: whole-suite collection

- The guard collects the whole suite (pytest's `testpaths`, no file arguments) in the head tree and in the base tree,
  instead of only the PR's changed test files.
- The head collection keeps today's checks: exit status 0 or 5 only, the printed count equals the ids read, and the
  plugin rows match the ids.
- **A file that fails to collect at base is "not compared"** (builder check, my call). The base tree is collected
  with the PR's own environment, so a PR that removes or bumps a dependency can break the import of an old test file
  at base through no fault of that file. Making that "can't judge" would block such a PR with no way to fix it. So the
  guard reads which files errored from the base collection's `ERROR <path>` lines, and for each of them:
  - its head ids are not treated as new, so it raises no flag;
  - it's listed in the summary under "Not compared (failed to collect at base)", so a reviewer sees it.

  A base collection that exits with an error status but names no erroring file still can't be judged (exit 1), as
  `new_tests_fail_on_base._collect` already rules. Because that script can't be edited and doesn't return the
  erroring files, the guard collects the base tree with its own collector, built on `ntf._pytest` like
  `_collect_head`.
- File renames (`git diff --name-status -M30%`) are still applied to the base ids, now across the whole suite.
- The early "no test changes" return goes, because a PR that changes no test file can still change ids. What the
  guard does with growth from a PR that changes nothing under `tests/` is settled below: it's reported, not flagged.
- **The counts table** lists every test file the PR changes, as now, plus every other file whose ids were added or
  removed. The totals row covers the same files.
- **The scanner rule** runs on every head file that has new ids, not only changed files: a conftest change can add ids
  to an unchanged file whose own parametrize scans.
- **Duplicates** are still looked for only among the new functions in the PR's changed test files (builder's call:
  an unchanged file has no new bodies to compare).
- The anti-goal in the #746 spec ("the guard collects only the PR's changed test files") is superseded. The time it
  protected is still protected, by the measurement above.

### Gap 4: matching a renamed test

- After the file renames are applied, a **vanished function** is one with ids at base and none at head. A **fresh
  function** is one with ids at head and none at base.
- Their bodies are read with `test_bodies` (vanished ones from the base tree, fresh ones from the head tree) and
  compared with the duplicate finder's ratio: threshold 0.9, at least 20 tokens, as `likely_duplicates` uses today.
- **Pairing.** A vanished and a fresh function pair only when each is the other's single best match (builder check,
  my call, from the anti-goal "a rename match must be confident"). There's no fallback to a second choice. A pair may
  cross files (a test moved to another file). A function whose best ratio ties between two candidates is left
  unpaired and judged as today.
- **Effect.** For each pair, the vanished function's base ids are rewritten to the fresh function's name, keeping each
  id's `[...]` parameter suffix, the same way `remap_base_ids` rewrites a renamed file. New ids are then computed as
  usual. A test that was only renamed has no new ids, and one that also gained cases has only those as new.
- The counts table uses the file-renamed ids only, not the function pairing, so each file's base and head counts stay
  what pytest collected (builder's call).
- The summary gets a "Renamed or moved (matched by body)" section listing each pair and its ratio, so a reviewer can
  check a match.
- **Accepted limit:** a renamed test whose body also changed a lot, or is shorter than 20 tokens, isn't matched. It's
  judged as new, as today, and a `large_grid` marker justifies it.

### `CONTRIBUTING.md`, "Test growth"

- The `large_grid` example and text gain `ids=`: what it counts (the function's collected ids, as the guard's summary
  prints them), and that growing past it is flagged again.
- A short "What the guard can't see" list holds the accepted limits from gaps 2 and 4.
- The text saying the guard collects the PR's changed test files becomes "collects the whole suite at the merge-base
  and at the head".
- One line says growth from a PR that changes no file under `tests/` is reported, never flagged.
- The trial wording ("During the trial nothing blocks") stays. Blocking is the later PR.

### Growth from a PR that changes nothing under `tests/` (owner's choice 2026-12-02: "Report only")

With whole-suite collection, the guard also sees ids that appear because product code changed. For example, a test
parametrized over a list in `brain/` gains a case when that list gains an entry.
- **Counted and reported, never flagged.** When the PR changes no file under `tests/` (added, modified, renamed or
  deleted, conftest files included), the counts table lists the growth as usual, and the report has no flags, no
  `large_grid` grant overruns and no marker problems. The exit status is 0 with or without `--enforce`, unless the
  guard can't judge.
- The summary says so in one line under the table, so a reader knows why a growing table has no flags.
- A PR that changes any file under `tests/` is judged in full, including ids its product changes add elsewhere.
- Why: the author of a product change didn't write the grid that grew, so a block there lands on the wrong person.
  The rejected option was to judge it like any other growth.

## Wiring

The guard reads the collected tests (plugin rows) and the PR's diff. It feeds the `test growth guard` job's step
summary, and its exit status once enforced. It touches no brain state, and nothing in the brain reads it.

## Testing

- **Rules, as unit tests in `test_guard_test_growth_rules.py`:**
  - the `ids` grant: exempt at or under N, flagged over N with the detail text, and the `M of N` text in the summary;
  - transitive helper resolution: two and three levels, and a cycle;
  - `pytest_generate_tests` and fixture-param scanners: a scanning hook marks only the tests that take its argnames,
    and a non-literal argname marks nothing;
  - the rename pairing: an exact rename, a move across files, a tie left unpaired, a short body left unpaired, and a
    rename that also grew.
- **Plugin, in `test_guard_test_growth_plugin.py`:** `ids` is recorded, and a missing, `bool`, zero or non-int `ids`
  is a marker problem.
- **CLI, in `test_guard_test_growth.py` with throw-away repositories:**
  - a conftest-only change that adds a parametrized fixture is counted and flagged;
  - a renamed 2x3 grid is not flagged;
  - a test file that fails to collect at base is listed as not compared and raises no flag;
  - a base collection that exits with an error but names no file can't be judged;
  - the table lists an unchanged file whose ids changed;
  - a product-only change that adds ids to a cross-product grid is counted, raises no flag, prints the one-line note,
    and exits 0 with `--enforce`.
- The existing tests keep passing, adjusted only where whole-suite collection changes what the table lists.

## Left to the builder

- Function names, and how the transitive resolver is structured.
- The exact wording of new summary lines and marker-problem messages, within the plain style of the existing ones.
- Whether `ids` is read in the plugin or the rules, as long as an invalid `ids` reaches the report as a marker problem.
