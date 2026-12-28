# Contributing

This is a two-person project. The goal of this doc is to keep us from stepping on each other's work — no accidental double-fixes, no surprise merge conflicts, no "wait, are you touching that file too?"

If something in here stops making sense or gets in the way, edit it. This is a living doc, not a contract.

## The core idea

**The repo is the source of truth for who's working on what.** Not Discord, not a doc, not memory. If it's not reflected in an issue or a draft PR, it doesn't exist as far as coordination goes.

Two habits make this work:

1. **Assign yourself an issue before you start working on it.** That's your claim.
2. **Open a draft PR as soon as you start writing code.** That's your "hands off this area for now" signal.

Everything below is just the mechanics of those two habits.

## Issues: what needs doing

Every bug, feature, or chunk of work gets an issue in the Issues tab.

- **Before starting work**, check the Issues tab for anything related. If it exists, assign yourself (Assignees field, right sidebar). If it doesn't, open one and assign yourself.
- **If an issue is assigned to the other person, don't start work on it** without talking first. They might be mid-thought on it even if there's no PR yet.
- **Labels are optional** but `bug`, `enhancement`, and `question` are worth using so we can filter.
- **Closing:** put a `Closes #12` line in the PR **description** — one per issue the PR resolves. GitHub auto-closes each when the PR merges. Three things that have bitten us:
  - **One keyword per issue.** `Closes #12` closes #12; a prose list like "#12/#13" closes nothing. Two issues → two lines.
  - **Squash-merge only reads the PR description,** not commit messages — so the `Closes` lines have to be in the PR body, not in a commit.
  - **Check after merging** that each issue actually closed; manually close any that slipped through. (`Fixes` and `Resolves` work the same as `Closes`.)
- **Out-of-scope follow-ups get their own issue, not a PR note.** If you notice separate follow-up work while doing a PR (a related bug, a deferred cleanup, a "should also do X later"), open an issue for it. A note buried in a PR description disappears once the PR merges; an issue stays on the board.

## Branches: never commit to main

Always work on a branch. The naming convention is `yourname/short-description`:

```
ThinkerOfThoughts/fix-provider-path-resolution
hanamorix/systemd-unit-cleanup
```

Create and push a branch:

```bash
git checkout main
git pull                                    # start from current main
git checkout -b yourname/what-you-are-doing
# ... make an initial commit, even a small one ...
git push -u origin yourname/what-you-are-doing
```

The `-u` sets the upstream so future `git push` and `git pull` on this branch just work.

## Draft PRs: your "I'm working here" signal

**Open a draft PR as soon as you have a branch pushed**, even if you've barely started. This is the single most important habit in this doc.

Steps:

1. Push your branch (above).
2. Go to the repo on GitHub. It'll show a yellow banner: "Compare & pull request." Click it.
3. Write a title. `WIP: <what you're doing>` is fine. Description can be one line.
4. **Click the dropdown on the green button and pick "Create draft pull request."** Not the default green button.
5. Done. The other person can now see the branch exists, what files it touches, and roughly what you're up to.

While the PR is a draft:
- It can't be accidentally merged.
- GitHub will show if your changes conflict with anything on main.
- The other person can leave comments if they see a problem early.

When you're actually done:
- Push your final commits.
- Click "Ready for review" on the PR page.
- The other person reviews, comments if needed, and clicks Merge.

## Checking before you start work

Before starting on anything, take 30 seconds to look at:

1. **Issues tab** — is there already an issue for this? Is it assigned?
2. **Pull requests tab** — filter by "Open." Is the other person already touching the files you're about to touch?

If yes to either: talk in Discord first. Otherwise proceed.

## Keeping your branch current

If the other person merges a PR while you're mid-work, your branch is now behind main. Catch up:

```bash
git checkout main
git pull
git checkout yourname/your-branch
git merge main
```

If there are conflicts, git will tell you which files. Open them, look for the `<<<<<<<` / `=======` / `>>>>>>>` markers, decide what the file should actually look like, remove the markers, `git add` the file, `git commit`.

**Do this every day or two, not once at the end.** Small merges are easy. A week-old branch merging into a changed main is a bad afternoon.

## Stacked pull requests

Sometimes one piece of work needs another that isn't merged yet, so you base the second PR on the first PR's branch instead of on main. That's a **stack**: PR B's base is PR A's branch, PR C's base is PR B's branch, and so on.

**The rule: a PR only ever merges into main.** Merge the bottom of the stack first. When PR A merges, GitHub deletes its branch (the repo has "automatically delete head branches" turned on) and **retargets PR B to main by itself**. Then B is merged, then C, one at a time, bottom-up. Never merge a PR into another PR's branch.

### After the PR below is squash-merged: rebase the next one

This repo squash-merges, so main gets PR A as one new commit, while PR B's branch still carries A's original commits. Wherever B changed lines that A also changed, B now conflicts with main, even though nothing is actually wrong. Replay only B's own commits onto main:

```bash
git fetch origin
git rebase --onto origin/main <A's last head commit> <B's branch>
git push --force-with-lease origin <B's branch>
```

`<A's last head commit>` is the commit A's branch pointed at when it merged: `gh pr view <A> --json headRefOid -q .headRefOid` prints it, and the merged PR's page shows it too. The rebase drops everything up to that commit (A's work, already on main as the squash commit) and replays B's commits on top of main. The result has the same content as the old stack. Do this before marking B ready for review. (Found on the #402 → #406 stack, #407.)

### What helps you follow it

- **The `stack-guard` check** is red on any PR whose base isn't main. Its message says what to do: "merge #N first" while the PR below is open, or "retarget this PR to main" if the PR below has already merged. Once the PR targets main it goes green. A base change re-runs it, and the check reads the PR's current base, so re-running it by hand also works.
- **A stranded-changes alarm.** If a PR does get merged into anything other than main, a comment appears on it within seconds. It says whether the changes will still reach main (the branch's own PR is still open: merge that next) or are **stranded** (that PR had already merged before this one, or was closed), and how to recover: open a PR from that branch to main. It stays quiet if the branch's PR merged *after* this one and so carried the changes along.
- Both only show up on branches that include the workflow, so merge main into an older branch to get them.

### It's a signal, not a lock

The red check can't stop the merge button. GitHub's "required checks" belong to the branch a PR merges *into*. A stacked PR merges into a feature branch, which has no protection, so even a check marked required on main never gets a say. (Issue #282 hoped for a hard block. As far as we can tell, the only way to get one, a ruleset requiring the check on every branch, would also get in the way of ordinary pushes to feature branches. That's untested, and we haven't tried it.)

What really keeps stacks safe is the **auto-delete setting**. Once PR A merges, its branch disappears within a couple of seconds and PR B is moved to main, so there's no stale branch left to merge into. The check warns you before a mistake, and the alarm tells you straight after one.

It guards against accidents, not against someone deliberately editing it: a PR runs its own copy of the check. Between the two of us, that's the point.

### Why: the F2 stack (24 September)

A stack of three PRs (#271 at the bottom, then #274, then #277 on top) was merged within 36 seconds, and not bottom-up:

- **#271** merged into main. Auto-delete was **off** then, so its branch stayed.
- **#277** merged into #274's branch while #274 was still open.
- **#274** merged into #271's branch, which had already reached main 36 seconds earlier.

GitHub showed all three as "merged", but #274 and #277 never reached main. That branch sat 23 commits ahead and had to be recovered by hand with #281. Auto-delete has been on since 25 September. With it on, #271's branch would have been deleted and #274 retargeted to main within about two seconds.

The rule is "base must be main" rather than "the PR below has merged", because the second rule would have been **green** for #274: the PR below it (#271) *had* merged.

## New tests must be able to fail

A test that cannot fail proves nothing. The `new tests must fail on the old code` check (the `new-tests-fail-on-base` job in `test.yml`, pull requests only) runs the tests a PR adds against the code the PR started from and goes red for every one that passes there.

**What counts as a new test.** A test id (`path::Class::name[param]`) that the PR's head collects in a test file the PR adds, modifies or renames (a file under `tests/` named `test_*.py` or `*_test.py`) and that the commit the PR branched from does not collect. So these are new: a test added to an old file, a new parameter value of an old test, a test function you rename, and a test you move to another file by hand. These are not new: a test whose body you changed but whose id is the same, a test file you move with `git mv` (git's rename detection, 30% similarity, maps the old ids to the new path), and anything in `conftest.py` or a helper module.

**What the check runs against.** The PR's own tests, fixtures and `pyproject.toml`, with every other top-level path (`brain/`, `scripts/`, `app/`, `docs/`, ...) replaced by its state at the commit the PR branched from. A new test *bites* if it fails there, errors there (setup included), or cannot be collected there (it imports a module or an id the old code does not have). A test that passes or is skipped there does not bite. Before judging, the check runs one unchanged unit test file against the swapped tree; if that fails, the old code cannot run the new conftest and the check says so instead of reporting every test as biting.

**When a test cannot fail on the old code by design** (a refactor guard, a snapshot of what already exists, test-suite machinery, a rewrite of an existing test under a new id), mark it:

```python
@pytest.mark.no_base_failure(reason="guards what the refactor must not change")
def test_the_refactor_keeps_the_behaviour(): ...
```

The reason is mandatory (a mark without one stops the suite at collection). Mark the function, not the module, so tests added to that file later are still checked. The check counts the marked new tests and lists them, so the escape hatch is visible in the job log. A test that skips on Linux can never bite there; a Windows-only or macOS-only new test needs the mark with a reason that says so.

**Run it locally** (needs `pytest-xdist` for `--workers`, otherwise `--workers 0`; it works in its own temporary git worktrees and leaves your checkout alone, but it checks committed work, so commit first):

```bash
python scripts/new_tests_fail_on_base.py --base origin/main --workers 0
```

`--only <text>` limits a local run to changed test files whose path contains the text; `--mark-expr "<expr>"` adds a `-m` expression to every pytest call.

## Test growth: keep grids and scans small

Every parametrized id is a test the suite collects, runs and reports. A grid that grows with the repository, or crosses several axes, can add hundreds of ids for one idea. The `test growth guard` check (the `test-growth-guard` job in `test.yml`, pull requests only) lists what your PR adds. It collects the whole suite at the merge-base and at the head, counts functions and ids for every test file the PR changes and every other file whose ids changed (a conftest change can grow a file you didn't touch), and writes the result to the job's step summary. A test that was only renamed or moved is matched by its body and isn't counted as new. A file that fails to collect at the merge-base (say, because the PR removed a dependency it imports) is listed as not compared. If the PR changes no file under `tests/`, its growth is shown but never flagged: whoever changed the product didn't write the grid that grew.

**The check is red** when a new test raises one of the two blocking flags below without a justification, when a `large_grid` mark is wrong, or when the guard itself fails (it crashes, or it says it can't judge). A failure of its own is red on purpose: a pass would say the growth was checked when it wasn't. The job's log says which of the three it was. If it's the guard, re-run the job; if it fails again, file an issue. A branch that predates the guard gets a notice and passes; one with an old copy of it runs that old copy, so merge main before you argue with a flag.

**The two flags that block** (on new test functions only, meaning functions with at least one new id):

- **Scanner.** The parametrize values are built at collection time from the repository: the values argument is not a literal list or tuple (or a name bound to one), and it calls `glob`, `rglob`, `iterdir`, `os.listdir`, `os.scandir`, `os.walk`, or a `git ls-files` subprocess, directly or through names and functions defined in the same file, however deep. The same holds for the values the file's `pytest_generate_tests` hook parametrizes, and for the `params` of a fixture defined in the file: every test that takes that argument or fixture is a scanner. Each scanned file adds an id, so the count grows with the repository.
- **Cross-product.** Two or more parametrize axes, and more ids than the sum of the axis sizes. 2×2 gives 4 ids against 4 and isn't flagged; 2×3 gives 6 against 5 and is. An axis is one `parametrize` decorator (or a parametrized fixture), so a single decorator over a written-out table, such as `parametrize("kind,path", [...])`, is one axis however many names it sets.

**Reported, never blocking.** A single-axis grid whose new ids outnumber the PR's changed product lines (non-blank added or removed lines in `.py`, `.ts`, `.tsx` and `.rs` files outside tests). Likely duplicate tests, whose bodies match once names and literals are normalised, are listed too. Both are hints for the reviewer: a small grid on a small fix is often good testing, and a duplicate may be a deliberate copy.

**The usual fix is one test that checks every item and reports all failures together:**

```python
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"  # from a file in tests/unit/

def test_every_script_reads_files_as_utf8():
    failures = [str(p) for p in sorted(SCRIPTS.glob("*.py")) if "read_text()" in p.read_text(encoding="utf-8")]
    assert not failures, f"read_text() without encoding in: {failures}"
```

You keep the coverage, you see every failure at once instead of one per id, and the suite doesn't grow when someone adds a file.

**When a big grid is right** (each case really is a separate behaviour, and a failure in one must not hide the others), keep it and say why on the test function:

```python
@pytest.mark.large_grid(reason="each provider is a separate wire format; one failing must not hide the rest", ids=4)
@pytest.mark.parametrize("provider", PROVIDERS)
def test_provider_round_trips(provider): ...
```

The reason and `ids` are mandatory. `ids` is the number of ids the function is granted: its collected ids, as the guard's summary counts them (`4 of 4 ids`). If the grid later grows past it, its flags come back until someone raises the number, so a reviewer sees the growth. Mark the function, not a class, module or `pytest.param`; a `large_grid` mark with no reason, without a whole-number `ids` of at least 1, or on one of those, is a problem the guard reports on its own, and it fails the check just like an unjustified scanner or cross-product flag. A marked flag is listed as an exemption with its reason and count, so it stays visible.

**What the guard can't see.** It counts every id, so a grid built any of these ways is still counted and can still be flagged as a cross-product; only the "scanner" label is missed:

- a helper imported from another module;
- a hook or fixture defined in a conftest;
- a `pytest_generate_tests` method on a class;
- argnames that aren't written as a literal (`"a,b"`, or a list or tuple of strings);
- a name bound in a loop, a `with` or a nested block inside a helper or the hook;
- a fixture reached only through another fixture or `usefixtures`.

A renamed test whose body also changed a lot, or whose body is very short (under 20 tokens), isn't matched to its old name, so its ids count as new.

When the root `tests/conftest.py` fails to import at base, pytest stops before collecting anything (exit 4), so the guard can't judge that pull request. Fix the base conftest on `main` first, or have a reviewer judge the growth by hand.

**Run it locally** (it works in its own temporary git worktrees, so commit first):

```bash
uv run python scripts/guard_test_growth.py --base origin/main --head HEAD --enforce
```

Without `--enforce` it prints the same report, but flags and marker problems don't change its exit status.

## One value, one place: the shared-settings guard

A user tunable (`tunables.register`, read through `tunables.get_tunable`) and a developer constant (`brain/dev_constants.py`) are meant to live in one place, so changing the setting changes it everywhere. `tests/unit/test_shared_settings_guard.py` fails when code in `brain/` writes to a setting from outside its owner (an attribute store, `setattr`, a rebinding of an imported name, or `set_values` outside the sanctioned writers), defines a constant with the same name, repeats its value (a number or a string distinctive enough to be recognised, a list of the same strings, or a value bound to a name that carries the setting's words), passes a literal as the default of `get_tunable`, keeps a `get_tunable` result somewhere that outlives the call (module or class level, a default argument, an attribute, a cache), or makes a second name for a developer constant (a module-level alias, or a default argument that is a developer constant). In the app's TypeScript and Rust it only looks for a number or a string that mirrors a setting, and for model names. The model-choice rules of the old model guard are one case of it. Read a setting where you use it (`tunables.get_tunable(key, _DEFAULT)` or `dev_constants.NAME` inside the function), and do not copy it.

The guard cannot see purpose, only names and values, so it will sometimes flag a different thing that happens to share them; it also cannot see a round value under an unrelated name, a computed copy, or a value converted to another unit. Its limits are listed in the docstring of `tests/shared_settings.py`. The violations that existed when the guard started are the `ALLOW` list in the test file: each entry has a reason, the list is meant to shrink, and `ALLOW_SIZE` pins its length. When you remove a copy, delete its entry and lower `ALLOW_SIZE`; the test tells you both. A new finding is not fixed by adding an entry: remove the copy. The one case where it may grow is a finding that is a different thing with an equal value: say why in the entry's reason and raise `ALLOW_SIZE` in the same diff, so the reviewer sees the second edit. The model rules (the model literals, `--model` values, constructor bypass, model keys, model names in the app, and a copy of a model accessor's result) are never put in `ALLOW`.

## The suite runs in parallel, in random order, with a time budget

CI runs `uv run pytest -n auto --dist loadgroup -p no:tdd-guard` on all three operating systems (one worker per CPU; `--dist loadgroup` keeps the tests of one `xdist_group` on one worker). On Windows the suite is split across runners (#746): each `python windows-latest (i/N)` job adds `--shard=i/N` (`tests/shard.py`: every test in exactly one shard, each `xdist_group` whole, the split independent of the random order), and the one `python windows-latest` check passes only when every shard did. To reproduce a red shard, run its printed seed with the same `--shard=i/N`. The split is balanced by `tests/shard_durations.json`; when shards drift apart, refresh it from a green run's Windows reports: `gh run download <run> -p 'pytest-junit-windows-latest-*'` then `uv run python scripts/refresh_shard_durations.py pytest-junit-windows-latest-*/pytest-junit.xml`. A test that shares a real resource with others (the Hugging Face cache, the systemd user manager, a network install, a fixed port, a fixed file name) must carry `@pytest.mark.xdist_group("<name>")`; `tests/unit/test_xdist_groups.py` checks the known ones. To run one test on one operating system in CI, serially: `gh workflow run test.yml --ref <branch> -f tests="tests/x.py::test_y" -f os=windows-latest` (`workers` defaults to `1`; `2`, `4` and `auto` run it in parallel; `seed` reruns a given random order).

The order is random (`pytest-randomly`): the seed is printed in the header and again at the end of the run (`pytest-randomly seed: N`). A test that only passes in file order has an order dependence; fix the test, do not pin the order. To reproduce a red order, run serially with `--randomly-seed=N` (a parallel run with the same seed can still distribute tests differently); `-p no:randomly` switches the shuffling off while you debug. The judge release-RSS workflow (real model, three OSes) takes the same `tests` and `seed` inputs when run by hand.

**The slow-test budget.** In the CI python job on **ubuntu** (`KINDLED_SLOW_BUDGET=1`; set it locally to try; macOS and Windows log the CPU time but do not enforce) a test whose call phase uses more than 2 s of CPU time (all threads of its process; not wall-clock time, which on the contended parallel runners would fail innocent tests at random) fails unless it carries `@pytest.mark.slow(reason="...")` on the test function, with a reason a reviewer can weigh. Setup and teardown are not budgeted (do the heavy work in a fixture), and tests marked `requires_network`, `requires_models`, `requires_claude_cli` or `live` are exempt. The number of slow marks is pinned in `tests/unit/test_slow_test_budget.py` and can only go down: when you make a slow test fast and remove its mark, lower the pin to the count that test's failure message shows; a new slow test needs the pin raised there, which shows in the diff. Waiting (sleeps, subprocess waits) is not CPU time and is not gated; the weekly run (`timing.yml`) uploads a wall-clock timing report per operating system, and every CI run uploads `slow-budget-cpu-<os>` (on Windows one per shard, `slow-budget-cpu-windows-latest-<i>-of-<N>`; the CPU time of every test over 0.5 s) to re-calibrate the marks from all three systems.

## Tests must not start a real `claude` in CI

The product starts the claude CLI by its bare name. CI has no `claude`, so a test that reaches that spawn unpatched can only fail the spawn, and a test that tolerates the failure passes without testing what it claims (on a machine that has `claude`, it would spend tokens). When `GITHUB_ACTIONS` is set (or `KINDLED_GUARD_CLAUDE=1` locally, to try it), `tests/claude_spawn_guard.py` fails any test without the `requires_claude_cli` marker that starts a `claude` by bare name through `subprocess` (so `run`, `Popen`, `check_output` and asyncio subprocesses), even if the test catches the error. The message says where the spawn came from. Ways out: patch the spawn (a patched `subprocess.Popen` or provider helper is never seen by the guard); put a fake `claude` script under `tmp_path` and spawn it by explicit path, or put its directory first on the `PATH` you pass; or mark the test `@pytest.mark.requires_claude_cli`. Spawns by explicit path are never blocked. Not seen: spawns made by a child process of the test, by module- or session-scoped fixtures, or by a thread that was already running when the test began, and `shell=True`, `os.system` or `os.posix_spawn` spawns.

A plain `pytest` leaves out tests marked `live` or `requires_claude_cli`, because on a machine with `claude` they spend subscription usage. To run them on purpose, pass your own `-m`, which replaces the default: `uv run pytest -m requires_claude_cli <path>`.

## The front page is pinned

`README.md` and the images in `docs/readme/` are pinned by sha256 in `docs/readme/PIN.sha256`, so a stale branch, a merge conflict resolved the wrong way, or an edit in passing can't quietly change or revert the GitHub front page. `tests/unit/scripts/test_check_readme_pin.py` fails on any difference (so CI, the release preflight and the release `validate` job do too), and `hooks/pre-push` checks the commit you push. When you mean to change the front page, make the change and run `python scripts/check_readme_pin.py --update` in the same commit; the pin's diff shows the reviewer it was deliberate. When the check is red and you didn't mean to touch the page, restore it: `git checkout origin/main -- README.md docs/readme/`.

## What Discord is for

Discord is still useful, just not as the source of truth:

- "Hey, about to force-push to my branch, don't pull for 5 min"
- "Can you look at PR #14 when you get a sec"
- "I'm gonna pick up issue #22 today, cool?"
- Real-time debugging back-and-forth
- Anything conversational that doesn't need to be archived

If it's a decision that affects the code or the plan, it belongs in an issue or PR comment, not just Discord — otherwise it's lost in scrollback in a week.

## Things not to do

- **Don't commit to main directly.** If you catch yourself typing `git checkout main` and then editing a file, stop and make a branch.
- **Don't force-push to a branch the other person has pulled** without warning them first (Discord is fine for this). Force-pushing rewrites history and will confuse their local copy.
- **Don't keep a branch open for weeks.** The longer it lives, the worse the merge. Better to split work into smaller PRs.
- **Don't merge a PR into another PR's branch.** Merge bottom-up into main and let GitHub retarget the next PR (see "Stacked pull requests"). The `stack-guard` check is red until a PR targets main.
- **Don't add a `WIP.md` or `CLAIMS.md` file to the repo to track who's on what.** It just moves the merge-conflict problem into the repo itself. Draft PRs already do this job.
- **Don't edit `brain/main_number.txt`, and add lines to the update list in `brain/folder_updates.py` only with `None` as the number** (#594): a job on main writes both. To run an old update again, add a new line. The `marker-scan` check goes red otherwise.

## Quick reference

| I want to... | Do this |
|---|---|
| Start new work | Assign yourself an issue → branch → initial commit → push → open draft PR |
| Check what the other person is doing | Pull requests tab (filter: Open), Issues tab (filter: Assignee) |
| Mark work as ready | Click "Ready for review" on the draft PR |
| Catch up to main | `git checkout main && git pull && git checkout your-branch && git merge main` |
| Claim an issue | Assign yourself in the right sidebar of the issue |
| Close an issue with a PR | One `Closes #N` line per issue, in the PR description (squash-merge ignores commit-message keywords) |
| Merge a stack of PRs | Bottom-up, one at a time, each into main; GitHub retargets the next one (the `stack-guard` check flags a PR that isn't targeting main) |
| Re-run one test on one OS (e.g. a Windows-only failure) | `gh workflow run test.yml --ref <branch> -f tests="tests/x.py::test_y" -f os=windows-latest` (`os`: `all` by default; `tests`: space-separated paths or node ids, no options; runs only the Python test job) |
