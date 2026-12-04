# Test-growth guard gaps (#856) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Close the test-growth guard's four gaps (a sizeless `large_grid`, shallow scanner detection, changed-files-only collection, renames counted as new) while it stays report-only.

**Architecture:** Pure logic goes in `scripts/guard_test_growth_rules.py`. `scripts/guard_test_growth_plugin.py` records the new `ids` grant per row. `scripts/guard_test_growth.py` collects the whole suite at base and head, finds the base files that failed to collect, pairs renamed functions, and tells the rules whether the PR touched `tests/`.

**Tech Stack:** Python 3.12, standard library (`ast`, `difflib`), pytest.

**Spec:** `docs/source-spec/2026-12-02-856-test-growth-guard-gaps-design.md`

## Global Constraints

- Keep the three-file split. New logic that needs no I/O goes in `guard_test_growth_rules.py`.
- Use only the standard library and pytest, on Python 3.12.
- Read every text file with `encoding="utf-8"`.
- `scripts/new_tests_fail_on_base.py` is imported (`ntf`), never edited.
- `tests/no_base_failure.py` is shared with the new-tests check. Leave it as it is, and put the `ids` check in the plugin.
- No `--enforce` in `test.yml`, and both `continue-on-error` settings stay.
- The rename and duplicate threshold is ratio ≥ 0.9 and ≥ 20 tokens.
- New tests must fail on the base code (#540). Each test's call phase stays under 2 s CPU, and fixture setup isn't counted.
- Gate before every commit:
  - `uv run pytest` with 0 `^FAILED`;
  - `uv run ruff check .`;
  - `uv run python scripts/lint_windows_pitfalls.py`.
- Run red tests in this worktree with `-o tdd_guard_project_root="<main checkout path>"` (tdd-guard reads the main checkout's results file).
- Commit messages are in the imperative and end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

## Builder's calls this plan makes (beyond the spec)

- An exemption needs both a reason and a valid `ids`. A mark without a valid `ids` exempts nothing and is a marker problem, matching how a missing reason works today.
- **A "not compared" file:**
  - it's left out of the counts table and listed only in its own section, because a 0 → N row would mislead;
  - an `ERROR` line naming a `conftest.py` makes every file under that conftest's folder "not compared".
- When no file under `tests/` changed, the note line takes the place of "Nothing was flagged.".
- During pairing, a base file that doesn't parse is skipped. It can't happen without a base collection error, which already makes the file "not compared".

## Review Focus

1. **A renamed method inside a class** (`tests/a.py::TestX::test_old` → `::TestX::test_new`) pairs and rewrites with its class kept. Task 3 test `test_remap_functions_keeps_the_class_and_the_param_suffix`.
2. **Whole-suite collection when `addopts` deselects tests** ("2/3 tests collected") collects without "can't judge". Task 5, the `conftest_only` repo's pyproject.
3. **A conftest that fails to import at base** marks its folder's files as not compared, instead of making them all new. Task 4 test `test_is_not_compared_covers_a_conftest_folder`.
4. **A three-way near-tie** (one vanished function, two fresh ones with equal ratio) stays unpaired. Task 3 test `test_pair_renames_leaves_a_tie_unpaired`.
5. **A `pytest_generate_tests` hook that parametrizes a literal list** marks nothing. Task 2 test `test_generate_tests_hook_with_literal_values_marks_nothing`.

---

### Task 1: `large_grid(reason=..., ids=N)`

**Files:**
- Modify: `scripts/guard_test_growth_plugin.py` (`_row`)
- Modify: `scripts/guard_test_growth_rules.py` (`build_report`, `_TRIM`)
- Modify: `pyproject.toml:131` (marker description)
- Test: `tests/unit/scripts/test_guard_test_growth_plugin.py`, `tests/unit/scripts/test_guard_test_growth_rules.py`, `tests/unit/scripts/test_ci_test_growth_guard_746.py`

**Interfaces:**
- Produces:
  - Each plugin row gains `"large_grid_ids": list[int]`, holding the valid `ids` of the function's `large_grid` marks.
  - `build_report` reads `row.get("large_grid_ids", [])`.

- [ ] **Step 1: Write the failing plugin tests.** In `SAMPLE`:
  - change `test_justified` to `@pytest.mark.large_grid(reason="r", ids=2)`;
  - add `test_reason_only` (`reason="r"`), `test_bool_ids` (`ids=True`), `test_zero_ids` (`ids=0`) and `test_text_ids` (`ids="2"`), each with `@parametrize("x", [1])`.

  Then add these tests:

```python
def test_large_grid_ids_are_recorded(rows):
    assert _row(rows, "test_justified")["large_grid_ids"] == [2]

@pytest.mark.parametrize("name", ["test_reason_only", "test_bool_ids", "test_zero_ids", "test_text_ids"])
def test_large_grid_without_a_valid_ids_is_a_problem(rows, name):
    row = _row(rows, name)
    assert row["large_grid_ids"] == []
    assert any("needs ids=N, the number of ids it is granted for" in p for p in row["problems"])
```

  `_row(rows, name)` is whatever lookup the file already uses, or a one-line helper. The problem text is
  `f"{item.nodeid}: @pytest.mark.large_grid needs ids=N, the number of ids it is granted for"`.

- [ ] **Step 2: Write the failing rules tests.** Give `_grid_rows` an `ids=None` keyword that sets each row's `"large_grid_ids"` (`[ids]` or `[]`). Then add these tests:

```python
def test_build_report_exempts_a_grid_within_its_grant_and_shows_the_count():
    report = _report(_grid_rows(large_grid=["matrix"], ids=12))
    assert report.flags == []
    assert report.exempt[0][0].detail.endswith("; 6 of 12 ids")

def test_build_report_flags_a_grid_over_its_grant():
    report = _report(_grid_rows(large_grid=["matrix"], ids=4))
    assert report.exempt == []
    assert report.flags[0].detail.endswith("; large_grid grants 4 ids, it has 6")

def test_build_report_does_not_exempt_a_reason_without_ids():
    assert [f.rule for f in _report(_grid_rows(large_grid=["matrix"])).flags] == ["cross-product"]
```

  Update the existing `large_grid` rules tests (`test_build_report_moves_a_large_grid_function_to_exempt_with_its_reason`, `test_exit_status_is_zero_with_enforce_when_the_only_scanner_flag_is_exempted`) so that they pass `ids`.

- [ ] **Step 3: Update `test_the_large_grid_marker_is_registered_with_a_mandatory_reason`** to look for entries starting with `large_grid(reason, ids)` and to assert that `"ids"` and `"mandatory"` appear in the entry.

- [ ] **Step 4: Run them and see them fail.**

  Run: `uv run pytest tests/unit/scripts/test_guard_test_growth_plugin.py tests/unit/scripts/test_guard_test_growth_rules.py tests/unit/scripts/test_ci_test_growth_guard_746.py -q -o tdd_guard_project_root="…"`

  Expected: the new tests FAIL.

- [ ] **Step 5: Implement.**
  - **Plugin:** a mark's `ids` is valid when it is `isinstance(v, int) and not isinstance(v, bool) and v >= 1`. Record the valid values, and append the problem for each function mark without one.
  - **`build_report`:** take the first function row with both a reason and an `ids` as N. M is the function's head id count, `len(rows)`.
    - With no N, today's flag path applies.
    - If M ≤ N, the flag goes to `exempt` with `; {M} of {N} ids` appended to its detail.
    - Otherwise it stays a flag with `; large_grid grants {N} ids, it has {M}` appended.
  - **`_TRIM`:** `"trim it, or add @pytest.mark.large_grid(reason=..., ids=N)"`.
  - **`pyproject.toml`:** the marker description becomes `"large_grid(reason, ids): a parametrized or scanning test kept on purpose; exempts it from the test-growth guard's flags while it has at most ids collected ids (#746, #856, CONTRIBUTING.md). Both reason and ids are mandatory and the mark goes on the test function."`

- [ ] **Step 6: Run the three files.** Expected: PASS.

- [ ] **Step 7: Run the gate and commit:** `size the large_grid grant with ids=N (#856)`.

### Task 2: scanner detection to any depth, `pytest_generate_tests` and fixture params

**Files:**
- Modify: `scripts/guard_test_growth_rules.py` (`_resolved`, `scanner_tests`, and new helpers)
- Test: `tests/unit/scripts/test_guard_test_growth_rules.py`

**Interfaces:**
- Produces: `scanner_tests(source: str) -> set[str]` keeps its signature. It now also returns tests marked through the hook and through fixtures.
- `_resolved(values, assigns, funcs) -> list[tuple[ast.AST, dict[str, ast.expr]]]` returns each node with the assigns to scan it under. Its one caller passes each pair to `_is_scan(node, node_assigns, os_names)`.

- [ ] **Step 1: Write the failing tests.** Each builds a source string and asserts on `rules.scanner_tests(src)`.
  - `test_scanner_tests_follows_helpers_three_levels_deep`: `a()` calls `b()`, `b()` calls `c()`, `c()` returns `Path(".").glob("*.py")`, and `@parametrize("p", a())`. The result is `{"test_x"}`.
  - `test_scanner_tests_follows_a_name_bound_inside_a_helper`: `def files(): found = sorted(Path(".").rglob("*.json")); return found`. The result is `{"test_x"}`.
  - `test_scanner_tests_ends_on_a_helper_cycle`: `a()` calls `b()` and `b()` calls `a()`, with no scan. The result is `set()`, and the call returns.
  - `test_generate_tests_hook_marks_the_tests_taking_its_argnames`:
    - the hook has `files = sorted(ROOT.rglob("*.json"))` and `metafunc.parametrize("path", files)`;
    - `test_a(path)` and `test_b(other)` are defined;
    - the result is `{"test_a"}`.
  - `test_generate_tests_hook_reads_list_and_comma_argnames`: argnames given as `"path,kind"`, and then as `["path", "kind"]`. A test taking `kind` is marked.
  - `test_generate_tests_hook_with_non_literal_argnames_marks_nothing`: `metafunc.parametrize(NAMES, files)`. The result is `set()`.
  - `test_generate_tests_hook_with_literal_values_marks_nothing`: `metafunc.parametrize("path", [1, 2])`. The result is `set()`.
  - `test_a_scanning_fixture_param_marks_the_tests_taking_it`: `@pytest.fixture(params=sorted(Path(".").glob("*")))` on `def item(request)`. `test_a(item)` is marked, and `test_b()` isn't.
  - `test_a_class_method_taking_a_scanning_fixture_is_named_with_its_class`: the result is `{"TestX::test_a"}`.

- [ ] **Step 2: Run them and see them fail.**

- [ ] **Step 3: Implement.**
  - **`_resolved`:** a worklist with a visited set, keyed on `id()` of the expression or function node.
    - A `Name` found in the current assigns pushes its value's roots, under the same assigns.
    - A bare-name `Call` to a function in `funcs` pushes that function, under the assigns `{**assigns, **_scope(func.body)[0]}`.
  - **`scanner_tests`:** collect a set `scanning_args: set[str]` from two sources.
    - **The hook:** every `*.parametrize(argnames, argvalues)` call inside a module-level `pytest_generate_tests`. The argvalues are taken from `args[1]` or the `argvalues=` keyword. Its values are resolved under `{**module_assigns, **hook_locals}`. Literal argnames only: a `str` split on commas, or a list or tuple of `str` constants.
    - **The fixtures:** every module- or class-level function decorated with a `Call` whose func ends in `fixture` and that has a `params=` keyword. Its values are resolved the same way, and the fixture's own name is added.
    - **Marking:** a function named `test*`, at module level or in a class, whose `args.args` names include any of `scanning_args` is added. Name it `Class::name` inside a class.

- [ ] **Step 4: Run the rules file.** Expected: all PASS, the old one-level tests included.

- [ ] **Step 5: Run the gate and commit:** `follow same-file helpers, the generate-tests hook and fixture params when finding scanners (#856)`.

### Task 3: pairing renamed functions by body

**Files:**
- Modify: `scripts/guard_test_growth_rules.py` (new functions)
- Test: `tests/unit/scripts/test_guard_test_growth_rules.py`

**Interfaces:**
- Produces:
  - `pair_renames(vanished: dict[str, list[str]], fresh: dict[str, list[str]], *, threshold: float = 0.9, min_tokens: int = 20) -> list[tuple[str, str, float]]`. Keys are `path::qualname`. It returns `(vanished, fresh, ratio)`, sorted by vanished key.
  - `remap_functions(base_ids: set[str], pairs: list[tuple[str, str, float]]) -> set[str]`.

- [ ] **Step 1: Write the failing tests.** Use a 25-token body list `T`, and `T2` = `T` with one token changed.
  - `test_pair_renames_pairs_an_exact_rename`: `{"a.py::test_old": T}` and `{"a.py::test_new": T}` give `[("a.py::test_old", "a.py::test_new", 1.0)]`.
  - `test_pair_renames_pairs_a_move_across_files`: `a.py::test_x` pairs with `b.py::test_x`.
  - `test_pair_renames_leaves_a_tie_unpaired`: one vanished function `T`, and fresh `f1: T2`, `f2: T2` with an equal ratio. The result is `[]`.
  - `test_pair_renames_needs_a_mutual_best_match`: vanished `v1: T`, `v2: T2` and fresh `f: T`. Only `(v1, f)` pairs.
  - `test_pair_renames_skips_a_short_body`: bodies of 10 tokens give `[]`.
  - `test_pair_renames_skips_a_ratio_under_the_threshold`.
  - `test_remap_functions_keeps_the_class_and_the_param_suffix`: with the pair `("a.py::TestX::test_old", "b.py::TestX::test_new", 1.0)`, `{"a.py::TestX::test_old[1-2]", "a.py::test_keep"}` gives `{"b.py::TestX::test_new[1-2]", "a.py::test_keep"}`.
  - `test_a_renamed_grid_that_grew_has_only_its_extra_ids_new`:
    - base ids `a.py::test_old[1]`, `[2]`; head ids `a.py::test_new[1]`, `[2]`, `[3]`;
    - after `remap_functions`, `head - base == {"a.py::test_new[3]"}`.

- [ ] **Step 2: Run them and see them fail.**

- [ ] **Step 3: Implement.**
  - Compute every qualifying ratio once, with `SequenceMatcher(None, fresh_tokens, vanished_tokens, autojunk=False)` (fresh first, as `likely_duplicates` does), using the two quick-ratio prunes.
  - **Pairing:** a vanished `v` and a fresh `f` pair when `f` is `v`'s unique highest ratio and `v` is `f`'s unique highest ratio.
  - **Remapping:** `remap_functions` rewrites `function_of(id) == v` to `f + id[len(v):]`.

- [ ] **Step 4: Run the rules file.** Expected: PASS.

- [ ] **Step 5: Run the gate and commit:** `pair renamed test functions by body (#856)`.

### Task 4: report fields for renames, base errors and PRs that change no file under `tests/`

**Files:**
- Modify: `scripts/guard_test_growth_rules.py` (`Report`, `build_report`, `render_summary`, new `is_not_compared`)
- Test: `tests/unit/scripts/test_guard_test_growth_rules.py`

**Interfaces:**
- Produces:
  - `Report` gains `renames: list[tuple[str, str, float]] = field(default_factory=list)`, `not_compared: list[str] = field(default_factory=list)` and `judged: bool = True`.
  - `build_report(..., renames=(), not_compared=(), judged=True)` takes keyword arguments with those defaults, so today's callers keep working.
  - `is_not_compared(path: str, not_compared: Iterable[str]) -> bool` is true when the path equals an entry, or when an entry is `<dir>/conftest.py` and the path starts with `<dir>/`. A root `conftest.py` covers every path.
  - `NOT_JUDGED_NOTE = "No file under tests/ changed, so this growth is reported and not flagged."`

- [ ] **Step 1: Write the failing tests.**
  - `test_is_not_compared_matches_the_file_itself`.
  - `test_is_not_compared_covers_a_conftest_folder`: `tests/unit/conftest.py` covers `tests/unit/x/test_a.py`, and it doesn't cover `tests/other/test_b.py`.
  - `test_build_report_raises_nothing_when_not_judged`:
    - `_grid_rows()` with a scanner and a marker problem row, passed `judged=False`;
    - `flags`, `exempt` and `problems` are all empty;
    - `exit_status(report, enforce=True) == 0`.
  - `test_render_summary_prints_the_note_instead_of_nothing_flagged`: the note is in the output, and `"Nothing was flagged."` isn't.
  - `test_render_summary_lists_renames_and_not_compared_files`:
    - the output has the headings `### Renamed or moved (matched by body)` and `### Not compared (failed to collect at base)`;
    - it has the lines ``- `a.py::test_old` → `a.py::test_new` (ratio 0.97)`` and ``- `tests/test_dep.py` ``.
  - `test_render_summary_with_only_renames_still_says_nothing_was_flagged`.

- [ ] **Step 2: Run them and see them fail.**

- [ ] **Step 3: Implement.** When `judged` is false, `build_report` returns the counts, the duplicates, the renames and the not-compared list, with no flags, no exemptions and no problems.
  - In `render_summary`, the renames and not-compared sections come after the table and before the flag sections.
  - The note replaces "Nothing was flagged." when not judged.
  - "Nothing was flagged." still prints only when there are no flags, exemptions, problems or duplicates.

- [ ] **Step 4: Run the rules file.** Expected: PASS.

- [ ] **Step 5: Run the gate and commit:** `report renames, base-error files and PRs that change no file under tests/ (#856)`.

### Task 5: whole-suite collection in the CLI

**Files:**
- Modify: `scripts/guard_test_growth.py` (`_collect_head`, new `_collect_base`, `_judge`, `run`, module docstring)
- Test: `tests/unit/scripts/test_guard_test_growth.py`

**Interfaces:**
- Consumes: `rules.pair_renames`, `rules.remap_functions`, `rules.is_not_compared`, and the `build_report` keywords from Tasks 3 and 4.
- Produces:
  - `_collect_head(tree, plugin_dir, rows_file) -> tuple[list[str], list[dict]]`: no file arguments, and today's strict checks.
  - `_collect_base(tree: Path) -> tuple[list[str], list[str]]`: the ids, and the paths named by `ERROR <path>` lines.
  - `_judge(repo, base, head, files, renamed, deleted, scratch, *, judged: bool) -> rules.Report`.

- [ ] **Step 1: Write the failing CLI scenarios.** Add each to the `runs` fixture, and give each its own test.
  - **`conftest_only`:**
    - **Base:** `tests/test_grid.py` with `@pytest.mark.parametrize("left", [1, 2])` on `def test_grid(left, cfg)`, and a `tests/conftest.py` fixture `cfg` with no params.
    - **pyproject:** add `addopts = "-m 'not live'"`, a `markers = ["live: x"]` entry, and a `@pytest.mark.live` test in `tests/test_live.py`, which covers Review Focus 2.
    - **Head:** change only the conftest, to `@pytest.fixture(params=[1, 2, 3])`.
    - **Test `test_a_conftest_only_change_is_counted_and_flagged`:**
      - the code is 0;
      - `"| tests/test_grid.py | 1 → 1 | 2 → 6 | +6 | −2 |"` is in the output;
      - `"tests/test_grid.py::test_grid` [cross-product]"` is in the output.
  - **`renamed_grid`:**
    - **Base:** a 2x3 grid `test_sums_by_row` whose body has six statements, so it has at least 20 tokens.
    - **Head:** renames it to `test_row_sums` and changes nothing else.
    - **Test `test_a_renamed_grid_is_paired_and_not_flagged`, run with `--enforce`:** the code is 0, and the output has `### Renamed or moved (matched by body)`, both names and `Nothing was flagged.`.
  - **`base_error`:**
    - **Base:** `tests/test_dep.py` has `from brain.extra import ITEMS` and a 2x3 grid. It fails at base, because `brain/extra.py` is missing there.
    - **Head:** adds `brain/extra.py` and a trivial `tests/test_other.py`.
    - **Test, run with `--enforce`:** the code is 0, the output has `### Not compared (failed to collect at base)` and `` `tests/test_dep.py` ``, and it has no `[cross-product]`.
  - **`base_error_no_file`:**
    - **Base:** has `tests/conftest.py` with `def pytest_sessionfinish(session): session.exitstatus = 2`.
    - **Head:** empties that conftest and adds a test.
    - **Test:** the code is 1, and `can't judge` is in the output.
    - **If pytest ignores that `exitstatus`:** use any base conftest that makes collection exit 1 or 2 without printing an `ERROR <path>` line. Check the exit status by hand before relying on it.
  - **`product_only_grid`:**
    - **Base:** `brain/x.py` has `ITEMS = [1]`. `tests/test_items.py` stacks `@parametrize("item", ITEMS)` over `@parametrize("mode", [1, 2])`.
    - **Head:** changes only `ITEMS = [1, 2, 3]`.
    - **Test, run with `--enforce`:** the code is 0, the output has the note and the `test_items.py` row, and it has no `[cross-product]`.
  - **Change the two `product_only` tests:**
    - `test_the_one_line_outcomes_print_no_trailing_blank_line` asserts that `runs["product_only"].out` ends with `rules.NOT_JUDGED_NOTE + "\n"`, not `"\n\n"`;
    - rename `test_no_test_changes_and_cant_judge_reach_the_step_summary` to `test_the_product_only_note_and_cant_judge_reach_the_step_summary`, and have it check for the note in the summary.

- [ ] **Step 2: Run the file and see the new tests fail.**

- [ ] **Step 3: Implement.**
  - **`run`:**
    - remove the "no test changes" early return;
    - set `judged = any(p.startswith("tests/") for _, old, new in entries for p in (old, new))`;
    - keep printing the `base … head … changed test files: N` line.
  - **`_collect_base`:**
    - Call `ntf._pytest(sys.executable, tree, {}, ["--collect-only", "-q", "--continue-on-collection-errors"])`.
    - Allowed exits are 0, 5, 1 and 2; any other exit raises `CannotJudgeError`.
    - Error paths come from lines matching `^ERROR (\S+)`. The path is cut at `::`, and a trailing ` -` is dropped.
    - An exit of 1 or 2 with no error path raises `CannotJudgeError`, saying it exited without naming a file.
    - On exit 0, the printed count must equal the ids read. Raise with the text `pytest reported {printed} tests, {n} ids were read from its output`, which `test_a_base_collection_whose_ids_disagree_with_pytest_cannot_be_judged` asserts.
  - **`_judge`:**
    1. Map the error paths through `{old: new}` for renamed files to get `not_compared`.
    2. Set `base_set = ntf.remap_base_ids(base_ids, renamed)`.
    3. Build the vanished and fresh function bodies, leaving out not-compared paths:
       - vanished bodies come from the base tree at `renamed.get(path, path)`, and a file that doesn't parse is skipped;
       - fresh bodies come through `_bodies` on the head tree.
    4. Get `pairs = rules.pair_renames(...)`.
    5. Set `new_ids = {i for i in head_set - rules.remap_functions(base_set, pairs) if not rules.is_not_compared(path_of(i), not_compared)}`.
    6. For the counts, use the files in `files`, the files in `deleted`, and the path of every id in `base_set ^ head_set`, minus the not-compared ones, sorted. Count them with `base_set`, not the function-remapped set.
    7. Run the scanner check on `files` plus every head file holding a new id.
    8. Run duplicates on `files`, as today.
  - **Module docstring:** update it to say the guard collects the whole suite, and that it reports renames, not-compared files and PRs that change no file under `tests/`.

- [ ] **Step 4: Run the CLI file, then all four guard test files.** Expected: PASS.

- [ ] **Step 5: Do a real-repo smoke run:** `uv run python scripts/guard_test_growth.py --base origin/main --head HEAD`. Expected: it exits 0 and prints a table, with no "can't judge". Note how long it took in the PR.

- [ ] **Step 6: Run the gate and commit:** `collect the whole suite at base and head in the test-growth guard (#856)`.

### Task 6: `CONTRIBUTING.md`, "Test growth"

**Files:**
- Modify: `CONTRIBUTING.md` (the "Test growth: keep grids and scans small" section)

- [ ] **Step 1: Make the edits.**
  - The `large_grid` example becomes `@pytest.mark.large_grid(reason="…", ids=4)`.
  - Say what `ids` counts: the function's collected ids, as the summary prints them. Say that growing past it is flagged again.
  - Say that a mark without a valid `ids` is a marker problem.
  - Replace "collects the PR's changed test files" with "collects the whole suite at the merge-base and at the head".
  - Add one line: growth from a PR that changes no file under `tests/` is reported, never flagged.
  - Add a "What the guard can't see" list with the spec's gap 2 limits (six items) and gap 4 limits (a renamed body that changed a lot, or one under 20 tokens).
  - Keep the trial wording.

- [ ] **Step 2: Check the wording against the code.** Run `grep -n "large_grid" CONTRIBUTING.md pyproject.toml scripts/guard_test_growth_rules.py`. The `_TRIM` text, the marker description and the example must all use `ids=`.

- [ ] **Step 3: Run the gate and commit:** `document the large_grid grant and the guard's limits (#856)`.
