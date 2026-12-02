"""The test-growth guard CLI (#746), run end to end on small throw-away git repositories.

Every repository is built and every ``main`` call is made in a module fixture, so the tests only look at the stored
return codes and output. The main repository's head commit adds a scanner test, a 2x3 grid and two near-identical
tests. Smaller repositories cover a deleted, a renamed and an unparseable test file, a base collection that
disagrees with pytest's count, a product-only change, and an external diff driver beside a ``*_test.py`` sibling.
Since #856 they also cover a conftest-only change, a renamed grid, a base file or folder that fails to collect, a
file moved out of that folder, a rename beside a copy in it, a base error or crash that names no file, and a product
change that grows a grid; those scenarios share one table test. A few direct tests stub base collection's pytest output.
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import subprocess
import sys
import textwrap
from dataclasses import dataclass
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
_spec = importlib.util.spec_from_file_location("guard_test_growth", REPO / "scripts" / "guard_test_growth.py")
guard = importlib.util.module_from_spec(_spec)
sys.modules["guard_test_growth"] = guard
_spec.loader.exec_module(guard)

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="the guard uses git worktrees and POSIX paths")

_MINI_PYPROJECT = '[tool.pytest.ini_options]\ntestpaths = ["tests"]\n'

_NEW_TESTS = textwrap.dedent(
    """\
    from pathlib import Path

    import pytest


    @pytest.mark.parametrize("path", sorted(Path(__file__).parent.glob("*.py")))
    def test_every_file_in_the_folder_exists(path):
        assert path.exists()


    @pytest.mark.parametrize("left", [1, 2])
    @pytest.mark.parametrize("right", [1, 2, 3])
    def test_a_grid_of_sums(left, right):
        assert left + right > 0


    def test_alpha_totals_the_values():
        values = [1, 2, 3, 4, 5, 6]
        total = sum(values)
        doubled = [value * 2 for value in values]
        assert total == 21
        assert doubled[0] == 2
        assert len(doubled) == 6


    def test_beta_totals_the_values():
        numbers = [1, 2, 3, 4, 5, 6]
        total = sum(numbers)
        doubled = [number * 2 for number in numbers]
        assert total == 21
        assert doubled[0] == 2
        assert len(doubled) == 6
    """
)


_OLD_TESTS = "def test_one():\n    assert True\n\n\ndef test_two():\n    assert True\n"

_GRID_TESTS = textwrap.dedent(
    """\
    import pytest


    @pytest.mark.parametrize("left", [1, 2])
    @pytest.mark.parametrize("right", [1, 2, 3])
    def test_a_grid_of_sums(left, right):
        assert left + right > 0
    """
)

_POOL_BASE_TESTS = textwrap.dedent(
    """\
    def test_gamma_totals_the_values():
        items = [1, 2, 3, 4, 5, 6]
        total = sum(items)
        doubled = [item * 2 for item in items]
        assert total == 21
        assert doubled[0] == 2
        assert len(doubled) == 6
    """
)

_POOL_NEW_TESTS = textwrap.dedent(
    """\
    import pytest


    @pytest.mark.parametrize("n", [1, 2, 3])
    def test_three_values(n):
        assert n > 0


    def test_delta_totals_the_values():
        values = [1, 2, 3, 4, 5, 6]
        total = sum(values)
        doubled = [value * 2 for value in values]
        assert total == 21
        assert doubled[0] == 2
        assert len(doubled) == 6
    """
)

_GHOST_CONFTEST = textwrap.dedent(
    """\
    def pytest_collection_finish(session):
        session.config.pluginmanager.get_plugin("terminalreporter").write_line("tests/ghost.py::test_ghost")
    """
)


# A conftest-only change (#856): the fixture gains params, so the unchanged grid file's ids multiply. The pyproject
# deselects a live test, so pytest prints "N/M tests collected" on both sides.
_CFG_PYPROJECT = (
    '[tool.pytest.ini_options]\ntestpaths = ["tests"]\naddopts = "-m \'not live\'"\nmarkers = ["live: a live test"]\n'
)
_CFG_GRID = 'import pytest\n\n\n@pytest.mark.parametrize("left", [1, 2])\ndef test_grid(left, cfg):\n    assert cfg\n'
_CFG_LIVE = "import pytest\n\n\n@pytest.mark.live\ndef test_live():\n    assert True\n"
_CFG_BASE = "import pytest\n\n\n@pytest.fixture\ndef cfg():\n    return 1\n"
_CFG_HEAD = "import pytest\n\n\n@pytest.fixture(params=[1, 2, 3])\ndef cfg(request):\n    return request.param\n"


# A test file that imports a product module the base lacks: it fails to collect at base, through no fault of its own.
_DEP_TESTS = textwrap.dedent(
    """\
    import pytest

    from brain.extra import ITEMS


    @pytest.mark.parametrize("left", [1, 2])
    @pytest.mark.parametrize("right", ITEMS)
    def test_a_grid_of_items(left, right):
        assert left + right > 0
    """
)


# A 2x3 grid with a body long enough (20+ tokens) to be matched when only its name changes.
_ROW_SUMS = textwrap.dedent(
    """\
    import pytest


    @pytest.mark.parametrize("left", [1, 2])
    @pytest.mark.parametrize("right", [1, 2, 3])
    def {name}(left, right):
        row = [left, right]
        total = sum(row)
        doubled = [value * 2 for value in row]
        assert total == left + right
        assert doubled[0] == left * 2
        assert len(doubled) == 2
    """
)


# A cross-product grid whose second axis is a product list: growing the list grows the grid without a test change.
_ITEMS_TESTS = textwrap.dedent(
    """\
    import pytest

    from brain.x import ITEMS


    @pytest.mark.parametrize("item", ITEMS)
    @pytest.mark.parametrize("mode", [1, 2])
    def test_items(item, mode):
        assert item * mode > 0
    """
)


# A base conftest that turns a clean collection into exit 2 without an ERROR line naming any file.
_EXIT_TWO_CONFTEST = "def pytest_sessionfinish(session):\n    session.exitstatus = 2\n"
# A base conftest whose hook crashes: pytest reports an internal error (exit 3).
_CRASH_CONFTEST = "def pytest_collection_finish(session):\n    raise RuntimeError('boom')\n"


def _git(cwd: Path, *args: str) -> str:
    done = subprocess.run(
        ["git", "-c", "user.email=t@example.test", "-c", "user.name=t", *args],
        cwd=cwd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    return done.stdout.strip()


def _base_repo(root: Path, name: str, extra: dict[str, str]) -> tuple[Path, str]:
    repo = root / name
    (repo / "tests").mkdir(parents=True)
    (repo / "brain").mkdir()
    (repo / "pyproject.toml").write_text(_MINI_PYPROJECT, encoding="utf-8")
    (repo / "tests" / "__init__.py").write_text("", encoding="utf-8")
    marker_source = (REPO / "tests" / "no_base_failure.py").read_text(encoding="utf-8")
    (repo / "tests" / "no_base_failure.py").write_text(marker_source, encoding="utf-8")
    (repo / "brain" / "__init__.py").write_text("", encoding="utf-8")
    (repo / "brain" / "x.py").write_text("VALUE = 1\n", encoding="utf-8")
    for rel, text in extra.items():
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        (repo / rel).write_text(text, encoding="utf-8")
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "base")
    return repo, _git(repo, "rev-parse", "HEAD")


def _commit_head(repo: Path) -> str:
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "head")
    return _git(repo, "rev-parse", "HEAD")


@dataclass
class Outcome:
    code: int
    out: str
    summary: str = ""  # what the run wrote to $GITHUB_STEP_SUMMARY


def _invoke(patch: pytest.MonkeyPatch, repo: Path, base: str, head: str, *extra: str) -> Outcome:
    summary = repo.parent / f"{repo.name}{''.join(extra)}-summary.md"
    summary.write_text("", encoding="utf-8")
    patch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        code = guard.main(["--repo", str(repo), "--base", base, "--head", head, *extra])
    return Outcome(code, buffer.getvalue(), summary.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def runs(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Outcome]:
    root = tmp_path_factory.mktemp("guard")
    results: dict[str, Outcome] = {}
    with pytest.MonkeyPatch.context() as patch:
        repo, base = _base_repo(root, "growth", {})
        (repo / "tests" / "test_new.py").write_text(_NEW_TESTS, encoding="utf-8")
        (repo / "brain" / "x.py").write_text("VALUE = 2\n", encoding="utf-8")
        head = _commit_head(repo)
        results["growth"] = _invoke(patch, repo, base, head)
        results["growth_enforced"] = _invoke(patch, repo, base, head, "--enforce")

        repo, base = _base_repo(root, "deleted", {"tests/test_old.py": _OLD_TESTS})
        _git(repo, "rm", "-q", "tests/test_old.py")
        results["deleted"] = _invoke(patch, repo, base, _commit_head(repo))

        repo, base = _base_repo(root, "broken", {})
        (repo / "tests" / "test_broken.py").write_text("def test_x(:\n    pass\n", encoding="utf-8")
        results["broken"] = _invoke(patch, repo, base, _commit_head(repo))

        # The base conftest prints an id pytest never collected, so the base ids disagree with pytest's count.
        repo, base = _base_repo(root, "base_mismatch", {"tests/test_old.py": _OLD_TESTS, "tests/conftest.py": _GHOST_CONFTEST})
        (repo / "tests" / "conftest.py").write_text("", encoding="utf-8")
        (repo / "tests" / "test_old.py").write_text(_OLD_TESTS + "\n\ndef test_three():\n    assert True\n", encoding="utf-8")
        results["base_mismatch"] = _invoke(patch, repo, base, _commit_head(repo))

        # git quotes a non-ASCII path in a plain listing, so the base file would look missing and its tests new.
        repo, base = _base_repo(root, "non_ascii", {"tests/test_café.py": _OLD_TESTS})
        with open(repo / "tests" / "test_café.py", "a", encoding="utf-8") as handle:
            handle.write("\n\ndef test_three():\n    assert True\n")
        results["non_ascii"] = _invoke(patch, repo, base, _commit_head(repo))

        repo, base = _base_repo(root, "product_only", {})
        (repo / "brain" / "x.py").write_text("VALUE = 3\n", encoding="utf-8")
        results["product_only"] = _invoke(patch, repo, base, _commit_head(repo))

        repo, base = _base_repo(root, "renamed", {"tests/test_grid.py": _GRID_TESTS})
        _git(repo, "mv", "tests/test_grid.py", "tests/test_grid_moved.py")
        results["renamed"] = _invoke(patch, repo, base, _commit_head(repo), "--enforce")

        # An external diff driver that prints nothing would hide the 4 product lines that cover the 3-id grid.
        repo, base = _base_repo(root, "pool", {"tests/totals_test.py": _POOL_BASE_TESTS})
        _git(repo, "config", "diff.external", "true")
        (repo / "brain" / "x.py").write_text("A = 1\nB = 2\nC = 3\n", encoding="utf-8")
        (repo / "tests" / "test_more.py").write_text(_POOL_NEW_TESTS, encoding="utf-8")
        results["pool"] = _invoke(patch, repo, base, _commit_head(repo))

        repo, base = _base_repo(
            root,
            "conftest_only",
            {
                "pyproject.toml": _CFG_PYPROJECT,
                "tests/test_grid.py": _CFG_GRID,
                "tests/test_live.py": _CFG_LIVE,
                "tests/conftest.py": _CFG_BASE,
            },
        )
        (repo / "tests" / "conftest.py").write_text(_CFG_HEAD, encoding="utf-8")
        results["conftest_only"] = _invoke(patch, repo, base, _commit_head(repo))

        repo, base = _base_repo(root, "base_error", {"tests/test_dep.py": _DEP_TESTS})
        (repo / "brain" / "extra.py").write_text("ITEMS = [1, 2, 3]\n", encoding="utf-8")
        (repo / "tests" / "test_other.py").write_text("def test_other():\n    assert True\n", encoding="utf-8")
        results["base_error"] = _invoke(patch, repo, base, _commit_head(repo), "--enforce")

        repo, base = _base_repo(root, "base_error_no_file", {"tests/test_old.py": _OLD_TESTS, "tests/conftest.py": _EXIT_TWO_CONFTEST})
        (repo / "tests" / "conftest.py").write_text("", encoding="utf-8")
        (repo / "tests" / "test_other.py").write_text("def test_other():\n    assert True\n", encoding="utf-8")
        results["base_error_no_file"] = _invoke(patch, repo, base, _commit_head(repo))

        repo, base = _base_repo(root, "base_crash", {"tests/test_old.py": _OLD_TESTS, "tests/conftest.py": _CRASH_CONFTEST})
        (repo / "tests" / "conftest.py").write_text("", encoding="utf-8")
        (repo / "tests" / "test_other.py").write_text("def test_other():\n    assert True\n", encoding="utf-8")
        results["base_crash"] = _invoke(patch, repo, base, _commit_head(repo))

        # pytest names a failing sub-folder conftest by its folder: "ERROR tests/sub - ModuleNotFoundError".
        repo, base = _base_repo(
            root,
            "sub_conftest_error",
            {"tests/test_old.py": _OLD_TESTS, "tests/sub/conftest.py": "import gone_dependency_xyz\n", "tests/sub/test_grid.py": _GRID_TESTS},
        )
        (repo / "tests" / "sub" / "conftest.py").write_text("", encoding="utf-8")
        results["sub_conftest_error"] = _invoke(patch, repo, base, _commit_head(repo), "--enforce")

        # A copy of the renamed grid sits in a folder that failed at base; it must not tie the rename's pairing.
        repo, base = _base_repo(
            root,
            "rename_beside_not_compared",
            {
                "tests/test_rows.py": _ROW_SUMS.format(name="test_sums_by_row"),
                "tests/sub/conftest.py": "import gone_dependency_xyz\n",
                "tests/sub/test_copy.py": _ROW_SUMS.format(name="test_copied_sums"),
            },
        )
        (repo / "tests" / "test_rows.py").write_text(_ROW_SUMS.format(name="test_row_sums"), encoding="utf-8")
        (repo / "tests" / "sub" / "conftest.py").write_text("", encoding="utf-8")
        results["rename_beside_not_compared"] = _invoke(patch, repo, base, _commit_head(repo), "--enforce")

        # A file moved out of a folder that failed at base has no base ids to compare with either.
        repo, base = _base_repo(
            root,
            "moved_out_of_not_compared",
            {"tests/test_old.py": _OLD_TESTS, "tests/sub/conftest.py": "import gone_dependency_xyz\n", "tests/sub/test_grid.py": _GRID_TESTS},
        )
        (repo / "tests" / "moved").mkdir()
        _git(repo, "mv", "tests/sub/test_grid.py", "tests/moved/test_grid.py")
        (repo / "tests" / "sub" / "conftest.py").write_text("", encoding="utf-8")
        results["moved_out_of_not_compared"] = _invoke(patch, repo, base, _commit_head(repo), "--enforce")

        repo, base = _base_repo(root, "renamed_grid", {"tests/test_rows.py": _ROW_SUMS.format(name="test_sums_by_row")})
        (repo / "tests" / "test_rows.py").write_text(_ROW_SUMS.format(name="test_row_sums"), encoding="utf-8")
        results["renamed_grid"] = _invoke(patch, repo, base, _commit_head(repo), "--enforce")

        repo, base = _base_repo(root, "product_only_grid", {"brain/x.py": "ITEMS = [1]\n", "tests/test_items.py": _ITEMS_TESTS})
        (repo / "brain" / "x.py").write_text("ITEMS = [1, 2, 3]\n", encoding="utf-8")
        results["product_only_grid"] = _invoke(patch, repo, base, _commit_head(repo), "--enforce")

        err = io.StringIO()
        with contextlib.redirect_stderr(err), pytest.raises(SystemExit) as stop:
            guard._product_diff(repo, "0" * 40, "HEAD")
        results["diff_error"] = Outcome(int(stop.value.code), err.getvalue())
    return results


def test_the_guard_passes_without_enforce(runs: dict[str, Outcome]) -> None:
    assert runs["growth"].code == 0, runs["growth"].out


def test_the_totals_row_counts_the_added_ids(runs: dict[str, Outcome]) -> None:
    assert "| **Total** | 0 → 4 | 0 → 11 | +11 | −0 |" in runs["growth"].out


def test_the_scanner_the_grid_and_the_duplicate_pair_are_named(runs: dict[str, Outcome]) -> None:
    out = runs["growth"].out
    assert "`tests/test_new.py::test_every_file_in_the_folder_exists` [scanner]" in out
    assert "`tests/test_new.py::test_a_grid_of_sums` [cross-product]" in out
    assert "tests/test_new.py::test_alpha_totals_the_values" in out
    assert "tests/test_new.py::test_beta_totals_the_values" in out


def test_enforce_fails_on_the_flagged_tests(runs: dict[str, Outcome]) -> None:
    assert runs["growth_enforced"].code == 1


def test_a_deleted_test_file_is_counted_with_no_head_ids(runs: dict[str, Outcome]) -> None:
    assert runs["deleted"].code == 0, runs["deleted"].out
    assert "| tests/test_old.py | 2 → 0 | 2 → 0 | +0 | −2 |" in runs["deleted"].out


def test_a_non_ascii_test_file_is_matched_at_base(runs: dict[str, Outcome]) -> None:
    assert runs["non_ascii"].code == 0, runs["non_ascii"].out
    assert "| tests/test_café.py | 2 → 3 | 2 → 3 | +1 | −0 |" in runs["non_ascii"].out


def test_a_base_collection_whose_ids_disagree_with_pytest_cannot_be_judged(runs: dict[str, Outcome]) -> None:
    assert runs["base_mismatch"].code == 1, runs["base_mismatch"].out
    assert "can't judge" in runs["base_mismatch"].out
    assert "pytest reported 2 tests, 3 ids" in runs["base_mismatch"].out


def test_a_head_test_file_that_does_not_parse_cannot_be_judged(runs: dict[str, Outcome]) -> None:
    assert runs["broken"].code == 1
    assert "can't judge" in runs["broken"].out


def test_a_renamed_test_file_adds_no_ids_and_no_flags(runs: dict[str, Outcome]) -> None:
    out = runs["renamed"].out
    assert runs["renamed"].code == 0, out
    assert "| tests/test_grid_moved.py | 1 → 1 | 6 → 6 | +0 | −0 |" in out
    assert "Nothing was flagged." in out


def test_the_product_budget_ignores_an_external_diff_driver(runs: dict[str, Outcome]) -> None:
    out = runs["pool"].out
    assert runs["pool"].code == 0, out
    assert "test_three_values" not in out


def test_the_duplicate_pool_includes_star_test_py_files_in_the_folder(runs: dict[str, Outcome]) -> None:
    out = runs["pool"].out
    assert "`tests/test_more.py::test_delta_totals_the_values` and `tests/totals_test.py::test_gamma_totals_the_values`" in out


# The #856 scenarios as one table: (scenario, exit code, text the output must hold, text it must not hold).
_NOT_COMPARED = "### Not compared (failed to collect at base)"
_SCENARIOS = [
    pytest.param(
        "conftest_only",
        0,
        ["| tests/test_grid.py | 1 → 1 | 2 → 6 | +6 | −2 |", "`tests/test_grid.py::test_grid` [cross-product]"],
        [],
        id="a-conftest-only-change-is-counted-and-flagged",
    ),
    pytest.param(
        "base_error",
        0,
        [_NOT_COMPARED, "- `tests/test_dep.py`"],
        ["[cross-product]"],
        id="a-file-that-fails-to-collect-at-base-is-not-compared",
    ),
    pytest.param(
        "sub_conftest_error",
        0,
        [_NOT_COMPARED, "- `tests/sub`"],
        ["[cross-product]"],
        id="a-folder-whose-conftest-fails-at-base-is-not-compared",
    ),
    pytest.param("base_error_no_file", 1, ["can't judge"], [], id="a-base-error-exit-that-names-no-file-cannot-be-judged"),
    pytest.param("base_crash", 1, ["can't judge", "exited 3"], [], id="a-base-collection-that-crashes-cannot-be-judged"),
    pytest.param(
        "renamed_grid",
        0,
        [
            "### Renamed or moved (matched by body)",
            "`tests/test_rows.py::test_sums_by_row` → `tests/test_rows.py::test_row_sums`",
            "Nothing was flagged.",
        ],
        [],
        id="a-renamed-grid-is-paired-and-not-flagged",
    ),
    pytest.param(
        "product_only_grid",
        0,
        ["| tests/test_items.py | 1 → 1 | 2 → 6 | +4 | −0 |", "No file under tests/ changed, so this growth is reported and not flagged."],
        ["[cross-product]"],
        id="product-only-growth-is-counted-and-not-flagged",
    ),
    pytest.param(
        "rename_beside_not_compared",
        0,
        ["`tests/test_rows.py::test_sums_by_row` → `tests/test_rows.py::test_row_sums`", "- `tests/sub`"],
        ["[cross-product]"],
        id="a-not-compared-copy-does-not-tie-a-rename",
    ),
    pytest.param(
        "moved_out_of_not_compared",
        0,
        [_NOT_COMPARED, "- `tests/moved/test_grid.py`"],
        ["[cross-product]"],
        id="a-file-moved-out-of-a-not-compared-folder-is-not-compared",
    ),
]


@pytest.mark.parametrize(("scenario", "code", "present", "absent"), _SCENARIOS)
def test_a_scenario_reports(runs: dict[str, Outcome], scenario: str, code: int, present: list[str], absent: list[str]) -> None:
    out = runs[scenario].out
    assert runs[scenario].code == code, out
    for text in present:
        assert text in out, text
    for text in absent:
        assert text not in out, text


def test_renames_reads_a_vanished_body_at_its_old_path(tmp_path: Path) -> None:
    base_tree, head_tree = tmp_path / "base", tmp_path / "head"
    (base_tree / "tests").mkdir(parents=True)
    (head_tree / "tests").mkdir(parents=True)
    (base_tree / "tests" / "test_old.py").write_text(_ROW_SUMS.format(name="test_a"), encoding="utf-8")
    (head_tree / "tests" / "test_new.py").write_text(_ROW_SUMS.format(name="test_b"), encoding="utf-8")
    pairs = guard._renames(
        base_tree,
        head_tree,
        {"tests/test_new.py::test_a[1-1]"},  # base ids are already on head paths
        {"tests/test_new.py::test_b[1-1]"},
        {"tests/test_new.py": "tests/test_old.py"},
    )
    assert pairs == [("tests/test_new.py::test_a", "tests/test_new.py::test_b", 1.0)]


def _stub_base_pytest(monkeypatch: pytest.MonkeyPatch, returncode: int, stdout: str) -> None:
    monkeypatch.setattr(guard.ntf, "_pytest", lambda *args, **kwargs: subprocess.CompletedProcess([], returncode, stdout, ""))


# Base collection output in pytest's own forms (probed 2026-12-02), and the ids and error paths read from it.
_BASE_OUTPUTS = [
    pytest.param(
        "tests/test_ok.py::test_ok\n\nERROR tests/a b/test_sp.py\n"
        "ERROR tests/sub - ModuleNotFoundError: No module named 'gone_xyz'\n1 test collected, 2 errors in 0.03s\n",
        (["tests/test_ok.py::test_ok"], ["tests/a b/test_sp.py", "tests/sub"]),
        id="an-error-path-with-a-space-is-read-whole",
    ),
    pytest.param(
        "ERROR tests/sub - ModuleNotFoundError: No module named 'gone_xyz'\nno tests collected, 1 error in 0.02s\n",
        ([], ["tests/sub"]),
        id="nothing-collected-beside-an-error-reads-as-zero",
        marks=pytest.mark.no_base_failure(
            reason="pins the zero-count form the new count check must accept; the base ran no check on exit 1"
        ),
    ),
]


@pytest.mark.parametrize(("stdout", "expected"), _BASE_OUTPUTS)
def test_collect_base_reads(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, stdout: str, expected: tuple) -> None:
    _stub_base_pytest(monkeypatch, 1, stdout)
    assert guard._collect_base(tmp_path) == expected


def test_a_base_count_that_disagrees_beside_an_error_cannot_be_judged(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _stub_base_pytest(
        monkeypatch,
        1,
        "tests/test_ok.py::test_ok\ntests/ghost.py::test_ghost\n\nERROR tests/test_dep.py\n1 test collected, 1 error in 0.03s\n",
    )
    with pytest.raises(guard.CannotJudgeError, match="pytest reported 1 tests, 2 ids"):
        guard._collect_base(tmp_path)


def test_a_failing_product_diff_is_a_git_error(runs: dict[str, Outcome]) -> None:
    assert runs["diff_error"].code == 2
    assert "git diff" in runs["diff_error"].out and "failed" in runs["diff_error"].out


_NOTE = "No file under tests/ changed, so this growth is reported and not flagged."


def test_the_one_line_outcomes_print_no_trailing_blank_line(runs: dict[str, Outcome]) -> None:
    assert runs["product_only"].out.endswith(_NOTE + "\n")
    assert not runs["product_only"].out.endswith("\n\n")
    assert not runs["broken"].out.endswith("\n\n")


def test_the_product_only_note_and_cant_judge_reach_the_step_summary(runs: dict[str, Outcome]) -> None:
    assert runs["product_only"].code == 0
    assert _NOTE in runs["product_only"].summary
    assert "can't judge" in runs["broken"].summary
    assert "| **Total** |" in runs["growth"].summary
