"""The build identity (#594): which commit the running brain was built from."""

from __future__ import annotations

import importlib.util
import json
import re
import shutil
import subprocess
import sys
import types
from pathlib import Path

import pytest
from packaging.version import Version

from brain import build_identity, dev_constants
from brain.health.json_io import read_jsonl

REPO = Path(__file__).resolve().parents[3]
SHA = "1a2b3c4d5e6f" + "0" * 28
# Everything an identity may ever say. A path, a user name or a host name does not fit.
LABEL = re.compile(
    r"[0-9][0-9a-z.]*[+.](unknown|g[0-9a-f]{12}(\.modified)?)( \(main ([0-9]+|unknown)(, side branch)?\))?"
    r"( \(built [0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9:]{8}Z\))?"
)


def _git(cwd: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-c", "user.email=t@example.test", "-c", "user.name=t", "-c", "commit.gpgsign=false", *args],
        cwd=cwd, capture_output=True, text=True, encoding="utf-8", check=True,
    ).stdout.strip()


@pytest.fixture
def checkout(tmp_path: Path) -> Path:
    root = tmp_path / "secret-user-name" / "checkout"
    (root / "brain").mkdir(parents=True)
    (root / "brain" / "__init__.py").write_text("", encoding="utf-8")
    shutil.copy(REPO / "brain" / "build_identity.py", root / "brain")
    (root / "brain" / build_identity.MAIN_NUMBER_FILE).write_text("12", encoding="utf-8")
    (root / "notes.md").write_text("one\n", encoding="utf-8")
    _git(root, "init", "-q", "-b", "main")
    _git(root, "add", ".")
    _git(root, "commit", "-q", "-m", "one")
    return root


# --- a checkout -------------------------------------------------------------


@pytest.mark.parametrize(
    ("switch", "mark"),
    [(["-B", "main"], ""), (["--detach"], ""), (["-b", "bob-own-branch"], ", side branch")],
    ids=["main", "detached", "side"],
)
def test_a_clean_checkout_reports_its_commit(checkout: Path, switch: list[str], mark: str):
    _git(checkout, "checkout", "-q", *switch)
    # A changed file that no build packages does not make the brain "modified".
    (checkout / "notes.md").write_text("two\n", encoding="utf-8")
    got = build_identity.load(checkout / "brain")
    assert (got.commit, got.modified, got.built_at) == (_git(checkout, "rev-parse", "HEAD"), False, None)
    assert str(got) == f"{got.version}+g{got.commit[:12]} (main 12{mark})"
    assert "bob-own-branch" not in str(build_identity.read_checkout(checkout, 30.0))  # the stamp is made from this


@pytest.mark.parametrize("name", ["__init__.py", "added.py"])
def test_a_changed_or_new_brain_file_makes_it_modified(checkout: Path, name: str):
    # The setting that hides new files from `git status` must not hide them here.
    _git(checkout, "config", "status.showUntrackedFiles", "no")
    (checkout / "brain" / name).write_text("x = 1\n", encoding="utf-8")
    got = build_identity.load(checkout / "brain")
    assert got.modified is True
    assert str(got).endswith(f"+g{got.commit[:12]}.modified (main 12)")


def test_a_git_hook_environment_does_not_redirect_it(checkout: Path, tmp_path: Path, monkeypatch):
    other = tmp_path / "other"
    other.mkdir()
    _git(other, "init", "-q")
    _git(other, "commit", "-q", "--allow-empty", "-m", "other")
    head = _git(checkout, "rev-parse", "HEAD")
    monkeypatch.setenv("GIT_DIR", str(other / ".git"))
    monkeypatch.setenv("GIT_WORK_TREE", str(other))
    assert build_identity.load(checkout / "brain").commit == head


@pytest.mark.parametrize("failure", [subprocess.TimeoutExpired("git", 2), FileNotFoundError("git")], ids=["slow", "missing"])
def test_a_checkout_asks_git_once_per_process_with_a_time_limit(checkout: Path, monkeypatch, failure: Exception):
    calls = []

    def fake_run(cmd, **kwargs):
        calls.append({"cmd": cmd, **kwargs})
        raise failure

    monkeypatch.setattr(build_identity, "__file__", str(checkout / "brain" / "build_identity.py"))
    monkeypatch.setattr(build_identity.subprocess, "run", fake_run)
    build_identity.current.cache_clear()
    try:
        assert str(build_identity.current()).endswith("+unknown (main 12)")
        build_identity.current()
    finally:
        build_identity.current.cache_clear()
    assert len(calls) == 1  # a failed look is not repeated either
    assert calls[0]["timeout"] == dev_constants.BUILD_IDENTITY_GIT_TIMEOUT_S
    # It neither blocks the developer's own git command nor leaves a git process behind.
    assert {"--no-optional-locks", "core.fsmonitor=false"} <= set(calls[0]["cmd"])
    # A console window must not flash up on Windows (0, i.e. no flag, elsewhere).
    assert calls[0]["creationflags"] == getattr(subprocess, "CREATE_NO_WINDOW", 0)


# --- an installed build -----------------------------------------------------


def _no_git(*_a, **_k):
    raise AssertionError("git was started")


def test_an_installed_build_reads_its_stamp_and_never_starts_git(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(build_identity.subprocess, "run", _no_git)
    package = tmp_path / "site-packages" / "brain"
    package.mkdir(parents=True)
    (package / build_identity.STAMP_FILE).write_text(
        json.dumps({"commit": SHA, "modified": True, "built_at": "2026-12-24T01:02:03Z", "side": True}), encoding="utf-8")
    (package / build_identity.MAIN_NUMBER_FILE).write_text("12", encoding="utf-8")
    got = build_identity.load(package)
    assert (got.commit, got.modified, got.built_at) == (SHA, True, "2026-12-24T01:02:03Z")
    assert str(got) == f"{got.version}+g1a2b3c4d5e6f.modified (main 12, side branch) (built 2026-12-24T01:02:03Z)"
    assert Version(str(got).split(" ")[0]).local == "g1a2b3c4d5e6f.modified"


@pytest.mark.parametrize(
    "stamp",
    [
        None,
        "{not json",
        '["a list"]',
        '{"commit": "/Users/someone/checkout", "modified": false, "built_at": "someone@host"}',
        '{"commit": 7, "modified": "no", "built_at": 7}',
        json.dumps({"commit": SHA}),
    ],
    ids=["missing", "malformed", "wrong-shape", "leaky", "wrong-types", "half"],
)
def test_a_missing_or_garbage_stamp_says_unknown(tmp_path: Path, monkeypatch, stamp: str | None):
    monkeypatch.setattr(build_identity.subprocess, "run", _no_git)
    monkeypatch.setenv("KINDLED_HOME", str(tmp_path))  # an installed package can sit under the data home, where saved files are repaired
    package = tmp_path / "site-packages" / "brain"
    package.mkdir(parents=True)
    if stamp is not None:
        (package / build_identity.STAMP_FILE).write_text(stamp, encoding="utf-8")
    got = build_identity.load(package)
    assert (got.commit, got.modified, got.built_at) == (None, None, None)
    assert str(got) == f"{got.version}+unknown (main unknown)"
    # the package's own file is never repaired
    assert [p.read_text(encoding="utf-8") for p in package.iterdir()] == ([] if stamp is None else [stamp])


def test_a_version_that_already_has_a_local_part_stays_parseable():
    """`brain.__version__` is "0.0.0+unknown" when the package has no metadata."""
    got = build_identity.BuildIdentity("0.0.0+unknown", SHA, False)
    assert Version(str(got)).local == "unknown.g1a2b3c4d5e6f"


# --- the wheel build hook ---------------------------------------------------


def _hook_class(monkeypatch):
    """hatch_build.py's hook, with a stand-in for hatchling (only the isolated build environment has it)."""
    interface = types.ModuleType("hatchling.builders.hooks.plugin.interface")

    class BuildHookInterface:
        def __init__(self, root: str):
            self.root = root

    interface.BuildHookInterface = BuildHookInterface
    for name in ("hatchling", "hatchling.builders", "hatchling.builders.hooks", "hatchling.builders.hooks.plugin"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, interface.__name__, interface)
    spec = importlib.util.spec_from_file_location("_hatch_build_under_test", REPO / "hatch_build.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.CustomBuildHook


def _build(hook_class, root: Path, site: Path) -> Path:
    """Run the hook as hatchling does and put its files where the wheel would. Returns the installed package."""
    hook, data = hook_class(str(root)), {"force_include": {}}
    hook.initialize("standard", data)
    assert data["force_include"], "the hook added no stamp"
    for source, target in data["force_include"].items():
        (site / target).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(source, site / target)
    hook.finalize("standard", data, "x.whl")
    assert not any(Path(source).exists() for source in data["force_include"]), "the hook left its temporary file"
    return site / "brain"


def test_two_builds_from_different_commits_report_different_identities(checkout: Path, tmp_path: Path, monkeypatch):
    hook = _hook_class(monkeypatch)
    first = build_identity.load(_build(hook, checkout, tmp_path / "one"))
    _git(checkout, "commit", "-q", "--allow-empty", "-m", "two")
    second = build_identity.load(_build(hook, checkout, tmp_path / "two"))
    assert first.version == second.version  # same release
    assert first.commit != second.commit and str(first) != str(second)
    assert second.commit == _git(checkout, "rev-parse", "HEAD")
    for got in (first, second):
        assert got.modified is False and got.built_at is not None
        assert LABEL.fullmatch(str(got)), got
    assert _git(checkout, "status", "--porcelain") == ""  # nothing is written into the checkout


def test_a_build_outside_a_checkout_is_stamped_unknown_with_its_date(checkout: Path, tmp_path: Path, monkeypatch):
    # An unpacked source archive, here inside someone else's repository: that repository's commit is not ours.
    root = checkout / "unpacked"
    (root / "brain").mkdir(parents=True)
    shutil.copy(REPO / "brain" / "build_identity.py", root / "brain")
    got = build_identity.load(_build(_hook_class(monkeypatch), root, tmp_path / "site"))
    assert got.commit is None and got.built_at is not None
    assert str(got) == f"{got.version}+unknown (main unknown) (built {got.built_at})"


def test_an_editable_install_gets_no_stamp(checkout: Path, monkeypatch):
    """`uv sync` in a checkout: a stamp would go stale at the next commit, so git is asked instead."""
    hook, data = _hook_class(monkeypatch)(str(checkout)), {"force_include": {}}
    hook.initialize("editable", data)
    hook.finalize("editable", data, "x.whl")
    assert data["force_include"] == {}


# --- the record of bridge starts --------------------------------------------


def _pretend(monkeypatch, commit: str) -> build_identity.BuildIdentity:
    identity = build_identity.BuildIdentity("0.0.42", commit, False, "2026-12-24T01:02:03Z", 12, True)
    monkeypatch.setattr(build_identity, "current", lambda: identity)
    return identity


def test_each_start_is_appended_and_read_back(tmp_path: Path, monkeypatch):
    one = _pretend(monkeypatch, SHA)
    build_identity.record_start(tmp_path, "2026-12-24T02:00:00+00:00")
    two = _pretend(monkeypatch, "f" * 40)
    build_identity.record_start(tmp_path, "2026-12-24T03:00:00+00:00")
    assert read_jsonl(tmp_path / build_identity.STARTS_FILE)[0] == {
        "at": "2026-12-24T02:00:00+00:00", "version": "0.0.42", "commit": SHA, "modified": False,
        "built_at": "2026-12-24T01:02:03Z", "main_number": 12, "side": True,
    }
    assert build_identity.recent_starts(tmp_path, 5) == [
        ("2026-12-24T02:00:00+00:00", one), ("2026-12-24T03:00:00+00:00", two)]
    assert build_identity.recent_starts(tmp_path, 1) == [("2026-12-24T03:00:00+00:00", two)]


def test_the_record_stays_small(tmp_path: Path, monkeypatch):
    _pretend(monkeypatch, SHA)
    monkeypatch.setattr(dev_constants, "BRIDGE_STARTS_MAX_BYTES", 400)
    for n in range(30):
        build_identity.record_start(tmp_path, f"2026-12-24T02:00:{n:02d}+00:00")
    kept = [p for p in tmp_path.iterdir() if p.suffix != ".lock"]
    assert sorted(p.name for p in kept) == [build_identity.STARTS_FILE, build_identity.STARTS_FILE + ".1"]
    assert all(p.stat().st_size < 800 for p in kept)
    assert build_identity.recent_starts(tmp_path, 1)[0][0] == "2026-12-24T02:00:29+00:00"


def test_a_row_from_another_version_is_read_without_trusting_it(tmp_path: Path):
    (tmp_path / build_identity.STARTS_FILE).write_text(
        '{"at": "2026-12-24T02:00:00+00:00", "later_field": 1}\n{"commit": "/home/x", "version": 3}\nbroken\n{"version": "4", "main_number": null}\n',
        encoding="utf-8",
    )
    assert [(at, str(build)) for at, build in build_identity.recent_starts(tmp_path, 5)] == [
        ("2026-12-24T02:00:00+00:00", "unknown+unknown"), ("unknown", "3+unknown"), ("unknown", "4+unknown (main unknown)")]
