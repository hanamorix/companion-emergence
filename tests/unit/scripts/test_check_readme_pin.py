"""`scripts/check_readme_pin.py` — the front page can't change by accident.

README.md and the images in docs/readme/ are pinned by sha256 in docs/readme/PIN.sha256. Any change to
them (a stale branch merged over the redesign, a conflict resolved the wrong way, a tool or agent editing
in passing) fails this check until someone updates the pin on purpose. The check runs here, so it runs in
CI, in scripts/release_preflight.sh and in release.yml's validate job, and the pre-push hook runs it too.
"""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
_SCRIPT = REPO / "scripts" / "check_readme_pin.py"


def _load():
    spec = importlib.util.spec_from_file_location("check_readme_pin", _SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _tree(root: Path) -> Path:
    (root / "docs" / "readme").mkdir(parents=True)
    (root / "README.md").write_text("# front page\n", encoding="utf-8")
    (root / "docs" / "readme" / "hero-light.png").write_bytes(b"\x89PNG light")
    (root / "docs" / "readme" / "hero-dark.png").write_bytes(b"\x89PNG dark")
    return root


def test_the_real_front_page_matches_its_pin() -> None:
    problems = _load().check(REPO)
    assert problems == [], "\n".join(problems)


def test_an_edited_readme_fails(tmp_path) -> None:
    mod = _load()
    root = _tree(tmp_path)
    mod.update(root)
    assert mod.check(root) == []
    (root / "README.md").write_text("# an older front page\n", encoding="utf-8")
    problems = mod.check(root)
    assert len(problems) == 1 and "README.md" in problems[0]


def test_a_crlf_checkout_of_the_readme_matches_its_pin(tmp_path) -> None:
    # Windows checks text files out with CRLF (.gitattributes has `* text=auto`); the pin is of the LF content.
    mod = _load()
    root = _tree(tmp_path)
    mod.update(root)
    (root / "README.md").write_bytes(b"# front page\r\n")
    assert mod.check(root) == []


@pytest.mark.no_base_failure(reason="guards that the new CRLF reading leaves binary files exact; the base read every file exactly")
def test_an_image_is_still_hashed_byte_for_byte(tmp_path) -> None:
    # A PNG's signature holds CRLF and its header NUL bytes; git never converts it, so neither does the pin.
    mod = _load()
    root = _tree(tmp_path)
    (root / "docs" / "readme" / "hero-dark.png").write_bytes(b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR")
    mod.update(root)
    (root / "docs" / "readme" / "hero-dark.png").write_bytes(b"\x89PNG\n\x1a\n\0\0\0\rIHDR")
    assert mod.check(root) == ["docs/readme/hero-dark.png differs from its pin"]


def test_a_replaced_deleted_or_unpinned_image_fails(tmp_path) -> None:
    mod = _load()
    root = _tree(tmp_path)
    mod.update(root)
    (root / "docs" / "readme" / "hero-dark.png").write_bytes(b"\x89PNG older")
    (root / "docs" / "readme" / "hero-light.png").unlink()
    (root / "docs" / "readme" / "extra.png").write_bytes(b"\x89PNG new")
    problems = "\n".join(mod.check(root))
    assert "hero-dark.png differs" in problems
    assert "hero-light.png is pinned but missing" in problems
    assert "extra.png is not pinned" in problems


def test_the_command_line_exits_nonzero_and_says_how_to_fix(tmp_path) -> None:
    mod = _load()
    root = _tree(tmp_path)
    mod.update(root)
    (root / "README.md").write_text("# changed\n", encoding="utf-8")
    run = subprocess.run(
        [sys.executable, str(_SCRIPT), "--root", str(root)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert run.returncode == 1
    assert "--update" in run.stderr


def _hook_push(tmp_path: Path, *, repin: bool) -> subprocess.CompletedProcess:
    """A scratch repo carrying the real pre-push hook and pin script, a pinned front page on main, and one
    new commit that edits README.md (re-pinning it when ``repin``). Runs the hook as git would for that push."""
    import os
    import shutil

    if shutil.which("sh") is None:
        import pytest

        pytest.skip("no POSIX shell to run the hook with")
    repo = _tree(tmp_path / "repo")
    (repo / "hooks").mkdir()
    (repo / "scripts").mkdir()
    for name in ("pre-push", "leak_guard.py", "denied-paths.txt", "allowed-binary-paths.txt"):
        shutil.copy2(REPO / "hooks" / name, repo / "hooks" / name)
    (repo / "hooks" / "allowed-identities.txt").write_text("glob:*@example.com\n", encoding="utf-8")
    (repo / "hooks" / "leak-rules.local").write_text("", encoding="utf-8")
    (repo / ".gitignore").write_text("hooks/leak-rules.local\n", encoding="utf-8")
    shutil.copy2(_SCRIPT, repo / "scripts" / "check_readme_pin.py")
    mod = _load()
    mod.update(repo)

    def git(*args):
        return subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True, text=True).stdout.strip()

    git("init", "-q", "-b", "main")
    git("config", "user.name", "X")
    git("config", "user.email", "x@example.com")
    git("add", ".")
    git("commit", "-qm", "base")
    (repo / "README.md").write_text("# an older front page\n", encoding="utf-8")
    if repin:
        mod.update(repo)
    git("commit", "-qam", "edit the front page")
    sha = git("rev-parse", "HEAD")
    done = subprocess.run(
        [shutil.which("sh"), "hooks/pre-push", "origin", "https://example.invalid/scratch.git"],
        cwd=repo,
        input=f"refs/heads/feat {sha} refs/heads/feat {'0' * 40}\n".encode("ascii"),
        capture_output=True,
        env={**os.environ, "LEAK_GUARD_FORCE": "1"},
    )
    return subprocess.CompletedProcess(done.args, done.returncode, "", done.stderr.decode("utf-8", "replace"))


def test_the_pre_push_hook_refuses_an_unpinned_front_page_change(tmp_path) -> None:
    result = _hook_push(tmp_path, repin=False)
    assert result.returncode == 1, result.stderr
    assert "readme-pin: README.md differs from its pin" in result.stderr


def test_the_pre_push_hook_lets_a_deliberately_repinned_change_through(tmp_path) -> None:
    result = _hook_push(tmp_path, repin=True)
    assert result.returncode == 0, result.stderr


def test_a_missing_pin_file_fails(tmp_path) -> None:
    root = _tree(tmp_path)
    problems = _load().check(root)
    assert problems and "PIN.sha256" in problems[0]
