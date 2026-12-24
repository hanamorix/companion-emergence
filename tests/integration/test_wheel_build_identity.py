"""A wheel that `uv build` really makes carries the build identity (#594).

The unit tests run the hook with a stand-in for hatchling; this one checks that pyproject.toml wires it in. `uv build` may
download hatchling, hence the marks. Everything happens in a small copy of the project under tmp_path.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import zipfile
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
pytestmark = [pytest.mark.requires_network, pytest.mark.integration, pytest.mark.xdist_group("network-install")]


def _run(cwd: Path, *cmd: str) -> str:
    done = subprocess.run(list(cmd), cwd=cwd, capture_output=True, text=True, encoding="utf-8")
    assert done.returncode == 0, done.stderr
    return done.stdout.strip()


def _stamp(root: Path, out: str, *flags: str) -> dict:
    """Build a wheel into ``out`` (a folder outside the project) and return the stamp inside it."""
    _run(root, "uv", "build", *flags, "--out-dir", str(root.parent / out))
    (wheel,) = (root.parent / out).glob("*.whl")
    version = next(line for line in (REPO / "pyproject.toml").read_text(encoding="utf-8").splitlines() if line.startswith("version = "))
    # The update code and the MSI target read the name, so the identity must not show in it.
    assert wheel.name == f"companion_emergence-{version.split(chr(34))[1]}-py3-none-any.whl"
    with zipfile.ZipFile(wheel) as z:
        return json.loads(z.read("brain/_build_identity.json"))


def test_the_wheel_carries_the_commit_it_was_built_from(tmp_path: Path):
    root = tmp_path / "project"
    (root / "brain").mkdir(parents=True)
    for name in ("pyproject.toml", "hatch_build.py", "README.md", "brain/__init__.py", "brain/build_identity.py"):
        shutil.copy(REPO / name, root / name)
    git = ("git", "-c", "user.email=t@example.test", "-c", "user.name=t", "-c", "commit.gpgsign=false")
    _run(root, "git", "init", "-q")
    _run(root, "git", "add", ".")
    _run(root, *git, "commit", "-q", "-m", "one")
    one = _run(root, "git", "rev-parse", "HEAD")
    first = _stamp(root, "one", "--wheel")
    assert (first["commit"], first["modified"]) == (one, False)

    _run(root, *git, "commit", "-q", "--allow-empty", "-m", "two")
    (root / "brain" / "__init__.py").write_text("changed = 1\n", encoding="utf-8")
    second = _stamp(root, "two", "--wheel")
    assert (second["commit"], second["modified"]) == (_run(root, "git", "rev-parse", "HEAD"), True)
    assert second["commit"] != one

    # Without flags uv builds the wheel from the source archive, which has no git: that must work and claim no commit.
    from_archive = _stamp(root, "three")
    assert "commit" not in from_archive and from_archive["built_at"]
