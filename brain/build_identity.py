"""Which build of the brain is running (#594): the release version, the commit it was built from and main's number.

``brain.__version__`` stays the same from one release to the next; this value does not. ``current()`` is the one getter.
"""

from __future__ import annotations

import functools
import os
import re
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path

# In the installed package; hatch_build.py puts it there when a wheel is built.
STAMP_FILE = "_build_identity.json"
MAIN_NUMBER_FILE = "main_number.txt"
# In the persona's folder: one row per bridge start, so a log entry can be matched to the build that wrote it.
STARTS_FILE = "bridge_starts.jsonl"
# What a wheel is made from. A change anywhere else in the checkout does not make the brain "modified".
_PACKAGED = ("brain", "pyproject.toml", "uv.lock", "hatch_build.py")
_COMMIT = re.compile(r"[0-9a-f]{40}|[0-9a-f]{64}")
_BUILT_AT = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z")


@dataclass(frozen=True)
class BuildIdentity:
    """Holds no path, user name or host name, so it can go in a log or a bug report."""

    version: str
    commit: str | None = None
    modified: bool | None = None
    built_at: str | None = None
    main_number: int | None = 0  # None: unknown. 0: a bridge_starts row from before there was a number, shows none
    side: bool = False  # built from a named branch other than main; the name itself is not kept

    def __str__(self) -> str:
        build = f"g{self.commit[:12]}{'.modified' if self.modified else ''}" if self.commit else "unknown"
        joint = "." if "+" in self.version else "+"  # a version string has at most one "+"
        main = f" (main {self.main_number or 'unknown'}{', side branch' if self.side else ''})" if self.main_number != 0 else ""
        return f"{self.version}{joint}{build}{main}{f' (built {self.built_at})' if self.built_at else ''}"


def read_checkout(root: Path, timeout_s: float) -> dict:
    """The commit of the git checkout at ``root``, whether anything a build packages differs from it, and whether it is
    on a side branch, from one git call. ``{}`` when ``root`` is no checkout (git is not started) or git can't say (not
    installed, too slow)."""
    if not (root / ".git").exists():  # git itself would go on to look for a repository further up
        return {}
    # Inside a git hook these name another repository.
    env = {k: v for k, v in os.environ.items() if k not in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE")}
    try:
        done = subprocess.run(
            # No optional locks: a look must not get in the way of a git command the developer is running. No fsmonitor:
            # it would leave a background git process behind.
            ["git", "--no-optional-locks", "-c", "core.fsmonitor=false", "status", "--porcelain=v2", "--branch",
             "--untracked-files=normal", "--", *_PACKAGED],
            cwd=root, env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True, encoding="utf-8", errors="replace",
            timeout=timeout_s, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except (OSError, subprocess.SubprocessError):
        return {}
    lines = done.stdout.splitlines()
    head = next((line.removeprefix("# branch.oid ") for line in lines if line.startswith("# branch.oid ")), None)
    branch = next((line.removeprefix("# branch.head ") for line in lines if line.startswith("# branch.head ")), None)
    return {"commit": head, "modified": any(not line.startswith("#") for line in lines),
            "side": branch not in (None, "main", "(detached)")}


def _checked(version: str, fields: dict) -> BuildIdentity:
    """Only values of the expected form: anything else (a damaged stamp, no answer from git) reads as unknown. A commit
    without a yes or no on "modified" is no answer either."""
    commit, modified, built_at = fields.get("commit"), fields.get("modified"), fields.get("built_at")
    if not (isinstance(commit, str) and _COMMIT.fullmatch(commit) and isinstance(modified, bool)):
        commit = modified = None
    if not (isinstance(built_at, str) and _BUILT_AT.fullmatch(built_at)):
        built_at = None
    number = fields.get("main_number", 0)
    if not (type(number) is int and number >= 0):
        number = None
    return BuildIdentity(version, commit, modified, built_at, number, fields.get("side") is True)


def read_main_number(package_dir: Path) -> int | None:
    # Not imported at the top: hatch_build.py loads this module without the app's dependencies.
    from brain.health.json_io import JsonFileError, Recovery, read_json

    # RAISE, as for the build stamp: the package's own file is never repaired. A damaged one reads as unknown.
    try:
        number = read_json(package_dir / MAIN_NUMBER_FILE, default=lambda: None, recover=Recovery.RAISE, expect=int)  # json-io: ok -- #838 2.1
    except JsonFileError:  # json-io: ok -- #838 2.1, the install's own file, not a saved one
        return None
    return number if type(number) is int and number > 0 else None  # type(): `true` is an int too


def load(package_dir: Path) -> BuildIdentity:
    """The identity of the ``brain`` package in ``package_dir``: the stamp its build wrote, else git in a checkout."""
    from brain import __version__, dev_constants
    from brain.health.json_io import JsonFileError, Recovery, read_json

    # RAISE: the stamp is a file of the installed package, not one the app saved, so a damaged one is never repaired. It reads as
    # unknown, like a missing one.
    try:
        stamp = read_json(package_dir / STAMP_FILE, default=dict, recover=Recovery.RAISE, expect=dict)  # json-io: ok -- #838 2.1
    except JsonFileError:  # json-io: ok -- #838 2.1, the install's own stamp, not a saved file
        stamp = {}
    fields = stamp or read_checkout(package_dir.parent, dev_constants.BUILD_IDENTITY_GIT_TIMEOUT_S)
    return _checked(__version__, {**fields, "main_number": read_main_number(package_dir)})


@functools.cache
def current() -> BuildIdentity:
    """The identity of the brain this process runs, worked out once."""
    return load(Path(__file__).resolve().parent)


def record_start(persona_dir: Path, at: str) -> None:
    """Append one row, the start time and this build, to the persona's ``bridge_starts.jsonl``."""
    from brain import dev_constants
    from brain.health.json_io import append_jsonl
    from brain.health.log_rotation import rotate_single_backup

    rotate_single_backup(persona_dir / STARTS_FILE, dev_constants.BRIDGE_STARTS_MAX_BYTES)
    append_jsonl(persona_dir / STARTS_FILE, {"at": at, **asdict(current())})


def recent_starts(persona_dir: Path, n: int) -> list[tuple[str, BuildIdentity]]:
    """The last ``n`` recorded bridge starts, oldest first: (start time, build). `nell status` prints them."""
    from brain.health.json_io import read_jsonl_tail

    rows = read_jsonl_tail(persona_dir / STARTS_FILE, n, persona_dir=persona_dir)
    return [(str(row.get("at", "unknown")), _checked(str(row.get("version", "unknown")), row)) for row in rows]
