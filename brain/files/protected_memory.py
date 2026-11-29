"""brain.files.protected_memory — remember protected folders by identity, so a moved one is still known (#704).

Both file guards find their protected locations by path. A protected folder renamed away (``mv ~/.ssh ~/Notes/m``)
matches nothing at its new path. So each guard check remembers the ``(st_dev, st_ino)`` of every protected real folder
it finds at its usual place, in ``<KINDLED_HOME>/files/protected_identities.json``, and refuses anything inside a folder
with a remembered identity. Spec: docs/source-spec/2026-11-28-704-remember-protected-folders-spec.md.

Stdlib plus the brain's file helpers; it imports neither guard.
"""
from __future__ import annotations

import logging
import os
import stat
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import NamedTuple

from brain import dev_constants
from brain.health.attempt_heal import _filename_safe_timestamp
from brain.health.json_io import Recovery, read_json_result, write_json
from brain.paths import get_home
from brain.utils.file_lock import LockTimeoutError, locked_within
from brain.utils.file_ops import replace_file
from brain.utils.log_throttle import count_throttled

logger = logging.getLogger(__name__)

Identities = dict[str, frozenset[tuple[int, int]]]


class _Identity(NamedTuple):
    """What ``os.path.samestat`` reads from a stat result, so remembered pairs pass for one."""

    st_dev: int
    st_ino: int


def identities_path() -> Path:
    return get_home() / "files" / "protected_identities.json"


def keys(p: Path) -> tuple[str, str]:
    """Both spellings a path is stored and matched under (S21): as the guard spells it, no links followed, so a link
    put at the old path later can't move it; and resolved, so another spelling of the same home still matches."""
    return os.path.normcase(os.path.abspath(p)), os.path.normcase(_realpath(p))


def key_set(paths: Iterable[Path]) -> set[str]:
    return {k for p in paths for k in keys(p)}


# Seams for tests (a test must not patch the stdlib globally, #662): a fake inode 0, a fake junction, a path that
# can't be resolved.
_lstat = os.lstat
_isjunction = os.path.isjunction
_realpath = os.path.realpath


def folder_identity(p: Path) -> tuple[int, int] | None:
    """``(st_dev, st_ino)`` of `p` if it is a real folder (not a link, a junction or a file), else None (S12, S18)."""
    try:
        st = _lstat(p)
    except (OSError, ValueError):
        return None
    if not stat.S_ISDIR(st.st_mode) or _isjunction(p) or st.st_ino == 0:
        return None
    return st.st_dev, st.st_ino


def _pair(x: object) -> bool:
    return isinstance(x, list) and len(x) == 2 and all(type(n) is int for n in x)  # not bool, which is an int


def _valid(data: object) -> Identities:
    """The well-shaped entries: a path key to a list of ``[dev, ino]`` integer pairs. A bad entry is dropped on its own."""
    out: Identities = {}
    if not isinstance(data, dict):
        return out
    for k, v in data.items():
        if isinstance(k, str) and isinstance(v, list) and all(_pair(x) for x in v):
            out[k] = frozenset((d, i) for d, i in v)
    return out


def load() -> Identities:
    """The check's read: never takes the lock, never waits or writes, never raises (S17)."""
    try:
        return _valid(read_json_result(identities_path(), default=dict, expect=dict, recover=Recovery.DEFAULT).data)
    except Exception:  # noqa: BLE001 - the guard must decide as today, whatever this file holds
        return {}


def _read_for_update(path: Path) -> Identities:
    """The re-read under the lock. Bad content (not JSON, not a mapping) is set aside as a corrupt copy beside the file
    and remembering starts fresh, with no backups restored (S8, S17, S19)."""
    got = read_json_result(path, default=dict, expect=dict, recover=Recovery.CONTENT)
    if got.outcome == "defaulted":
        stamp = _filename_safe_timestamp(datetime.now(UTC))
        replace_file(path, path.with_name(f"{path.name}.corrupt-{stamp}"))  # atomic-write: ok -- moves a corrupt file aside (#704 S8), not a write
        return {}
    return _valid(got.data)


def remember(paths: Iterable[Path]) -> tuple[Identities, set[str]]:
    """Add the identities of the real folders among `paths`, and return what is known plus `paths`' key set."""
    paths = list(paths)
    path = identities_path()
    # C10's cause: <KINDLED_HOME>/files is itself a protected folder (S23), and the first write creates it, so the next
    # check would find it new and lock and write again. Create it before identities are taken.
    path.parent.mkdir(parents=True, exist_ok=True)
    ks: set[str] = set()
    seen: dict[str, tuple[int, int]] = {}
    for p in paths:  # each path on its own: one that can't be resolved is skipped, the rest still count
        try:
            pk = keys(p)
            ident = folder_identity(p)
        except Exception as exc:  # noqa: BLE001
            _warn("could not take the identity of %s (%s): skipped", p, exc)
            continue
        ks.update(pk)
        if ident is not None:
            seen.update(dict.fromkeys(pk, ident))
    data = load()
    if all(ident in data.get(k, frozenset()) for k, ident in seen.items()):
        return data, ks
    try:
        with locked_within(path, dev_constants.PROTECTED_IDENTITIES_LOCK_WAIT_S):
            merged = dict(_read_for_update(path))
            for k, ident in seen.items():
                merged[k] = merged.get(k, frozenset()) | {ident}
            write_json(path, {k: sorted([d, i] for d, i in v) for k, v in sorted(merged.items())}, backups=0)
    except LockTimeoutError:  # before the OSError catch below: it is one (a TimeoutError). Busy, not broken: skip
        # remembering, and re-read once in case the first lock-free read caught a replace in flight (S9)
        return load(), ks
    except Exception as exc:  # noqa: BLE001 - an I/O fault on the re-read: leave the file, check with what was read
        _warn("could not update %s (%s): checking with what was read", path, exc)
        return data, ks
    return merged, ks


def _warn(msg: str, *args: object) -> None:
    """At most one WARNING an hour (S14), with the running count."""
    count_throttled(logger, "protected_identities", logging.WARNING, msg, *args, interval_s=3600)


def identities_for(data: Identities, ks: set[str]) -> set[tuple[int, int]]:
    return {ident for k in ks for ident in data.get(k, ())}
