"""brain.files.protected_memory — remember protected folders by identity, so a moved one is still known (#704).

Both file guards find their protected locations by path. A protected folder renamed away (``mv ~/.ssh ~/Notes/m``)
matches nothing at its new path. So each guard check remembers the ``(st_dev, st_ino)`` of every protected real folder
it finds at its usual place (and, when the protected path is a link or junction, of the real folder it points to, #855), in ``<KINDLED_HOME>/files/protected_identities.json``, and refuses anything inside a folder
with a remembered identity. A protected single file is remembered too (#847): one identity per path, under two
``file:`` keys, replaced when a different file is at the path and kept while none is. Specs:
docs/source-spec/2026-11-28-704-remember-protected-folders-spec.md, …-855-symlinked-protected-folders-spec.md and
docs/source-spec/2026-12-02-847-moved-protected-files-spec.md.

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
from brain.paths import get_home, home_for_env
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
# can't be resolved, a link's end, a mount point.
_lstat = os.lstat
_isjunction = os.path.isjunction
_realpath = os.path.realpath
_stat = os.stat
_ismount = os.path.ismount

_BROAD_KEY = "protected_identities_broad_link"


def folder_identity(p: Path) -> tuple[int, int] | None:
    """``(st_dev, st_ino)`` of the folder `p` names, else None.

    A real folder at `p` gives its own identity (#704). A symlink or junction at `p` gives the identity of the real
    folder at its end, so moving that folder is caught too (#855 S4, S5), unless the end is too broad to protect for
    good (S6). A file, a missing path or inode 0 gives None (#704 S12, S18)."""
    try:
        st = _lstat(p)
    except (OSError, ValueError):
        return None
    if stat.S_ISLNK(st.st_mode) or _isjunction(p):
        return _link_end(p)
    if not stat.S_ISDIR(st.st_mode) or st.st_ino == 0:
        return None
    return st.st_dev, st.st_ino


def _link_end(p: Path) -> tuple[int, int] | None:
    """The identity of the real folder a link at `p` ends at, following every link in a chain (S7). Never raises: a
    raise here would make `remember` drop `p`'s keys, and with them identities remembered earlier (fail open)."""
    try:
        try:
            end = _stat(p)
        except (OSError, ValueError):  # dangling, a loop, no permission
            return None
        if not stat.S_ISDIR(end.st_mode) or end.st_ino == 0:
            return None
        if _is_broad(p, end):
            _warn("not remembering %s: it is a link to %s, too broad to protect for good", p, _realpath(p), key=_BROAD_KEY)
            return None
        return end.st_dev, end.st_ino
    except Exception as exc:  # noqa: BLE001
        _warn("could not follow the link at %s (%s): skipped", p, exc)
        return None


def file_keys(p: Path) -> tuple[str, str]:
    """The two keys a protected file path's identity is stored under (#847 S5, S14): as the guard spells it, and with
    only its folder resolved, so a link at the path itself is never followed into the key, while another spelling of
    the home still matches. The ``file:`` prefix keeps them apart from the path's folder keys (S5)."""
    a = os.path.abspath(p)
    resolved = os.path.join(_realpath(os.path.dirname(a)), os.path.basename(a))
    return "file:" + os.path.normcase(a), "file:" + os.path.normcase(resolved)


def file_identity(p: Path) -> tuple[int, int] | None:
    """``(st_dev, st_ino)`` of the regular file at `p`, or at the end of a link there (#847 S6, S7), else None: a
    missing, dangling, looping or unstattable path, a folder, a junction, or inode 0 gives nothing. Never raises (S11):
    a raise would make the guards drop every remembered identity for that check."""
    try:
        try:
            st = _lstat(p)
        except (OSError, ValueError):
            return None
        if _isjunction(p):  # a junction ends at a folder
            return None
        if stat.S_ISREG(st.st_mode):
            return (st.st_dev, st.st_ino) if st.st_ino != 0 else None
        if stat.S_ISLNK(st.st_mode):
            try:
                end = _stat(p)
            except (OSError, ValueError):  # dangling, a loop, no permission
                return None
            if stat.S_ISREG(end.st_mode) and end.st_ino != 0:
                return end.st_dev, end.st_ino
        return None
    except Exception as exc:  # noqa: BLE001
        _warn("could not take the file identity of %s (%s): skipped", p, exc)
        return None


def _is_broad(p: Path, end: os.stat_result) -> bool:
    """True if the link's end is a filesystem root, a mount point, or the home folder or the brain's data folder
    (KINDLED_HOME) or a folder above either, as it is spelled or as it resolves (S6, S8, S14, S15, S16). The data
    folder counts so that no link can lock the persona out of reading its own folder for good (S16)."""
    r = Path(_realpath(p))
    if r == Path(r.anchor) or _ismount(r):
        return True
    walk: list[Path] = []
    # the data folder as spelled (get_home() is already resolved; the realpath below gives the resolved form)
    for base in (Path.home(), home_for_env(os.environ, current=True) or get_home()):
        real = Path(_realpath(base))
        walk += [base, *base.parents, real, *real.parents]
    for a in walk:
        try:
            s = _stat(a)
        except (OSError, ValueError):  # no target can match a folder that can't be statted
            continue
        if os.path.samestat(s, end):
            return True
    return False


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
    """Add the identities of the folders `paths` name (a real folder, or a link's real end, #855), replace the identity
    of the regular file at each path when a different one is there (#847: one per path; a path with no regular file
    keeps what is stored), and return what is known plus `paths`' key set (folder and file keys)."""
    paths = list(paths)
    path = identities_path()
    # C10's cause: <KINDLED_HOME>/files is itself a protected folder (S23), and the first write creates it, so the next
    # check would find it new and lock and write again. Create it before identities are taken.
    path.parent.mkdir(parents=True, exist_ok=True)
    ks: set[str] = set()
    seen: dict[str, tuple[int, int]] = {}
    files: dict[str, tuple[int, int]] = {}
    for p in paths:  # each path on its own: one that can't be resolved is skipped, the rest still count
        try:
            pk = keys(p)
            fk = file_keys(p)
            ident = folder_identity(p)
        except Exception as exc:  # noqa: BLE001
            _warn("could not take the identity of %s (%s): skipped", p, exc)
            continue
        ks.update(pk)
        ks.update(fk)
        if ident is not None:
            seen.update(dict.fromkeys(pk, ident))
        try:  # a fault in the file half never drops the path's keys or folder identity (S11)
            fident = file_identity(p)
        except Exception as exc:  # noqa: BLE001
            _warn("could not take the file identity of %s (%s): skipped", p, exc)
            fident = None
        if fident is not None:
            files.update(dict.fromkeys(fk, fident))
    data = load()
    new_folder = any(ident not in data.get(k, frozenset()) for k, ident in seen.items())
    if not new_folder and all(data.get(k) == frozenset({fi}) for k, fi in files.items()):
        return data, ks
    # a first sight (a new folder, or a file at a path that holds none yet) waits like #704's; a replacement only
    # tries once, and a busy lock skips it until the next check (S16, S19)
    first = new_folder or any(not data.get(k) for k in files)
    wait = dev_constants.PROTECTED_IDENTITIES_LOCK_WAIT_S if first else 0
    try:
        with locked_within(path, wait):
            merged = dict(_read_for_update(path))
            for k, ident in seen.items():
                merged[k] = merged.get(k, frozenset()) | {ident}
            for k, fi in files.items():
                merged[k] = frozenset({fi})
            write_json(path, {k: sorted([d, i] for d, i in v) for k, v in sorted(merged.items())}, backups=0)
    except LockTimeoutError:  # before the OSError catch below: it is one (a TimeoutError). Busy, not broken: skip
        # remembering, and re-read once in case the first lock-free read caught a replace in flight (S9)
        return load(), ks
    except Exception as exc:  # noqa: BLE001 - an I/O fault on the re-read: leave the file, check with what was read
        _warn("could not update %s (%s): checking with what was read", path, exc)
        return data, ks
    return merged, ks


def _warn(msg: str, *args: object, key: str = "protected_identities") -> None:
    """At most one WARNING an hour per key (#704 S14), with the running count. A skipped broad link has its own key, so
    it never takes the hour's slot of a file failure, or the reverse (#855 S8)."""
    count_throttled(logger, key, logging.WARNING, msg, *args, interval_s=3600)


def identities_for(data: Identities, ks: set[str]) -> set[tuple[int, int]]:
    return {ident for k in ks for ident in data.get(k, ())}
