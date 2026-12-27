"""brain.files.write_guard — the file-write security spine (LOAD-BEARING).

Resolves a proposed write target to its real path and refuses (a) any path
inside a hard deny-list (sensitive/persistence/system/persona-substrate), (b)
a create whose path already exists, (c) an append whose path is missing. Run
at BOTH propose and commit (TOCTOU). Pure + exhaustively tested."""
from __future__ import annotations

import os
import sys
import unicodedata
from dataclasses import dataclass
from pathlib import Path

from brain.files import protected_memory
from brain.files.path_identity import stat_or_none, under_any, unusable

_MAX_WRITE_BYTES = 1 * 1024 * 1024          # 1 MB per proposal
_MAX_RESULT_FILE_BYTES = 25 * 1024 * 1024   # 25 MB resulting-file ceiling (append)

# Home-relative sensitive prefixes (login/persistence/credentials).
_HOME_DENY = (
    ".zshrc", ".bashrc", ".bash_profile", ".profile", ".zprofile", ".zshenv", ".zlogin",
    ".ssh", ".aws", ".gnupg", ".netrc", ".config/gh",
    "Library/LaunchAgents",
)
# Absolute system roots.
_ABS_DENY = ("/etc", "/usr", "/bin", "/sbin", "/System", "/Library", "/private/etc",
             "/Applications", "/Library/LaunchDaemons")


@dataclass
class GuardResult:
    ok: bool
    resolved: Path | None = None
    error: str | None = None
    # an append's target as the guard judged it (one link): commit must open this exact file (#694)
    stat: os.stat_result | None = None


def _real(p: Path) -> Path | None:
    try:
        return Path(os.path.realpath(p))
    except (OSError, ValueError):
        return None


def _is_windows() -> bool:
    """Seam for tests: patching ``sys.platform`` globally reaches the stdlib (#662)."""
    return sys.platform == "win32"


def _fold(name: str) -> str:
    """Canonical caseless form: equal for any case or Unicode-normalisation variant,
    and on Windows for the trailing dots and spaces Win32 drops from a segment
    (``.aws.`` creates ``.aws``)."""
    if _is_windows():
        name = name.rstrip(". ")
    return unicodedata.normalize("NFD", unicodedata.normalize("NFD", name).casefold())


def _split_at_existing(p: Path) -> tuple[os.stat_result | None, tuple[str, ...]]:
    """`p` as (identity of its nearest existing ancestor, the names below it that don't exist yet)."""
    anchor, tail = p, ()
    while stat_or_none(anchor) is None and anchor != anchor.parent:
        anchor, tail = anchor.parent, (anchor.name, *tail)
    return stat_or_none(anchor), tail


def _is_within(child: Path, parent: Path) -> bool:
    """Deny-list test: True if child is parent or under it (#607).

    `parent` may not exist yet (commit creates missing parents, so writing
    ``~/.AWS/credentials`` with no ``~/.aws`` would create the directory the AWS
    CLI then reads). So split `parent` at its nearest existing ancestor: that
    anchor is matched against child's ancestors by file identity, which holds for
    any case or Unicode-normalisation variant the volume accepts, and the missing
    tail is matched by folded spelling. When `parent` exists the tail is empty and
    this is a plain identity check. On a case-sensitive volume the folding also
    refuses a differently-cased sibling of a missing directory, the safe side for
    a deny list."""
    c, p = _real(child), _real(parent)
    if c is None or p is None:
        return False
    st, tail = _split_at_existing(p)
    if st is None:
        return False
    for anc in (c, *c.parents):
        s = stat_or_none(anc)
        if s is not None and os.path.samestat(s, st):
            rest = c.parts[len(anc.parts):len(anc.parts) + len(tail)]
            return len(rest) == len(tail) and all(_fold(a) == _fold(b) for a, b in zip(rest, tail, strict=True))
    return False


def is_within_authorized(resolved: Path, folder: Path | None) -> bool:
    """True only if `resolved`'s real path is inside `folder`, by file identity
    (#607), so the folder may be given in any case the volume accepts. Escape-proof
    (realpath collapses .. and symlinks before the ancestors are compared). No
    spelling fallback: this is an allow-list, and a folder that does not exist
    authorizes nothing. None folder → always False (notes disabled = nothing
    authorized)."""
    if folder is None:
        return False
    c, st = _real(resolved), stat_or_none(folder)
    return c is not None and st is not None and under_any(c, [st])


def _protected(persona_dir: Path) -> list[Path]:
    home = Path.home()
    # her own substrate is in it too: never writable through this tool; and the remembered protected-folder
    # identities, which a write card could otherwise damage into forgetting them (#704, S23)
    return [*(home / rel for rel in _HOME_DENY), *(Path(ab) for ab in _ABS_DENY), persona_dir, *_identities_folder()]


def _identities_folder() -> list[Path]:
    """<KINDLED_HOME>/files, or nothing if the data home can't be resolved: the guard must not raise over it (#704)."""
    try:
        return [protected_memory.identities_path().parent]
    except Exception as exc:  # noqa: BLE001
        protected_memory._warn("could not resolve the protected-identities folder (%s)", exc)
        return []


def _remembered(persona_dir: Path) -> set[tuple[int, int]]:
    """Identities of the protected folders seen at their usual places, kept after a move (#704). Never raises."""
    try:
        data, ks = protected_memory.remember(_protected(persona_dir))
        return protected_memory.identities_for(data, ks)
    except Exception as exc:  # noqa: BLE001 - the guard decides as today, and says so at most hourly
        protected_memory._warn("write guard could not use the remembered identities (%s)", exc)
        return set()


def protected_folders(persona_dir: Path) -> list[Path]:
    """This guard's protected locations, for remembering at bridge start (#704)."""
    return _protected(persona_dir)


def _denied(resolved: Path, persona_dir: Path) -> bool:
    remembered = _remembered(persona_dir)  # always first: remembering never depends on a short-circuit
    if any(_is_within(resolved, p) for p in _protected(persona_dir)):
        return True
    return under_any(resolved, [protected_memory._Identity(d, i) for d, i in remembered])


_DIR_OPEN = (getattr(os, "O_PATH", 0) or getattr(os, "O_SEARCH", 0) or os.O_RDONLY) | getattr(os, "O_DIRECTORY", 0)
# A folder opened to list it (#703: commit finds a made folder that was moved by listing its new parent);
# `scandir` refuses an O_PATH / O_SEARCH descriptor.
_DIR_LIST = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
_MAX_DEPTH = 4096


def _fd_chain(dir_fd: int) -> list[os.stat_result]:
    """The identities of an open directory and each of its ancestors, walked through
    ``..`` from the descriptor, so no path is looked up again (#699)."""
    chain, cur = [], os.dup(dir_fd)
    try:
        for _ in range(_MAX_DEPTH):
            st = os.fstat(cur)
            chain.append(st)
            up = os.open("..", _DIR_OPEN, dir_fd=cur)
            os.close(cur)
            cur = up
            if os.path.samestat(os.fstat(cur), st):  # ".." of the root is the root
                return chain
        raise OSError(f"directory chain deeper than {_MAX_DEPTH}")
    finally:
        os.close(cur)


def dir_fd_denied(dir_fd: int, persona_dir: Path) -> bool:
    """POSIX. True if the open directory `dir_fd`, or any ancestor of it, is a protected
    location, judged on the descriptor's real ancestry (#699).

    The protected locations are looked up after the chain is walked, so a folder
    swapped in meanwhile counts. Only existing ones can match: a file the caller
    creates can't turn a not-yet-existing protected name into this folder.
    """
    chain = _fd_chain(dir_fd)
    protected = [st for st in (stat_or_none(p) for p in _protected(persona_dir)) if st is not None]
    remembered = _remembered(persona_dir)  # after the chain walk too (#704): a folder moved here meanwhile still counts
    return any(os.path.samestat(c, st) for c in chain for st in protected) or any(
        (c.st_dev, c.st_ino) in remembered for c in chain
    )

def check_write_target(raw_path: str, *, op: str, persona_dir: Path) -> GuardResult:
    try:
        resolved = Path(os.path.expandvars(os.path.expanduser(raw_path))).resolve()
    except (OSError, ValueError, RuntimeError) as exc:  # RuntimeError: a symlink loop on Python 3.12 (#695)
        return GuardResult(ok=False, error=f"bad path: {exc}")
    try:  # a lone surrogate (from a JSON argument) isn't text; the OS may take it, the audit and card ids can't (#695)
        str(resolved).encode("utf-8")
    except UnicodeEncodeError:
        return GuardResult(ok=False, error="bad path: not valid text (lone surrogate)")
    if _is_windows() and any(":" in part for part in resolved.parts[1:]):
        # an NTFS stream (``.aws::$INDEX_ALLOCATION`` creates the directory) slips past both comparisons
        return GuardResult(ok=False, error=f"bad path: {resolved} names an NTFS stream")
    # before the deny-list scan, which stats every ancestor per protected location: a 2600-part path
    # took 3 s of CPU there. Either way it's refused.
    if (why := unusable(resolved)) is not None:
        return GuardResult(ok=False, error=f"bad path: {why}")
    if _denied(resolved, persona_dir):
        return GuardResult(ok=False, error=f"denied: {resolved} is in a protected location")
    if op == "create":
        if resolved.exists():
            return GuardResult(ok=False, error=f"path already exists (create won't overwrite): {resolved}")
    elif op == "append":
        if not resolved.exists() or not resolved.is_file():
            return GuardResult(ok=False, error=f"append target must exist as a file: {resolved}")
        # #694: a hard link has no path back to the directory it came from, so neither comparison above can
        # tell ~/Notes/ak from ~/.ssh/authorized_keys. Nothing can say where the other links are: refuse.
        try:
            judged = resolved.stat()
        except OSError as exc:
            return GuardResult(ok=False, error=f"append target must exist as a file: {resolved} ({exc.strerror})")
        if judged.st_nlink > 1:
            return GuardResult(ok=False, error=(
                f"refused: {resolved} has more than one hard link, so it can't be checked against the protected locations"
            ))
        return GuardResult(ok=True, resolved=resolved, stat=judged)
    else:
        return GuardResult(ok=False, error=f"unknown op: {op!r}")
    return GuardResult(ok=True, resolved=resolved)


def check_size(content: str, *, op: str, resolved: Path) -> GuardResult:
    """Byte caps: per-write + (append) resulting-file ceiling."""
    nbytes = len(content.encode("utf-8"))
    if nbytes > _MAX_WRITE_BYTES:
        return GuardResult(ok=False, error=f"too large ({nbytes} > {_MAX_WRITE_BYTES} cap)")
    if op == "append":
        # Python 3.14's exists() reads a too-long path as missing instead of raising, so ask unusable() first.
        if (why := unusable(resolved)) is not None:
            return GuardResult(ok=False, error=f"bad path: {why}")
        try:
            size = resolved.stat().st_size if resolved.exists() else 0
        except OSError as exc:  # #695: the path stopped being usable since check_write_target
            return GuardResult(ok=False, error=f"bad path: {exc.strerror or type(exc).__name__}")
        if size + nbytes > _MAX_RESULT_FILE_BYTES:
            return GuardResult(ok=False, error="append would exceed the file-size ceiling")
    return GuardResult(ok=True, resolved=resolved)
