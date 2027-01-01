"""The shared file accessors: one retry for a transient Windows ``PermissionError``, and the plain file operations that use it.

Windows refuses to replace, delete or open a file another handle holds for a moment (WinError 32). :func:`retry_transient`
is the one loop for that: a failed try is repeated on a short schedule and a failure that persists is raised, so a real
permission problem still fails loudly. Replace, delete, the whole-file byte read and the open of a file that is streamed go through it. The schedule lives in
``brain/dev_constants.py`` (``FILE_RETRY_ATTEMPTS``, ``FILE_RETRY_SLEEP_S``, ``FILE_READ_ATTEMPTS``) and is read at the time of
the call.

Also here, because no shared function existed for them: :func:`write_bytes_at` (a few bytes written over a file in place),
:func:`read_bytes_at` (some bytes from the middle of a file), :func:`list_dir` (the sorted names in a folder), :func:`stat_path`
(one ``os.stat``, with the key a cache compares) and :func:`safetensors_damage` (the safetensors reader's verdict on a file,
with that library imported only when it is called). None of them creates anything. JSON and JSONL are read and written through
``brain.health.json_io``, which reads its bytes with :func:`read_bytes_stat` and opens a file it streams with :func:`open_read`.

This module sits below ``brain.utils.atomic_write`` and ``brain.health``: at import it takes only the standard library and
``brain.dev_constants``, so every module may call it without an import cycle.
"""

from __future__ import annotations

import filecmp
import os
import shutil
import stat
import time
from collections.abc import Callable
from contextlib import suppress
from pathlib import Path
from typing import Any, NamedTuple

from brain import dev_constants

_IS_WINDOWS = os.name == "nt"


def retry_transient[T](
    fn: Callable[..., T],
    *args: Any,
    attempts: int | None = None,
    sleep_s: float | None = None,
    windows_only: bool = False,
    **kwargs: Any,
) -> T:
    """Call ``fn(*args, **kwargs)``, retrying a ``PermissionError`` (the Windows sharing violation).

    Up to ``attempts`` tries in all (default ``FILE_RETRY_ATTEMPTS``), sleeping ``sleep_s`` (default ``FILE_RETRY_SLEEP_S``)
    times the number of the try that just failed; the last failure is raised. With ``windows_only`` one attempt is made on
    other systems, where a ``PermissionError`` is a real one. Any other exception is raised at once. ``fn`` must be safe to
    run again from the top. ``attempts`` and ``sleep_s`` are keyword-only and are not passed on to ``fn``.
    """
    if attempts is None:
        attempts = dev_constants.FILE_RETRY_ATTEMPTS
    if sleep_s is None:
        sleep_s = dev_constants.FILE_RETRY_SLEEP_S
    if attempts < 1:
        raise ValueError(f"attempts must be at least 1, got {attempts}")
    tries = 1 if windows_only and not _IS_WINDOWS else attempts
    for n in range(1, tries + 1):
        try:
            return fn(*args, **kwargs)
        except PermissionError:
            if n == tries:
                raise
            time.sleep(sleep_s * n)
    raise AssertionError("unreachable")  # pragma: no cover


def stat_key(st: os.stat_result) -> tuple[int, int, int]:
    """The key a cache compares to see that a file has not changed: ``(inode, mtime_ns, size)``. The one definition."""
    return (st.st_ino, st.st_mtime_ns, st.st_size)


def handle_key(fh) -> tuple[int, int, int]:
    """:func:`stat_key` of the file an open handle holds (``os.fstat``), so a key taken from the bytes read compares with ``stat_path(path).key``."""
    return stat_key(os.fstat(fh.fileno()))


def _read_once(path: str | Path) -> tuple[bytes, tuple[int, int, int]]:
    with open(path, "rb") as fh:
        key = handle_key(fh)
        return fh.read(), key


def read_bytes_stat(path: str | Path) -> tuple[bytes, tuple[int, int, int]]:
    """Read the whole file and return ``(bytes, (inode, mtime_ns, size))``, the key taken from the open handle.

    A Windows sharing violation is retried briefly (``FILE_READ_ATTEMPTS``); on other systems one attempt is made. A missing
    file raises ``FileNotFoundError``. The key equals ``stat_path(path).key`` for the same file, so a key taken before the
    read compares with the read's.
    """
    return retry_transient(_read_once, path, attempts=dev_constants.FILE_READ_ATTEMPTS, windows_only=True)


def set_mtime_ns(path: str | Path, mtime_ns: int) -> None:
    """Set the file's modified (and access) time, so a copy carries the time of the bytes it holds. A transient refusal is
    retried, as :func:`replace_file`'s is."""
    retry_transient(os.utime, path, ns=(mtime_ns, mtime_ns))


def make_dirs(folder: str | Path) -> None:
    """Make ``folder`` and its missing parents, with the default mode; one already there is not an error."""
    os.makedirs(folder, exist_ok=True)


def make_new_dir(folder: str | Path) -> None:
    """Make ``folder`` and its missing parents; anything already at ``folder`` raises ``FileExistsError``."""
    os.makedirs(folder)


def remove_empty_dir(folder: str | Path) -> None:
    """``os.rmdir`` with the transient-failure retry: a folder that holds anything is refused, never emptied."""
    retry_transient(os.rmdir, folder)


def same_file(path: str | Path, other: str | Path) -> bool:
    """True when both are there and are one file or folder, whatever the spelling of the paths (a case-blind disk, a link)."""
    try:
        return os.path.samefile(path, other)
    except FileNotFoundError:
        return False


def same_bytes(path: str | Path, other: str | Path) -> bool:
    """True when the two files hold the same bytes, read now: :mod:`filecmp`'s cache, keyed on sizes and times, can answer
    for bytes that are not there any more on a disk with coarse times."""
    filecmp.clear_cache()
    return filecmp.cmp(path, other, shallow=False)


def is_mount(path: str | Path) -> bool:
    """True when ``path`` is a mount point, as far as ``os.path.ismount`` sees (not every bind mount)."""
    return os.path.ismount(path)


def open_read(path: str | Path):
    """Open a file for reading bytes, for a caller that streams it; the caller closes the handle.

    The open gets the read schedule of :func:`read_bytes_stat` (``FILE_READ_ATTEMPTS`` tries, Windows only; one attempt on
    other systems, where a ``PermissionError`` is a real one). A missing file raises ``FileNotFoundError`` at once; a folder raises
    ``IsADirectoryError`` on Linux and macOS (on Windows a ``PermissionError``, retried like any other).
    """
    return retry_transient(open, path, "rb", attempts=dev_constants.FILE_READ_ATTEMPTS, windows_only=True)


def safetensors_damage(path: str | Path) -> str | None:
    """What the safetensors library's own reader says is wrong with the file at ``path``, or None when it opens. It checks the
    header and the size and loads nothing. Only the reader's own error is an answer: a library that cannot be imported, too
    little memory and a file that cannot be opened raise."""
    from safetensors import SafetensorError, safe_open

    try:
        with safe_open(str(path), framework="np"):  # "np": torch is not needed to open a file
            pass
    except SafetensorError as exc:
        return str(exc)
    return None


def write_bytes_at(path: str | Path, offset: int, data: bytes) -> None:
    """Write ``data`` over the bytes at ``offset`` of a file that is there, for a caller that owns it: in place, with no temp
    file and no fsync. A transient refusal of the open is retried."""
    with retry_transient(open, path, "r+b") as fh:
        fh.seek(offset)
        fh.write(data)


def read_bytes_at(path: str | Path, offset: int, size: int) -> bytes:
    """The ``size`` bytes at ``offset`` of a file, fewer where it ends before. A transient refusal of the open is retried."""
    with retry_transient(open, path, "rb") as fh:
        fh.seek(offset)
        return fh.read(size)


def replace_file(src: str | Path, dst: str | Path) -> None:
    """``os.replace`` (a file, or a folder where the system allows it) with the transient-failure retry."""
    retry_transient(os.replace, src, dst)


def make_private(path: str | Path) -> None:
    """Best effort: ``path`` readable and writable by its owner only (0o600), for a file that holds a secret. It does nothing to
    who may read the file on Windows, where the folder's access list decides, and it never raises."""
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass


def make_writable(path: str | Path) -> None:
    """Give the owner the right to write the file or folder at ``path``, and take off macOS's locked and append-only flags. A
    symbolic link is left alone, and so is what it points to. Raises what the system raises."""
    st = os.lstat(path)
    if stat.S_ISLNK(st.st_mode):
        return
    locks = stat.UF_IMMUTABLE | stat.UF_APPEND
    if getattr(st, "st_flags", 0) & locks:
        os.chflags(path, st.st_flags & ~locks)
    os.chmod(path, stat.S_IMODE(st.st_mode) | stat.S_IWUSR)


def give_owner_access(path: str | Path) -> bool:
    """On Linux and macOS: give the owner the right to read and write the regular file at ``path`` (no link) that this
    process's user owns, the other permission bits left as they are (#838 B110). True when the mode was changed; a change the
    system refuses is not."""
    if _IS_WINDOWS:
        return False
    try:
        st = os.lstat(path)
        mode = stat.S_IMODE(st.st_mode)
        wanted = mode | stat.S_IRUSR | stat.S_IWUSR
        if not stat.S_ISREG(st.st_mode) or st.st_uid != os.getuid() or wanted == mode:
            return False
        os.chmod(path, wanted)
    except OSError:
        return False
    return True


def make_writable_tree(folder: str | Path) -> None:
    """:func:`make_writable` on ``folder`` and everything in it; links and junctions are not walked into. What the system
    refuses is passed over: the delete or write that follows says it."""
    if os.path.islink(folder) or os.path.isjunction(folder):
        return
    for root, dirs, files in os.walk(folder):  # top down, so a folder is opened up before its files
        dirs[:] = [d for d in dirs if not os.path.isjunction(os.path.join(root, d))]
        for path in (root, *(os.path.join(root, name) for name in files)):
            with suppress(OSError):
                make_writable(path)


def copy_mode(like: str | Path, folder: str | Path) -> None:
    """Give ``folder`` the permissions of the folder ``like``, its owner always keeping full use of it. Nothing when ``like`` is
    not there. Accepted edge: the group, and Windows' access lists, are not carried over."""
    st = stat_path(like)
    if st is not None:
        os.chmod(folder, st.mode | stat.S_IRWXU)


def delete_file(path: str | Path) -> None:
    """Delete a file with the transient-failure retry. A missing file is not an error; a failure that persists is raised.

    A folder is not deleted (use :func:`delete_tree`): it raises ``IsADirectoryError`` at once, on every system and without
    a retry. (``unlink`` of a folder raises ``PermissionError`` on macOS and Windows, which the retry would otherwise sleep
    through and then report as a permission problem.) A symbolic link to a folder is removed, the folder is not.
    """
    if os.path.isdir(path) and not os.path.islink(path):
        raise IsADirectoryError(f"{path} is a folder: delete_file does not delete folders (use delete_tree)")
    retry_transient(lambda: Path(path).unlink(missing_ok=True))


def _remove_tree(path: str | Path) -> None:
    if os.path.islink(path):
        raise NotADirectoryError(f"{path} is a symbolic link: delete_tree does not follow it")
    attempts = dev_constants.FILE_RETRY_ATTEMPTS
    for n in range(1, attempts + 1):
        try:
            shutil.rmtree(path)
            return
        except FileNotFoundError:
            if not os.path.lexists(path):
                return  # already gone, or removed meanwhile by another process
            # A child vanished mid-delete and the folder is still there: Python 3.12's rmtree stops at that point, so
            # carry on with what is left (#657). The error is raised if it keeps happening.
            if n == attempts:
                raise


def delete_tree(path: str | Path) -> None:
    """Delete a folder and everything in it, with the transient-failure retry.

    A missing folder is not an error; a failure that persists is raised. A file or a symbolic link is refused (an
    ``OSError``), never followed or removed, so only the folder named is deleted. A retry after a partial removal carries on
    with what is left.
    """
    retry_transient(_remove_tree, path)


def is_writable(path: str | Path) -> bool:
    """Whether this process may write ``path``; True for a path that is not there (there is nothing to be refused yet). SQLite
    opens a file it may not write as read-only and says so only at the first write, so a caller that must know looks first."""
    # SQLite deletes a side file when another connection closes, and may make it again at once: a refusal is believed only
    # when the file is there and refused once more. Two deletions within this one line would still read as a refusal.
    return os.access(path, os.W_OK) or stat_path(path) is None or os.access(path, os.W_OK)


def list_dir(folder: str | Path) -> list[str]:
    """The names of the entries in ``folder``, sorted. A missing folder is ``[]`` and is not created; any other error raises."""
    try:
        return sorted(os.listdir(folder))
    except FileNotFoundError:
        return []


class PathStat(NamedTuple):
    """One ``os.stat`` of a path: the three fields of :func:`stat_key`, whether it is a regular file or a folder, and its permission
    bits (``mode``, ``stat.S_IMODE``; 0 only on a value built by hand without it)."""

    inode: int
    mtime_ns: int
    size: int
    is_file: bool
    is_dir: bool
    mode: int = 0

    @property
    def key(self) -> tuple[int, int, int]:
        """``(inode, mtime_ns, size)``: equal to what :func:`read_bytes_stat` returns for the same, unchanged file."""
        return self[:3]


def is_link(path: str | Path) -> bool:
    """True when ``path`` itself is a symbolic link; :func:`stat_path` follows links and cannot say."""
    return os.path.islink(path)


def is_dangling_link(path: str | Path) -> bool:
    """True when ``path`` is a symbolic link whose target is gone (#838 B75): the one test of that. ``OSError`` as
    :func:`stat_path` raises it."""
    return is_link(path) and stat_path(path) is None


def stat_path(path: str | Path) -> PathStat | None:
    """One ``os.stat`` of ``path`` (symbolic links followed). A missing path is ``None``; any other ``OSError`` raises.

    The accessor for a metadata check: exists (``is not None``), size, file or folder, and a cache's currency key. The caller
    decides what to log when it raises.
    """
    try:
        st = os.stat(path)
    except FileNotFoundError:
        return None
    return PathStat(*stat_key(st), stat.S_ISREG(st.st_mode), stat.S_ISDIR(st.st_mode), stat.S_IMODE(st.st_mode))
