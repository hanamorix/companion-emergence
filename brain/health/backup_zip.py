"""The two backup zips, ``backups/conversations.zip`` and ``backups/uploads.zip`` (#838 spec 7.8, 7.9).

A member is named by the file's path relative to the persona folder and is compressed with bzip2. A member is added once and
never replaced. A zip is never changed in place: its members are added to a copy, each is read back right after it is written,
the copy is checked, and only then does it take the zip's place. ``add_to_zip`` leaves a zip that cannot be read, or fails its
check, byte for byte; the weekly step then makes a new one from what still reads (``rebuild_zip``). A run that is asked to stop
between two files publishes what it has; the next one adds the rest.
"""

from __future__ import annotations

import errno
import io
import lzma
import os
import shutil
import struct
import zipfile
import zlib
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import NamedTuple

from brain.utils.atomic_write import copy_synced, fsync_dir, fsync_file
from brain.utils.file_ops import delete_file, make_dirs, open_read, replace_file, stat_path

# What zipfile raises for a zip or a member that cannot be read (a damaged compression method or encryption flag included:
# ``LZMAError``, ``RuntimeError``; a damaged place in the list, when the list is written again: ``struct.error``); a caller
# sees one OSError.
_ZIP_ERRORS = (zipfile.BadZipFile, zlib.error, lzma.LZMAError, struct.error, EOFError, ValueError, RuntimeError)


@contextmanager
def _as_os_error(zip_path: Path) -> Iterator[None]:
    try:
        yield
    except _ZIP_ERRORS as exc:
        raise OSError(f"{zip_path} is damaged: {exc}") from exc


def _lists_all(zf: zipfile.ZipFile) -> bool:
    """Whether the list of members read holds as many as the zip's end record says. ``zipfile`` does not compare them, so a
    changed length in the list drops the members behind it without an error. (Private names of ``zipfile``: its one reading of
    the end record, zip64 included.)"""
    end = zipfile._EndRecData(zf.fp)
    return end is None or len(zf.infolist()) == end[zipfile._ECD_ENTRIES_TOTAL]


def _open(zip_path: Path) -> zipfile.ZipFile:
    """``zip_path`` open for reading; ``BadZipFile`` for one whose list of members is shorter than it says."""
    zf = zipfile.ZipFile(zip_path)
    if not _lists_all(zf):
        zf.close()
        raise zipfile.BadZipFile("its list of members is not whole")
    return zf


def member_names(zip_path: Path) -> set[str]:
    """The members of ``zip_path`` (none for a missing zip). ``OSError`` for a zip that cannot be read."""
    if stat_path(zip_path) is None:
        return set()
    with _as_os_error(zip_path), _open(zip_path) as zf:
        return set(zf.namelist())


def read_member(zip_path: Path, name: str, check: Callable[[bytes], bool] | None = None) -> bytes | None:
    """The one function that takes a member out of a backup zip and checks it: its CRC (by ``zipfile``), then ``check``.

    None when there is no zip, no such member, or the member fails ``check``. ``OSError`` when the zip or the member cannot be read."""
    if stat_path(zip_path) is None:
        return None
    with _as_os_error(zip_path), zipfile.ZipFile(zip_path) as zf:
        if name not in zf.namelist():
            return None
        data = zf.read(name)
    return data if check is None or check(data) else None


def _test_member(zf: zipfile.ZipFile, info: zipfile.ZipInfo) -> None:
    """Read one member to its end, so that ``zipfile`` checks its CRC; raises for a member that cannot be read."""
    with zf.open(info) as fh:
        while fh.read(io.DEFAULT_BUFFER_SIZE):
            pass


def _entry(info: zipfile.ZipInfo) -> tuple[str, int, int, int, int]:
    """What a zip's list of members says about one member: its name, check number, place and sizes."""
    return info.filename, info.CRC, info.header_offset, info.compress_size, info.file_size


def _same_start(one: Path, other: Path, length: int) -> bool:
    """Whether the first ``length`` bytes of two files are equal, read in pieces."""
    with open_read(one) as first, open_read(other) as second:
        while length > 0:
            size = min(length, io.DEFAULT_BUFFER_SIZE)
            piece = first.read(size)
            if len(piece) != size or piece != second.read(size):
                return False
            length -= size
    return True


def add_to_zip(
    zip_path: Path,
    sources: Iterable[tuple[str, Callable[[], bytes | None]]],
    *,
    should_stop: Callable[[], bool] | None = None,
) -> dict[str, bool]:
    """Add each ``(name, read)`` of ``sources`` whose name the zip lacks; ``read`` gives the bytes, or None to leave it out.

    Returns, per name read: True when the zip now holds exactly those bytes (added, or already there and read back with a
    matching CRC), False when it holds different bytes under that name (neither replaced nor removed). One file's bytes are
    held at a time. ``OSError`` when the zip cannot be read or written; the zip is then as it was.

    ``should_stop`` is asked before each file, between two pieces of the copy of the old zip and once after it, and before
    each old member is tested. A stop
    between two files publishes what was added, after the quick check alone (the old bytes up to the list of members are the
    same, and the new list names every old member and every added one as written); one during the copy publishes nothing. A
    run that is not stopped also tests every old member. No unfinished copy is left by an error or a stop.

    Accepted edge (P4): a computer switched off, or an app killed, in the middle of a run loses that run's work, because
    nothing is published before the end or a stop. If every run ended that way, there would never be a backup of the uploads.
    The uploads themselves are not touched."""
    should_stop = should_stop or (lambda: False)
    held: dict[str, bool] = {}
    existing: dict[str, int] = {}
    listed: list[tuple[str, int, int, int, int]] = []  # what the new zip's list of members has to say
    old_length = 0  # where the old zip's list of members begins: the bytes before it are its members
    staged = zip_path.with_name(f"{zip_path.name}.next")
    unfinished = False  # whether `staged` was begun and has not taken the zip's place
    stopped = False
    try:
        with _as_os_error(zip_path):
            if stat_path(zip_path) is not None:
                # Read mode first: append mode takes a file that is no zip and writes a new archive behind it.
                with _open(zip_path) as zf:
                    existing = {info.filename: info.CRC for info in zf.infolist()}
                    listed = [_entry(info) for info in zf.infolist()]
                    old_length = zf.start_dir
            added: list[str] = []
            out: zipfile.ZipFile | None = None
            try:
                for name, read in sources:
                    if should_stop():
                        stopped = True
                        break
                    data = read()
                    if data is None:
                        continue
                    if name in existing:
                        held[name] = existing[name] == zlib.crc32(data) and read_member(zip_path, name) is not None
                        continue
                    if out is None:
                        make_dirs(zip_path.parent)
                        unfinished = True
                        if existing:
                            copied = copy_synced(zip_path, staged, should_stop=should_stop)
                            if not copied and stat_path(zip_path) is None:
                                raise OSError(f"{zip_path} is gone")
                            if not copied or should_stop():
                                return held
                        out = zipfile.ZipFile(staged, "a" if existing else "w", compression=zipfile.ZIP_BZIP2)
                    out.writestr(name, data)
                    written = out.getinfo(name)
                    _test_member(out, written)
                    listed.append(_entry(written))
                    added.append(name)
            finally:
                if out is not None:
                    out.close()
            if out is None:
                return held
            with zipfile.ZipFile(staged) as zf:
                if [_entry(info) for info in zf.infolist()] != listed or (
                    existing and not _same_start(zip_path, staged, old_length)
                ):
                    raise OSError(f"{staged} failed its check; {zip_path.name} is left as it was")
                for info in zf.infolist():
                    if info.filename not in existing:
                        continue
                    if stopped or should_stop():
                        break  # the quick check above is all that is left
                    _test_member(zf, info)
        fsync_file(staged)
        replace_file(staged, zip_path)  # atomic-write: ok -- publishes the finished, checked zip by rename
        unfinished = False
    finally:
        if unfinished:
            with suppress(OSError):  # the error that ended the run is the one raised
                delete_file(staged)
    fsync_dir(zip_path.parent)  # the loose copies are deleted next
    return held | dict.fromkeys(added, True)


# A held file, or no room: nothing is changed and the run is tried again as it is (spec 7.8).
_HELD_OR_FULL = (errno.EBUSY, errno.ETXTBSY, errno.EAGAIN, errno.ENOSPC, getattr(errno, "EDQUOT", errno.ENOSPC))


def held_or_full(path: Path, exc: OSError) -> bool:
    """Whether ``exc``, met on ``path``, says that another program holds the file or that there is no room."""
    winerror = getattr(exc, "winerror", None)
    if winerror in (32, 33) or exc.errno in _HELD_OR_FULL:
        return True
    # Windows gives a sharing violation met by an open or a read as a bare PermissionError, as it gives missing rights.
    # Accepted edge (#838, a failing disk): its C runtime can give a read error of the disk the same way (not seen here), which
    # is then taken for a held file: the zip stays as it is and is not made new.
    return os.name == "nt" and isinstance(exc, PermissionError) and winerror is None and not _access_denied(path)


def _access_denied(path: Path) -> bool:
    """Whether Windows says that the rights to read ``path`` are missing (error 5), asked with full sharing."""
    import _winapi

    try:
        handle = _winapi.CreateFile(str(path), 0x80000000, 7, 0, 3, 0, 0)  # GENERIC_READ, shared for all, OPEN_EXISTING
    except OSError as exc:
        return exc.winerror == 5
    _winapi.CloseHandle(handle)
    return False


class Rebuilt(NamedTuple):
    """What ``rebuild_zip`` made of a damaged zip."""

    held: dict[str, bool]  # per name read from the disk, as ``add_to_zip`` returns it
    lost: dict[str, int]  # the old zip's listed members that no longer read, each with the size its list gives
    list_damaged: bool  # its list could not be read, or not whole: what only it held is not known
    published: bool = True  # False: a stop was asked for, and nothing was changed


def rebuild_zip(
    zip_path: Path,
    sources: Iterable[tuple[str, Callable[[], bytes | None]]],
    *,
    new_bytes: Callable[[set[str]], int],
    before_swap: Callable[[Rebuilt], Path],
    any_fault_is_damage: bool,
    should_stop: Callable[[], bool] | None = None,
) -> Rebuilt | None:
    """Make ``zip_path``, which is damaged, new from its members that still read and from ``sources`` (#838 spec 7.8). None, with
    nothing changed, when no damage is found in it.

    A member of the old zip is taken over with its check number. A held file or no room raises; so does another fault with an
    error number (one that may pass), unless ``any_fault_is_damage`` (the file could not be read at the last weekly run either),
    where it only loses what it keeps from being read. ``new_bytes(old names)`` is about what ``sources`` will add, for the look
    at the free space. ``before_swap`` sets the old zip aside and says so, and returns where it is kept: until then the old zip
    stays in place, and the new one that takes it holds every member the old one still gave.

    ``should_stop`` is asked before each old member and each source. A stop publishes nothing: the old zip stays (accepted,
    P4: that run's work is lost)."""
    should_stop = should_stop or (lambda: False)

    def unless_damage(exc: OSError) -> None:
        if held_or_full(zip_path, exc) or not (any_fault_is_damage or exc.errno in (None, errno.EINVAL)):
            raise exc

    old: zipfile.ZipFile | None = None
    # Accepted edge (#838 B59, 7.9): members with whole data behind a damaged list are not searched for; what only they held is
    # lost from the backup, and the old zip is kept 14 days. An upload on the disk goes into the new zip here; a conversation
    # whose file is on the disk comes back with a later daily copy and weekly run.
    list_damaged = False
    try:
        with _as_os_error(zip_path):
            old = zipfile.ZipFile(zip_path)
            list_damaged = not _lists_all(old)
    except OSError as exc:
        unless_damage(exc)
        list_damaged = True
    staged = zip_path.with_name(f"{zip_path.name}.next")
    written: dict[str, int] = {}
    held: dict[str, bool] = {}
    lost: dict[str, int] = {}
    stopped = Rebuilt({}, {}, list_damaged, published=False)
    try:
        infos = [] if old is None else old.infolist()
        found = stat_path(zip_path)
        # The old zip is there already; the new one holds at most its bytes and the added ones; the kept one is a copy
        # where no hard link can be made.
        needed = 2 * (0 if found is None else found.size) + new_bytes({info.filename for info in infos})
        if shutil.disk_usage(zip_path.parent).free < needed:
            raise OSError(errno.ENOSPC, f"no room to make {zip_path.name} new")
        with zipfile.ZipFile(staged, "w", compression=zipfile.ZIP_BZIP2) as out:

            def put(name: str, data: bytes) -> None:
                out.writestr(name, data)
                with _as_os_error(staged):
                    _test_member(out, out.getinfo(name))
                written[name] = zlib.crc32(data)

            for info in infos:
                if should_stop():
                    return stopped
                try:
                    with _as_os_error(zip_path):
                        data = old.read(info)
                except OSError as exc:
                    unless_damage(exc)
                    lost[info.filename] = info.file_size
                    continue
                put(info.filename, data)
            if not (list_damaged or lost):
                return None
            for name, read in sources:
                if should_stop():
                    return stopped
                data = read()
                if data is None:
                    continue
                if name not in written:
                    put(name, data)
                held[name] = written[name] == zlib.crc32(data)
        with _as_os_error(staged), zipfile.ZipFile(staged) as zf:
            if [(info.filename, info.CRC) for info in zf.infolist()] != list(written.items()):
                raise OSError(f"{staged} failed its check; {zip_path.name} is left as it was")
        fsync_file(staged)
        if old is not None:
            old.close()  # Windows renames no open file
        rebuilt = Rebuilt(held, lost, list_damaged)
        kept = before_swap(rebuilt)
        try:
            replace_file(staged, zip_path)  # atomic-write: ok -- publishes the finished, checked zip by rename
        except OSError:
            if stat_path(zip_path) is None:
                replace_file(kept, zip_path)  # atomic-write: ok -- the moved zip goes back to its place
            else:
                delete_file(kept)  # a second name of the zip, which stays
            raise
    finally:
        if old is not None:
            old.close()
        # With the zip's place empty the new file is the newest there is: ``take_over_staged`` puts it there.
        if stat_path(zip_path) is not None:
            with suppress(OSError):
                delete_file(staged)
    fsync_dir(zip_path.parent)
    return rebuilt


def take_over_staged(zip_path: Path) -> None:
    """A run that was killed after it had moved the old zip aside (no hard links there) left the new one beside an empty place:
    put it there. An unfinished one has no list of members and is left to be written over."""
    staged = zip_path.with_name(f"{zip_path.name}.next")
    if stat_path(zip_path) is not None or stat_path(staged) is None:
        return
    try:
        member_names(staged)
    except OSError:
        return
    replace_file(staged, zip_path)  # atomic-write: ok -- the checked zip of the killed run takes its place
