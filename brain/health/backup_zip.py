"""The two backup zips, ``backups/conversations.zip`` and ``backups/uploads.zip`` (#838 spec 7.8, 7.9).

A member is named by the file's path relative to the persona folder and is compressed with bzip2. A member is added once and
never replaced. A zip is never changed in place: its members are added to a copy, each is read back right after it is written,
the copy is checked, and only then does it take the zip's place. A zip that cannot be read, or fails its check, is left byte
for byte. A run that is asked to stop between two files publishes what it has; the next one adds the rest.
"""

from __future__ import annotations

import io
import lzma
import zipfile
import zlib
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager, suppress
from pathlib import Path

from brain.utils.atomic_write import copy_synced, fsync_dir, fsync_file
from brain.utils.file_ops import delete_file, make_dirs, open_read, replace_file, stat_path

# What zipfile raises for a zip or a member that cannot be read (a damaged compression method or encryption flag included:
# ``LZMAError``, ``RuntimeError``); a caller sees one OSError.
_ZIP_ERRORS = (zipfile.BadZipFile, zlib.error, lzma.LZMAError, EOFError, ValueError, RuntimeError)


@contextmanager
def _as_os_error(zip_path: Path) -> Iterator[None]:
    try:
        yield
    except _ZIP_ERRORS as exc:
        raise OSError(f"{zip_path} is damaged: {exc}") from exc


def member_names(zip_path: Path) -> set[str]:
    """The members of ``zip_path`` (none for a missing zip). ``OSError`` for a zip that cannot be read."""
    if stat_path(zip_path) is None:
        return set()
    with _as_os_error(zip_path), zipfile.ZipFile(zip_path) as zf:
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
                with zipfile.ZipFile(zip_path) as zf:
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
