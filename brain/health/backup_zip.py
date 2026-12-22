"""The two backup zips, ``backups/conversations.zip`` and ``backups/uploads.zip`` (#838 spec 7.8, 7.9).

A member is named by the file's path relative to the persona folder and is compressed with bzip2. A member is added once and
never replaced. A zip is never changed in place: its members are added to a copy, the copy is tested, and only then does it
take the zip's place. A zip that cannot be read, or fails its test, is left byte for byte.
"""

from __future__ import annotations

import lzma
import zipfile
import zlib
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager, suppress
from pathlib import Path

from brain.utils.atomic_write import copy_synced, fsync_dir, fsync_file
from brain.utils.file_ops import delete_file, make_dirs, replace_file, stat_path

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


def add_to_zip(
    zip_path: Path,
    sources: Iterable[tuple[str, Callable[[], bytes | None]]],
    *,
    should_stop: Callable[[], bool] | None = None,
) -> dict[str, bool]:
    """Add each ``(name, read)`` of ``sources`` whose name the zip lacks; ``read`` gives the bytes, or None to leave it out.

    Returns, per name read: True when the zip now holds exactly those bytes (added, or already there and read back with a
    matching CRC), False when it holds different bytes under that name (neither replaced nor removed). One file's bytes are
    held at a time. ``OSError`` when the zip cannot be read or written. ``should_stop`` is asked before each file; a stop
    returns ``{}``. After an error or a stop the zip is as it was and no unfinished copy of it is left."""
    held: dict[str, bool] = {}
    existing: dict[str, int] = {}
    staged = zip_path.with_name(f"{zip_path.name}.next")
    unfinished = False  # whether `staged` was begun and has not taken the zip's place
    try:
        with _as_os_error(zip_path):
            if stat_path(zip_path) is not None:
                # Read mode first: append mode takes a file that is no zip and writes a new archive behind it.
                with zipfile.ZipFile(zip_path) as zf:
                    existing = {info.filename: info.CRC for info in zf.infolist()}
            added: dict[str, int] = {}
            out: zipfile.ZipFile | None = None
            try:
                for name, read in sources:
                    if should_stop is not None and should_stop():
                        return {}
                    data = read()
                    if data is None:
                        continue
                    crc = zlib.crc32(data)
                    if name in existing:
                        held[name] = existing[name] == crc and read_member(zip_path, name) is not None
                        continue
                    if out is None:
                        make_dirs(zip_path.parent)
                        unfinished = True
                        if existing:
                            copy_synced(zip_path, staged)
                        out = zipfile.ZipFile(staged, "a" if existing else "w", compression=zipfile.ZIP_BZIP2)
                    out.writestr(name, data)
                    added[name] = crc
            finally:
                if out is not None:
                    out.close()
            if out is None:
                return held
            with zipfile.ZipFile(staged) as zf:
                bad = zf.testzip()
                names = {info.filename: info.CRC for info in zf.infolist()}
            if bad is not None or any(names.get(name) != crc for name, crc in {**existing, **added}.items()):
                raise OSError(f"{staged} failed its test (member {bad}); {zip_path.name} is left as it was")
        fsync_file(staged)
        replace_file(staged, zip_path)  # atomic-write: ok -- publishes the finished, tested zip by rename
        unfinished = False
    finally:
        if unfinished:
            with suppress(OSError):  # the error that ended the run is the one raised
                delete_file(staged)
    fsync_dir(zip_path.parent)  # the loose copies are deleted next
    return held | dict.fromkeys(added, True)
