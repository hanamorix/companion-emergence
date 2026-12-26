"""The two backup zips, ``backups/conversations.zip`` and ``backups/uploads.zip`` (#838 spec 7.8, 7.9).

A member is named by the file's path relative to the persona folder and is compressed with bzip2. A member is added once and
never replaced. A zip is never changed in place: its members are added to a copy, each is read back right after it is written,
the copy is checked, and only then does it take the zip's place. ``add_to_zip`` leaves a zip that cannot be read, or fails its
check, byte for byte; the weekly step then makes a new one from the members that are still whole (``rebuild_zip``). A run that is asked to stop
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
from functools import partial
from itertools import chain
from pathlib import Path
from typing import BinaryIO, NamedTuple

from brain.utils.atomic_write import copy_synced, fsync_dir, fsync_file
from brain.utils.file_ops import delete_file, make_dirs, open_read, replace_file, stat_path

# What zipfile raises for a zip or a member that cannot be read (a damaged compression method or encryption flag included:
# ``LZMAError``, ``RuntimeError``; a damaged place in the list, when the list is written again: ``struct.error``; an absurd
# one, when it is sought: ``OverflowError``); a caller sees one OSError.
_ZIP_ERRORS = (zipfile.BadZipFile, zlib.error, lzma.LZMAError, struct.error, EOFError, ValueError, RuntimeError, OverflowError)
# The packed size of nothing, per method that a folder's entry can have.
_EMPTY_PACKED = {zipfile.ZIP_STORED: 0, zipfile.ZIP_DEFLATED: 2, zipfile.ZIP_BZIP2: 14}


@contextmanager
def _as_os_error(zip_path: Path) -> Iterator[None]:
    try:
        yield
    except _ZIP_ERRORS as exc:
        raise OSError(f"{zip_path} is damaged: {exc}") from exc


def _lists_all(zf: zipfile.ZipFile) -> bool:
    """Whether the list of members read holds as many as the zip's end record says. ``zipfile`` does not compare them, so a
    changed length in the list drops the members behind it without an error. A name listed twice hides another member, so
    the names are what is counted (the app never adds one twice). An empty list behind other bytes is not whole
    either: an end record that lost both its count and its size reads so. (Private names of ``zipfile``: its one reading of
    the end record, zip64 included.)"""
    if not zf.infolist() and zf.start_dir:
        return False
    end = zipfile._EndRecData(zf.fp)
    return end is None or len(zf.NameToInfo) == end[zipfile._ECD_ENTRIES_TOTAL]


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
        info = zf.getinfo(name)
        with _lzma_memory(info):
            data = zf.read(_as_written(info))
    return data if check is None or check(data) else None


def _as_written(info: zipfile.ZipInfo) -> zipfile.ZipInfo:
    """``info``; ``BadZipFile`` for an entry or header that is damaged. The app writes bzip2; a zip that somebody packed again
    by hand is read too (stored, deflate or lzma). Damaged are: no packed bytes (``zipfile`` reads that as an empty member with
    a right check number, and a run of zeros makes one); any other method (a damaged method byte can end in an error of a
    decompressor); and an entry that says it holds nothing, unless it is bzip2 with the packed size of an empty stream."""
    method = info.compress_type
    if (
        not info.compress_size
        or method not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED, zipfile.ZIP_BZIP2, zipfile.ZIP_LZMA)
        or (not info.file_size and (method, info.compress_size) != (zipfile.ZIP_BZIP2, _EMPTY_PACKED[zipfile.ZIP_BZIP2]))
    ):
        raise zipfile.BadZipFile(f"damaged entry for {info.orig_filename}")
    return info


def _folder_entry(zf: zipfile.ZipFile, info: zipfile.ZipInfo) -> bool:
    """Whether an entry of the list is a folder's, which a zip packed again by hand has and which is no member (B98): its name
    ends in "/", it says it holds nothing, its packed size is that of an empty stream of its method, and it reads (``zipfile``
    then also finds the same name in the header). Raises for one that looks so and does not read."""
    if not (
        info.orig_filename.endswith("/")
        and info.file_size == 0
        and info.CRC == 0
        and info.compress_size == _EMPTY_PACKED.get(info.compress_type)
    ):
        return False
    zf.read(info)
    return True


@contextmanager
def _lzma_memory(info: zipfile.ZipInfo) -> Iterator[None]:
    """A damaged dictionary size of an lzma member asks for more memory than there is: the member is damaged (B98). From a
    bzip2 member, which is what the app writes, a ``MemoryError`` is raised as it is, so that a real shortage drops none.

    Accepted edge (P4, B98): a real shortage while a sound lzma member of a re-packed zip is read can drop it from the new zip;
    it is then named lost unless the disk has it, and is in the old zip for 14 days."""
    try:
        yield
    except MemoryError as exc:
        if info.compress_type != zipfile.ZIP_LZMA:
            raise
        raise zipfile.BadZipFile(f"damaged entry for {info.orig_filename}") from exc


def own_name(name: str, data: bytes) -> str:
    """The name of its own under which a text is kept when ``name`` is in doubt (#838 7.9, B80): ``name`` and the text's check
    number. No conversation file is named so, so no restore offer and no daily-copy check takes it for a live file."""
    return f"{name}.{zlib.crc32(data):08x}"


def _test_member(zf: zipfile.ZipFile, info: zipfile.ZipInfo) -> None:
    """Read one member to its end, so that ``zipfile`` checks its CRC; raises for a member that cannot be read."""
    with _lzma_memory(info), zf.open(_as_written(info)) as fh:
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
                    if not _folder_entry(zf, info):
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


def _read_at(fh: BinaryIO, place: int, size: int) -> bytes:
    fh.seek(place)
    return fh.read(size)


def _header_at(fh: BinaryIO, place: int) -> tuple[zipfile.ZipInfo, int] | None:
    """The member header at ``place``, in ``zipfile``'s layout, and where its data starts; None where there is none.
    (Private names of ``zipfile``, here and in ``_unpack``.)"""
    raw = _read_at(fh, place, zipfile.sizeFileHeader)
    if len(raw) != zipfile.sizeFileHeader or not raw.startswith(zipfile.stringFileHeader):
        return None
    header = struct.unpack(zipfile.structFileHeader, raw)
    name = fh.read(header[zipfile._FH_FILENAME_LENGTH])
    info = zipfile.ZipInfo()
    info.orig_filename = name.decode("utf-8", "replace")  # the app's names are ASCII
    info.header_offset = place
    info.compress_type = header[zipfile._FH_COMPRESSION_METHOD]
    info.CRC = header[zipfile._FH_CRC]
    info.compress_size = header[zipfile._FH_COMPRESSED_SIZE]
    info.file_size = header[zipfile._FH_UNCOMPRESSED_SIZE]
    info.extra = fh.read(header[zipfile._FH_EXTRA_FIELD_LENGTH])
    info._decodeExtra(zlib.crc32(name))  # the sizes of a zip64 member
    return info, fh.tell()


def _unpack(fh: BinaryIO, start: int, info: zipfile.ZipInfo) -> bytes | None:
    """The data at ``start`` as ``zipfile``'s own reader unpacks it and tests its check number, read in pieces; None for a
    length that is not ``info.file_size``."""
    _as_written(info)
    fh.seek(start)
    data = bytearray()
    with _lzma_memory(info), zipfile.ZipExtFile(fh, "r", info) as member:
        while piece := member.read(io.DEFAULT_BUFFER_SIZE):
            data += piece
    return bytes(data) if len(data) == info.file_size else None


def _header_places(fh: BinaryIO, size: int, attempt: Callable) -> Iterator[int]:
    """Every place in the first ``size`` bytes where a member header's first bytes stand, read in pieces; a piece that does not
    read is passed over. The next one is looked for right behind the last, not where a size says, which may be wrong."""
    signature = zipfile.stringFileHeader
    for start in range(0, size, io.DEFAULT_BUFFER_SIZE):
        piece = attempt(partial(_read_at, fh, start, io.DEFAULT_BUFFER_SIZE + len(signature) - 1)) or b""
        at = piece.find(signature)
        while at >= 0:
            yield start + at
            at = piece.find(signature, at + 1)


def _look_again(
    fh: BinaryIO, size: int, missing: list[zipfile.ZipInfo], list_partial: bool, taken: set[int], attempt: Callable
) -> Iterator[tuple[int, bytes | None, zipfile.ZipInfo | None, str | None]]:
    """The members that did not read in the usual way (#838 7.9, B67), as ``(place, data or None, list entry, header's name)``:
    first by the list's own entry, whose name length says where the data starts, whatever the header says; then, when the list
    was not read whole or one is still not ``taken``, by the headers, those at the places the list names first. One result per
    entry and per header place, so that the caller can stop between two."""
    listed = {info.header_offset: info for info in missing}
    all_back = len(taken) + len(missing)  # counted, not looked up by place: a damaged entry can give another member's place
    for info in missing:
        header = attempt(partial(_header_at, fh, info.header_offset))
        name = info.orig_filename.encode("utf-8" if info.flag_bits & zipfile._MASK_UTF_FILENAME else "cp437")
        zip64 = 20 if info.file_size * 1.05 > zipfile.ZIP64_LIMIT else 0  # ``writestr``'s own rule for its extra field
        start = info.header_offset + zipfile.sizeFileHeader + len(name) + zip64
        data = attempt(partial(_unpack, fh, start, info))
        yield info.header_offset, data, info, None if header is None else header[0].orig_filename
    if not list_partial and len(taken) == all_back:
        return
    for place in chain(listed, _header_places(fh, size, attempt)):
        header = None if place in taken else attempt(partial(_header_at, fh, place))
        if header is None:
            yield place, None, None, None
        else:
            yield place, attempt(partial(_unpack, fh, header[1], header[0])), listed.get(place), header[0].orig_filename


class Rebuilt(NamedTuple):
    """What ``rebuild_zip`` made of a damaged zip."""

    held: dict[str, bool]  # per name read from the disk, as ``add_to_zip`` returns it
    lost: dict[str, int]  # the old zip's listed members that did not come back, each with the size its list gives
    list_damaged: bool  # its list could not be read, or not whole, or no member read through it
    published: bool = True  # False: a stop was asked for, and nothing was changed
    list_partial: bool = False  # not read whole: there can be members that nothing names
    came_back: int = 0  # members taken over by their list entry or their header
    header_only: tuple[str, ...] = ()  # of those, the names that no entry of the list gives
    renamed: tuple[tuple[str, str, str], ...] = ()  # (list's name, header's name, the one kept under) where the two differ
    claimed_twice: tuple[tuple[str, tuple[str, ...]], ...] = ()  # (name, the names its texts are kept under)
    folders: tuple[str, ...] = ()  # the entries passed over as folders'


class _ClaimedTwiceError(Exception):
    """Two texts claim one name, which was known only after the first was written: the new file is started once over."""

    def __init__(self, names: frozenset[str]) -> None:
        self.names = names


def rebuild_zip(
    zip_path: Path,
    sources: Iterable[tuple[str, Callable[[], bytes | None]]],
    *,
    new_bytes: Callable[[set[str]], int],
    before_swap: Callable[[Rebuilt], Path],
    name_of: Callable[[bytes, str | None, str | None], str | None],
    any_fault_is_damage: bool,
    should_stop: Callable[[], bool] | None = None,
    doubted: frozenset[str] = frozenset(),
) -> Rebuilt | None:
    """Make ``zip_path``, which is damaged, new from its members that still read and from ``sources`` (#838 spec 7.8). None, with
    nothing changed, when no damage is found in it.

    A member of the old zip is taken over with its check number. One that does not read in the usual way, or that a damaged list
    no longer names, is looked for by ``_look_again`` and taken when its check number and its size are right. Its names are the
    one of the list's entry for that place, when the entry has that check number and size, and the header's; ``name_of`` says
    which of them count.

    An entry that is a folder's (``_folder_entry``) is not taken over, is not lost and does not count when asking whether any
    member reads; the row names it. Accepted (P4, B98): a real member whose two records are damaged into that look is named
    there too and is only in the old zip, for 14 days; while no rebuild runs its bytes stay in the zip, but nothing names it
    and it is not found under its own name.

    A member that the content alone names (an upload: ``name_of(data, None, None)`` is not None) takes the name ``name_of``
    gives for the two. Any other (a conversation part) is not taken when neither name counts, and its name can be in doubt
    (B80). A member whose two names count and differ is kept under ``own_name`` of the list's and claims neither, so another
    member can still take one of them. A name that two members with different content claim goes to neither: each is kept
    under its ``own_name``. That clash shows only after the first is written, so the call starts once over with ``doubted``,
    the names found claimed twice.

    A held file or no room raises; so does another fault with an
    error number (one that may pass), unless ``any_fault_is_damage`` (the file could not be read at the last weekly run either),
    where it only loses what it keeps from being read. ``new_bytes(old names)`` is about what ``sources`` will add, for the look
    at the free space. ``before_swap`` sets the old zip aside and says so, and returns where it is kept: until then the old zip
    stays in place, and the new one that takes it holds every member the old one still gave.

    ``should_stop`` is asked before each old member, between two headers and before each source. A stop publishes nothing: the
    old zip stays (accepted, P4: that run's work is lost).

    What stays lost (P4; for good only when the original is gone too): a member whose data is damaged, and one whose header is
    damaged behind a damaged list. Two damages in one entry, or damages beside two claims of one name, can leave the row naming
    as lost a member that came back.

    Accepted (P4, B80): a text kept under a name of its own is not offered back by the app. Where its live file is gone or cannot
    be read it stays in the zip and is got out by hand, also where one of the two names was right, which includes a single
    damaged header byte with the list whole.

    Accepted (P4, B80): a name that only the list or only the header gives can be another part's, and the row can then say that
    no member is lost. By reading the code it takes two or more damages of one zip. That part's name then counts as backed up,
    so its own text is not added again from its file and is missing from the new zip; a restore offer can also write the other
    text into the part's file, if the file later cannot be read, on a yes (issue 988)."""
    should_stop = should_stop or (lambda: False)

    def unless_damage(exc: OSError) -> None:
        if held_or_full(zip_path, exc) or not (any_fault_is_damage or exc.errno in (None, errno.EINVAL)):
            raise exc

    def attempt(read: Callable):
        """``read()`` of the old zip; None where what it reads is damaged. Any other fault raises, and nothing is published."""
        try:
            with _as_os_error(zip_path):
                return read()
        except OSError as exc:
            unless_damage(exc)
            return None

    old: zipfile.ZipFile | None = None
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
    found_again: set[tuple[int, int]] = set()  # the check number and size of each member taken by entry or header
    held: dict[str, bool] = {}
    missing: list[zipfile.ZipInfo] = []  # listed, and did not read through the list
    taken: set[int] = set()  # the places whose member is in the new file
    came_back = 0
    passed = 0  # entries passed over as folders'
    folders: dict[str, None] = {}  # their names, each once
    header_only: list[str] = []
    renamed: list[tuple[str, str, str]] = []
    claims: dict[str, set[str]] = {}  # per conversation name claimed, the own names of the texts that claim it
    stopped = Rebuilt({}, {}, list_damaged, published=False)
    rebuilt = None

    def claim(name: str, data: bytes) -> str:
        """The name under which the text that claims ``name`` is kept."""
        own = own_name(name, data)
        claims.setdefault(name, set()).add(own)
        return own if name in doubted else name

    try:
        infos = [] if old is None else old.infolist()
        found = stat_path(zip_path)
        # The old zip is there already; the new one holds at most its bytes and the added ones; the kept one is a copy
        # where no hard link can be made.
        needed = 2 * (0 if found is None else found.size) + new_bytes({info.filename for info in infos})
        if shutil.disk_usage(zip_path.parent).free < needed:
            raise OSError(errno.ENOSPC, f"there is no room to make {zip_path.name} new")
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
                        if _folder_entry(old, info):
                            folders[info.orig_filename] = None
                            passed += 1
                            taken.add(info.header_offset)  # the walk over the headers takes nothing from its place
                            continue
                        with _lzma_memory(info):
                            data = old.read(_as_written(info))
                except OSError as exc:
                    unless_damage(exc)
                    missing.append(info)
                    continue
                name = info.filename if name_of(data, None, None) is not None else claim(info.filename, data)
                if name not in written:  # a damaged list can name one member twice
                    put(name, data)
                taken.add(info.header_offset)
            list_partial = list_damaged
            # A list that opens while no member reads through it is damaged too (one wrong byte in the end record).
            list_damaged = list_partial or (bool(missing) and len(missing) + passed == len(infos))
            if not (list_damaged or missing):
                return None
            listed_names = {info.filename for info in infos}
            with attempt(partial(open_read, zip_path)) or io.BytesIO() as fh:
                size = 0 if found is None else found.size
                for place, data, entry, header_name in _look_again(fh, size, missing, list_partial, taken, attempt):
                    if should_stop():
                        return stopped
                    if data is None:
                        continue
                    listed_name = None
                    # An entry names the member found at its place only when it describes it: a damaged place can be another's.
                    # One of its two numbers is enough where the header has no name that counts.
                    if entry is not None:
                        same = (entry.CRC == zlib.crc32(data)) + (entry.file_size == len(data))
                        if same == 2 or (same and name_of(data, None, header_name) is None):
                            listed_name = entry.filename
                    differ = None  # the list's and the header's name, when both count and are not the same
                    if name_of(data, None, None) is not None:
                        name = stored = name_of(data, None if listed_name in written else listed_name, header_name)
                    else:
                        counted = [
                            one for one in dict.fromkeys((listed_name, header_name)) if one and name_of(data, one, None) == one
                        ]
                        if not counted:
                            continue
                        name = counted[0]
                        if len(counted) == 2:
                            differ, stored = counted, own_name(name, data)
                        else:
                            stored = claim(name, data)
                    if stored in written:  # the same text again, or an upload's second copy: the list's come first
                        continue
                    put(stored, data)
                    found_again.add((zlib.crc32(data), len(data)))
                    taken.add(place)
                    came_back += 1
                    if differ:
                        renamed.append((*differ, stored))
                    elif not stored.endswith(own_name("", data)) and name not in listed_names:
                        header_only.append(name)
            clashed = frozenset(name for name, texts in claims.items() if len(texts) > 1)
            if not clashed <= doubted:
                raise _ClaimedTwiceError(doubted | clashed)
            lost = {
                info.filename: info.file_size
                for info in missing  # by what was found again, not by place
                if info.filename not in written and (info.CRC, info.file_size) not in found_again
            }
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
        rebuilt = Rebuilt(
            held,
            lost,
            list_damaged,
            list_partial=list_partial,
            came_back=came_back,
            header_only=tuple(header_only),
            renamed=tuple(renamed),
            claimed_twice=tuple((name, tuple(sorted(claims[name]))) for name in sorted(clashed)),
            folders=tuple(folders),
        )
        kept = before_swap(rebuilt)
        try:
            replace_file(staged, zip_path)  # atomic-write: ok -- publishes the finished, checked zip by rename
        except OSError:
            if stat_path(zip_path) is None:
                replace_file(kept, zip_path)  # atomic-write: ok -- the moved zip goes back to its place
            else:
                delete_file(kept)  # a second name of the zip, which stays
            raise
    except _ClaimedTwiceError as clash:
        doubted = clash.names
    finally:
        if old is not None:
            old.close()
        # With the zip's place empty the new file is the newest there is: ``take_over_staged`` puts it there.
        if stat_path(zip_path) is not None:
            with suppress(OSError):
                delete_file(staged)
    if rebuilt is None:  # a name was found claimed twice; no source has been read yet
        return rebuild_zip(
            zip_path,
            sources,
            new_bytes=new_bytes,
            before_swap=before_swap,
            name_of=name_of,
            any_fault_is_damage=any_fault_is_damage,
            should_stop=should_stop,
            doubted=doubted,
        )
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
