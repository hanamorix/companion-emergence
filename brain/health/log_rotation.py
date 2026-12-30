"""Rotation primitives for JSONL audit logs.

Four policies, each a function over a single log path. Every one of them runs under
``file_lock(log_path)``, the lock every appender of these logs takes (``append_jsonl``), so a row
appended while a rotation runs waits for it instead of being truncated or rewritten away (#476).
The size is re-checked under the lock, since a peer may have rotated while this one waited:

* :func:`rotate_rolling_size` — size-capped rolling archive. Once the active
  log crosses ``max_bytes`` it is gzipped to ``.1.gz`` (written first, to a staging
  file), and older archives shift up (``.1.gz`` → ``.2.gz`` → ...). The oldest
  beyond ``archive_keep`` is dropped. Used for noisy logs where deep
  history doesn't carry per-line value (heartbeats, dreams,
  emotion_growth).

* :func:`rotate_age_archive_yearly` — splits a log's entries by the year
  in their ``at`` field. Cold years are archived to ``<stem>.<year>.jsonl.gz``;
  the current year stays in active. Archives are kept forever — the
  soul-audit case where every decision must remain reachable. The one read of
  such an archive (:func:`read_year_archive`), its repair when it is damaged
  (a stream that does not decompress, a bad line; #838 spec 9.1) and the walk of
  the archives (:func:`year_archives`) live here beside the writer.

* :func:`rotate_single_backup` — size-capped, one ``.1`` backup (the MCP tool audit log).

* :func:`trim_jsonl_by_age` — drops rows older than a cutoff (the chat tick log).

The rolling-size and yearly functions:

* Are no-ops when the log file doesn't exist (idempotent fresh-install).
* Open files via streaming iteration so memory stays bounded regardless
  of log size.
* Leave the active log intact on partial failure — the alternative is
  silently losing audit data.

Spec and plan: the 2026-05-11 JSONL log-retention design and plan, never committed and lost (#797).
"""

from __future__ import annotations

import errno
import gzip
import io
import logging
import re
import shutil
import zlib
from collections import deque
from collections.abc import Callable, Hashable, Iterator, Sequence
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import dataclass
from datetime import UTC, datetime
from operator import itemgetter
from pathlib import Path
from typing import NamedTuple

from brain.health.anomaly import BrainAnomaly
from brain.health.json_io import (
    JsonFileError,
    Recovery,
    _backups,
    _heal_guard,
    iter_jsonl_raw,
    keep_lines_aside,
    write_jsonl,
)
from brain.health.jsonl_reader import classify_line
from brain.health.report import report_anomaly, report_io_fault
from brain.utils.atomic_write import BadContentError, fsync_dir, save_bytes_atomic
from brain.utils.damaged_files import (
    KeepAside,
    is_fail_closed_jsonl,
    keep_aside_decision,
    link_aside,
)
from brain.utils.file_lock import file_lock
from brain.utils.file_ops import list_dir, replace_file, stat_path
from brain.utils.log_throttle import warn_throttled
from brain.utils.time import _filename_safe_timestamp, lenient_utc

logger = logging.getLogger(__name__)


@contextmanager
def _append_lock(log_path: Path) -> Iterator[None]:
    """Hold the appenders' lock for ``log_path``; a filesystem that refuses the lock degrades to unlocked.

    Skipping rotation because the lock call raised (some network mounts) would let the log grow
    without bound, and the worst case without the lock is the pre-#357 race, so proceed with a
    warning, as ``append_jsonl`` does.
    """
    with ExitStack() as held:
        try:
            held.enter_context(file_lock(log_path))
        except OSError as exc:
            logger.warning("log lock unavailable for %s, rotating without a lock: %s", log_path.name, exc)
        yield


# ---------------------------------------------------------------------------
# Rolling-size rotation
# ---------------------------------------------------------------------------


def rotate_rolling_size(
    log_path: Path,
    max_bytes: int,
    archive_keep: int,
    *,
    lock_held: bool = False,
) -> Path | None:
    """Rotate ``log_path`` to a gzipped archive if it exceeds ``max_bytes``.

    Returns the path of the new ``.1.gz`` archive on rotation, or ``None``
    if no rotation was needed (file missing or below cap).

    Algorithm (#499: the new archive is written before anything is moved or evicted):

    1. Stat the file. Below cap → no-op.
    2. Gzip the active log into memory and write it to the staging file ``<log>.next.gz`` through the shared atomic
       writer. If that fails, nothing else has been touched.
    3. Move the existing archives up into the first empty slot (``.N.gz`` → ``.(N+1).gz``; the move into the last
       slot overwrites the oldest beyond ``archive_keep``, which is the normal eviction).
    4. Publish the staging file as ``.1.gz``.
    5. fsync the directory so the archive is crash-durable, then truncate the active log to zero bytes (writers
       reopen per append, so this is safe).

    ``lock_held=True`` is for a caller that already holds ``file_lock(log_path)`` for its own
    rotate-then-append step (``parse_failures``): the lock is not reentrant, so taking it again
    would block forever. The default takes the lock itself.

    If any of steps 2 to 4 fails (or the process is killed there), the active log is left untouched, no retained
    archive is lost beyond the one normal eviction, and the exception propagates. Better to fail the rotation than
    to lose audit data; the next tick will retry.
    """
    if not _over(log_path, max_bytes):
        return None
    with nullcontext() if lock_held else _append_lock(log_path):
        # A peer rotator, or the same tick on another process, may have rotated while this one waited.
        if not _over(log_path, max_bytes):
            return None
        return _rotate_rolling_locked(log_path, archive_keep)


def _over(log_path: Path, max_bytes: int) -> bool:
    try:
        return log_path.stat().st_size >= max_bytes
    except FileNotFoundError:
        return False


def _rotate_rolling_locked(log_path: Path, archive_keep: int) -> Path:
    """Archive the active log as ``.1.gz``, losing no retained archive and no log row if anything goes wrong (#499).

    The new archive is written FIRST, to the staging file ``<log>.next.gz``; only when that write succeeded are the
    old archives moved up, so a full disk or a permission error can no longer cost an archive. The move is
    gap-aware and re-runnable: it fills the first empty slot instead of assuming ``.1`` is the one to free, and the
    oldest archive is evicted only by being overwritten by the move that replaces it (never by an explicit delete),
    so the archives plus the staging file never fall below ``archive_keep`` after the one normal eviction. A failed
    or killed publish leaves ``.1`` empty and the next rotation just publishes again; a stale staging file is
    rewritten (its rows are a prefix of the still-untruncated log). The active log is truncated last. The one window
    left (a kill between the publish and the truncation archives those rows twice on the next rotation) is the one
    this code has always had.
    """
    new_archive = _archive_path(log_path, 1)
    staging = log_path.with_name(log_path.name + ".next.gz")

    # 1. Compress the active log into memory (read as a stream; the buffer holds the compressed result only).
    buf = io.BytesIO()
    with log_path.open("rb") as src, gzip.open(buf, "wb") as gz:
        shutil.copyfileobj(src, gz)
    data = buf.getvalue()

    # 2. Write the staging file through the shared atomic writer. Nothing else is touched unless this succeeds.
    try:
        save_bytes_atomic(staging, data)
    except OSError as exc:
        if exc.errno != errno.ENOSPC or not all(_archive_path(log_path, n).exists() for n in range(1, archive_keep + 1)):
            raise
        # A full disk with every slot occupied: free the ONE archive a successful rotation would evict anyway, then
        # try once more. Never more than this per rotation; after it a slot is empty, so a later failing rotation
        # evicts nothing.
        logger.warning("rotating %s: disk full; evicting the oldest archive to make room", log_path.name)
        _archive_path(log_path, archive_keep).unlink(missing_ok=True)
        save_bytes_atomic(staging, data)

    # 3. Move the archives up into the first empty slot (all slots occupied: the move into the last slot overwrites,
    #    and so evicts, the oldest).
    first_empty = next(
        (n for n in range(1, archive_keep + 1) if not _archive_path(log_path, n).exists()), archive_keep + 1
    )
    for i in range(min(first_empty, archive_keep) - 1, 0, -1):
        replace_file(_archive_path(log_path, i), _archive_path(log_path, i + 1))  # atomic-write: ok -- the rotation's shift is a plain rename of a finished archive up one slot, not a write

    # 4. Publish the staged archive as .1.gz.
    replace_file(staging, new_archive)  # atomic-write: ok -- publishes the finished, fsynced staging file by rename (the write above went through the shared writer)

    # 5. Make the archive crash-durable (the shift and the publish are renames), THEN truncate the active log, so a
    #    power cut cannot leave the log emptied and the archive's directory entry not yet on disk.
    fsync_dir(log_path.parent)
    # 6. Truncate the active log. Appenders wait on the lock held here, so nothing is truncated away.
    rotated_bytes = log_path.stat().st_size  # before the truncation: the size that went into the archive
    log_path.write_bytes(b"")

    logger.info("rotated %s (%d bytes) -> %s", log_path.name, rotated_bytes, new_archive.name)
    return new_archive


def _archive_path(log_path: Path, n: int) -> Path:
    """Return the ``.N.gz`` archive path for a log."""
    return log_path.with_suffix(log_path.suffix + f".{n}.gz")


# ---------------------------------------------------------------------------
# Yearly-archive rotation
# ---------------------------------------------------------------------------


def rotate_age_archive_yearly(
    log_path: Path,
    now: datetime | None = None,
    timestamp_field: str = "at",
    persona_dir: Path | None = None,
    keep: Callable[[dict], bool] | None = None,
) -> list[Path]:
    """Split ``log_path`` by year; archive cold years to ``.YYYY.jsonl.gz``.

    Returns the list of newly-written archive paths. Empty if the log is
    missing or contains only current-year entries.

    An older entry for which ``keep`` is true stays in the active log, until a
    later call finds it is not (#935).

    ``timestamp_field`` is the entry key holding an ISO 8601 timestamp.
    Defaults to ``"at"`` (the convention used by the supervisor's tick
    events); soul_audit uses ``"ts"`` so callers must pass that.

    Malformed lines are warned about — the rotation must never abort on one
    bad row — and handled as the JSONL pass handles them (``decide_lines``,
    #838 4.2): the readable records of a NUL-damaged line are recovered, and
    the original bytes of every line removed or replaced are kept aside before
    the active log is rewritten (``keep_lines_aside``); if that fails the
    rotation stops and the log is left alone. A line the parser cannot load
    stays in the active log of a fail-closed file (#646, S75). Lines without the timestamp field are bucketed
    with the current year (treated as undated → kept in active).

    The active log is rewritten to contain only current-year entries and those ``keep`` holds back.
    Cold-year entries become gzipped archives at
    ``<stem>.<year>.jsonl.gz`` (e.g. ``soul_audit.2024.jsonl.gz``).

    Idempotent: if all cold years were already archived in a previous
    tick, this call is a no-op.

    ``persona_dir`` is the persona folder that holds the log (#838 9.1): a damaged year archive met by the merge is repaired
    and kept aside under it. With none, a damaged archive is not repaired and the merge raises, leaving the log alone.
    """
    if not log_path.exists():
        return []

    now = now or datetime.now(UTC)
    # Read, archive and rewrite under the appenders' lock: a row appended between the read and
    # the rewrite would otherwise be replaced away (#476).
    with _append_lock(log_path):
        return _rotate_yearly_locked(log_path, now, timestamp_field, persona_dir, keep)


def _rotate_yearly_locked(
    log_path: Path,
    now: datetime,
    timestamp_field: str,
    persona_dir: Path | None,
    keep: Callable[[dict], bool] | None,
) -> list[Path]:
    current_year = now.year

    # Bucket entries by year. We read the whole file once into year buckets;
    # for soul_audit (low volume) this is fine, and the alternative
    # (multi-pass) is more complex than the file is worth.
    from brain.health.jsonl_nul_repair import decide_lines  # lazy: that module imports this one

    by_year: dict[int, list[str]] = {}
    # RAISE: the active log is rewritten below from what was read, so a failed read must stop the
    # rotation (and leave the log alone), never rewrite it with only the prefix. The line text is kept
    # exactly as read.
    lines = iter_jsonl_raw(log_path, recover=Recovery.RAISE, bad_lines=True, persona_dir=persona_dir)
    # The pass's own line handling (#838 4.2, S75): the readable records of a NUL-damaged line take its place, and a line the
    # parser cannot load stays in a fail-closed file.
    plan = decide_lines([(line, entry is not None) for line, entry in lines], is_fail_closed_jsonl((log_path.name,)))
    for line in plan.out:
        entry = classify_line(line).data  # None: a line left in place, which stays in the active log
        year = current_year if entry is None else _entry_year(entry, timestamp_field, fallback=current_year)
        if year < current_year and keep is not None and keep(entry):  # a cold year, so the line has an entry
            year = current_year
        by_year.setdefault(year, []).append(line)

    cold_years = sorted(y for y in by_year if y < current_year)
    if not cold_years:
        return []

    # The rewrite below drops or replaces the damaged lines, so their bytes are kept aside first (#838 4.1). Both audit logs
    # sit at the persona root.
    keep_lines_aside(log_path, persona_dir or log_path.parent, plan.kept)

    # Write each cold-year archive atomically; one that already exists is merged into, never replaced.
    new_archives: list[Path] = []
    for year in cold_years:
        archive_path = log_path.parent / f"{log_path.stem}.{year}{log_path.suffix}.gz"
        _merge_into_year_archive(archive_path, by_year[year], persona_dir=persona_dir)
        new_archives.append(archive_path)

    # Rewrite the active log with only current-year (+ future, defensive)
    # entries. We do this atomically via a tmp file so a crash mid-write
    # can't lose entries.
    keep_years = sorted(y for y in by_year if y >= current_year)
    kept = "".join(raw + "\n" for year in keep_years for raw in by_year[year])
    write_jsonl(log_path, kept.encode("utf-8"), fsync=False)

    logger.info(
        "yearly-archived %s for years %s -> %d new archive(s)",
        log_path.name,
        cold_years,
        len(new_archives),
    )
    return new_archives


# ---------------------------------------------------------------------------
# Yearly archives: the one read and the repair (#838 spec 9.1, A-28)
# ---------------------------------------------------------------------------

# Anchored with `fullmatch`: `<archive>.bak1`, `x.jsonl.1.gz` and `x.jsonl` are not year archives (the JSONL pass walks by this name).
_YEAR_ARCHIVE = re.compile(r"(.+)\.(\d{4})\.jsonl\.gz")
# What a gzip stream that does not decompress raises (spec 2.2). `gzip.BadGzipFile` subclasses `OSError`, so the test is by type:
# any other `OSError` is an I/O fault and is not damage (2.3).
_STREAM_ERRORS = (EOFError, gzip.BadGzipFile, zlib.error)
# A reader whose repair raised an OSError remembers the archive's (size, mtime_ns) and does not try again until it changes.
_REPAIR_FAILED: dict[str, tuple[int, int]] = {}


class ArchiveRead(NamedTuple):
    """What :func:`read_year_archive` found: the good lines as ``(text, record)`` in order, and whether the archive was damaged
    (a stream that does not decompress, or a bad line) when it was first read, whether or not it was then repaired."""

    rows: list[tuple[str, dict]]
    damaged: bool


class ArchiveRepair(NamedTuple):
    """What a repair did: whether the whole archive was kept aside (its stream did not decompress) and how many damaged lines were
    kept aside."""

    stream_damaged: bool
    lines_kept: int


@dataclass(frozen=True)
class _Stream:
    good: list[tuple[str, dict]]
    bad: list[tuple[int, str]]  # (position among the lines read, text) of a line that decompresses but fails `classify_line`
    error: JsonFileError | None  # set when the stream did not decompress; `good` and `bad` hold what read before it


@dataclass(frozen=True)
class _Archive:
    rows: list[tuple[str, dict]]  # the lines the archive holds once repaired: those that read, then the newest valid backup's missing ones
    bad: list[tuple[int, str]]
    error: JsonFileError | None
    backup: Path | None
    from_backup: int

    @property
    def damaged(self) -> bool:
        return self.error is not None or bool(self.bad)


def is_year_archive_name(name: str) -> bool:
    """Whether ``name`` is a yearly archive's, ``<stem>.<YYYY>.jsonl.gz``, and nothing longer (a backup ``<archive>.bak1`` is not)."""
    return _YEAR_ARCHIVE.fullmatch(name) is not None


def year_archives(persona_dir: Path, stem: str) -> list[Path]:
    """The yearly archives ``<stem>.<YYYY>.jsonl.gz`` in ``persona_dir``, oldest year first; a missing folder gives none.

    The yearly rotation moves rows whether anyone has read them or not, so a reader that must miss nothing reads
    these before the active log (#954)."""
    found = []
    for name in list_dir(persona_dir):
        match = _YEAR_ARCHIVE.fullmatch(name)
        if match is not None and match.group(1) == stem:
            found.append((int(match.group(2)), Path(persona_dir) / name))
    return [path for _year, path in sorted(found)]


def _read_stream(path: Path, *, gz: bool | None = None, persona_dir: Path | None = None) -> _Stream:
    """The one read of a gzip JSONL file (spec 9.1): every line that reads, every bad line, and the stream's damage if it has any.

    A file of zero bytes is damaged [#838 s16 E1]: 2.2 says a stream that does not decompress, and Python's reader reads zero bytes as
    an empty stream without an error, which would rewrite a forever archive as empty. ``recover=RAISE`` is used so the lines read
    before the error stay in hand (the result the spec's ``DEFAULT`` read gives) while the error itself is seen."""
    st = stat_path(path)
    if st is not None and st.is_file and st.size == 0:  # Windows gives a folder size 0; that one cannot be read (2.3)
        return _Stream([], [], JsonFileError(path, "io", "the file is zero bytes long"))
    good: list[tuple[str, dict]] = []
    bad: list[tuple[int, str]] = []
    try:
        for position, (text, record) in enumerate(
            iter_jsonl_raw(path, recover=Recovery.RAISE, bad_lines=True, gzip_stream=gz, persona_dir=persona_dir), start=1
        ):
            if record is None:
                bad.append((position, text))
            else:
                good.append((text, record))
    except JsonFileError as exc:  # json-io: ok -- spec 9.1: a stream that does not decompress is the damage this read reports, repaired by its caller
        if exc.kind != "io" or not isinstance(exc.__cause__, _STREAM_ERRORS):
            raise
        return _Stream(good, bad, exc)
    return _Stream(good, bad, None)


def match_held[T](held: Sequence[T], offered: Sequence[T], keys: Sequence[Callable[[T], Hashable | None]]) -> list[int | None]:
    """For each item of ``offered``, the index of the item of ``held`` that is the same record, or None when ``held`` lacks it.

    Count-aware: a held item answers for one offered item, so two identical records need two. ``keys`` are tried in order over
    all of ``offered`` (an earlier key's matches are never taken by a later one); a key that gives None matches nothing. The one
    comparison of the yearly archive's merge and repair and of the daily copy of a log (#838 spec 7.7)."""
    found: list[int | None] = [None] * len(offered)
    taken: set[int] = set()
    for key in keys:
        free: dict[Hashable, deque[int]] = {}
        for i, item in enumerate(held):
            if i not in taken and (value := key(item)) is not None:
                free.setdefault(value, deque()).append(i)
        for j, item in enumerate(offered):
            if found[j] is None and (value := key(item)) is not None and free.get(value):
                found[j] = free[value].popleft()
                taken.add(found[j])
    return found


def _load_archive(archive: Path, *, persona_dir: Path | None = None) -> _Archive:
    """Read ``archive`` once. A damaged stream is merged in memory with the newest valid backup's rows (spec 9.1 (1)): the lines that
    still decompress first, then the backup's rows they lack, count-aware as the merge's rule is. The backup is the first of
    ``.bak1``..``.bakN`` that is not zero bytes and whose stream decompresses to the end; a backup whose stream is damaged is skipped
    for the next older one, a backup that cannot be read at all (an I/O fault) raises.

    [#838 s16 E6] The whole archive (and the one backup) is held in memory, as the merge already did; the audit readers that streamed
    an archive now get its rows as a list, one archive at a time. Accepted: an archive is one year of a low-volume log (P4)."""
    stream = _read_stream(archive, persona_dir=persona_dir)
    if stream.error is None:
        return _Archive(stream.good, stream.bad, None, None, 0)
    rows = list(stream.good)
    used: Path | None = None
    added = 0
    for backup in _backups(archive):
        st = stat_path(backup)  # an I/O fault on a backup is not damage (2.3): it raises, and nothing is repaired from an older copy
        # Only a file can be an empty copy: Windows gives a folder size 0, and what cannot be read is not empty (2.3).
        if st is None or (st.is_file and st.size == 0):
            continue
        copy = _read_stream(backup, gz=True, persona_dir=persona_dir)
        if copy.error is not None:
            continue
        used = backup
        found = match_held(stream.good, copy.good, [itemgetter(0)])
        missing = [row for row, i in zip(copy.good, found, strict=True) if i is None]
        rows.extend(missing)
        added = len(missing)
        break
    return _Archive(rows, stream.bad, stream.error, used, added)


def _may_repair(archive: Path, persona_dir: Path | None) -> bool:
    """Spec 5.1's root decision (B3Q3): only a persona folder that holds the archive repairs it [#838 s16 E2]. 5.1 would let a caller
    with no persona folder restore without keeping a copy aside; no caller does (the rotation tick and both readers pass the folder),
    so that branch is not built. The same holds for an archive with only bad lines: with no persona folder the merge raises and a reader
    returns the lines that read, nothing is moved."""
    return persona_dir is not None and keep_aside_decision(archive, persona_dir) is KeepAside.PERSONA


def _archive_damage(snapshot: Path) -> BadContentError | None:
    """The shared save's check of the archive it is about to rotate (#838 7.1): 9.1's read, of the save's copy (whose name does
    not end in ``.gz``). Damaged: the stream does not decompress (zero bytes too) or a line is bad."""
    stream = _read_stream(snapshot, gz=True)
    if stream.error is not None:
        return BadContentError("malformed", stream.error.__cause__ or stream.error)
    if stream.bad:
        return BadContentError("malformed", ValueError(f"{len(stream.bad)} damaged line(s)"))
    return None


def _write_archive(archive: Path, lines: Sequence[str], *, keep_backups: bool, persona_dir: Path | None) -> None:
    """Compress ``lines`` in memory and write them as ``archive`` through the shared atomic writer (a unique temp, fsync, one
    retried replace; a failure at any step removes the temp and leaves the archive as it was). With ``keep_backups`` the
    writer checks the current archive first and sets a damaged one aside under ``persona_dir`` instead of rotating it."""
    buf = io.BytesIO()
    with gzip.open(buf, "wt", encoding="utf-8", newline="\n") as gz:  # json-io: ok -- raw-line gz archive: lines pass through unchanged, json_io has no gz writer
        for raw in lines:
            gz.write(raw + "\n")
    save_bytes_atomic(
        archive, buf.getvalue(), keep_backups=keep_backups, persona_dir=persona_dir, damage_of=_archive_damage
    )


def _repair(archive: Path, persona_dir: Path, a: _Archive, extra: Sequence[str] = ()) -> ArchiveRepair:
    """The order of spec 9.1, with ``a`` loaded under the archive's heal lock and the root decision made by the caller.

    (0) a damaged stream: the live archive is kept aside by a hard link and stays in place; (3) damaged lines are kept aside
    (4.1: on disk before anything is rewritten); (2) the merged archive (``a.rows`` then ``extra``) is written ONCE, so a crash at
    any point leaves the damaged archive in place, which the next run repairs again. One report row for a damaged stream.

    [#838 s16 E3, 9.1 (2), build answer B12] The write keeps NO chain: the damaged bytes are already kept aside, and neither a
    successful nor a retried repair may turn the damaged archive into ``.bak1`` or push a valid backup out. A merge into a clean
    archive keeps the chain.
    [#838 s16 E4] A crash or a failed write after step (0) leaves one more stamp folder at the next run; an archive with a damaged
    stream AND damaged lines makes two (the lines' keep-aside makes its own folder and row)."""
    stamp = _filename_safe_timestamp(datetime.now(UTC))
    kept_as: str | None = None
    if a.error is not None:
        kept_as = link_aside(archive, persona_dir, stamp).relative_to(persona_dir).as_posix()
    if a.bad:
        keep_lines_aside(archive, persona_dir, a.bad)
    _write_archive(archive, [text for text, _record in a.rows] + list(extra), keep_backups=False, persona_dir=persona_dir)
    if a.error is not None:
        rows = "row" if a.from_backup == 1 else "rows"
        source = "no valid backup" if a.backup is None else f"{a.from_backup} {rows} from {a.backup.name}"
        kept = f"{len(a.rows)} {'row' if len(a.rows) == 1 else 'rows'}"
        report_anomaly(
            persona_dir,
            BrainAnomaly(
                timestamp=datetime.now(UTC),
                file=archive.name,
                kind="json_parse_error",
                action="kept_aside",
                quarantine_path=kept_as,
                likely_cause="unknown",
                detail=f"the compressed file is damaged; {kept} kept in the merged archive, {source}",
            ),
        )
    return ArchiveRepair(a.error is not None, len(a.bad))


def read_year_archive(archive: Path, persona_dir: Path | None, *, repair: bool = True) -> ArchiveRead:
    """Every good line of a yearly archive (spec 9.1: the one read the audit readers and the merge use).

    A damaged archive is repaired first (``repair=True``) under its heal lock, with the order of 9.1, and the rows returned are the
    ones now in it; a healthy archive takes no lock and writes nothing. ``repair=False`` is for a dry run: nothing is written, kept
    aside, locked or reported, and the rows are what a repair would hold (the step-5 command reports and asks). An archive that cannot
    be read for a reason that is not damage raises as it always did (2.3); one whose repair fails (an OSError) is reported once
    as an I/O fault, its rows are still returned, and the reader does not try again until the file changes [#838 s16 E5]."""
    if stat_path(archive) is None:
        return ArchiveRead([], False)
    a = _load_archive(archive, persona_dir=persona_dir if repair else None)  # repair=False (a dry run) writes no row
    if not a.damaged:
        return ArchiveRead(a.rows, False)
    if not repair:
        return ArchiveRead(a.rows, True)
    if not _may_repair(archive, persona_dir):
        warn_throttled(
            logger, f"year_archive:{archive}:unrepaired", "year archive %s is damaged and is not inside a persona folder: not repaired", archive,
            exc_info=False,
        )
        return ArchiveRead(a.rows, True)
    st = stat_path(archive)
    key = None if st is None else (st.size, st.mtime_ns)
    if key is not None and _REPAIR_FAILED.get(str(archive)) == key:
        return ArchiveRead(a.rows, True)
    assert persona_dir is not None  # _may_repair said so
    try:
        with _heal_guard(archive):
            a = _load_archive(archive, persona_dir=persona_dir)  # again under the lock: another reader or the pass may have repaired it
            if a.damaged:
                _repair(archive, persona_dir, a)
        _REPAIR_FAILED.pop(str(archive), None)
    except OSError as exc:
        if key is not None:
            _REPAIR_FAILED[str(archive)] = key
        report_io_fault(persona_dir, archive, exc)
    return ArchiveRead(a.rows, True)


def archive_rows(archive: Path, persona_dir: Path) -> list[dict]:
    """The records of :func:`read_year_archive`, for a reader that goes on without an archive it cannot read: it gives a
    warning and no rows, so that one bad archive does not stop the reader for good (#954, #975)."""
    try:
        rows = read_year_archive(archive, persona_dir).rows
    except OSError as exc:  # json-io: ok -- the read reports the I/O fault (6.1); the other logs are still read
        warn_throttled(logger, f"year_archive:{archive}:unread", "year archive %s cannot be read: %s", archive, exc, exc_info=False)
        return []
    return [record for _text, record in rows]


def repair_year_archive(archive: Path, persona_dir: Path) -> ArchiveRepair | None:
    """The JSONL pass's step for one yearly archive: None when it is healthy (or gone), else repaired as 9.1 orders. Raises when
    the repair fails or when ``persona_dir`` does not hold the archive; the pass reports a failure."""
    if stat_path(archive) is None or not _load_archive(archive, persona_dir=persona_dir).damaged:
        return None  # a healthy archive takes no lock (and leaves no lock sidecar)
    with _heal_guard(archive):
        a = _load_archive(archive, persona_dir=persona_dir)  # again under the lock
        if not a.damaged:
            return None
        if not _may_repair(archive, persona_dir):
            raise JsonFileError(archive, "io", "damaged, and not inside the persona folder it was given")
        return _repair(archive, persona_dir, a)


def _merge_into_year_archive(archive_path: Path, new_lines: list[str], persona_dir: Path | None = None) -> None:
    """Add ``new_lines`` to the year archive, keeping every row already in it, and adding only rows it does not already hold.

    The archive is kept forever, so an existing one is read (its lines verbatim), the lines it does not
    already hold are appended, and the whole is compressed in memory and written through the shared atomic
    writer (a unique temp, fsync, one retried replace). A failure at any step removes the temp and leaves the
    existing archive as it was. The read, the merge and the write run under the archive's heal lock.

    Idempotent: the active log is rewritten AFTER this merge, so a failed or interrupted rewrite leaves
    the cold rows in the active log and the next tick offers them again; a row the archive already holds
    is skipped. The skip is count-aware: a line offered twice is added twice unless the archive already
    holds two copies, so genuinely identical rows survive.

    A damaged archive is repaired by this same write (spec 9.1: ONE write holds what read, the backup's missing rows and the
    new rows): see :func:`_repair`. With no persona folder to keep the damage aside in, a damaged archive raises and nothing is
    written, so the active log keeps its rows. A clean archive's write keeps the shared chain (``<archive>.bak1..N``, the archive as
    it was before this merge; spec 7.3, count None = dev_constants.BACKUP_COPIES); an archive that went bad after the read above
    is set aside by that write instead of becoming ``.bak1`` (7.1)."""
    with _heal_guard(archive_path):
        a = _load_archive(archive_path, persona_dir=persona_dir) if stat_path(archive_path) is not None else None
        rows = [] if a is None else [text for text, _record in a.rows]
        found = match_held(rows, new_lines, [str])
        to_add = [raw for raw, i in zip(new_lines, found, strict=True) if i is None]
        if a is not None and a.damaged:
            if persona_dir is None or not _may_repair(archive_path, persona_dir):
                raise a.error or JsonFileError(archive_path, "line", "damaged lines and no persona folder to keep them in")
            _repair(archive_path, persona_dir, a, to_add)  # (mypy-narrowed above: a persona folder holds the archive)
            return
        if a is not None and not to_add:
            # Nothing to add (an earlier tick already merged these rows and the active-log rewrite after it has not stuck):
            # writing the same rows again would only rotate an identical copy into the backup chain, so each repeat would push
            # an older version out of it.
            return
        _write_archive(archive_path, [*rows, *to_add], keep_backups=True, persona_dir=persona_dir)


# ---------------------------------------------------------------------------
# Single-backup rotation (size-capped, one .1 backup)
# ---------------------------------------------------------------------------


def rotate_single_backup(log_path: Path, max_bytes: int) -> None:
    """Move ``log_path`` to ``<name>.1`` (replacing any older backup) once it exceeds ``max_bytes``.

    Every appender may run this, so the check-then-rename is serialised on the appenders' lock and
    re-checked under it (#357): a writer that saw an oversize log must not rename the fresh one a
    concurrent rotator left behind over ``.1``. The size check first runs unlocked so the common
    no-rotation append takes no lock. Raises OSError if the rename fails.
    """
    if not _exceeds(log_path, max_bytes):
        return
    with _append_lock(log_path):
        if _exceeds(log_path, max_bytes):
            # replace() overwrites an existing .1 atomically on every OS.
            log_path.replace(log_path.with_name(f"{log_path.name}.1"))  # atomic-write: ok -- moves the finished log aside to .1 (a rename of a finished file, not a write)


def _exceeds(log_path: Path, max_bytes: int) -> bool:
    try:
        return log_path.stat().st_size > max_bytes
    except FileNotFoundError:
        return False


# ---------------------------------------------------------------------------
# Age trim
# ---------------------------------------------------------------------------


def trim_jsonl_by_age(
    log_path: Path,
    cutoff: datetime,
    *,
    timestamp_field: str = "ts",
    keep_undated: bool = False,
) -> int:
    """Drop the rows of ``log_path`` older than ``cutoff``; return how many were dropped.

    The file is read again under the appenders' lock, so a row appended since the caller last read
    it is kept, and the rest is written back with the lines exactly as read. A row whose timestamp
    is missing or unreadable is dropped unless ``keep_undated`` (a naive timestamp is read as UTC).
    Nothing is rewritten when nothing is dropped. Raises OSError on a failed read or write, leaving
    the log as it was.
    """
    if not log_path.exists():
        return 0
    with _append_lock(log_path):
        kept: list[str] = []
        dropped = 0
        for line, entry in iter_jsonl_raw(log_path, recover=Recovery.RAISE):
            when = _entry_time(entry, timestamp_field)
            if (when is None and keep_undated) or (when is not None and when >= cutoff):
                kept.append(line)
            else:
                dropped += 1
        if dropped:
            write_jsonl(log_path, "".join(line + "\n" for line in kept).encode("utf-8"), fsync=False)
        return dropped


def _entry_time(entry: dict | None, field: str) -> datetime | None:
    return lenient_utc(entry.get(field)) if entry else None


def _entry_year(entry: dict, field: str, fallback: int) -> int:
    """Extract the year from ``entry[field]``; fall back if absent/bad."""
    ts = entry.get(field)
    if not isinstance(ts, str):
        return fallback
    try:
        return datetime.fromisoformat(ts).year
    except ValueError:
        return fallback
