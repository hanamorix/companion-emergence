"""Age-based reaping of stale sidecar files in the persona directory (#176).

Three families accumulate in the persona folder and nothing reaped them (the first two are the ones #176 added):

* ``<file>.lock.stale-<stamp>`` — a dead bridge lock archived as evidence by
  the pid/age/health-probe staleness logic that used to live in
  ``brain.bridge.daemon.acquire_lock``. That mechanism was removed (RAM-spike
  fix INC-2, S50): the lock is now a real OS-level lock (flock/msvcrt) held
  for the bridge's whole process life and released by the OS itself on crash
  or reboot, so no stale-archive files are created anymore. Any archives from
  before that change are still forensic residue with a shelf life and are
  still reaped here.
* ``<file>.corrupt-<stamp>`` / ``<file>.bakN.corrupt-<stamp>`` — a corrupt
  state file quarantined beside the original by the heal of an earlier version (a heal now keeps its damaged copy under
  ``damaged_files/``, below). Only a copy at the persona root, by modified time.

* ``damaged_files/<stamp>/`` — what a repair kept aside (#838, spec 5.1 to 5.3). One subfolder per
  repair event, dated by its NAME (the stamp), never by a file's modified time: a hard link, a ``copystat`` copy and a
  rename keep the damaged file's old time, so a modified-time rule would delete a file just set aside. Where the FOLDER's
  own date is later, that one counts: a database repair moves it forward by the time it kept the app off (8.7, B66). A
  subfolder is deleted whole when its date is more than ``DAMAGED_FILES_MAX_AGE_DAYS`` before ``now``; a name that is not a
  stamp, or a date ahead of ``now``, is left alone and logged.

* ``damaged_files/<queue file>.<stamp>`` — a queue file that could not be read (#838 2.3), waiting to be taken in. Dated by
  the stamp in its name in the same way; a ``.processing`` file and the ``.settled`` of the same stamp are one. Past
  ``DAMAGED_FILES_MAX_AGE_DAYS`` they are left while the entries file is there and every file of them reads, so that the next take-in gets
  them; otherwise the entries are deleted first and the marks after, and a delete that fails stops there (entries without
  their marks would be worked on a second time). Marks alone are deleted (owner S159). A record's copy, straight in
  ``damaged_files/`` too (``<record>.<stamp>``, #838 B110), is a file and no queue file, so it is never deleted.

* ``models/relevance_judge.<stamp>/`` — a judge folder set aside beside itself because it could not be moved into
  ``damaged_files/`` (#838 3.10). Dated by the stamp in its name and deleted in the same way. A folder of either kind that
  cannot be deleted, or only in part, is reported.

Both older families are forensic residue with a shelf life. Live ``<file>.lock`` sidecars
are NOT touched: ``brain.utils.file_lock`` documents that removing them
between operations races the lock itself. ``.bak`` rotation is bounded on
its own and is not this module's concern.

Runs on the supervisor's maintenance cadence (with forgetting, narrative,
and the pending-write sweep). Pure function over the directory; no LLM.
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta
from pathlib import Path

from brain import dev_constants
from brain.health.report import report_io_fault
from brain.health.unreadable import read_fault
from brain.memory.judge_lora import champion_dir
from brain.utils.damaged_files import kept_until, queue_file_of
from brain.utils.file_ops import delete_file, delete_tree, list_dir, stat_path
from brain.utils.log_throttle import warn_throttled
from brain.utils.time import lenient_utc

logger = logging.getLogger(__name__)

_PATTERNS = ("*.lock.stale-*", "*.corrupt-*")


def _expired(entry: Path, stamp: str, now: datetime, max_age_days: float, *, dated_folder: Path | None = None) -> bool:
    """Whether ``stamp``, the date of ``entry``, is more than ``max_age_days`` before ``now``; with ``dated_folder``, a stamp
    folder of ``damaged_files/``, by the later of that date and the folder's own (`kept_until`). A date that cannot be read,
    or one ahead of ``now``, is not: it is logged."""
    try:
        left = kept_until(stamp, max_age_days, folder=dated_folder) - now
    except ValueError:
        warn_throttled(logger, f"sidecar_sweep:damaged_files:{entry.name}", "sidecar sweep: the date in the name of %s is not a stamp; left alone", entry, exc_info=False)
        return False
    if left > timedelta(days=max_age_days):
        warn_throttled(logger, f"sidecar_sweep:damaged_files:{entry.name}", "sidecar sweep: %s is dated ahead of the clock; left alone", entry, exc_info=False)
    return left < timedelta(0)


def _delete_if_expired(
    persona_dir: Path, entry: Path, stamp: str, now: datetime, max_age_days: float, *, own_date: bool = False
) -> bool:
    """Delete the set-aside folder ``entry``, dated ``stamp``, when it is old enough (``own_date``: see `_expired`); True when
    it was. One that cannot be deleted, or only in part, is reported."""
    try:
        st = stat_path(entry)
        dated = entry if own_date else None
        if st is None or not st.is_dir or not _expired(entry, stamp, now, max_age_days, dated_folder=dated):
            return False  # only folders are set-aside folders
        delete_tree(entry)
    except (OSError, ValueError) as exc:
        warn_throttled(logger, f"sidecar_sweep:damaged_files:{entry.name}", "sidecar sweep: could not remove %s: %s", entry, exc, exc_info=False)
        report_io_fault(persona_dir, entry, exc)
        return False
    logger.info("sidecar sweep: removed kept-aside folder %s", entry)
    return True


def _sweep_judge_folders(persona_dir: Path, *, now: datetime, max_age_days: float) -> list[Path]:
    """The judge folders set aside beside themselves (``<judge folder>.<stamp>``); what was removed."""
    judge = champion_dir(persona_dir)
    try:
        names = list_dir(judge.parent)
    except OSError as exc:
        warn_throttled(logger, f"sidecar_sweep:judge:{persona_dir}", "sidecar sweep: could not list %s: %s", judge.parent, exc, exc_info=False)
        return []
    prefix = f"{judge.name}."
    return [
        judge.parent / name
        for name in names
        if name.startswith(prefix) and _delete_if_expired(persona_dir, judge.parent / name, name[len(prefix) :], now, max_age_days)
    ]


def _sweep_damaged_files(persona_dir: Path, *, now: datetime, max_age_days: float) -> list[Path]:
    """Delete what in ``persona_dir/damaged_files`` is dated more than ``max_age_days`` before ``now``: the stamp folders, and
    the queue files that cannot be read any more (module docstring). Returns what was removed. Never raises: one failure is
    logged and the next is tried.

    Accepted edges (#838 5.3, P4): a date ahead of ``now`` (a clock set ahead and later corrected) is not older than 14 days,
    so it stays, logged, until the real clock is more than 14 days past it (no cap: it would be an invented constant, and the
    cost is disk held for a kept-aside set, no loss). A symlinked stamp folder is refused by ``delete_tree`` and left in place,
    logged. A queue file whose date cannot be read stays too. So does one that reads but that the take-in can never empty or
    delete, and what waits on it waits with it: its memories are not made permanent, and the messages taken in from it are not
    sent and still count toward the 6 that may wait. A naive ``now`` is read as UTC (``lenient_utc``)."""
    now_utc = lenient_utc(now)
    if now_utc is None:
        return []
    removed = _sweep_judge_folders(persona_dir, now=now_utc, max_age_days=max_age_days)
    folder = persona_dir / dev_constants.DAMAGED_FILES_DIRNAME
    try:
        names = list_dir(folder)
    except OSError as exc:
        warn_throttled(logger, f"sidecar_sweep:damaged_files:{persona_dir}", "sidecar sweep: could not list %s: %s", folder, exc, exc_info=False)
        return removed
    # The queue files, the marks of a batch with its entries. Told apart by name, before any stat: a file whose stat fails must
    # not drop out of its pair and leave the marks to look alone.
    queued: dict[tuple[str, str], list[tuple[bool, Path]]] = {}
    for name in names:
        entry = folder / name
        if (found := queue_file_of(name)) is not None:
            live, stamp = found
            marks = live == dev_constants.PENDING_SETTLED_FILENAME
            batch = dev_constants.PENDING_PROCESSING_FILENAME if marks else live
            queued.setdefault((stamp, batch), []).append((marks, entry))
            continue
        if _delete_if_expired(persona_dir, entry, name, now_utc, max_age_days, own_date=True):
            removed.append(entry)
    for (stamp, _batch), files in queued.items():
        files.sort()  # the entries ahead of their marks
        if not _expired(files[0][1], stamp, now_utc, max_age_days):
            continue
        if not files[0][0] and all(read_fault(path) is None for _marks, path in files):
            continue  # the next take-in gets them
        for _marks, path in files:
            try:
                delete_file(path)
            except OSError as exc:
                warn_throttled(logger, f"sidecar_sweep:damaged_files:{path.name}", "sidecar sweep: could not remove %s: %s", path, exc, exc_info=False)
                break
            removed.append(path)
            logger.info("sidecar sweep: removed set-aside queue file %s", path)
    return removed


def sweep_stale_sidecars(
    persona_dir: Path, *, now: datetime, max_age_days: float | None = None
) -> list[Path]:
    """Delete stale-lock archives and corruption quarantines older than
    ``max_age_days`` (by mtime), and from ``damaged_files/`` the stamp folders and unreadable queue files older than
    ``max_age_days`` (by their name's date). Returns the paths removed. Never raises."""
    if not persona_dir.is_dir():
        return []
    if max_age_days is None:
        max_age_days = dev_constants.DAMAGED_FILES_MAX_AGE_DAYS
    cutoff = now.timestamp() - timedelta(days=max_age_days).total_seconds()
    removed: list[Path] = []
    for pattern in _PATTERNS:
        for path in persona_dir.glob(pattern):
            try:
                if not path.is_file() or path.stat().st_mtime >= cutoff:
                    continue
                path.unlink()
                removed.append(path)
            except OSError as exc:
                logger.warning("sidecar sweep: could not remove %s: %s", path, exc)
    if removed:
        logger.info("sidecar sweep: removed %d stale sidecar(s)", len(removed))
    removed.extend(_sweep_damaged_files(persona_dir, now=now, max_age_days=max_age_days))
    return removed
