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

* ``damaged_files/<stamp>/`` — the folder of everything a repair kept aside (#838, spec 5.1 to 5.3). One subfolder per
  repair event, dated by its NAME (the stamp), never by a file's modified time: a hard link, a ``copystat`` copy and a
  rename keep the damaged file's old time, so a modified-time rule would delete a file just set aside. A subfolder is
  deleted whole when its date is more than ``MAX_AGE_DAYS`` before ``now``; a name that is not a stamp, or a stamp dated
  ahead of ``now``, is left alone and logged. An unreadable queue file waits there to be taken in (#838 2.3) and goes with its
  folder like the rest (owner S159).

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
from brain.utils.file_ops import delete_tree, list_dir, stat_path
from brain.utils.log_throttle import warn_throttled
from brain.utils.time import lenient_utc, parse_filename_safe_timestamp

logger = logging.getLogger(__name__)

# ponytail: one fixed shelf life; make it an ops tunable if anyone asks.
MAX_AGE_DAYS = 14
_PATTERNS = ("*.lock.stale-*", "*.corrupt-*")


def _sweep_damaged_files(persona_dir: Path, *, now: datetime, max_age_days: float) -> list[Path]:
    """Delete the stamp folders of ``persona_dir/damaged_files`` dated more than ``max_age_days`` before ``now``. Returns the
    folders removed. Never raises: one folder's failure is logged and the next is tried.

    Accepted edges (#838 5.3, P4): a folder dated ahead of ``now`` (a clock set ahead and later corrected) is not older than
    14 days, so it stays, logged, until the real clock is more than 14 days past its stamp (no cap: it would be an invented
    constant, and the cost is disk held for a kept-aside set, no loss). A symlinked stamp folder is refused by ``delete_tree``
    and left in place, logged. A naive ``now`` is read as UTC (``lenient_utc``)."""
    now_utc = lenient_utc(now)
    if now_utc is None:
        return []
    folder = persona_dir / dev_constants.DAMAGED_FILES_DIRNAME
    try:
        names = list_dir(folder)
    except OSError as exc:
        warn_throttled(logger, f"sidecar_sweep:damaged_files:{persona_dir}", "sidecar sweep: could not list %s: %s", folder, exc, exc_info=False)
        return []
    removed: list[Path] = []
    for name in names:
        entry = folder / name
        try:
            st = stat_path(entry)
            if st is None or not st.is_dir:
                continue  # only folders are stamp folders
            try:
                dated = parse_filename_safe_timestamp(name)
            except ValueError:
                warn_throttled(logger, f"sidecar_sweep:damaged_files:{name}", "sidecar sweep: %s is not a stamp folder name; left alone", entry, exc_info=False)
                continue
            age = now_utc - dated
            if age <= timedelta(days=max_age_days):
                if age < timedelta(0):
                    warn_throttled(logger, f"sidecar_sweep:damaged_files:{name}", "sidecar sweep: %s is dated ahead of the clock; left alone", entry, exc_info=False)
                continue
            delete_tree(entry)
            removed.append(entry)
            logger.info("sidecar sweep: removed kept-aside folder %s (%s old)", entry, age)
        except (OSError, ValueError) as exc:
            warn_throttled(logger, f"sidecar_sweep:damaged_files:{name}", "sidecar sweep: could not remove %s: %s", entry, exc, exc_info=False)
    return removed


def sweep_stale_sidecars(
    persona_dir: Path, *, now: datetime, max_age_days: float = MAX_AGE_DAYS
) -> list[Path]:
    """Delete stale-lock archives and corruption quarantines older than
    ``max_age_days`` (by mtime), and the stamp folders of ``damaged_files/`` older than
    ``max_age_days`` (by their name's date). Returns the paths removed. Never raises."""
    if not persona_dir.is_dir():
        return []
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
