"""The one writer of a persona's alarm log, ``heartbeats.log.jsonl`` (#838 spec 6.1, 6.2, acceptance A-27).

Every repair (a restore, a reset, a keep-aside) and every file that cannot be fixed (an I/O fault, a RESTORE file failing closed)
is a row ``{"timestamp": ..., "anomalies": [BrainAnomaly.to_dict(), ...]}``; the heartbeat's tick rows and the CLI's
acknowledgement row are rows of the same log. :func:`report_row` is the one place that appends to it (through ``json_io.append_jsonl``:
its lock, torn-tail repair, fsync and error policy), :func:`report_anomaly` is what a repair or a failure calls with a persona folder
and an anomaly. The alarm (``alarm.py``) and the adaptive backup depth read the rows back.

A repair is one row, never throttled, so the alarm's count of repairs per file is true. A failure that repeats (a file that cannot be
read at every poll) is one row per file and kind per ``log_throttle.INTERVAL_S`` per process: a caller gives ``failure_of`` (the file's
path) and the row is skipped when that key was reported inside the interval. The caller's duty: a failure passes ``failure_of``, a repair
omits it.

``report_row`` takes the log's lock (``file_lock(log_path)``) through the appender, so it must not be called by code that already holds
that lock: a later step that reports from inside the lock adds a pass-through then.

An illegal (kind, action) pair (``anomaly.LEGAL_PAIRS``) is warned about once per pair and written anyway: a naming slip never loses a row.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from brain import dev_constants
from brain.health import question_notice
from brain.health.anomaly import LEGAL_PAIRS, BrainAnomaly
from brain.health.json_io import Nonfinite, _short_detail, append_jsonl, system_error
from brain.utils.log_throttle import due_throttled, warn_throttled
from brain.utils.time import iso_utc

logger = logging.getLogger(__name__)


def _warn_on_illegal_pairs(entry: Mapping[str, Any]) -> None:
    """One throttled WARNING per illegal (kind, action) pair among the entry's anomalies; a row with no list of anomalies, or an
    item that is not a mapping, is not an anomaly row and is left alone. Never raises."""
    anomalies = entry.get("anomalies")
    if not isinstance(anomalies, (list, tuple)):
        return
    for item in anomalies:
        if not isinstance(item, Mapping):
            continue
        kind, action = item.get("kind"), item.get("action")
        if isinstance(kind, str) and isinstance(action, str) and action in LEGAL_PAIRS.get(kind, ()):
            continue
        warn_throttled(
            logger,
            f"report:pair:{kind}:{action}",
            "alarm-log row with an illegal (kind, action) pair (%r, %r); written anyway",
            kind,
            action,
            exc_info=False,
        )


def report_row(
    log_path: Path,
    entry: Mapping[str, Any],
    *,
    failure_key: str | None = None,
    nonfinite: Nonfinite = "raise",
    on_error: Literal["raise", "log"] = "raise",
) -> bool:
    """Append ``entry`` as one row of the alarm log at ``log_path``; True if a row was written.

    ``failure_key`` set: the row is skipped (False) when that key was already reported inside ``log_throttle.INTERVAL_S`` in this
    process (the slot is spent when the key is due, whether or not the append then succeeds). ``nonfinite`` and ``on_error`` are
    ``json_io.append_jsonl``'s: the heartbeat keeps its ``"null"`` and its raising append, a repair row never raises (``"log"``).
    The entry is not changed.
    """
    if failure_key is not None and not due_throttled(failure_key):
        return False
    _warn_on_illegal_pairs(entry)
    return append_jsonl(log_path, dict(entry), nonfinite=nonfinite, on_error=on_error) is not None


def report_anomaly(persona_dir: Path, anomaly: BrainAnomaly, *, failure_of: Path | str | None = None) -> bool:
    """Write ``anomaly`` as one row of ``persona_dir``'s alarm log; True if a row was written. Never raises into a repair.

    ``failure_of`` is the path of the file that could not be repaired or read: the row is then throttled per kind and file
    (``"<kind>:<path>"``, spec 6.1) and a second report inside the interval writes nothing. A repair passes none. An anomaly that
    cannot become a row (a naive timestamp) and a log that cannot be written are logged, not raised: a row never undoes a repair.
    A dry run writes no row (#838 3.6).
    """
    if question_notice.dry_running():
        return False
    try:
        row = {"timestamp": iso_utc(anomaly.timestamp), "anomalies": [anomaly.to_dict()]}
    except (ValueError, TypeError):
        warn_throttled(
            logger,
            f"report:row:{anomaly.kind}:{anomaly.file}",
            "could not build an alarm-log row for %s (%s)",
            anomaly.file,
            anomaly.kind,
            exc_message=False,  # #1049: the caller may be handling an error whose message quotes private text
        )
        return False
    key = None if failure_of is None else f"{anomaly.kind}:{failure_of}"
    return report_row(Path(persona_dir) / dev_constants.HEARTBEAT_LOG_NAME, row, failure_key=key, on_error="log")


@contextmanager
def reporting_io_fault(persona_dir: Path, path: Path) -> Iterator[None]:
    """Report and note ``path`` when the plain read inside the block meets an I/O fault; the error goes on to the caller. For the
    readers that open a saved file themselves. A missing file is not a fault."""
    try:
        yield
    except FileNotFoundError:
        raise
    except OSError as exc:
        report_io_fault(persona_dir, path, exc)
        raise


def report_io_fault(
    persona_dir: Path, path: Path, exc: BaseException, *, file: str | None = None, note: str | None = None, look_again: bool = True
) -> bool:
    """Write the row of a file that could not be read or moved (kind ``io_fault``, action ``alarmed_unrecoverable``, spec 6.1) and
    return True if a row was written. Throttled per kind and file, as :func:`report_anomaly` does for ``failure_of``; never raises.

    The detail is cut to json_io's anomaly cap (``_short_detail``), the one definition. The row names the file by ``file`` when the
    caller has a better name than ``path.name`` (a database is named by its path relative to the persona folder, build answer B5 Q4:
    ``kindled_link/kindled_link.db``, not ``kindled_link.db``). The blob checks (#838 step 17) and the database mover (step 19) call it.

    ``note`` says what follows from the fault. It stands ahead of the error in the detail, so the cut never takes it, and its row
    is throttled on its own, so another reporter's earlier row of the same file does not swallow it.

    The path is also noted in the question notice for a later look's second read (``brain.health.unreadable``, spec 2.3),
    unless ``look_again`` is False: a row about a file that was read.
    """
    if look_again:
        question_notice.note(path, persona_dir)
    # The path leaves the error only where the row's name says which file it is: a bare name in a subfolder does not (a copy under
    # backups/ has the live file's name).
    if file is not None or path.parent == persona_dir:
        exc = system_error(exc, path)
    return report_anomaly(
        persona_dir,
        BrainAnomaly(
            timestamp=datetime.now(UTC),
            file=path.name if file is None else file,
            kind="io_fault",
            action="alarmed_unrecoverable",
            quarantine_path=None,
            likely_cause="unknown",
            # an ``exc`` with no words: the note is the whole row
            detail=_short_detail(exc if note is None else f"{note}: {exc}" if str(exc) else note),
        ),
        failure_of=path if note is None else f"{path}:{note}",
    )
