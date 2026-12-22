"""The daily copy of each append-only log, and the put-back of the records a log lost (#838 spec 7.7, build answers B16Q1, B16Q2).

One copy per log, ``backups/<the log's path relative to the persona folder>``, made by the compaction job before it compacts.
The step first asks: does the copy hold a good record the live file has lost? A record is lost when it is in the copy, is not
in the live file, and is not where the app itself moves that file's records (the yearly archives of the two audit logs).
Nothing lost: the copy is replaced by the live file. Something lost: the records are put back into the live file in the copy's
order and ahead of newer ones, the old copy is kept in ``damaged_files/`` for 14 days, a new copy is made and one row is
reported. So the only good copy is never replaced by a poorer file.

A record is known by its exact text and, in the logs that have one, by its id (:data:`DAILY_COPY_LOGS`); repeats are counted,
and the live file's version of a record wins. Only lines the line judge accepts are taken from the copy. A damaged line in the
live file is kept aside before the rewrite, as the JSONL pass does it (``jsonl_nul_repair.decide_lines``).

A put-back runs under the log's append lock and never waits for it: a busy lock leaves it for the next run, a filesystem that
refuses the lock is reported (one throttled row per file). A plain copy takes no lock: the bytes written are the bytes judged.
None of these logs is rewritten by compaction, so no ``.compacting`` marker is taken.

Accepted edges (P4), each also in the commit message:
- a log deleted by hand comes back;
- a put-back returns records as of the last daily copy; the lines since that copy that the file lost are gone;
- "changed" is size or modified time (spec 7.8), so damage of the same size that leaves the time alone is seen at the next change;
- the process stopping between the rewrite of the log and the report row loses that row and the old copy (the log already
  holds its records).
"""

from __future__ import annotations

import logging
from collections import deque
from collections.abc import Callable, Hashable, Sequence
from datetime import UTC, datetime
from functools import cache, partial
from pathlib import Path
from typing import NamedTuple

from brain import dev_constants
from brain.health.anomaly import BrainAnomaly
from brain.health.json_io import jsonl_lines_bytes, keep_lines_aside, split_jsonl, write_jsonl_bytes
from brain.health.jsonl_nul_repair import decide_lines
from brain.health.jsonl_reader import classify_line
from brain.health.log_rotation import match_held, read_year_archive, year_archives
from brain.health.report import report_anomaly, report_io_fault
from brain.utils.atomic_write import save_bytes_atomic
from brain.utils.damaged_files import is_fail_closed_jsonl, link_aside, relative_to_persona
from brain.utils.file_lock import file_lock
from brain.utils.file_ops import make_dirs, read_bytes_stat, replace_file, set_mtime_ns, stat_path
from brain.utils.time import _filename_safe_timestamp

logger = logging.getLogger(__name__)

Line = tuple[str, dict | None]  # as `split_jsonl` yields a line: its text, and its record (None for a bad line)
Key = Callable[[Line], Hashable | None]


class _Log(NamedTuple):
    id_field: str | None  # the record's own id, or None: known by its exact text only
    archive_stem: str | None  # the yearly archives the app moves its records into, or None


DAILY_COPY_LOGS: dict[str, _Log] = {
    "consolidation_archive.jsonl": _Log(None, None),
    "forgotten_memories.jsonl": _Log("memory_id", None),
    "soul_audit.jsonl": _Log(None, "soul_audit"),
    "initiate_audit.jsonl": _Log("audit_id", "initiate_audit"),
    "initiate_d_calls.jsonl": _Log("d_call_id", None),
    "d_calibration.jsonl": _Log("candidate_id", None),
}


def _text(line: Line) -> str:
    return line[0]


def _record_id(field: str, line: Line) -> str | None:
    value = (line[1] or {}).get(field)
    return value if isinstance(value, str) else None


def run_daily_copies(persona_dir: Path) -> None:
    """The daily step for every log of :data:`DAILY_COPY_LOGS`, by name, so a missing log whose copy exists is found.

    A file, copy or yearly archive that cannot be read leaves that log as it is and is reported; the other logs go on."""
    for name, log in DAILY_COPY_LOGS.items():
        path = persona_dir / name
        keys: list[Key] = [_text] if log.id_field is None else [_text, partial(_record_id, log.id_field)]
        moved = list if log.archive_stem is None else partial(_archived_lines, persona_dir, log.archive_stem)
        try:
            daily_copy(persona_dir, path, keys=keys, moved=moved)
        except OSError as exc:
            logger.warning("daily copy: %s left as it is: %s", name, exc, exc_info=True)
            report_io_fault(persona_dir, path, exc)
        except Exception:  # noqa: BLE001 - one log never stops the others, nor the compaction after this step
            logger.exception("daily copy: %s failed", name)


def daily_copy(persona_dir: Path, path: Path, *, keys: Sequence[Key], moved: Callable[[], Sequence[Line]]) -> None:
    """The daily step for one file. ``keys`` say how a record is known, tried in order (:func:`~brain.health.log_rotation.match_held`);
    ``moved`` gives the lines the app itself moved out of the file, and is called only when the file does not hold every record of
    the copy. Raises ``OSError`` when the file, the copy or a moved line's file cannot be read or written."""
    relative = relative_to_persona(persona_dir, path)
    copy = persona_dir / dev_constants.BACKUPS_DIRNAME / relative
    copy_st, live_st = stat_path(copy), stat_path(path)
    if copy_st is not None and live_st is not None and (live_st.size, live_st.mtime_ns) == (copy_st.size, copy_st.mtime_ns):
        return
    live = None
    if live_st is not None:
        data, key = read_bytes_stat(path)  # the bytes judged are the bytes copied; the time is the one they were read at
        live = (data, key[1], live_st.mode)
    if copy_st is None:
        if live is not None:
            _write_copy(copy, *live)
        return
    copy_data = read_bytes_stat(copy)[0]
    if live is None or not live[0].startswith(copy_data):  # a log that only grew begins with its copy: nothing can be lost
        copy_lines = [line for line in split_jsonl(copy_data, copy) if line[1] is not None]
        lines = [] if live is None else split_jsonl(live[0], path)
        if None in _matches(lines, copy_lines, keys, moved):
            _put_back(persona_dir, path, copy, copy_lines, keys, moved)
            return
    if live is not None:
        _write_copy(copy, *live)


def _matches(lines: Sequence[Line], copy_lines: Sequence[Line], keys: Sequence[Key], moved: Callable[[], Sequence[Line]]) -> list[int | None]:
    """For each line of the copy, where it is held: an index below ``len(lines)`` in the file, a higher one among the moved
    lines, None when it is lost."""
    found = match_held(lines, copy_lines, keys)
    if None in found:
        found = match_held([*lines, *moved()], copy_lines, keys)
    return found


def _put_back(
    persona_dir: Path, path: Path, copy: Path, copy_lines: list[Line], keys: Sequence[Key], moved: Callable[[], Sequence[Line]]
) -> None:
    """Under the file's append lock: judge again, keep damaged lines aside, rewrite the file with the lost records, keep the old
    copy in ``damaged_files/``, report, make the new copy."""
    moved = cache(moved)  # the yearly archives are read once under the lock: a chat turn may be waiting for it
    with file_lock(path, blocking=False, raise_refusal=True) as locked:
        if not locked:
            logger.info("daily copy: %s is locked, the put-back waits for the next run", path.name)
            return
        live_st = stat_path(path)
        data, key = (b"", None) if live_st is None else read_bytes_stat(path)
        mode = stat_path(copy).mode if live_st is None else live_st.mode
        lines = split_jsonl(data, path)
        lost = _matches(lines, copy_lines, keys, moved).count(None)
        if not lost:
            if key is not None:
                _write_copy(copy, data, key[1], mode)
            return
        parts = relative_to_persona(persona_dir, path).parts
        plan = decide_lines([(text, record is not None) for text, record in lines], is_fail_closed_jsonl(parts))
        if plan.kept:
            keep_lines_aside(path, persona_dir, plan.kept)
        kept_lines = [(text, classify_line(text).data) for text in plan.out]
        merged = _merge(plan.out, copy_lines, _matches(kept_lines, copy_lines, keys, moved))
        data = jsonl_lines_bytes(merged)
        write_jsonl_bytes(path, data, mode=mode)
        old = None
        try:
            old = link_aside(copy, persona_dir, _filename_safe_timestamp(datetime.now(UTC)))
        finally:  # the log is already repaired: the row is written even when the old copy cannot be kept aside
            report_anomaly(
                persona_dir,
                BrainAnomaly(
                    timestamp=datetime.now(UTC),
                    file=path.name,
                    kind="json_parse_error",
                    action="records_put_back",
                    quarantine_path=None if old is None else old.relative_to(persona_dir).as_posix(),
                    likely_cause="unknown",
                    detail=f"{lost} record(s) the log had lost are in it again, from its daily copy",
                ),
            )
        _write_copy(copy, data, read_bytes_stat(path)[1][1], mode)


def _merge(lines: Sequence[str], copy_lines: Sequence[Line], found: Sequence[int | None]) -> list[str]:
    """``lines`` (the file's, in their order) with the lost lines of the copy put in: each before the first line of the file that
    is a later line of the copy, the rest after the last such line and ahead of the newer ones (at the start when there is none)."""
    anchor = {i: j for j, i in enumerate(found) if i is not None and i < len(lines)}
    lost = deque((j, copy_lines[j][0]) for j, i in enumerate(found) if i is None)
    end = max(anchor, default=-1) + 1
    merged: list[str] = []
    for i, text in enumerate(lines[:end]):
        if i in anchor:
            while lost and lost[0][0] < anchor[i]:
                merged.append(lost.popleft()[1])
        merged.append(text)
    merged.extend(text for _j, text in lost)
    merged.extend(lines[end:])
    return merged


def _write_copy(copy: Path, data: bytes, mtime_ns: int, mode: int) -> None:
    """Write ``data`` beside the copy, read it back, give it the file's modified time and only then replace the copy."""
    make_dirs(copy.parent)
    staged = copy.with_name(f"{copy.name}.next")
    save_bytes_atomic(staged, data, mode=mode)
    if read_bytes_stat(staged)[0] != data:
        raise OSError(f"{staged}: the copy read back differs from what was written")
    set_mtime_ns(staged, mtime_ns)
    replace_file(staged, copy)  # atomic-write: ok -- publishes the finished, read-back copy by rename


def _archived_lines(persona_dir: Path, stem: str) -> list[Line]:
    """Every line of the yearly archives of ``stem``. An archive that cannot be read, or stays damaged, raises ``OSError``: what it
    holds is unknown, so nothing may be called lost."""
    lines: list[Line] = []
    for archive in year_archives(persona_dir, stem):
        read = read_year_archive(archive, persona_dir)
        if read.damaged and read_year_archive(archive, persona_dir, repair=False).damaged:
            raise OSError(f"{archive} is damaged and could not be repaired")
        lines.extend(read.rows)
    return lines
