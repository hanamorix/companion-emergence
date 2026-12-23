"""The daily copy of each append-only log and conversation file, and the put-back of the records a file lost (#838 spec 7.7,
7.8, build answers B16Q1, B16Q2, B16Q3).

One copy per file, ``backups/<the file's path relative to the persona folder>``, made by the compaction job before it compacts.
The step first asks: does the copy hold a good record the live file has lost? A record is lost when it is in the copy, is not
in the live file, and is not where the app itself moves that file's records. Nothing lost: the copy is replaced by the live
file. Something lost: the records are put back into the live file in the copy's order and ahead of newer ones, the old copy is
kept in ``damaged_files/`` for 14 days, a new copy is made and one row is reported. So the only good copy is never replaced by
a poorer file.

What a record is, and where the app moves it:

- A log of :data:`DAILY_COPY_LOGS`: its exact text and, where it has one, its id; repeats are counted and the live file's version
  of a record wins. The audit logs' records may be in their yearly archives.
- An archive segment in ``archived_conversations/``: its exact text.
- A buffer in ``active_conversations/``: its turns, each known by time, speaker and text. A turn may be in the conversation's
  archive segments, or in the conversation that continued it (``rolled_to``). The summary row's text is not compared (the app
  replaces it), but a buffer without one whose copy has one has lost it and gets it back, first in the file. A missing buffer
  takes the same test: every turn held elsewhere is the normal end of a conversation.

A conversation is judged after the conversation that continued it, and its buffer after its segments: when one of those is not
settled, the buffer waits, so no turn is put back twice. A file whose copy is already a member of ``backups/conversations.zip``
is not copied again. Only lines the line judge accepts are taken from a copy. A damaged line in the live file is kept aside
before the rewrite, as the JSONL pass does it (``jsonl_nul_repair.decide_lines``).

A put-back runs under the file's append lock (and, for a buffer, the compaction marker and the registry lock, as the JSONL pass
does) and never waits for the marker or the append lock: a busy one leaves it for the next run, a filesystem that refuses the
lock is reported (one throttled row per file). A plain copy takes no lock: the bytes written are the bytes judged.

Accepted edges (P4), each also in the commit message:
- a log or conversation file deleted by hand comes back;
- a put-back returns records as of the last daily copy; the lines since that copy that the file lost are gone;
- "changed" is size or modified time (spec 7.8), so damage of the same size that leaves the time alone is seen at the next change;
- the process stopping between the rewrite of a file and the report row loses that row and the old copy (the file already
  holds its records);
- a buffer or segment written again under the sid of a conversation whose file is already in the zip gets no copy (7.8's rule
  for a member already held).
"""

from __future__ import annotations

import itertools
import logging
from collections import deque
from collections.abc import Callable, Hashable, Sequence
from datetime import UTC, datetime
from functools import cache, partial
from pathlib import Path
from typing import NamedTuple

from brain import dev_constants
from brain.health.anomaly import BrainAnomaly
from brain.health.backup_zip import member_names
from brain.health.json_io import (
    Recovery,
    jsonl_lines_bytes,
    keep_lines_aside,
    split_jsonl,
    write_jsonl_bytes,
)
from brain.health.jsonl_nul_repair import append_locks, compaction_marker, decide_lines
from brain.health.jsonl_reader import classify_line
from brain.health.log_rotation import match_held, read_year_archive, year_archives
from brain.health.report import report_anomaly, report_io_fault
from brain.ingest.buffer import (
    archive_files,
    conversation_file_session,
    successor_chain,
    turn_identity,
)
from brain.utils.atomic_write import save_bytes_atomic
from brain.utils.damaged_files import is_fail_closed_jsonl, link_aside, relative_to_persona
from brain.utils.file_ops import (
    list_dir,
    make_dirs,
    read_bytes_stat,
    replace_file,
    set_mtime_ns,
    stat_path,
)
from brain.utils.time import _filename_safe_timestamp

logger = logging.getLogger(__name__)

Line = tuple[str, dict | None]  # as `split_jsonl` yields a line: its text, and its record (None for a bad line)
Key = Callable[[Line], Hashable | None]

ACTIVE_FOLDER = "active_conversations"
ARCHIVE_FOLDER = "archived_conversations"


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
    "monologue_digest.jsonl": _Log(None, None),
    "consolidation_quarantine.jsonl": _Log(None, None),
}


def _text(line: Line) -> str:
    return line[0]


def _record_id(field: str, line: Line) -> str | None:
    value = (line[1] or {}).get(field)
    return value if isinstance(value, str) else None


def _is_summary(line: Line) -> bool:
    return line[1] is not None and line[1].get("speaker") == "summary"


def _turn(line: Line) -> str | None:
    """How a buffer's turn is known (``turn_identity``, as text so that any value can be counted); None for no turn."""
    return None if line[1] is None or _is_summary(line) else repr(turn_identity(line[1]))


def run_daily_copies(persona_dir: Path) -> set[str]:
    """The daily step for every conversation file and every log of :data:`DAILY_COPY_LOGS`, by name, so a missing file whose copy
    exists is found. Returns the sids of the conversations it could not settle (a put-back waits, or a file cannot be read).

    A file, copy or moved-to file that cannot be read leaves that file as it is and is reported; the other files go on."""
    unsettled: set[str] = set()
    try:
        unsettled = run_conversation_copies(persona_dir)
    except OSError as exc:  # a folder that cannot be listed; the logs, and the compaction after this step, go on
        logger.warning("daily copy: the conversation files cannot be listed: %s", exc, exc_info=True)
        report_io_fault(persona_dir, persona_dir / ACTIVE_FOLDER, exc)
    except Exception:  # noqa: BLE001 - as above
        logger.exception("daily copy: the conversation files failed")
    for name, log in DAILY_COPY_LOGS.items():
        keys: list[Key] = [_text] if log.id_field is None else [_text, partial(_record_id, log.id_field)]
        moved = list if log.archive_stem is None else partial(_archived_lines, persona_dir, log.archive_stem)
        _settle_file(persona_dir, persona_dir / name, keys=keys, moved=moved)
    return unsettled


def _settle_file(
    persona_dir: Path,
    path: Path,
    *,
    keys: Sequence[Key],
    moved: Callable[[], Sequence[Line]],
    head: Callable[[Line], bool] | None = None,
) -> bool:
    """:func:`daily_copy` for one file of a run: an error is reported or logged, never raised, and reads as not settled."""
    try:
        return daily_copy(persona_dir, path, keys=keys, moved=moved, head=head)
    except OSError as exc:
        logger.warning("daily copy: %s left as it is: %s", path.name, exc, exc_info=True)
        report_io_fault(persona_dir, path, exc)
    except Exception:  # noqa: BLE001 - one file never stops the others, nor the compaction after this step
        logger.exception("daily copy: %s failed", path.name)
    return False


def _conversation_files(persona_dir: Path, folder: str) -> dict[str, list[str]]:
    """The conversation files of ``folder`` by sid, live files and copies alike: ``{sid: [names, oldest first]}``. A buffer's folder
    holds only ``<sid>.jsonl`` names."""
    names = set(list_dir(persona_dir / folder)) | set(list_dir(persona_dir / dev_constants.BACKUPS_DIRNAME / folder))
    found: dict[str, list[tuple[int, str]]] = {}
    for name in names:
        parsed = conversation_file_session(name)
        if parsed is not None and (folder == ARCHIVE_FOLDER or parsed[1] == -1):
            found.setdefault(parsed[0], []).append((parsed[1], name))
    return {sid: [name for _rank, name in sorted(ranked)] for sid, ranked in found.items()}


def run_conversation_copies(persona_dir: Path, only: set[str] | None = None) -> set[str]:
    """The daily step for the conversation files (7.8), for every conversation or for those of ``only`` (with the conversations
    that continued them). Returns the sids it could not settle."""
    zip_path = persona_dir / dev_constants.BACKUPS_DIRNAME / dev_constants.CONVERSATIONS_BACKUP_ZIP
    try:
        zipped = member_names(zip_path)
    except OSError as exc:  # a damaged zip is not used: every file keeps its own copy
        logger.warning("daily copy: %s", exc)
        report_io_fault(persona_dir, zip_path, exc)
        zipped = set()

    def unzipped(folder: str) -> dict[str, list[str]]:
        files = _conversation_files(persona_dir, folder)
        kept = {sid: [n for n in names if f"{folder}/{n}" not in zipped] for sid, names in files.items()}
        return {sid: names for sid, names in kept.items() if names}

    buffers, segments = unzipped(ACTIVE_FOLDER), unzipped(ARCHIVE_FOLDER)
    settled: dict[str, bool] = {}
    for sid in sorted(buffers.keys() | segments.keys()):
        if only is not None and sid not in only:
            continue
        chain = [sid]
        ready = True
        if sid in buffers:
            try:
                chain.extend(successor_chain(persona_dir, sid, recover=Recovery.RAISE))  # json-io: ok -- 2.3: reported, left
            except (OSError, ValueError) as exc:  # the buffer waits; the segments are still looked after
                logger.warning("daily copy: the conversation that continued %s cannot be told: %s", sid, exc)
                report_io_fault(persona_dir, persona_dir / ACTIVE_FOLDER / buffers[sid][0], exc)
                chain, ready = [sid], False
        for link in reversed(chain):  # the live end first: a turn is judged against a conversation that is already whole
            if link not in settled:
                settled[link] = _settle_conversation(persona_dir, link, buffers, segments, ready)
            ready = settled[link]
    return {sid for sid, ok in settled.items() if not ok}


def _settle_conversation(
    persona_dir: Path, sid: str, buffers: dict[str, list[str]], segments: dict[str, list[str]], ready: bool
) -> bool:
    """One conversation's files: the segments first, then the buffer, which waits unless they and (``ready``) the conversation
    that continued it are settled, or an archived turn could end up in both."""
    ok = True
    for name in segments.get(sid, []):
        ok = _settle_file(persona_dir, persona_dir / ARCHIVE_FOLDER / name, keys=[_text], moved=list) and ok
    for name in buffers.get(sid, []):
        ok = ok and ready and _settle_file(
            persona_dir,
            persona_dir / ACTIVE_FOLDER / name,
            keys=[_turn],
            moved=partial(_moved_turns, persona_dir, sid),
            head=_is_summary,
        )
    return ok and ready


def _file_lines(path: Path) -> list[Line]:
    """The lines of one file, none for a missing file; ``OSError`` for one that cannot be read."""
    try:
        data = read_bytes_stat(path)[0]
    except FileNotFoundError:
        return []
    return split_jsonl(data, path)


def _moved_turns(persona_dir: Path, sid: str) -> list[Line]:
    """Every line where the app itself moves a turn of buffer ``sid``: its archive segments, then each conversation that continued
    it, buffer first. A buffer is read before its segments and those before the next pointer, so a compaction or a rollover that
    runs meanwhile cannot hide a turn: what left the file already read is in one read later."""
    lines: list[Line] = []
    successors = successor_chain(persona_dir, sid, recover=Recovery.RAISE)  # json-io: ok -- 2.3: the caller reports it
    for link in itertools.chain([sid], successors):
        if link != sid:
            lines.extend(_file_lines(persona_dir / ACTIVE_FOLDER / f"{link}.jsonl"))
        for path in archive_files(persona_dir, link):
            lines.extend(_file_lines(path))
    return lines


def ghost_may_be_deleted(persona_dir: Path, sid: str) -> bool:
    """Whether buffer ``sid`` is really empty (no line at all, a damaged one included) and its copy holds no summary or turn that
    is nowhere the app moves turns. False also when that cannot be told."""
    copy = persona_dir / dev_constants.BACKUPS_DIRNAME / ACTIVE_FOLDER / f"{sid}.jsonl"
    try:
        if _file_lines(persona_dir / ACTIVE_FOLDER / f"{sid}.jsonl"):
            return False
        lines = [line for line in _file_lines(copy) if line[1] is not None]
        if not lines:
            return True
        if any(_is_summary(line) for line in lines):
            return False
        return None not in match_held(_moved_turns(persona_dir, sid), lines, [_turn])
    except (OSError, ValueError) as exc:
        logger.warning("daily copy: whether session %s may be deleted cannot be told: %s", sid, exc)
        return False


def ghost_is_work(persona_dir: Path, sid: str) -> bool:
    """Whether a buffer with no readable turns is work for the ghost clean-up: it has bytes (damaged lines), or no copy holds
    anything. An emptied buffer with a copy is the daily step's, so it does not make the clean-up due at every idle pass."""
    copy = stat_path(persona_dir / dev_constants.BACKUPS_DIRNAME / ACTIVE_FOLDER / f"{sid}.jsonl")
    live = stat_path(persona_dir / ACTIVE_FOLDER / f"{sid}.jsonl")
    return copy is None or copy.size == 0 or (live is not None and live.size > 0)


def daily_copy(
    persona_dir: Path,
    path: Path,
    *,
    keys: Sequence[Key],
    moved: Callable[[], Sequence[Line]],
    head: Callable[[Line], bool] | None = None,
) -> bool:
    """The daily step for one file; False when a put-back waits for the next run. ``keys`` say how a record is known, tried in order
    (:func:`~brain.health.log_rotation.match_held`); ``moved`` gives the lines the app itself moved out of the file, and is called
    only when the file does not hold every record of the copy; ``head`` marks the row that stands first and whose text the app
    replaces, so only its absence from an existing file counts. Raises ``OSError`` when the file, the copy or a moved line's file
    cannot be read or written."""
    relative = relative_to_persona(persona_dir, path)
    copy = persona_dir / dev_constants.BACKUPS_DIRNAME / relative
    copy_st, live_st = stat_path(copy), stat_path(path)
    if copy_st is not None and live_st is not None and (live_st.size, live_st.mtime_ns) == (copy_st.size, copy_st.mtime_ns):
        return True
    live = None
    if live_st is not None:
        data, key = read_bytes_stat(path)  # the bytes judged are the bytes copied; the time is the one they were read at
        live = (data, key[1], live_st.mode)
    if copy_st is None:
        if live is not None:
            _write_copy(copy, *live)
        return True
    copy_data = read_bytes_stat(copy)[0]
    if live is None or not live[0].startswith(copy_data):  # a file that only grew begins with its copy: nothing can be lost
        copy_lines = [line for line in split_jsonl(copy_data, copy) if line[1] is not None]
        lines = [] if live is None else split_jsonl(live[0], path)
        head_row, body = _split_head(copy_lines, head)
        headless = live is not None and head_row is not None and not any(head(line) for line in lines)
        if headless or None in _matches(lines, body, keys, moved):
            return _put_back(persona_dir, path, copy, copy_lines, keys, moved, head)
    if live is not None:
        _write_copy(copy, *live)
    return True


def _split_head(lines: Sequence[Line], head: Callable[[Line], bool] | None) -> tuple[str | None, list[Line]]:
    """The first head row's text (None without one) and the other lines."""
    if head is None:
        return None, list(lines)
    heads = [line for line in lines if head(line)]
    return (heads[0][0] if heads else None), [line for line in lines if not head(line)]


def _matches(lines: Sequence[Line], copy_lines: Sequence[Line], keys: Sequence[Key], moved: Callable[[], Sequence[Line]]) -> list[int | None]:
    """For each line of the copy, where it is held: an index below ``len(lines)`` in the file, a higher one among the moved
    lines, None when it is lost."""
    found = match_held(lines, copy_lines, keys)
    if None in found:
        found = match_held([*lines, *moved()], copy_lines, keys)
    return found


def _put_back(
    persona_dir: Path,
    path: Path,
    copy: Path,
    copy_lines: list[Line],
    keys: Sequence[Key],
    moved: Callable[[], Sequence[Line]],
    head: Callable[[Line], bool] | None,
) -> bool:
    """Under the file's locks: judge again, keep damaged lines aside, rewrite the file with the lost records, keep the old copy in
    ``damaged_files/``, report, make the new copy. False when the file is busy."""
    moved = cache(moved)  # read once under the locks: a chat turn may be waiting for them
    parts = relative_to_persona(persona_dir, path).parts
    with compaction_marker(persona_dir, parts) as free:
        if not free:
            logger.info("daily copy: %s is being compacted, the put-back waits for the next run", path.name)
            return False
        with append_locks(path, parts, blocking=False, raise_refusal=True) as locked:
            if not locked:
                logger.info("daily copy: %s is locked, the put-back waits for the next run", path.name)
                return False
            live_st = stat_path(path)
            data, key = (b"", None) if live_st is None else read_bytes_stat(path)
            mode = stat_path(copy).mode if live_st is None else live_st.mode
            lines = split_jsonl(data, path)
            head_row, body = _split_head(copy_lines, head)
            lost = _matches(lines, body, keys, moved).count(None)
            headless = head_row is not None and (lost > 0 or live_st is not None) and not any(head(line) for line in lines)
            if not lost and not headless:
                if key is not None:
                    _write_copy(copy, data, key[1], mode)
                return True
            plan = decide_lines([(text, record is not None) for text, record in lines], is_fail_closed_jsonl(parts))
            if plan.kept:
                keep_lines_aside(path, persona_dir, plan.kept)
            kept_lines = [(text, classify_line(text).data) for text in plan.out]
            rows = [line for line in kept_lines if head is None or not head(line)]
            top = [text for text, record in kept_lines if head is not None and head((text, record))]
            if headless and not top:  # the NUL step may have recovered it
                top = [head_row]
            data = jsonl_lines_bytes(top + _merge([text for text, _ in rows], body, _matches(rows, body, keys, moved)))
            make_dirs(path.parent)
            write_jsonl_bytes(path, data, mode=mode)
            old = None
            try:
                old = link_aside(copy, persona_dir, _filename_safe_timestamp(datetime.now(UTC)))
            finally:  # the file is already repaired: the row is written even when the old copy cannot be kept aside
                report_anomaly(
                    persona_dir,
                    BrainAnomaly(
                        timestamp=datetime.now(UTC),
                        file=path.name,
                        kind="json_parse_error",
                        action="records_put_back",
                        quarantine_path=None if old is None else old.relative_to(persona_dir).as_posix(),
                        likely_cause="unknown",
                        detail=f"{lost + headless} record(s) the file had lost are in it again, from its daily copy",
                    ),
                )
            _write_copy(copy, data, read_bytes_stat(path)[1][1], mode)
    return True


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
