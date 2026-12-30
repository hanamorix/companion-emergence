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

A conversation is judged after the conversation that continued it, and its buffer after its segments: when one of those waits,
the buffer waits, so no turn is put back twice. The step runs for every conversation in the compaction tick, and for one
conversation before every rewrite, rollover, close or delete of its buffer (``ingest.buffer.keep_damaged_turns_aside``), so a
summary written meanwhile cannot hide a lost one. Its answer (:class:`Unsettled`) keeps two things apart: something is lost
and not put back, or that cannot be told (the conversation waits); nothing is lost and only the new copy could not be written
(it does not wait). A file whose copy is already a member of ``backups/conversations.zip``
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
  for a member already held);
- while a copy cannot be written (a full disk, no permission) its conversation is still shortened, so a summary written
  meanwhile has no copy until the fault is gone; holding it back would protect nothing that is lost;
- two processes running the step for one conversation share the name of the unfinished copy, so one of them can fail to write
  its copy; the bytes published are still one whole judged read.
"""

from __future__ import annotations

import itertools
import logging
from collections import deque
from collections.abc import Callable, Hashable, Sequence
from contextlib import nullcontext
from datetime import UTC, datetime
from functools import cache, partial
from pathlib import Path
from typing import NamedTuple

from brain import dev_constants
from brain.health.anomaly import BrainAnomaly
from brain.health.backup_zip import member_names
from brain.health.json_io import (
    JsonFileError,
    Recovery,
    jsonl_lines_bytes,
    keep_lines_aside,
    split_jsonl,
    system_error,
    write_jsonl_bytes,
)
from brain.health.jsonl_nul_repair import append_locks, compaction_marker, decide_lines
from brain.health.jsonl_reader import classify_line
from brain.health.log_rotation import match_held, read_year_archive, year_archives
from brain.health.report import report_anomaly, report_io_fault
from brain.ingest.buffer import (
    NotNow,
    archive_files,
    conversation_file_session,
    successor_chain,
    turn_identity,
)
from brain.utils.atomic_write import save_bytes_atomic
from brain.utils.damaged_files import is_fail_closed_jsonl, link_aside
from brain.utils.file_ops import (
    list_dir,
    make_dirs,
    read_bytes_stat,
    replace_file,
    set_mtime_ns,
    stat_path,
)
from brain.utils.log_throttle import without_messages
from brain.utils.time import _filename_safe_timestamp

logger = logging.getLogger(__name__)

Line = tuple[str, dict | None]  # as `split_jsonl` yields a line: its text, and its record (None for a bad line)
Key = Callable[[Line], Hashable | None]

ACTIVE_FOLDER = "active_conversations"
ARCHIVE_FOLDER = "archived_conversations"
NOT_SHORTENED = "this conversation cannot be folded until this file is fixed"


class Unsettled(NamedTuple):
    """What the step could not finish, by conversation."""

    held: dict[str, NotNow]  # something is lost and not put back, or that cannot be told
    stale: set[str]  # nothing is lost: only the new copy could not be written


class _CopyNotWrittenError(OSError):
    """The file has lost nothing; its new copy could not be made."""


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


def run_daily_copies(persona_dir: Path) -> None:
    """The daily step for every conversation file and every log of :data:`DAILY_COPY_LOGS`, by name, so a missing file whose copy
    exists is found.

    A file, copy or moved-to file that cannot be read leaves that file as it is and is reported; the other files go on."""
    try:
        run_conversation_copies(persona_dir)
    except Exception:  # noqa: BLE001 - the logs, and the compaction after this step, go on
        logger.error("daily copy: the conversation files failed", exc_info=without_messages())
    for name, log in DAILY_COPY_LOGS.items():
        keys: list[Key] = [_text] if log.id_field is None else [_text, partial(_record_id, log.id_field)]
        moved = list if log.archive_stem is None else partial(_archived_lines, persona_dir, log.archive_stem)
        _settle_file(persona_dir, persona_dir / name, keys=keys, moved=moved)


def _note(persona_dir: Path, sid: str) -> str | None:
    """:data:`NOT_SHORTENED` for a conversation with a live buffer; an ended one is not shortened anyway."""
    return NOT_SHORTENED if _there(persona_dir / ACTIVE_FOLDER / f"{sid}.jsonl") else None


def _at_fault(exc: BaseException, path: Path) -> Path:
    """The file or folder ``exc`` names, when it is there; else ``path``, the one being looked at (a temp file is gone by now)."""
    name = getattr(exc, "path", None) or getattr(exc, "filename", None)
    return Path(name) if name is not None and _there(Path(name)) else path


def _there(path: Path) -> bool:
    """Whether ``path`` exists; one that cannot be looked at does."""
    try:
        return stat_path(path) is not None
    except OSError:
        return True


def _relative(persona_dir: Path, path: Path) -> Path:
    """``path``, built from ``persona_dir``, as spelled below it. No link is followed: a conversation folder linked to another
    place is backed up and judged like any other."""
    return path.relative_to(persona_dir)


def _held(persona_dir: Path, path: Path, exc: BaseException, note: str | None) -> NotNow:
    """Report that ``path`` is at fault and return the answer that names it."""
    relative = _relative(persona_dir, path).as_posix()
    report_io_fault(persona_dir, path, exc, file=None if note is None else relative, note=note)
    return NotNow(relative, _reason(exc, path))


def _reason(exc: BaseException, path: Path) -> str:
    """What is wrong with ``path``, for the answer to a conversation that cannot be folded."""
    if isinstance(exc, JsonFileError) and exc.kind != "io":
        return "its contents are damaged"
    if isinstance(exc, OSError):
        return str(system_error(exc, path))
    return "an unexpected error"


def _settle_file(
    persona_dir: Path,
    path: Path,
    *,
    keys: Sequence[Key],
    moved: Callable[[], Sequence[Line]],
    head: Callable[[Line], bool] | None = None,
    note: str | None = None,
    marker_held: bool = False,
    lock_held: bool = False,
    wait_registry: bool = True,
) -> tuple[NotNow | None, bool]:
    """:func:`daily_copy` for one file of a run; an error is reported or logged, never raised. Returns why the file waits (None:
    it does not) and whether only its new copy could not be written. ``note`` marks a conversation file: its report names the
    file at fault and says what follows."""
    try:
        done = daily_copy(
            persona_dir,
            path,
            keys=keys,
            moved=moved,
            head=head,
            marker_held=marker_held,
            lock_held=lock_held,
            wait_registry=wait_registry,
        )
    except _CopyNotWrittenError as exc:
        logger.warning("daily copy: the copy of %s is not written: %s", path.name, exc, exc_info=without_messages())
        report_io_fault(persona_dir, path, exc)
        return None, True
    except OSError as exc:
        logger.warning("daily copy: %s left as it is: %s", path.name, exc, exc_info=without_messages())
        # A read through json_io names its file and has written that file's row (a yearly archive): named the same here, so the two
        # are one row (B5Q3).
        named = path if note is None and not isinstance(exc, JsonFileError) else _at_fault(exc, path)
        return _held(persona_dir, named, exc, note), False
    except Exception as exc:  # noqa: BLE001 - one file never stops the others, nor the compaction after this step
        logger.error("daily copy: %s failed", path.name, exc_info=without_messages())
        if note is None:
            return NotNow(_relative(persona_dir, path).as_posix()), False
        return _held(persona_dir, path, exc, note), False
    return (None if done else NotNow(None)), False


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


def run_conversation_copies(
    persona_dir: Path,
    only: set[str] | None = None,
    *,
    marker_held: bool = False,
    lock_held: bool = False,
    should_stop: Callable[[], bool] | None = None,
) -> Unsettled:
    """The daily step for the conversation files (7.8), for every conversation or for those of ``only`` (with the conversations
    that continued them).

    ``marker_held`` and ``lock_held``: the caller holds the compaction marker or the append lock of the buffers of ``only`` (not
    of the conversations that continued them). With ``lock_held`` no put-back waits for the registry lock.

    ``should_stop`` is asked between two conversations; after a stop, those not reached are held (not now)."""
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

    try:
        buffers, segments = unzipped(ACTIVE_FOLDER), unzipped(ARCHIVE_FOLDER)
    except OSError as exc:  # a folder that cannot be listed: what any conversation has lost cannot be told
        logger.warning("daily copy: the conversation files cannot be listed: %s", exc, exc_info=without_messages())
        why = _held(persona_dir, _at_fault(exc, persona_dir / ACTIVE_FOLDER), exc, NOT_SHORTENED)
        return Unsettled(dict.fromkeys(only or (), why), set())
    judged: dict[str, NotNow | None] = {}
    stale: set[str] = set()
    wanted = [sid for sid in sorted(buffers.keys() | segments.keys()) if only is None or sid in only]
    for position, sid in enumerate(wanted):
        if position and should_stop is not None and should_stop():
            judged.update({left: NotNow(None) for left in wanted[position:] if left not in judged})
            break
        chain = [sid]
        waiting: NotNow | None = None
        if sid in buffers:
            try:
                chain.extend(successor_chain(persona_dir, sid, recover=Recovery.RAISE))  # json-io: ok -- 2.3: reported, left
            except (OSError, ValueError) as exc:  # the buffer waits; the segments are still looked after
                logger.warning("daily copy: the conversation that continued %s cannot be told: %s", sid, exc)
                fault = _at_fault(exc, persona_dir / ACTIVE_FOLDER / buffers[sid][0])
                chain, waiting = [sid], _held(persona_dir, fault, exc, _note(persona_dir, sid))
        for link in reversed(chain):  # the live end first: a turn is judged against a conversation that is already whole
            if link not in judged:
                here = only is not None and link in only
                judged[link] = _settle_conversation(
                    persona_dir,
                    link,
                    buffers,
                    segments,
                    waiting,
                    stale,
                    marker_held=marker_held and here,
                    lock_held=lock_held and here,
                    wait_registry=not lock_held,
                )
            waiting = judged[link]
    return Unsettled({sid: why for sid, why in judged.items() if why is not None}, stale)


def _settle_conversation(
    persona_dir: Path,
    sid: str,
    buffers: dict[str, list[str]],
    segments: dict[str, list[str]],
    waiting: NotNow | None,
    stale: set[str],
    *,
    marker_held: bool,
    lock_held: bool,
    wait_registry: bool,
) -> NotNow | None:
    """One conversation's files: the segments first, then the buffer, which waits when they or the conversation that continued it
    (``waiting``) do, or an archived turn could end up in both. Returns why it waits, a reason that names a file first, and adds
    ``sid`` to ``stale`` when a copy could not be written."""
    note = _note(persona_dir, sid)
    reasons = [] if waiting is None else [waiting]

    def settle(path: Path, **how) -> None:
        why, unwritten = _settle_file(persona_dir, path, note=note, **how)
        if why is not None:
            reasons.append(why)
        if unwritten:
            stale.add(sid)

    for name in segments.get(sid, []):
        settle(persona_dir / ARCHIVE_FOLDER / name, keys=[_text], moved=list)
    for name in buffers.get(sid, []):
        if not reasons:
            settle(
                persona_dir / ACTIVE_FOLDER / name,
                keys=[_turn],
                moved=partial(_moved_turns, persona_dir, sid),
                head=_is_summary,
                marker_held=marker_held,
                lock_held=lock_held,
                wait_registry=wait_registry,
            )
    return next((why for why in reasons if why.file is not None), reasons[0]) if reasons else None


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
    return copy is None or (copy.is_file and copy.size == 0) or (live is not None and live.size > 0)


def daily_copy(
    persona_dir: Path,
    path: Path,
    *,
    keys: Sequence[Key],
    moved: Callable[[], Sequence[Line]],
    head: Callable[[Line], bool] | None = None,
    marker_held: bool = False,
    lock_held: bool = False,
    wait_registry: bool = True,
) -> bool:
    """The daily step for one file; False when a put-back waits for the next run (``marker_held``, ``lock_held``,
    ``wait_registry``: as :func:`_put_back` takes them). ``keys`` say how a record is known, tried in order
    (:func:`~brain.health.log_rotation.match_held`); ``moved`` gives the lines the app itself moved out of the file, and is called
    only when the file does not hold every record of the copy; ``head`` marks the row that stands first and whose text the app
    replaces, so only its absence from an existing file counts. Raises ``OSError`` when the file, the copy or a moved line's file
    cannot be read or written."""
    relative = _relative(persona_dir, path)
    copy = persona_dir / dev_constants.BACKUPS_DIRNAME / relative
    copy_st, live_st = stat_path(copy), stat_path(path)
    # unchanged: two files of one size and time. Windows gives a folder size 0, and a folder in a file's place is never unchanged.
    if copy_st is not None and live_st is not None and copy_st.is_file and live_st.is_file:
        if (live_st.size, live_st.mtime_ns) == (copy_st.size, copy_st.mtime_ns):
            return True
    live = None
    if live_st is not None:
        data, key = read_bytes_stat(path)  # the bytes judged are the bytes copied; the time is the one they were read at
        live = (data, key[1], live_st.mode)
    if copy_st is None:
        if live is not None and live[0]:  # an empty file holds nothing to lose: no copy of it is made
            _write_copy(copy, *live)
        return True
    copy_data = read_bytes_stat(copy)[0]
    if live is None or not live[0].startswith(copy_data):  # a file that only grew begins with its copy: nothing can be lost
        copy_lines = [line for line in split_jsonl(copy_data, copy) if line[1] is not None]
        lines = [] if live is None else split_jsonl(live[0], path)
        head_row, body = _split_head(copy_lines, head)
        headless = live is not None and head_row is not None and not any(head(line) for line in lines)
        if headless or None in _matches(lines, body, keys, moved):
            return _put_back(
                persona_dir,
                path,
                copy,
                copy_lines,
                keys,
                moved,
                head,
                marker_held=marker_held,
                lock_held=lock_held,
                wait_registry=wait_registry,
            )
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
    *,
    marker_held: bool,
    lock_held: bool,
    wait_registry: bool,
) -> bool:
    """Under the file's locks: judge again, keep damaged lines aside, rewrite the file with the lost records, keep the old copy in
    ``damaged_files/``, report, make the new copy. False when the file is busy. A lock the caller holds (``marker_held``,
    ``lock_held``) is not taken again; a held append lock counts as held also where the filesystem refuses locks and
    ``session_append_lock`` runs on without it, as every append does there."""
    moved = cache(moved)  # read once under the locks: a chat turn may be waiting for them
    parts = _relative(persona_dir, path).parts
    with nullcontext(True) if marker_held else compaction_marker(persona_dir, parts) as free:
        if not free:
            logger.info("daily copy: %s is being compacted, the put-back waits for the next run", path.name)
            return False
        locks = append_locks(path, parts, blocking=False, raise_refusal=True, wait_registry=wait_registry)
        with nullcontext(True) if lock_held else locks as locked:
            if not locked:
                logger.info("daily copy: %s is locked, the put-back waits for the next run", path.name)
                return False
            live_st = stat_path(path)
            data, key = (b"", None) if live_st is None else read_bytes_stat(path)
            mode = stat_path(copy).mode if live_st is None else live_st.mode
            lines = split_jsonl(data, path)
            head_row, body = _split_head(copy_lines, head)
            found = _matches(lines, body, keys, moved)
            lost = found.count(None)
            headless = head_row is not None and (lost > 0 or live_st is not None) and not any(head(line) for line in lines)
            if not lost and not headless:
                if key is not None:
                    _write_copy(copy, data, key[1], mode)
                return True
            plan = decide_lines([(text, record is not None) for text, record in lines], is_fail_closed_jsonl(parts))
            # Only the summary is missing, from a file made anew (no line of the copy is in it) after the app itself moved that
            # summary, as for a late message to a rolled-over conversation: it is put back, and nothing was lost to report.
            # Accepted edge (#838, P4): a later summary lost from a file that keeps none of the copy's turns reads the same.
            nothing_lost = (
                headless and not lost and not plan.kept and not any(i is not None and i < len(lines) for i in found)
                and _was_moved(head_row, head, moved)
            )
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
            except OSError as exc:  # the old copy stays where it is; only the new one is not made
                raise _CopyNotWrittenError(f"{copy}: the old daily copy cannot be kept aside: {exc}") from exc
            finally:  # the file is already repaired: the row is written even when the old copy cannot be kept aside
                if not nothing_lost:
                    report_anomaly(
                        persona_dir,
                        BrainAnomaly(
                            timestamp=datetime.now(UTC),
                            file=path.name,
                            kind="json_parse_error",
                            action="records_put_back",
                            quarantine_path=None if old is None else old.relative_to(persona_dir).as_posix(),
                            likely_cause="unknown",
                            detail=(
                                "1 record the file had lost is in it again, from its daily copy"
                                if lost + headless == 1
                                else f"{lost + headless} records the file had lost are in it again, from its daily copy"
                            ),
                        ),
                    )
            _write_copy(copy, data, read_bytes_stat(path)[1][1], mode)
    return True


def _was_moved(row: str, head: Callable[[Line], bool], moved: Callable[[], Sequence[Line]]) -> bool:
    """Whether the app itself moved the head row ``row`` out of the file: it stands among the moved lines."""
    wanted = turn_identity(classify_line(row).data)
    return any(line[1] is not None and head(line) and turn_identity(line[1]) == wanted for line in moved())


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
    """Write ``data`` beside the copy, read it back, give it the file's modified time and only then replace the copy. Called only
    for a file that has lost nothing, so a failure (:class:`_CopyNotWrittenError`) does not make its conversation wait."""
    staged = copy.with_name(f"{copy.name}.next")
    try:
        make_dirs(copy.parent)
        save_bytes_atomic(staged, data, mode=mode)
        if read_bytes_stat(staged)[0] != data:
            raise OSError(f"{staged}: the daily copy read back differs from what was written")
        set_mtime_ns(staged, mtime_ns)
        replace_file(staged, copy)  # atomic-write: ok -- publishes the finished, read-back copy by rename
    except OSError as exc:
        raise _CopyNotWrittenError(str(exc)) from exc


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
