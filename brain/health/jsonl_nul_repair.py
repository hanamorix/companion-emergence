"""The JSONL pass (#838 spec 4.1 to 4.4, which extends the NUL repair of #618).

A reader that meets a damaged JSONL line only skips it for that read. This pass, run at each run of the maintenance job, moves
the line out of the file: for each file that holds one it keeps the line's exact bytes aside (``json_io.keep_lines_aside``, into
``damaged_files/<stamp>/...``, one report row) and then rewrites the file from its good lines (``json_io.rewrite_jsonl_lines``, which the emotion engine's change-log repair also uses). The order
is the spec's: the keep-aside is on disk before the rewrite, and the rewrite is a re-read and a rewrite under the file's lock.

The walk is the #618 repair's: every ``*.jsonl`` and rotated ``*.jsonl.N`` under the persona folder, symlinks skipped, the
top-level ``state/`` folder left to the emotion engine (its queue is read by line position and appended under its own
``state_lock``; its drain and ``read_changes`` repair their own lines, spec 4.6). New: the persona root's ``damaged_files/``,
``backups/`` and ``recover-backup-<ts>/`` folders are skipped (``damaged_files.is_skipped_dir_name``, the one list, which holds
copies that look live), and so are the pending queue's own files (the queue keeps its own damaged lines on every claim and drain).
Also walked (#838 spec 9.1, step 16): the yearly archives ``<stem>.<YYYY>.jsonl.gz`` (``log_rotation.is_year_archive_name``, anchored, so
``<archive>.bak1`` and ``x.jsonl.1.gz`` are not), each repaired by ``log_rotation.repair_year_archive`` under its own heal lock and not read
again in this process while its size and modified time are unchanged (``_CLEAN_ARCHIVES``).

NUL step (4.2). A damaged line that holds NUL bytes is first cleared of them with the #618 filter (a run inside a line becomes one
newline, so a record a run swallowed comes back whole). The pieces that then read replace the line; the whole original line is
kept aside either way. [#838 s14 E4] The original bytes of every line the pass changes or removes are kept (4.2's last sentence,
"keep-aside runs only when the line still fails after clearing", is not read as dropping the original of a repaired line).

The fail-closed set (``damaged_files.is_fail_closed_jsonl``, #646, S75). In those files an ordinary damaged line is moved aside
like anywhere else; a line that is valid JSON the parser cannot load is left in place, because the reader's abort on it is relied
on by a caller that rewrites, deletes or takes a safety set from what it reads. That line's report is the reader's abort.

Locks. The verdict is on a read under the file's append lock (so a line still being appended is never judged damaged), the
keep-aside runs with NO persona-file lock held (its report row goes to ``heartbeats.log.jsonl``, which this pass also walks, and a
file lock is not re-entrant), and the rewrite is a second locked re-read that must find only lines the keep-aside already holds.
A session buffer (``active_conversations/<sid>.jsonl``) also needs the compaction marker, which compaction takes instead of the
append lock, and the registry lock, in the order ``chat/rollover.py`` takes them: marker, registry lock, file lock. The marker is
held across the three steps. A file whose marker another process holds, or that changed between the steps, is left for the next cycle.

The resume position [#838 B7 S14M]. The pass keeps a saved position through ``brain.bridge.job_progress`` (job ``jsonl_pass``, the
file ``cadence/jsonl_pass_progress.json``, as forgetting keeps its own): after each file it has scanned it saves the file's path
(relative, posix). The maintenance job stops the pass between files when chat is active and then reports PAUSED, so its clock
does not advance; forgetting, which ran before the pass, is not run again as a full new pass because its job_progress file holds a
completion record (each repeat adds one to a fading memory's ``consecutive_low_passes``, and at ``LOST_PASS_COUNT`` the memory is
deleted; [#838 B9]). The next run, at the next quiet moment, resumes after the saved file; a persona too large for one quiet moment
is walked one stretch per quiet moment until the walk ends. The order is the walk's own: the files of a
folder (by name) before its sub-folders (by name), recursively (``_walk_key``), so the position is a keyset and stays meaningful
when files appear or vanish. The position is cleared when a walk ends without a pause (a position past the last file ends one at
once), so the next run starts again at the first file. A missing, corrupt or odd position starts at the first file. The position is
saved after a file is done, so it is never ahead of the work: a crash between the save and the next file loses nothing, a crash
inside a file does that file again (E2), and a failed save only resumes further back. A file skipped, failed, or created before the position waits for the next cycle (the walk's next start), not the next run.

Accepted edges, each also in the commit message:
- [#838 s14 E2] (4.1, A-25) a crash or a failed rewrite after the keep-aside leaves the damaged line in its file; the next time the pass
  reaches the file (the next run after a crash, the next cycle after a failure) it keeps it aside again, into the file of its own
  stamp folder: one more folder, file, lock sidecar and row each time until the fault clears.
- [#838 s14 E3, changed by B7 S14M] (4.4) a line damaged by an unclean stop is skipped by readers until the pass reaches its file,
  which for a persona too large for one stretch can take several maintenance runs; a run reads the candidate files after the saved
  position and skips none because its size and modified time are unchanged (same-length damage the app did not write would be
  missed by that test).
- [#838 s14 E5] a rewritten file is normalised: blank and whitespace-only lines, a UTF-8 BOM and CRLF line ends go (the pass writes
  the lines ``iter_jsonl_raw`` yields); no app writer writes them. The file keeps its permission bits.
- [#838 s14 E6] a file whose filesystem refuses the lock or whose compaction marker is held is left for the next cycle: a persona
  whose marker is always held, or whose filesystem refuses locks, is never repaired.
- [#838 s14 E7] the change-log folder of spec 8.4 has no skip entry yet: its name constant arrives with the step that creates it.
- [#838 s14 E9] a damaged file's lines are held in memory while it is rewritten (the #618 repair streamed in chunks), and the
  unlocked scan of every candidate file runs on the maintenance thread with the pause hook asked between files only. [#838 B7 S14M]
  The memory of one damaged file: a 7.5 MB file took 3.2 s and about 24 MB more at peak, measured on an SSD only; the hard-disk
  figure is not measured. It is accepted because the pass runs only in the background, at quiet moments.
- [#838 s14 E11] the keep-aside runs between two locked reads, so a file that changes in between is left for the next cycle, which
  keeps the same lines aside again (the duplicate of E2).
- [#838 s14 E12] while it reads, keeps aside and rewrites one damaged session buffer the pass holds the registry lock (a lock every
  live-turn persist and rollover of every session takes); only a damaged session buffer reaches it, and the span is not bounded.
"""

from __future__ import annotations

import io
import logging
import os
import re
from collections import Counter
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, ExitStack, contextmanager, nullcontext
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from brain import dev_constants
from brain.health.anomaly import BrainAnomaly
from brain.health.json_io import Recovery, iter_jsonl_raw, keep_lines_aside, rewrite_jsonl_lines
from brain.health.jsonl_reader import classify_line
from brain.health.log_rotation import is_year_archive_name, repair_year_archive
from brain.health.report import report_anomaly
from brain.utils.damaged_files import is_fail_closed_jsonl, is_skipped_dir_name
from brain.utils.file_lock import file_lock
from brain.utils.file_ops import stat_path

logger = logging.getLogger(__name__)

_ROTATED = re.compile(r".+\.jsonl\.\d+")
_NL = 0x0A
_NUL = re.compile(rb"\x00")
_NOT_NUL = re.compile(rb"[^\x00]")
_ACTIVE_FOLDER = "active_conversations"  # its files are the session buffers (compaction's marker, the registry lock)
_FAILURE_DETAIL = 200
_PROGRESS_JOB = "jsonl_pass"  # [#838 B7 S14M] the job name of the saved resume position (job_progress)
# [#838 s16 E7] The yearly archives (spec 9.1) the pass found clean, by path: the (size, mtime_ns) taken BEFORE the check, or after a repair
# of it. An archive whose size and modified time are unchanged is not read again in this process (a restart checks each once more).
# Accepted edge: damage of the same size that leaves the modified time alone is not seen until a restart.
_CLEAN_ARCHIVES: dict[str, tuple[int, int]] = {}


@dataclass(frozen=True)
class PassReport:
    """What one run did. ``kept_aside`` maps a file's path (relative to the persona folder, posix) to the number of its damaged lines
    kept aside (a yearly archive kept aside whole counts as one more); ``failed`` lists files the pass could not repair (a folder that cannot be listed included), ``skipped`` files left
    for the next cycle (a held compaction marker, a file that changed under the pass); ``paused`` is True when the pause hook
    stopped the run, leaving the files after it for the next one (the saved resume position). ``scanned`` counts the files this
    run visited, not the files of the persona."""

    scanned: int
    kept_aside: dict[str, int]
    failed: list[str]
    skipped: list[str]
    paused: bool


class _NulFilter:
    """Streams bytes through, dropping NUL runs; the state carries across chunks."""

    def __init__(self, out: io.BytesIO) -> None:
        self._out = out
        self._last: int | None = None  # last byte written; None until something is
        self._before: int | None = None  # the byte before the current run
        self._in_run = False
        self._run_len = 0

    def _end_run(self, following: int | None, *, at_eof: bool) -> None:
        self._in_run = False
        # A newline only where a run sat inside a line: not at the file start, not when a line break already borders it.
        if self._before is not None and self._before != _NL and (at_eof or following != _NL):
            self._out.write(b"\n")
            self._last = _NL

    def feed(self, chunk: bytes) -> None:
        pos, size = 0, len(chunk)
        while pos < size:
            if self._in_run:
                m = _NOT_NUL.search(chunk, pos)
                stop = size if m is None else m.start()
                self._run_len += stop - pos
                pos = stop
                if pos < size:
                    self._end_run(chunk[pos], at_eof=False)
                continue
            m = _NUL.search(chunk, pos)
            idx = -1 if m is None else m.start()
            end = size if m is None else idx
            if end > pos:
                self._out.write(chunk[pos:end])
                self._last = chunk[end - 1]
            if idx < 0:
                break
            self._in_run, self._run_len, self._before = True, 0, self._last
            pos = idx

    def finish(self) -> None:
        if self._in_run:
            self._end_run(None, at_eof=True)


def _is_candidate(name: str) -> bool:
    return name.endswith(".jsonl") or _ROTATED.fullmatch(name) is not None or is_year_archive_name(name)


def _clear_nul(text: str, failclosed: bool) -> list[str] | None:
    """The NUL step (4.2) on one damaged line: the pieces of it that read after the NUL runs are cleared, in order (possibly none).

    ``None`` when a piece is a line the parser cannot load and the file is fail-closed: the caller leaves the whole line in place."""
    out = io.BytesIO()
    flt = _NulFilter(out)
    flt.feed(text.encode("utf-8", "surrogateescape"))
    flt.finish()
    pieces: list[str] = []
    for part in out.getvalue().split(b"\n"):
        piece = part.decode("utf-8", "surrogateescape")
        if not piece.strip():
            continue
        verdict = classify_line(piece)
        if verdict.kind is None and verdict.data is not None:
            pieces.append(piece)
        elif failclosed and verdict.unloadable:
            return None
    return pieces


@dataclass(frozen=True)
class _Plan:
    kept: list[tuple[int, str]]  # (position among the lines read, text) of every line to keep aside: removed or replaced
    out: list[str]  # the file's lines after the pass, in order


def decide_lines(lines: list[tuple[str, bool]], failclosed: bool) -> _Plan:
    """What the pass does to a file read as ``(text, is_good)`` pairs: good lines stay; a damaged line is cleared of NUL bytes where
    it has them, and kept aside (whole), its readable pieces taking its place; a line the parser cannot load stays where it is in a
    fail-closed file."""
    kept: list[tuple[int, str]] = []
    out: list[str] = []
    for position, (text, good) in enumerate(lines, start=1):
        if good:
            out.append(text)
            continue
        if failclosed and classify_line(text).unloadable:
            out.append(text)  # [#838 s14 E1] #646: stays until its audit lands; the reader's abort is its report
            continue
        if "\0" in text:
            pieces = _clear_nul(text, failclosed)
            if pieces is None:
                out.append(text)
                continue
            out.extend(pieces)
        kept.append((position, text))
    return _Plan(kept, out)


def _read(path: Path, *, persona_dir: Path | None = None) -> list[tuple[str, bool]]:
    """Every line the reader yields, as ``(text, is_good)``; a read fault raises (a short list must never be rewritten)."""
    lines = iter_jsonl_raw(path, recover=Recovery.RAISE, bad_lines=True, persona_dir=persona_dir)
    return [(text, record is not None) for text, record in lines]


def _has_bad_line(path: Path, *, persona_dir: Path | None = None) -> bool:
    """The unlocked scan: whether any line is bad. It acts on nothing; a clean file takes no lock."""
    lines = iter_jsonl_raw(path, recover=Recovery.RAISE, bad_lines=True, persona_dir=persona_dir)
    return any(record is None for _text, record in lines)


def _is_session_buffer(parts: tuple[str, ...]) -> bool:
    return len(parts) == 2 and parts[0] == _ACTIVE_FOLDER and parts[1].endswith(".jsonl")


@contextmanager
def compaction_marker(persona_dir: Path, parts: tuple[str, ...]) -> Iterator[bool]:
    """The compaction marker of a session buffer, held for the file's whole step (compaction's rewrite takes this marker and not the
    append lock). Yields False when another process holds it (the file is left for the next cycle). A name that is not a session id
    has no compaction and takes no marker. Only a marker this call acquired is released: ``release_compaction_lock`` unlinks."""
    if not _is_session_buffer(parts):
        yield True
        return
    # lazy: brain.ingest.buffer pulls the ingest package
    from brain.ingest.buffer import acquire_compaction_lock, release_compaction_lock

    sid = parts[1][: -len(".jsonl")]
    try:
        got: bool | None = acquire_compaction_lock(persona_dir, sid)
    except ValueError:
        got = None  # not a session id
    if got is None:
        yield True
        return
    if not got:
        yield False
        return
    try:
        yield True
    finally:
        release_compaction_lock(persona_dir, sid)


@contextmanager
def append_locks(
    path: Path, parts: tuple[str, ...], *, blocking: bool = True, raise_refusal: bool = False, wait_registry: bool = True
) -> Iterator[bool]:
    """The file's append lock (the ``file_lock`` sidecar every ``append_jsonl`` takes), the registry lock first for a session buffer
    (``session_append_lock``'s documented order). Never the marker: that is held by the caller across all the steps. Yields what
    ``file_lock`` yields; ``blocking`` and ``raise_refusal`` are its arguments. The registry lock is waited for unless
    ``wait_registry`` is False (a caller that already holds an append lock must not wait for it); busy, it yields False."""
    with ExitStack() as stack:
        if _is_session_buffer(parts):
            from brain.chat.session import registry_lock  # lazy: the chat package is heavy

            registry = registry_lock()
            if wait_registry:
                stack.enter_context(registry)
            elif registry.acquire(blocking=False):
                stack.callback(registry.release)
            else:
                yield False
                return
        yield stack.enter_context(file_lock(path, blocking=blocking, raise_refusal=raise_refusal))


def _report_failure(persona_dir: Path, path: Path, exc: BaseException) -> None:
    """One throttled failure row for a file the pass could not repair (spec 6.1); it never raises."""
    report_anomaly(
        persona_dir,
        BrainAnomaly(
            timestamp=datetime.now(UTC),
            file=path.name,
            kind="io_fault",
            action="alarmed_unrecoverable",
            quarantine_path=None,
            likely_cause="unknown",
            detail=f"{type(exc).__name__}: {exc}"[:_FAILURE_DETAIL],
        ),
        failure_of=path,
    )


def _repair_archive(persona_dir: Path, path: Path) -> tuple[str, int]:
    """One yearly archive's step (spec 9.1, #838 s16): ``log_rotation.repair_year_archive`` under the archive's own heal lock, the one
    repair the readers and the merge make too. ``n`` counts the damaged lines kept aside, plus one when the whole archive was."""
    try:
        before = stat_path(path)
        if before is None:
            return "clean", 0
        if _CLEAN_ARCHIVES.get(str(path)) == (before.size, before.mtime_ns):
            return "clean", 0
        done = repair_year_archive(path, persona_dir)
        if done is None:
            _CLEAN_ARCHIVES[str(path)] = (before.size, before.mtime_ns)
            return "clean", 0
        after = stat_path(path)
        if after is not None:
            _CLEAN_ARCHIVES[str(path)] = (after.size, after.mtime_ns)
        return "repaired", done.lines_kept + int(done.stream_damaged)
    except Exception as exc:  # noqa: BLE001 - one file never stops the files after it; reported below, the lock is released
        logger.warning("jsonl pass: cannot repair %s: %s", path.name, exc, exc_info=True)
        _report_failure(persona_dir, path, exc)
        return "failed", 0


def _repair_one(persona_dir: Path, path: Path, parts: tuple[str, ...]) -> tuple[str, int]:
    """One file's step. Returns ``(status, n)``: ``clean`` (nothing to do), ``repaired`` (``n`` damaged lines kept aside and the file
    rewritten), ``skipped`` (left for the next cycle) or ``failed``."""
    if is_year_archive_name(path.name):
        return _repair_archive(persona_dir, path)
    rowed: list[bool] = []
    try:
        n = keep_damaged_lines(persona_dir, path, rowed=rowed)
    except Exception as exc:  # noqa: BLE001 - one file never stops the files after it; reported below, the locks are released
        logger.warning("jsonl pass: cannot repair %s: %s", "/".join(parts), exc, exc_info=True)
        if not rowed:
            _report_failure(persona_dir, path, exc)
        return "failed", 0
    if n is None:
        return "skipped", 0
    return ("repaired", n) if n else ("clean", 0)


def keep_damaged_lines(
    persona_dir: Path,
    path: Path,
    *,
    marker_held: bool = False,
    lock_held: bool = False,
    rowed: list[bool] | None = None,
) -> int | None:
    """Keep the damaged lines of one JSONL file aside and rewrite it from the rest (#838 4.1, 4.2): the pass's step for a file, and
    the step every caller that rewrites or deletes a conversation file from what it could read takes first.

    Returns the number of lines kept aside (0: nothing to do, the file then untouched), or None when the file must not be touched
    now: another process holds its compaction marker, or a damaged line arrived that was not kept aside. A caller that gets None
    neither rewrites nor deletes the file. ``marker_held``: the caller holds the session's compaction marker. ``lock_held``: the
    caller holds the file's append lock, and keeps it. ``rowed`` gets an entry when the raised error already has its alarm row.
    Raises when the file cannot be read, the lines cannot be kept aside, or the rewrite fails; the file is then as it was."""
    if not _has_bad_line(path, persona_dir=persona_dir):
        return 0
    parts = path.relative_to(persona_dir).parts
    failclosed = is_fail_closed_jsonl(parts)

    def locks() -> AbstractContextManager[object]:
        return nullcontext() if lock_held else append_locks(path, parts)

    with nullcontext(True) if marker_held else compaction_marker(persona_dir, parts) as free:
        if not free:
            return None
        with locks():
            # [#838 B7 S14M] accepted edge (P4): the whole file is read into memory here (E9): one 7.5 MB file took 3.2 s and
            # about 24 MB more at peak, measured on an SSD only; the hard-disk figure is not measured. In the pass it runs in
            # the background at quiet moments only.
            plan = decide_lines(_read(path, persona_dir=persona_dir), failclosed)
        if not plan.kept:
            return 0  # only lines the pass leaves in place (#646), or the damage went while we waited
        try:
            keep_lines_aside(path, persona_dir, plan.kept)
        except Exception:
            if rowed is not None:
                rowed.append(True)  # keep_lines_aside rows its own I/O faults (its refusal of a file outside the persona folder is unreachable here)
            raise
        with locks():
            again = decide_lines(_read(path, persona_dir=persona_dir), failclosed)
            if not again.kept:
                return 0  # nothing left to move, or the file is gone: nothing is written (a deleted file is not recreated)
            if Counter(text for _p, text in again.kept) - Counter(text for _p, text in plan.kept):
                return None  # a damaged line that was not kept aside: not rewritten away, the next cycle takes it
            if not rewrite_jsonl_lines(path, again.out):  # the file keeps its permission bits, as the #618 repair kept them
                return 0  # the file is gone: nothing is written (a deleted file is not recreated)
    return len(plan.kept)


def _candidates(persona_dir: Path, failed: list[str]) -> Iterator[Path]:
    from brain.memory.pending import QUEUE_FILE_NAMES  # lazy: the queue module is heavy

    def unlistable(exc: OSError) -> None:
        folder = Path(exc.filename) if exc.filename else persona_dir
        try:
            rel = folder.relative_to(persona_dir).as_posix()
        except ValueError:
            rel = folder.as_posix()
        logger.warning("jsonl pass: cannot list %s: %s", rel, exc)
        failed.append(rel)

    for root, dirs, files in os.walk(persona_dir, onerror=unlistable):
        at_root = Path(root) == persona_dir
        dirs.sort()
        if at_root:
            # the emotion engine's own logs and queue are its state_lock's, not ours (spec 4.6)
            dirs[:] = [d for d in dirs if d != dev_constants.EMOTION_STATE_DIR and not is_skipped_dir_name(d)]
        for name in sorted(files):
            if not _is_candidate(name) or (at_root and name in QUEUE_FILE_NAMES):
                continue
            yield Path(root) / name


def _walk_key(parts: tuple[str, ...]) -> tuple[tuple[int, str], ...]:
    """The place of a file in the walk ``_candidates`` makes: the files of a folder (by name) before its sub-folders (by name),
    recursively. Tuples compare level by level, a file (0) before a folder (1), so the order is the walk's own and does not depend
    on which other files exist. Tests pin it against the real walk."""
    return tuple((1, folder) for folder in parts[:-1]) + ((0, parts[-1]),)


def _saved_position(persona_dir: Path) -> tuple[tuple[int, str], ...] | None:
    """The key of the file the last run finished, or None (start at the first file) for a missing, corrupt or odd position."""
    from brain.bridge import job_progress  # lazy: the bridge package is heavy

    after = job_progress.load_progress(persona_dir, _PROGRESS_JOB).get("after")
    if not isinstance(after, str) or not after:
        return None
    return _walk_key(tuple(after.split("/")))


def run_jsonl_nul_repair(persona_dir: Path, *, should_pause: Callable[[], bool] | None = None) -> PassReport:
    """Run the pass over the persona folder (spec 4.4), from the saved resume position (the file the last run finished) to the end
    of the walk or the first stop. ``should_pause`` is the maintenance job's pause hook, asked between files (never before the
    first file of a run, with no lock held, so every run advances); when it says stop the run ends there with ``paused`` set and
    the rest is left for the next run. [#838 B7 S14M] The position is saved after each file and cleared when the walk ends
    without a stop."""
    from brain.bridge import job_progress  # lazy, as in _saved_position

    persona_dir = Path(persona_dir)
    scanned = 0
    kept_aside: dict[str, int] = {}
    failed: list[str] = []
    skipped: list[str] = []
    paused = False
    resume_after = _saved_position(persona_dir)
    for path in _candidates(persona_dir, failed):
        if os.path.islink(path):
            continue  # never follow or replace a link
        parts = path.relative_to(persona_dir).parts
        if resume_after is not None and _walk_key(parts) <= resume_after:
            continue  # done by an earlier run of this cycle
        if scanned and should_pause is not None and should_pause():
            paused = True
            break
        rel = "/".join(parts)
        scanned += 1
        status, n = _repair_one(persona_dir, path, parts)
        job_progress.save_progress(persona_dir, _PROGRESS_JOB, {"after": rel})
        if status == "repaired":
            kept_aside[rel] = n
            logger.info("jsonl pass: repaired %s (%d damaged line(s) kept aside)", rel, n)
        elif status == "failed":
            failed.append(rel)
        elif status == "skipped":
            skipped.append(rel)
    if not paused:
        job_progress.clear_progress(persona_dir, _PROGRESS_JOB)  # the walk ended: the next run starts at the first file
    logger.info(
        "jsonl pass: scanned %d files, repaired %d, failed %d, skipped %d%s%s",
        scanned, len(kept_aside), len(failed), len(skipped),
        ", resumed" if resume_after is not None else "", ", paused" if paused else "",
    )
    return PassReport(scanned=scanned, kept_aside=kept_aside, failed=failed, skipped=skipped, paused=paused)
