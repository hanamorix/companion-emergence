"""Pending-candidate queue — a separate store OUTSIDE memories.db.

TEMP (Root 2 stopgap — remove when the Phase 5 dream cycle lands to replace it).

Automatically-generated ("firehose") memories are ENQUEUED here as *candidates*
rather than written straight into ``memories.db``. A candidate is **not a stored
memory**: it never appears in recall, forgetting, hebbian, or the graveyard. On
the idle heartbeat tick the consolidation gate (``brain.engines.consolidation``)
drains this queue and, per candidate, discards it (reject), ``store.create``s it
(promote), or folds it into an existing memory (merge). Because a rejected
candidate was never a ``memories.db`` row, none of the main-DB machinery
(grief/forgetting/hebbian) ever applies to it.

Backing store: ``<persona_dir>/pending_candidates.jsonl``, guarded by the same
``file_lock`` pattern used for ``soul_candidates.jsonl`` (see brain/soul/review.py)
so a concurrent enqueue is never lost across a drain's read-modify-truncate.

Write routing (``route_write``) keys on ``memory_type``, NOT the call site: a
type is gated (enqueued) unless it is in ``GATE_BYPASS_TYPES``. This is robust to
the two variable-typed writers (a reflex arc's ``arc.output_memory_type`` — one
value is the *deliberate* ``journal_entry`` — and conversation-ingest's
``item.label``): each row self-classifies by its own type. ``journal_entry``
(deliberate; feeds the weekly self-narrative) and ``initiate_outbound`` (its own
dedup needs immediate DB visibility) bypass the gate and commit directly.

The gate takes its batch with ``claim`` (not ``drain``): the batch is kept in
``pending_candidates.processing.jsonl`` until each item is settled (recorded in
``pending_candidates.settled.jsonl``), so a kill or an exception mid-run loses nothing; the next
claim recovers what is left. A damaged line found in either file is kept aside (raw bytes, with evidence) by
``json_io.read_keeping_damaged`` in ``damaged_files/<stamp>/pending_candidates.damaged.jsonl`` of the persona folder (#838 4.1),
never skipped and rewritten away.

A queue file that cannot be read (#838 2.3) must not stop the work that goes through it: the write or the gate run that meets the
fault moves it straight into ``damaged_files/``, under its own name with the date behind it
(``brain.health.unreadable.move_queue_aside``; the processing and settled files always under one date), and goes on with a
fresh one. Each claim takes in every such file it can read and deletes it only once its entries are in the processing file.
"""

from __future__ import annotations

import logging
import uuid
from datetime import UTC, datetime
from pathlib import Path

from brain import dev_constants
from brain.health.json_io import (
    Recovery,
    append_jsonl,
    encode_jsonl,
    iter_jsonl_raw,
    read_jsonl,
    read_keeping_damaged,
    write_jsonl,
    write_jsonl_bytes,
)
from brain.health.report import report_io_fault
from brain.health.unreadable import move_queue_aside, queue_leftovers, read_fault
from brain.memory.store import (
    Memory,
    MemoryStore,
    has_feeling_at_or_above,
    scaled_small_emotions,
    times_if_finite,
)
from brain.utils import file_ops
from brain.utils.damaged_files import move_aside, queue_file_of
from brain.utils.file_lock import file_lock
from brain.utils.finite import clamp_nonfinite

logger = logging.getLogger(__name__)


def _set_aside_date(path: Path) -> str:
    """The date of a set-aside queue file (``queue_leftovers`` gives only names that have one)."""
    queued = queue_file_of(path.name)
    assert queued is not None
    return queued[1]


def _unsettled(entries: list[dict], marks: list[dict]) -> list[dict]:
    """The entries whose claim id no mark names. Ids are compared as text: an id of the wrong type in either file must not
    stop the gate run."""
    done = {str(mark.get("id")) for mark in marks}
    return [entry for entry in entries if str(entry.get("_claim_id")) not in done]

# The name of the file a damaged line is kept aside in, inside ``damaged_files/<stamp>/`` (#838 4.1): both queue files share it, the
# record's ``from`` field names the source. It is also the name of the older file at the persona ROOT that earlier versions wrote,
# which the alarm still reads (6.3, a literal in alarm.py) and the JSONL pass skips; nothing writes the root file any more
# ([#838 s13 E6]: neither read nor moved here).
_DAMAGED_FILENAME = "pending_candidates.damaged.jsonl"
# The queue's files at the persona root, as one list: the JSONL pass (#838 4.4) skips each of them, because the queue repairs its own
# damaged lines on every claim and drain (the older root damaged file is among them: it is never read or moved).
QUEUE_FILE_NAMES = (
    dev_constants.PENDING_QUEUE_FILENAME,
    dev_constants.PENDING_PROCESSING_FILENAME,
    dev_constants.PENDING_SETTLED_FILENAME,
    _DAMAGED_FILENAME,
)

# Types that BYPASS the gate and are written straight to memories.db. Everything
# else produced at an automatic write site is enqueued. Denylist (not allowlist)
# because reflex arc output types are open-ended; fail-safe direction is to gate
# an unknown automatic type (delayed/vetted, recoverable) rather than leak it into
# recall. Owner-confirmed BROAD scope (Roy, 2026-08-11): only journal_entry and
# initiate_outbound bypass.
GATE_BYPASS_TYPES: frozenset[str] = frozenset({"journal_entry", "initiate_outbound"})

# Only these monologue-EPISODE types are eligible for the Pass-1 salience drop —
# they carry a real 0..10 importance signal (extractor sets importance=salience*10).
# Dreams (importance still auto-derives from the emotion sum when emotion-flat)
# and monologue_trace (now a per-trace-derived value, P3 retention rework
# Change 1 — no longer a flat 0.3) are EXEMPT: they go through dedup only,
# never salience-drop. research/heartbeat/reflex/initiate now carry explicit
# non-deflated importance (Change 1) but were never SALIENCE_ELIGIBLE anyway —
# still exempt, same as before. Owner directive (Roy, 2026-08-11) — a single
# flat floor would nuke legitimate flat content.
SALIENCE_ELIGIBLE_TYPES: frozenset[str] = frozenset(
    {
        "monologue",
        # Nothing writes monologue_emotion any more (its writer and its GATE_BYPASS_TYPES entry are gone), so this entry
        # can only match a queue line written before the bypass, which cannot be ruled out. It goes when the gate goes
        # (Phase 5).
        "monologue_emotion",
        "monologue_soul_candidate",
    }
)

# The one type of the x10 fix (`dev_constants.NUDGE_SCALE_FIX_MEMORY_TYPES`) that waits in this queue: `initiate_outbound` is a
# gate-bypass type and `kindled_peer` rows are written straight to the database, so only a `making` can be a candidate.
_X10_QUEUED_TYPE = "making"
# Waiting entries `claim` asked `_scaled_candidate` about and got no scaled entry back for: not asked again in this process, so
# its warning does not come back at every run.
_REFUSED_AT_CLAIM: set[str] = set()


def _queue_limit() -> float:
    """A waiting `making` whose largest feeling is below this is still on the old scale: the smallest value the maker gives,
    multiplied by the fix's factor. One already multiplied, or made on the 0-10 scale, is never below it."""
    from brain.maker.wiring import smallest_making_value

    return smallest_making_value() * dev_constants.NUDGE_SCALE_FIX_FACTOR


def _scale_at_claim(entries: list[dict]) -> tuple[list[dict], set[str]]:
    """`entries` with every `making` still on the old scale multiplied, and the claim ids of those.

    For the makings the start-up step could not reach (a file it could not read or rewrite, one in ``damaged_files/`` then). It goes
    with the other leftovers of the change of scale (issue 388). An entry whose feelings the multiply does not change (none, or
    all zero) is left as it was, so its score is not multiplied again at each claim.

    Accepted edge (P4): a largest feeling above 0 and below a tenth of `_queue_limit` would be multiplied again at the next
    claim. No code writes one.
    """
    factor = dev_constants.NUDGE_SCALE_FIX_FACTOR
    limit = _queue_limit()
    out: list[dict] = []
    multiplied: set[str] = set()
    for entry in entries:
        emotions = entry.get("emotions", {})
        if entry.get("memory_type") == _X10_QUEUED_TYPE and not has_feeling_at_or_above(emotions, limit):
            seen = repr((entry.get("id"), emotions, entry.get("score"), entry.get("metadata")))
            if seen not in _REFUSED_AT_CLAIM:
                scaled = _scaled_candidate(entry, factor, limit)
                if scaled is None:
                    _REFUSED_AT_CLAIM.add(seen)
                elif scaled["emotions"] != emotions:
                    entry = scaled
                    multiplied.add(entry["_claim_id"])
        out.append(entry)
    return out, multiplied


def _scaled_candidate(entry: dict, factor: float, threshold: float) -> dict | None:
    """The queue entry `entry` with its feelings (negatives held to 0.0 first) and its score multiplied (`scale_up_small_making_candidates`), or None to leave it.

    None, without a log line, for an entry that is not selected: not a `making`, or a feeling at or above the threshold (the
    largest value is not below it; both callers, the start-up step and `claim`, give `_queue_limit`, not the rows' "below 1"). An entry with no feelings is selected (peak 0) and its score multiplied, like a database row
    with no feelings (Planning B27 Q15); the multiply is the shared one (`store.scaled_small_emotions`), not a branch here. None
    WITH a warning naming the entry's id (never content) for an entry that cannot be multiplied safely (P4: left unchanged,
    nothing is lost): feelings that cannot be multiplied (not a mapping of numbers, NaN, a product that is not finite), a `score`
    that is present and not a number or whose product is not finite, or `metadata` that is not a mapping. An absent or null
    `score` is not multiplied (`Memory.from_dict` reads null as missing); absent emotions are the empty mapping, which is selected.
    No marker is written: the fix's progress is the number in `memories.db` (`MemoryStore.x10_progress`).
    """
    if entry.get("memory_type") != _X10_QUEUED_TYPE:
        return None
    where = f"pending candidate {entry.get('id')}"
    metadata = entry.get("metadata") or {}  # as `Memory.from_dict` reads it
    if not isinstance(metadata, dict):
        logger.warning("x10 fix: %s skipped, its metadata is not a mapping", where)
        return None
    emotions = entry.get("emotions", {})
    if has_feeling_at_or_above(emotions, threshold):
        return None  # the largest value is not below the threshold: an entry already on the 0-10 scale (no warning: most are)
    multiplied = scaled_small_emotions(emotions, factor=factor, threshold=threshold, where=where)
    if multiplied is None:
        return None
    scaled = {**entry, "emotions": multiplied}
    if entry.get("score") is not None:
        new_score = times_if_finite(entry["score"], factor)
        if new_score is None:
            logger.warning("x10 fix: %s skipped, its score is not a number, or its score times %s is not a finite number", where, factor)
            return None
        scaled["score"] = new_score
    return scaled


class PendingQueue:
    """Append-only JSONL queue of pending candidates for one persona."""

    def __init__(self, persona_dir: str | Path) -> None:
        self.persona_dir = Path(persona_dir)
        self.path = self.persona_dir / dev_constants.PENDING_QUEUE_FILENAME
        self.processing_path = self.persona_dir / dev_constants.PENDING_PROCESSING_FILENAME
        self.settled_path = self.persona_dir / dev_constants.PENDING_SETTLED_FILENAME

    def enqueue(self, mem: Memory, *, source: str) -> None:
        """Append a candidate (the Memory serialised + provenance) under lock."""
        # A NaN score or emotion is clamped to 0.0 here, not written as null, so the gate's parse of the row
        # (Memory.from_dict, which float()s these values) always meets a number. Behaviour delta of the migration: before it, a NaN
        # candidate was queued as the NaN token and then crashed the gate at store.create (SQLite NOT NULL on
        # score) after the queue had been drained; now it is promoted with 0.0 values and one warning is logged.
        entry = clamp_nonfinite(
            {
                **mem.to_dict(),
                "_source": source,
                "_enqueued_at": datetime.now(UTC).isoformat(),
            },
            where=f"pending candidate {mem.id}",
        )
        self._append(entry)

    def _append(self, records: dict | list[dict]) -> None:
        """Append to the queue file. A write that fails is tried once more under the queue's lock, after moving the file
        into ``damaged_files/`` if it cannot be read; if that fails too, or the move does, the first error is raised.

        Accepted edge (#838 2.3, P4): while the file can neither be read nor moved, a write in a reply waits for the move's
        retries before it is refused."""
        try:
            append_jsonl(self.path, records)
            return
        except OSError as first:
            try:
                with file_lock(self.path):
                    # Also the second process to meet one fault: the file under the name reads now, so nothing is moved.
                    if move_queue_aside(self.persona_dir, [self.path]):
                        append_jsonl(self.path, records, lock="held")
                        return
            except OSError as again:
                logger.warning("pending queue: the second try to append failed too (%s: %s)", type(again).__name__, again)
            raise first

    def read_recent(self, memory_type: str, *, limit: int) -> list[Memory]:
        """Return up to `limit` most-recent candidates of `memory_type`.

        Lock-free read (tolerates a partial last line from a concurrent
        append via ``read_jsonl``). Newest first — entries
        are appended oldest→newest, so reversed order is most-recent-first.
        Used by interior-continuity (a DIFFERENT path from recall); returns
        ``Memory`` objects for interface parity with ``store.list_by_type``.
        """
        if limit <= 0:
            return []
        # Candidates the gate has CLAIMED but not yet settled (they wait in the processing file, for a whole login outage
        # when the classifier is deferred) are older than anything in the queue and must not become invisible.
        rows = [*self._unsettled_processing(), *read_jsonl(self.path, recover=Recovery.RAISE, persona_dir=self.persona_dir)]
        out: list[Memory] = []
        seen: set[str] = set()
        for entry in reversed(rows):
            if entry.get("memory_type") != memory_type:
                continue
            try:
                mem = Memory.from_dict(entry)
            except (KeyError, ValueError, TypeError):
                continue
            if mem.id in seen:  # an entry present in both files after a mid-claim crash
                continue
            seen.add(mem.id)
            out.append(mem)
            if len(out) >= limit:
                break
        return out

    def waiting_showings(self) -> set[str]:
        """The ids of shown memories whose item is not settled yet, queued or claimed, in the queue's files or in those set
        aside in ``damaged_files/``. A read fault raises.

        The queue's lock keeps a claim from moving items between the files during the read. Accepted (P4): a set-aside file
        that never reads again stops the forgetting pass and the dedup sweep until the clean-up deletes it.
        """
        with file_lock(self.path):
            rows: list[dict] = []
            live = [(self.processing_path, [self.settled_path]), (self.path, [])]
            for path, its_marks in [*live, *self._set_aside_files()]:
                done = [
                    r for mark in its_marks for r in read_jsonl(mark, recover=Recovery.RAISE, persona_dir=self.persona_dir)
                ]
                rows += _unsettled(read_jsonl(path, recover=Recovery.RAISE, persona_dir=self.persona_dir), done)
        return {e.get("memory_id") for e in rows if e.get("_route") == "reappraise_importance"}

    def _unsettled_processing(self) -> list[dict]:
        """The entries of the processing file that the settled file does not list. A lock-free read that never raises."""
        if not self.processing_path.exists():
            return []
        marks = read_jsonl(self.settled_path, persona_dir=self.persona_dir) if self.settled_path.exists() else []
        return _unsettled(read_jsonl(self.processing_path, persona_dir=self.persona_dir), marks)

    def enqueue_reappraisal(self, memory_id: str, *, source: str, stamp: str | None = None) -> None:
        """Enqueue an existing-memory importance re-appraise request (P3
        retention rework, Change 3).

        A minimal item, NOT a full Memory payload: just the target id plus
        a top-level `_route` discriminator, so the queue file stays small.
        `drain()` returns it as a raw dict like any other candidate; the
        gate (`engines.consolidation._run_locked`) branches on `_route` to
        separate re-appraise items from normal candidates BEFORE Pass 1/2.
        Off the hot path: this is a cheap file append under lock, same as
        `enqueue` — no appraisal and no provider call happen here. The gate
        re-appraises once the day of ``stamp`` (default: now) has ended and
        UPDATES the existing row in place (never a new row).

        Single-id convenience wrapper around `enqueue_reappraisals` — see
        that method if enqueuing more than one id (e.g. every memory
        opened in full by one recall turn); calling this in a loop reacquires the lock
        and reopens the file once per id.
        """
        self.enqueue_reappraisals([memory_id], source=source, stamp=stamp)

    def enqueue_reappraisals(self, memory_ids: list[str], *, source: str, stamp: str | None = None) -> int:
        """Enqueue MULTIPLE existing-memory re-appraise requests under a
        SINGLE `file_lock` + single open + single write (P3 retention
        rework, Change 3 hot-path fix).

        The recall hook (`brain.chat.prompt._build_recall_block`) opens
        several memories in full in one turn and used to call
        `enqueue_reappraisal` once per id — each call independently
        acquiring the lock and opening/writing the file, i.e. N lock/open/
        write syscalls on the recall hot path. This batches the whole list
        into one lock acquisition and one file write.

        Each written line has the EXACT same shape as a single
        `enqueue_reappraisal` call (`_route`/`memory_id`/`_source`/
        `_enqueued_at`) — only the I/O is batched, not the item schema.
        `drain()` and the consolidation gate see no difference from N
        individual calls. No-op (returns 0, does not touch the file) on an
        empty list. Returns the number of lines written.

        This reads NOTHING: it is one locked append whatever the size of the queue or of the processing file, because it
        runs on the prompt-build path twice per chat turn (#470 review). Repeated ids are not removed here: ``claim`` keeps
        ONE re-appraise item per memory id and drops the rest from both files, so an outage cannot pile them up.
        """
        if not memory_ids:
            return 0
        now = stamp or datetime.now(UTC).isoformat()
        items = [
            {
                "_route": "reappraise_importance",
                "memory_id": memory_id,
                "_source": source,
                "_enqueued_at": now,
            }
            for memory_id in memory_ids
        ]
        self._append(items)  # one write for the whole batch
        return len(items)

    def drain(self) -> list[dict]:
        """Atomically take the whole queue: read all entries, then truncate.

        Held under ``file_lock`` over the read+truncate window (the proven
        soul-candidate pattern) so a candidate enqueued concurrently lands
        either in this batch or in the emptied file (next tick) — never lost.
        The lock is released before the (slow) gate processing runs on the
        returned batch. Returns raw dicts (carrying ``_source``/``_enqueued_at``);
        the gate reconstructs ``Memory.from_dict`` for promotion.
        """
        if not self.path.exists():
            return []
        with file_lock(self.path):
            # RAISE: the file is emptied right after this read, so a failed read must raise, not drain nothing.
            rows, _ = read_keeping_damaged(self.path, self.persona_dir, damaged_name=_DAMAGED_FILENAME)
            write_jsonl(self.path, [], fsync=False)  # empty the data file (the lock sidecar is separate)
        return rows


    def claim(self, store: MemoryStore | None = None) -> ClaimedBatch:
        """Take the whole queue for processing, crash-safely (#459).

        ``drain`` empties the queue BEFORE any item is processed, so a kill, or an exception, during the slow per-item work
        loses every item not yet dealt with. ``claim`` keeps the batch in a processing file until each item is settled:

        1. under ``file_lock`` (the one ``enqueue`` takes): read the leftovers of earlier claims, interrupted or waiting (the entries of
           the processing file that the settled file does not list) and the queue; stamp every entry with a fresh
           ``_claim_id`` (so ids left over in an old settled file can never match a new batch);
        2. write the processing file (atomically) FIRST, then reset the settled file, THEN empty the queue. A crash after
           the first write leaves the entries in both files (the next claim sees them twice; the gate drops an exact repeat),
           never in neither.

        Oldest first: the files moved into ``damaged_files/`` (#838 2.3), then the unsettled entries of the processing file, then
        the queue. A processing file left over with the queue file absent is recovered too (unlike ``drain``, which returns ``[]``
        when the queue file is missing).

        A queue file that cannot be read is moved there first. If the processing and settled pair cannot be moved, this raises
        before changing either (a returned batch with nothing in it would be closed, which deletes both). If only the queue file
        cannot be moved, it is left untouched and the run goes on with the rest. A moved file that reads is taken in and deleted
        after the processing file holds its entries.

        Once the x10 fix's start-up step has begun its queue part, a `making` still on the old small scale is multiplied here,
        before the processing file is written (`_scale_at_claim`); `store` is the persona's open `MemoryStore`, which holds
        that progress. With no `store` nothing is multiplied: the gate passes its own.

        Accepted edge (#838 2.3, P4): an entry of a moved file that was already promoted before is caught only by the exact
        text check and the judge; a row with the same id does not stop the run (the gate's saved-row check).
        """
        with file_lock(self.path):
            self._finish_pairs()
            pair = [self.processing_path, self.settled_path]
            if not move_queue_aside(self.persona_dir, pair):
                raise OSError(f"{self.processing_path.name} or its marks cannot be read and could not be moved")
            queue_usable = move_queue_aside(self.persona_dir, [self.path])
            leftovers: list[dict] = []
            had_files = self.processing_path.exists() or self.settled_path.exists()
            if self.processing_path.exists():
                marks = (
                    read_jsonl(self.settled_path, recover=Recovery.RAISE, persona_dir=self.persona_dir)
                    if self.settled_path.exists()
                    else []
                )
                kept, _ = read_keeping_damaged(self.processing_path, self.persona_dir, damaged_name=_DAMAGED_FILENAME)
                leftovers = [e for e in _unsettled(kept, marks) if not self._still_aside(e)]
            queued, queue_damaged = (
                read_keeping_damaged(self.path, self.persona_dir, damaged_name=_DAMAGED_FILENAME)
                if queue_usable and self.path.exists()
                else ([], False)
            )
            aside = self._read_leftovers()
            # One re-appraise item per memory id, here and nowhere else (the hot-path enqueue only appends): an outage piles
            # them up (every recall enqueues them) and each tick would otherwise re-stamp and rewrite the whole pile. A
            # duplicate is dropped from the processing file this claim rewrites and from the queue file it empties, so it is
            # in neither file afterwards and can hold nothing open. The live files are looked at first, so a moved file
            # that stays takes no live item with it.
            seen_ids: set = set()

            def stamped(rows: list[dict]) -> list[dict]:
                kept_rows = []
                for e in rows:
                    if e.get("_route") == "reappraise_importance":
                        if e.get("memory_id") in seen_ids:
                            continue
                        seen_ids.add(e.get("memory_id"))
                    kept_rows.append({**e, "_claim_id": uuid.uuid4().hex})
                return kept_rows

            live = stamped([*leftovers, *queued])
            aside = [(files, stamped(rows)) for files, rows in aside]
            entries = [*(e for _, rows in aside for e in rows), *live]
            if not entries:
                if had_files:  # everything in them was settled: clear the stale files
                    self.processing_path.unlink(missing_ok=True)
                    self.settled_path.unlink(missing_ok=True)
                if queue_damaged:  # only damaged lines: kept aside above, so empty the file or the next tick keeps them again
                    write_jsonl(self.path, [], fsync=False)
                self._delete_leftovers([files for files, _ in aside])
                return ClaimedBatch(self, [])
            multiplied: set[str] = set()
            if store is not None and any(e.get("memory_type") == _X10_QUEUED_TYPE for e in entries):
                from brain.emotion.write_scale import writes_engine_scale

                # Asked inside the lock: the start-up step records its progress under it. A claim before that would hand a
                # multiplied entry to a database whose rows the fix has still to multiply.
                if writes_engine_scale(self.persona_dir, store, cut=dev_constants.NUDGE_SCALE_FIX_PROGRESS_QUEUE_STARTED):
                    entries, multiplied = _scale_at_claim(entries)  # goes with issue 388
            write_jsonl(self.processing_path, entries, nonfinite="null")  # durable BEFORE the queue is emptied
            write_jsonl(self.settled_path, [], fsync=False)
            if queued or queue_damaged:
                write_jsonl(self.path, [], fsync=False)  # empty the data file (the lock sidecar is separate)
            self._delete_leftovers([files for files, _ in aside])  # only now: their entries are in the processing file
            here = [e for e in entries if not self._still_aside(e)]
            if len(here) < len(entries):
                entries = here
                write_jsonl(self.processing_path, entries, nonfinite="null")
        ids = [str(e.get("id")) for e in entries if e["_claim_id"] in multiplied]
        if ids:
            logger.info(
                "pending queue: multiplied by %s the feelings of %d claimed candidate(s) still on the old scale (ids: %s)",
                dev_constants.NUDGE_SCALE_FIX_FACTOR, len(ids), ", ".join(ids),
            )
        return ClaimedBatch(self, entries)

    def _finish_pairs(self) -> None:
        """Finish a pair of moves a stop left half done, before anything writes either file (the caller holds the lock). The
        processing file moves first, so the half left behind is its marks: live marks with no live processing file are moved
        under the newest date that has a set-aside processing file and no marks. A move that fails raises."""
        if file_ops.stat_path(self.settled_path) is None or file_ops.stat_path(self.processing_path) is not None:
            return
        marked = {_set_aside_date(path) for path in queue_leftovers(self.settled_path)}
        lone = [date for path in queue_leftovers(self.processing_path) if (date := _set_aside_date(path)) not in marked]
        if lone:
            try:
                move_aside(self.settled_path, self.persona_dir, lone[-1], flat=True)
            except OSError as exc:
                report_io_fault(self.persona_dir, self.settled_path, exc)
                raise

    def _set_aside_files(self) -> list[tuple[Path, list[Path]]]:
        """``(file, its marks files)`` of each moved queue or processing file, oldest first (marks go by the same date)."""
        marks = queue_leftovers(self.settled_path)
        processing = queue_leftovers(self.processing_path)
        found = [(path, [m for m in marks if _set_aside_date(m) == _set_aside_date(path)]) for path in processing]
        found += [(path, []) for path in queue_leftovers(self.path)]
        return sorted(found, key=lambda item: _set_aside_date(item[0]))

    def _read_leftovers(self) -> list[tuple[list[Path], list[dict]]]:
        """``(files, entries)`` of each moved file that reads, oldest first (the caller holds the lock). A processing file
        is filtered by the marks of the same date. One that cannot be read is reported and stays."""
        taken: list[tuple[list[Path], list[dict]]] = []
        for path, its_marks in self._set_aside_files():
            try:
                done = [
                    r for mark in its_marks for r in read_jsonl(mark, recover=Recovery.RAISE, persona_dir=self.persona_dir)
                ]
                rows, _ = read_keeping_damaged(path, self.persona_dir, damaged_name=_DAMAGED_FILENAME)
            except OSError as exc:  # json-io: ok -- 2.3: reported; the file stays and is read again at the next claim
                report_io_fault(self.persona_dir, getattr(exc, "path", path), exc)
                continue
            name = path.relative_to(self.persona_dir).as_posix()
            unsettled = [{**e, "_leftover": name} for e in _unsettled(rows, done)]
            taken.append(([path, *its_marks], unsettled))
        return taken

    def _still_aside(self, entry: dict) -> bool:
        """Whether ``entry`` came from a moved file that is still there. It is worked on only once that file is gone:
        worked on before, it would be worked on again each time the file is taken in. The file keeps it meanwhile."""
        name = entry.get("_leftover")
        return bool(name) and file_ops.stat_path(self.persona_dir / name) is not None

    def _delete_leftovers(self, taken: list[list[Path]]) -> None:
        """Delete moved queue files whose entries are safe (in each list the entries file first, then its marks). A failure is
        reported and leaves the rest of that list.

        Accepted edge (#838 2.3, P4): a file that reads but that can never be emptied or deleted stays (the clean-up leaves a
        readable one), and what waits on it waits with it: its memories are not made permanent."""
        for files in taken:
            for path in files:
                try:
                    file_ops.delete_file(path)
                except OSError as exc:
                    report_io_fault(self.persona_dir, path, exc)
                    break

    def scale_up_small_making_candidates(self, store: MemoryStore) -> int:
        """The x10 fix of small feelings for the candidates still waiting here: returns how many entries it multiplied in the files it rewrote.

        The emotion engine's first start (`brain/emotion/nudge_scale_fix.py`, after the database half) calls this, because a
        `making` candidate that waits in the queue is not a `memories.db` row yet and the fix of the rows cannot reach it: the
        gate would promote it later at the old small size (owner, Planning B21 Q10c: "They're memories so they should get treated
        as such"). Both files are reached, the queue and the claimed batch in the processing file, under the queue's own lock
        (the one `enqueue` and `claim` take), so the queue keeps one writer. `store` is the persona's open `MemoryStore`: the
        fix's progress note lives in its database (`MemoryStore.x10_progress`, read and written only through its methods).

        An entry is selected when its type is `making` and the largest of its emotion values is below `_queue_limit`, not below
        1 as for the rows: `claim` tests again (for what this step could not reach), and an entry of one small feeling is still
        below 1 once multiplied. The peak is not carried in an entry, so it is computed here; an empty or absent emotions mapping
        counts as 0 and is selected, as is a database row with no feelings. The whole entry's emotions are held to 0.0 or more and multiplied, and its `score` if it
        carries one, as stored (`store.scaled_small_emotions` and `store.times_if_finite`: the shared rule of the database half). No marker is written (the owner
        ruled out per-entry markers, S77). An entry that cannot be multiplied safely (feelings or metadata that are not a
        mapping of numbers, a score that is not a number, NaN) is left unchanged and logged by its id; a line that cannot be
        parsed, a line that is not an object, and every entry not selected are written back as the shared reader yielded them (their
        bytes without the line terminator: a blank line, a carriage return before the newline and a leading byte-order mark are
        not kept; the app writes none of them).

        The steps, in this order (owner S84, Planning B32 X10S: what the shared atomic writer and the database already make
        all-or-nothing is not repeated here):
        1. Neither queue file exists: the number is set to `NUDGE_SCALE_FIX_PROGRESS_QUEUE_STARTED` and the step stops, taking no
           lock (it would create its sidecar). The queue step is done all the same, so a later re-run (SW2 edges (a), (b))
           multiplies nothing.
        2. The queue's `file_lock` is taken.
        3. `store.x10_progress()` is read INSIDE the lock; when it already says started, the lock is released and the step stops,
           so a bridge and a command that start together cannot both multiply.
        4. Both files are read with `iter_jsonl_raw` and each file's new content is built in memory. A file that cannot be read
           is reported and left alone: nothing is moved here (the next claim does that), so it does not stop the start-up.
           Its makings are multiplied when `claim` takes them; in a file that never reads again they stay as they are. A read
           fault met any other way raises: a start-up failure with nothing changed, retried at the next start.
        5. The number is set to started (`MemoryStore.set_x10_progress`). A failure raises with nothing written.
        6. Each file with at least one selected entry is rewritten once with `write_jsonl_bytes` (the shared writer's atomic
           replace; a line that could not be parsed is kept byte for byte). A file that is missing, empty or has nothing selected
           is not created or rewritten. A failed write is logged (P9b) and start-up goes on.
        7. The lock is released.

        The number is set before any file is rewritten, so 2 means "queue step started", not "queue done". This step is not
        run again: what a crash or a failed write after the number is set leaves at the old scale, and a `making` queued by
        something else after the files were read, is multiplied when `claim` takes it.

        The lock (`file_lock`) waits without a timeout, so a stuck holder delays start-up: existing behaviour of every queue
        writer, unchanged here.
        """
        factor = dev_constants.NUDGE_SCALE_FIX_FACTOR
        threshold = _queue_limit()
        started = dev_constants.NUDGE_SCALE_FIX_PROGRESS_QUEUE_STARTED
        files = (self.path, self.processing_path)
        if all(file_ops.stat_path(p) is None for p in files):
            if store.x10_progress() < started:
                store.set_x10_progress(started)
            return 0
        count = 0
        with file_lock(self.path):
            if store.x10_progress() >= started:
                return 0  # another starter did the queue step while this one waited for the lock
            readable = []
            for path in files:
                fault = read_fault(path)
                if fault is None:
                    readable.append(path)
                else:
                    report_io_fault(self.persona_dir, path, fault)
                    logger.warning("x10 fix: %s cannot be read; its candidates are multiplied when the gate claims them", path.name)
            prepared = [(path, *self._scaled_x10_content(path, factor, threshold)) for path in readable]
            store.set_x10_progress(started)  # raises before any file is written
            for path, data, ids in prepared:
                if not ids:
                    continue
                try:
                    write_jsonl_bytes(path, data)  # atomic and durable: the file is the old one or the new one
                except OSError as exc:  # the writer's one failure (its other error, a missing final newline, cannot happen: every line ends with one)
                    logger.warning(
                        "x10 fix: could not rewrite %s (%s: %s); its %d selected candidate(s) stay at the old scale until the gate claims them (ids: %s)",
                        path.name, type(exc).__name__, exc, len(ids), ", ".join(ids),
                    )
                    continue
                count += len(ids)
                logger.info(
                    "pending queue: rewrote %s with the feelings of %d candidate(s) multiplied by %s (ids: %s)",
                    path.name, len(ids), factor, ", ".join(ids),
                )
        return count

    def _scaled_x10_content(self, path: Path, factor: float, threshold: float) -> tuple[bytes, list[str]]:
        """The new content of one queue-shaped file with its small `making` entries multiplied, and the ids it multiplied (the caller holds the lock).

        Built in memory, nothing is written here. No ids (and empty content) when the file is missing, empty, or nothing in it is
        selected: the caller does not create or rewrite such a file. A read fault raises. The ids are logged by the caller once,
        so the entries can be found by hand if the fix ever has to be undone.
        """
        if file_ops.stat_path(path) is None:
            return b"", []
        lines: list[bytes] = []
        multiplied: list[str] = []
        # RAISE: a file that cannot be read must stop the start-up, not be skipped and rewritten without its lines.
        for text, entry in iter_jsonl_raw(path, recover=Recovery.RAISE, bad_lines=True, persona_dir=self.persona_dir):
            scaled = None if entry is None else _scaled_candidate(entry, factor, threshold)
            encoded = None
            if scaled is not None:
                try:
                    # "raise", not "null": an entry holding a NaN or an infinity in a field the fix does not touch would be changed by
                    # the encoder, so it is left as it is and logged like any entry that cannot be multiplied safely (P4, P9b).
                    encoded = encode_jsonl(scaled, nonfinite="raise")
                except (ValueError, TypeError) as exc:
                    logger.warning("x10 fix: pending candidate %s skipped, it cannot be written back unchanged (%s)", entry.get("id"), exc)  # type: ignore[union-attr]
            if encoded is None:
                lines.append(text.encode("utf-8", "surrogateescape") + b"\n")
            else:
                lines.append(encoded)
                multiplied.append(str(entry.get("id")))  # type: ignore[union-attr]
        if not multiplied:
            return b"", []
        # The caller writes with `write_jsonl_bytes`, not `write_jsonl`: that one decodes its payload as UTF-8, and a line kept
        # byte for byte may not be valid UTF-8.
        return b"".join(lines), multiplied


class ClaimedBatch:
    """A batch taken by :meth:`PendingQueue.claim`: ``entries`` to work through, ``settle`` each one, then ``close``."""

    def __init__(self, queue: PendingQueue, entries: list[dict]) -> None:
        self._queue = queue
        self.entries = entries
        self._settled: set[str] = set()

    def settle(self, entry: dict) -> None:
        """Record that ``entry`` is dealt with (promoted, dropped on purpose, requeued or set aside).

        An ``OSError`` writing the record is logged and the entry stays unsettled: it is replayed by the next claim,
        which is the safe direction.
        """
        claim_id = entry.get("_claim_id")
        if not claim_id or claim_id in self._settled:
            return
        try:
            append_jsonl(self._queue.settled_path, {"id": claim_id}, nonfinite="null")
        except OSError as exc:
            logger.warning(
                "pending queue: could not record entry id=%s (claim %s) as settled (%s: %s); it stays unsettled and "
                "will be replayed by the next run",
                entry.get("id") or entry.get("memory_id"), claim_id, type(exc).__name__, exc,
            )
            return
        self._settled.add(claim_id)

    def close(self) -> None:
        """Delete the processing then the settled file iff every entry is settled; otherwise leave both for the next claim.

        The processing file goes first: a kill between the two leaves a settled file with no processing file, which is harmless
        (deleting the settled file first would replay everything).
        """
        if any(e.get("_claim_id") not in self._settled for e in self.entries):
            return
        self._queue.processing_path.unlink(missing_ok=True)
        self._queue.settled_path.unlink(missing_ok=True)


def route_write(store: MemoryStore, mem: Memory, *, source: str) -> str:
    """Route an automatic write by memory_type: enqueue if gated, else create.

    A gated type (anything not in ``GATE_BYPASS_TYPES``) is enqueued as a
    candidate; a bypass type is written straight to ``memories.db``. Locates the
    persona's queue via ``store.persona_dir`` so callers need only the store +
    the Memory they already hold. Returns ``mem.id`` (matching ``store.create``).

    A queued memory's feelings are checked against her vocabulary when it is queued (spec section 6), so a name a bridge-less
    command must discard never reaches the queue.
    """
    if mem.memory_type in GATE_BYPASS_TYPES:
        return store.create(mem)
    PendingQueue(store.persona_dir).enqueue(store.checked(mem), source=source)
    return mem.id
