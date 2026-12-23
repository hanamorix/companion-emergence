"""Deterministic candidate emission — no LLM, no cost.

Event sources call emit_initiate_candidate() with structured metadata.
Idempotent on source_id: re-emission of the same source is a no-op.

The queue file is initiate_candidates.jsonl in the persona dir. Append
contract: every writer reopens (per the v0.0.8 retention contract).
"""

from __future__ import annotations

import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from brain.health.anomaly import BrainAnomaly
from brain.health.json_io import (
    Recovery,
    append_jsonl,
    iter_jsonl_raw,
    keep_lines_aside,
    write_jsonl,
)
from brain.health.jsonl_nul_repair import decide_lines
from brain.health.jsonl_reader import UnloadableJsonlLineError, classify_line
from brain.health.report import report_anomaly, report_io_fault
from brain.health.unreadable import move_queue_aside, queue_leftovers
from brain.initiate.schemas import (
    CandidateKind,
    CandidateSource,
    EmotionalSnapshot,
    InitiateCandidate,
    SemanticContext,
    make_candidate_id,
)
from brain.utils.damaged_files import is_fail_closed_jsonl
from brain.utils.file_lock import file_lock
from brain.utils.file_ops import delete_file, stat_path

logger = logging.getLogger(__name__)

#: A queued candidate's identity: two with the same one are the same reach-out.
QueueKey = tuple[str, str, str]


def queue_key(candidate: InitiateCandidate) -> QueueKey:
    return (candidate.kind, candidate.source, candidate.source_id)


def _is_queued(queue: Path, key: QueueKey, *, persona_dir: Path | None = None) -> bool:
    # The raw reader goes past a line the parser cannot load, so one such line does not stop every emit.
    return any(
        (row.get("kind"), row.get("source"), row.get("source_id")) == key
        for _text, row in iter_jsonl_raw(queue, recover=Recovery.RAISE, persona_dir=persona_dir)
    )


def emit_initiate_candidate(
    persona_dir: Path,
    *,
    kind: CandidateKind,
    source: CandidateSource,
    source_id: str,
    semantic_context: SemanticContext,
    emotional_snapshot: EmotionalSnapshot | None = None,
    proposal: dict[str, Any] | None = None,
    now: datetime | None = None,
    candidate_id: str | None = None,
    leftover: str | None = None,
) -> None:
    """Append one candidate to <persona_dir>/initiate_candidates.jsonl.

    Idempotent on (kind, source, source_id): re-emission is a no-op.
    Creates the queue file if it doesn't exist. A failed append is logged
    and dropped. A queue that cannot be read is renamed aside (#838 2.3)
    and the candidate goes into a fresh one; if the rename fails, the read
    fault is raised. ``now`` and ``candidate_id`` keep a candidate's own
    time and id when it is queued again; ``leftover`` names the set-aside
    file it is being taken in from.
    """
    queue = persona_dir / "initiate_candidates.jsonl"
    key: QueueKey = (kind, source, source_id)

    # Dedupe check against existing queue contents.
    try:
        queued = _is_queued(queue, key, persona_dir=persona_dir)
    except OSError as first:
        try:
            with file_lock(queue):
                moved = move_queue_aside(persona_dir, [queue])
        except OSError:
            moved = False
        if not moved:
            raise first
        queued = _is_queued(queue, key, persona_dir=persona_dir)
    if queued:
        return

    now = now or datetime.now(UTC)
    candidate = InitiateCandidate(
        candidate_id=candidate_id or make_candidate_id(now),
        ts=now.isoformat(),
        kind=kind,
        source=source,
        source_id=source_id,
        emotional_snapshot=emotional_snapshot,
        semantic_context=semantic_context,
        claimed_at=None,
        proposal=proposal,
        leftover=leftover,
    )

    append_jsonl(queue, candidate.to_dict(), on_error="log", nonfinite="null")


def take_in_leftover_candidates(persona_dir: Path) -> set[QueueKey]:
    """Put the entries of outreach queue files that were set aside back into the queue (#838 2.3), newest file first, each with
    its own time and id; a file is deleted once every entry of it is in the queue. An unreadable queue is renamed aside first.
    An entry whose twin (same kind, source and source id) is queued already is not added, so it goes with its file and the
    newer one stays (B24).

    Each entry is queued with the name of its file, added to the names it already waited on, and the review leaves it alone
    while any of those files is there (also when it cannot be read then). Returns the keys of the entries of a file that reads and is still there, so that the same reach-out emitted
    again by its source waits too. So a file that could not be taken in whole or deleted never gets a reach-out sent twice.

    Accepted edges (#838 2.3, P4): an entry sent from the fresh queue while its old file could not be read is queued again when
    the file reads; an entry not added because its twin is queued does not make the twin wait on its file; while a file cannot
    be deleted, its queued entries still count toward the emitters' queue-depth limit.
    """
    queue = persona_dir / "initiate_candidates.jsonl"
    with file_lock(queue):  # released before the entries are added: the appends take it themselves
        if not move_queue_aside(persona_dir, [queue]):
            return set()  # the run's own read of the queue raises
    held: set[QueueKey] = set()
    for _tag, path in sorted(queue_leftovers(queue).items(), reverse=True):
        candidates: list[tuple[InitiateCandidate, datetime]] = []
        rejected: list[tuple[int, str]] = []
        try:
            lines = iter_jsonl_raw(path, recover=Recovery.RAISE, bad_lines=True, persona_dir=persona_dir)
            for position, (text, record) in enumerate(lines, start=1):
                try:
                    candidates.append(_candidate_from_row(record or {}))
                except _UNUSABLE_ROW:
                    rejected.append((position, text))
        except OSError as exc:  # json-io: ok -- 2.3: reported; the file stays and is read again at the next review
            report_io_fault(persona_dir, path, exc)
            continue
        keys = {queue_key(candidate) for candidate, _ in candidates}
        try:
            for candidate, queued_at in candidates:
                emit_initiate_candidate(
                    persona_dir,
                    kind=candidate.kind,
                    source=candidate.source,
                    source_id=candidate.source_id,
                    semantic_context=candidate.semantic_context,
                    emotional_snapshot=candidate.emotional_snapshot,
                    proposal=candidate.proposal,
                    now=queued_at,
                    candidate_id=candidate.candidate_id,
                    leftover=_MARK_SEPARATOR.join(dict.fromkeys([*_marks(candidate), path.name])),
                )
                # A failed append is only logged; and a twin the review cannot use must not stand in for this entry.
                if all(queue_key(queued) != queue_key(candidate) for queued in read_candidates(persona_dir)):
                    raise OSError(f"{queue.name}: an entry of {path.name} is not in the queue")
            keep_lines_aside(queue, persona_dir, rejected)  # kept with the queue's own damaged lines
            delete_file(path)
        except OSError as exc:  # json-io: ok -- 2.3: reported; the file stays and its queued entries are held back
            # Accepted (#838 6.1): a read that failed inside has its own row (what is wrong with the file) beside this one (what
            # follows), and a file named two ways can show as two alarms. An alarm that comes sooner for a lasting fault does no harm.
            report_io_fault(persona_dir, path, exc)
            held |= keys
    return held


#: Between the file names in one ``leftover`` mark: no file name holds it.
_MARK_SEPARATOR = "/"
#: What :func:`_candidate_from_row` raises for a row the review cannot use.
_UNUSABLE_ROW = (KeyError, TypeError, ValueError, AttributeError, OverflowError)


def _marks(candidate: InitiateCandidate) -> list[str]:
    """The names of the set-aside queue files ``candidate`` waits on."""
    return [name for name in (candidate.leftover or "").split(_MARK_SEPARATOR) if name]


def waits_on_a_leftover(persona_dir: Path, candidate: InitiateCandidate) -> bool:
    """Whether a set-aside queue file the candidate was taken in from is still there (#838 2.3)."""
    return any(stat_path(persona_dir / name) is not None for name in _marks(candidate))


def _candidate_from_row(row: dict[str, Any]) -> tuple[InitiateCandidate, datetime]:
    """A queue row as a candidate and its time. Raises one of ``_UNUSABLE_ROW`` for a row that would stop a review."""
    candidate = InitiateCandidate.from_dict(row)
    queued_at = datetime.fromisoformat(candidate.ts)
    hash(queue_key(candidate))  # a list or an object here cannot go into a set
    context = candidate.semantic_context
    if candidate.emotional_snapshot is not None:
        format(candidate.emotional_snapshot.delta_sigma, ".2f")  # as the review's gate renders it
    for field, usable in (
        ("candidate_id", isinstance(candidate.candidate_id, str)),
        ("ts (it has no time zone)", queued_at.tzinfo is not None),
        ("leftover", isinstance(candidate.leftover, str | None)),
        ("source_meta", isinstance(context.source_meta, dict | None)),
        ("linked_memory_ids", all(isinstance(memory_id, str) for memory_id in context.linked_memory_ids)),
    ):
        if not usable:
            raise ValueError(f"unusable {field}")
    return candidate, queued_at


def read_candidates(persona_dir: Path) -> list[InitiateCandidate]:
    """Return all queued candidates the review can use, in queue order.

    A row it cannot use, and a line the parser cannot load, are reported, skipped and left in the queue (#838 2.3, 6.1).
    Accepted edges (P4): while an unusable row is there, the same reach-out emitted again is refused as queued already;
    while an unloadable line is there, no entry can be taken out (:func:`remove_candidate`), so nothing is sent.
    """
    queue = persona_dir / "initiate_candidates.jsonl"
    out: list[InitiateCandidate] = []
    # RAISE: a failed read must not look like an empty queue.
    for text, raw in iter_jsonl_raw(queue, recover=Recovery.RAISE, bad_lines=True, persona_dir=persona_dir):
        if raw is None:
            verdict = classify_line(text)
            if verdict.unloadable:
                _report_skipped(persona_dir, queue, f"a line cannot be loaded; it is skipped and kept: {verdict.reason}")
            continue
        try:
            candidate, _queued_at = _candidate_from_row(raw)
        except _UNUSABLE_ROW as exc:
            _report_skipped(
                persona_dir,
                queue,
                f"an entry cannot be used; it is skipped and kept in the queue: "
                f"{raw.get('candidate_id')!r:.80}: {type(exc).__name__}: {exc}",
            )
            continue
        out.append(candidate)
    return out


def _report_skipped(persona_dir: Path, queue: Path, detail: str) -> None:
    report_anomaly(
        persona_dir,
        BrainAnomaly(
            timestamp=datetime.now(UTC),
            file=queue.name,
            kind="schema_mismatch",
            action="alarmed_unrecoverable",
            quarantine_path=None,
            likely_cause="unknown",
            detail=detail[:200],
        ),
        failure_of=queue,
    )


def remove_candidate(persona_dir: Path, candidate_id: str) -> bool:
    """Take one candidate out of the queue by ID; True when it is out.

    Rewrites the queue file without the target row, every other row as it was read. False, with the fault reported, when the
    queue cannot be read, locked or rewritten, or the entry or the file is no longer there: the caller then sends nothing
    (#838 B24). Damaged lines the rewrite would drop or replace are kept aside first (#838 4.1), as the JSONL pass handles
    them (``decide_lines``); if that fails nothing is rewritten.
    """
    queue = persona_dir / "initiate_candidates.jsonl"
    try:
        # The file lock makes read-and-rewrite one step against emit_initiate_candidate's append: an append
        # landing between the read and the replace used to be lost.
        with file_lock(queue):
            lines = iter_jsonl_raw(queue, recover=Recovery.RAISE, bad_lines=True)
            plan = decide_lines([(text, row is not None) for text, row in lines], is_fail_closed_jsonl((queue.name,)))
            rows = []
            for text in plan.out:
                verdict = classify_line(text)
                if verdict.data is None:  # #646: a line left in place stops the rewrite, which would drop it
                    raise UnloadableJsonlLineError(None, verdict.reason or "", queue)
                rows.append(verdict.data)
            surviving = [row for row in rows if row.get("candidate_id") != candidate_id]
            if len(surviving) == len(rows):
                raise OSError(f"the entry is no longer in {queue.name}")
            keep_lines_aside(queue, persona_dir, plan.kept)
            write_jsonl(queue, surviving, nonfinite="null")  # synced: a power cut must not bring a sent entry back
    except (OSError, UnloadableJsonlLineError) as exc:  # json-io: ok -- B24: reported; the caller sends nothing
        logger.warning("initiate queue: entry %s was not taken out: %s", candidate_id, exc)
        report_io_fault(
            persona_dir, queue, exc, note="an entry could not be taken out of the queue; nothing is sent from it now"
        )
        return False
    return True
