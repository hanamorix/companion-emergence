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

from brain.health.json_io import (
    Recovery,
    append_jsonl,
    iter_jsonl,
    iter_jsonl_raw,
    keep_lines_aside,
    write_jsonl,
)
from brain.health.report import report_io_fault
from brain.health.unreadable import move_queue_aside, queue_leftovers
from brain.initiate.schemas import (
    CandidateKind,
    CandidateSource,
    EmotionalSnapshot,
    InitiateCandidate,
    SemanticContext,
    make_candidate_id,
)
from brain.utils.file_lock import file_lock
from brain.utils.file_ops import delete_file

logger = logging.getLogger(__name__)

#: A queued candidate's identity: two with the same one are the same reach-out.
QueueKey = tuple[str, str, str]


def queue_key(candidate: InitiateCandidate) -> QueueKey:
    return (candidate.kind, candidate.source, candidate.source_id)


def _is_queued(queue: Path, key: QueueKey) -> bool:
    return any(
        (row.get("kind"), row.get("source"), row.get("source_id")) == key
        for row in iter_jsonl(queue, recover=Recovery.RAISE)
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
        queued = _is_queued(queue, key)
    except OSError as first:
        try:
            with file_lock(queue):
                moved = move_queue_aside(persona_dir, [queue])
        except OSError:
            moved = False
        if not moved:
            raise first
        queued = _is_queued(queue, key)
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
    """Put the entries of outreach queue files that were set aside back into the queue (#838 2.3), oldest file first, each with
    its own time and id; a file is deleted once every entry of it is in the queue. An unreadable queue is renamed aside first.

    Each entry is queued with the name of its file, and the review leaves it alone while that file is there (also when it cannot
    be read then). Returns the keys of the entries of a file that reads and is still there, so that the same reach-out emitted
    again by its source waits too. So a file that could not be taken in whole or deleted never gets a reach-out sent twice.

    Accepted edges (#838 2.3, P4): an entry sent from the fresh queue while its old file could not be read is queued again when
    the file reads; while a file cannot be deleted, its queued entries still count toward the emitters' queue-depth limit.
    """
    queue = persona_dir / "initiate_candidates.jsonl"
    with file_lock(queue):  # released before the entries are added: the appends take it themselves
        if not move_queue_aside(persona_dir, [queue]):
            return set()  # the run's own read of the queue raises
    held: set[QueueKey] = set()
    for _tag, path in sorted(queue_leftovers(queue).items()):
        candidates: list[tuple[InitiateCandidate, datetime]] = []
        rejected: list[tuple[int, str]] = []
        try:
            lines = iter_jsonl_raw(path, recover=Recovery.RAISE, bad_lines=True)
            for position, (text, record) in enumerate(lines, start=1):
                try:
                    candidate = InitiateCandidate.from_dict(record or {})
                    hash(queue_key(candidate))  # a list or object here would stop every review
                    candidates.append((candidate, datetime.fromisoformat(candidate.ts)))
                except (KeyError, TypeError, ValueError, AttributeError):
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
                    leftover=path.name,
                )
                if not _is_queued(queue, queue_key(candidate)):  # a failed append is only logged
                    raise OSError(f"{queue.name}: an entry of {path.name} was not written")
            keep_lines_aside(queue, persona_dir, rejected)  # kept with the queue's own damaged lines
            delete_file(path)
        except OSError as exc:  # json-io: ok -- 2.3: reported; the file stays and its queued entries are held back
            report_io_fault(persona_dir, path, exc)
            held |= keys
    return held


def read_candidates(persona_dir: Path) -> list[InitiateCandidate]:
    """Return all queued candidates (oldest first)."""
    queue = persona_dir / "initiate_candidates.jsonl"
    out: list[InitiateCandidate] = []
    # RAISE: remove_candidate rewrites the queue from this read, so a failed read must not look like an empty queue.
    for raw in iter_jsonl(queue, recover=Recovery.RAISE):
        out.append(InitiateCandidate.from_dict(raw))
    return out


def remove_candidate(persona_dir: Path, candidate_id: str) -> None:
    """Atomically remove one candidate from the queue by ID.

    Rewrites the queue file without the target row. Used after a
    candidate has been processed (decision written to audit).

    Side effect: corrupt rows already in the queue are dropped during
    the rewrite. iter_jsonl warns on each at read time;
    no separate audit is written here. For a queue file this is the
    correct behaviour (a corrupt candidate row is unrecoverable), but
    callers should be aware that rewriting the queue is also a cleanup
    operation.
    """
    queue = persona_dir / "initiate_candidates.jsonl"
    if not queue.exists():
        return
    # The file lock makes read-and-rewrite one step against emit_initiate_candidate's append: an append
    # landing between the read and the replace used to be lost.
    with file_lock(queue):
        surviving = [c for c in read_candidates(persona_dir) if c.candidate_id != candidate_id]
        write_jsonl(queue, [c.to_dict() for c in surviving], fsync=False, on_error="log", nonfinite="null")
