"""One-time backwards-compatibility migration for timed conversation compaction.

An install that predates compaction (or any upgrade into it) has an
``active_conversations/<session_id>.jsonl`` buffer that has never been compacted —
potentially hundreds of aged, already-extracted turns. The live path
(``apply_budget`` backstop) and the daily cadence both call ``compact_conversation``,
which folds *all* removable turns in *one* provider call — on a large backlog that is
a single enormous summary call ("hit cold").

``run_backlog_migration`` drains that backlog ONCE, GRACEFULLY, at startup, before the
live path touches it, by REPLAYING the daily cadence: it folds in 24h time-increments,
oldest cohort first — fold everything ≥N days old, then ≥(N-1) days old + the running
summary, … down to the live 24h cutoff. Each provider call therefore sees at most ~one
day of new messages plus the re-compressed summary, never the whole backlog. It is a
thin *driver* over the shared compaction core (``compact_conversation`` with a stepped
``older_than``) — no second compaction implementation, so every core invariant
(lossless-before-lossy, cursor guard, ``min_keep_tail``, idempotency, lock) is reused.

Run-once is gated by the marker ``archived_conversations/.compat_migrated``, written
**only** when every active session reached a *drained* end-state. A transient miss
(``locked`` — a live compaction holds the lock; ``archive_failed`` — I/O hiccup) leaves
the session undrained and withholds the marker, so a later restart retries cleanly. The
whole entry point is fault-isolated: it never raises, so a migration failure can never
break bridge startup.
"""

from __future__ import annotations

import enum
import logging
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path

from brain.bridge.provider import LLMProvider
from brain.chat.compaction import compact_conversation
from brain.health.json_io import write_json
from brain.ingest.buffer import (
    NotNow,
    acquire_compaction_lock,
    keep_damaged_turns_aside,
    list_active_sessions,
    read_cursor,
    read_session,
    release_compaction_lock,
    rewrite_session_atomic,
    session_append_lock,
)

logger = logging.getLogger(__name__)

_MARKER_NAME = ".compat_migrated"
_SECTIONS_MARKER_NAME = ".sections_migrated"

# Reasons (from CompactionResult.reason) that mean "nothing left to fold now" — a
# genuine drained end-state. Everything else that returns compacted=False is a
# miss (locked / not_now / archive_failed) that must NOT be treated as done.
_DRAINED_REASONS = frozenset({"nothing_aged", "cursor_none"})


@dataclass
class MigrationResult:
    """Outcome of one run_backlog_migration call (for logging + tests)."""

    already_migrated: bool = False     # marker present at entry → no-op
    marker_written: bool = False       # all sessions drained → marker written this run
    sessions_seen: int = 0
    sessions_drained: int = 0
    total_compacted: int = 0           # raw turns folded across all sessions
    total_passes: int = 0             # compact_conversation calls made
    undrained_sessions: list[str] = field(default_factory=list)  # transient / errored / ceiling


def _marker_path(persona_dir: Path) -> Path:
    # Resolve directly — do NOT route through buffer._archived_conversations_dir,
    # which mkdirs the dir as a side effect (we must read existence first).
    return Path(persona_dir) / "archived_conversations" / _MARKER_NAME


def _write_marker(persona_dir: Path, payload: dict) -> None:
    """Atomically write the run-once marker (mkdir parent first, tmp + os.replace)."""
    write_json(_marker_path(persona_dir), payload, indent=None)


def _parse_ts(raw: object) -> datetime | None:
    if not raw:
        return None
    try:
        dt = datetime.fromisoformat(str(raw).replace("Z", "+00:00"))
    except (ValueError, TypeError):
        return None
    return dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt


def _drain_session(
    persona_dir: Path,
    session_id: str,
    *,
    provider: LLMProvider,
    step: timedelta,
    older_than_floor: timedelta,
    now: datetime,
    max_passes: int,
    result: MigrationResult,
) -> bool:
    """Fold one session's backlog in time increments — OLDEST cohort first.

    This historically REPLAYS the daily cadence: fold everything older than the
    oldest whole-``step`` boundary, then lower the age threshold by one ``step``
    each pass, folding the next cohort into the running summary, down to
    ``older_than_floor`` (the live cadence's own 24h cutoff). With ``step`` =
    ``older_than_floor`` = 24h that is exactly "fold all messages ≥3 days old, then
    ≥2 days old + the summary, then ≥1 day old + the summary". Each provider call
    therefore sees at most ~one ``step`` of new messages plus the re-compressed
    summary — never the whole backlog. Returns True iff drained (no transient miss
    / ceiling / error).
    """
    # Before it is judged to have nothing to fold: lost turns come back first, and a conversation that waits is not drained.
    if isinstance(keep_damaged_turns_aside(persona_dir, session_id), NotNow):
        return False
    cursor = read_cursor(persona_dir, session_id)
    if cursor is None:
        # Nothing extracted yet → genuinely nothing foldable; a drained no-op.
        return True
    turns = read_session(persona_dir, session_id)
    aged = [
        now - ts
        for ts in (
            _parse_ts(t.get("ts")) for t in turns if t.get("speaker") != "summary"
        )
        if ts is not None and (now - ts) >= older_than_floor
    ]
    if not aged:
        return True  # nothing older than the floor → nothing to fold
    # Highest step that still covers the oldest aged turn; descend to the floor so
    # the OLDEST messages fold first (the user's "3 days old, then 2 days old +
    # summary" semantics). int() floors, so step*k ≤ oldest_age — the oldest cohort
    # is always captured at k = n_steps.
    n_steps = max(1, int(max(aged) / step))
    if n_steps > max_passes:
        logger.warning(
            "backlog migration: session=%s needs %d steps > max_passes=%d; capping "
            "(some of the oldest backlog will fold next start)",
            session_id, n_steps, max_passes,
        )
        n_steps = max_passes
    for k in range(n_steps, 0, -1):
        res = compact_conversation(
            persona_dir,
            session_id,
            older_than=max(older_than_floor, step * k),
            fold_existing_summary=True,
            provider=provider,
            now=now,
        )
        result.total_passes += 1
        if res.compacted:
            # Progress (reason=="ok"; a provider failure still returns compacted=
            # True with a deterministic soft note — still progress, never spins).
            result.total_compacted += res.compacted_n
            continue
        if res.reason not in _DRAINED_REASONS:
            # locked / not_now / archive_failed: stop, withhold marker, retry at the next start.
            return False
        # nothing_aged for this cohort (an empty step) → continue to the next.
    return True


def run_backlog_migration(
    persona_dir: Path,
    *,
    provider: LLMProvider,
    step: timedelta = timedelta(hours=24),
    older_than_floor: timedelta = timedelta(hours=24),
    now: datetime | None = None,
    max_passes_per_session: int = 1000,
) -> MigrationResult:
    """Drain every active conversation's pre-compaction backlog, once, by REPLAYING
    the daily cadence in ``step`` (default 24h) time-increments, oldest cohort first.

    Fault-isolated: never raises. The run-once marker is written only when EVERY
    active session reaches a drained end-state; any transient miss / error / ceiling
    withholds it so a later restart retries. See module docstring + _drain_session.
    """
    result = MigrationResult()
    persona_dir = Path(persona_dir)
    now = now or datetime.now(UTC)
    try:
        if _marker_path(persona_dir).exists():
            result.already_migrated = True
            return result

        # Create the archive dir up-front (before any provider call) as a visible
        # "migration started" indicator, and log a start line — so a running-but-slow
        # migration is observable from the filesystem and the log. The MARKER (not
        # the dir) is the run-once gate, so creating the dir early is safe for
        # idempotency: an incomplete run leaves the dir present but the marker absent.
        (persona_dir / "archived_conversations").mkdir(parents=True, exist_ok=True)
        sessions = list_active_sessions(persona_dir)
        result.sessions_seen = len(sessions)
        logger.info(
            "backlog migration: starting — %d active session(s): %s",
            len(sessions), sessions,
        )
        all_drained = True
        for sid in sessions:
            try:
                drained = _drain_session(
                    persona_dir, sid,
                    provider=provider, step=step, older_than_floor=older_than_floor,
                    now=now, max_passes=max_passes_per_session, result=result,
                )
            except Exception:
                logger.exception("backlog migration: session=%s raised; left undrained", sid)
                drained = False
            if drained:
                result.sessions_drained += 1
            else:
                all_drained = False
                result.undrained_sessions.append(sid)

        # Write the run-once marker ONLY if nothing was left undrained.
        if all_drained:
            _write_marker(persona_dir, {
                "migrated_at": datetime.now(UTC).isoformat(timespec="seconds"),
                "n_sessions": result.sessions_seen,
                "total_compacted": result.total_compacted,
            })
            result.marker_written = True

        logger.info(
            "backlog migration: sessions=%d drained=%d turns=%d passes=%d "
            "undrained=%d marker=%s",
            result.sessions_seen, result.sessions_drained, result.total_compacted,
            result.total_passes, len(result.undrained_sessions), result.marker_written,
        )
    except Exception:
        # Belt-and-suspenders: the entry point must never break bridge startup.
        logger.exception("backlog migration: top-level failure; marker NOT written")
    return result


# ---------------------------------------------------------------------------
# Sections migration (Phase 1 cascade) — legacy single-layer summary → tier 3
# ---------------------------------------------------------------------------
#
# An existing persona carries ONE single-layer summary of accumulated (often
# months-old) history. The oldest-edge cascade classifier keys on
# ``covers_from_ts``, so a section-less legacy row would otherwise be mislabelled
# "yesterday" and re-folded as recent — reproducing #82 for 100% of current
# personas. This one-time, marker-gated migration rewrites that row into the
# sectioned form seeded as TIER 3 ("a few days ago") with an explicit OLD-FLOOR
# ``covers_from_ts`` (``migration_now − _LEGACY_AGE_FLOOR``, 84h — inside the 72h
# band with margin), set UNCONDITIONALLY — never ``covers_until_ts`` — so the
# blob lands in tier 3, appears in the head for one pass, then evicts on the
# next daily pass like any other tier-3 content once past the eviction boundary
# (a graceful one-pass fade, not an instant drop). It is an in-place shape
# rewrite (no provider call). See plan §4 / spec §Open decision.


@dataclass
class SectionsMigrationResult:
    """Outcome of one run_sections_migration call (for logging + tests)."""

    already_migrated: bool = False   # marker present at entry → no-op
    marker_written: bool = False     # all sessions processed → marker written
    sessions_seen: int = 0
    sessions_migrated: int = 0       # rows rewritten legacy → sectioned this run


def _sections_marker_path(persona_dir: Path) -> Path:
    return Path(persona_dir) / "archived_conversations" / _SECTIONS_MARKER_NAME


class _SectionsOutcome(enum.Enum):
    """Tri-state result of one _migrate_one_session_sections call.

    MIGRATED  — the legacy row was rewritten into the sectioned form.
    NOOP      — nothing to do (no summary row / already sectioned / empty text).
    CONTENDED — not now: the per-session compaction lock was held by a concurrent
                writer, or ``keep_damaged_turns_aside`` answered ``NotNow`` (busy, or a
                file at fault). The session was SKIPPED and MUST withhold the run-once
                marker so a later boot retries. Distinct from NOOP so the caller
                never treats it as a benign done-state.
    """

    MIGRATED = "migrated"
    NOOP = "noop"
    CONTENDED = "contended"


def _migrate_one_session_sections(
    persona_dir: Path, session_id: str, *, now: datetime
) -> _SectionsOutcome:
    """Rewrite a session's legacy single-layer summary row into the sectioned form
    (tier 3, old-floor covers_from_ts), UNDER the per-session compaction lock.

    Joins the same advisory-lock protocol every other buffer writer uses
    (cascade_conversation / perform_rollover): acquire the lock BEFORE the read,
    do read → patch → rewrite inside the critical section, release in a finally.
    The acquire is NON-BLOCKING: on contention it returns CONTENDED (skip, do not
    proceed unguarded) BEFORE the try, so the finally never releases a lock we did
    not take (release is idempotent regardless).

    Idempotent: an already-sectioned row (or no summary / empty summary) returns
    NOOP. Immediately before the rewrite it RE-READS the buffer fresh and re-locates
    the summary row in the fresh turns, swapping only that row, as
    _install_cascade_row does, and holds the append lock from that read's
    keep-aside to the replace, so no ingest_turn append is lost.
    """
    from brain.chat.compaction import _LEGACY_AGE_FLOOR, _render_sections

    # Non-blocking acquire, BEFORE any read. On contention: skip, do not proceed.
    if not acquire_compaction_lock(persona_dir, session_id):
        return _SectionsOutcome.CONTENDED
    try:
        if isinstance(keep_damaged_turns_aside(persona_dir, session_id, marker_held=True), NotNow):
            return _SectionsOutcome.CONTENDED
        turns = read_session(persona_dir, session_id)
        summary_idx: int | None = None
        for i, t in enumerate(turns):
            if t.get("speaker") == "summary":
                summary_idx = i
                break
        if summary_idx is None:
            return _SectionsOutcome.NOOP
        row = turns[summary_idx]
        comp = dict(row.get("compaction") or {})
        sections = comp.get("sections")
        if isinstance(sections, dict) and sections:
            return _SectionsOutcome.NOOP  # already sectioned → idempotent no-op
        text = (row.get("text") or "").strip()
        if not text:
            return _SectionsOutcome.NOOP

        covers_until = comp.get("covers_until_ts") or row.get("ts") or now.isoformat(timespec="seconds")
        covers_from = (now - _LEGACY_AGE_FLOOR).isoformat(timespec="seconds")
        new_sections = {
            "72h": {"text": text, "covers_from_ts": covers_from, "covers_until_ts": covers_until},
        }
        comp["sections"] = new_sections
        comp["covers_until_ts"] = covers_until
        comp.setdefault("gen", 1)
        comp.setdefault("folded", True)
        new_row = dict(row)
        new_row["compaction"] = comp
        new_row["text"] = _render_sections(new_sections)

        # Re-read fresh immediately before the rewrite (CC1 fix): the compaction
        # lock excludes every other lock-holding writer, but ingest_turn never takes
        # it, so a live raw turn can have landed since the read above. Re-locate the
        # summary row in the FRESH turns and swap only that row, keeping every fresh
        # raw turn. (ingest_turn is append-only and never touches the summary row, so
        # the stale-computed new_row is still valid.) The append lock (#838 B31) is
        # held from here to the replace, so no turn lands between the read and it:
        # one saved meanwhile waits and goes into the rewritten file. The accepted
        # cost of that wait is written at ``compaction._still_held``.
        with session_append_lock(persona_dir, session_id):
            kept = keep_damaged_turns_aside(persona_dir, session_id, marker_held=True, lock_held=True)
            if isinstance(kept, NotNow):
                return _SectionsOutcome.CONTENDED
            fresh_turns = read_session(persona_dir, session_id)
            fresh_idx: int | None = None
            for i, t in enumerate(fresh_turns):
                if t.get("speaker") == "summary":
                    fresh_idx = i
                    break
            if fresh_idx is None:
                return _SectionsOutcome.NOOP  # summary row vanished under us → nothing to patch
            fresh_comp = fresh_turns[fresh_idx].get("compaction") or {}
            fresh_sections = fresh_comp.get("sections")
            if isinstance(fresh_sections, dict) and fresh_sections:
                # Another pass sectioned it while we worked → idempotent no-op, do not
                # overwrite.
                return _SectionsOutcome.NOOP
            new_turns = list(fresh_turns)
            new_turns[fresh_idx] = new_row
            rewrite_session_atomic(persona_dir, session_id, new_turns)
        return _SectionsOutcome.MIGRATED
    finally:
        release_compaction_lock(persona_dir, session_id)


def run_sections_migration(
    persona_dir: Path,
    *,
    now: datetime | None = None,
) -> SectionsMigrationResult:
    """Rewrite every active session's legacy single-layer summary row into the
    sectioned form (tier 3, old-floor), ONCE, gated by the ``.sections_migrated``
    marker. Fault-isolated: never raises. A per-session failure withholds the
    marker so a later restart retries (the tolerant reader + next cascade tick
    self-heal in the meantime). See module docstring + plan §4."""
    result = SectionsMigrationResult()
    persona_dir = Path(persona_dir)
    now = now or datetime.now(UTC)
    try:
        if _sections_marker_path(persona_dir).exists():
            result.already_migrated = True
            return result
        (persona_dir / "archived_conversations").mkdir(parents=True, exist_ok=True)
        all_ok = True
        for sid in list_active_sessions(persona_dir):
            result.sessions_seen += 1
            try:
                outcome = _migrate_one_session_sections(persona_dir, sid, now=now)
            except Exception:
                logger.exception("sections migration: session=%s raised; withholding marker", sid)
                all_ok = False
                continue
            if outcome is _SectionsOutcome.MIGRATED:
                result.sessions_migrated += 1
            elif outcome is _SectionsOutcome.CONTENDED:
                # Not now → session skipped this boot. Withhold the run-once marker
                # so the next start retries. A file at fault has its own report:
                # log at INFO here, never as an exception.
                all_ok = False
                logger.info(
                    "sections migration: session=%s cannot be rewritten now; "
                    "skipped this boot, marker withheld (retries next start)", sid,
                )
            # _SectionsOutcome.NOOP → nothing to count.
        if all_ok:
            _write_marker_at(
                _sections_marker_path(persona_dir),
                {
                    "migrated_at": datetime.now(UTC).isoformat(timespec="seconds"),
                    "n_sessions": result.sessions_seen,
                    "n_migrated": result.sessions_migrated,
                },
            )
            result.marker_written = True
        logger.info(
            "sections migration: sessions=%d migrated=%d marker=%s",
            result.sessions_seen, result.sessions_migrated, result.marker_written,
        )
    except Exception:
        logger.exception("sections migration: top-level failure; marker NOT written")
    return result


def _write_marker_at(path: Path, payload: dict) -> None:
    """Atomically write a run-once marker (mkdir parent, tmp + fsync + os.replace)."""
    write_json(path, payload, indent=None)
