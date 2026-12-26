"""Initiate audit log — append + read + per-row state mutation.

File contract:
- initiate_audit.jsonl (active) — per-row mutations allowed via atomic rewrite
- initiate_audit.YYYY.jsonl.gz (archives) — yearly archive, kept forever

Mirrors brain.soul.audit + iter_audit_full from the v0.0.8 retention work.
Same forever-keep policy: every decision Nell makes about reaching out
must remain accessible.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path

from brain.health.json_io import (
    Recovery,
    append_jsonl,
    iter_jsonl,
    iter_jsonl_raw,
    keep_lines_aside,
    write_jsonl,
)
from brain.health.jsonl_nul_repair import decide_lines
from brain.health.jsonl_reader import UnloadableJsonlLineError, classify_line
from brain.health.log_rotation import archive_rows, read_year_archive, year_archives
from brain.initiate import presence_state
from brain.initiate.d_call_schema import DCallRow
from brain.initiate.schemas import AuditRow, StateName
from brain.utils.damaged_files import is_fail_closed_jsonl
from brain.utils.file_lock import file_lock

logger = logging.getLogger(__name__)

# Decisions whose reply-lag matters for compute_user_presence's
# response_lag_p50 signal (#225). Mirrors user_pattern._SEND_DECISIONS —
# duplicated here (rather than imported) to keep this module's transition
# classification self-contained; not derived from user_pattern to avoid a
# reverse dependency (user_pattern doesn't import audit.py).
_SEND_DECISIONS = frozenset({"send_notify", "send_quiet"})

# Guards update_audit_state's read-all/mutate/rewrite-all body (#225 round 2,
# stage-3 finding 4). No lock existed for this before: the old full-rescan
# design tolerated that because it always re-derived from whatever was
# currently on disk. This change's reply-lag event-counter now mutates
# presence_state.json in memory at the moment a transition is applied, so a
# lost update inside this read-modify-write could leave presence_state.json
# diverged from the audit trail — a new failure mode this lock exists to
# close. Atomicity only; the O(file size) rewrite algorithm is unchanged
# (out of scope per the task brief).
_AUDIT_LOCK = threading.Lock()


def append_audit_row(persona_dir: Path, row: AuditRow) -> bool:
    """Append one row to initiate_audit.jsonl (creates file lazily); False when it could not be written (logged)."""
    path = persona_dir / "initiate_audit.jsonl"
    return append_jsonl(path, row.to_dict(), on_error="log", nonfinite="null") is not None


def update_audit_state(
    persona_dir: Path,
    *,
    audit_id: str,
    new_state: StateName,
    at: str,
) -> bool:
    """Mutate one audit row's delivery block to record a state transition; True when the log was rewritten with it.

    Atomic via temp + rename. The audit log row mutates in place — the
    delivery.state_transitions array carries the full timeline, but the
    current_state field reflects the latest.

    #225: also the reply-lag event hook. At the point the target row is
    found, its PRE-transition delivery.current_state and original send ts
    are already in memory (zero extra I/O) BEFORE record_transition mutates
    it. If this transition is the row's first entry into replied_explicit
    (edge-triggered — a duplicate/retried post for an already-replied row
    must not double-fold) and the row was a real send, the lag is folded
    into presence_state.json's running reply-lag mean. The whole
    read-modify-write body is now guarded by `_AUDIT_LOCK`: a lost update
    here could otherwise leave presence_state.json diverged from what
    initiate_audit.jsonl actually contains.
    """
    path = persona_dir / "initiate_audit.jsonl"
    if not path.exists():
        return False
    with _AUDIT_LOCK:
        rows: list[AuditRow | dict] = []
        found = False
        lag_seconds: float | None = None
        # The file lock makes read-and-rewrite one step against the (separate-process or thread) appenders:
        # an append landing between the read and the replace used to be lost.
        with file_lock(path):
            # RAISE: the rows are rewritten below, so a failed read must not look like a short log.
            lines = iter_jsonl_raw(path, recover=Recovery.RAISE, bad_lines=True, persona_dir=persona_dir)
            # The pass's own line handling (#838 4.2): the readable records of a NUL-damaged line take its place.
            plan = decide_lines([(text, rec is not None) for text, rec in lines], is_fail_closed_jsonl((path.name,)))
            for text in plan.out:
                verdict = classify_line(text)
                rec = verdict.data
                if rec is None:  # #646, S75: a line left in place stops the rewrite, which would drop it
                    raise UnloadableJsonlLineError(None, verdict.reason or "", path)
                try:
                    row = AuditRow.from_dict(rec)
                except KeyError as exc:
                    logger.warning("carrying over an audit row without a needed key in %s: %s", path, exc)
                    rows.append(rec)  # unchanged (#838 B16Q2): a dropped row would be put back by the daily copy every run
                    continue
                if row.audit_id == audit_id:
                    old_state = (row.delivery or {}).get("current_state")
                    send_ts_str = row.ts
                    row.record_transition(new_state, at)
                    found = True
                    if (
                        row.decision in _SEND_DECISIONS
                        and row.kind != "voice_edit_proposal"  # #925: accepting an edit is no conversational reply
                        and new_state == "replied_explicit"
                        and old_state != "replied_explicit"
                    ):
                        lag_seconds = _reply_lag_seconds(send_ts_str, at)
                rows.append(row)
            if not found:
                return False
            # The rewrite drops or replaces the damaged lines, so their bytes are kept aside first (#838 4.1).
            try:
                keep_lines_aside(path, persona_dir, plan.kept)
            except OSError:  # json-io: ok -- spec 4.1: keep_lines_aside reported the fault; nothing is rewritten
                return False
            records = [r.to_dict() if isinstance(r, AuditRow) else r for r in rows]
            if not write_jsonl(path, records, fsync=False, on_error="log", nonfinite="null"):
                return False
        if lag_seconds is not None:
            try:
                presence_state.fold_reply_lag(persona_dir, lag_seconds)
            except Exception:
                logger.debug("update_audit_state: fold_reply_lag failed", exc_info=True)
    return True


def awaits_answer(row: dict) -> bool:
    """Whether this audit row was sent and neither replied to nor dismissed. `update_audit_state` only finds rows in the
    active log, so the yearly rotation leaves these there (#935). A damaged row does not count: no answer can be
    recorded on a row that cannot be read, so it goes to its year's archive."""
    try:
        sent = AuditRow.from_dict(row)
        delivery = sent.delivery or {}
        # Every state, not the current one: `read` can be recorded after an answer.
        states = [delivery.get("current_state"), *(t.get("to") for t in delivery.get("state_transitions") or [])]
        return sent.decision in _SEND_DECISIONS and "replied_explicit" not in states and "dismissed" not in states
    except (AttributeError, KeyError, TypeError):
        return False


def _reply_lag_seconds(send_ts_str: str, reply_at_str: str) -> float | None:
    """Return the non-negative lag in seconds between a send ts and a reply
    transition's `at`, or None on any parse failure or a negative lag."""
    try:
        send_ts = datetime.fromisoformat(send_ts_str)
        reply_ts = datetime.fromisoformat(reply_at_str)
        if send_ts.tzinfo is None:
            send_ts = send_ts.replace(tzinfo=UTC)
        if reply_ts.tzinfo is None:
            reply_ts = reply_ts.replace(tzinfo=UTC)
        lag = (reply_ts - send_ts).total_seconds()
    except (ValueError, TypeError):
        return None
    return lag if lag >= 0 else None


def read_recent_audit(
    persona_dir: Path,
    *,
    window_hours: float,
    now: datetime | None = None,
) -> Iterator[AuditRow]:
    """Yield audit rows whose ts is within `window_hours` of `now` (defaults to datetime.now(UTC)), oldest first.

    Reads the active file and the yearly archives the window reaches into (#975), and holds only the rows inside it.
    An unreadable active file raises; an unreadable archive gives a warning, because it never heals.
    """
    path = persona_dir / "initiate_audit.jsonl"
    now = now or datetime.now(UTC)
    cutoff = now - timedelta(hours=window_hours)
    # A row is archived under the year as its ts is written; a day covers one written with another UTC offset.
    first_year = (cutoff - timedelta(days=1)).year
    archives = [a for a in year_archives(persona_dir, path.stem) if int(a.name.split(".")[1]) >= first_year]
    # A rotation cut short leaves a row in the archive and the active file; the last version read, the newest, counts.
    rows: dict[str, tuple[datetime, AuditRow]] = {}
    for log in (*archives, path):
        live = log == path
        records = iter_jsonl(log, recover=Recovery.RAISE, persona_dir=persona_dir) if live else archive_rows(log, persona_dir)
        for rec in records:
            try:
                row = AuditRow.from_dict(rec)
                row_ts = datetime.fromisoformat(row.ts)
                if row_ts >= cutoff:
                    rows[row.audit_id] = (row_ts, row)
            except (KeyError, TypeError, ValueError):  # a time without an offset cannot be compared
                continue
    # The active file can hold rows older than an archived one: those still waiting for an answer (#935).
    for _ts, row in sorted(rows.values(), key=lambda r: r[0]):
        yield row


def iter_initiate_audit_full(persona_dir: Path) -> Iterator[AuditRow]:
    """Yield every audit row across active + yearly archives.

    Mirrors brain.soul.audit.iter_audit_full. Walks
    initiate_audit.YYYY.jsonl.gz archives oldest year -> newest year, then
    the active file, whose first rows can be older than the last archived
    ones: those still waiting for an answer (#935). The active file streams via iter_jsonl;
    each yearly archive is read whole, one at a time (``log_rotation.read_year_archive``: a
    damaged archive is repaired first, #838 9.1).
    """
    for archive_path in year_archives(persona_dir, "initiate_audit"):
        for _text, raw in read_year_archive(archive_path, persona_dir).rows:
            try:
                yield AuditRow.from_dict(raw)
            except (KeyError, TypeError):
                continue
    active = persona_dir / "initiate_audit.jsonl"
    for raw in iter_jsonl(active, recover=Recovery.RAISE, persona_dir=persona_dir):
        try:
            yield AuditRow.from_dict(raw)
        except (KeyError, TypeError):
            continue


def append_d_call_row(persona_dir: Path, row: DCallRow) -> None:
    """Append one row to initiate_d_calls.jsonl (creates file lazily)."""
    append_jsonl(persona_dir / "initiate_d_calls.jsonl", row.to_dict(), on_error="log", nonfinite="null")


def read_recent_d_calls(
    persona_dir: Path,
    *,
    window_hours: float,
    now: datetime | None = None,
) -> Iterator[DCallRow]:
    """Yield D-call rows within `window_hours` of `now` (defaults to datetime.now(UTC))."""
    path = persona_dir / "initiate_d_calls.jsonl"
    now = now or datetime.now(UTC)
    cutoff = now - timedelta(hours=window_hours)
    for rec in iter_jsonl(path, recover=Recovery.RAISE, persona_dir=persona_dir):
        try:
            row = DCallRow.from_dict(rec)
        except KeyError:
            continue
        try:
            row_ts = datetime.fromisoformat(row.ts)
        except ValueError:
            continue
        if row_ts >= cutoff:
            yield row


# Decision values that mark D-promoted rows.
_D_PROMOTED_DECISIONS: frozenset[str] = frozenset(
    {
        "promoted_by_d",
        "promoted_by_d_malformed_fallback",
        "promoted_by_d_after_3_failures",
    }
)

# Decision values that mark D-filtered rows (used by Pass 2 in T11).
_D_FILTERED_DECISIONS: frozenset[str] = frozenset(
    {
        "filtered_pre_compose",
        "filtered_pre_compose_low_confidence",
        "filtered_d_budget",
    }
)

# Delivery states that count as "terminal" for promoted candidates.
_TERMINAL_STATES: frozenset[str] = frozenset(
    {
        "replied_explicit",
        "acknowledged_unclear",
        "unanswered",
        "dismissed",
    }
)


def run_calibration_closer_tick(
    persona_dir: Path,
    *,
    now: datetime | None = None,
) -> None:
    """Walk recent audit rows, write d_calibration.jsonl rows for D
    decisions that have reached terminal state.

    Pass 1: promoted-by-D rows where delivery.current_state is in
    _TERMINAL_STATES.

    Pass 2 (T11): filtered-by-D rows where 48h has elapsed since the
    decision timestamp.

    Idempotent: dedupes against existing calibration rows via candidate_id.
    """
    from brain.initiate.adaptive import (
        CalibrationRow,
        append_calibration_row,
        read_recent_calibration_rows,
    )

    now = now or datetime.now(UTC)

    # Build dedupe set from existing calibration rows.
    seen_ids = {r.candidate_id for r in read_recent_calibration_rows(persona_dir, limit=500)}

    # Pass 1 — promoted-by-D rows that have reached terminal.
    for audit_row in read_recent_audit(persona_dir, window_hours=24 * 90, now=now):
        if audit_row.decision not in _D_PROMOTED_DECISIONS:
            continue
        if audit_row.candidate_id in seen_ids:
            continue
        delivery = audit_row.delivery or {}
        current_state = delivery.get("current_state")
        if current_state not in _TERMINAL_STATES:
            continue
        # Closure timestamp: the state_transitions entry for current_state.
        ts_closed = now.isoformat()
        for transition in delivery.get("state_transitions", []):
            if transition.get("to") == current_state:
                ts_closed = transition.get("at", ts_closed)

        cal = CalibrationRow(
            ts_decision=audit_row.ts,
            ts_closed=ts_closed,
            candidate_id=audit_row.candidate_id,
            source=_extract_source_from_decision(audit_row),
            decision="promote",
            confidence=_extract_confidence(audit_row),
            model_tier=_extract_model_tier(audit_row),
            promoted_to_state=current_state,
            filtered_recurred=None,
            reason_short=audit_row.decision_reasoning[:80],
        )
        append_calibration_row(persona_dir, cal)
        seen_ids.add(audit_row.candidate_id)

    # Pass 2 — filtered-by-D rows that have aged past 48h.
    forty_eight_hours = timedelta(hours=48)
    # Window padded to 72h to catch some closer-was-down-yesterday cases.
    for audit_row in read_recent_audit(persona_dir, window_hours=72, now=now):
        if audit_row.decision not in _D_FILTERED_DECISIONS:
            continue
        if audit_row.candidate_id in seen_ids:
            continue
        try:
            decision_ts = datetime.fromisoformat(audit_row.ts)
        except ValueError:
            continue
        if (now - decision_ts) < forty_eight_hours:
            continue  # not yet terminal

        # Determine filtered_recurred: did the same (source, source_id)
        # re-emit as a candidate within 48h of the original decision?
        source_id_of_filter = audit_row.gate_check.get("source_id")
        filtered_recurred = False
        if source_id_of_filter:
            filtered_recurred = _source_id_recurred_within(
                persona_dir,
                source_id=source_id_of_filter,
                source=audit_row.gate_check.get("source", ""),
                start_ts=decision_ts,
                window=forty_eight_hours,
            )

        cal = CalibrationRow(
            ts_decision=audit_row.ts,
            ts_closed=(decision_ts + forty_eight_hours).isoformat(),
            candidate_id=audit_row.candidate_id,
            source=_extract_source_from_decision(audit_row),
            decision="filter",
            confidence=_extract_confidence(audit_row),
            model_tier=_extract_model_tier(audit_row),
            promoted_to_state=None,
            filtered_recurred=filtered_recurred,
            reason_short=audit_row.decision_reasoning[:80],
        )
        append_calibration_row(persona_dir, cal)
        seen_ids.add(audit_row.candidate_id)


def _source_id_recurred_within(
    persona_dir: Path,
    *,
    source_id: str,
    source: str,
    start_ts: datetime,
    window: timedelta,
) -> bool:
    """Check whether a candidate with (source, source_id) was emitted into
    the queue within `window` after `start_ts`."""
    from brain.initiate.emit import read_candidates

    end_ts = start_ts + window
    for c in read_candidates(persona_dir):
        if c.source != source or c.source_id != source_id:
            continue
        try:
            c_ts = datetime.fromisoformat(c.ts)
        except ValueError:
            continue
        if start_ts < c_ts <= end_ts:
            return True
    return False


def _extract_source_from_decision(audit_row: AuditRow) -> str:
    """Best-effort extract candidate source from gate_check; 'unknown' fallback.

    v0.0.10 audit rows don't currently carry source directly.
    """
    return audit_row.gate_check.get("source", "unknown")


def _extract_confidence(audit_row: AuditRow) -> str:
    """Best-effort extract D's confidence from gate_check; 'high' fallback."""
    return audit_row.gate_check.get("d_confidence", "high")


def _extract_model_tier(audit_row: AuditRow) -> str:
    """Best-effort extract D's model tier from gate_check; 'haiku' fallback."""
    return audit_row.gate_check.get("d_model_tier", "haiku")
