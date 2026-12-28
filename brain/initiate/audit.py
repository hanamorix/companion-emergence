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
import sys
import threading
from collections.abc import Callable, Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path

from brain.health.json_io import (
    Recovery,
    append_jsonl,
    iter_jsonl,
    iter_jsonl_raw,
    iter_jsonl_reversed,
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
from brain.utils.time import lenient_utc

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
    only_if: Callable[[AuditRow], bool] | None = None,
) -> bool:
    """Mutate one audit row's delivery block to record a state transition. True when it was recorded.

    With ``only_if``, the row as it is now, under the lock, must pass it (#941).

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
                    if only_if is not None and not only_if(row):
                        return False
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


def waiting_messages(persona_dir: Path, *, now: datetime) -> list[dict[str, str]]:
    """The messages she sent in the 24 hours before ``now`` that were neither answered nor closed, oldest first, with the
    fields of their `initiate_delivered` event, for an app that has just started (#936). Voice edits have their own list."""
    waiting = []
    # Backwards, so it stops at the first row that is too old: the app asks often.
    for raw in iter_jsonl_reversed(persona_dir / "initiate_audit.jsonl", persona_dir=persona_dir):
        at = lenient_utc(raw.get("ts"))
        if at is None:
            continue
        if at < now - timedelta(hours=24):
            break
        if raw.get("kind") != "voice_edit_proposal" and awaits_answer(raw):
            row = AuditRow.from_dict(raw)
            shown = {
                "audit_id": row.audit_id,
                "body": row.tone_rendered,
                "urgency": "notify" if row.decision == "send_notify" else "quiet",
                "state": (row.delivery or {}).get("current_state") or "delivered",
                "timestamp": row.ts,
            }
            if all(isinstance(value, str) for value in shown.values()):  # a damaged row is left out by itself
                waiting.append(shown)
    return waiting[::-1]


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
            recent = datetime.fromisoformat(row.ts) >= cutoff
        except (KeyError, TypeError, ValueError):  # a damaged row, or a time without a zone
            continue
        if recent:
            yield row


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
    """Write a d_calibration.jsonl row for each decision of the D gate whose outcome is known (#979).

    A promoted candidate closes when its message reaches one of _TERMINAL_STATES. A filtered one closes 48h after the
    decision, noting whether the same impulse (source and source_id) came up again in that time.

    The decisions come from initiate_d_calls.jsonl. Idempotent: a candidate that has a row gets another only when its message
    was closed without a clear answer and got one later (#999).
    """
    from brain.initiate.adaptive import (
        CalibrationRow,
        append_calibration_row,
        read_recent_calibration_rows,
    )
    from brain.initiate.emit import read_candidates

    now = now or datetime.now(UTC)
    two_days = timedelta(hours=48)

    # A candidate that stayed queued (chat began) is decided on again, so the last decision is the one that was followed.
    decided: dict[str, tuple[datetime, DCallRow, dict]] = {}
    came_up: dict[tuple, list[datetime]] = {}
    for call in read_recent_d_calls(persona_dir, window_hours=24 * 90, now=now):
        at = datetime.fromisoformat(call.ts)
        for d in call.decisions:
            if all(isinstance(d.get(key), str) for key in ("candidate_id", "source", "source_id")):
                came_up.setdefault((d["source"], d["source_id"]), []).append(at)
                if d.get("decision"):
                    decided[d["candidate_id"]] = (at, call, d)
    closed = {r.candidate_id: r.promoted_to_state for r in read_recent_calibration_rows(persona_dir, limit=sys.maxsize)}
    # The user can still answer a message closed as unclear or unanswered (#999).
    done = {cid for cid, state in closed.items() if state not in ("acknowledged_unclear", "unanswered")}
    decided = {cid: v for cid, v in decided.items() if cid not in done}
    if not decided:
        return

    for c in read_candidates(persona_dir):
        try:
            came_up.setdefault((c.source, c.source_id), []).append(datetime.fromisoformat(c.ts))
        except ValueError:
            continue
    deliveries = {
        r.candidate_id: r.delivery or {} for r in read_recent_audit(persona_dir, window_hours=24 * 90, now=now)
    }

    for candidate_id, (at, call, d) in decided.items():
        promoted = d.get("decision") == "promote"
        state = recurred = None
        if promoted:
            delivery = deliveries.get(candidate_id, {})
            # Not the current state alone: `read` can be recorded after an answer.
            steps = delivery.get("state_transitions") or []
            ends = [t for t in steps if isinstance(t, dict) and t.get("to") in _TERMINAL_STATES]
            state = ends[-1]["to"] if ends else delivery.get("current_state")
            if state not in _TERMINAL_STATES or state == closed.get(candidate_id):
                continue
            ts_closed = ends[-1].get("at", now.isoformat()) if ends else now.isoformat()
        else:
            if now - at < two_days:
                continue
            ts_closed = (at + two_days).isoformat()
            recurred = any(at < t <= at + two_days for t in came_up[(d.get("source"), d.get("source_id"))])
        append_calibration_row(
            persona_dir,
            CalibrationRow(
                ts_decision=call.ts,
                ts_closed=ts_closed,
                candidate_id=candidate_id,
                source=d.get("source", "unknown"),
                decision="promote" if promoted else "filter",
                confidence=d.get("confidence", "high"),
                model_tier=call.model_tier_used,
                promoted_to_state=state,
                filtered_recurred=recurred,
                reason_short=str(d.get("reason", ""))[:80],
            ),
        )
