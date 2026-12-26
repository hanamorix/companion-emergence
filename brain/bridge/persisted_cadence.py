"""Generic persisted wall-clock cadence for supervisor ticks.

The supervisor's monotonic timers (``time.monotonic()``) reset on every restart
and do not advance during system sleep, so any cadence whose interval exceeds a
typical session under-fires on a desktop app. This helper persists each
cadence's NEXT-due time as a wall-clock timestamp, so a due-in-the-past state
fires on a fresh process regardless of how long the interval is.

The caller advances the cadence after a run, failed or not. A job that was refused
the background slot did not run, so its cadence stays as it is (#849).

Simpler than ``brain/soul/cadence.py``: pure next-due pacing, no failure-backoff
or backlog-drain semantics (the cadences using this — voice reflection,
forgetting+narrative maintenance, finalize — have no per-item backlog; finalize
owns its own F-011 extraction backoff). See
``docs/guarded-change/persisted-cadence/1-spec.md`` (the full 2026-06-23 design was never committed, #797).
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

from brain.health.json_io import read_json, write_json
from brain.paths import cadence_state_path

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class CadenceState:
    next_at: datetime | None  # None => due now (never run / corrupt / reset)


def _state_path(persona_dir: Path, filename: str) -> Path:
    return cadence_state_path(persona_dir, filename)  # <persona>/cadence/ (#178)


def _parse_ts(raw: object) -> datetime | None:
    if not raw or not isinstance(raw, str):
        return None
    try:
        dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError:
        return None
    return dt if dt.tzinfo else dt.replace(tzinfo=UTC)


def load_cadence(persona_dir: Path, filename: str) -> CadenceState:
    """Load a persisted cadence. Missing/corrupt → due-now (fail toward running:
    a bad state file must never wedge a cadence into silence)."""
    data = read_json(_state_path(persona_dir, filename), default=dict, expect=dict, persona_dir=persona_dir)
    return CadenceState(next_at=_parse_ts(data.get("next_at")))


def load_or_init_cadence(
    persona_dir: Path, filename: str, *, now: datetime, interval_s: float
) -> tuple[CadenceState, bool]:
    """Load a GATED job's cadence (ram-spike-fix INC-9, S22/S34/S69).

    Unlike ``load_cadence`` (kept for the non-gated cadences, which still fail
    toward running), a missing OR corrupt file — unreadable, not JSON, not an
    object, or no parseable ``next_at`` — is written as "last ran now"
    (``next_at = now + interval_s``) and returned with ``created=True``: the
    job first runs one full interval later, so a fresh install or a damaged
    file never causes a burst of jobs. A present file with a past ``next_at``
    is returned as-is (an ordinary overdue job, S34).

    Returns ``(state, created)``.
    """
    # Accepted (#838 B72, P4): a read that fails schedules anew; not saving would stop the job for as long as the fault lasts.
    data = read_json(_state_path(persona_dir, filename), default=dict, expect=dict, persona_dir=persona_dir)
    next_at = _parse_ts(data.get("next_at"))
    if next_at is not None:
        return CadenceState(next_at=next_at), False
    state = advance(now=now, interval_s=interval_s)
    save_cadence(persona_dir, filename, state)
    return state, True


def save_cadence(persona_dir: Path, filename: str, state: CadenceState) -> None:
    """Atomically persist the cadence (temp file + rename).

    Best-effort + fail-soft: every call site is a supervisor ``finally``/
    end-of-block advance step, so a raised ``OSError`` (disk full, EACCES, a
    Windows AV/indexer holding the ``.tmp`` target during the atomic rename)
    would escape ``run_folded`` and kill the whole supervisor loop. A failed
    save only means the cadence re-fires sooner (load_cadence returns due-now
    on a missing/corrupt file), so swallowing the error is strictly safer than
    propagating it. Mirrors ``load_cadence``'s fail-toward-running posture.
    """
    payload = {"next_at": state.next_at.isoformat() if state.next_at is not None else None}
    write_json(
        _state_path(persona_dir, filename),
        payload,
        indent=None,
        fsync=False,
        on_error="log",
    )


def is_due(state: CadenceState, *, now: datetime, interval_s: float) -> bool:
    """True when the cadence should run now (never-run, or wall-clock due).

    Also when its last run lies an interval or more ahead: the clock was wrong then, and waiting for it could take a year
    (#994). Not for less, so setting the clock back a little doesn't run a job twice.
    """
    if state.next_at is None or now >= state.next_at:
        return True
    return state.next_at - now >= 2 * timedelta(seconds=interval_s)


def advance(*, now: datetime, interval_s: float) -> CadenceState:
    """Next-due = now + interval."""
    return CadenceState(next_at=now + timedelta(seconds=interval_s))
