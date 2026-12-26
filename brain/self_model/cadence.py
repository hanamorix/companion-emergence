"""Persisted, self-pacing wall-clock cadence for self-model reflection.

Mirrors brain/soul/cadence.py exactly in shape and intent.

The supervisor's other cadences use process-relative time.monotonic(), which
resets on every restart and does not advance during system sleep. This module
persists the NEXT-DUE time as a wall-clock datetime so the cadence survives
restarts and sleep, and self-paces by outcome:

  - clean (drained, no failures)    → normal 6-hour interval (R-cadence)
  - backlog (candidates pending)    → 30-min catch-up to drain fast
  - model-call failures (e.g. 429)  → escalating backoff (30m → 1h → 2h …)
                                       capped at normal_interval; resets on
                                       first clean pass

State file: self_model_cadence_state.json in persona_dir.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

from brain import dev_constants
from brain.health.json_io import read_json, write_json

_STATE_FILENAME = "self_model_cadence_state.json"

# Normal interval between reflection ticks (R-cadence).
_BASE_INTERVAL_HOURS = 6.0
_BASE_INTERVAL_S = _BASE_INTERVAL_HOURS * 3600.0

# Backlog remaining: re-run in 30 min to drain fast.
_CATCHUP_INTERVAL_S = 30 * 60.0

# Backoff base: 30 min, then doubles (1h, 2h, …) capped at normal interval.
_BACKOFF_BASE_S = 30 * 60.0

# Throttle-deferral retry: matches the supervisor's default tick, 60 s (the
# embedding_backfill.tick_interval_seconds setting, read by run_folded in
# brain/bridge/supervisor.py) - any value at or below that granularity is
# equivalent, since the next real retry opportunity is gated by the
# supervisor's own loop cadence regardless of a finer-grained number here (a
# tick set below 60 s only makes this retry coarser than the loop, never wrong).
_DEFERRED_RETRY_INTERVAL_S = 60.0


@dataclass(frozen=True)
class SelfModelCadenceState:
    """Persisted cadence state for self-model reflection.

    next_reflection_at: wall-clock due time (None → due now / never run).
    consecutive_failures: count of consecutive model-call failures.
    """

    next_reflection_at: datetime | None  # None => due now
    consecutive_failures: int


def _state_path(persona_dir: Path) -> Path:
    from brain.paths import cadence_state_path

    return cadence_state_path(persona_dir, _STATE_FILENAME)  # <persona>/cadence/ (#178)


def _parse_ts(raw: object) -> datetime | None:
    if not raw or not isinstance(raw, str):
        return None
    try:
        dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError:
        return None
    return dt if dt.tzinfo else dt.replace(tzinfo=UTC)


def load(persona_dir: Path) -> SelfModelCadenceState:
    """Load persisted cadence. Missing/corrupt → due-now, zero failures.

    Fail-safe toward running, not toward silence.
    """
    # Left as it is (#838 B72): a read that fails makes the reflection due now, or schedules it anew (``load_or_init``).
    data = read_json(_state_path(persona_dir), default=dict, expect=dict, persona_dir=persona_dir)
    cf = data.get("consecutive_failures", 0)
    if not isinstance(cf, int) or cf < 0:
        cf = 0
    return SelfModelCadenceState(
        next_reflection_at=_parse_ts(data.get("next_reflection_at")),
        consecutive_failures=cf,
    )


def load_or_init(
    persona_dir: Path, *, now: datetime
) -> tuple[SelfModelCadenceState, bool]:
    """Load the cadence as a GATED job does (ram-spike-fix INC-9, S22/S69).

    Self-model articulation is a gated job of the central cadence function
    that keeps its own cadence (S29), so its loader gets the same
    missing/corrupt rule as the central function's interval jobs: a missing
    or corrupt file (unreadable, not JSON, not an object, or no parseable
    ``next_reflection_at``) is written as "last ran now" (normal interval
    from ``now``, zero failures) and returned with ``created=True`` — the
    reflection first runs one full interval later. ``load`` (fail toward
    running) is kept for callers outside the central function.

    Returns ``(state, created)``.
    """
    data = read_json(_state_path(persona_dir), default=dict, expect=dict, persona_dir=persona_dir)
    next_at = _parse_ts(data.get("next_reflection_at"))
    if next_at is not None:
        cf = data.get("consecutive_failures", 0)
        if not isinstance(cf, int) or cf < 0:
            cf = 0
        return SelfModelCadenceState(next_reflection_at=next_at, consecutive_failures=cf), False
    state = SelfModelCadenceState(
        next_reflection_at=now + timedelta(seconds=_BASE_INTERVAL_S), consecutive_failures=0
    )
    save(persona_dir, state)
    return state, True


def save(persona_dir: Path, state: SelfModelCadenceState) -> None:
    """Atomically persist the cadence (temp file + rename), with the shared backup chain (#838 7.7)."""
    payload = {
        "next_reflection_at": (
            state.next_reflection_at.isoformat()
            if state.next_reflection_at is not None
            else None
        ),
        "consecutive_failures": state.consecutive_failures,
    }
    write_json(
        _state_path(persona_dir),
        payload,
        indent=None,
        fsync=False,
        backups=dev_constants.BACKUP_COPIES,
        persona_dir=persona_dir,
    )


def is_due(state: SelfModelCadenceState, *, now: datetime) -> bool:
    """True when the self-model reflection should run now, also when a clock that was far ahead ran it last
    (as in ``brain/bridge/persisted_cadence.py``, #994)."""
    if state.next_reflection_at is None or now >= state.next_reflection_at:
        return True
    return state.next_reflection_at - now >= 2 * timedelta(seconds=_BASE_INTERVAL_S)


def compute_next_state(
    state: SelfModelCadenceState,
    *,
    outcome: str,
    now: datetime,
    normal_interval_s: float = _BASE_INTERVAL_S,
) -> SelfModelCadenceState:
    """Advance cadence state based on tick outcome.

    outcome values:
      "clean"    → normal interval, reset consecutive_failures.
      "backlog"  → short catch-up interval, reset consecutive_failures.
      "deferred" → throttle denied the slot (not a provider failure) - short
                   retry interval, consecutive_failures left UNCHANGED (no
                   backoff, no reset - mirrors brain/maker/__init__.py's own
                   "no cooldown, no error" framing for the identical
                   ThrottleDeferred situation).
      "failure"  → escalating backoff, increment consecutive_failures.

    Any unrecognised outcome is treated as "clean". "deferred" is checked
    before "failure" so a future outcome-string typo can't silently fall
    through to the "clean"/unknown default and use the full normal interval
    instead of retrying promptly.
    """
    if outcome == "deferred":
        return SelfModelCadenceState(
            next_reflection_at=now + timedelta(seconds=_DEFERRED_RETRY_INTERVAL_S),
            consecutive_failures=state.consecutive_failures,
        )
    if outcome == "failure":
        cf = state.consecutive_failures + 1
        backoff = _BACKOFF_BASE_S * (2 ** (cf - 1))
        interval = min(normal_interval_s, backoff)
        return SelfModelCadenceState(
            next_reflection_at=now + timedelta(seconds=interval),
            consecutive_failures=cf,
        )
    if outcome == "backlog":
        interval = min(_CATCHUP_INTERVAL_S, normal_interval_s)
        return SelfModelCadenceState(
            next_reflection_at=now + timedelta(seconds=interval),
            consecutive_failures=0,
        )
    # "clean" or unknown
    return SelfModelCadenceState(
        next_reflection_at=now + timedelta(seconds=normal_interval_s),
        consecutive_failures=0,
    )
