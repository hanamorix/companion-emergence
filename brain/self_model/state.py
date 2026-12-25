"""Persisted SelfModelState — current_gap + bounded gap_history.

Spec §4, §9 (R-state + R-cadence Task 3).

Mirrors brain/felt_time/state.py load-or-recover pattern and uses
brain/health/json_io.py::write_json for atomic persistence.

State file: self_model_state.json in persona_dir.

§7 tripwire: when a new current_gap displaces an existing open/acknowledged
gap, the displaced gap MUST survive in gap_history AND a WARN log is emitted.
"""
from __future__ import annotations

import logging
import math
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

from brain.health.entries import Items, Parts, Value
from brain.health.json_io import JsonRead, Recovery, read_json_result, write_json
from brain.self_model.gap import UNSET, Gap
from brain.utils.file_lock import locked_within

logger = logging.getLogger(__name__)

STATE_FILENAME = "self_model_state.json"

# History is bounded — keeps the last N completed gaps.
_GAP_HISTORY_CAP = 20

# Statuses considered "unresolved" for the §7 tripwire warning.
_UNRESOLVED_STATUSES = frozenset({"open", "acknowledged"})


# ── Gap serialisation ─────────────────────────────────────────────────────────


def _gap_to_dict(gap: Gap) -> dict:
    out = {
        **gap.extra,
        "per_channel": gap.per_channel,
        "magnitude": gap.magnitude,
        "unnamed_pressure": gap.unnamed_pressure,
        "note": gap.note,
        "status": gap.status,
        "first_seen_ts": gap.first_seen_ts,
        "last_seen_ts": gap.last_seen_ts,
        "sustained_ticks": gap.sustained_ticks,
        "channel_cooldowns": gap.channel_cooldowns,
        "directions": gap.directions,
    }
    # A gap that never carried the field stays without the key, so it reads back as UNSET.
    if gap.reset_seen is not UNSET:
        out["reset_seen"] = gap.reset_seen
    return out


def _directions_from(value: object) -> dict[str, int]:
    """`{str: int}` from a saved value; an empty dict for a missing key or a malformed value."""
    if not isinstance(value, dict):
        return {}
    try:
        return {str(k): int(v) for k, v in value.items()}
    except (TypeError, ValueError):
        return {}


def _non_finite(value: object) -> bool:
    """True when a JSON value holds NaN or ±Infinity anywhere (json.loads accepts them; old saves could write them)."""
    if isinstance(value, float):
        return not math.isfinite(value)
    if isinstance(value, dict):
        return any(_non_finite(v) for v in value.values())
    if isinstance(value, list):
        return any(_non_finite(v) for v in value)
    return False


def _gap_from_dict(d: dict) -> Gap:
    # A NaN never equals itself, so a gap holding one never matches its own re-load (the tick's snapshot check,
    # #558) and cannot be saved (write_json refuses NaN): it is malformed.
    if _non_finite(d):
        raise ValueError("a non-finite number (NaN or Infinity)")
    return Gap(
        per_channel=d.get("per_channel") or {},
        magnitude=float(d.get("magnitude", 0.0)),
        unnamed_pressure=float(d.get("unnamed_pressure", 0.0)),
        note=d.get("note"),
        status=d.get("status", "open"),
        first_seen_ts=d.get("first_seen_ts"),
        last_seen_ts=d.get("last_seen_ts"),
        sustained_ticks=int(d.get("sustained_ticks", 0)),
        channel_cooldowns=d.get("channel_cooldowns") or {},
        directions=_directions_from(d.get("directions")),
        reset_seen=d["reset_seen"] if "reset_seen" in d else UNSET,
        extra={k: v for k, v in d.items() if k not in _GAP_KEYS},
    )


# ── The file's entries (#838 3.13, 3.16) ──────────────────────────────────────

# The fields every version has written since 2026-06-13, and the two added later: what `_gap_to_dict` writes.
_GAP_FIELDS = (
    "per_channel", "magnitude", "unnamed_pressure", "note", "status", "first_seen_ts", "last_seen_ts", "sustained_ticks",
    "channel_cooldowns",
)
_GAP_KEYS = frozenset({*_GAP_FIELDS, "directions", "reset_seen"})


def _check_gap(d: dict) -> None:
    """A whole gap: the nine fields, its numbers numbers, and one `_gap_from_dict` accepts."""
    for name in _GAP_FIELDS:
        d[name]  # noqa: B018 -- a missing field is a KeyError
    per_channel = d["per_channel"]
    if not isinstance(per_channel, dict):
        raise TypeError("per_channel is an object")
    for value in (*per_channel.values(), d["magnitude"], d["unnamed_pressure"], d["sustained_ticks"]):
        if type(value) not in (int, float):
            raise TypeError(f"not a number: {value!r}")
    _gap_from_dict(d)


def _check_current(value: object) -> None:
    if value is not None:
        _check_gap(value)  # type: ignore[arg-type]


def _check_cleared(value: object) -> None:
    if not isinstance(value, bool):
        raise TypeError("a flag")


def _fresh_document() -> dict:
    return {"current_gap": None, "gap_history": []}


# A gap's name is when it was first seen. The current gap and the history share names: a gap moves from one to the other, a good
# current gap is never overwritten, and a put-back one whose place is taken goes into the history (3.15).
_ENTRIES = Parts(
    {
        "current_gap": Value(
            _check_current,
            written=(dict, type(None)),
            default=lambda: None,
            name=lambda gap: gap["first_seen_ts"],
            kind="gap",
            spill="gap_history",
        ),
        "gap_history": Items(_check_gap, name=lambda gap: gap["first_seen_ts"], kind="gap"),
        "windowed_peak_cleared": Value(_check_cleared, written=(bool,), sometimes=True),
    }
)


def _read(persona_dir: Path) -> JsonRead:
    """The one read of the state file. One that cannot be read raises ``OSError``, so no writer saves over it (#838 B72)."""
    return read_json_result(
        _state_path(persona_dir),
        default=_fresh_document,
        recover=Recovery.CONTENT,
        entries=_ENTRIES,
        persona_dir=persona_dir,
    )


# ── State dataclass ───────────────────────────────────────────────────────────


@dataclass
class SelfModelState:
    """Persisted self-model state.

    current_gap: the Gap being reflected on right now (None if no active gap).
    gap_history: completed gaps (resolved / dismissed / displaced), newest last.
                 Capped at _GAP_HISTORY_CAP entries (oldest dropped first).
    """

    current_gap: Gap | None = None
    gap_history: list[Gap] = field(default_factory=list)


# ── Persistence ───────────────────────────────────────────────────────────────


def _state_path(persona_dir: Path) -> Path:
    return persona_dir / STATE_FILENAME


def load_or_recover(persona_dir: Path) -> tuple[SelfModelState, bool]:
    """Load persisted state.

    Returns (state, recovered):
    - Missing file  → (fresh state, False)   — normal first-run
    - Valid file    → (loaded state, False)
    - Damaged file  → (the state the repair left, True): a bad gap is taken from
      a backup, and left out only when none has it (#838 3.13).
    - A file that cannot be read → raises ``OSError``
    """
    res = _read(persona_dir)
    if res.outcome == "missing":
        return SelfModelState(), False
    raw_gap = res.data.get("current_gap")
    state = SelfModelState(
        current_gap=None if raw_gap is None else _gap_from_dict(raw_gap),
        gap_history=[_gap_from_dict(item) for item in res.data.get("gap_history", [])],
    )
    return state, res.outcome != "ok"


@contextmanager
def locked(persona_dir: Path) -> Iterator[None]:
    """Hold the state file's cross-process lock for a whole load → change → save (#558).

    Every writer takes it around its read-modify-write: the reconcile tool, the supervisor tick (around a re-load
    that checks its snapshot still holds, and its save) and the one-time repair. Readers that only render it (the
    chat prompt, tool recruitment) do not: ``save`` replaces the file atomically. Not re-entrant: never load-and-save
    under it through a helper that takes it again.

    The wait is bounded by ``dev_constants.SELF_MODEL_LOCK_WAIT_S``: a holder stalled inside its save (a hung disk)
    must not hang a chat turn's reconcile. When another holder keeps the lock for the whole wait this raises
    :class:`brain.utils.file_lock.LockTimeoutError` and the body never runs; each caller handles that.
    """
    from brain import dev_constants

    with locked_within(_state_path(persona_dir), dev_constants.SELF_MODEL_LOCK_WAIT_S):
        yield


# The one-time windowed-peak repair's own record of having cleared the gap (#752): a top-level key in this file, set
# by the same save that clears it, so the clear and its record can't come apart. It isn't part of SelfModelState, so no
# writer has to carry it: `save` keeps it once it is on disk, as it keeps any name it does not know. Additive: an older
# brain ignores it.
_CLEARED_KEY = "windowed_peak_cleared"


def windowed_peak_cleared(persona_dir: Path) -> bool:
    """True when the state file records that the windowed-peak repair cleared its gap (#752).

    A missing or unreadable file, or any value other than ``true``, is False.
    """
    try:
        return _read(persona_dir).data.get(_CLEARED_KEY) is True
    except OSError:  # json-io: ok -- 2.3: the read reported it
        return False


def save(persona_dir: Path, state: SelfModelState, *, windowed_peak_cleared: bool = False) -> None:
    """Atomically persist state via write_json.

    ``windowed_peak_cleared`` is passed only by the one-time repair (#752). The key is written when it is True or the
    file on disk already holds it, and never written False, so a writer that builds its state from scratch keeps it. Names
    on disk that the app does not know are written back.
    """
    payload: dict = {
        **{k: v for k, v in _read(persona_dir).data.items() if k not in _fresh_document()},
        "current_gap": _gap_to_dict(state.current_gap) if state.current_gap is not None else None,
        "gap_history": [_gap_to_dict(g) for g in state.gap_history],
    }
    if windowed_peak_cleared:
        payload[_CLEARED_KEY] = True
    write_json(_state_path(persona_dir), payload, backups=3, persona_dir=persona_dir)


# ── Gap transition helper ─────────────────────────────────────────────────────


def push_gap(state: SelfModelState, new_gap: Gap) -> SelfModelState:
    """Set new_gap as current_gap, displacing any existing one into gap_history.

    §7 tripwire: if the displaced gap is open/acknowledged (unresolved), a WARN
    log is emitted.  The displaced gap MUST survive in history regardless.

    gap_history is capped at _GAP_HISTORY_CAP (oldest dropped when full).
    """
    new_history = list(state.gap_history)

    if state.current_gap is not None:
        displaced = state.current_gap
        if displaced.status in _UNRESOLVED_STATUSES:
            logger.warning(
                "self_model: displacing unresolved gap (status=%r, magnitude=%.3f) "
                "into history — this gap was never resolved or dismissed.",
                displaced.status,
                displaced.magnitude,
            )
        # Always preserve the displaced gap in history.
        new_history.append(displaced)

    # Enforce the history cap.
    if len(new_history) > _GAP_HISTORY_CAP:
        new_history = new_history[-_GAP_HISTORY_CAP:]

    return SelfModelState(current_gap=new_gap, gap_history=new_history)
