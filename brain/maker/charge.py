"""brain.maker.charge — the creative-charge accumulator.

A single persisted scalar that accumulates from her inner events (emotion /
soul / dream) and decays when idle. The maker-tick reads it; at threshold it
discharges into one making and resets. Pull-computed (the tick integrates
recent activity) so it is recovery-robust — no scattered producer hooks.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

from brain.health.entries import Parts, Value
from brain.health.json_io import Recovery, read_json, write_json
from brain.utils.time import hours_since

_CHARGE_FILE = "maker_charge.json"


@dataclass
class MakerCharge:
    charge: float
    last_tick_ts: str | None
    last_fire_ts: str | None
    prior_soul_count: int
    # What built the charge (#721): each part decays with the total and resets with it, so they sum to the charge.
    # Optional with defaults, so an older brain still reads the file.
    emotion_part: float = 0.0
    soul_part: float = 0.0
    dream_part: float = 0.0
    extra: dict = field(default_factory=dict)  # saved names this app does not know, written back as read (#838 3.13)


def _charge_path(persona_dir: Path) -> Path:
    return persona_dir / _CHARGE_FILE


_PARTS = ("emotion_part", "soul_part", "dream_part")


def _check_charge(value: dict) -> None:
    """The charge, what built it and when it was last aged, which belong together: the charge is the sum of its parts."""
    if not math.isfinite(float(value["charge"])):
        raise ValueError("the charge is not finite")
    for key in _PARTS:  # absent in a file an older brain wrote (#721)
        part = float(value.get(key, 0.0))
        if not (math.isfinite(part) and part >= 0.0):
            raise ValueError(f"{key} is not a number of 0 or more")
    _check_stamp(value["last_tick_ts"])


def _check_stamp(value: object) -> None:
    if value is not None and not isinstance(value, str):
        raise TypeError("a time as text, or null")


# Three entries (#838 3.13, 3.16). Accepted edge (P4): in a file that does not parse, a charge an older brain wrote without the
# three parts reads as damaged and is taken from a backup, else starts again from 0.
_ENTRIES = Parts(
    {
        "charge": Value(
            _check_charge,
            keys=("charge", *_PARTS, "last_tick_ts"),
            default=lambda: {"charge": 0.0, "last_tick_ts": None},
        ),
        "last_fire_ts": Value(_check_stamp, written=(str, type(None)), default=lambda: None),
        "prior_soul_count": Value(int, written=(int,), default=int),
    }
)
_KNOWN = ("charge", *_PARTS, "last_tick_ts", "last_fire_ts", "prior_soul_count")


def load_charge(persona_dir: Path) -> MakerCharge:
    """Load persisted charge; cold default when missing. A damaged file is repaired entry by entry. One that cannot be read
    raises ``OSError``, so that nothing is saved over it (#838 B72)."""
    raw = read_json(
        _charge_path(persona_dir),
        default=lambda: {"charge": 0.0, "last_tick_ts": None, "last_fire_ts": None, "prior_soul_count": 0},
        recover=Recovery.CONTENT,
        entries=_ENTRIES,
        persona_dir=persona_dir,
    )
    return MakerCharge(
        charge=float(raw["charge"]),
        last_tick_ts=raw["last_tick_ts"],
        last_fire_ts=raw["last_fire_ts"],
        prior_soul_count=int(raw["prior_soul_count"]),
        emotion_part=float(raw.get("emotion_part", 0.0)),
        soul_part=float(raw.get("soul_part", 0.0)),
        dream_part=float(raw.get("dream_part", 0.0)),
        extra={k: v for k, v in raw.items() if k not in _KNOWN},
    )


def save_charge(persona_dir: Path, state: MakerCharge) -> None:
    data = asdict(state)
    write_json(_charge_path(persona_dir), {**data.pop("extra"), **data}, indent=None, fsync=False)


def _elapsed_hours(last_tick_ts: str | None, now: datetime) -> float:
    hours = hours_since(last_tick_ts, now)  # None for an empty or unusable stamp (#485)
    return 0.0 if hours is None else hours


def accumulate(
    persona_dir: Path,
    *,
    emotional_intensity: float,
    soul_delta: int,
    dream_count: int,
    now: datetime,
    w_emotion: float,
    w_soul: float,
    w_dream: float,
    decay_per_hour: float,
) -> MakerCharge:
    """Decay the prior charge by idle time, then add the weighted recent signals.
    Persists and returns the new state."""
    state = load_charge(persona_dir)
    elapsed = _elapsed_hours(state.last_tick_ts, now)
    factor = decay_per_hour ** elapsed
    decayed = state.charge * factor
    emotion_add = w_emotion * max(0.0, emotional_intensity)
    soul_add = w_soul * max(0, soul_delta)
    dream_add = w_dream * max(0, dream_count)
    state.charge = decayed + emotion_add + soul_add + dream_add
    state.emotion_part = state.emotion_part * factor + emotion_add
    state.soul_part = state.soul_part * factor + soul_add
    state.dream_part = state.dream_part * factor + dream_add
    state.last_tick_ts = now.isoformat()
    save_charge(persona_dir, state)
    return state
