"""FeltTimeState — persisted snapshot of felt-time across bridge restarts.

Spec §2 `state.py` + §3 recovery model.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

from brain import dev_constants
from brain.health.attempt_heal import save_with_backup
from brain.health.json_io import read_json_walk
from brain.health.jsonl_reader import iter_jsonl_skipping_corrupt
from brain.state_compat import from_known_fields

ANCHOR_TYPES = ("dream", "growth", "soul", "arc")


@dataclass(frozen=True)
class Anchor:
    """A single felt-time anchor — a sparse semantic event marking time."""

    type: str
    ts: str  # ISO 8601 UTC
    label: str
    source_ref: str  # e.g. "dreams.log.jsonl:42" or "growth.log.jsonl:128"
    event_type: str = ""  # populated for arc anchors: "arc_opened" | "arc_closed"


@dataclass
class PressureCounters:
    heartbeats: int = 0
    chat_turns: int = 0
    reflex_firings: int = 0
    wall_clock_s: float = 0.0


@dataclass
class HorizonBucket:
    """Pressure counters for a wall-clock horizon window (week or month).

    counters: running totals for the current (incomplete) period.
    prev_counters: snapshot of the last fully-completed period.
    period_start_ts: ISO 8601 UTC when the current period began.
    """

    counters: PressureCounters = field(default_factory=PressureCounters)
    prev_counters: PressureCounters = field(default_factory=PressureCounters)
    period_start_ts: str | None = None


@dataclass
class FeltTimeState:
    lived_age_hours: float = 0.0
    anchors: dict[str, Anchor] = field(default_factory=dict)  # type -> most recent
    pressure: PressureCounters = field(default_factory=PressureCounters)
    last_tick_ts: str | None = None  # ISO 8601 UTC of last tick()
    first_tick_ts: str | None = None  # ISO 8601 UTC of the FIRST tick (felt-time start anchor). None => not yet seeded.
    weather_baselines: dict[str, dict] = field(default_factory=dict)  # per-channel rolling baseline
    replayed: bool = False  # True iff state was rebuilt from JSONLs, not loaded from state file.
    horizon_pressure: dict[str, HorizonBucket] = field(default_factory=dict)
    arc_anchors: list[Anchor] = field(default_factory=list)
    # Body energy, a level carried from one heartbeat to the next (#650, spec 1.1, 1.3). A file written before these existed
    # loads the defaults. `energy_long_avg` is not read while `energy_long_weight` is 0 (no long average yet).
    energy_level: float = field(default_factory=lambda: dev_constants.BODY_ENERGY_BASELINE)
    energy_long_avg: float = 0.0
    energy_long_weight: float = 0.0
    # The recent averages of the lift-list and drain-list feelings as the previous heartbeat saw them (spec 1.10). None means
    # the field is absent from the file ("missing": the next heartbeat's feeling effect is 0 and it then writes the values).
    energy_feelings: dict[str, float] | None = None

    @classmethod
    def cold_start(cls) -> FeltTimeState:
        return cls()


STATE_FILENAME = "felt_time_state.json"


def persist(state: FeltTimeState, persona_dir: Path) -> None:
    """Atomic save via .bak rotation (save_with_backup) — same pattern as persona_config + user_preferences."""
    persona_dir.mkdir(parents=True, exist_ok=True)
    target = persona_dir / STATE_FILENAME
    payload = {
        "lived_age_hours": state.lived_age_hours,
        "anchors": {k: asdict(v) for k, v in state.anchors.items()},
        "pressure": asdict(state.pressure),
        "last_tick_ts": state.last_tick_ts,
        "first_tick_ts": state.first_tick_ts,
        "weather_baselines": state.weather_baselines,
        "replayed": state.replayed,
        "horizon_pressure": {
            k: {
                "counters": asdict(v.counters),
                "prev_counters": asdict(v.prev_counters),
                "period_start_ts": v.period_start_ts,
            }
            for k, v in state.horizon_pressure.items()
        },
        "arc_anchors": [asdict(a) for a in state.arc_anchors],
        "energy_level": state.energy_level,
        "energy_long_avg": state.energy_long_avg,
        "energy_long_weight": state.energy_long_weight,
    }
    if state.energy_feelings is not None:  # absent from the file means "missing" (spec 1.10)
        payload["energy_feelings"] = state.energy_feelings
    save_with_backup(target, payload)


def _finite_number(value: object) -> float | None:
    """The value as a float when it is a real finite number (not a bool, a string, null, NaN, infinity or an int too big for a float), else None."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        number = float(value)
    except OverflowError:  # a JSON int like 10**400: the field takes its default, the rest of the file is kept
        return None
    return number if math.isfinite(number) else None


def _energy_weight_of(value: object) -> float:
    """The saved long-average weight: a positive finite number as it is, else 0 (no long average yet).

    A weight below 0 is not a weight: left as it is it could sum to 0 on a fold and divide by it.
    """
    number = _finite_number(value)
    return number if number is not None and number > 0.0 else 0.0


def _energy_feelings_of(raw: object) -> dict[str, float] | None:
    """The saved feeling averages when the whole map is sound (string names, finite numbers), else None (absent)."""
    if not isinstance(raw, dict):
        return None
    out: dict[str, float] = {}
    for name, value in raw.items():
        number = _finite_number(value)
        if not isinstance(name, str) or number is None:
            return None  # a partial map would make the feeling effect from only some of the feelings
        out[name] = number
    return out


def _energy_level_of(data: dict) -> float:
    """The saved level in the file's data: the number as it is (no hold, no rounding), the baseline when absent or unsound."""
    level = _finite_number(data.get("energy_level"))
    return dev_constants.BODY_ENERGY_BASELINE if level is None else level


def read_energy_level(persona_dir: Path) -> float:
    """The saved energy level, unrounded, read from `felt_time_state.json` (spec 1.6).

    Readers use this, not `load_or_recover` (which scans four log files on a miss). It reads through the same backup walk
    with the same validator as `load_or_recover` (main, then `.bak1`..`.bak3`), so on a corrupt main file the level and the
    lived age come from the same copy. Energy values are not part of that validator: a bad energy value never makes a copy
    corrupt, it only gives the baseline. Keeps no copy of the file and writes nothing. No valid copy at all, or a field that
    is absent or not a finite number, gives the baseline.
    """
    walk = read_json_walk(persona_dir / STATE_FILENAME, expect=dict, validate=_validate_state_data)
    if walk.source is None:
        return dev_constants.BODY_ENERGY_BASELINE
    return _energy_level_of(walk.data)


LOG_SOURCES = ("dreams.log.jsonl", "growth.log.jsonl", "soul.log.jsonl")


def _newest_log_ts(persona_dir: Path) -> str | None:
    """Return the newest 'ts' field across the source JSONLs, or None."""
    newest: str | None = None
    for name in LOG_SOURCES:
        p = persona_dir / name
        if not p.exists():
            continue
        for row in iter_jsonl_skipping_corrupt(p):
            ts = row.get("ts")
            if ts and (newest is None or ts > newest):
                newest = ts
    return newest


def _is_real(x: object) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _check_counters(pc: PressureCounters) -> None:
    for name in ("heartbeats", "chat_turns", "reflex_firings", "wall_clock_s"):
        if not _is_real(getattr(pc, name)):
            raise TypeError(f"pressure counter {name} is not a finite number")


def _check_anchor(a: Anchor) -> None:
    for name in ("type", "ts", "label", "source_ref", "event_type"):
        if not isinstance(getattr(a, name), str):
            raise TypeError(f"anchor field {name} is not a string")


def _check_iso(value: object, key: str) -> None:
    """None or an ISO-8601 string that datetime.fromisoformat accepts (tick() parses it)."""
    from datetime import datetime

    if value is None:
        return
    if not isinstance(value, str):
        raise TypeError(f"{key} is not a string")
    datetime.fromisoformat(value)


def _validate_state(state: FeltTimeState) -> None:
    """Raise TypeError/ValueError if any leaf of a deserialised state has the wrong type
    or an impossible value (a wrong-typed field counts as corrupt). Pure."""
    if not _is_real(state.lived_age_hours) or state.lived_age_hours < 0:
        raise TypeError("lived_age_hours is not a finite non-negative number")
    _check_iso(state.last_tick_ts, "last_tick_ts")
    _check_iso(state.first_tick_ts, "first_tick_ts")
    _check_counters(state.pressure)
    for a in (*state.anchors.values(), *state.arc_anchors):
        _check_anchor(a)
    for bucket in state.horizon_pressure.values():
        _check_counters(bucket.counters)
        _check_counters(bucket.prev_counters)
        if bucket.period_start_ts is not None and not isinstance(bucket.period_start_ts, str):
            raise TypeError("period_start_ts is not a string")


def _object(value: object, key: str) -> dict:
    """`value` as a JSON object, or TypeError naming `key` (a wrong shape counts as corrupt)."""
    if not isinstance(value, dict):
        raise TypeError(f"{key} is not an object")
    return value


def _state_from_data(data: object) -> FeltTimeState:
    """Build a FeltTimeState from parsed JSON. Raises ValueError or TypeError when the
    data is not a well-typed state (a wrong-typed field counts as corrupt); every shape
    is checked here, so any other exception is a bug in this code and propagates.
    Pure: touches no files."""
    data = _object(data, "felt-time state")
    weather_baselines = _object(data.get("weather_baselines") or {}, "weather_baselines")

    raw_hp = _object(data.get("horizon_pressure") or {}, "horizon_pressure")
    for k, v in raw_hp.items():
        _object(v, f"horizon_pressure[{k!r}]")
    horizon_pressure = {
        k: HorizonBucket(
            counters=from_known_fields(PressureCounters, v.get("counters") or {}),
            prev_counters=from_known_fields(PressureCounters, v.get("prev_counters") or {}),
            period_start_ts=v.get("period_start_ts"),
        )
        for k, v in raw_hp.items()
    }

    raw_arcs = data.get("arc_anchors") or []
    if not isinstance(raw_arcs, list):
        raise TypeError("arc_anchors is not a list")
    arc_anchors = [from_known_fields(Anchor, a) for a in raw_arcs]

    raw_anchors = _object(data.get("anchors") or {}, "anchors")
    anchors = {k: from_known_fields(Anchor, v) for k, v in raw_anchors.items()}

    # Seed arc_anchors from anchors["arc"] when upgrading from old state format.
    if not arc_anchors and "arc" in anchors:
        arc_anchors = [anchors["arc"]]

    state = FeltTimeState(
        lived_age_hours=data.get("lived_age_hours", 0.0),
        anchors=anchors,
        pressure=from_known_fields(PressureCounters, data.get("pressure") or {}),
        last_tick_ts=data.get("last_tick_ts"),
        first_tick_ts=data.get("first_tick_ts"),
        weather_baselines=weather_baselines,
        replayed=bool(data.get("replayed", False)),
        horizon_pressure=horizon_pressure,
        arc_anchors=arc_anchors,
        # The four energy fields are read leniently and are NOT part of the shape checks below: a bad energy value
        # defaults only that field and never sends the file to an older backup.
        energy_level=_energy_level_of(data),
        energy_long_avg=_finite_number(data.get("energy_long_avg")) or 0.0,
        energy_long_weight=_energy_weight_of(data.get("energy_long_weight")),
        energy_feelings=_energy_feelings_of(data.get("energy_feelings")),
    )
    _validate_state(state)
    state.lived_age_hours = float(state.lived_age_hours)
    return state


def _validate_state_data(data: object) -> None:
    """`read_json_walk`'s validator: raise ValueError/TypeError unless `data` builds a well-typed state.

    The walk counts only those two as "this copy is bad" and lets anything else propagate as a validator
    bug. `_state_from_data` checks every shape itself, so only the two errors a wrong value can still
    raise there (an int too large for a float, nesting too deep) are converted here. An AttributeError
    or KeyError is a bug in the builder and must propagate: converting it would reject main and every
    backup alike and replay from lived age 0.0 (#384).
    """
    try:
        _state_from_data(data)
    except (OverflowError, RecursionError) as exc:
        raise TypeError(f"felt-time state has the wrong shape: {exc!r}") from exc


def load_or_recover(persona_dir: Path) -> tuple[FeltTimeState, bool]:
    """Returns (state, recovered). recovered is False only for a clean load of the
    live state file. Read-only: nothing here writes (only FeltTime.tick persists).

    - State file parses and is well-typed: loaded as-is. Newer anchor-log rows are
      NOT a reason to discard it; the next FeltTime.tick folds them in (#384).
    - State file missing or corrupt (unparseable or a wrong-typed field): walk .bak1,
      .bak2, .bak3 without touching them; the first good one is used as saved.
    - No good state file or backup, anchor logs exist: replayed from the logs (lived
      age 0.0, the recovery honesty contract).
    - Nothing to recover from (a brand-new persona): cold start.
    """
    # The walk treats a missing main file like a corrupt one. A missing main file is not "no
    # state": save_with_backup renames live -> .bak1 just before the new file lands, so a
    # reader in that window must still find the backups. It reads bytes as UTF-8 (BOM
    # allowed), writes nothing, and logs each copy it skips.
    walk = read_json_walk(persona_dir / STATE_FILENAME, expect=dict, validate=_validate_state_data)
    if walk.source is not None:
        return _state_from_data(walk.data), walk.source != "main"

    if _newest_log_ts(persona_dir) is not None:
        from brain.felt_time import _replay_from_logs  # local import avoids cycle

        return _replay_from_logs(persona_dir), True
    return FeltTimeState.cold_start(), True
