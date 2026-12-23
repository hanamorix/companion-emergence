"""FeltTimeState — persisted snapshot of felt-time across bridge restarts.

Spec §2 `state.py` + §3 recovery model.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime
from functools import partial
from pathlib import Path
from typing import Any

from brain import dev_constants
from brain.health import entries as entry_repair
from brain.health.entries import Items, Members, Parts, Value, writable
from brain.health.json_io import (
    DryRunReads,
    JsonFileError,
    JsonRead,
    Recovery,
    dry_kwargs,
    read_copies,
    read_json_result,
    write_json,
)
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
    # Fields of a saved anchor this version does not know (a newer version's): saved back as they were.
    extra: dict = field(default_factory=dict, hash=False)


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
    # Top-level names of the file this version does not know: saved back as they were.
    extra: dict = field(default_factory=dict)

    @classmethod
    def cold_start(cls) -> FeltTimeState:
        return cls()


STATE_FILENAME = "felt_time_state.json"

_ANCHOR_FIELDS = ("type", "ts", "label", "source_ref", "event_type")
_COUNTER_FIELDS = ("heartbeats", "chat_turns", "reflex_firings", "wall_clock_s")
# What moves on together at a tick: one entry of the file, taken whole from one copy (#838 10.2), because the next tick counts
# on from that copy's `last_tick_ts`.
_CLOCK_KEYS = (
    "lived_age_hours",
    "last_tick_ts",
    "first_tick_ts",
    "pressure",
    "horizon_pressure",
    "replayed",
    "energy_level",
    "energy_long_avg",
    "energy_long_weight",
    "energy_feelings",
)
_CLOCK_REQUIRED = ("lived_age_hours", "last_tick_ts", "pressure")  # written by every version of the app
_STATE_KEYS = (*_CLOCK_KEYS, "anchors", "arc_anchors", "weather_baselines")


def _anchor_payload(anchor: Anchor) -> dict:
    return {**{name: getattr(anchor, name) for name in _ANCHOR_FIELDS}, **anchor.extra}


def persist(state: FeltTimeState, persona_dir: Path) -> None:
    """Atomic save with the three-copy backup chain (`write_json`)."""
    persona_dir.mkdir(parents=True, exist_ok=True)
    target = persona_dir / STATE_FILENAME
    payload = {
        "lived_age_hours": state.lived_age_hours,
        "anchors": {k: _anchor_payload(v) for k, v in state.anchors.items()},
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
        "arc_anchors": [_anchor_payload(a) for a in state.arc_anchors],
        "energy_level": state.energy_level,
        "energy_long_avg": state.energy_long_avg,
        "energy_long_weight": state.energy_long_weight,
    }
    if state.energy_feelings is not None:  # absent from the file means "missing" (spec 1.10)
        payload["energy_feelings"] = state.energy_feelings
    payload.update(state.extra)
    write_json(target, payload, backups=dev_constants.BACKUP_COPIES, persona_dir=persona_dir)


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


def _logs_hold_an_anchor(persona_dir: Path) -> bool:
    """Whether the anchor logs hold any counting row (#676 D15): the rebuild trigger reads the
    one source map (`anchors._SOURCES`, each source under its own counting rules and with
    parsed times), so a growth log of prunings alone cold-starts and an arcs-only persona
    rebuilds. Pure: reads the logs only, never memories.db."""
    from brain.felt_time.anchors import extract_all  # local import avoids cycle

    return bool(extract_all(persona_dir))


def _check_lived_age(value: object) -> None:
    number = _finite_number(value)
    if number is None or number < 0:
        raise TypeError("lived_age_hours is not a finite non-negative number")


def _check_counters(pc: PressureCounters) -> None:
    for name in _COUNTER_FIELDS:
        if _finite_number(getattr(pc, name)) is None:
            raise TypeError(f"pressure counter {name} is not a finite number")


def _check_anchor(a: Anchor) -> None:
    for name in _ANCHOR_FIELDS:
        if not isinstance(getattr(a, name), str):
            raise TypeError(f"anchor field {name} is not a string")


def _check_iso(value: object, key: str) -> None:
    """None or an ISO-8601 string that datetime.fromisoformat accepts (tick() parses it)."""
    if value is None:
        return
    if not isinstance(value, str):
        raise TypeError(f"{key} is not a string")
    datetime.fromisoformat(value)


def _check_period_start(value: object) -> None:
    if value is not None and not isinstance(value, str):
        raise TypeError("period_start_ts is not a string")


def _validate_state(state: FeltTimeState) -> None:
    """Raise TypeError/ValueError if any leaf of a deserialised state has the wrong type
    or an impossible value (a wrong-typed field counts as corrupt). Pure."""
    _check_lived_age(state.lived_age_hours)
    _check_iso(state.last_tick_ts, "last_tick_ts")
    _check_iso(state.first_tick_ts, "first_tick_ts")
    _check_counters(state.pressure)
    for a in (*state.anchors.values(), *state.arc_anchors):
        _check_anchor(a)
    for bucket in state.horizon_pressure.values():
        _check_counters(bucket.counters)
        _check_counters(bucket.prev_counters)
        _check_period_start(bucket.period_start_ts)


def _object(value: object, key: str) -> dict:
    """`value` as a JSON object, or TypeError naming `key` (a wrong shape counts as corrupt)."""
    if not isinstance(value, dict):
        raise TypeError(f"{key} is not an object")
    return value


def _anchor_of(raw: Any) -> Anchor:
    anchor = from_known_fields(Anchor, raw)  # TypeError for a non-object or a missing field
    return replace(anchor, extra={k: v for k, v in raw.items() if k not in _ANCHOR_FIELDS})


# --------------------------------------------------------------------------------------------------
# The file's entries (#838 10.2): each anchor, each arc anchor, each weather baseline, and the clock
# --------------------------------------------------------------------------------------------------


def _check_counter_map(value: object) -> None:
    _check_counters(from_known_fields(PressureCounters, value or {}))


def _check_horizon(value: object) -> None:
    for bucket in _object(value or {}, "horizon_pressure").values():
        bucket = _object(bucket, "horizon bucket")
        _check_counter_map(bucket.get("counters"))
        _check_counter_map(bucket.get("prev_counters"))
        _check_period_start(bucket.get("period_start_ts"))


# The energy values and `replayed` have no check: the loader reads them leniently (a bad energy value takes the baseline) and
# so they never make a copy wrong. A number that is not finite is the exception, for any key: the strict writer cannot write it,
# so the clock that holds one is wrong (16, S123 note 4).
_CLOCK_CHECKS = {
    "lived_age_hours": _check_lived_age,
    "last_tick_ts": partial(_check_iso, key="last_tick_ts"),
    "first_tick_ts": partial(_check_iso, key="first_tick_ts"),
    "pressure": _check_counter_map,
    "horizon_pressure": _check_horizon,
}


def _check_clock(value: Any) -> None:
    # Accepted edge (#838 3.14, P4): a key a later version added (first_tick_ts, horizon_pressure, the energy fields) that is
    # misnamed in a file that still parses reads as absent; the newest-backup rule works on parts, not on keys inside one.
    for key in _CLOCK_REQUIRED:
        value[key]  # KeyError: a part every version wrote is gone
    for key, check in _CLOCK_CHECKS.items():
        if key in value:
            check(value[key])


def _default_clock() -> dict:
    return {"lived_age_hours": 0.0, "last_tick_ts": None, "pressure": asdict(PressureCounters())}


def _sound_counters(value: Any) -> Any:
    """``value`` without its bad counters, each of which then takes its default."""
    if not isinstance(value, dict):
        return value
    return {k: v for k, v in value.items() if k not in _COUNTER_FIELDS or _finite_number(v) is not None}


def _sound_bucket(bucket: dict) -> dict:
    period = bucket.get("period_start_ts")
    return {
        **bucket,
        "counters": _sound_counters(bucket.get("counters") or {}),
        "prev_counters": _sound_counters(bucket.get("prev_counters") or {}),
        "period_start_ts": period if isinstance(period, str) else None,
    }


def _salvage_clock(copies: list[dict]) -> dict:
    """The clock when no copy holds it whole: the parts that read are kept and only a bad one takes its default. All of it
    comes from one copy, the first whose lived age reads, so that its tick time belongs to its lived age."""
    ages = ((c, _finite_number(c.get("lived_age_hours"))) for c in copies)
    parts = next((c for c, age in ages if age is not None and age >= 0), copies[0])
    out = _default_clock()
    for key, value in parts.items():
        if key == "pressure":
            value = _sound_counters(value)
        elif key == "horizon_pressure" and isinstance(value, dict):
            value = {name: _sound_bucket(b) for name, b in value.items() if isinstance(b, dict)}
        if not writable(value):
            continue
        try:
            _CLOCK_CHECKS.get(key, lambda _: None)(value)
        except (TypeError, ValueError, OverflowError):
            continue
        out[key] = value
    return out


def _check_anchor_entry(raw: object) -> None:
    _check_anchor(_anchor_of(raw))


def _check_baseline(value: object) -> None:
    # nothing has ever written one; asking for a mean keeps an anchor or a counter map from reading as a baseline
    if _finite_number(_object(value, "weather baseline").get("mean")) is None:
        raise TypeError("a weather baseline has no mean")


_ENTRIES = Parts(
    {
        "clock": Value(
            _check_clock,
            keys=_CLOCK_KEYS,
            may_lack=("energy_feelings",),
            default=_default_clock,
            salvage=_salvage_clock,
        ),
        "anchors": Members(_check_anchor_entry),
        "arc_anchors": Items(_check_anchor_entry, name=lambda a: a["source_ref"], always=False),
        "weather_baselines": Members(_check_baseline),
    }
)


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
    arc_anchors = [_anchor_of(a) for a in raw_arcs]

    raw_anchors = _object(data.get("anchors") or {}, "anchors")
    anchors = {k: _anchor_of(v) for k, v in raw_anchors.items()}

    # Seed arc_anchors from anchors["arc"] when upgrading from old state format.
    if not arc_anchors and "arc" in anchors:
        arc_anchors = [anchors["arc"]]

    state = FeltTimeState(
        lived_age_hours=data.get("lived_age_hours", 0.0),
        anchors=anchors,
        # Accepted edge (#838 3.13, P4): a field inside `pressure` or a horizon bucket that this version does not know is
        # dropped at the next tick.
        pressure=from_known_fields(PressureCounters, data.get("pressure") or {}),
        last_tick_ts=data.get("last_tick_ts"),
        first_tick_ts=data.get("first_tick_ts"),
        weather_baselines=weather_baselines,
        replayed=bool(data.get("replayed", False)),
        horizon_pressure=horizon_pressure,
        arc_anchors=arc_anchors,
        # The four energy fields are read leniently and are NOT part of the shape checks below: a bad energy value
        # defaults only that field (see `_CLOCK_CHECKS` for a number that is not finite).
        energy_level=_energy_level_of(data),
        energy_long_avg=_finite_number(data.get("energy_long_avg")) or 0.0,
        energy_long_weight=_energy_weight_of(data.get("energy_long_weight")),
        energy_feelings=_energy_feelings_of(data.get("energy_feelings")),
        extra={k: v for k, v in data.items() if k not in _STATE_KEYS},
    )
    _validate_state(state)
    state.lived_age_hours = float(state.lived_age_hours)
    return state


def read_state_file(persona_dir: Path, *, dry_reads: DryRunReads | None = None) -> JsonRead:
    """The one read of `felt_time_state.json`: a damaged file is repaired entry by entry, a missing one comes back from its
    backups. ``{}`` with outcome "missing" when there is no file and no copy; raises ``JsonFileError`` when nothing reads.
    ``dry_reads`` makes it the shared read-only form."""
    path, dry = persona_dir / STATE_FILENAME, dry_kwargs(dry_reads)
    return read_json_result(path, default=dict, recover=Recovery.RESTORE, entries=_ENTRIES, persona_dir=persona_dir, **dry)  # json-io: ok -- 10.2


def _read_state(persona_dir: Path) -> tuple[dict, bool] | None:
    """(the saved state's data, whether it is the live file as it stood); None when nothing can be read."""
    live = True
    try:
        result = read_state_file(persona_dir)
    except JsonFileError as exc:
        if exc.kind != "io":
            # Accepted edge (P4): also a writer that keeps changing the file under the repair ends here.
            return None
        # A disk fault is not damage, and the backups may well read (10.2: the replay runs only when nothing can be read).
        live = False
        result = read_state_file(persona_dir, dry_reads=DryRunReads(persona_dir))
    if result.outcome not in ("missing", "defaulted"):
        return result.data, live and result.outcome == "ok"
    if live:
        return None
    # The read-only walk takes a whole healthy copy only and merges nothing for a main it could not read, so the backups
    # that each hold a bad entry are put together here.
    backups = {int(label[3:]): raw for label, raw in read_copies(persona_dir / STATE_FILENAME) if label != "main"}
    merged = entry_repair.repair(None, backups, _ENTRIES)
    return None if merged is None else (merged.data, False)


def read_energy_level(persona_dir: Path) -> float:
    """The saved energy level, unrounded, read from `felt_time_state.json` (spec 1.6).

    Readers use this, not `load_or_recover` (which scans four log files on a miss). It reads the file as `load_or_recover`
    does, so the level and the lived age come from the same copy. A value that is absent or not a number gives the baseline;
    so does a file of which nothing reads. Never raises for a damaged or unreadable file.
    """
    read = _read_state(persona_dir)
    if read is None:
        return dev_constants.BODY_ENERGY_BASELINE
    return _energy_level_of(read[0])


def load_or_recover(persona_dir: Path) -> tuple[FeltTimeState, bool]:
    """Returns (state, recovered). recovered is False only for a clean load of the
    live state file.

    - State file reads: loaded as-is. Newer anchor-log rows are NOT a reason to
      discard it; the next FeltTime.tick folds them in (#384).
    - State file damaged: repaired entry by entry from its backups (`read_state_file`).
      Missing: it comes back from its backups.
    - Nothing can be read, anchor logs exist: replayed from the logs (lived age 0.0,
      the recovery honesty contract).
    - Nothing to recover from (a brand-new persona): cold start.
    """
    read = _read_state(persona_dir)
    if read is not None:
        return _state_from_data(read[0]), not read[1]

    if _logs_hold_an_anchor(persona_dir):
        from brain.felt_time import _replay_from_logs  # local import avoids cycle

        return _replay_from_logs(persona_dir), True
    return FeltTimeState.cold_start(), True
