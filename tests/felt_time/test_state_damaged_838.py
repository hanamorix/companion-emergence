"""A damaged `felt_time_state.json` (#838 step 31; spec 10.2, acceptance A-71): how long she has lived survives it.

The clock (lived age, the tick times, pressure, horizon counters, energy) is one entry, taken whole from one copy; each
anchor and arc anchor is its own.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from brain.bridge.persona_state import _felt_time_recovered
from brain.felt_time import FeltTime, TickContext
from brain.felt_time.lived_age import IntensityDrivers
from brain.felt_time.state import load_or_recover, read_energy_level

NOW = datetime.fromisoformat("2026-10-01T12:00:00+00:00")


def _ago(hours: float) -> str:
    return (NOW - timedelta(hours=hours)).isoformat()


def _anchor(kind: str, label: str) -> dict:
    return {"type": kind, "ts": _ago(5), "label": label, "source_ref": f"{kind}.log.jsonl:1", "event_type": ""}


def _doc(age: float, *, tick_hours_ago: float = 0.25, label: str = "live") -> dict:
    """A state as the app saves it (with no saved feeling averages, which the app leaves out until it has some)."""
    counters = {"heartbeats": 5, "chat_turns": 2, "reflex_firings": 1, "wall_clock_s": 4500.0}
    return {
        "lived_age_hours": age,
        "anchors": {"dream": _anchor("dream", label), "soul": _anchor("soul", label)},
        "pressure": dict(counters),
        "last_tick_ts": _ago(tick_hours_ago),
        "first_tick_ts": _ago(900),
        "weather_baselines": {"joy": {"mean": 0.4}},
        "replayed": False,
        "horizon_pressure": {"week": {"counters": dict(counters), "prev_counters": dict(counters), "period_start_ts": _ago(20)}},
        "arc_anchors": [],
        "energy_level": 8.0,
        "energy_long_avg": 7.0,
        "energy_long_weight": 1.0,
    }


LIVE = _doc(500.0)
BAK = _doc(100.0, tick_hours_ago=2.0, label="backup")


def _bytes(doc: object) -> bytes:
    return (json.dumps(doc, indent=2) + "\n").encode()


def _with(doc: dict, *path: str, value: object) -> bytes:
    out = json.loads(json.dumps(doc))
    at = out
    for key in path[:-1]:
        at = at[key]
    at[path[-1]] = value
    return _bytes(out)


def _spoil(doc: dict, old: str, new: str) -> bytes:
    """The file's bytes with one piece of their text replaced."""
    text = _bytes(doc)
    assert old.encode() in text
    return text.replace(old.encode(), new.encode(), 1)


def _write(persona: Path, main: bytes | None, backups: tuple[object, ...] = ()) -> Path:
    path = persona / "felt_time_state.json"
    if main is not None:
        path.write_bytes(main)
    for n, doc in enumerate(backups, 1):
        path.with_name(f"{path.name}.bak{n}").write_bytes(doc if isinstance(doc, bytes) else _bytes(doc))
    return path


def _dream_log(persona: Path) -> None:
    (persona / "dreams.log.jsonl").write_text(f'{{"timestamp": "{_ago(1)}", "dream_id": "m-1"}}\n', encoding="utf-8")


_BAD_DREAM = {"type": "dream"}
_NO_ANCHORS = {**LIVE, "anchors": {}}

# id -> (the live bytes, the backups, lived age, the anchor labels, heartbeats counted since the last anchor)
_CASES: dict[str, tuple] = {
    "a bad anchor, no backup": (_with(LIVE, "anchors", "dream", value=_BAD_DREAM), (), 500.0, {"soul": "live"}, 5),
    "a bad anchor, with a backup": (
        _with(LIVE, "anchors", "dream", value=_BAD_DREAM),
        (BAK,),
        500.0,
        {"dream": "backup", "soul": "live"},
        5,
    ),
    "a bad lived age: the whole clock from the backup, the anchors stay": (
        _with(LIVE, "lived_age_hours", value="old"),
        (BAK,),
        100.0,
        {"dream": "live", "soul": "live"},
        5,
    ),
    "a bad counter, no backup: only it starts again": (
        _with(LIVE, "pressure", "heartbeats", value="many"),
        (),
        500.0,
        {"dream": "live", "soul": "live"},
        0,
    ),
    "a bad horizon counter, no backup": (
        _with(LIVE, "horizon_pressure", "week", "counters", "heartbeats", value=None),
        (),
        500.0,
        {"dream": "live", "soul": "live"},
        5,
    ),
    "a number that is not finite, no backup": (
        _with(LIVE, "energy_long_avg", value=float("nan")),
        (),
        500.0,
        {"dream": "live", "soul": "live"},
        5,
    ),
    "a number that is not finite, with a backup: the clock is the backup's": (
        _with(LIVE, "energy_long_avg", value=float("nan")),
        (BAK,),
        100.0,
        {"dream": "live", "soul": "live"},
        5,
    ),
    "no clock in the live file or whole in any backup: the newest copy's that reads": (
        _bytes({"anchors": LIVE["anchors"]}),
        (_with(BAK, "pressure", "heartbeats", value="many"),),
        100.0,
        {"dream": "live", "soul": "live"},
        0,
    ),
    "a bad lived age and no whole clock in the backup: the backup's clock": (
        _with(LIVE, "lived_age_hours", value="old"),
        (_with(BAK, "pressure", "heartbeats", value="many"),),
        100.0,
        {"dream": "live", "soul": "live"},
        0,
    ),
    "a part every version wrote is gone: the whole clock from the backup": (
        _bytes({k: v for k, v in LIVE.items() if k != "pressure"}),
        (BAK,),
        100.0,
        {"dream": "live", "soul": "live"},
        5,
    ),
    "a key twice": (
        _spoil(LIVE, '"replayed": false', '"replayed": false, "replayed": false'),
        (),
        500.0,
        {"dream": "live", "soul": "live"},
        5,
    ),
    "does not parse at an anchor, no backup": (
        _spoil(LIVE, '"label": "live"', '"label": \0'),
        (),
        500.0,
        {"soul": "live"},
        5,
    ),
    "does not parse at an anchor, with a backup": (
        _spoil(LIVE, '"label": "live"', '"label": \0'),
        (BAK,),
        500.0,
        {"dream": "backup", "soul": "live"},
        5,
    ),
    "does not parse, no anchors at all, a bad counter": (
        _spoil(_NO_ANCHORS, '"heartbeats": 5', '"heartbeats": \0'),
        (),
        500.0,
        {},
        0,
    ),
    "cut just after the lived age": (_bytes(LIVE).split(b"\n  \"anchors\"")[0], (), 500.0, {}, 0),
    "missing, the only backup has a bad anchor": (
        None,
        (_with(BAK, "anchors", "dream", value=_BAD_DREAM),),
        100.0,
        {"soul": "backup"},
        5,
    ),
    "missing, the newer backup is damaged and an older one whole": (
        None,
        (_with(LIVE, "anchors", "dream", value=_BAD_DREAM), BAK),
        500.0,
        {"dream": "backup", "soul": "live"},
        5,
    ),
    "a healthy file of the first version's five keys": (
        _bytes({k: LIVE[k] for k in ("lived_age_hours", "anchors", "pressure", "last_tick_ts", "weather_baselines")}),
        (),
        500.0,
        {"dream": "live", "soul": "live"},
        5,
    ),
}


_NO_PRESSURE_LEFT = {"does not parse, no anchors at all, a bad counter", "cut just after the lived age"}


_HELD = pytest.mark.no_base_failure(reason="behaviour the old reader had too, which the repairing read must keep")
_PINNED_CASES = {"a key twice", "a number that is not finite, no backup", "a healthy file of the first version's five keys"}


@pytest.mark.parametrize("case", [pytest.param(c, marks=_HELD) if c in _PINNED_CASES else c for c in _CASES])
def test_damage_keeps_how_long_she_has_lived(tmp_path: Path, case: str):
    main, backups, lived, anchors, heartbeats = _CASES[case]
    _write(tmp_path, main, backups)
    _dream_log(tmp_path)  # there is something to replay from, which would give lived age 0

    state, _ = load_or_recover(tmp_path)

    assert (state.lived_age_hours, state.replayed) == (lived, False)
    assert {k: a.label for k, a in state.anchors.items()} == anchors
    assert state.pressure.heartbeats == heartbeats
    # a counter that reads is kept, unless the damage took the whole map with it
    assert state.pressure.chat_turns == (0 if case in _NO_PRESSURE_LEFT else 2)
    again, recovered = load_or_recover(tmp_path)
    assert (again, recovered) == (state, False)  # the file on disk is healthy now


@pytest.mark.parametrize(
    ("main", "backups", "counted_from", "hours"),
    [
        (_with({**LIVE, "later": 1}, "lived_age_hours", value="old"), ({**BAK, "later": 1},), 100.0, 2.0),
        (_with({**LIVE, "later": 1}, "anchors", "dream", value=_BAD_DREAM), (BAK,), 500.0, 0.25),
    ],
    ids=["the clock came from the backup", "the clock stayed"],
)
def test_the_next_tick_counts_each_hour_once(tmp_path: Path, main, backups, counted_from, hours):
    _write(tmp_path, main, backups)

    felt = FeltTime(persona_dir=tmp_path)
    felt.tick(
        TickContext(
            now_iso=NOW.isoformat(),
            heartbeats_in_tick=1,
            chat_turns_in_tick=0,
            reflex_firings_in_tick=0,
            wall_clock_s_in_tick=900.0,
            drivers=IntensityDrivers(),
        )
    )

    assert felt.get_state().lived_age_hours == pytest.approx(counted_from + hours)
    assert json.loads((tmp_path / "felt_time_state.json").read_bytes())["later"] == 1  # an unknown name survives a tick


@_HELD
@pytest.mark.parametrize("logs", [True, False], ids=["replay", "cold start"])
def test_only_a_file_of_which_nothing_reads_goes_to_the_replay_or_the_cold_start(tmp_path: Path, logs: bool):
    path = _write(tmp_path, b"\0" * 40, (b"not json",))
    if logs:
        _dream_log(tmp_path)

    assert read_energy_level(tmp_path) == 6.5 and _felt_time_recovered(tmp_path) is False
    state, recovered = load_or_recover(tmp_path)

    assert (state.lived_age_hours, state.replayed, recovered) == (0.0, logs, True)
    assert path.read_bytes() == b"\0" * 40  # left where it is for the next save to set aside


@pytest.mark.parametrize(
    ("backups", "age"),
    [
        ((_with(BAK, "anchors", "dream", value=_BAD_DREAM),), 100.0),
        ((_with(LIVE, "anchors", "dream", value=_BAD_DREAM), _bytes(BAK)), 500.0),
    ],
    ids=["one-backup-with-a-bad-entry", "newer-bad-entry-over-an-older-whole-one"],
)
def test_a_main_file_that_cannot_be_read_does_not_replay(tmp_path: Path, backups: tuple[bytes, ...], age: float):
    path = _write(tmp_path, None, backups)
    path.mkdir()  # reading it fails as a disk fault does, not as damage
    _dream_log(tmp_path)

    state, recovered = load_or_recover(tmp_path)

    assert (state.lived_age_hours, state.replayed, recovered) == (age, False, True)
    assert read_energy_level(tmp_path) == 8.0


def test_the_energy_level_and_the_recovery_flag_read_through_the_repair(tmp_path: Path):
    path = _write(tmp_path, _with({**LIVE, "replayed": True}, "anchors", "dream", value=_BAD_DREAM))

    assert _felt_time_recovered(tmp_path) is True
    assert read_energy_level(tmp_path) == 8.0
    assert "dream" not in json.loads(path.read_bytes())["anchors"]


@_HELD
def test_a_day_of_ticks_saves_what_one_long_lived_state_would_and_repairs_nothing(tmp_path: Path):
    reloaded, held = tmp_path / "reloaded", tmp_path / "held"
    reloaded.mkdir()
    held.mkdir()
    long_lived = FeltTime(persona_dir=held)
    for hour in range(24):
        ctx = TickContext(
            now_iso=(NOW + timedelta(hours=hour)).isoformat(),
            heartbeats_in_tick=1,
            chat_turns_in_tick=hour % 3,
            reflex_firings_in_tick=0,
            wall_clock_s_in_tick=3600.0,
            drivers=IntensityDrivers(chat_activity=0.5),
        )
        FeltTime(persona_dir=reloaded).tick(ctx)  # read, tick, save, as the supervisor does
        long_lived.tick(ctx)

    name = "felt_time_state.json"
    assert (reloaded / name).read_bytes() == (held / name).read_bytes()
    assert not (reloaded / "damaged_files").exists() and not (reloaded / "heartbeats.log.jsonl").exists()
