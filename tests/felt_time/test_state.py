import json

import pytest

from brain.felt_time.state import (
    Anchor,
    FeltTimeState,
    PressureCounters,
    load_or_recover,
    persist,
)
from tests import deep_nesting
from tests.deep_nesting import DEEP_MARKER

deep_is_unloadable = deep_nesting.deep_is_unloadable  # the shared fixture, taken by name

_LOAD_HOLDS_ON_BASE = (
    "pins load behaviour main already has (cold start, replay, read-only, tolerant fields); guards that the backup walk and stricter validation keep it"
)


def test_felt_time_state_cold_start_defaults():
    s = FeltTimeState.cold_start()
    assert s.lived_age_hours == 0.0
    assert s.anchors == {}
    assert s.pressure == PressureCounters()
    assert s.last_tick_ts is None
    assert s.weather_baselines == {}
    assert s.replayed is False


def test_persist_writes_atomic_json(tmp_path):
    s = FeltTimeState(
        lived_age_hours=42.7,
        anchors={
            "dream": Anchor(
                type="dream",
                ts="2026-05-17T20:00:00+00:00",
                label="the boat one",
                source_ref="dreams.log.jsonl:42",
            )
        },
        pressure=PressureCounters(
            heartbeats=12, chat_turns=3, reflex_firings=1, wall_clock_s=5400.0
        ),
        last_tick_ts="2026-05-17T22:00:00+00:00",
    )

    persist(s, tmp_path)

    state_file = tmp_path / "felt_time_state.json"
    assert state_file.exists()
    data = json.loads(state_file.read_text())
    assert data["lived_age_hours"] == 42.7
    assert data["anchors"]["dream"]["label"] == "the boat one"
    assert data["pressure"]["heartbeats"] == 12
    assert data["last_tick_ts"] == "2026-05-17T22:00:00+00:00"
    # No leftover tmpfile
    assert not list(tmp_path.glob("felt_time_state.json.tmp*"))


def test_load_or_recover_returns_persisted_state_when_present(tmp_path):
    s = FeltTimeState(lived_age_hours=10.0, last_tick_ts="2026-05-17T22:00:00+00:00")
    persist(s, tmp_path)

    loaded, recovered = load_or_recover(tmp_path)
    assert recovered is False
    assert loaded.lived_age_hours == 10.0
    assert loaded.last_tick_ts == "2026-05-17T22:00:00+00:00"


def test_load_or_recover_returns_cold_start_when_no_state_file(tmp_path):
    loaded, recovered = load_or_recover(tmp_path)
    # No state file AND no logs to recover from → cold start, recovered flag still True
    # (anything that wasn't a clean load counts as recovery for the banner).
    assert loaded.lived_age_hours == 0.0
    assert recovered is True


def test_load_or_recover_keeps_state_when_log_entry_is_newer_than_last_tick(tmp_path):
    # Persist state with last_tick_ts BEFORE a (fake) dream log entry. Log rows newer
    # than the last tick are the normal case between ticks; they are not staleness.
    persist(
        FeltTimeState(lived_age_hours=2.0, last_tick_ts="2026-05-17T20:00:00+00:00"),
        tmp_path,
    )
    dreams_log = tmp_path / "dreams.log.jsonl"
    dreams_log.write_text('{"timestamp": "2026-05-17T21:00:00+00:00", "dream_id": "m-1"}\n')

    loaded, recovered = load_or_recover(tmp_path)
    assert recovered is False
    assert loaded.lived_age_hours == 2.0
    assert loaded.replayed is False


def test_load_is_read_only_and_keeps_age_when_log_is_newer(tmp_path):
    persist(FeltTimeState(lived_age_hours=2.0, last_tick_ts="2026-05-17T20:00:00+00:00"), tmp_path)
    (tmp_path / "dreams.log.jsonl").write_text(
        '{"timestamp": "2026-05-17T21:00:00+00:00", "dream_id": "m-1"}\n'
    )
    state_file = tmp_path / "felt_time_state.json"
    before = state_file.read_bytes()
    loaded, _ = load_or_recover(tmp_path)
    assert loaded.lived_age_hours == 2.0
    assert state_file.read_bytes() == before


def test_saved_state_with_no_last_tick_is_loaded_not_replayed(tmp_path):
    persist(FeltTimeState(lived_age_hours=2.0, last_tick_ts=None), tmp_path)
    (tmp_path / "dreams.log.jsonl").write_text(
        '{"timestamp": "2026-05-17T21:00:00+00:00", "dream_id": "m-1"}\n'
    )
    loaded, recovered = load_or_recover(tmp_path)
    assert recovered is False
    assert loaded.lived_age_hours == 2.0
    assert loaded.replayed is False


@pytest.mark.no_base_failure(reason=_LOAD_HOLDS_ON_BASE)
def test_missing_state_file_with_logs_replays(tmp_path):
    (tmp_path / "dreams.log.jsonl").write_text(
        '{"timestamp": "2026-05-17T21:00:00+00:00", "dream_id": "m-1"}\n'
    )
    loaded, recovered = load_or_recover(tmp_path)
    assert recovered is True
    assert loaded.replayed is True
    assert loaded.lived_age_hours == 0.0
    assert loaded.anchors == {}  # a rebuild stores only arc anchors; the next tick fills the rest (#676 D16)


@pytest.mark.no_base_failure(reason=_LOAD_HOLDS_ON_BASE)
def test_read_paths_never_write_after_a_replay(tmp_path):
    """C13: a reader that lands on a missing state file (e.g. the save-time rotation
    window) gets a replayed 0.0 in memory only. Nothing is written, so it can never
    overwrite the real state when the file reappears. Only FeltTime.tick persists."""
    from brain.felt_time import FeltTime
    from brain.felt_time.tool import felt_time_now

    (tmp_path / "dreams.log.jsonl").write_text(
        '{"timestamp": "2026-05-17T21:00:00+00:00", "dream_id": "m-1"}\n'
    )
    before = sorted(p.name for p in tmp_path.iterdir())

    load_or_recover(tmp_path)
    ft = FeltTime(persona_dir=tmp_path)
    ft.get_state()
    felt_time_now(persona_dir=tmp_path)

    assert sorted(p.name for p in tmp_path.iterdir()) == before
    assert not (tmp_path / "felt_time_state.json").exists()


def test_load_or_recover_treats_corrupt_state_file_as_recovery_trigger(tmp_path):
    (tmp_path / "felt_time_state.json").write_text("{not valid json")
    loaded, recovered = load_or_recover(tmp_path)
    assert recovered is True
    assert loaded.lived_age_hours == 0.0


def test_persist_round_trip_preserves_replayed_flag(tmp_path):
    s = FeltTimeState(lived_age_hours=1.0, replayed=True)
    persist(s, tmp_path)

    data = json.loads((tmp_path / "felt_time_state.json").read_text())
    assert data["replayed"] is True

    loaded, _recovered = load_or_recover(tmp_path)
    assert loaded.replayed is True


def test_persist_round_trip_replayed_false_round_trips_correctly(tmp_path):
    s = FeltTimeState(lived_age_hours=5.0, last_tick_ts="2026-05-17T22:00:00+00:00", replayed=False)
    persist(s, tmp_path)

    data = json.loads((tmp_path / "felt_time_state.json").read_text())
    assert data["replayed"] is False

    loaded, recovered = load_or_recover(tmp_path)
    assert recovered is False
    assert loaded.replayed is False


def test_felt_time_state_new_field_defaults():
    s = FeltTimeState()
    assert s.horizon_pressure == {}
    assert s.arc_anchors == []


def test_anchor_event_type_defaults_to_empty():
    a = Anchor(type="arc", ts="2026-06-01T00:00:00+00:00", label="X", source_ref="arcs.log.jsonl:1")
    assert a.event_type == ""


def test_anchor_event_type_explicit():
    a = Anchor(type="arc", ts="2026-06-01T00:00:00+00:00", label="X",
               source_ref="arcs.log.jsonl:1", event_type="arc_opened")
    assert a.event_type == "arc_opened"


def test_horizon_bucket_defaults():
    from brain.felt_time.state import HorizonBucket
    b = HorizonBucket()
    assert b.counters == PressureCounters()
    assert b.prev_counters == PressureCounters()
    assert b.period_start_ts is None


def test_persist_roundtrips_new_fields(tmp_path):
    from brain.felt_time.state import HorizonBucket
    s = FeltTimeState(
        lived_age_hours=10.0,
        last_tick_ts="2026-06-08T09:00:00+00:00",
        horizon_pressure={
            "week": HorizonBucket(
                counters=PressureCounters(chat_turns=5, heartbeats=10),
                prev_counters=PressureCounters(chat_turns=3),
                period_start_ts="2026-06-01T00:00:00+00:00",
            )
        },
        arc_anchors=[
            Anchor(type="arc", ts="2026-06-01T00:00:00+00:00", label="The Long Work",
                   source_ref="arcs.log.jsonl:1", event_type="arc_opened")
        ],
    )
    persist(s, tmp_path)
    loaded, recovered = load_or_recover(tmp_path)
    assert recovered is False
    assert loaded.horizon_pressure["week"].counters.chat_turns == 5
    assert loaded.horizon_pressure["week"].prev_counters.chat_turns == 3
    assert loaded.horizon_pressure["week"].period_start_ts == "2026-06-01T00:00:00+00:00"
    assert len(loaded.arc_anchors) == 1
    assert loaded.arc_anchors[0].label == "The Long Work"
    assert loaded.arc_anchors[0].event_type == "arc_opened"


def test_load_old_state_missing_new_fields_defaults_gracefully(tmp_path):
    old_state = {
        "lived_age_hours": 42.0,
        "anchors": {},
        "pressure": {"heartbeats": 0, "chat_turns": 0, "reflex_firings": 0, "wall_clock_s": 0.0},
        "last_tick_ts": "2026-06-08T09:00:00+00:00",
        "weather_baselines": {},
        "replayed": False,
    }
    (tmp_path / "felt_time_state.json").write_text(json.dumps(old_state))
    state, recovered = load_or_recover(tmp_path)
    assert recovered is False
    assert state.horizon_pressure == {}
    assert state.arc_anchors == []


def test_load_seeds_arc_anchors_from_existing_arc_anchor(tmp_path):
    anchor_dict = {
        "type": "arc", "ts": "2026-06-01T00:00:00+00:00",
        "label": "The Long Work", "source_ref": "arcs.log.jsonl:1",
    }
    old_state = {
        "lived_age_hours": 10.0,
        "anchors": {"arc": anchor_dict},
        "pressure": {"heartbeats": 0, "chat_turns": 0, "reflex_firings": 0, "wall_clock_s": 0.0},
        "last_tick_ts": "2026-06-08T09:00:00+00:00",
        "weather_baselines": {},
        "replayed": False,
    }
    (tmp_path / "felt_time_state.json").write_text(json.dumps(old_state))
    state, _ = load_or_recover(tmp_path)
    assert len(state.arc_anchors) == 1
    assert state.arc_anchors[0].label == "The Long Work"


# --- body energy fields (#650 step 2, spec 1.1, 1.3, 1.6) ---------------------------------------------------------------------


def _write_state_file(persona_dir, data):
    (persona_dir / "felt_time_state.json").write_text(json.dumps(data))


def test_energy_fields_start_at_the_baseline_with_no_long_average_and_no_saved_feelings():
    from brain import dev_constants

    s = FeltTimeState.cold_start()
    assert s.energy_level == dev_constants.BODY_ENERGY_BASELINE == 6.5
    assert s.energy_long_avg == 0.0
    assert s.energy_long_weight == 0.0
    assert s.energy_feelings is None


def test_energy_fields_round_trip_unrounded(tmp_path):
    s = FeltTimeState(
        last_tick_ts="2026-05-17T22:00:00+00:00",
        energy_level=6.326923076923077,
        energy_long_avg=5.25,
        energy_long_weight=12.5,
        energy_feelings={"joy": 3.1415926, "grief": 0.0},
    )
    persist(s, tmp_path)
    loaded, recovered = load_or_recover(tmp_path)
    assert recovered is False
    assert loaded.energy_level == 6.326923076923077
    assert loaded.energy_long_avg == 5.25
    assert loaded.energy_long_weight == 12.5
    assert loaded.energy_feelings == {"joy": 3.1415926, "grief": 0.0}


def test_missing_saved_feelings_are_absent_from_the_file_and_load_as_none(tmp_path):
    persist(FeltTimeState(last_tick_ts="2026-05-17T22:00:00+00:00"), tmp_path)
    assert "energy_feelings" not in json.loads((tmp_path / "felt_time_state.json").read_text())
    loaded, _ = load_or_recover(tmp_path)
    assert loaded.energy_feelings is None


def test_an_empty_saved_feelings_map_is_not_missing(tmp_path):
    persist(FeltTimeState(last_tick_ts="2026-05-17T22:00:00+00:00", energy_feelings={}), tmp_path)
    loaded, _ = load_or_recover(tmp_path)
    assert loaded.energy_feelings == {}


def test_an_old_file_without_the_energy_fields_loads_the_defaults(tmp_path):
    _write_state_file(tmp_path, {"lived_age_hours": 77.0, "last_tick_ts": "2026-05-17T22:00:00+00:00"})
    loaded, recovered = load_or_recover(tmp_path)
    assert recovered is False
    assert loaded.lived_age_hours == 77.0
    assert (loaded.energy_level, loaded.energy_long_avg, loaded.energy_long_weight, loaded.energy_feelings) == (6.5, 0.0, 0.0, None)


@pytest.mark.parametrize("bad", ["7.5", None, True, float("nan"), float("inf"), 10**400, [7.5], {"a": 1}])
def test_an_unsound_energy_field_loads_as_its_default_and_does_not_raise(tmp_path, bad):
    _write_state_file(
        tmp_path,
        {
            "last_tick_ts": "2026-05-17T22:00:00+00:00",
            "energy_level": bad,
            "energy_long_avg": bad,
            "energy_long_weight": bad,
        },
    )
    loaded, _ = load_or_recover(tmp_path)
    assert (loaded.energy_level, loaded.energy_long_avg, loaded.energy_long_weight) == (6.5, 0.0, 0.0)


@pytest.mark.parametrize("field", ["energy_level", "energy_long_avg", "energy_long_weight"])
def test_an_oversized_energy_value_defaults_only_that_field_and_keeps_the_rest(tmp_path, field):
    data = {
        "lived_age_hours": 7.0,
        "last_tick_ts": "2026-05-17T22:00:00+00:00",
        "energy_level": 3.0,
        "energy_long_avg": 4.0,
        "energy_long_weight": 5.0,
        "energy_feelings": {"joy": 2.0},
        field: 10**400,
    }
    _write_state_file(tmp_path, data)
    loaded, recovered = load_or_recover(tmp_path)
    assert recovered is False
    assert loaded.lived_age_hours == 7.0
    assert loaded.last_tick_ts == "2026-05-17T22:00:00+00:00"
    assert loaded.energy_feelings == {"joy": 2.0}
    defaults = {"energy_level": 6.5, "energy_long_avg": 0.0, "energy_long_weight": 0.0}
    for name, default in defaults.items():
        expected = default if name == field else data[name]
        assert getattr(loaded, name) == expected


def test_a_negative_long_average_weight_loads_as_no_long_average(tmp_path):
    _write_state_file(tmp_path, {"last_tick_ts": "2026-05-17T22:00:00+00:00", "energy_long_avg": 5.0, "energy_long_weight": -1.0})
    loaded, _ = load_or_recover(tmp_path)
    assert loaded.energy_long_weight == 0.0


@pytest.mark.parametrize(
    "bad",
    ["joy", [1.0], {"joy": "3"}, {"joy": None}, {"joy": float("nan")}, {"joy": 10**400}, {"joy": True}, {"joy": 2.0, "grief": "x"}],
)
def test_an_unsound_saved_feelings_map_loads_as_absent(tmp_path, bad):
    _write_state_file(tmp_path, {"last_tick_ts": "2026-05-17T22:00:00+00:00", "energy_feelings": bad})
    loaded, _ = load_or_recover(tmp_path)
    assert loaded.energy_feelings is None


def test_read_energy_level_returns_the_saved_level_unrounded(tmp_path):
    from brain.felt_time.state import read_energy_level

    persist(FeltTimeState(last_tick_ts="2026-05-17T22:00:00+00:00", energy_level=6.326923076923077), tmp_path)
    assert read_energy_level(tmp_path) == 6.326923076923077


def test_read_energy_level_does_not_round_or_hold_a_stored_number(tmp_path):
    from brain.felt_time.state import read_energy_level

    _write_state_file(tmp_path, {"energy_level": 50.0})
    assert read_energy_level(tmp_path) == 50.0
    _write_state_file(tmp_path, {"energy_level": 0.25})
    assert read_energy_level(tmp_path) == 0.25


def test_read_energy_level_is_the_baseline_when_there_is_no_file(tmp_path):
    from brain.felt_time.state import read_energy_level

    assert read_energy_level(tmp_path) == 6.5


@pytest.mark.parametrize("text", ["", "not json", "[1, 2]", "null", "{}", '{"lived_age_hours": 4}'])
def test_read_energy_level_is_the_baseline_for_an_unreadable_file_or_an_absent_field(tmp_path, text):
    from brain.felt_time.state import read_energy_level

    (tmp_path / "felt_time_state.json").write_text(text)
    assert read_energy_level(tmp_path) == 6.5


@pytest.mark.parametrize("bad", ["7.5", None, True, float("nan"), float("inf"), 10**400, [7.5]])
def test_read_energy_level_is_the_baseline_for_an_unsound_field(tmp_path, bad):
    from brain.felt_time.state import read_energy_level

    _write_state_file(tmp_path, {"energy_level": bad})
    assert read_energy_level(tmp_path) == 6.5


def _write_backup(persona_dir, n, data):
    (persona_dir / f"felt_time_state.json.bak{n}").write_text(json.dumps(data))


_GOOD_BACKUP = {"lived_age_hours": 5.0, "energy_level": 3.0}


@pytest.mark.parametrize(
    "main_text",
    [None, "not json", "[1, 2]", json.dumps({"lived_age_hours": "9", "energy_level": 8.0}), json.dumps({"anchors": [1]})],
    ids=["missing", "unparseable", "wrong-top-level", "wrong-typed-lived-age", "wrong-shaped-anchors"],
)
def test_read_energy_level_comes_from_the_same_copy_as_load_or_recover(tmp_path, main_text):
    from brain.felt_time.state import read_energy_level

    if main_text is not None:
        (tmp_path / "felt_time_state.json").write_text(main_text)
    _write_backup(tmp_path, 1, _GOOD_BACKUP)
    loaded, recovered = load_or_recover(tmp_path)
    assert (loaded.lived_age_hours, loaded.energy_level, recovered) == (5.0, 3.0, True)
    assert read_energy_level(tmp_path) == loaded.energy_level == 3.0


def test_read_energy_level_walks_past_a_corrupt_backup_to_the_next_good_one(tmp_path):
    from brain.felt_time.state import read_energy_level

    (tmp_path / "felt_time_state.json").write_text("not json")
    _write_backup(tmp_path, 1, {"lived_age_hours": -4.0, "energy_level": 9.0})
    _write_backup(tmp_path, 2, {"lived_age_hours": 6.0, "energy_level": 2.5})
    loaded, _ = load_or_recover(tmp_path)
    assert (loaded.lived_age_hours, loaded.energy_level) == (6.0, 2.5)
    assert read_energy_level(tmp_path) == 2.5


# Every energy number goes through one reader (_finite_number), whose seven bad kinds are pinned on energy_level above. Each
# field has its own call site and its own exclusion from the walk's validator, so each field gets one bad value here, plus
# the oversized int on the level and on a value inside the feelings map (the two paths that reach the OverflowError branch).
@pytest.mark.parametrize(
    ("field", "bad"),
    [
        ("energy_level", "7.5"),
        ("energy_level", 10**400),
        ("energy_long_avg", float("nan")),
        ("energy_long_weight", float("inf")),
        ("energy_feelings", [7.5]),
        ("energy_feelings", {"calm": 10**400}),
    ],
    ids=["level-string", "level-oversized", "avg-nan", "weight-inf", "feelings-not-a-map", "feelings-oversized-value"],
)
@pytest.mark.no_base_failure(reason="the old reader also kept main; this pins that the walk's validator does not treat energy values as corrupt")
def test_a_bad_energy_value_in_main_keeps_main_and_never_walks_to_a_backup(tmp_path, field, bad):
    from brain.felt_time.state import read_energy_level

    _write_state_file(tmp_path, {"lived_age_hours": 7.0, "energy_level": 8.0, field: bad})
    _write_backup(tmp_path, 1, _GOOD_BACKUP)
    loaded, recovered = load_or_recover(tmp_path)
    assert (loaded.lived_age_hours, recovered) == (7.0, False)
    expected = 6.5 if field == "energy_level" else 8.0
    assert read_energy_level(tmp_path) == loaded.energy_level == expected


def test_read_energy_level_is_the_baseline_when_no_copy_is_valid(tmp_path):
    from brain.felt_time.state import read_energy_level

    _write_state_file(tmp_path, {"lived_age_hours": "x", "energy_level": 3.0})
    _write_backup(tmp_path, 1, {"lived_age_hours": -1.0, "energy_level": 4.0})
    (tmp_path / "felt_time_state.json.bak2").write_text("not json")
    assert read_energy_level(tmp_path) == 6.5


def test_read_energy_level_never_rewrites_the_file_or_its_backups(tmp_path, monkeypatch):
    from brain.felt_time import state as state_module
    from brain.felt_time.state import read_energy_level

    def boom(*_a, **_k):
        raise AssertionError("the accessor must not use the full loader or scan the logs")

    monkeypatch.setattr(state_module, "load_or_recover", boom)
    monkeypatch.setattr(state_module, "_logs_hold_an_anchor", boom)
    path = tmp_path / "felt_time_state.json"
    path.write_text("not json")
    _write_backup(tmp_path, 1, _GOOD_BACKUP)
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    assert read_energy_level(tmp_path) == 3.0
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == before


def test_the_baseline_default_is_read_at_call_time(monkeypatch):
    from brain import dev_constants

    monkeypatch.setattr(dev_constants, "BODY_ENERGY_BASELINE", 4.0)
    assert FeltTimeState.cold_start().energy_level == 4.0


# ---------------------------------------------------------------------------
# Corrupt state file: read-only .bak walk, then log replay (#384, Planning ruling)
# ---------------------------------------------------------------------------


def _persist_generations(tmp_path, ages):
    """Persist one state per age, oldest first, so .bak1 is the previous one."""
    for age in ages:
        persist(FeltTimeState(lived_age_hours=age, last_tick_ts="2026-05-17T20:00:00+00:00"), tmp_path)


def _corrupt(path):
    path.write_text("{not valid json")


def _dream_log(tmp_path):
    (tmp_path / "dreams.log.jsonl").write_text(
        '{"timestamp": "2026-05-17T21:00:00+00:00", "dream_id": "m-1"}\n'
    )


def test_corrupt_state_uses_good_bak1(tmp_path):
    _persist_generations(tmp_path, [5.0, 7.0])  # main=7.0, .bak1=5.0
    _corrupt(tmp_path / "felt_time_state.json")
    loaded, recovered = load_or_recover(tmp_path)
    assert loaded.lived_age_hours == 5.0
    assert recovered is True  # not a clean load of the live file
    assert loaded.replayed is False  # restored from a backup, not rebuilt from logs


def test_corrupt_state_and_bad_bak1_uses_bak2(tmp_path):
    _persist_generations(tmp_path, [3.0, 5.0, 7.0])  # main=7, .bak1=5, .bak2=3
    _corrupt(tmp_path / "felt_time_state.json")
    _corrupt(tmp_path / "felt_time_state.json.bak1")
    loaded, _ = load_or_recover(tmp_path)
    assert loaded.lived_age_hours == 3.0


def test_corrupt_state_walks_to_bak3(tmp_path):
    _persist_generations(tmp_path, [1.0, 3.0, 5.0, 7.0])  # .bak3=1
    for name in ("", ".bak1", ".bak2"):
        _corrupt(tmp_path / f"felt_time_state.json{name}")
    loaded, _ = load_or_recover(tmp_path)
    assert loaded.lived_age_hours == 1.0


def test_corrupt_state_with_all_baks_bad_replays_from_logs(tmp_path):
    _persist_generations(tmp_path, [3.0, 5.0, 7.0])
    for name in ("", ".bak1", ".bak2"):
        _corrupt(tmp_path / f"felt_time_state.json{name}")
    _dream_log(tmp_path)
    loaded, recovered = load_or_recover(tmp_path)
    assert recovered is True
    assert loaded.replayed is True
    assert loaded.lived_age_hours == 0.0
    assert loaded.anchors == {}  # a rebuild stores only arc anchors; the next tick fills the rest (#676 D16)


@pytest.mark.no_base_failure(reason=_LOAD_HOLDS_ON_BASE)
def test_corrupt_state_with_no_baks_and_no_logs_cold_starts(tmp_path):
    _corrupt(tmp_path / "felt_time_state.json")
    loaded, recovered = load_or_recover(tmp_path)
    assert recovered is True
    assert loaded.lived_age_hours == 0.0
    assert loaded.anchors == {}


def test_state_file_with_a_utf8_bom_loads_as_the_live_file(tmp_path):
    """A BOM (an editor's or another OS's write) is not corruption: the live file wins, not an older backup."""
    _persist_generations(tmp_path, [5.0, 7.0])  # main=7.0, .bak1=5.0
    path = tmp_path / "felt_time_state.json"
    path.write_bytes(b"\xef\xbb\xbf" + path.read_bytes())
    loaded, recovered = load_or_recover(tmp_path)
    assert loaded.lived_age_hours == 7.0
    assert recovered is False


def test_corrupt_state_restored_from_a_backup_is_logged(tmp_path, caplog):
    """Falling back to an older copy is not silent: the unusable live file is reported."""
    _persist_generations(tmp_path, [5.0, 7.0])
    _corrupt(tmp_path / "felt_time_state.json")
    with caplog.at_level("WARNING"):
        loaded, _ = load_or_recover(tmp_path)
    assert loaded.lived_age_hours == 5.0
    assert any("felt_time_state.json" in r.getMessage() for r in caplog.records if r.levelname == "WARNING")


def test_corrupt_state_with_no_baks_replays_from_logs(tmp_path):
    _corrupt(tmp_path / "felt_time_state.json")
    _dream_log(tmp_path)
    loaded, recovered = load_or_recover(tmp_path)
    assert recovered is True
    assert loaded.replayed is True
    assert loaded.anchors == {}  # a rebuild stores only arc anchors; the next tick fills the rest (#676 D16)


_WRONG_TYPED = [
    {"lived_age_hours": None},
    {"lived_age_hours": "a lot"},
    {"anchors": {"dream": "not a dict"}},
    {"anchors": [1, 2]},
    {"pressure": "x"},
    {"arc_anchors": [3]},
    {"arc_anchors": "x"},
    {"horizon_pressure": {"week": 5}},
    {"horizon_pressure": [1]},
    {"horizon_pressure": "x"},
    {"anchors": "x"},
    {"anchors": 5},
    {"last_tick_ts": 12345},
    {"weather_baselines": [1]},
    {"first_tick_ts": 7},
    {"last_tick_ts": "garbage"},
    {"first_tick_ts": "garbage"},
    {"lived_age_hours": True},
    {"lived_age_hours": "9"},  # differs from .bak1 (5.0), so accepting the string would fail the test
    {"lived_age_hours": -5.0},
    {"lived_age_hours": 1e999},  # JSON parses this to inf
    {"lived_age_hours": 10**400},  # float() overflows
    {"pressure": {"heartbeats": "a"}},
    {"pressure": {"heartbeats": None}},
    {"horizon_pressure": {"week": {"counters": {"heartbeats": "x"}}}},
    {"horizon_pressure": {"week": {"period_start_ts": 5}}},
    {"arc_anchors": [{"type": "arc", "ts": "2026-05-17T20:00:00+00:00", "label": "t", "source_ref": None}]},
    {"arc_anchors": [{"type": "arc", "ts": "2026-05-17T20:00:00+00:00", "label": "t", "source_ref": 3}]},
    {"anchors": {"dream": {"type": "dream", "ts": 5, "label": "t", "source_ref": "x"}}},
]


@pytest.mark.parametrize("bad", _WRONG_TYPED, ids=lambda b: next(iter(b)) + "=" + repr(next(iter(b.values())))[:12])
def test_wrong_typed_field_is_corrupt_not_a_raise(tmp_path, bad):
    """A parseable file with a wrong-typed field takes the corrupt path: good .bak wins."""
    _persist_generations(tmp_path, [5.0, 7.0])
    data = json.loads((tmp_path / "felt_time_state.json").read_text())
    data.update(bad)
    (tmp_path / "felt_time_state.json").write_text(json.dumps(data))
    loaded, _ = load_or_recover(tmp_path)  # must not raise
    assert loaded.lived_age_hours == 5.0


@pytest.mark.parametrize("exc", [AttributeError, KeyError])
def test_a_bug_in_the_state_builder_raises_not_resets(tmp_path, monkeypatch, exc):
    """A bug inside _state_from_data must not read as "every copy is corrupt".

    If the validator turned it into TypeError, main and every backup would be rejected
    the same way and the loader would replay from lived age 0.0 (the #384 symptom).
    """
    import brain.felt_time.state as state_mod

    _persist_generations(tmp_path, [5.0, 7.0])

    def buggy(_state):
        raise exc("a bug in the builder")

    monkeypatch.setattr(state_mod, "_validate_state", buggy)
    with pytest.raises(exc):
        load_or_recover(tmp_path)


def test_wrong_typed_field_without_baks_falls_back_to_logs_or_cold_start(tmp_path):
    persist(FeltTimeState(lived_age_hours=7.0), tmp_path)
    data = json.loads((tmp_path / "felt_time_state.json").read_text())
    data["lived_age_hours"] = None
    (tmp_path / "felt_time_state.json").write_text(json.dumps(data))
    loaded, recovered = load_or_recover(tmp_path)  # no raise, no logs -> cold start
    assert (loaded.lived_age_hours, recovered) == (0.0, True)
    _dream_log(tmp_path)
    loaded, recovered = load_or_recover(tmp_path)  # with logs -> replay
    assert loaded.replayed is True and recovered is True


@pytest.mark.no_base_failure(reason=_LOAD_HOLDS_ON_BASE)
def test_wrong_typed_field_with_newer_log_row_does_not_raise(tmp_path):
    """The regression the #384 fix would otherwise introduce: before it, a newer log
    row sent a parseable-but-wrong-typed file to replay; the fix removed that bypass,
    so this must not raise on load."""
    persist(FeltTimeState(lived_age_hours=7.0, last_tick_ts="2026-05-17T20:00:00+00:00"), tmp_path)
    data = json.loads((tmp_path / "felt_time_state.json").read_text())
    data["lived_age_hours"] = None
    (tmp_path / "felt_time_state.json").write_text(json.dumps(data))
    _dream_log(tmp_path)
    loaded, recovered = load_or_recover(tmp_path)
    assert recovered is True and loaded.lived_age_hours == 0.0


@pytest.mark.no_base_failure(reason=_LOAD_HOLDS_ON_BASE)
def test_corrupt_paths_write_nothing(tmp_path):
    """C13 extended: the .bak walk and the replay fallback are read-only. Every file,
    including the corrupt ones and the backups, is byte-identical afterwards."""
    from brain.felt_time import FeltTime
    from brain.felt_time.tool import felt_time_now

    _persist_generations(tmp_path, [3.0, 5.0, 7.0])
    _corrupt(tmp_path / "felt_time_state.json")
    _corrupt(tmp_path / "felt_time_state.json.bak1")
    _dream_log(tmp_path)

    def snapshot():
        return {p.name: p.read_bytes() for p in sorted(tmp_path.iterdir())}

    before = snapshot()
    load_or_recover(tmp_path)
    FeltTime(persona_dir=tmp_path).get_state()
    felt_time_now(persona_dir=tmp_path)
    assert snapshot() == before


def test_newest_good_backup_wins_over_older_ones(tmp_path):
    _persist_generations(tmp_path, [3.0, 5.0, 7.0])  # main=7, .bak1=5, .bak2=3 (both baks good)
    _corrupt(tmp_path / "felt_time_state.json")
    loaded, _ = load_or_recover(tmp_path)
    assert loaded.lived_age_hours == 5.0  # .bak1 before .bak2


def test_non_object_json_state_is_corrupt(tmp_path):
    _persist_generations(tmp_path, [5.0, 7.0])
    (tmp_path / "felt_time_state.json").write_text("[1, 2, 3]")
    loaded, _ = load_or_recover(tmp_path)
    assert loaded.lived_age_hours == 5.0


@pytest.mark.no_base_failure(reason="test-only change: one new case (the shared deep marker and fixture, tests/deep_nesting.py); the product code is the same")
@pytest.mark.parametrize("nested", ["[" * 100000, DEEP_MARKER], ids=["deep-nesting", "too-deep-to-load"])
def test_deeply_nested_json_state_is_corrupt_not_a_raise(tmp_path, nested, deep_is_unloadable):
    # an unclosed run raises RecursionError on a small stack and JSONDecodeError on a large one; the marker raises RecursionError on every stack
    _persist_generations(tmp_path, [5.0, 7.0])
    (tmp_path / "felt_time_state.json").write_text(nested)
    loaded, _ = load_or_recover(tmp_path)
    assert loaded.lived_age_hours == 5.0


@pytest.mark.no_base_failure(reason=_LOAD_HOLDS_ON_BASE)
def test_tolerant_reader_still_loads_unknown_and_missing_fields(tmp_path):
    """#286 tolerance preserved by the stricter validation: unknown extra keys load, missing optional keys default."""
    persist(FeltTimeState(lived_age_hours=4.0, last_tick_ts="2026-05-17T20:00:00+00:00"), tmp_path)
    path = tmp_path / "felt_time_state.json"
    data = json.loads(path.read_text())
    data["field_from_a_newer_brain"] = {"x": 1}
    data.pop("horizon_pressure")
    data.pop("first_tick_ts")
    data["anchors"] = {
        "dream": {
            "type": "dream",
            "ts": "2026-05-17T19:00:00Z",
            "label": "l",
            "source_ref": "d:1",
            "future_key": 1,
        }
    }
    path.write_text(json.dumps(data))
    loaded, recovered = load_or_recover(tmp_path)
    assert recovered is False
    assert loaded.lived_age_hours == 4.0
    assert loaded.anchors["dream"].event_type == ""


# ---------------------------------------------------------------------------
# Missing state file: same read-only backup walk (the save-time rotation window)
# ---------------------------------------------------------------------------


def test_missing_state_uses_good_bak1(tmp_path):
    """save_with_backup renames live -> .bak1 before the new file lands, so a reader in
    that window finds no main file and a good .bak1."""
    _persist_generations(tmp_path, [5.0, 7.0])  # main=7, .bak1=5
    (tmp_path / "felt_time_state.json").unlink()
    _dream_log(tmp_path)  # logs exist too: the backup must still win over replay
    loaded, recovered = load_or_recover(tmp_path)
    assert loaded.lived_age_hours == 5.0
    assert recovered is True
    assert loaded.replayed is False


def test_missing_state_walks_past_a_bad_bak1(tmp_path):
    _persist_generations(tmp_path, [3.0, 5.0, 7.0])
    (tmp_path / "felt_time_state.json").unlink()
    _corrupt(tmp_path / "felt_time_state.json.bak1")
    loaded, _ = load_or_recover(tmp_path)
    assert loaded.lived_age_hours == 3.0


@pytest.mark.no_base_failure(reason=_LOAD_HOLDS_ON_BASE)
def test_missing_state_with_all_baks_bad_replays_from_logs(tmp_path):
    _persist_generations(tmp_path, [3.0, 5.0, 7.0])
    (tmp_path / "felt_time_state.json").unlink()
    _corrupt(tmp_path / "felt_time_state.json.bak1")
    _corrupt(tmp_path / "felt_time_state.json.bak2")
    _dream_log(tmp_path)
    loaded, recovered = load_or_recover(tmp_path)
    assert recovered is True and loaded.replayed is True
    assert loaded.lived_age_hours == 0.0
    assert loaded.anchors == {}  # a rebuild stores only arc anchors; the next tick fills the rest (#676 D16)


@pytest.mark.no_base_failure(reason=_LOAD_HOLDS_ON_BASE)
def test_brand_new_persona_without_backups_is_unchanged(tmp_path):
    loaded, recovered = load_or_recover(tmp_path)  # nothing at all
    assert (loaded.lived_age_hours, recovered, loaded.replayed) == (0.0, True, False)
    _dream_log(tmp_path)  # logs but no state and no backups: replay, as before
    loaded, recovered = load_or_recover(tmp_path)
    assert recovered is True and loaded.replayed is True
    assert loaded.anchors == {}  # a rebuild stores only arc anchors; the next tick fills the rest (#676 D16)


@pytest.mark.no_base_failure(reason=_LOAD_HOLDS_ON_BASE)
def test_missing_state_walk_writes_nothing(tmp_path):
    from brain.felt_time import FeltTime
    from brain.felt_time.tool import felt_time_now

    _persist_generations(tmp_path, [5.0, 7.0])
    (tmp_path / "felt_time_state.json").unlink()

    def snapshot():
        return {p.name: p.read_bytes() for p in sorted(tmp_path.iterdir())}

    before = snapshot()
    load_or_recover(tmp_path)
    FeltTime(persona_dir=tmp_path).get_state()
    felt_time_now(persona_dir=tmp_path)
    assert snapshot() == before
    assert not (tmp_path / "felt_time_state.json").exists()


def test_weather_shift_is_not_an_anchor_type():
    """#785: the weather-shift anchor never fired, so it is gone everywhere an anchor type is named."""
    from brain.felt_time.anchors import _SOURCES
    from brain.felt_time.state import ANCHOR_TYPES
    from brain.tools.schemas import SCHEMAS

    assert "weather_shift" not in ANCHOR_TYPES
    assert all(src.filename != "weather_shifts.log.jsonl" for src in _SOURCES.values())  # #676: the one source map
    assert "weather_shift" not in _SOURCES
    enum = SCHEMAS["pressure_since"]["parameters"]["properties"]["anchor_type"]["enum"]
    assert "weather_shift" not in enum
    assert "weather_shift" not in SCHEMAS["felt_time_now"]["description"]
