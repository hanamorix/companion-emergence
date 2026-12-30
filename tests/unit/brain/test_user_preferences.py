"""Tests for brain.user_preferences — GUI-surfaceable cadence file."""

from __future__ import annotations

from pathlib import Path

import pytest

from brain.cli import offer_dry_run_repairs
from brain.engines.heartbeat import HeartbeatConfig
from brain.health.json_io import DryRunReads
from brain.user_preferences import (
    DEFAULT_DREAM_EVERY_HOURS,
    UserPreferences,
    read_raw_keys,
)
from tests.home_support import home_is_tmp_path  # noqa: F401  (a fixture, used by name)

pytestmark = pytest.mark.usefixtures("home_is_tmp_path")  # a heal applies 5.1's root order: the test's files are under the data home

# ---- Task 9: json_io HEAL wiring ----


def test_user_preferences_load_corrupt_file_quarantines_and_resets(tmp_path: Path, caplog) -> None:
    """Corrupt JSON → defaults returned, no damaged copy kept until a persona folder is passed; the public `load` returns the defaults too and
    logs the anomaly."""
    path = tmp_path / "user_preferences.json"
    path.write_text("{not json at all", encoding="utf-8")

    prefs, anomaly = UserPreferences.load_with_anomaly(path)

    assert prefs.dream_every_hours == DEFAULT_DREAM_EVERY_HOURS
    assert anomaly is not None
    assert anomaly.kind == "json_parse_error"
    # no persona folder is passed yet (#838 5.1): nothing is kept aside, and nothing beside the file
    assert not list(tmp_path.glob("user_preferences.json.corrupt-*")) and not (tmp_path / "damaged_files").exists()

    public = tmp_path / "public" / "user_preferences.json"
    public.parent.mkdir()
    public.write_text("{not json", encoding="utf-8")
    with caplog.at_level("WARNING"):
        loaded = UserPreferences.load(public)
    assert loaded.dream_every_hours == DEFAULT_DREAM_EVERY_HOURS
    assert any("UserPreferences anomaly detected" in r.getMessage() for r in caplog.records)


def test_user_preferences_load_corrupt_file_restores_from_bak(tmp_path: Path) -> None:
    """Valid .bak1 + corrupt live file → .bak1 content returned."""
    path = tmp_path / "user_preferences.json"
    bak1 = tmp_path / "user_preferences.json.bak1"
    bak1.write_text('{"dream_every_hours": 8.0}\n', encoding="utf-8")
    path.write_text("{corrupt", encoding="utf-8")

    prefs, anomaly = UserPreferences.load_with_anomaly(path)

    assert prefs.dream_every_hours == 8.0
    assert anomaly is not None
    assert "bak1" in anomaly.action


def test_load_missing_file_returns_defaults(tmp_path: Path) -> None:
    prefs = UserPreferences.load(tmp_path / "nope.json")
    assert prefs.dream_every_hours == DEFAULT_DREAM_EVERY_HOURS


def test_load_well_formed_file(tmp_path: Path) -> None:
    path = tmp_path / "user_preferences.json"
    path.write_text('{"dream_every_hours": 12.0}\n', encoding="utf-8")
    prefs = UserPreferences.load(path)
    assert prefs.dream_every_hours == 12.0


def test_load_non_object_payload_returns_defaults(tmp_path: Path) -> None:
    path = tmp_path / "user_preferences.json"
    path.write_text("[1, 2, 3]", encoding="utf-8")
    prefs = UserPreferences.load(path)
    assert prefs.dream_every_hours == DEFAULT_DREAM_EVERY_HOURS


def test_load_wrong_field_type_returns_defaults(tmp_path: Path) -> None:
    path = tmp_path / "user_preferences.json"
    path.write_text('{"dream_every_hours": "not-a-number"}', encoding="utf-8")
    prefs = UserPreferences.load(path)
    assert prefs.dream_every_hours == DEFAULT_DREAM_EVERY_HOURS


def test_save_round_trip(tmp_path: Path) -> None:
    path = tmp_path / "user_preferences.json"
    UserPreferences(dream_every_hours=8.0).save(path)
    assert UserPreferences.load(path).dream_every_hours == 8.0


def test_save_is_atomic(tmp_path: Path) -> None:
    path = tmp_path / "user_preferences.json"
    UserPreferences(dream_every_hours=12.0).save(path)
    assert path.exists()
    assert not list(path.parent.glob("*.new"))  # no per-save temp file left behind


# ---- read_raw_keys ----


def test_read_raw_keys_missing_file(tmp_path: Path) -> None:
    assert read_raw_keys(tmp_path / "missing.json") == set()


def test_read_raw_keys_returns_present_keys(tmp_path: Path) -> None:
    path = tmp_path / "user_preferences.json"
    path.write_text('{"dream_every_hours": 8.0, "future_field": 1}', encoding="utf-8")
    assert read_raw_keys(path) == {"dream_every_hours", "future_field"}


def test_read_raw_keys_corrupt_json_returns_empty(tmp_path: Path) -> None:
    path = tmp_path / "user_preferences.json"
    path.write_text("not json", encoding="utf-8")
    assert read_raw_keys(path) == set()


def test_a_dry_run_reads_an_unreadable_file_as_the_real_read_does(tmp_path: Path, capsys) -> None:
    path = tmp_path / "user_preferences.json"
    path.mkdir()  # an I/O fault, not damage
    path.with_name("user_preferences.json.bak1").write_text('{"dream_every_hours": 99}', encoding="utf-8")
    config = tmp_path / "heartbeat_config.json"
    reads = DryRunReads(tmp_path)

    dry = HeartbeatConfig.load(config, dry_reads=reads, persona_dir=tmp_path)

    assert [(found.state, found.copy) for found in reads.damaged] == [("unreadable", None)]
    offer_dry_run_repairs(reads, tmp_path, ask=False)
    assert "user_preferences.json: could not be read" in capsys.readouterr().err
    real = HeartbeatConfig.load(config, persona_dir=tmp_path)
    assert dry.dream_every_hours == real.dream_every_hours == DEFAULT_DREAM_EVERY_HOURS


def test_read_raw_keys_non_object_returns_empty(tmp_path: Path) -> None:
    path = tmp_path / "user_preferences.json"
    path.write_text("[1, 2, 3]", encoding="utf-8")
    assert read_raw_keys(path) == set()
