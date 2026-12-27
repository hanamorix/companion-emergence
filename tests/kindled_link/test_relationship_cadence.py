import json
from datetime import UTC, datetime, timedelta

import pytest

from brain.kindled_link.relationship import (
    load_reflection_cadence,
    reflection_is_due,
    save_reflection_cadence,
)

NOW = datetime(2026, 6, 20, 12, 0, tzinfo=UTC)
LATER = NOW + timedelta(hours=1)


def _write_raw(persona_dir, content: dict) -> None:
    path = persona_dir / "kindled_link" / "relationship_cadence.json"
    path.parent.mkdir()
    path.write_text(json.dumps(content), encoding="utf-8")


def test_due_when_never_run(tmp_path):
    assert reflection_is_due(tmp_path, "a", NOW) is True


def test_not_due_right_after_run(tmp_path):
    save_reflection_cadence(tmp_path, "a", NOW)
    assert reflection_is_due(tmp_path, "a", LATER) is False


def test_due_after_interval(tmp_path):
    save_reflection_cadence(tmp_path, "a", NOW)
    assert reflection_is_due(tmp_path, "a", NOW + timedelta(hours=25)) is True


def test_each_peer_has_its_own_schedule(tmp_path):
    save_reflection_cadence(tmp_path, "a", NOW)
    assert reflection_is_due(tmp_path, "b", LATER) is True
    save_reflection_cadence(tmp_path, "b", LATER)
    after = NOW + timedelta(hours=24)
    assert (reflection_is_due(tmp_path, "a", after), reflection_is_due(tmp_path, "b", after)) == (True, False)


def test_a_file_from_before_peers_had_their_own_schedule_counts_for_every_peer(tmp_path):
    _write_raw(tmp_path, {"last_run": NOW.isoformat()})
    assert not reflection_is_due(tmp_path, "a", LATER) and not reflection_is_due(tmp_path, "b", LATER)
    # Once one peer has its own time, the shared one no longer holds the others back.
    save_reflection_cadence(tmp_path, "a", LATER)
    assert reflection_is_due(tmp_path, "b", LATER) is True


@pytest.mark.parametrize("peers", [None, [], "x", {"a": 5}, {"a": "not a time"}])
def test_a_damaged_schedule_reads_as_due_and_is_replaced(tmp_path, peers):
    _write_raw(tmp_path, {"peers": peers})
    assert reflection_is_due(tmp_path, "a", NOW) is True
    save_reflection_cadence(tmp_path, "a", NOW)
    assert reflection_is_due(tmp_path, "a", LATER) is False


def test_an_older_brain_still_finds_the_last_run(tmp_path):
    save_reflection_cadence(tmp_path, "a", NOW)
    assert load_reflection_cadence(tmp_path)["last_run"] == NOW.isoformat()
