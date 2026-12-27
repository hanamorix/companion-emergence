"""#676 with #954: the arcs pass opens one arc from a soul moment, whether the yearly rotation moved its row before the
pass read it or after."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest

import brain.bridge.supervisor as sup
from brain.felt_time.state import FeltTimeState, persist
from brain.health.json_io import append_jsonl
from brain.narrative_memory.state import ArcsState, save_state
from tests.bridge.test_narrative_pass_moments_676 import _arcs_pass, _memory, _open


class _Bus:
    def publish(self, event: dict) -> None:
        pass


def _arcs_over_new_year(tmp_path: Path, *, read_before: bool) -> list[str]:
    persist(FeltTimeState(lived_age_hours=100.0, last_tick_ts="2025-12-31T20:00:00+00:00"), tmp_path)
    save_state(tmp_path, ArcsState(last_pass_ts_iso="2025-12-31T20:00:00+00:00", anchor_cursor_iso="2025-12-31T20:00:00+00:00"))
    append_jsonl(tmp_path / "soul_audit.jsonl", {
        "ts": "2025-12-31T23:58:00+00:00", "candidate_id": "c", "related_memory_ids": [_memory(tmp_path)], "candidate_text": "a promise kept",
        "decision": "accept", "crystallization_id": "k", "dry_run": False,
    })
    if read_before:
        _arcs_pass(tmp_path)
    sup._run_log_rotation_tick(tmp_path, _Bus(), now=datetime(2026, 1, 20, tzinfo=UTC))
    assert (tmp_path / "soul_audit.2025.jsonl.gz").exists()
    _arcs_pass(tmp_path)
    _arcs_pass(tmp_path)
    return [a.title for a in _open(tmp_path)]


def test_a_soul_moment_the_rotation_moved_first_still_opens_its_arc(tmp_path: Path) -> None:
    assert _arcs_over_new_year(tmp_path, read_before=False) == ["a promise kept"]


@pytest.mark.no_base_failure(reason="guards the archive read of #954: a moment read before the rotation opens no second arc")
def test_a_soul_moment_read_before_the_rotation_opens_no_second_arc(tmp_path: Path) -> None:
    assert _arcs_over_new_year(tmp_path, read_before=True) == ["a promise kept"]
