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


@pytest.mark.parametrize("read_before", [True, False])
def test_a_soul_moment_of_new_years_eve_opens_one_arc(tmp_path: Path, read_before: bool) -> None:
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
    assert [a.title for a in _open(tmp_path)] == ["a promise kept"]
