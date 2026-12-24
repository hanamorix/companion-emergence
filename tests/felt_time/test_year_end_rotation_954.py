"""#954: last year's audit rows stay in the live file for the first week of January, so whoever reads only that file has
seen the rows of late December before they move into the archive. Driven through the supervisor's real rotation tick."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest

from brain.bridge.supervisor import _run_log_rotation_tick
from brain.felt_time.anchors import scan_since
from brain.health.json_io import append_jsonl
from brain.soul.audit import iter_audit_full


class _Bus:
    def publish(self, event: dict) -> None:
        pass


@pytest.mark.parametrize(
    ("when", "archived"),
    [(datetime(2026, 12, 31, 23, tzinfo=UTC), False), (datetime(2027, 1, 1, 1, tzinfo=UTC), False),
     (datetime(2027, 1, 7, 23, 59, tzinfo=UTC), False), (datetime(2027, 1, 8, tzinfo=UTC), True)],
)
def test_a_soul_moment_from_the_last_evening_of_the_year_is_still_seen_in_january(
    tmp_path: Path, when: datetime, archived: bool
) -> None:
    row = {"ts": "2026-12-31T22:00:00+00:00", "candidate_id": "c1", "candidate_text": "a promise kept",
           "decision": "accept", "crystallization_id": "k1", "dry_run": False}
    append_jsonl(tmp_path / "soul_audit.jsonl", row)
    _run_log_rotation_tick(tmp_path, _Bus(), now=when)
    seen = scan_since(tmp_path, "2026-12-31T21:00:00+00:00")
    assert [a.type for a in seen] == ([] if archived else ["soul"])
    assert (tmp_path / "soul_audit.2026.jsonl.gz").exists() is archived
    assert [r["candidate_id"] for r in iter_audit_full(tmp_path)] == ["c1"], "the full history has it either way"
