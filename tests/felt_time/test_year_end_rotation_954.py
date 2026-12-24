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


def _rotate(persona: Path, when: datetime) -> tuple[list[str], bool]:
    """Rotate at ``when`` with one soul moment from the last evening of 2026: what felt time sees, and if it is archived."""
    row = {"ts": "2026-12-31T22:00:00+00:00", "candidate_id": "c1", "candidate_text": "a promise kept",
           "decision": "accept", "crystallization_id": "k1", "dry_run": False}
    append_jsonl(persona / "soul_audit.jsonl", row)
    _run_log_rotation_tick(persona, _Bus(), now=when)
    assert [r["candidate_id"] for r in iter_audit_full(persona)] == ["c1"], "the full history has it either way"
    seen = [a.type for a in scan_since(persona, "2026-12-31T21:00:00+00:00")]
    return seen, (persona / "soul_audit.2026.jsonl.gz").exists()


@pytest.mark.parametrize("when", [datetime(2027, 1, 1, 1, tzinfo=UTC), datetime(2027, 1, 7, 23, 59, tzinfo=UTC)])
def test_a_soul_moment_from_the_last_evening_of_the_year_is_still_seen_in_january(tmp_path: Path, when: datetime) -> None:
    assert _rotate(tmp_path, when) == (["soul"], False)


@pytest.mark.no_base_failure(reason="the year was archived before #954 too; this holds that it still is, a week later")
def test_the_old_year_moves_into_its_archive_on_8_january(tmp_path: Path) -> None:
    assert _rotate(tmp_path, datetime(2027, 1, 8, tzinfo=UTC)) == ([], True)
