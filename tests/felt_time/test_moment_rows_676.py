"""Moments with their log rows, for the arcs pass (#676: C5, C7)."""

from __future__ import annotations

import json
import os
from datetime import UTC, datetime
from pathlib import Path

import pytest

from brain.felt_time.anchors import _parse_ts, extract_all, extract_moments_with_rows
from brain.growth.log import GrowthLogEvent, append_growth_event
from brain.soul.audit import append_audit_entry
from brain.soul.review import Decision

_AT = datetime(2026, 12, 20, 10, 0, tzinfo=UTC)


def _growth(persona: Path, type_: str, name: str) -> None:
    append_growth_event(
        persona / "emotion_growth.log.jsonl", GrowthLogEvent(_AT, type_, name, "d", None, "r", ("g1",), 0.9, None)
    )


def _soul(persona: Path, cid: str, *, crystallization_id: str | None, dry_run: bool) -> None:
    append_audit_entry(
        persona,
        Decision(candidate_id=cid, decision="accept", confidence=8, reasoning="r"),
        {"text": f"the kitchen light {cid}"},
        ["s1"],
        "calm",
        crystallization_id=crystallization_id,
        dry_run=dry_run,
    )


def test_only_counting_rows_become_moments_and_an_arc_never_does(tmp_path: Path) -> None:
    _growth(tmp_path, "emotion_added", "tenderness")
    _growth(tmp_path, "arc_pruned_by_brain", "old")
    _soul(tmp_path, "real", crystallization_id="cr1", dry_run=False)
    _soul(tmp_path, "deferred", crystallization_id=None, dry_run=False)
    _soul(tmp_path, "trial", crystallization_id="cr2", dry_run=True)
    arc = {"event": "arc_opened", "arc_id": "a", "title": "tea", "ts_iso": _AT.isoformat()}
    (tmp_path / "arcs.log.jsonl").write_text(json.dumps(arc) + "\n", encoding="utf-8")

    moments = extract_moments_with_rows(tmp_path)

    assert [(a.type, a.label) for a, _ in moments] == [("growth", "tenderness"), ("soul", "the kitchen light real")]
    assert [row.get("evidence_memory_ids") or row.get("related_memories") for _, row in moments] == [["g1"], ["s1"]]


def test_a_corrupt_line_does_not_shift_a_moment_onto_another_row(tmp_path: Path) -> None:
    lines = ["{broken"]
    for i, stamp in enumerate(["2026-12-20T12:00:00Z", "2026-12-20T11:00:00+00:00", "not a time"]):
        lines.append(json.dumps({"timestamp": stamp, "seed_id": f"m{i}", "dream_id": f"d{i}"}))
    (tmp_path / "dreams.log.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")

    moments = extract_moments_with_rows(tmp_path)

    assert [a for a, _ in moments] == extract_all(tmp_path)
    assert [(a.source_ref, row["seed_id"]) for a, row in moments] == [("dreams.log.jsonl:2", "m1"), ("dreams.log.jsonl:1", "m0")]


@pytest.mark.skipif(os.name == "nt" or (hasattr(os, "geteuid") and os.geteuid() == 0), reason="needs a file mode that denies the owner")
def test_an_unreadable_log_raises_instead_of_reading_as_empty(tmp_path: Path) -> None:
    log = tmp_path / "dreams.log.jsonl"
    log.write_text("{}\n", encoding="utf-8")
    log.chmod(0)
    try:
        with pytest.raises(OSError):
            extract_moments_with_rows(tmp_path)
    finally:
        log.chmod(0o600)


def test_a_time_outside_the_calendar_in_utc_is_a_damaged_row_not_a_crash() -> None:
    assert _parse_ts("0001-01-01T00:00:00+14:00") is None
