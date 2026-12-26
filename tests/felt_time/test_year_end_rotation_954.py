"""#954: the yearly rotation moves last year's soul rows into an archive whether felt time has read them or not, so the
moment readers read the archives too. Driven through the supervisor's real rotation tick."""

from __future__ import annotations

import gzip
from datetime import UTC, datetime
from pathlib import Path

import pytest

from brain.bridge.supervisor import _run_log_rotation_tick
from brain.felt_time import FeltTime, TickContext
from brain.felt_time.anchors import extract_all, scan_since
from brain.felt_time.lived_age import IntensityDrivers
from brain.health.json_io import append_jsonl, read_jsonl


class _Bus:
    def publish(self, event: dict) -> None:
        pass


def _soul(persona: Path, ts: str, text: str) -> None:
    append_jsonl(persona / "soul_audit.jsonl", {
        "ts": ts, "candidate_id": text, "candidate_text": text, "decision": "accept", "crystallization_id": text, "dry_run": False,
    })


def _rotate(persona: Path, when: datetime) -> None:
    _run_log_rotation_tick(persona, _Bus(), now=when)


def _labels(persona: Path) -> list[str]:
    return [a.label for a in extract_all(persona) if a.type == "soul"]


@pytest.mark.parametrize("when", [datetime(2027, 1, 1, 1, tzinfo=UTC), datetime(2027, 1, 20, tzinfo=UTC), datetime(2028, 3, 1, tzinfo=UTC)])
def test_a_soul_moment_nobody_read_before_the_rotation_is_still_seen(tmp_path: Path, when: datetime) -> None:
    """The app was closed minutes after the row was written and opened again days, weeks or a year later: the rotation
    runs on the first pass, felt time only after it."""
    _soul(tmp_path, "2026-12-31T23:58:00+00:00", "a promise kept")
    _rotate(tmp_path, when)
    assert read_jsonl(tmp_path / "soul_audit.jsonl") == [], "the rotation has moved it"
    (seen,) = scan_since(tmp_path, "2026-12-31T21:00:00+00:00")
    assert (seen.type, seen.label, seen.source_ref) == ("soul", "a promise kept", "soul_audit.2026.jsonl.gz:1")
    assert scan_since(tmp_path, "2026-12-31T23:58:00+00:00") == [], "and it is new only once"


def test_every_year_is_read_oldest_first(tmp_path: Path) -> None:
    for year in (2025, 2026, 2027):
        _soul(tmp_path, f"{year}-06-01T10:00:00+00:00", str(year))
    _rotate(tmp_path, datetime(2027, 6, 2, tzinfo=UTC))
    assert _labels(tmp_path) == ["2025", "2026", "2027"]


def test_a_damaged_archive_costs_only_its_own_rows(tmp_path: Path) -> None:
    """An archive never heals, so an error here would stop felt time for good."""
    _soul(tmp_path, "2025-06-01T10:00:00+00:00", "older")
    _rotate(tmp_path, datetime(2027, 1, 1, 1, tzinfo=UTC))
    _soul(tmp_path, "2027-01-01T10:00:00+00:00", "new year")
    (tmp_path / "soul_audit.2026.jsonl.gz").write_bytes(gzip.compress(b'{"ts": "2026-06-01T10:00:00+00:00"}\n')[:-9])
    (tmp_path / "soul_audit.2024.jsonl.gz").write_bytes(b"not gzip")
    assert _labels(tmp_path) == ["older", "new year"]


def test_the_first_tick_of_the_year_takes_a_moment_the_rotation_moved_before_it(tmp_path: Path) -> None:
    def tick(now_iso: str) -> None:
        FeltTime(persona_dir=tmp_path).tick(TickContext(
            now_iso=now_iso, heartbeats_in_tick=1, chat_turns_in_tick=0, reflex_firings_in_tick=0,
            wall_clock_s_in_tick=900.0, drivers=IntensityDrivers(),
        ))

    tick("2026-12-31T23:50:00+00:00")
    _soul(tmp_path, "2026-12-31T23:58:00+00:00", "a promise kept")
    _rotate(tmp_path, datetime(2027, 1, 20, tzinfo=UTC))
    tick("2027-01-20T00:05:00+00:00")
    assert FeltTime(persona_dir=tmp_path).get_state().anchors["soul"].label == "a promise kept"
