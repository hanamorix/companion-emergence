"""#676 C15: the read-only stretch replay script, on a temp persona with known rows."""

from __future__ import annotations

import gzip
import importlib.util
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

_SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "felt_time_stretch_replay.py"


def _load():
    spec = importlib.util.spec_from_file_location("felt_time_stretch_replay", _SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _write(p: Path, name: str, rows: list[dict]) -> None:
    (p / name).write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def test_the_replay_counts_rows_twice_and_reports_stretches_from_known_rows(tmp_path):
    """C15 `--self-test` equivalent: exact numbers for known rows, counts only, and the persona
    dir is left byte-for-byte as it was (read-only)."""
    t0 = datetime(2026, 9, 1, tzinfo=UTC)
    _write(tmp_path, "dreams.log.jsonl", [
        {"timestamp": (t0 + timedelta(hours=10)).isoformat().replace("+00:00", "Z"), "dream_id": "a"},
        {"timestamp": "not a time", "dream_id": "b"},
    ])
    _write(tmp_path, "emotion_growth.log.jsonl", [
        {"timestamp": (t0 + timedelta(hours=30)).isoformat(), "type": "emotion_added", "name": "x"},
        {"timestamp": (t0 + timedelta(hours=31)).isoformat(), "type": "arc_pruned_by_brain", "name": "y"},
    ])
    _write(tmp_path, "soul_audit.jsonl", [
        {"ts": (t0 + timedelta(hours=30, minutes=5)).isoformat(), "crystallization_id": "c", "dry_run": False, "candidate_text": "t"},
        {"ts": (t0 + timedelta(hours=40)).isoformat(), "crystallization_id": "d", "dry_run": True, "candidate_text": "t"},
    ])
    _write(tmp_path, "chat_turns.log.jsonl", [{"ts": (t0 + timedelta(hours=h)).isoformat(), "turns": 1} for h in range(0, 50, 10)])
    before = {f.name: f.read_bytes() for f in tmp_path.iterdir()}

    out = _load().report(tmp_path, now=t0 + timedelta(hours=50))

    assert out["rows_via_felt_time"] == out["rows_independent_count"] == {"dream": 1, "growth": 1, "soul": 1}
    # restarts at +10 h (first fill) and +30 h (growth; the soul row 5 min later lands in the same tick)
    assert out["restarts"] == 2
    assert (out["stretch_hours_median"], out["stretch_hours_max"]) == (20.0, 20.0)
    assert out["restarts_per_week"] == round(2 / (40 / 168), 2)
    assert out["heartbeat_scale_estimate"] == 1.0
    assert out["tag_share_estimate"] == {"quiet": 1.0, "steady": 0.0, "dense": 0.0}
    assert {f.name: f.read_bytes() for f in tmp_path.iterdir()} == before
    assert "arc" in out["notes"] and "not counted" in out["notes"]


def test_the_independent_count_does_not_use_the_parser_under_test(tmp_path, monkeypatch):
    """The cross-check must not share felt time's parser (stage-6 review): with that parser
    broken, the independent count still finds the rows."""
    mod = _load()
    _write(tmp_path, "emotion_growth.log.jsonl", [{"timestamp": "2026-09-01T08:00:00Z", "type": "emotion_added", "name": "x"}])
    monkeypatch.setattr(mod, "_parse_ts", lambda _t: None)
    assert mod.independent_counts(tmp_path)["growth"] == 1


def test_the_independent_count_reads_the_year_archives_like_felt_time(tmp_path):
    """#954: felt time reads a year the rotation has archived, so the cross-check does too."""
    row = {"ts": "2026-12-31T23:58:00+00:00", "crystallization_id": "c", "dry_run": False, "candidate_text": "t"}
    (tmp_path / "soul_audit.2026.jsonl.gz").write_bytes(gzip.compress((json.dumps(row) + "\n").encode()))
    _write(tmp_path, "soul_audit.jsonl", [{**row, "ts": "2027-01-02T08:00:00+00:00"}])
    out = _load().report(tmp_path, now=datetime(2027, 1, 3, tzinfo=UTC))
    assert (out["rows_via_felt_time"]["soul"], out["rows_independent_count"]["soul"]) == (2, 2)
