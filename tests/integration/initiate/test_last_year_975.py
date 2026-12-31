"""#975: a new year does not make her forget the old one. Readers of the audit logs also read the yearly archives their
question reaches into. Driven through the supervisor's real rotation tick."""

from __future__ import annotations

import gzip
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from brain.bridge.feed import build_outreach_entries, build_soul_entries
from brain.health.json_io import append_jsonl, read_jsonl, write_jsonl
from brain.initiate.ambient import build_outbound_recall_block
from brain.initiate.audit import read_recent_audit
from brain.initiate.gates import check_send_allowed, count_recent_sends
from brain.initiate.review import _build_send_history
from brain.initiate.tools import recall_initiate_audit
from brain.initiate.user_pattern import _compute_ignore_streak_bounded
from tests.integration.initiate.test_late_answers_935 import _rotate, _row, _states

_NEW_YEAR = datetime(2027, 1, 1, 1, tzinfo=UTC)
_EVENING = "2026-12-31T23:00:00+00:00"


def _log(persona: Path, *rows: dict[str, Any]) -> None:
    for row in rows:
        append_jsonl(persona / "initiate_audit.jsonl", row)


def _ids(persona: Path, window_hours: float, now: datetime = _NEW_YEAR) -> list[str]:
    return [r.audit_id for r in read_recent_audit(persona, window_hours=window_hours, now=now)]


def test_a_message_she_sent_two_hours_ago_still_counts_in_the_new_year(tmp_path: Path) -> None:
    _log(tmp_path, _row("ia_1", "send_notify", _states("delivered", "replied_explicit"), ts=_EVENING))
    _rotate(tmp_path)
    assert read_jsonl(tmp_path / "initiate_audit.jsonl") == [], "answered, so the rotation archived it"
    assert count_recent_sends(tmp_path, urgency="notify", window_hours=24, now=_NEW_YEAR) == 1
    allowed = check_send_allowed(tmp_path, urgency="notify", now=_NEW_YEAR, blackout_start_hour=0, blackout_end_hour=0)
    assert allowed == (False, "notify_min_gap_not_met")
    assert [h["ts"] for h in _build_send_history(tmp_path, _NEW_YEAR)] == [_EVENING]
    assert "replied_explicit" in (build_outbound_recall_block(tmp_path, now=_NEW_YEAR) or "")


def test_rows_from_the_archive_and_the_live_log_come_in_the_order_they_happened(tmp_path: Path) -> None:
    _log(
        tmp_path,
        _row("waits", "send_quiet", _states("delivered"), ts="2026-12-29T10:00:00+00:00"),  # stays live (#935)
        _row("held", "hold", None, ts="2026-12-30T10:00:00+00:00"),
        _row("new", "hold", None, ts="2027-01-01T00:10:00+00:00"),
    )
    _rotate(tmp_path)
    assert _ids(tmp_path, 24 * 7) == ["waits", "held", "new"]
    assert _ids(tmp_path, 24 * 2) == ["held", "new"], "the window still holds inside an archive"


def test_her_recall_of_everything_reaches_back_over_the_years(tmp_path: Path) -> None:
    _log(tmp_path, *(_row(str(y), "hold", None, ts=f"{y}-06-01T10:00:00+00:00") for y in (2024, 2025, 2026)))
    _rotate(tmp_path)
    assert [line[:4] for line in recall_initiate_audit(tmp_path, window="all").splitlines()] == ["2024", "2025", "2026"]


def test_messages_dismissed_last_year_are_still_messages_dismissed(tmp_path: Path) -> None:
    day = datetime(2026, 12, 20, tzinfo=UTC)
    states = ("dismissed", "replied_explicit", "dismissed", "dismissed", "dismissed")
    _log(tmp_path, *(
        _row(str(i), "send_notify", _states("delivered", s), ts=(day + timedelta(days=i)).isoformat()) for i, s in enumerate(states)
    ))
    before = _compute_ignore_streak_bounded(tmp_path)
    _rotate(tmp_path)
    assert (before, _compute_ignore_streak_bounded(tmp_path)) == (3, 3)


def test_the_feed_keeps_last_years_entries_until_this_years_fill_it(tmp_path: Path) -> None:
    def soul(ts: str) -> dict[str, Any]:
        return {"ts": ts, "crystallization_id": ts, "candidate_text": ts[:10], "decision": "accept", "dry_run": False}

    for ts in ("2025-05-01T10:00:00+00:00", "2026-05-01T10:00:00+00:00", "2026-06-01T10:00:00+00:00", "2027-01-01T00:30:00+00:00"):
        append_jsonl(tmp_path / "soul_audit.jsonl", soul(ts))
    _log(tmp_path, _row("ia_1", "send_quiet", _states("delivered"), ts=_EVENING))
    _rotate(tmp_path)
    assert [e.body for e in build_soul_entries(tmp_path, limit=3)] == ["2027-01-01", "2026-06-01", "2026-05-01"]
    assert [e.body for e in build_soul_entries(tmp_path, limit=1)] == ["2027-01-01"]
    assert [e.audit_id for e in build_outreach_entries(tmp_path, limit=5)] == ["ia_1"]


@pytest.mark.no_base_failure(reason="the archives were not read before #975; this holds that a damaged one costs only itself")
def test_a_damaged_archive_does_not_stop_her_reaching_out(tmp_path: Path) -> None:
    """An archive never heals, so an error here would silence her for good."""
    (tmp_path / "initiate_audit.2026.jsonl.gz").write_bytes(gzip.compress(b'{"a": 1}\n')[:-9])
    (tmp_path / "soul_audit.2026.jsonl.gz").write_bytes(b"not gzip")
    _log(tmp_path, _row("new", "hold", None, ts="2027-01-01T00:10:00+00:00"))
    assert _ids(tmp_path, 24) == ["new"]
    assert _compute_ignore_streak_bounded(tmp_path) == 0
    assert build_soul_entries(tmp_path, limit=5) == []


def test_only_the_year_archives_of_that_log_are_listed_oldest_first(tmp_path: Path) -> None:
    from brain.health.log_rotation import year_archives

    for name in ("a.2027.jsonl.gz", "a.2026.jsonl.gz", "a.jsonl", "a.1.gz", "a.2026.jsonl.gz.tmp", "a.2026 2.jsonl.gz", "ab.2025.jsonl.gz"):
        (tmp_path / name).write_bytes(b"")
    assert [p.name for p in year_archives(tmp_path, "a")] == ["a.2026.jsonl.gz", "a.2027.jsonl.gz"]


def _sent(audit_id: str, state: str, ts: str) -> dict[str, Any]:
    return _row(audit_id, "send_notify", _states("delivered", state), ts=ts)


def test_an_old_unclear_answer_does_not_hide_the_dismissals_after_it(tmp_path: Path) -> None:
    """The unclear one still waits for an answer, so it stays live while the newer dismissals are archived (#935)."""
    _log(tmp_path, _sent("unclear", "acknowledged_unclear", "2026-12-01T10:00:00+00:00"))
    _log(tmp_path, *(_sent(f"d{d}", "dismissed", f"2026-12-{d}T10:00:00+00:00") for d in range(10, 15)))
    _rotate(tmp_path)
    assert _compute_ignore_streak_bounded(tmp_path) == 5
    _log(tmp_path, _sent("june", "dismissed", "2027-06-01T10:00:00+00:00"))
    assert _compute_ignore_streak_bounded(tmp_path) == 6
    _log(tmp_path, _sent("reply", "replied_explicit", "2027-06-02T10:00:00+00:00"))
    assert _compute_ignore_streak_bounded(tmp_path) == 0


def _held_back(year: int) -> list[dict[str, Any]]:
    start = datetime(year, 6, 1, tzinfo=UTC)
    return [_row(f"{year}-{i}", "hold", None, ts=(start + timedelta(minutes=i)).isoformat()) for i in range(3_100)]


@pytest.mark.parametrize(("answer", "ignored"), [("replied_explicit", 1), ("acknowledged_unclear", 1), (None, 7)])
def test_thousands_of_held_back_impulses_do_not_hide_what_was_ignored(tmp_path: Path, answer: str | None, ignored: int) -> None:
    """#1026: the same count before the rotation, after it, and once the new year has as many again."""
    rows = [_sent(f"d{d}", "dismissed", f"2026-01-0{d}T10:00:00+00:00") for d in range(1, 8)]
    if answer:
        rows.insert(6, _sent("answer", answer, "2026-01-06T12:00:00+00:00"))
    log = tmp_path / "initiate_audit.jsonl"
    write_jsonl(log, rows + _held_back(2026))
    counts = [_compute_ignore_streak_bounded(tmp_path)]
    _rotate(tmp_path)
    counts.append(_compute_ignore_streak_bounded(tmp_path))
    write_jsonl(log, read_jsonl(log) + _held_back(2027))
    counts.append(_compute_ignore_streak_bounded(tmp_path))
    assert counts == [ignored] * 3


def test_held_back_impulses_in_one_archive_do_not_hide_the_one_before(tmp_path: Path) -> None:
    """The limit counts messages in the archives too (#1026)."""
    years = {
        2025: [_sent("reply", "replied_explicit", "2025-02-01T10:00:00+00:00")],
        2026: _held_back(2026),
    }
    for year, rows in years.items():
        rows += [_sent(f"{year}-d{d}", "dismissed", f"{year}-09-0{d}T10:00:00+00:00") for d in range(1, 4)]
        archive = "".join(json.dumps(r) + "\n" for r in rows).encode()
        (tmp_path / f"initiate_audit.{year}.jsonl.gz").write_bytes(gzip.compress(archive))
    _log(tmp_path, _sent("new", "dismissed", "2027-01-05T10:00:00+00:00"))
    assert _compute_ignore_streak_bounded(tmp_path) == 7


def test_a_row_whose_decision_is_damaged_does_not_stop_the_count(tmp_path: Path) -> None:
    damaged = {**_sent("bad", "dismissed", "2026-01-02T10:00:00+00:00"), "decision": ["send_notify"]}
    ignored = [_sent(f"d{i}", "dismissed", f"2026-01-03T10:00:{i:02}+00:00") for i in range(3)]
    _log(tmp_path, _sent("reply", "replied_explicit", "2026-01-01T10:00:00+00:00"), damaged, *ignored)
    assert _compute_ignore_streak_bounded(tmp_path) == 3


@pytest.mark.no_base_failure(reason="the old code reads no archive, so it cannot count a row twice; this guards the new reading")
def test_a_rotation_that_was_cut_short_counts_nothing_twice(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The archive is written before the live log is shortened, so for a while both hold the row."""
    _log(tmp_path, _sent("a", "dismissed", _EVENING), _sent("b", "dismissed", "2026-12-31T23:30:00+00:00"))
    soul = {"ts": _EVENING, "crystallization_id": "k", "candidate_text": "kept", "decision": "accept", "dry_run": False}
    append_jsonl(tmp_path / "soul_audit.jsonl", soul)

    def no_rewrite(*_args: Any, **_kwargs: Any) -> None:
        raise OSError("disk full")

    monkeypatch.setattr("brain.health.log_rotation.write_jsonl", no_rewrite)
    _rotate(tmp_path)
    assert len(read_jsonl(tmp_path / "initiate_audit.2026.jsonl.gz")) == len(read_jsonl(tmp_path / "initiate_audit.jsonl")) == 2
    assert _ids(tmp_path, 24) == ["a", "b"]
    assert _compute_ignore_streak_bounded(tmp_path) == 2
    assert [e.body for e in build_soul_entries(tmp_path, limit=5)] == ["kept"]


@pytest.mark.parametrize("ts", [None, 5, "2026-12-31T23:00:00"])
def test_a_row_whose_time_is_damaged_is_passed_over(tmp_path: Path, ts: Any) -> None:
    """In an archive it would stay for good, and an error here keeps her from writing at all."""
    row = {**_row("bad", "send_notify", None), "ts": ts}
    (tmp_path / "initiate_audit.2026.jsonl.gz").write_bytes(gzip.compress((json.dumps(row) + "\n").encode()))
    _log(tmp_path, row, _row("new", "hold", None, ts="2027-01-01T00:10:00+00:00"))
    assert _ids(tmp_path, 24) == ["new"]


def test_a_row_archived_in_two_versions_counts_once_as_it_ended(tmp_path: Path) -> None:
    """A rotation cut short, then an answer, then a rotation that worked: the archive holds the row before and after."""
    archived = [_sent("a", "delivered", _EVENING), _sent("a", "dismissed", _EVENING)]
    (tmp_path / "initiate_audit.2026.jsonl.gz").write_bytes(gzip.compress("".join(json.dumps(r) + "\n" for r in archived).encode()))
    _log(tmp_path, _row("new", "hold", None, ts="2027-01-01T00:10:00+00:00"))
    rows = [(r.audit_id, (r.delivery or {}).get("current_state")) for r in read_recent_audit(tmp_path, window_hours=24, now=_NEW_YEAR)]
    assert rows == [("a", "dismissed"), ("new", None)]
    assert _compute_ignore_streak_bounded(tmp_path) == 1
