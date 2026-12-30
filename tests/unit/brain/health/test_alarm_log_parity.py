"""#838 step 4: the heartbeat's tick row and the CLI's acknowledgement row are the bytes they were before they went through the report.

These pins describe what the old code already did (parity); the file cannot be collected on the old code (it names
``dev_constants.HEARTBEAT_LOG_NAME``), so the new-tests-fail-on-base check sees it bite by collection, and no mark is needed. The
new behaviour (one appender for both) is proved in ``test_report.py``.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import pytest

from brain import dev_constants
from brain.cli import _health_acknowledge_handler
from brain.engines.heartbeat import HeartbeatEngine
from brain.health.alarm import compute_pending_alarms
from brain.health.json_io import append_jsonl, encode_jsonl
from brain.utils.time import iso_utc

LOG = dev_constants.HEARTBEAT_LOG_NAME


def test_the_heartbeat_row_is_the_bytes_the_old_append_wrote(tmp_path):
    entry = {"timestamp": "2026-12-15T09:00:00Z", "trigger": "manual", "note": "café", "elapsed_seconds": float("nan"), "n": 3}
    HeartbeatEngine._append_log(SimpleNamespace(heartbeat_log_path=tmp_path / "hb.log.jsonl"), entry)
    expected = tmp_path / "expected.jsonl"
    append_jsonl(expected, entry, nonfinite="null")
    assert (tmp_path / "hb.log.jsonl").read_bytes() == expected.read_bytes() == encode_jsonl(entry, nonfinite="null")
    assert b'"elapsed_seconds": null' in (tmp_path / "hb.log.jsonl").read_bytes()


@pytest.fixture
def persona(tmp_path, monkeypatch) -> Path:
    folder = tmp_path / "home" / "personas" / "Nell"
    folder.mkdir(parents=True)
    monkeypatch.setenv("KINDLED_HOME", str(tmp_path / "home"))
    return folder


def _row(ts: datetime, **anomaly) -> dict:
    return {"timestamp": iso_utc(ts), "anomalies": [anomaly]}


def test_the_acknowledgement_row_has_its_two_keys_and_clears_the_alarm(persona):
    now = datetime.now(UTC)
    for _ in range(6):
        append_jsonl(
            persona / LOG,
            _row(now, timestamp=iso_utc(now), file="s.json", kind="json_parse_error", action="restored_from_bak1", quarantine_path=None,
                 likely_cause="unknown", detail="d"),
        )
    assert [a.file for a in compute_pending_alarms(persona)] == ["s.json"]
    assert _health_acknowledge_handler(SimpleNamespace(persona="Nell", ack_file=None, ack_all=False)) == 0
    last = json.loads((persona / LOG).read_text(encoding="utf-8").splitlines()[-1])
    assert set(last) == {"timestamp", "user_acknowledged"} and last["user_acknowledged"] == ["s.json"]
    assert compute_pending_alarms(persona) == []


def test_acknowledge_with_a_named_file_writes_that_file_only(persona):
    assert _health_acknowledge_handler(SimpleNamespace(persona="Nell", ack_file="x.json", ack_all=False)) == 0
    (line,) = (persona / LOG).read_text(encoding="utf-8").splitlines()
    assert json.loads(line)["user_acknowledged"] == ["x.json"]
