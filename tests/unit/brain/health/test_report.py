"""#838 step 4 (spec 6.1, 6.2, A-27): the report function is the one writer of a persona's alarm log, ``heartbeats.log.jsonl``.

Rows are written through ``json_io.append_jsonl``; a repair is one row and is never throttled; a failure that repeats is one row per
kind and file per six hours per process. Synthetic files only.
"""

from __future__ import annotations

import json
import logging
import re
import threading
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import pytest

from brain import dev_constants
from brain.engines.heartbeat import HeartbeatEngine
from brain.health import report as report_mod
from brain.health.adaptive import compute_treatment
from brain.health.alarm import compute_pending_alarms
from brain.health.anomaly import BrainAnomaly
from brain.health.report import report_anomaly, report_row
from brain.utils import log_throttle
from brain.utils.time import iso_utc
from tests.source_tree import brain_sources
from tests.thread_support import finish_threads

LOG_NAME = dev_constants.HEARTBEAT_LOG_NAME


@pytest.fixture(autouse=True)
def _fresh_throttle(monkeypatch):
    monkeypatch.setattr(log_throttle, "_last", {})


@pytest.fixture
def persona(tmp_path) -> Path:
    folder = tmp_path / "home" / "personas" / "Nell"
    folder.mkdir(parents=True)
    return folder


def _anomaly(file="s.json", kind="json_parse_error", action="reset_to_default", **kw) -> BrainAnomaly:
    fields = {
        "timestamp": datetime.now(UTC),
        "file": file,
        "kind": kind,
        "action": action,
        "quarantine_path": None,
        "likely_cause": "unknown",
        "detail": "d",
    }
    fields.update(kw)
    return BrainAnomaly(**fields)


def _rows(folder: Path) -> list[dict]:
    log = folder / LOG_NAME
    return [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()] if log.exists() else []


# ---- report_row: the one appender ----------------------------------------------------------------------------------------


def test_report_row_appends_one_parseable_row_per_call(tmp_path):
    log = tmp_path / LOG_NAME
    assert report_row(log, {"timestamp": "t1", "x": "é"}) is True
    assert report_row(log, {"timestamp": "t2"}) is True
    assert [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()] == [{"timestamp": "t1", "x": "é"}, {"timestamp": "t2"}]


def test_report_row_starts_a_new_line_after_a_torn_tail(tmp_path):
    log = tmp_path / LOG_NAME
    log.write_bytes(b'{"timestamp": "t0", "half')
    assert report_row(log, {"timestamp": "t1"}) is True
    assert log.read_bytes().splitlines()[-1] == b'{"timestamp": "t1"}'


def test_report_row_nonfinite_policy_is_the_callers(tmp_path):
    log = tmp_path / LOG_NAME
    assert report_row(log, {"x": float("nan")}, nonfinite="null") is True
    assert json.loads(log.read_text(encoding="utf-8")) == {"x": None}
    with pytest.raises(ValueError):
        report_row(tmp_path / "other.jsonl", {"x": float("nan")})
    assert not (tmp_path / "other.jsonl").exists()


def test_report_row_does_not_change_the_entry(tmp_path):
    entry = {"timestamp": "t", "anomalies": [{"kind": "json_parse_error", "action": "reset_to_default"}]}
    before = json.dumps(entry, sort_keys=True)
    report_row(tmp_path / LOG_NAME, entry)
    assert json.dumps(entry, sort_keys=True) == before


def test_report_row_failure_key_writes_once_per_interval_and_never_throttles_without_a_key(tmp_path, monkeypatch):
    t = [5000.0]
    monkeypatch.setattr(log_throttle.time, "monotonic", lambda: t[0])
    log = tmp_path / LOG_NAME
    assert report_row(log, {"n": 1}, failure_key="io_fault:/p/x.json") is True
    assert report_row(log, {"n": 2}, failure_key="io_fault:/p/x.json") is False  # inside the interval: nothing written
    assert report_row(log, {"n": 3}, failure_key="io_fault:/p/y.json") is True  # another file has its own slot
    assert report_row(log, {"n": 4}, failure_key="json_parse_error:/p/x.json") is True  # another kind too
    t[0] += log_throttle.INTERVAL_S
    assert report_row(log, {"n": 5}, failure_key="io_fault:/p/x.json") is True  # six hours later
    for n in (6, 7, 8):
        assert report_row(log, {"n": n}) is True  # no key: never throttled
    assert [json.loads(line)["n"] for line in log.read_text(encoding="utf-8").splitlines()] == [1, 3, 4, 5, 6, 7, 8]


def test_report_row_on_error_log_swallows_an_unwritable_log_and_raise_does_not(tmp_path, caplog):
    log = tmp_path / LOG_NAME
    log.mkdir()  # a folder where the log should be
    with caplog.at_level(logging.WARNING):
        assert report_row(log, {"n": 1}, on_error="log") is False
    assert any("unusable" in r.getMessage() or "record dropped" in r.getMessage() for r in caplog.records)
    with pytest.raises(OSError):
        report_row(log, {"n": 1})


# ---- illegal pairs: warned once per pair, written anyway ---------------------------------------------------------------------


def _illegal_levels(caplog):
    return [r.levelno for r in caplog.records if r.name == report_mod.logger.name and "illegal" in r.getMessage()]


def test_an_illegal_pair_is_warned_once_and_the_row_is_still_written(tmp_path, caplog):
    log = tmp_path / LOG_NAME
    bad = {"timestamp": "t", "anomalies": [{"kind": "json_parse_error", "action": "database_restored"}]}
    with caplog.at_level(logging.DEBUG, logger=report_mod.logger.name):
        assert report_row(log, bad) is True
        assert report_row(log, bad) is True
    assert _illegal_levels(caplog) == [logging.WARNING, logging.DEBUG]  # throttled through warn_throttled
    assert len(log.read_text(encoding="utf-8").splitlines()) == 2


def test_each_illegal_pair_warns_on_its_own(tmp_path, caplog):
    log = tmp_path / LOG_NAME
    one = {"anomalies": [{"kind": "io_fault", "action": "database_restored"}]}
    two = {"anomalies": [{"kind": "key_invalid", "action": "blob_moved_aside"}]}
    with caplog.at_level(logging.DEBUG, logger=report_mod.logger.name):
        for entry in (one, two, one, two):
            report_row(log, entry)
    assert _illegal_levels(caplog) == [logging.WARNING, logging.WARNING, logging.DEBUG, logging.DEBUG]


def test_the_heartbeat_and_the_cli_still_raise_when_the_log_cannot_be_written(persona, monkeypatch):
    """Accepted edge (e): their append error propagates as it did before the report existed (only a repair row never raises)."""
    from brain.cli import _health_acknowledge_handler

    (persona / "hb.log.jsonl").mkdir()
    with pytest.raises(OSError):
        HeartbeatEngine._append_log(SimpleNamespace(heartbeat_log_path=persona / "hb.log.jsonl"), {"n": 1})
    (persona / LOG_NAME).mkdir()
    monkeypatch.setenv("KINDLED_HOME", str(persona.parents[1]))
    with pytest.raises(OSError):
        _health_acknowledge_handler(SimpleNamespace(persona="Nell", ack_file="x.json", ack_all=False))


@pytest.mark.parametrize(
    "entry",
    [
        {"timestamp": "t", "anomalies": [{"kind": "io_fault", "action": "alarmed_unrecoverable"}]},
        {"timestamp": "t"},  # a heartbeat tick with no anomalies key, the acknowledgement row
        {"timestamp": "t", "user_acknowledged": ["a.json"]},
        {"timestamp": "t", "anomalies": ["not a dict", 3, None]},
        {"timestamp": "t", "anomalies": None},
        {"timestamp": "t", "anomalies": "text"},
        {"timestamp": "t", "anomalies": {"kind": "x"}},
    ],
    ids=["legal", "no-key", "ack", "junk-items", "none", "string", "dict"],
)
def test_rows_that_are_legal_or_not_anomaly_rows_log_no_pair_warning_and_raise_nothing(tmp_path, caplog, entry):
    with caplog.at_level(logging.DEBUG, logger=report_mod.logger.name):
        assert report_row(tmp_path / LOG_NAME, entry) is True
    assert _illegal_levels(caplog) == []


def test_an_unhashable_kind_is_an_illegal_pair_not_a_crash(tmp_path, caplog):
    with caplog.at_level(logging.DEBUG, logger=report_mod.logger.name):
        assert report_row(tmp_path / LOG_NAME, {"anomalies": [{"kind": ["x"], "action": {"y": 1}}]}) is True
    assert _illegal_levels(caplog) == [logging.WARNING]


# ---- report_anomaly: a repair or a failure of one file of a persona ------------------------------------------------------------


def test_report_anomaly_writes_the_row_the_alarm_reads(persona):
    a = _anomaly(quarantine_path="damaged_files/2026-12-15T09-00-00.000000Z/s.json")
    assert report_anomaly(persona, a) is True
    (row,) = _rows(persona)
    assert row == {"timestamp": iso_utc(a.timestamp), "anomalies": [a.to_dict()]}
    assert BrainAnomaly.from_dict(row["anomalies"][0]) == a


def test_a_repair_is_never_throttled(persona):
    for _ in range(3):
        assert report_anomaly(persona, _anomaly()) is True
    assert len(_rows(persona)) == 3


def test_a_failure_is_one_row_per_kind_and_file_per_interval(persona, monkeypatch):
    t = [9000.0]
    monkeypatch.setattr(log_throttle.time, "monotonic", lambda: t[0])
    a = _anomaly(kind="io_fault", action="alarmed_unrecoverable")
    assert report_anomaly(persona, a, failure_of=persona / "a" / "x.json") is True
    assert report_anomaly(persona, a, failure_of=persona / "a" / "x.json") is False
    assert report_anomaly(persona, a, failure_of=persona / "b" / "x.json") is True  # same name, another folder: its own slot
    assert report_anomaly(persona, _anomaly(), failure_of=persona / "a" / "x.json") is True  # another kind: its own slot
    t[0] += log_throttle.INTERVAL_S
    assert report_anomaly(persona, a, failure_of=persona / "a" / "x.json") is True
    assert len(_rows(persona)) == 4  # the first, the other folder, the other kind, the one after the interval


def test_a_failure_row_does_not_throttle_a_repair_row_of_the_same_file(persona):
    assert report_anomaly(persona, _anomaly(), failure_of=persona / "s.json") is True
    assert report_anomaly(persona, _anomaly()) is True
    assert len(_rows(persona)) == 2


def test_report_io_fault_writes_one_throttled_row_per_file_with_the_detail_cut_to_json_ios_cap(persona):
    """#838 step 17: the one builder of an I/O-fault row (a file that could not be read or moved)."""
    from brain.health import json_io

    path = persona / "images" / "a.png"
    exc = OSError(5, "x" * (json_io._DETAIL + 100))
    assert report_mod.report_io_fault(persona, path, exc) is True
    assert report_mod.report_io_fault(persona, path, exc) is False  # the same file inside the interval: no second row
    assert report_mod.report_io_fault(persona, persona / "files" / "b", exc) is True  # another file: its own slot
    rows = _rows(persona)
    assert len(rows) == 2
    anomaly = rows[0]["anomalies"][0]
    assert (anomaly["file"], anomaly["kind"], anomaly["action"], anomaly["quarantine_path"]) == ("a.png", "io_fault", "alarmed_unrecoverable", None)
    assert anomaly["detail"] == str(exc)[: json_io._DETAIL]


def test_report_anomaly_never_raises_for_an_unwritable_log(persona, caplog):
    (persona / LOG_NAME).mkdir()
    with caplog.at_level(logging.WARNING):
        assert report_anomaly(persona, _anomaly()) is False
    assert caplog.records


def test_report_anomaly_with_a_nul_and_a_lone_surrogate_in_the_detail_still_writes_a_row(persona):
    assert report_anomaly(persona, _anomaly(detail="bad \x00 byte and \ud800 half")) is True
    (row,) = _rows(persona)
    assert row["anomalies"][0]["detail"] == "bad \x00 byte and \ud800 half"


def test_report_anomaly_with_a_naive_timestamp_returns_false_and_raises_nothing(persona, caplog):
    with caplog.at_level(logging.WARNING):
        assert report_anomaly(persona, _anomaly(timestamp=datetime(2026, 12, 15, 9, 0))) is False
    assert not (persona / LOG_NAME).exists()
    assert any("could not build" in r.getMessage() for r in caplog.records)


# ---- the alarm and the adaptive reader read what the report writes ------------------------------------------------------------


def test_six_repairs_of_one_file_are_an_alarm_and_one_ordinary_repair_is_not(persona):
    report_anomaly(persona, _anomaly(file="one.json", action="restored_from_bak1"))
    assert compute_pending_alarms(persona) == []
    for _ in range(6):
        report_anomaly(persona, _anomaly(file="s.json", action="restored_from_bak1"))
    (alarm,) = compute_pending_alarms(persona)
    assert (alarm.file, alarm.occurrences_in_window) == ("s.json", 6)


def test_one_reset_of_an_identity_file_is_an_alarm(persona):
    report_anomaly(persona, _anomaly(file="voice.md", action="reset_to_default"))
    assert [a.file for a in compute_pending_alarms(persona)] == ["voice.md"]


def test_the_alarm_counts_the_new_kinds_by_the_same_rules(persona):
    """One ``sqlite_integrity_fail`` row alarms by itself, whatever its action (an offer or an answer included); an ``io_fault``
    needs the recurring threshold of six (spec 6.1: the alarm counts any kind toward its threshold)."""
    report_anomaly(persona, _anomaly(file="memories.db", kind="sqlite_integrity_fail", action="salvage_offered"))
    report_anomaly(persona, _anomaly(file="x.json", kind="io_fault", action="alarmed_unrecoverable"))
    assert [a.file for a in compute_pending_alarms(persona)] == ["memories.db"]
    for _ in range(5):
        report_anomaly(persona, _anomaly(file="x.json", kind="io_fault", action="alarmed_unrecoverable"))
    assert sorted(a.file for a in compute_pending_alarms(persona)) == ["memories.db", "x.json"]


def test_an_acknowledgement_row_written_through_the_report_clears_the_alarm(persona):
    for _ in range(6):
        report_anomaly(persona, _anomaly(file="s.json"))
    assert compute_pending_alarms(persona)
    report_row(persona / LOG_NAME, {"timestamp": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"), "user_acknowledged": ["s.json"]})
    assert compute_pending_alarms(persona) == []


def test_three_rows_for_a_file_raise_its_backup_depth(persona):
    """The adaptive reader counts any row of a file (CG2): a file whose reads keep failing gets the elevated treatment."""
    assert compute_treatment(persona, "x.json").verify_after_write is False
    for _ in range(3):
        report_anomaly(persona, _anomaly(file="x.json", kind="io_fault", action="alarmed_unrecoverable"))
    assert compute_treatment(persona, "x.json").verify_after_write is True


# ---- the heartbeat and the CLI write through it ------------------------------------------------------------------------------


def test_the_heartbeat_row_and_the_acknowledgement_row_each_make_one_call_to_the_one_appender(persona, monkeypatch):
    calls = []
    real = report_mod.append_jsonl
    monkeypatch.setattr(report_mod, "append_jsonl", lambda *a, **k: calls.append(a[0]) or real(*a, **k))
    HeartbeatEngine._append_log(SimpleNamespace(heartbeat_log_path=persona / "hb.log.jsonl"), {"n": 1})
    assert calls == [persona / "hb.log.jsonl"]

    from brain.cli import _health_acknowledge_handler

    monkeypatch.setenv("KINDLED_HOME", str(persona.parents[1]))
    assert _health_acknowledge_handler(SimpleNamespace(persona="Nell", ack_file="x.json", ack_all=False)) == 0
    assert calls == [persona / "hb.log.jsonl", persona / LOG_NAME]


# ---- A-27: no other code appends to the alarm log (a text scan; no parse, the tree's text is cached) ---------------------------

_APPENDERS = re.compile(r"\b(append_jsonl|append_text|write_jsonl_bytes|write_jsonl)\s*\(")
_ALARM_LOG = re.compile(r"heartbeats\.log|HEARTBEAT_LOG_NAME|heartbeat_log_path")
_REPORT_IMPORT = re.compile(
    r"^\s*(?:from\s+brain\.health\.report\s+import|import\s+brain\.health\.report|from\s+brain\.health\s+import\s+[^\n]*\breport\b)",
    re.MULTILINE,
)
_WRITER_HOMES = ("brain/health/report.py", "brain/health/json_io.py")  # the one appender, and the module that defines the appenders
# json_io (its repair rows), the heartbeat engine and the CLI (the old appenders), and the JSONL pass (#838 step 14: the failure row
# of a file it could not repair, spec 6.1; its keep-aside rows are written by json_io), and the blob checks (#838 step 17: the repair
# row of a damaged blob and the I/O-fault row of one that cannot be read, spec 9.2; `images.read_image_bytes` reports the fault of its own read),
# and the database mover (#838 step 19: the one `kept_aside` row of a database set and the I/O-fault row of a failed move, spec 6.1, 8.1),
# and the graveyard guard (#838 step 36: the I/O-fault row when the graveyard's ids cannot be read, spec 8.13, 6.1)
# and the yearly-archive repair (#838 step 16: the one `kept_aside` row of a damaged archive and the I/O-fault row of a repair that failed, spec 9.1)
# and the hourly database copy (#838 step 20: the I/O-fault row of a copy that failed or was discarded, spec 8.3, 6.1)
_MAY_IMPORT_REPORT = (
    "brain/bridge/stop_everything.py",
    "brain/bridge/db_repair.py",
    "brain/memory/db_health.py",
    "brain/forgetting/graveyard.py",
    "brain/health/daily_copy.py",
    "brain/health/db_copy.py",
    "brain/health/damage_note.py",  # a note that cannot be looked at is one disk-fault row (8.5)
    "brain/health/json_io.py",
    "brain/engines/heartbeat.py",
    "brain/cli.py",
    "brain/health/jsonl_nul_repair.py",
    "brain/health/log_rotation.py",
    "brain/health/blob_repair.py",
    "brain/health/weekly_backup.py",
    "brain/images.py",
    "brain/utils/sqlite_open.py",
    "brain/health/unreadable.py",
    "brain/health/question_notice.py",  # the rows of the window's questions and answers (6.5)
    # the plain reads of a saved file report their own I/O fault (spec 2.3)
    "brain/initiate/draft.py",
    "brain/kindled_link/identity.py",
    # the queues rename a file they cannot read, and report it (spec 2.3)
    "brain/engines/consolidation.py",
    "brain/initiate/emit.py",
    "brain/memory/pending.py",
    "brain/initiate/review.py",  # an audit row of a send that could not be written or marked (B24)
    "brain/ingest/pipeline.py",  # the poison file (B22)
    "brain/memory/judge_selftune.py",  # the one row of a damaged judge pointer, rebuilt, removed or left (3.10, 6.1)
    "brain/memory/judge_lora.py",  # a pointer, folder or checkpoint that cannot be looked at: no read wrote its row (B37, B40)
    "brain/health/sidecar_sweep.py",  # a set-aside folder the 14-day clean-up cannot delete (B45)
)


def _appends_to_the_alarm_log(sources) -> list[str]:
    """Files with a call of an appender that names the alarm log: in the call's own lines, or through a name one assignment made from
    it (``q = persona_dir / HEARTBEAT_LOG_NAME`` then ``append_text(q, ...)``). A file that appends to some other log and merely
    reads or names the alarm log is not flagged."""
    flagged = []
    for path, text in sources.items():
        if path in _WRITER_HOMES or not _APPENDERS.search(text):
            continue
        lines = text.splitlines()
        tainted = {m.group(1) for line in lines if _ALARM_LOG.search(line) for m in [re.match(r"\s*(\w+)\s*=", line)] if m}
        for i, line in enumerate(lines):
            if not _APPENDERS.search(line):
                continue
            window = "\n".join(lines[i : i + 3])
            if _ALARM_LOG.search(window) or any(re.search(rf"\b{name}\b", window) for name in tainted):
                flagged.append(path)
                break
    return flagged


def _imports_the_report(sources) -> list[str]:
    return [path for path, text in sources.items() if path != "brain/health/report.py" and _REPORT_IMPORT.search(text)]


def test_no_module_but_the_report_appends_to_the_alarm_log():
    assert _appends_to_the_alarm_log(brain_sources()) == []


def test_only_the_named_callers_import_the_report():
    assert sorted(_imports_the_report(brain_sources())) == sorted(_MAY_IMPORT_REPORT)


def test_the_scans_can_fail():
    """Each old shape is flagged, an unrelated appender and a file that only names the path are not (a scan that cannot fail proves nothing)."""
    old_heartbeat = 'from brain.health.json_io import append_jsonl\nclass E:\n    def f(self, e):\n        append_jsonl(self.heartbeat_log_path, e, nonfinite="null")\n'
    old_cli = 'from brain.health.json_io import append_jsonl\ndef f(persona_dir, e):\n    append_jsonl(persona_dir / "heartbeats.log.jsonl", e)\n'
    aliased = "from brain.health.json_io import append_jsonl as aj\ndef f(p, e):\n    q = p / HEARTBEAT_LOG_NAME\n    aj(q, e)\n    append_text(q, e)\n"
    unrelated = "from brain.health.json_io import append_jsonl\ndef f(self, e):\n    append_jsonl(self.log_path, e)\n"
    only_names = "def f(self):\n    return self.heartbeat_log_path\n"
    sources = {
        "brain/engines/a.py": old_heartbeat,
        "brain/b.py": old_cli,
        "brain/c.py": aliased,
        "brain/d.py": unrelated,
        "brain/e.py": only_names,
    }
    assert _appends_to_the_alarm_log(sources) == ["brain/engines/a.py", "brain/b.py", "brain/c.py"]
    imports = {
        "brain/x.py": "from brain.health.report import report_row\n",
        "brain/y.py": "import brain.health.report as r\n",
        "brain/z.py": "from brain.health import json_io, report\n",
        "brain/w.py": "# brain.health.report is the one writer\nx = 'from brain.health.report import y'\n",
    }
    assert _imports_the_report(imports) == ["brain/x.py", "brain/y.py", "brain/z.py"]


# ---- concurrency: every row survives, none is torn ---------------------------------------------------------------------------


def test_heartbeat_rows_and_repair_rows_written_at_once_all_survive_whole(persona):
    log = persona / LOG_NAME
    gate = threading.Barrier(2)
    errors: list[BaseException] = []

    def heartbeat():
        gate.wait()
        try:
            for n in range(30):
                HeartbeatEngine._append_log(SimpleNamespace(heartbeat_log_path=log), {"timestamp": "t", "tick": n})
        except BaseException as exc:
            errors.append(exc)

    def repairs():
        gate.wait()
        try:
            for n in range(30):
                report_anomaly(persona, _anomaly(file=f"f{n}.json"))
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=heartbeat), threading.Thread(target=repairs)]
    for th in threads:
        th.start()
    finish_threads(*threads)
    assert errors == []
    rows = _rows(persona)  # every line parses: none is torn
    assert len(rows) == 60
    assert sorted(r["tick"] for r in rows if "tick" in r) == list(range(30))
    assert sorted(r["anomalies"][0]["file"] for r in rows if "anomalies" in r) == sorted(f"f{n}.json" for n in range(30))
