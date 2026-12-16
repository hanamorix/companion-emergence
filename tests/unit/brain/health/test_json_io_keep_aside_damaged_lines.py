"""#838 step 13 (spec 4.1, 5.1, 6.1, 6.3, build answer B3Q3): the keep-aside step of the damaged lines of a JSONL file.

``json_io.read_keeping_damaged`` reads a JSONL file and keeps each damaged line aside BEFORE it returns; ``keep_lines_aside`` is its
lines-taking step. The lines go to ONE file per call, in ``damaged_files/<stamp>/<the file's folder>/<name>`` of the persona folder,
with one repair row (``json_parse_error`` / ``kept_aside``) of the persona's alarm log; a failure is a ``JsonFileError`` (an
``OSError``) with one throttled failure row. Synthetic files and a synthetic persona folder only.
"""

from __future__ import annotations

import base64
from datetime import UTC, datetime
from pathlib import Path

import pytest

from brain import dev_constants
from brain.health import json_io
from brain.health.alarm import RECURRING_THRESHOLD, compute_pending_alarms
from brain.health.anomaly import LEGAL_PAIRS
from brain.health.json_io import (
    JsonFileError,
    append_jsonl,
    keep_lines_aside,
    read_jsonl,
    read_keeping_damaged,
)
from brain.utils import log_throttle
from brain.utils.time import iso_utc, parse_filename_safe_timestamp

LOG = dev_constants.HEARTBEAT_LOG_NAME
GOOD = b'{"id": "g"}'
BAD_UTF8 = b'{"id": "torn", "content": \xff\xfe not json'
BAD_JSON = b'{"id": "torn"'
NOT_OBJECT = b"[1, 2]"


@pytest.fixture(autouse=True)
def _fresh_throttle(monkeypatch):
    monkeypatch.setattr(log_throttle, "_last", {})


@pytest.fixture
def persona(tmp_path) -> Path:
    folder = tmp_path / "home" / "personas" / "Nell"
    folder.mkdir(parents=True)
    return folder


def _write(path: Path, *lines: bytes) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"".join(line + b"\n" for line in lines))
    return path


def _stamp_folders(persona: Path) -> list[Path]:
    folder = persona / dev_constants.DAMAGED_FILES_DIRNAME
    return sorted(folder.iterdir()) if folder.exists() else []


def _data_files(folder: Path) -> list[Path]:
    """The files under ``folder`` without the lock sidecars the shared lock helper leaves beside a data file."""
    return sorted(p for p in folder.rglob("*") if p.is_file() and not p.name.endswith(".lock"))


def _rows(persona: Path) -> list[dict]:
    return read_jsonl(persona / LOG) if (persona / LOG).exists() else []


def _no_folder_and_no_row(persona: Path) -> bool:
    return not (persona / dev_constants.DAMAGED_FILES_DIRNAME).exists() and not _rows(persona)


# ---- C1: what is kept, and what is returned ------------------------------------------------------------------------


def test_c1_each_damaged_line_is_kept_with_its_exact_bytes_and_the_good_entries_are_returned(persona):
    log = _write(persona / "x.jsonl", GOOD, b"", BAD_UTF8, BAD_JSON, b'{"id": "h"}', NOT_OBJECT)

    entries, damaged = read_keeping_damaged(log, persona)

    assert damaged is True
    assert [e["id"] for e in entries] == ["g", "h"]
    (stamp,) = _stamp_folders(persona)
    kept = read_jsonl(stamp / "x.damaged.jsonl")
    assert [r["line"] for r in kept] == [2, 3, 5]  # position among the non-blank lines: the blank line does not count
    assert [base64.b64decode(r["raw_b64"]) for r in kept] == [BAD_UTF8, BAD_JSON, NOT_OBJECT]
    for record in kept:
        assert set(record) == {"kept_at", "from", "line", "raw", "raw_b64"}
        assert record["from"] == "x.jsonl"
        assert datetime.fromisoformat(record["kept_at"]).utcoffset() is not None
    assert kept[0]["raw"] == BAD_UTF8.decode("utf-8", "replace")
    assert log.read_bytes().count(b"\n") == 6  # the keep-aside rewrites nothing


def test_c1_a_file_of_only_damaged_lines_returns_no_entries_and_the_flag(persona):
    log = _write(persona / "x.jsonl", BAD_JSON, BAD_UTF8)

    assert read_keeping_damaged(log, persona) == ([], True)


def test_c1_a_clean_file_and_a_missing_file_keep_nothing_make_no_folder_and_no_row(persona):
    clean = _write(persona / "x.jsonl", GOOD, GOOD)

    assert read_keeping_damaged(clean, persona) == ([{"id": "g"}, {"id": "g"}], False)
    assert read_keeping_damaged(persona / "absent.jsonl", persona) == ([], False)
    assert _no_folder_and_no_row(persona)


# ---- C2: where the lines go ---------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("source", "damaged_name", "expected"),
    [
        ("x.jsonl", None, "x.damaged.jsonl"),
        ("x.jsonl.2", None, "x.jsonl.2.damaged.jsonl"),
        ("notes.log", None, "notes.log.damaged.jsonl"),
        ("state/x.jsonl", None, "state/x.damaged.jsonl"),
        ("x.jsonl", "shared.damaged.jsonl", "shared.damaged.jsonl"),
        ("sub/dir/y.jsonl", "shared.damaged.jsonl", "sub/dir/shared.damaged.jsonl"),
    ],
    ids=["plain", "rotated", "no-jsonl-suffix", "subfolder", "override", "override-in-subfolder"],
)
def test_c2_the_kept_aside_file_is_in_the_stamp_folder_beside_the_source_folder_by_the_naming_rule(
    persona, source, damaged_name, expected
):
    log = _write(persona / source, GOOD, BAD_JSON)

    read_keeping_damaged(log, persona, damaged_name=damaged_name)

    (stamp,) = _stamp_folders(persona)
    parse_filename_safe_timestamp(stamp.name)  # a valid stamp
    assert [p.relative_to(stamp).as_posix() for p in _data_files(stamp)] == [expected]
    row = _rows(persona)[0]["anomalies"][0]
    assert row["quarantine_path"] == f"{dev_constants.DAMAGED_FILES_DIRNAME}/{stamp.name}/{expected}"


def test_c2_several_lines_of_one_file_in_one_call_are_one_file_in_one_folder_in_line_order(persona):
    log = _write(persona / "x.jsonl", BAD_JSON, GOOD, BAD_UTF8, NOT_OBJECT)

    read_keeping_damaged(log, persona)

    (stamp,) = _stamp_folders(persona)
    (only,) = _data_files(stamp)
    assert [base64.b64decode(r["raw_b64"]) for r in read_jsonl(only)] == [BAD_JSON, BAD_UTF8, NOT_OBJECT]
    assert [r["line"] for r in read_jsonl(only)] == [1, 3, 4]


def test_c2_two_calls_are_two_stamp_folders(persona, monkeypatch):
    # the stamp is the call's own; two calls can read the same clock tick on a coarse clock, so the stamps are fixed here
    stamps = iter(["2026-12-16T05-00-00.000000Z", "2026-12-16T05-00-01.000000Z"])
    monkeypatch.setattr(json_io, "_filename_safe_timestamp", lambda _now: next(stamps))
    log = _write(persona / "x.jsonl", BAD_JSON)

    read_keeping_damaged(log, persona)
    read_keeping_damaged(log, persona)

    assert [f.name for f in _stamp_folders(persona)] == ["2026-12-16T05-00-00.000000Z", "2026-12-16T05-00-01.000000Z"]
    assert len(_rows(persona)) == 2


# ---- C3: B3Q3's order, and the refusal of a file the persona folder does not hold ----------------------------------


def test_c3_the_decision_runs_before_the_path_is_asked_for_and_neither_runs_for_a_clean_file(persona, monkeypatch):
    calls: list[str] = []
    real_decision, real_path = json_io.keep_aside_decision, json_io.kept_aside_path

    def decision(*args, **kwargs):
        calls.append("decision")
        return real_decision(*args, **kwargs)

    def path_for(*args, **kwargs):
        calls.append("path")
        return real_path(*args, **kwargs)

    monkeypatch.setattr(json_io, "keep_aside_decision", decision)
    monkeypatch.setattr(json_io, "kept_aside_path", path_for)

    read_keeping_damaged(_write(persona / "clean.jsonl", GOOD), persona)
    assert calls == []
    keep_lines_aside(persona / "x.jsonl", persona, [])
    assert calls == []
    read_keeping_damaged(_write(persona / "x.jsonl", GOOD, BAD_JSON), persona)
    assert calls == ["decision", "path"]


@pytest.mark.parametrize("where", ["none", "not-repaired"])
@pytest.mark.parametrize("entry", ["read", "lines"])
def test_c3_a_file_the_persona_folder_does_not_hold_is_refused_fail_closed(tmp_path, monkeypatch, caplog, where, entry):
    persona = tmp_path / "personas" / "Nell"
    persona.mkdir(parents=True)
    stray = _write(tmp_path / "stray" / "x.jsonl", GOOD, BAD_JSON)
    refused: list[str] = []
    real_refuse = json_io._refuse_not_repaired

    def refuse(path, state, *rest):
        refused.append(state)
        return real_refuse(path, state, *rest)

    monkeypatch.setattr(json_io, "_refuse_not_repaired", refuse)
    before = stray.read_bytes()
    # The data home is moved with its own MonkeyPatch, undone before the test returns (the fixture-order leak of a3a5e8f7).
    home = pytest.MonkeyPatch()
    try:
        if where == "none":  # under the data home, in no persona folder: 5.1's NONE
            home.setenv("KINDLED_HOME", str(tmp_path))
        with caplog.at_level("WARNING"), pytest.raises(JsonFileError) as raised:
            if entry == "read":
                read_keeping_damaged(stray, persona)
            else:
                keep_lines_aside(stray, persona, [(2, BAD_JSON.decode())])
    finally:
        home.undo()

    assert raised.value.kind == "io" and isinstance(raised.value, OSError)
    assert refused == ["a file with damaged lines"]  # the heal's own refusal, once, for both outcomes
    said = "not inside the persona folder it was given" if where == "none" else "inside neither the persona folder nor the data home"
    assert said in caplog.text and said in str(raised.value)  # one app-log warning and the error both say which refusal it was
    assert stray.read_bytes() == before
    assert _no_folder_and_no_row(persona) and not (tmp_path / "stray" / dev_constants.DAMAGED_FILES_DIRNAME).exists()


# ---- C4: a failed keep-aside stops the caller, with one throttled failure row --------------------------------------


def _failure_rows(persona: Path) -> list[dict]:
    return [r for r in _rows(persona) if r["anomalies"][0]["action"] == "alarmed_unrecoverable"]


def test_c4_a_failed_append_raises_leaves_the_source_alone_and_writes_one_throttled_failure_row(persona, monkeypatch):
    log = _write(persona / "x.jsonl", GOOD, BAD_JSON)
    before = log.read_bytes()
    real = json_io.append_jsonl

    def flaky(path, *args, **kwargs):
        if str(path).endswith(".damaged.jsonl"):
            raise OSError("read-only")
        return real(path, *args, **kwargs)

    monkeypatch.setattr(json_io, "append_jsonl", flaky)

    for _ in range(2):
        with pytest.raises(JsonFileError) as raised:
            read_keeping_damaged(log, persona)
        assert raised.value.kind == "io" and isinstance(raised.value, OSError)

    assert log.read_bytes() == before
    rows = _rows(persona)
    assert len(rows) == 1  # the second failure inside the throttle interval writes none
    anomaly = rows[0]["anomalies"][0]
    assert (anomaly["kind"], anomaly["action"], anomaly["file"]) == ("io_fault", "alarmed_unrecoverable", "x.jsonl")
    assert not any(p for p in _data_files(persona / dev_constants.DAMAGED_FILES_DIRNAME))  # nothing was kept


def test_c4_folders_that_cannot_be_made_are_the_same_failure(persona):
    (persona / dev_constants.DAMAGED_FILES_DIRNAME).write_text("a plain file where the folder should be")
    log = _write(persona / "x.jsonl", GOOD, BAD_JSON)
    before = log.read_bytes()

    with pytest.raises(JsonFileError) as raised:
        read_keeping_damaged(log, persona)

    assert raised.value.kind == "io" and log.read_bytes() == before
    (row,) = _rows(persona)
    assert (row["anomalies"][0]["kind"], row["anomalies"][0]["action"]) == ("io_fault", "alarmed_unrecoverable")


# ---- C5: the report row -----------------------------------------------------------------------------------------


def test_c5_one_repair_row_per_call_with_a_legal_pair_and_the_kept_file_relative_to_the_persona_folder(persona, caplog):
    log = _write(persona / "x.jsonl", BAD_JSON, GOOD, BAD_UTF8)

    with caplog.at_level("WARNING"):
        read_keeping_damaged(log, persona)

    (row,) = _rows(persona)
    (anomaly,) = row["anomalies"]
    (stamp,) = _stamp_folders(persona)
    assert (anomaly["kind"], anomaly["action"], anomaly["file"]) == ("json_parse_error", "kept_aside", "x.jsonl")
    assert anomaly["action"] in LEGAL_PAIRS[anomaly["kind"]]
    assert anomaly["quarantine_path"] == f"damaged_files/{stamp.name}/x.damaged.jsonl"
    assert anomaly["detail"] == "2 damaged line(s) kept aside (positions 1, 3)"
    # the app's log names the file, the count, the kept-aside place and the positions
    assert f"2 damaged line(s) kept aside in damaged_files/{stamp.name}/x.damaged.jsonl (positions 1, 3)" in caplog.text


def test_c5_the_detail_is_capped_like_every_anomaly_detail(persona):
    lines = [(i, "x") for i in range(1, 3001)]

    keep_lines_aside(persona / "x.jsonl", persona, lines)

    (anomaly,) = _rows(persona)[0]["anomalies"]
    assert 0 < len(anomaly["detail"]) <= json_io._DETAIL
    (stamp,) = _stamp_folders(persona)
    assert len(read_jsonl(_data_files(stamp)[0])) == 3000  # the cap is on the row's detail only; every line is kept


def test_c5_six_rows_of_one_file_raise_the_alarm_for_that_file(persona):
    log = _write(persona / "x.jsonl", GOOD, BAD_JSON)
    for _ in range(RECURRING_THRESHOLD - 1):
        read_keeping_damaged(log, persona)
    assert compute_pending_alarms(persona) == []

    read_keeping_damaged(log, persona)

    (alarm,) = compute_pending_alarms(persona)
    assert (alarm.file, alarm.occurrences_in_window) == ("x.jsonl", RECURRING_THRESHOLD)


def test_c5_an_acknowledgement_silences_the_file_for_the_whole_window_the_pinned_edge_e7(persona):
    # [#838 s13 E7] The alarm's check of the OLD root file counted only the stamps after an acknowledgement
    # (test_alarm.test_an_acknowledgement_counts_only_the_rows_after_it); the rows the keep-aside writes are skipped for a file
    # acknowledged anywhere in the window (alarm.py `acknowledged_files`), spec 6.3 making the rows the count. Pinned as it is.
    log = _write(persona / "x.jsonl", GOOD, BAD_JSON)
    for _ in range(RECURRING_THRESHOLD):
        read_keeping_damaged(log, persona)
    assert [a.file for a in compute_pending_alarms(persona)] == ["x.jsonl"]

    append_jsonl(persona / LOG, {"timestamp": iso_utc(datetime.now(UTC)), "user_acknowledged": ["x.jsonl"]})
    for _ in range(RECURRING_THRESHOLD):
        read_keeping_damaged(log, persona)

    assert compute_pending_alarms(persona) == []


def test_c5_a_clean_read_writes_no_row_and_no_folder(persona):
    read_keeping_damaged(_write(persona / "x.jsonl", GOOD), persona)

    assert _no_folder_and_no_row(persona)
