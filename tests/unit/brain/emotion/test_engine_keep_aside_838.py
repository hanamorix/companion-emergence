"""#838 step 15 (spec 4.6, A-26): the emotion queue's keep-aside and ``read_changes``' repair.

The drain keeps a damaged queue line's exact bytes aside (``damaged_files/<stamp>/state/emotion_pending.damaged.jsonl``, one report
row) under the engine lock, before it folds, saves or empties anything; ``read_queue`` stays a pure read that returns those lines in
``QueueRead.damaged``. ``read_changes`` keeps a damaged line of a change log aside and rewrites the file from its good lines, under
the lock its caller holds. The real engine runs in every drain test (``_apply_emotion_delta`` is never stubbed). Synthetic personas
only.
"""

from __future__ import annotations

import base64
import json
import logging
import os
import stat
import sys
from pathlib import Path

import pytest

from brain import dev_constants
from brain.emotion import engine_files, engine_rebuild
from brain.health import json_io
from brain.health.alarm import RECURRING_THRESHOLD, compute_pending_alarms
from brain.health.json_io import read_jsonl
from brain.memory.store import MemoryStore
from brain.utils import log_throttle
from brain.utils.time import parse_filename_safe_timestamp
from tests.unit.brain.emotion._engine_support import (
    change,
    install,
    local_day,
    local_noon,
    make_persona,
    queue_text_lines,
    row,
    save,
    save_as_backup,
    showing,
    simple_state,
    state_of,
    tree,
)

LOG = dev_constants.HEARTBEAT_LOG_NAME
D = [local_noon(local_day(n)) for n in range(30)]
BAD_JSON = b'{"kind": "showing"'
NOT_OBJECT = b"[1, 2]"
BAD_UTF8 = b'{"kind": "caf\xff"}'
ZEROS = b"\x00" * 16
CONTENT_FAILURE = json.dumps({"kind": "bogus", "at": D[3].isoformat(), "emotions": {"joy": 1.0}}).encode()  # valid JSON, fails the event check


@pytest.fixture(autouse=True)
def _fresh_throttle(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(log_throttle, "_last", {})


def _day(n: int) -> str:
    return local_day(n).isoformat()


def _good(event) -> bytes:  # noqa: ANN001
    return (json.dumps(engine_files.event_to_json(event)) + "\n").encode("utf-8")


def _put(persona: Path, *chunks: bytes) -> Path:
    path = engine_files.queue_path(persona)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"".join(chunks))
    return path


def _lines(*lines: bytes) -> bytes:
    return b"".join(line + b"\n" for line in lines)


def _kept_files(persona: Path) -> list[Path]:
    folder = persona / dev_constants.DAMAGED_FILES_DIRNAME
    return sorted(p for p in folder.rglob("*.damaged.jsonl")) if folder.exists() else []


def _stamp_folders(persona: Path) -> list[Path]:
    folder = persona / dev_constants.DAMAGED_FILES_DIRNAME
    return sorted(folder.iterdir()) if folder.exists() else []


def _kept_records(persona: Path) -> list[dict]:
    return [r for path in _kept_files(persona) for r in read_jsonl(path)]


def _rows(persona: Path) -> list[dict]:
    return read_jsonl(persona / LOG) if (persona / LOG).exists() else []


def _persona(tmp_path: Path, name: str = "persona") -> Path:
    persona = make_persona(tmp_path / name)
    save(persona, simple_state(saved_at=D[3], day=_day(3)))
    return persona


def _state_json(persona: Path) -> dict:
    return engine_files.state_to_json(state_of(persona))


def _fail_kept_aside_append(monkeypatch: pytest.MonkeyPatch) -> None:
    real = json_io.append_jsonl

    def flaky(path, *args, **kwargs):  # noqa: ANN001, ANN002, ANN003
        if str(path).endswith(".damaged.jsonl"):
            raise OSError("read-only")
        return real(path, *args, **kwargs)

    monkeypatch.setattr(json_io, "append_jsonl", flaky)


def _two_stamps(monkeypatch: pytest.MonkeyPatch) -> None:
    stamps = iter(["2026-12-16T01-00-00.000000Z", "2026-12-16T02-00-00.000000Z", "2026-12-16T03-00-00.000000Z"])
    monkeypatch.setattr(json_io, "_filename_safe_timestamp", lambda _now: next(stamps))


# ---- C1, C2: read_queue stays a pure read and returns the damaged lines -------------------------------------------------------

_UNLOADABLE = pytest.param(
    b'{"x": ' + b"1" * (sys.get_int_max_str_digits() + 1) + b"}",
    marks=pytest.mark.skipif(sys.get_int_max_str_digits() == 0, reason="the interpreter's integer digit limit is off"),
    id="digits",
)


@pytest.mark.parametrize(
    "bad",
    [pytest.param(BAD_JSON, id="malformed"), pytest.param(NOT_OBJECT, id="not-object"), pytest.param(BAD_UTF8, id="bad-utf8"), pytest.param(ZEROS, id="zeros"), _UNLOADABLE],
)
def test_c1_read_queue_returns_each_kind_of_damaged_line_with_its_physical_line_number_and_writes_nothing(
    tmp_path: Path, bad: bytes
) -> None:
    persona = make_persona(tmp_path / "persona")
    _put(persona, _good(showing("m1", D[3])), b"\n", bad + b"\n", _good(showing("m2", D[3])))
    before = tree(persona)

    read = engine_files.read_queue(persona, from_line=0)

    assert [e.memory_id for e in read.events] == ["m1", "m2"] and read.end_line == 4
    assert read.damaged == ((3, bad.decode("utf-8", "surrogateescape")),)  # the blank line before it counts
    assert read.damaged[0][1].encode("utf-8", "surrogateescape") == bad
    assert tree(persona) == before and not (persona / dev_constants.DAMAGED_FILES_DIRNAME).exists()


def test_c2_what_is_not_damaged_and_what_a_position_skips(tmp_path: Path) -> None:
    persona = make_persona(tmp_path / "persona")
    path = _put(persona, _good(showing("m1", D[3])), BAD_JSON + b"\n", CONTENT_FAILURE + b"\n")
    with path.open("ab") as fh:
        fh.write(b'{"kind": "showing", "at": "2026')  # a torn last line: not a line yet

    read = engine_files.read_queue(persona, from_line=0)
    assert [e.memory_id for e in read.events] == ["m1"] and read.end_line == 3
    assert [number for number, _text in read.damaged] == [2]  # the content failure is dropped, not damaged; the torn tail is no line
    assert engine_files.read_queue(persona, from_line=2).damaged == ()  # a position after the damage skips it
    assert engine_files.read_queue(persona, from_line=3) == engine_files.QueueRead([], 3, ())
    # the queue was emptied since the position was saved: it is read again from line 0 and its damaged lines are new lines
    past = engine_files.read_queue(persona, from_line=99)
    assert [e.memory_id for e in past.events] == ["m1"] and [number for number, _text in past.damaged] == [2]


def test_c2_a_read_with_no_damaged_line_keeps_nothing_and_asks_no_decision(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    persona = make_persona(tmp_path / "persona")
    asked: list[Path] = []
    real = json_io.keep_aside_decision
    monkeypatch.setattr(json_io, "keep_aside_decision", lambda *a, **k: (asked.append(a[0]), real(*a, **k))[1])
    _put(persona, _good(showing("m1", D[3])))
    for read in (engine_files.read_queue(persona, from_line=0), engine_files.read_queue(tmp_path / "nowhere", from_line=0)):
        engine_files.keep_queue_damaged_aside(persona, read)
    _put(persona)  # an empty queue
    engine_files.keep_queue_damaged_aside(persona, engine_files.read_queue(persona, from_line=0))
    assert asked == [] and not (persona / dev_constants.DAMAGED_FILES_DIRNAME).exists() and _rows(persona) == []


# ---- C1, C3: the drain keeps the damaged lines aside, before it empties the queue -----------------------------------------------


def test_c3_the_drain_keeps_each_damaged_line_aside_folds_the_good_ones_and_empties_the_queue(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    persona = _persona(tmp_path)
    oracle = _persona(tmp_path, "oracle")
    good1, good2 = _good(showing("m1", D[3], {"joy": 6.0})), _good(showing("m2", D[3], {"joy": 2.0}))
    _put(persona, good1, BAD_JSON + b"\n", b"\n", good2, BAD_UTF8 + b"\n", NOT_OBJECT + b"\n", CONTENT_FAILURE + b"\n")
    _put(oracle, good1, good2)
    seen: list[list[bytes]] = []
    real_empty = engine_files.empty_queue

    def spy(persona_dir: Path) -> bool:
        seen.append([base64.b64decode(r["raw_b64"]) for r in _kept_records(persona)])
        return real_empty(persona_dir)

    monkeypatch.setattr(engine_files, "empty_queue", spy)

    install(persona, D[3]).note_active(D[3])
    monkeypatch.undo()
    install(oracle, D[3]).note_active(D[3])

    assert seen[0] == [BAD_JSON, BAD_UTF8, NOT_OBJECT]  # the keep-aside was on disk when the queue was emptied
    (stamp,) = _stamp_folders(persona)
    parse_filename_safe_timestamp(stamp.name)
    (kept,) = _kept_files(persona)
    assert kept == stamp / "state" / "emotion_pending.damaged.jsonl"
    records = read_jsonl(kept)
    assert [r["line"] for r in records] == [2, 5, 6]  # physical line numbers: the blank line (3) counts
    assert [base64.b64decode(r["raw_b64"]) for r in records] == [BAD_JSON, BAD_UTF8, NOT_OBJECT]
    assert all(r["from"] == "emotion_pending.jsonl" and set(r) == {"kept_at", "from", "line", "raw", "raw_b64"} for r in records)
    (report,) = _rows(persona)  # one row per drain, not per line
    (anomaly,) = report["anomalies"]
    assert (anomaly["kind"], anomaly["action"], anomaly["file"]) == ("json_parse_error", "kept_aside", "emotion_pending.jsonl")
    assert anomaly["quarantine_path"] == f"damaged_files/{stamp.name}/state/emotion_pending.damaged.jsonl"
    assert queue_text_lines(persona) == [] and state_of(persona).queue_line == 0
    assert _state_json(persona) == _state_json(oracle)  # the damaged lines' events are not applied, the good ones folded once
    assert not (persona / "rebuild_notice.json").exists() and state_of(persona).switch_over_at is None  # no rebuild follows


def test_c4_a_failed_keep_aside_keeps_the_queue_and_the_position_and_the_next_drain_retries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    persona = _persona(tmp_path)
    oracle = _persona(tmp_path, "oracle")
    good = _good(showing("m1", D[3], {"joy": 6.0}))
    queue_file = _put(persona, good, BAD_JSON + b"\n")
    _put(oracle, good)
    engine = install(persona, D[3])
    before_queue, before_state = queue_file.read_bytes(), tree(persona / "state")
    _fail_kept_aside_append(monkeypatch)

    engine.note_active(D[3])  # never raises

    assert queue_file.read_bytes() == before_queue
    assert {k: v for k, v in tree(persona / "state").items() if k != "emotion_pending.jsonl"} == {
        k: v for k, v in before_state.items() if k != "emotion_pending.jsonl"
    }
    assert state_of(persona).queue_line == 0 and _kept_records(persona) == []
    failures = [r["anomalies"][0] for r in _rows(persona)]
    assert [(a["kind"], a["action"], a["file"]) for a in failures] == [("io_fault", "alarmed_unrecoverable", "emotion_pending.jsonl")]

    monkeypatch.undo()
    engine.note_active(D[3])
    install(oracle, D[3]).note_active(D[3])
    assert [base64.b64decode(r["raw_b64"]) for r in _kept_records(persona)] == [BAD_JSON]
    assert queue_text_lines(persona) == [] and _state_json(persona) == _state_json(oracle)


def _backup_persona(tmp_path: Path, *, live: bool):  # noqa: ANN202
    persona = make_persona(tmp_path / "persona")
    save_as_backup(persona, simple_state(saved_at=D[3], joy=4.0, day=_day(3), switch_over_at=D[1] if live else None))
    return persona, install(persona, D[8])


@pytest.mark.parametrize("live", [pytest.param(True, id="switched"), pytest.param(False, id="not-switched")])
def test_c4_a_keep_aside_fault_after_a_good_catch_up_is_not_a_failed_catch_up(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, live: bool
) -> None:
    persona, engine = _backup_persona(tmp_path, live=live)
    queue_file = _put(persona, _good(showing("m1", D[7], {"joy": 6.0})), BAD_JSON + b"\n")
    before_queue, before_state = queue_file.read_bytes(), tree(persona / "state")
    _fail_kept_aside_append(monkeypatch)

    engine.note_active(D[8])

    assert engine._catch_up_failed is False  # the keep-aside is outside the catch-up: no `_mark_failed`, so no recovery rebuild
    assert queue_file.read_bytes() == before_queue and tree(persona / "state") == before_state | {"emotion_pending.jsonl": before_queue}
    assert len(_rows(persona)) == 1

    monkeypatch.undo()
    engine.note_active(D[8])
    assert [base64.b64decode(r["raw_b64"]) for r in _kept_records(persona)] == [BAD_JSON]
    assert queue_text_lines(persona) == [] and engine.status().caught_up


# ---- C2: only the drain keeps aside -------------------------------------------------------------------------------------------


def test_c2_the_direct_apply_and_a_failed_catch_up_keep_nothing_aside_and_the_drain_keeps_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    persona, engine = _backup_persona(tmp_path, live=False)
    _put(persona, _good(showing("m1", D[7], {"joy": 6.0})), BAD_JSON + b"\n")
    store = MemoryStore(persona / "memories.db")
    try:
        store.create(row(D[5], emotions={"joy": 6.0}))  # a direct apply on a backup state: the catch-up reads the queue from line 0
    finally:
        store.close()
    assert state_of(persona).reset_at == D[8]  # the catch-up ran
    # no queue line is kept here; the save of the state over its damaged main file sets that file aside (#838 7.1)
    assert _kept_files(persona) == []
    assert {a["file"] for r in _rows(persona) for a in r["anomalies"]} == {dev_constants.EMOTION_STATE_FILENAME}

    persona2, engine2 = _backup_persona(tmp_path / "second", live=False)
    _put(persona2, _good(showing("m1", D[7], {"joy": 6.0})), BAD_JSON + b"\n")

    def boom(*_args: object, **_kwargs: object) -> object:
        raise RuntimeError("the replay failed")

    monkeypatch.setattr(engine_rebuild, "catch_up", boom)
    engine2.note_active(D[8])
    engine2.note_active(D[8])  # a failing catch-up retried keeps nothing either
    assert not (persona2 / dev_constants.DAMAGED_FILES_DIRNAME).exists()
    monkeypatch.undo()
    engine2.note_active(D[8])
    assert [base64.b64decode(r["raw_b64"]) for r in _kept_records(persona2)] == [BAD_JSON]  # kept once, by the drain that succeeded


@pytest.mark.no_base_failure(
    reason="pins what the base already does and the step must keep: the rebuild's count of a queue it could not empty keeps nothing aside and never fails on a damaged line (the oracle against a keep-aside added to that read, M28)"
)
def test_c2_the_rebuilds_count_of_a_queue_it_could_not_empty_keeps_nothing_aside_and_never_fails_on_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    persona = make_persona(tmp_path / "persona")
    _put(persona, _good(showing("m1", D[3])), BAD_JSON + b"\n")

    def refuse(*_args: object, **_kwargs: object) -> None:
        raise PermissionError("the queue file is held")

    monkeypatch.setattr(engine_files, "write_jsonl", refuse)  # the emptying fails, so the rebuild counts the queue's lines
    _fail_kept_aside_append(monkeypatch)  # a keep-aside here would raise out of the rebuild

    engine_rebuild.rebuild(persona, "first", D[8], faded_emotions_of=lambda m: dict(m.emotions), modifier_of=lambda m: 1.0)

    assert state_of(persona).queue_line == 2  # [#838 s15 E7] the damaged line is not kept; the rebuild goes on as before
    assert not (persona / dev_constants.DAMAGED_FILES_DIRNAME).exists() and _rows(persona) == []


# ---- C5: the accepted duplicate (A-26's crash) --------------------------------------------------------------------------------


def test_c5_a_crash_before_the_queue_is_emptied_repeats_the_line_at_the_next_drain(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    persona = _persona(tmp_path)
    oracle = _persona(tmp_path, "oracle")
    good = _good(showing("m1", D[3], {"joy": 6.0}))
    queue_file = _put(persona, good, BAD_JSON + b"\n")
    _put(oracle, good)
    engine = install(persona, D[3])
    _two_stamps(monkeypatch)
    real_save = engine_files.save_state
    monkeypatch.setattr(engine_files, "save_state", lambda *a, **k: (_ for _ in ()).throw(OSError("disk full")))

    engine.note_active(D[3])  # the crash: the state save fails after the keep-aside

    assert queue_file.read_bytes() == good + BAD_JSON + b"\n" and state_of(persona).queue_line == 0
    assert len(_kept_records(persona)) == 1
    monkeypatch.setattr(engine_files, "save_state", real_save)
    engine.note_active(D[3])
    install(oracle, D[3]).note_active(D[3])

    records = _kept_records(persona)
    assert len(records) == 2 and records[0]["raw_b64"] == records[1]["raw_b64"] and len(_stamp_folders(persona)) == 2
    assert queue_text_lines(persona) == [] and _state_json(persona) == _state_json(oracle)  # the good event folded once


def test_c5_a_failed_emptying_keeps_the_position_and_the_next_drain_keeps_nothing_further(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    persona = _persona(tmp_path)
    oracle = _persona(tmp_path, "oracle")
    _put(persona, _good(showing("m1", D[3])), BAD_JSON + b"\n")
    _put(oracle, _good(showing("m1", D[3])))
    engine = install(persona, D[3])

    def refuse(*_args: object, **_kwargs: object) -> None:
        raise PermissionError("the queue file is held")

    monkeypatch.setattr(engine_files, "write_jsonl", refuse)
    engine.note_active(D[3])
    engine.note_active(D[3])

    assert state_of(persona).queue_line == 2 and len(_kept_records(persona)) == 1  # the position is past the damaged line
    assert engine_files.queue_path(persona).read_bytes() == _good(showing("m1", D[3])) + BAD_JSON + b"\n"  # the queue is not rewritten
    monkeypatch.undo()
    engine.note_active(D[3])
    install(oracle, D[3]).note_active(D[3])
    assert len(_kept_records(persona)) == 1 and queue_text_lines(persona) == []
    assert _state_json(persona) == _state_json(oracle)  # nothing folded twice


# ---- C18: the rows are what the alarm counts -----------------------------------------------------------------------------------


def test_c18_six_drains_that_each_keep_a_line_raise_the_alarm_and_one_drain_over_six_lines_does_not(tmp_path: Path) -> None:
    persona = _persona(tmp_path)
    engine = install(persona, D[3])
    for n in range(RECURRING_THRESHOLD - 1):
        _put(persona, _good(showing(f"m{n}", D[3])), BAD_JSON + b"\n")
        engine.note_active(D[3])
    assert compute_pending_alarms(persona) == []
    _put(persona, _good(showing("m9", D[3])), BAD_JSON + b"\n")
    engine.note_active(D[3])
    (alarm,) = compute_pending_alarms(persona)
    assert (alarm.file, alarm.occurrences_in_window) == ("emotion_pending.jsonl", RECURRING_THRESHOLD)

    other = _persona(tmp_path, "other")
    _put(other, *(BAD_JSON + b"\n" for _ in range(RECURRING_THRESHOLD)))
    install(other, D[3]).note_active(D[3])
    assert len(_kept_records(other)) == RECURRING_THRESHOLD and len(_rows(other)) == 1 and compute_pending_alarms(other) == []


# ---- C6, C7: read_changes repairs its change logs -----------------------------------------------------------------------------


def _change(at, joy: float) -> bytes:  # noqa: ANN001
    return (json.dumps(engine_files.event_to_json(change(at, {"joy": joy})))).encode("utf-8")


def _day_file(persona: Path, day: str, *lines: bytes, tail: bytes = b"") -> Path:
    folder = engine_files.changes_dir(persona)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{day}.jsonl"
    path.write_bytes(_lines(*lines) + tail)
    return path


def _joys(events) -> list[float]:  # noqa: ANN001
    return [e.emotions["joy"] for e in events]


_CHANGE_DAMAGE = [
    pytest.param(BAD_JSON, id="malformed"),
    pytest.param(NOT_OBJECT, id="not-object"),
    pytest.param(BAD_UTF8, id="bad-utf8"),
    pytest.param(ZEROS, id="zeros"),
    _UNLOADABLE,
]


@pytest.mark.parametrize("bad", _CHANGE_DAMAGE)
def test_c6_read_changes_keeps_a_damaged_line_aside_and_rewrites_the_file_from_its_good_lines(tmp_path: Path, bad: bytes) -> None:
    persona = make_persona(tmp_path / "persona")
    oracle = make_persona(tmp_path / "oracle")
    first, second = _change(D[3], 1.0), _change(D[3] + (D[4] - D[3]) / 2, 2.0)
    path = _day_file(persona, _day(3), first, b"", bad, second)
    _day_file(oracle, _day(3), first, second)

    got = engine_files.read_changes(persona, D[3])

    assert _joys(got) == _joys(engine_files.read_changes(oracle, D[3])) == [1.0, 2.0]
    assert path.read_bytes() == _lines(first, second)
    (kept,) = _kept_files(persona)
    assert kept.parent == _stamp_folders(persona)[0] / "state" / "emotion_changes" and kept.name == f"{_day(3)}.damaged.jsonl"
    (record,) = read_jsonl(kept)
    assert (record["from"], record["line"]) == (f"{_day(3)}.jsonl", 2) and base64.b64decode(record["raw_b64"]) == bad
    (report,) = _rows(persona)
    assert report["anomalies"][0]["file"] == f"{_day(3)}.jsonl" and report["anomalies"][0]["action"] == "kept_aside"
    # a second read finds nothing damaged and writes nothing
    stamped, mtime = len(_stamp_folders(persona)), path.stat().st_mtime_ns
    assert _joys(engine_files.read_changes(persona, D[3])) == [1.0, 2.0]
    assert (len(_stamp_folders(persona)), path.stat().st_mtime_ns, len(_rows(persona))) == (stamped, mtime, 1)


def test_c6_a_torn_last_line_a_content_failure_and_the_files_outside_the_window(tmp_path: Path) -> None:
    persona = make_persona(tmp_path / "persona")
    good = _change(D[3], 1.0)
    in_window = _day_file(persona, _day(3), good, CONTENT_FAILURE, tail=b'{"kind": "change", "at": "2026-0')
    old = _day_file(persona, _day(1), BAD_JSON, _change(D[1], 9.0))
    clean = _day_file(persona, _day(4), _change(D[4], 3.0))
    odd = engine_files.changes_dir(persona) / "notes.jsonl"
    odd.write_bytes(BAD_JSON + b"\n")
    clean_before = (clean.read_bytes(), clean.stat().st_mtime_ns)
    old_before, odd_before = old.read_bytes(), odd.read_bytes()

    assert _joys(engine_files.read_changes(persona, D[3])) == [1.0, 3.0]

    assert in_window.read_bytes() == _lines(good, CONTENT_FAILURE)  # the torn line goes; the content failure is valid JSON and stays
    assert (clean.read_bytes(), clean.stat().st_mtime_ns) == clean_before
    assert old.read_bytes() == old_before and odd.read_bytes() == odd_before
    (record,) = _kept_records(persona)
    assert (record["from"], record["line"]) == (f"{_day(3)}.jsonl", 3)


def test_c6_the_good_lines_are_written_back_exactly_as_they_were(tmp_path: Path) -> None:
    persona = make_persona(tmp_path / "persona")
    compact = json.dumps(engine_files.event_to_json(change(D[3], {"joy": 1.0})), separators=(",", ":")).encode("utf-8")
    spaced = json.dumps(engine_files.event_to_json(change(D[3], {"joy": 2.0})), indent=None, separators=(",  ", ": ")).encode("utf-8")
    path = _day_file(persona, _day(3), compact, BAD_JSON, spaced)
    assert _joys(engine_files.read_changes(persona, D[3])) == [1.0, 2.0]
    assert path.read_bytes() == _lines(compact, spaced)  # not re-serialised: the repair moves lines, it never rewrites their text


@pytest.mark.skipif(sys.platform == "win32", reason="permission bits are not a Windows notion")
def test_c6_the_rewritten_file_keeps_its_permission_bits(tmp_path: Path) -> None:
    persona = make_persona(tmp_path / "persona")
    path = _day_file(persona, _day(3), _change(D[3], 1.0), BAD_JSON)
    os.chmod(path, 0o640)
    engine_files.read_changes(persona, D[3])
    assert path.read_bytes() == _lines(_change(D[3], 1.0))  # the file was rewritten (it was not, before this step)
    assert stat.S_IMODE(path.stat().st_mode) == 0o640


def test_c7_a_failed_keep_aside_leaves_the_file_and_the_read_goes_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    persona = make_persona(tmp_path / "persona")
    path = _day_file(persona, _day(3), _change(D[3], 1.0), BAD_JSON, _change(D[3], 2.0))
    before = path.read_bytes()
    _fail_kept_aside_append(monkeypatch)
    with caplog.at_level(logging.WARNING, logger=engine_files.logger.name):
        got = engine_files.read_changes(persona, D[3])
    assert _joys(got) == [1.0, 2.0] and path.read_bytes() == before
    assert [m for m in (r.getMessage() for r in caplog.records) if str(path) in m and "could not be repaired" in m]


def test_c7_a_failed_rewrite_keeps_the_record_leaves_the_file_and_the_next_read_keeps_it_aside_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    persona = make_persona(tmp_path / "persona")
    path = _day_file(persona, _day(3), _change(D[3], 1.0), BAD_JSON, _change(D[3], 2.0))
    before = path.read_bytes()
    _two_stamps(monkeypatch)
    real = json_io.write_jsonl_bytes
    monkeypatch.setattr(json_io, "write_jsonl_bytes", lambda *a, **k: (_ for _ in ()).throw(OSError("replace failed")))

    assert _joys(engine_files.read_changes(persona, D[3])) == [1.0, 2.0]

    assert path.read_bytes() == before and len(_kept_records(persona)) == 1
    monkeypatch.setattr(json_io, "write_jsonl_bytes", real)
    engine_files.read_changes(persona, D[3])
    assert path.read_bytes() == _lines(_change(D[3], 1.0), _change(D[3], 2.0))
    records = _kept_records(persona)
    assert len(records) == 2 and records[0]["raw_b64"] == records[1]["raw_b64"] and len(_stamp_folders(persona)) == 2


@pytest.mark.no_base_failure(
    reason="pins what holds at the base too (nothing there rewrites a change log): a read that faults part-way is never rewritten short; it is the oracle against a repair read without RAISE mode (M26)"
)
def test_c7_a_read_that_faults_part_way_is_never_rewritten(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    persona = make_persona(tmp_path / "persona")
    path = _day_file(persona, _day(3), _change(D[3], 1.0), BAD_JSON, _change(D[3], 2.0))
    before = path.read_bytes()
    real = json_io._stream_raw

    def faulty(binary, source, strict, bad_lines, **kwargs):  # noqa: ANN001, ANN003
        stream = real(binary, source, strict, bad_lines, **kwargs)
        yield next(stream)
        yield next(stream)  # the damaged line is inside what was read before the fault: a repair of this short read would lose line 3
        raise OSError("disk fault")

    monkeypatch.setattr(json_io, "_stream_raw", faulty)

    got = engine_files.read_changes(persona, D[3])

    assert _joys(got) == [1.0, 2.0]  # the old read: what was read before the fault is used (the damaged line is skipped, not yielded)
    assert path.read_bytes() == before and _kept_files(persona) == []  # no repair from a short read


# ---- C8: the caller's lock is the only lock ------------------------------------------------------------------------------------


def test_c8_the_repair_runs_under_the_engine_lock_the_caller_holds(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(dev_constants, "EMOTION_LOCK_WAIT_S", 0.3)
    persona = _persona(tmp_path)
    path = _day_file(persona, _day(3), _change(D[3], 1.0), BAD_JSON)
    _put(persona, _good(showing("m1", D[3])), BAD_JSON + b"\n")
    engine = install(persona, D[3])

    with engine_files.state_lock(persona):  # a non-re-entrant lock: a second acquisition inside would time out
        assert _joys(engine_files.read_changes(persona, D[3])) == [1.0]
        engine._run_apply([], drain=True, now=D[3])

    assert path.read_bytes() == _lines(_change(D[3], 1.0))
    assert len(_kept_records(persona)) == 2 and queue_text_lines(persona) == []


def test_c8_the_catch_up_and_the_rebuild_repair_a_damaged_change_log_and_replay_as_without_it(
    tmp_path: Path,
) -> None:
    persona, engine = _backup_persona(tmp_path, live=False)
    oracle, oracle_engine = _backup_persona(tmp_path / "oracle", live=False)
    line = _change(D[5], 3.0)
    path = _day_file(persona, _day(5), line, BAD_JSON)
    _day_file(oracle, _day(5), line)

    engine.note_active(D[8])
    oracle_engine.note_active(D[8])

    assert path.read_bytes() == _lines(line) and len(_kept_records(persona)) == 1
    assert _state_json(persona) == _state_json(oracle)

    again = make_persona(tmp_path / "rebuilt")
    again_oracle = make_persona(tmp_path / "rebuilt_oracle")
    for target, lines in ((again, (line, BAD_JSON)), (again_oracle, (line,))):
        _day_file(target, _day(5), *lines)
        engine_rebuild.rebuild(
            target, "first", D[8], faded_emotions_of=lambda m: dict(m.emotions), modifier_of=lambda m: 1.0
        )
    assert len(_kept_records(again)) == 1 and _state_json(again) == _state_json(again_oracle)
