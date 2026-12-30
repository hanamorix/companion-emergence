"""#838 step 28b (spec 7.7, A-64, build answers B16Q1 and B16Q2): the daily copy of each append-only log and its put-back.

The step replaces a log's copy while the log holds every record of it, and otherwise puts the lost records back before it
touches the old copy. Also here: the two rewrites of these logs (``update_audit_state``, the yearly rotation) keep a damaged
line aside first. Synthetic files in a synthetic persona folder only.
"""

from __future__ import annotations

import errno
import gzip
import json
import os
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

import pytest

from brain import dev_constants
from brain.health import log_rotation
from brain.health.daily_copy import run_conversation_copies, run_daily_copies
from brain.health.jsonl_reader import UnloadableJsonlLineError
from brain.health.log_rotation import rotate_age_archive_yearly
from brain.initiate import audit
from brain.utils import file_lock as file_lock_module
from brain.utils import log_throttle
from brain.utils.file_lock import file_lock

ONE = b'{"n": 1}'
TWO = b'{"n": 2}'
THREE = b'{"n": 3}'
NEW = b'{"n": 4}'
NEWER = b'{"n": 5}'
BAD = b'{"n": 2'
BIG_INT = b'{"a": ' + b"1" * 4301 + b"}"  # valid JSON the parser cannot load (#646)


@pytest.fixture(autouse=True)
def _fresh_throttle(monkeypatch):
    monkeypatch.setattr(log_throttle, "_last", {})


@pytest.fixture
def persona(tmp_path) -> Path:
    folder = tmp_path / "home" / "personas" / "Bob"
    folder.mkdir(parents=True)
    return folder


def _body(*lines: bytes) -> bytes:
    return b"".join(line + b"\n" for line in lines)


def _copy_of(persona: Path, name: str) -> Path:
    return persona / dev_constants.BACKUPS_DIRNAME / name


def _actions(persona: Path) -> list[str]:
    log = persona / dev_constants.HEARTBEAT_LOG_NAME
    if not log.exists():
        return []
    return [a["action"] for line in log.read_text().splitlines() for a in json.loads(line)["anomalies"]]


def _kept(persona: Path, name: str) -> list[bytes]:
    folder = persona / dev_constants.DAMAGED_FILES_DIRNAME
    return [p.read_bytes() for p in folder.rglob(name)]


def _audit_row(audit_id: str, *, state: str = "pending", ts: str = "2026-12-01T10:00:00+00:00") -> bytes:
    return json.dumps(
        {
            "audit_id": audit_id,
            "candidate_id": f"c_{audit_id}",
            "ts": ts,
            "kind": "message",
            "subject": "s",
            "tone_rendered": "t",
            "decision": "send_quiet",
            "decision_reasoning": "r",
            "gate_check": {},
            "delivery": {"current_state": state, "state_transitions": []},
        }
    ).encode()


def _memory(memory_id: str, summary: str) -> bytes:
    return json.dumps({"memory_id": memory_id, "summary": summary}).encode()


LOGS = (
    "consolidation_archive.jsonl",
    "forgotten_memories.jsonl",
    "soul_audit.jsonl",
    "initiate_audit.jsonl",
    "initiate_d_calls.jsonl",
    "d_calibration.jsonl",
    "monologue_digest.jsonl",
    "consolidation_quarantine.jsonl",
)


def test_each_of_the_logs_gets_a_copy(persona):
    for name in LOGS:
        (persona / name).write_bytes(_body(ONE))
    run_daily_copies(persona)
    assert {name: _copy_of(persona, name).read_bytes() for name in LOGS} == dict.fromkeys(LOGS, _body(ONE))


def _changed_and_lost(name: str, field: str) -> tuple[str, list[bytes], list[bytes], list[bytes]]:
    """A table row: record r1 is changed and r2 is lost; the live version of r1 wins by its id."""
    first, changed, second = (json.dumps({field: i, "v": v}).encode() for i, v in [("r1", 1), ("r1", 2), ("r2", 1)])
    return name, [first, second], [changed], [changed, second]


def _grow(persona: Path, log: Path) -> None:
    log.write_bytes(log.read_bytes() + _body(NEW))


def _rotate(persona: Path, log: Path) -> None:
    assert rotate_age_archive_yearly(log, now=datetime(2026, 12, 22, tzinfo=UTC), timestamp_field="ts", persona_dir=persona)


def _change_state(persona: Path, log: Path) -> None:
    audit.update_audit_state(persona, audit_id="a1", new_state="dismissed", at="2026-12-22T10:00:00+00:00")


_OLD = _audit_row("a0", ts="2025-03-01T10:00:00+00:00")


@pytest.mark.parametrize(
    ("name", "lines", "change"),
    [
        ("soul_audit.jsonl", [ONE, TWO], _grow),
        ("soul_audit.jsonl", [b'{"n": 1, "ts": "2025-03-01T10:00:00+00:00"}', b'{"n": 2, "ts": "2026-03-01T10:00:00+00:00"}'], _rotate),
        ("initiate_audit.jsonl", [_OLD, _audit_row("a1")], _rotate),
        ("initiate_audit.jsonl", [_audit_row("a1"), _audit_row("a2")], _change_state),
    ],
    ids=["grew", "rotated-soul", "rotated-initiate", "state-change"],
)
def test_nothing_lost_replaces_the_copy_and_reports_nothing(persona, name, lines, change):
    log = persona / name
    log.write_bytes(_body(*lines))
    run_daily_copies(persona)
    change(persona, log)
    run_daily_copies(persona)
    assert _copy_of(persona, name).read_bytes() == log.read_bytes()
    assert _actions(persona) == []
    assert not (persona / dev_constants.DAMAGED_FILES_DIRNAME).exists()


_M_A, _M_B = _memory("m1", "first"), _memory("m1", "second")


@pytest.mark.parametrize(
    ("name", "before", "after", "expected"),
    [
        ("soul_audit.jsonl", [ONE, TWO, THREE], [], [ONE, TWO, THREE]),
        ("soul_audit.jsonl", [ONE, TWO, THREE], [NEW], [ONE, TWO, THREE, NEW]),
        ("soul_audit.jsonl", [ONE, TWO, THREE], [ONE], [ONE, TWO, THREE]),
        ("soul_audit.jsonl", [ONE, TWO, THREE], [ONE, NEW, NEWER], [ONE, TWO, THREE, NEW, NEWER]),
        ("soul_audit.jsonl", [ONE, TWO, THREE], None, [ONE, TWO, THREE]),
        ("soul_audit.jsonl", [ONE, TWO, THREE], [ONE, THREE, NEW], [ONE, TWO, THREE, NEW]),
        ("soul_audit.jsonl", [ONE, TWO, THREE], [ONE, BAD, THREE], [ONE, TWO, THREE]),
        ("soul_audit.jsonl", [ONE, TWO, TWO], [ONE, TWO], [ONE, TWO, TWO]),
        ("soul_audit.jsonl", [ONE, BAD, THREE], [], [ONE, THREE]),
        ("forgotten_memories.jsonl", [_M_A, _M_B], [_M_B], [_M_A, _M_B]),
        ("consolidation_archive.jsonl", [ONE, TWO], [BIG_INT, BAD], [ONE, TWO, BIG_INT]),
        ("monologue_digest.jsonl", [ONE, TWO], [TWO, NEW], [ONE, TWO, NEW]),
        _changed_and_lost("forgotten_memories.jsonl", "memory_id"),
        _changed_and_lost("initiate_audit.jsonl", "audit_id"),
        _changed_and_lost("initiate_d_calls.jsonl", "d_call_id"),
        _changed_and_lost("d_calibration.jsonl", "candidate_id"),
    ],
    ids=[
        "emptied", "emptied-then-appended", "cut", "cut-then-grown", "missing", "line-taken-out", "line-damaged",
        "one-of-two-equal", "bad-line-in-copy", "two-of-one-id", "unloadable-line-stays", "digest-line-lost",
        "live-wins-memory", "live-wins-audit", "live-wins-d-call", "live-wins-calibration",
    ],
)
def test_lost_records_are_put_back_and_the_old_copy_kept(persona, name, before, after, expected):
    log, copy = persona / name, _copy_of(persona, name)
    log.write_bytes(_body(*before))
    run_daily_copies(persona)
    if after is None:
        log.unlink()
    else:
        log.write_bytes(_body(*after))

    run_daily_copies(persona)

    assert log.read_bytes() == _body(*expected)
    assert copy.read_bytes() == _body(*expected)
    assert _kept(persona, name) == [_body(*before)]
    assert _actions(persona).count("records_put_back") == 1
    damaged = [line for line in after or [] if line == BAD]
    assert [json.loads(k)["raw"] for k in _kept(persona, name.replace(".jsonl", ".damaged.jsonl"))] == [d.decode() for d in damaged]

    rows = _actions(persona)
    run_daily_copies(persona)  # the next run is quiet: nothing is put back or reported twice
    assert (log.read_bytes(), _actions(persona), len(_kept(persona, name))) == (_body(*expected), rows, 1)


@pytest.mark.parametrize("unreadable", ["log", "copy", "archive", "archive-sized-zero"])
def test_a_file_that_cannot_be_read_changes_nothing_and_the_other_logs_go_on(persona, monkeypatch, unreadable):
    log, copy = persona / "soul_audit.jsonl", _copy_of(persona, "soul_audit.jsonl")
    log.write_bytes(_body(ONE, TWO))
    run_daily_copies(persona)
    log.write_bytes(_body(ONE))  # TWO looks lost
    # a folder in a file's place: it is there and cannot be read
    if unreadable == "archive-sized-zero":  # as Windows stats a folder
        real = log_rotation.stat_path

        def sized(path):
            st = real(path)
            return st._replace(size=0) if st is not None and st.is_dir else st

        monkeypatch.setattr(log_rotation, "stat_path", sized)
        unreadable = "archive"
    broken = {"log": log, "copy": copy, "archive": persona / "soul_audit.2025.jsonl.gz"}[unreadable]
    if broken.exists():
        broken.unlink()
    broken.mkdir()
    (broken / "held").write_bytes(b"x")
    (persona / "d_calibration.jsonl").write_bytes(_body(THREE))

    run_daily_copies(persona)

    if unreadable != "log":
        assert log.read_bytes() == _body(ONE)
    if unreadable != "copy":
        assert copy.read_bytes() == _body(ONE, TWO)
    assert _actions(persona) == ["alarmed_unrecoverable"]
    assert _copy_of(persona, "d_calibration.jsonl").read_bytes() == _body(THREE)


@pytest.mark.parametrize(
    ("code", "rows"),
    [(errno.EACCES if os.name == "nt" else errno.EWOULDBLOCK, []), (errno.ENOLCK, ["alarmed_unrecoverable"])],
    ids=["busy", "refused"],
)
def test_a_put_back_without_the_lock_waits_and_only_a_refusal_is_reported(persona, monkeypatch, code, rows):
    log, copy = persona / "soul_audit.jsonl", _copy_of(persona, "soul_audit.jsonl")
    log.write_bytes(_body(ONE, TWO))
    run_daily_copies(persona)
    log.write_bytes(_body(ONE))
    with file_lock(log):
        pass  # the sidecar exists
    sidecar = os.stat(f"{log}.lock").st_ino
    primitive = file_lock_module.msvcrt if os.name == "nt" else file_lock_module.fcntl
    attribute = "locking" if os.name == "nt" else "flock"
    real = getattr(primitive, attribute)

    def fails(fd, *args):
        if os.fstat(fd).st_ino == sidecar:
            raise OSError(code, "no lock")
        return real(fd, *args)

    with monkeypatch.context() as patched:
        patched.setattr(primitive, attribute, fails)
        run_daily_copies(persona)
        run_daily_copies(persona)
    assert (log.read_bytes(), copy.read_bytes(), _actions(persona)) == (_body(ONE), _body(ONE, TWO), rows)

    run_daily_copies(persona)  # the lock works again: the put-back happens
    assert log.read_bytes() == _body(ONE, TWO)


def test_a_row_lacking_a_key_is_carried_over_and_no_run_reports_it(persona):
    log = persona / "initiate_audit.jsonl"
    keyless = b'{"audit_id": "a9", "note": "no other key"}'
    log.write_bytes(_body(keyless, _audit_row("a1")))
    run_daily_copies(persona)

    _change_state(persona, log)
    run_daily_copies(persona)
    run_daily_copies(persona)

    assert json.loads(log.read_bytes().splitlines()[0]) == json.loads(keyless)
    assert b'"dismissed"' in log.read_bytes()
    assert _actions(persona) == []


@pytest.mark.parametrize("keeping_fails", [False, True], ids=["kept-aside", "keep-aside-fails"])
def test_a_state_change_keeps_a_damaged_line_aside_before_it_rewrites(persona, monkeypatch, keeping_fails):
    log = persona / "initiate_audit.jsonl"
    before = _body(_audit_row("a1"), BAD)
    log.write_bytes(before)

    def fail(*_args, **_kwargs):
        raise OSError("disk full")

    if keeping_fails:
        monkeypatch.setattr(audit, "keep_lines_aside", fail)
    _change_state(persona, log)

    if keeping_fails:
        assert log.read_bytes() == before
    else:
        assert BAD not in log.read_bytes() and b'"dismissed"' in log.read_bytes()
        assert [json.loads(k)["raw"] for k in _kept(persona, "initiate_audit.damaged.jsonl")] == [BAD.decode()]


@pytest.mark.parametrize("unloadable", [BIG_INT, b"\0\0" + BIG_INT], ids=["bare", "behind-nul-bytes"])
def test_a_state_change_leaves_a_file_with_an_unloadable_line_as_it_is(persona, unloadable):
    """#646, S75: the rewrite would drop the line, so it does not happen."""
    log = persona / "initiate_audit.jsonl"
    before = _body(_audit_row("a1"), unloadable, BAD)
    log.write_bytes(before)

    with pytest.raises(UnloadableJsonlLineError):
        _change_state(persona, log)

    assert log.read_bytes() == before
    assert not (persona / dev_constants.DAMAGED_FILES_DIRNAME).exists()


@pytest.mark.parametrize(
    ("name", "unloadable_stays"), [("initiate_audit.jsonl", True), ("soul_audit.jsonl", False)], ids=["fail-closed", "other"]
)
def test_the_yearly_rotation_keeps_damaged_lines_aside(persona, name, unloadable_stays):
    log = persona / name
    old, current = b'{"ts": "2025-03-01T10:00:00+00:00"}', b'{"ts": "2026-03-01T10:00:00+00:00"}'
    log.write_bytes(_body(old, BAD, BIG_INT, current))

    _rotate(persona, log)

    assert (BIG_INT in log.read_bytes().splitlines()) is unloadable_stays
    assert BAD not in log.read_bytes()
    aside = [json.loads(line)["raw"] for k in _kept(persona, name.replace(".jsonl", ".damaged.jsonl")) for line in k.splitlines()]
    assert aside == ([BAD.decode()] if unloadable_stays else [BAD.decode(), BIG_INT.decode()])
    with gzip.open(persona / name.replace(".jsonl", ".2025.jsonl.gz")) as archive:
        assert archive.read() == _body(old)


def test_a_state_change_recovers_the_record_inside_a_nul_damaged_line(persona):
    log = persona / "initiate_audit.jsonl"
    damaged = b"\0\0\0" + _audit_row("a1")
    log.write_bytes(_body(damaged, _audit_row("a2")))

    _change_state(persona, log)

    rows = [json.loads(line) for line in log.read_bytes().splitlines()]
    assert [(r["audit_id"], r["delivery"]["current_state"]) for r in rows] == [("a1", "dismissed"), ("a2", "pending")]
    assert [json.loads(k)["raw"] for k in _kept(persona, "initiate_audit.damaged.jsonl")] == [damaged.decode()]


def test_a_rotation_recovers_the_record_inside_a_nul_damaged_line(persona):
    log = persona / "soul_audit.jsonl"
    old, current = b'{"ts": "2025-03-01T10:00:00+00:00"}', b'{"ts": "2026-03-01T10:00:00+00:00"}'
    log.write_bytes(_body(b"\0\0\0" + old, current))

    _rotate(persona, log)

    assert log.read_bytes() == _body(current)
    with gzip.open(persona / "soul_audit.2025.jsonl.gz") as archive:
        assert archive.read() == _body(old)
    assert [json.loads(k)["raw"] for k in _kept(persona, "soul_audit.damaged.jsonl")] == [(b"\0\0\0" + old).decode()]


def test_a_rotation_that_cannot_keep_a_damaged_line_leaves_the_log(persona):
    log = persona / "soul_audit.jsonl"
    before = _body(b'{"ts": "2025-03-01T10:00:00+00:00"}', BAD)
    log.write_bytes(before)
    (persona / dev_constants.DAMAGED_FILES_DIRNAME).write_bytes(b"a file where the folder goes")

    with pytest.raises(OSError):
        _rotate(persona, log)

    assert log.read_bytes() == before
    assert not (persona / "soul_audit.2025.jsonl.gz").exists()


def _said(speaker: str, text: str) -> bytes:
    return json.dumps({"ts": f"2026-12-01T10:00:0{text[-1]}+00:00", "speaker": speaker, "text": text}).encode()


SUMMARY, FIRST, SECOND, THIRD = _said("summary", "so far 1"), _said("user", "turn 2"), _said("user", "turn 3"), _said("user", "turn 4")


@pytest.mark.parametrize(
    "archived, live, successor, rows",
    [
        # rolled over: the app moved every line of the copy, and a late message made the file anew
        pytest.param((FIRST, SECOND), (THIRD,), (SUMMARY,), 0, id="a-late-message-after-a-rollover"),
        # folded: the summary of the copy is archived, but the file held a later one, which is lost
        pytest.param((SUMMARY, FIRST), (SECOND,), (), 1, id="a-later-summary-lost"),
        pytest.param((FIRST, SECOND), (THIRD,), (), 1, id="a-summary-the-app-did-not-move"),
        pytest.param((FIRST, SECOND), (THIRD, BAD), (SUMMARY,), 1, id="a-damaged-line-in-the-new-file"),
    ],
)
def test_a_summary_put_back_is_reported_only_when_something_was_lost(persona, archived, live, successor, rows):
    sid, copied = "s1", (SUMMARY, FIRST, SECOND)
    for name, lines in (
        (f"backups/active_conversations/{sid}.jsonl", copied),
        (f"archived_conversations/{sid}.000.jsonl", archived),
        (f"active_conversations/{sid}.jsonl", live),
        ("active_conversations/s2.jsonl", successor),
    ):
        if lines:
            (persona / name).parent.mkdir(parents=True, exist_ok=True)
            (persona / name).write_bytes(_body(*lines))
    if successor:
        (persona / f"active_conversations/{sid}.rolled_to").write_text(json.dumps({"successor": "s2"}), encoding="utf-8")

    run_daily_copies(persona)
    run_conversation_copies(persona)

    assert (persona / f"active_conversations/{sid}.jsonl").read_bytes().startswith(SUMMARY + b"\n")
    assert _actions(persona).count("records_put_back") == rows


def test_the_compaction_tick_makes_the_copies_before_it_compacts(persona, monkeypatch):
    from brain.bridge.supervisor import _run_compaction_tick

    (persona / "soul_audit.jsonl").write_bytes(_body(ONE))
    copied_when_compacting: list[bool] = []

    @contextmanager
    def _nothing():
        yield

    def cascade(*_args, **_kwargs):
        copied_when_compacting.append(_copy_of(persona, "soul_audit.jsonl").exists())

    monkeypatch.setattr("brain.ingest.buffer.list_active_sessions", lambda _pd: ["s1"])
    monkeypatch.setattr("brain.chat.compaction.cascade_conversation", cascade)
    monkeypatch.setattr("brain.chat.rollover.maybe_weekly_rollover", lambda *a, **kw: None)

    _run_compaction_tick(persona, provider=None)

    assert copied_when_compacting == [True]
