"""#838 step 14 (spec 4.1 to 4.4, S75, A-25, A-16): the JSONL pass.

The pass moves the damaged lines readers skip out of the files: it keeps each line's exact bytes aside
(``json_io.keep_lines_aside``) and then rewrites the file from its good lines. In the fail-closed files (#646) a line the parser
cannot load stays where it is. Synthetic files and a synthetic persona folder only; no KINDLED_HOME is set (the persona folder
passed holds every file, so the keep-aside decision is PERSONA).
"""

from __future__ import annotations

import base64
import contextlib
import json
import logging
import os
import sys
import threading
from pathlib import Path

import pytest

from brain import dev_constants
from brain.bridge import job_progress
from brain.health import json_io, jsonl_nul_repair
from brain.health.json_io import (
    append_jsonl,
    iter_jsonl,
    iter_jsonl_raw,
    read_jsonl,
    write_jsonl_bytes,
)
from brain.health.jsonl_nul_repair import run_jsonl_nul_repair
from brain.health.jsonl_reader import UnloadableJsonlLineError, classify_line
from brain.ingest.buffer import acquire_compaction_lock, read_session
from brain.utils import damaged_files, log_throttle
from brain.utils.file_lock import file_lock
from tests import deep_nesting
from tests.deep_nesting import DEEP_MARKER

deep_is_unloadable = deep_nesting.deep_is_unloadable  # the shared fixture, taken by name

LOG = dev_constants.HEARTBEAT_LOG_NAME
GOOD1 = '{"id": "a",   "t": "café"}'.encode()  # odd spacing and non-ASCII: a rewrite must keep the exact bytes
GOOD2 = b'{"id": "b"}'
GOOD3 = b'{"id": "c"}'
BAD_JSON = b'{"id": "torn"'
BAD_UTF8 = b'{"id": "torn", "t": \xff\xfe}'
NOT_OBJECT = b"[1, 2]"
BIG_INT = b'{"a": ' + b"1" * 4301 + b"}"  # valid JSON the parser cannot load (the integer digit limit)
# Nesting the parser cannot load. How deep is "too deep" is not the same on every interpreter: CPython 3.12 and 3.13 count C
# frames against a fixed limit, 3.14 measures the C stack of the calling thread, so a 100,000-deep line raises RecursionError on a
# small stack and loads (as a list, a line that is not an object) on a large one. The test line is therefore a short valid line and
# the `deep_is_unloadable` fixture (tests/deep_nesting.py, shared) makes the parser raise the RecursionError the real parser
# raises; the real deep line has `test_c2_the_pass_and_the_reader_agree_on_a_really_deep_line`.
# [#838 s14 E13] Accepted edge: on a large stack a line nested that deep loads, so the pass and the readers (one `classify_line`)
# judge it a non-object line, skipped by every reader and moved aside by the pass; nothing differs between the pass and a reader.
DEEP = DEEP_MARKER.encode()

FAIL_CLOSED = [
    "soul_candidates.jsonl",
    "consolidation_archive.jsonl",
    "forgotten_memories.jsonl",
    "removed_arcs.jsonl",
    "active_conversations/s1.jsonl",
    "archived_conversations/s1.000.jsonl",
    "initiate_audit.jsonl",
    "initiate_candidates.jsonl",
]


@pytest.fixture(autouse=True)
def _fresh_throttle(monkeypatch):
    monkeypatch.setattr(log_throttle, "_last", {})




@pytest.fixture
def persona(tmp_path) -> Path:
    folder = tmp_path / "home" / "personas" / "Nell"
    folder.mkdir(parents=True)
    return folder


def _write(persona: Path, name: str, *lines: bytes) -> Path:
    p = persona / name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(b"".join(line + b"\n" for line in lines))
    return p


def _stamp_folders(persona: Path) -> list[Path]:
    folder = persona / dev_constants.DAMAGED_FILES_DIRNAME
    return sorted(folder.iterdir()) if folder.exists() else []


def _kept_files(persona: Path) -> list[Path]:
    folder = persona / dev_constants.DAMAGED_FILES_DIRNAME
    if not folder.exists():
        return []
    return sorted(p for p in folder.rglob("*") if p.is_file() and not p.name.endswith(".lock"))


def _kept_records(persona: Path) -> list[dict]:
    out: list[dict] = []
    for f in _kept_files(persona):
        out.extend(read_jsonl(f))
    return out


def _rows(persona: Path) -> list[dict]:
    return read_jsonl(persona / LOG) if (persona / LOG).exists() else []


def _anomalies(persona: Path) -> list[dict]:
    return [a for row in _rows(persona) for a in row.get("anomalies", [])]


def _snapshot(p: Path) -> tuple[bytes, int]:
    return p.read_bytes(), p.stat().st_mtime_ns


def _run_bounded(persona: Path):
    """The pass in a worker thread with a 30 s join, so a self-deadlock on the alarm log's lock is a failure, not a hung suite."""
    result: list = []
    worker = threading.Thread(target=lambda: result.append(run_jsonl_nul_repair(persona)), daemon=True)
    worker.start()
    worker.join(30)
    assert not worker.is_alive(), "the pass hung"
    return result[0]


# ---- C1: ordinary damaged lines are moved aside, in every kind of file -----------------------------------------------------

_FILES = ["heartbeats.log.jsonl", "x.jsonl.2", "memories/x.jsonl", *FAIL_CLOSED]
_DAMAGE = {"bad_json": BAD_JSON, "bad_utf8": BAD_UTF8, "not_object": NOT_OBJECT}


def _damaged_name(rel: str) -> str:
    name = Path(rel).name
    return (name[: -len(".jsonl")] if name.endswith(".jsonl") else name) + ".damaged.jsonl"


_C1_CASES = [(rel, list(_DAMAGE)[i % len(_DAMAGE)]) for i, rel in enumerate(_FILES)]  # every file, each kind of damage in turn


@pytest.mark.parametrize(("rel", "kind"), _C1_CASES, ids=[f"{Path(rel).name}-{kind}" for rel, kind in _C1_CASES])
def test_c1_an_ordinary_damaged_line_is_moved_aside_and_the_good_lines_keep_their_exact_bytes(persona, rel, kind):
    damaged = _DAMAGE[kind]
    p = _write(persona, rel, GOOD1, damaged, GOOD2, b"", GOOD3)
    before = list(iter_jsonl(p))

    report = _run_bounded(persona)

    good_bytes = b"".join(line + b"\n" for line in (GOOD1, GOOD2, GOOD3))
    data = p.read_bytes()
    assert data.startswith(good_bytes)
    if rel == LOG:  # the alarm log is the file the report row is appended to: the row is the only line after the good ones
        tail = data[len(good_bytes):].splitlines()
        assert len(tail) == 1 and json.loads(tail[0])["anomalies"][0]["action"] == "kept_aside"
    else:
        assert data == good_bytes
    assert list(iter_jsonl(p))[: len(before)] == before  # a reader returns the rows it returned before
    (stamp,) = _stamp_folders(persona)  # ONE stamp folder for the file
    parent = Path(rel).parent
    kept_file = stamp / parent / _damaged_name(rel)
    assert _kept_files(persona) == [kept_file]
    (record,) = read_jsonl(kept_file)
    assert base64.b64decode(record["raw_b64"]) == damaged
    assert record["line"] == 2 and record["from"] == Path(rel).name
    rows = [a for a in _anomalies(persona) if a["action"] == "kept_aside"]
    assert len(rows) == 1 and rows[0]["kind"] == "json_parse_error" and rows[0]["file"] == Path(rel).name
    assert report.kept_aside == {rel: 1} and report.failed == [] and report.skipped == [] and not report.paused


def test_c1_all_three_kinds_of_damage_in_one_file_are_moved_aside_in_order(persona):
    p = _write(persona, "x.jsonl", BAD_UTF8, GOOD1, BAD_JSON, GOOD2, NOT_OBJECT)

    run_jsonl_nul_repair(persona)

    assert p.read_bytes() == GOOD1 + b"\n" + GOOD2 + b"\n"
    assert [base64.b64decode(r["raw_b64"]) for r in _kept_records(persona)] == [BAD_UTF8, BAD_JSON, NOT_OBJECT]


def test_c1_a_last_good_line_with_no_final_newline_is_kept_and_gets_one(persona):
    p = persona / "x.jsonl"
    p.write_bytes(GOOD1 + b"\n" + BAD_JSON + b"\n" + GOOD2)  # no newline after the last line

    run_jsonl_nul_repair(persona)

    assert p.read_bytes() == GOOD1 + b"\n" + GOOD2 + b"\n"


def test_c1_a_session_buffer_reads_the_same_rows_before_and_after_the_pass(persona):
    rows = [
        json.dumps({"session_id": "s1", "speaker": "user", "text": t, "ts": f"2026-12-16T00:00:0{i}Z"}).encode()
        for i, t in enumerate(["hi", "there"])
    ]
    buffer = _write(persona, "active_conversations/s1.jsonl", rows[0], BAD_JSON, rows[1])
    before = read_session(persona, "s1")

    run_jsonl_nul_repair(persona)

    assert read_session(persona, "s1") == before and len(before) == 2
    assert buffer.read_bytes() == rows[0] + b"\n" + rows[1] + b"\n"  # and the damaged line is out of the file, kept aside
    assert [base64.b64decode(r["raw_b64"]) for r in _kept_records(persona)] == [BAD_JSON]


def test_c1_two_damaged_lines_of_one_file_are_one_kept_file_one_folder_and_one_row(persona):
    _write(persona, "x.jsonl", GOOD1, BAD_JSON, GOOD2, BAD_UTF8)

    run_jsonl_nul_repair(persona)

    (stamp,) = _stamp_folders(persona)
    (record_a, record_b) = read_jsonl(stamp / "x.damaged.jsonl")
    assert [record_a["line"], record_b["line"]] == [2, 4]
    assert len([a for a in _anomalies(persona) if a["action"] == "kept_aside"]) == 1


# ---- C2: the fail-closed files and the lines the parser cannot load ----------------------------------------------------------


_C2_CASES = [(rel, ("big_int", BIG_INT) if i % 2 == 0 else ("deep", DEEP)) for i, rel in enumerate(FAIL_CLOSED)]


@pytest.mark.parametrize(
    ("rel", "kind_line"), _C2_CASES, ids=[f"{Path(rel).name}-{kind_line[0]}" for rel, kind_line in _C2_CASES]
)
def test_c2_a_line_the_parser_cannot_load_stays_in_a_fail_closed_file_and_the_reader_still_aborts(
    persona, deep_is_unloadable, rel, kind_line
):
    line = kind_line[1]
    p = _write(persona, rel, GOOD1, line, GOOD2)
    before = _snapshot(p)

    report = run_jsonl_nul_repair(persona)

    assert _snapshot(p) == before  # bytes and modified time: not touched
    assert _stamp_folders(persona) == [] and _rows(persona) == []
    assert report.kept_aside == {} and report.failed == [] and report.skipped == []
    with pytest.raises(UnloadableJsonlLineError):
        list(iter_jsonl(p))


def test_c2_the_ordinary_line_is_moved_and_the_unloadable_one_stays_between_its_neighbours(persona, deep_is_unloadable):
    p = _write(persona, "soul_candidates.jsonl", GOOD1, BAD_JSON, BIG_INT, GOOD2, BAD_UTF8, DEEP, GOOD3)

    report = run_jsonl_nul_repair(persona)

    assert p.read_bytes() == b"".join(line + b"\n" for line in (GOOD1, BIG_INT, GOOD2, DEEP, GOOD3))
    assert sorted(base64.b64decode(r["raw_b64"]) for r in _kept_records(persona)) == sorted([BAD_JSON, BAD_UTF8])
    assert report.kept_aside == {"soul_candidates.jsonl": 2}


@pytest.mark.parametrize("line", [BIG_INT, DEEP], ids=["big_int", "deep"])
def test_c2_in_a_file_outside_the_set_the_same_line_is_moved_aside_like_any_damaged_line(persona, deep_is_unloadable, line):
    p = _write(persona, "x.jsonl", GOOD1, line, GOOD2)

    run_jsonl_nul_repair(persona)

    assert p.read_bytes() == GOOD1 + b"\n" + GOOD2 + b"\n"
    assert [base64.b64decode(r["raw_b64"]) for r in _kept_records(persona)] == [line]


def test_c2_the_marker_line_is_one_the_parser_cannot_load_because_of_a_recursion_error(deep_is_unloadable):
    verdict = classify_line(DEEP_MARKER)

    assert verdict.unloadable
    assert isinstance(verdict.exc, RecursionError)
    assert classify_line('{"id": "a"}').data == {"id": "a"}  # every other text still goes to the real parser


def test_c2_the_pass_and_the_reader_agree_on_a_really_deep_line(persona):
    """The real 100,000-deep line. Whether this interpreter's parser can load it depends on its version and on the C stack of
    the thread (CPython 3.14 measures the stack), so the test asks the parser in this thread and checks that the pass and the
    reader both go with that answer: a line the parser cannot load stays and the reader stops on it; a line that loads (as a
    list, so not an object) is an ordinary damaged line, moved aside and skipped by the reader."""
    really_deep = b"[" * 100_000 + b"]" * 100_000
    try:
        json.loads(really_deep)
        loads = True
    except RecursionError:
        loads = False
    p = _write(persona, "soul_candidates.jsonl", GOOD1, really_deep, GOOD2)
    before = _snapshot(p)

    report = run_jsonl_nul_repair(persona)

    if loads:
        assert p.read_bytes() == GOOD1 + b"\n" + GOOD2 + b"\n"
        assert [base64.b64decode(r["raw_b64"]) for r in _kept_records(persona)] == [really_deep]
        assert report.kept_aside == {"soul_candidates.jsonl": 1}
        assert [r["id"] for r in iter_jsonl(p)] == ["a", "b"]
    else:
        assert _snapshot(p) == before  # bytes and modified time: not touched
        assert _stamp_folders(persona) == [] and _rows(persona) == []
        assert report.kept_aside == {} and report.failed == [] and report.skipped == []
        with pytest.raises(UnloadableJsonlLineError):
            list(iter_jsonl(p))


def test_c2_a_nul_line_with_an_unloadable_piece_stays_whole_in_a_fail_closed_file(persona):
    line = b'{"a": ' + b"\0" + b"1" * 4301
    p = _write(persona, "soul_candidates.jsonl", GOOD1, line, GOOD2)
    before = _snapshot(p)

    run_jsonl_nul_repair(persona)

    assert _snapshot(p) == before and _stamp_folders(persona) == []


def test_c2b_the_fail_closed_names_are_the_names_their_owners_use():
    from brain.engines.consolidation import _ARCHIVE_FILENAME
    from brain.forgetting.graveyard import GRAVEYARD_FILENAME
    from brain.growth.arc_storage import GRAVEYARD_FILENAME as REMOVED_ARCS_FILENAME
    from brain.ingest.soul_queue import _SOUL_CANDIDATES_FILENAME
    from tests.source_tree import brain_sources

    # the two initiate files are literals at their owners (no constant): tie the list to the owners' source text
    sources = brain_sources()
    assert '"initiate_audit.jsonl"' in sources["brain/initiate/audit.py"]
    assert '"initiate_candidates.jsonl"' in sources["brain/initiate/emit.py"]
    for name in (
        _SOUL_CANDIDATES_FILENAME,
        _ARCHIVE_FILENAME,
        GRAVEYARD_FILENAME,
        REMOVED_ARCS_FILENAME,
        "initiate_audit.jsonl",
        "initiate_candidates.jsonl",
    ):
        assert damaged_files.is_fail_closed_jsonl((name,)), name
    assert damaged_files.is_fail_closed_jsonl(("active_conversations", "s1.jsonl"))
    assert damaged_files.is_fail_closed_jsonl(("archived_conversations", "s1.000.jsonl"))
    for parts in (
        ("soul_candidates.jsonl.bak",),
        ("x", "soul_candidates.jsonl"),
        ("active_conversations", "poison", "x.jsonl"),
        ("active_conversations", "s1.compacting"),
        ("chat_turns.log.jsonl",),
        (LOG,),
    ):
        assert not damaged_files.is_fail_closed_jsonl(parts), parts


# ---- C4: order and failures ------------------------------------------------------------------------------------------------


def test_c4a_the_keep_aside_is_on_disk_before_the_rewrite(persona, monkeypatch):
    p = _write(persona, "x.jsonl", GOOD1, BAD_JSON, GOOD2)
    seen: list[list[bytes]] = []
    real = json_io.write_jsonl_bytes  # the pass rewrites through `json_io.rewrite_jsonl_lines`, which calls this

    def spy(path, data, **kwargs):
        seen.append([base64.b64decode(r["raw_b64"]) for r in _kept_records(persona)])
        real(path, data, **kwargs)

    monkeypatch.setattr(json_io, "write_jsonl_bytes", spy)

    run_jsonl_nul_repair(persona)

    assert seen == [[BAD_JSON]] and p.read_bytes() == GOOD1 + b"\n" + GOOD2 + b"\n"


def _fail_kept_aside_appends(monkeypatch) -> None:
    real = json_io.append_jsonl

    def flaky(path, *args, **kwargs):
        if dev_constants.DAMAGED_FILES_DIRNAME in Path(path).parts:
            raise OSError("disk full")
        return real(path, *args, **kwargs)

    monkeypatch.setattr(json_io, "append_jsonl", flaky)


def test_c4b_a_failed_keep_aside_leaves_the_file_lists_it_goes_on_and_the_next_run_repairs_it(persona, monkeypatch):
    a = _write(persona, "a.jsonl", GOOD1, BAD_JSON, GOOD2)
    b = _write(persona, "b.jsonl", GOOD1, BAD_JSON, GOOD2)
    before_a = a.read_bytes()
    with monkeypatch.context() as m:
        _fail_kept_aside_appends(m)
        report = run_jsonl_nul_repair(persona)
    assert report.failed == ["a.jsonl", "b.jsonl"] and a.read_bytes() == before_a and b.read_bytes() == before_a
    failures = [x for x in _anomalies(persona) if x["kind"] == "io_fault"]
    assert [x["file"] for x in failures] == ["a.jsonl", "b.jsonl"]  # ONE row per file, none doubled by the pass
    report = run_jsonl_nul_repair(persona)
    assert report.failed == [] and a.read_bytes() == GOOD1 + b"\n" + GOOD2 + b"\n"


def test_c4c_a_failed_rewrite_leaves_the_line_and_the_next_run_keeps_it_aside_again(persona, monkeypatch):
    p = _write(persona, "x.jsonl", GOOD1, BAD_JSON, GOOD2)
    before = p.read_bytes()
    stamps = iter(["2026-12-16T01-00-00.000000Z", "2026-12-16T02-00-00.000000Z"])
    monkeypatch.setattr(json_io, "_filename_safe_timestamp", lambda _now: next(stamps))
    real = json_io.write_jsonl_bytes  # the pass rewrites through `json_io.rewrite_jsonl_lines`, which calls this
    calls = {"n": 0}

    def once(path, data, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            raise OSError("replace failed")
        real(path, data, **kwargs)

    monkeypatch.setattr(json_io, "write_jsonl_bytes", once)

    first = run_jsonl_nul_repair(persona)
    assert first.failed == ["x.jsonl"] and p.read_bytes() == before
    failures = [x for x in _anomalies(persona) if x["kind"] == "io_fault"]  # the failed rewrite is one failure row (6.1)
    assert len(failures) == 1 and failures[0]["file"] == "x.jsonl" and "replace failed" in failures[0]["detail"]
    second = run_jsonl_nul_repair(persona)

    assert second.failed == [] and p.read_bytes() == GOOD1 + b"\n" + GOOD2 + b"\n"
    records = _kept_records(persona)  # A-25's accepted duplicate: the same line, twice, in two kept-aside files
    assert [r["raw_b64"] for r in records] == [base64.b64encode(BAD_JSON).decode()] * 2
    assert len(_kept_files(persona)) == 2


def test_c4d_a_filesystem_that_refuses_the_lock_leaves_the_file_unchanged_and_lists_it(persona, monkeypatch):
    p = _write(persona, "x.jsonl", GOOD1, BAD_JSON, GOOD2)
    before = p.read_bytes()

    def refuse(_path, **_kw):
        raise OSError("locks are not supported")

    monkeypatch.setattr(jsonl_nul_repair, "file_lock", refuse)

    report = run_jsonl_nul_repair(persona)

    assert report.failed == ["x.jsonl"] and p.read_bytes() == before
    assert _kept_files(persona) == []  # nothing was kept aside and nothing rewritten
    failures = [x for x in _anomalies(persona) if x["kind"] == "io_fault"]
    assert len(failures) == 1 and failures[0]["file"] == "x.jsonl"
    run_jsonl_nul_repair(persona)  # a second failure of the same file inside the interval writes no second row
    assert len([x for x in _anomalies(persona) if x["kind"] == "io_fault"]) == 1


def test_c4e_a_second_run_changes_nothing(persona):
    p = _write(persona, "x.jsonl", GOOD1, BAD_JSON, GOOD2)
    run_jsonl_nul_repair(persona)
    snap, folders, rows = _snapshot(p), _stamp_folders(persona), _rows(persona)

    report = run_jsonl_nul_repair(persona)

    assert _snapshot(p) == snap and _stamp_folders(persona) == folders and _rows(persona) == rows
    assert report.kept_aside == {} and report.failed == []


def test_c4f_the_alarm_log_can_be_repaired_without_hanging_and_no_file_lock_is_held_during_the_keep_aside(persona, monkeypatch):
    log = _write(persona, LOG, GOOD1, BAD_JSON, GOOD2)
    free: list[bool] = []
    real = jsonl_nul_repair.keep_lines_aside

    def spy(path, persona_dir, lines, **kwargs):
        with file_lock(Path(path), blocking=False) as got:
            free.append(got)
        return real(path, persona_dir, lines, **kwargs)

    monkeypatch.setattr(jsonl_nul_repair, "keep_lines_aside", spy)
    result: list = []
    worker = threading.Thread(target=lambda: result.append(run_jsonl_nul_repair(persona)), daemon=True)
    worker.start()
    worker.join(20)

    assert not worker.is_alive(), "the pass hung on the alarm log's own lock"
    assert free == [True]
    assert result[0].kept_aside == {LOG: 1}
    lines = log.read_bytes().splitlines()
    assert lines[:2] == [GOOD1, GOOD2]
    assert json.loads(lines[2])["anomalies"][0]["action"] == "kept_aside"  # the pass's own row is kept, not rewritten away
    with file_lock(log, blocking=False) as got:  # the lock is free again
        assert got


def test_c4g_a_read_fault_leaves_the_file_alone_keeps_nothing_aside_and_lists_it(persona, monkeypatch):
    p = _write(persona, "x.jsonl", GOOD1, BAD_JSON, GOOD2)
    before = p.read_bytes()
    real = json_io._stream_raw
    calls = {"n": 0}

    def faulty(binary, source, strict, bad_lines, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:  # the unlocked scan sees the damage
            yield from real(binary, source, strict, bad_lines, **kwargs)
            return
        # the locked read: a fault mid-stream, below the reader's own recovery, so only `recover=RAISE` makes it an error
        yield next(real(binary, source, strict, bad_lines, **kwargs))
        raise OSError("read fault")

    monkeypatch.setattr(json_io, "_stream_raw", faulty)

    report = run_jsonl_nul_repair(persona)

    assert report.failed == ["x.jsonl"] and p.read_bytes() == before and _kept_files(persona) == []
    failures = [x for x in _anomalies(persona) if x["kind"] == "io_fault"]
    assert len(failures) == 1 and failures[0]["file"] == "x.jsonl"


def test_c4g_a_fault_in_the_unlocked_scan_is_the_same(persona, monkeypatch):
    p = _write(persona, "x.jsonl", GOOD1, BAD_JSON, GOOD2)
    before = p.read_bytes()

    def faulty(_path, **_kw):
        raise OSError("read fault")
        yield  # pragma: no cover

    monkeypatch.setattr(jsonl_nul_repair, "iter_jsonl_raw", faulty)

    report = run_jsonl_nul_repair(persona)

    assert report.failed == ["x.jsonl"] and p.read_bytes() == before


def _spy_after_keep_aside(monkeypatch, mutate) -> None:
    real = jsonl_nul_repair.keep_lines_aside

    def spy(path, persona_dir, lines, **kwargs):
        real(path, persona_dir, lines, **kwargs)
        mutate(Path(path))

    monkeypatch.setattr(jsonl_nul_repair, "keep_lines_aside", spy)


def test_c4h_a_good_line_appended_between_the_steps_is_kept(persona, monkeypatch):
    p = _write(persona, "x.jsonl", GOOD1, BAD_JSON, GOOD2)
    _spy_after_keep_aside(monkeypatch, lambda path: append_jsonl(path, {"id": "late"}))

    report = run_jsonl_nul_repair(persona)

    assert [r["id"] for r in iter_jsonl(p)] == ["a", "b", "late"] and report.kept_aside == {"x.jsonl": 1}


@pytest.mark.parametrize("new_line", [BAD_UTF8, BAD_JSON], ids=["new_text", "equal_text"])
def test_c4h_a_new_damaged_line_between_the_steps_is_not_rewritten_away(persona, monkeypatch, new_line):
    p = _write(persona, "x.jsonl", GOOD1, BAD_JSON, GOOD2)

    def mutate(path: Path) -> None:
        with path.open("ab") as fh:
            fh.write(new_line + b"\n")

    with monkeypatch.context() as m:
        _spy_after_keep_aside(m, mutate)
        report = run_jsonl_nul_repair(persona)
    assert report.skipped == ["x.jsonl"] and report.kept_aside == {}
    assert new_line + b"\n" in p.read_bytes()  # the new line is still in the file: it was never kept aside
    report = run_jsonl_nul_repair(persona)  # the next run takes it (and the old one again: the accepted duplicate)
    assert p.read_bytes() == GOOD1 + b"\n" + GOOD2 + b"\n" and report.kept_aside == {"x.jsonl": 2}


def test_c4h_a_file_deleted_between_the_steps_is_not_recreated(persona, monkeypatch):
    p = _write(persona, "x.jsonl", GOOD1, BAD_JSON, GOOD2)
    _spy_after_keep_aside(monkeypatch, lambda path: path.unlink())

    report = run_jsonl_nul_repair(persona)

    assert not p.exists() and report.failed == [] and report.kept_aside == {}


def test_c4i_a_name_that_is_not_a_session_id_is_repaired_with_the_file_lock_only(persona):
    p = _write(persona, "active_conversations/s1.000.jsonl", GOOD1, BAD_JSON, GOOD2)

    report = run_jsonl_nul_repair(persona)

    assert p.read_bytes() == GOOD1 + b"\n" + GOOD2 + b"\n" and report.failed == []
    assert not list((persona / "active_conversations").glob("*.compacting"))


def test_c4i_an_unexpected_error_in_one_file_does_not_stop_the_files_after_it(persona, monkeypatch):
    _write(persona, "a.jsonl", GOOD1, BAD_JSON)
    b = _write(persona, "b.jsonl", GOOD1, BAD_JSON)
    real = jsonl_nul_repair.decide_lines

    def boom(lines, failclosed):
        if boom.n == 0:
            boom.n += 1
            raise RuntimeError("a bug in one file's step")
        return real(lines, failclosed)

    boom.n = 0
    monkeypatch.setattr(jsonl_nul_repair, "decide_lines", boom)

    report = run_jsonl_nul_repair(persona)

    assert report.failed == ["a.jsonl"] and b.read_bytes() == GOOD1 + b"\n"
    assert [x["file"] for x in _anomalies(persona) if x["kind"] == "io_fault"] == ["a.jsonl"]


# ---- C5: locks -------------------------------------------------------------------------------------------------------------


def test_c5a_a_line_appended_after_the_first_scan_and_before_the_locked_read_is_kept(persona, monkeypatch):
    p = _write(persona, "x.jsonl", GOOD1, BAD_JSON, GOOD2)
    real = jsonl_nul_repair._has_bad_line

    def scan_then_append(path, **kw):
        found = real(path, **kw)
        append_jsonl(path, {"id": "late"})
        return found

    monkeypatch.setattr(jsonl_nul_repair, "_has_bad_line", scan_then_append)

    run_jsonl_nul_repair(persona)

    assert [r["id"] for r in iter_jsonl(p)] == ["a", "b", "late"]


def test_c5b_a_writer_holding_the_lock_mid_append_makes_the_pass_wait_and_a_completed_line_is_not_damaged(persona):
    p = _write(persona, "x.jsonl", GOOD1)
    half = b'{"id": "being-appended", "t": "x"'
    scanned = threading.Event()
    release = threading.Event()
    done = threading.Event()
    result: list = []

    def writer() -> None:
        with file_lock(p):
            with p.open("ab") as fh:
                fh.write(half)  # a torn tail: an append in flight
            scanned.set()
            release.wait(10)
            with p.open("ab") as fh:
                fh.write(b'}\n')

    def runner() -> None:
        result.append(run_jsonl_nul_repair(persona))
        done.set()

    w = threading.Thread(target=writer, daemon=True)
    w.start()
    assert scanned.wait(10)
    r = threading.Thread(target=runner, daemon=True)
    r.start()
    assert not done.wait(1.0), "the pass must wait for the writer's lock, not judge the torn tail"
    release.set()
    w.join(10)
    r.join(10)

    assert result and result[0].kept_aside == {} and _kept_files(persona) == []
    assert [x["id"] for x in iter_jsonl(p)] == ["a", "being-appended"]


def test_c5c_a_session_buffer_takes_the_marker_then_the_registry_lock_then_the_file_lock_and_releases_the_marker(
    persona, monkeypatch
):
    import brain.chat.session as session_mod

    p = _write(persona, "active_conversations/s1.jsonl", GOOD1, BAD_JSON, GOOD2)
    events: list[str] = []
    marker = persona / "active_conversations" / "s1.compacting"

    real_lock = jsonl_nul_repair.file_lock

    @contextlib.contextmanager
    def lock(path, **kw):
        events.append(f"file_lock:{marker.exists()}")
        with real_lock(path, **kw) as got:
            yield got
        events.append("file_lock_released")

    @contextlib.contextmanager
    def registry():
        events.append(f"registry:{marker.exists()}")
        yield
        events.append("registry_released")

    monkeypatch.setattr(jsonl_nul_repair, "file_lock", lock)
    monkeypatch.setattr(session_mod, "registry_lock", registry)

    run_jsonl_nul_repair(persona)

    # phase 1 and phase 3, each: the registry lock, then the file lock inside it, released in the reverse order, with the
    # marker held throughout
    one_phase = ["registry:True", "file_lock:True", "file_lock_released", "registry_released"]
    assert events == one_phase * 2
    assert not marker.exists()
    assert p.read_bytes() == GOOD1 + b"\n" + GOOD2 + b"\n"


def test_c5c_the_marker_is_released_when_the_step_raises(persona, monkeypatch):
    _write(persona, "active_conversations/s1.jsonl", GOOD1, BAD_JSON)
    _fail_kept_aside_appends(monkeypatch)

    report = run_jsonl_nul_repair(persona)

    assert report.failed == ["active_conversations/s1.jsonl"]
    assert not (persona / "active_conversations" / "s1.compacting").exists()


def test_c5c_a_marker_held_by_another_process_skips_the_file_and_is_left_in_place(persona):
    p = _write(persona, "active_conversations/s1.jsonl", GOOD1, BAD_JSON, GOOD2)
    other = _write(persona, "y.jsonl", GOOD1, BAD_JSON, GOOD2)
    assert acquire_compaction_lock(persona, "s1")  # this live process stands in for compaction
    marker = persona / "active_conversations" / "s1.compacting"
    held = marker.read_bytes()
    before = _snapshot(p)

    report = run_jsonl_nul_repair(persona)

    assert report.skipped == ["active_conversations/s1.jsonl"] and _snapshot(p) == before
    assert marker.read_bytes() == held  # never unlinked by the pass
    assert other.read_bytes() == GOOD1 + b"\n" + GOOD2 + b"\n"  # the other files are still repaired


def test_c5c_no_marker_is_made_for_any_other_file(persona, monkeypatch):
    x = _write(persona, "x.jsonl", GOOD1, BAD_JSON)
    archive = _write(persona, "archived_conversations/s1.000.jsonl", GOOD1, BAD_JSON)
    calls: list = []
    monkeypatch.setattr("brain.ingest.buffer.acquire_compaction_lock", lambda *a, **k: calls.append(a) or True)

    run_jsonl_nul_repair(persona)

    assert calls == []
    assert x.read_bytes() == archive.read_bytes() == GOOD1 + b"\n"  # both were repaired, with no marker asked for


# ---- C6: what the pass skips -----------------------------------------------------------------------------------------------

_NUL_BAD = b'{"x": ' + b"\0" * 6 + b"1}"  # a base-pass would clear this; a skip leaves it byte for byte


def test_c6_skipped_files_are_never_touched_and_a_walked_control_is_repaired(persona):
    skipped = [
        "damaged_files/2026-12-16T00-00-00.000000Z/x.jsonl",
        "recover-backup-2026-12-16/x.jsonl",
        "backups/x.jsonl",
        "Backups/y.jsonl",
        "state/emotion_pending.jsonl",
        *[f"{n}" for n in ("pending_candidates.jsonl", "pending_candidates.processing.jsonl", "pending_candidates.settled.jsonl", "pending_candidates.damaged.jsonl")],
        "x.jsonl.pre-618",
        "jsonl_nul_repair_state.json",
    ]
    for rel in skipped:
        _write(persona, rel, GOOD1, _NUL_BAD, BAD_JSON)
    gz = persona / "x.jsonl.1.gz"
    gz.write_bytes(b"\x1f\x8b\0\0\0\0")
    before = {rel: _snapshot(persona / rel) for rel in skipped}
    nested = ["memories/backups/x.jsonl", "memories/pending_candidates.jsonl", "memories/state/x.jsonl"]
    for rel in nested:
        _write(persona, rel, GOOD1, BAD_JSON)
    control = _write(persona, "control.jsonl", GOOD1, BAD_JSON)

    report = run_jsonl_nul_repair(persona)

    for rel in skipped:
        assert _snapshot(persona / rel) == before[rel], rel
    assert gz.read_bytes() == b"\x1f\x8b\0\0\0\0"
    for rel in [*nested, "control.jsonl"]:  # the skips are the persona root's: a sub-folder of the same name is walked
        assert (persona / rel).read_bytes() == GOOD1 + b"\n", rel
    assert control.read_bytes() == GOOD1 + b"\n"
    assert sorted(report.kept_aside) == sorted([*nested, "control.jsonl"])
    assert report.failed == [] and report.skipped == []  # the .gz and every skipped file were never opened


@pytest.mark.skipif(sys.platform == "win32", reason="symlinks need privileges on Windows")
def test_c6_a_symlinked_file_is_skipped(persona, tmp_path):
    target = tmp_path / "elsewhere.jsonl"
    target.write_bytes(GOOD1 + b"\n" + _NUL_BAD + b"\n")
    (persona / "link.jsonl").symlink_to(target)
    control = _write(persona, "control.jsonl", GOOD1, BAD_JSON)

    run_jsonl_nul_repair(persona)

    assert target.read_bytes() == GOOD1 + b"\n" + _NUL_BAD + b"\n" and (persona / "link.jsonl").is_symlink()
    assert control.read_bytes() == GOOD1 + b"\n"


def test_c6_the_kept_aside_files_the_pass_wrote_are_not_read_by_the_next_run(persona):
    _write(persona, "x.jsonl", GOOD1, BAD_JSON)
    run_jsonl_nul_repair(persona)
    folders = _stamp_folders(persona)

    report = run_jsonl_nul_repair(persona)

    assert _stamp_folders(persona) == folders and report.kept_aside == {}


@pytest.mark.skipif(sys.platform == "win32" or (hasattr(os, "geteuid") and os.geteuid() == 0), reason="needs POSIX permissions and a non-root user")
def test_c6_a_folder_that_cannot_be_listed_is_reported_and_the_run_goes_on(persona):
    _write(persona, "sub/x.jsonl", GOOD1, BAD_JSON)
    control = _write(persona, "control.jsonl", GOOD1, BAD_JSON)
    (persona / "sub").chmod(0o000)
    try:
        report = run_jsonl_nul_repair(persona)
    finally:
        (persona / "sub").chmod(0o755)

    assert "sub" in report.failed and control.read_bytes() == GOOD1 + b"\n"


# ---- C7: the pause hook ----------------------------------------------------------------------------------------------------


def test_c7_the_hook_is_asked_between_files_with_no_lock_held_and_a_stop_leaves_the_rest(persona):
    a = _write(persona, "a.jsonl", GOOD1, BAD_JSON)
    b = _write(persona, "b.jsonl", GOOD1, BAD_JSON)
    c = _write(persona, "c.jsonl", GOOD1, BAD_JSON)
    asked: list[bool] = []

    def hook() -> bool:
        for f in (a, b, c):
            with file_lock(f, blocking=False) as got:
                assert got, "a file lock was held while the pause hook ran"
        asked.append(True)
        return len(asked) == 2

    report = run_jsonl_nul_repair(persona, should_pause=hook)

    assert len(asked) == 2  # never before the first file
    assert report.paused and report.scanned == 2
    assert a.read_bytes() == GOOD1 + b"\n" and b.read_bytes() == GOOD1 + b"\n"
    assert c.read_bytes() == GOOD1 + b"\n" + BAD_JSON + b"\n"  # the rest is left for the next run
    report = run_jsonl_nul_repair(persona, should_pause=lambda: False)
    assert not report.paused and c.read_bytes() == GOOD1 + b"\n"


def test_c7_no_hook_never_pauses(persona):
    _write(persona, "a.jsonl", GOOD1, BAD_JSON)
    _write(persona, "b.jsonl", GOOD1, BAD_JSON)

    assert not run_jsonl_nul_repair(persona).paused


def test_c7b_every_cycle_scans_every_file_and_same_length_damage_with_the_old_size_and_time_is_found(persona, monkeypatch):
    p = _write(persona, "x.jsonl", GOOD1, b'{"id": "b"}', GOOD3)
    scans: list[Path] = []
    real = jsonl_nul_repair._has_bad_line
    monkeypatch.setattr(jsonl_nul_repair, "_has_bad_line", lambda path, **kw: scans.append(path) or real(path, **kw))
    run_jsonl_nul_repair(persona)
    run_jsonl_nul_repair(persona)
    assert scans == [p, p]  # an unchanged clean file is scanned again

    st = p.stat()
    damaged = p.read_bytes().replace(b'{"id": "b"}', b'{"id": "b" ')  # same length
    p.write_bytes(damaged)
    os.utime(p, ns=(st.st_atime_ns, st.st_mtime_ns))
    assert p.stat().st_size == st.st_size and p.stat().st_mtime_ns == st.st_mtime_ns

    report = run_jsonl_nul_repair(persona)

    assert report.kept_aside == {"x.jsonl": 1} and p.read_bytes() == GOOD1 + b"\n" + GOOD3 + b"\n"


# ---- B7 S14M: the saved resume position ------------------------------------------------------------------------------------
# A repair writes `heartbeats.log.jsonl` (its report row) into the persona folder, so tests name the files they expect repaired and
# the position they expect saved; none of them counts files.

PROGRESS = jsonl_nul_repair._PROGRESS_JOB


def _position(persona: Path) -> dict:
    return job_progress.load_progress(persona, PROGRESS)


def _stop_after_the_first_file():
    return lambda: True  # asked only before a file that is not the run's first


def _damaged_tree(persona: Path) -> list[str]:
    """Six files in the walk's order (files of a folder before its sub-folders), each with one damaged line."""
    order = ["m.jsonl", "z.jsonl", "a/a1.jsonl", "a/q.jsonl", "a/b/d.jsonl", "k/x.jsonl"]
    for rel in order:
        _write(persona, rel, GOOD1, BAD_JSON)
    return order


def test_b7_c1_a_stopped_run_saves_the_file_it_finished_and_leaves_the_rest(persona):
    a = _write(persona, "a.jsonl", GOOD1, BAD_JSON)
    b = _write(persona, "b.jsonl", GOOD1, BAD_JSON)
    c = _write(persona, "c.jsonl", GOOD1, BAD_JSON)

    report = run_jsonl_nul_repair(persona, should_pause=_stop_after_the_first_file())

    assert report.paused and report.kept_aside == {"a.jsonl": 1}
    assert _position(persona) == {"after": "a.jsonl"}
    assert a.read_bytes() == GOOD1 + b"\n"
    assert b.read_bytes() == GOOD1 + b"\n" + BAD_JSON + b"\n" and c.read_bytes() == GOOD1 + b"\n" + BAD_JSON + b"\n"
    assert not (persona / "cadence" / "forgetting_progress.json").exists()  # its own job name, not forgetting's


def test_b7_c2_the_next_run_starts_after_the_saved_file_and_clears_the_position_at_the_end(persona):
    a = _write(persona, "a.jsonl", GOOD1, BAD_JSON)
    _write(persona, "b.jsonl", GOOD1, BAD_JSON)
    c = _write(persona, "c.jsonl", GOOD1, BAD_JSON)
    run_jsonl_nul_repair(persona, should_pause=_stop_after_the_first_file())
    a.write_bytes(GOOD1 + b"\n" + BAD_JSON + b"\n")  # damaged again: a second visit to it would show

    report = run_jsonl_nul_repair(persona)

    assert not report.paused and report.kept_aside == {"b.jsonl": 1, "c.jsonl": 1}
    assert a.read_bytes() == GOOD1 + b"\n" + BAD_JSON + b"\n" and c.read_bytes() == GOOD1 + b"\n"
    assert _position(persona) == {} and not (persona / "cadence" / f"{PROGRESS}_progress.json").exists()


def test_b7_c3_the_key_is_the_real_walks_order(persona):
    order = _damaged_tree(persona)

    walked = [p.relative_to(persona).as_posix() for p in jsonl_nul_repair._candidates(persona, [])]
    keys = [jsonl_nul_repair._walk_key(tuple(rel.split("/"))) for rel in walked]

    assert walked == order  # files of a folder first, then its sub-folders, recursively
    assert keys == sorted(keys) and len(set(keys)) == len(keys)
    assert sorted(order) != order  # a plain sort of the paths is NOT this order (a/ before z.jsonl), so the key is not a path sort


@pytest.mark.parametrize("anchor", range(6), ids=["m", "z", "a1", "q", "d", "x"])
def test_b7_c3_a_run_resumed_after_any_file_visits_exactly_the_files_after_it(persona, anchor):
    order = _damaged_tree(persona)
    job_progress.save_progress(persona, PROGRESS, {"after": order[anchor]})

    report = run_jsonl_nul_repair(persona)

    assert sorted(report.kept_aside) == sorted(order[anchor + 1 :])
    assert _position(persona) == {}


def test_b7_c3_a_run_stopped_inside_a_sub_folder_saves_its_whole_path_and_resumes_after_it(persona):
    order = _damaged_tree(persona)
    asked: list[bool] = []

    def stop_before_the_fourth_file() -> bool:
        asked.append(True)
        return len(asked) == 3

    first = run_jsonl_nul_repair(persona, should_pause=stop_before_the_fourth_file)

    assert first.paused and sorted(first.kept_aside) == sorted(order[:3])
    assert _position(persona) == {"after": "a/a1.jsonl"}
    (persona / "a" / "a1.jsonl").write_bytes(GOOD1 + b"\n" + BAD_JSON + b"\n")  # damaged again: a second visit would show

    second = run_jsonl_nul_repair(persona)

    assert sorted(second.kept_aside) == sorted(order[3:])  # a/q, a/b/d, k/x: nothing before the saved file, nothing missed
    assert (persona / "a" / "a1.jsonl").read_bytes() == GOOD1 + b"\n" + BAD_JSON + b"\n"


def test_b7_c3_a_position_whose_file_is_gone_resumes_at_the_first_file_after_it(persona):
    for name in ("a.jsonl", "h.jsonl", "k.jsonl"):
        _write(persona, name, GOOD1, BAD_JSON)
    job_progress.save_progress(persona, PROGRESS, {"after": "g.jsonl"})  # no such file

    report = run_jsonl_nul_repair(persona)

    assert sorted(report.kept_aside) == ["h.jsonl", "k.jsonl"]


def test_b7_c4_every_stopped_run_advances_and_the_last_one_clears(persona):
    names = ["a.jsonl", "b.jsonl", "c.jsonl"]
    for name in names:
        _write(persona, name, GOOD1, BAD_JSON)
    seen: list[str] = []

    for _ in range(len(names) + 3):  # a bound, never reached
        report = run_jsonl_nul_repair(persona, should_pause=lambda: True)
        position = _position(persona).get("after")
        if not report.paused:
            break
        assert report.scanned == 1  # the hook is never asked before a run's first file, so a run always advances
        assert position is not None and (not seen or position > seen[-1])
        seen.append(position)
    else:
        raise AssertionError("the runs never finished")

    assert seen[:3] == names and _position(persona) == {}
    assert all((persona / n).read_bytes() == GOOD1 + b"\n" for n in names)


@pytest.mark.parametrize(
    "saved",
    [{}, {"after": 5}, {"after": ""}, {"after": ["a.jsonl"]}, "not json{{{"],
    ids=["empty", "number", "blank", "list", "garbage"],
)
def test_b7_c5_a_missing_or_odd_position_starts_at_the_first_file(persona, saved):
    _write(persona, "a.jsonl", GOOD1, BAD_JSON)
    _write(persona, "b.jsonl", GOOD1, BAD_JSON)
    path = persona / "cadence" / f"{PROGRESS}_progress.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(saved if isinstance(saved, str) else json.dumps(saved))

    report = run_jsonl_nul_repair(persona)

    assert sorted(report.kept_aside) == ["a.jsonl", "b.jsonl"]


def test_b7_c5_a_position_after_the_last_file_scans_nothing_and_clears_itself(persona):
    a = _write(persona, "a.jsonl", GOOD1, BAD_JSON)
    job_progress.save_progress(persona, PROGRESS, {"after": "zzz.jsonl"})

    report = run_jsonl_nul_repair(persona)

    assert report.scanned == 0 and not report.paused and a.read_bytes() == GOOD1 + b"\n" + BAD_JSON + b"\n"
    assert _position(persona) == {}
    assert run_jsonl_nul_repair(persona).kept_aside == {"a.jsonl": 1}  # the next run starts at the top


def test_b7_c6_a_run_that_finishes_leaves_no_position(persona):
    _write(persona, "a.jsonl", GOOD1, BAD_JSON)
    _write(persona, "b.jsonl", GOOD1)

    run_jsonl_nul_repair(persona)
    assert _position(persona) == {}
    run_jsonl_nul_repair(persona, should_pause=lambda: False)
    assert _position(persona) == {}


def test_b7_c6_a_clean_file_and_a_failed_file_move_the_position_too(persona, monkeypatch):
    _write(persona, "a.jsonl", GOOD1)  # clean: nothing is repaired
    _write(persona, "b.jsonl", GOOD1, BAD_JSON)
    _write(persona, "c.jsonl", GOOD1, BAD_JSON)
    run_jsonl_nul_repair(persona, should_pause=lambda: True)
    assert _position(persona) == {"after": "a.jsonl"}

    def refuse(*_a, **_k):
        raise OSError("disk full")

    monkeypatch.setattr(jsonl_nul_repair, "keep_lines_aside", refuse)
    report = run_jsonl_nul_repair(persona, should_pause=lambda: True)  # b fails; the run stops before c

    assert report.failed == ["b.jsonl"] and report.paused
    assert _position(persona) == {"after": "b.jsonl"}


def test_b7_c6_a_hook_that_raises_leaves_the_position_of_the_last_finished_file(persona):
    _write(persona, "a.jsonl", GOOD1, BAD_JSON)
    _write(persona, "b.jsonl", GOOD1, BAD_JSON)

    def boom() -> bool:
        raise RuntimeError("the hook failed")

    with pytest.raises(RuntimeError):
        run_jsonl_nul_repair(persona, should_pause=boom)

    assert _position(persona) == {"after": "a.jsonl"}  # nothing cleared, nothing saved past the finished file


def test_b7_c6_a_crash_inside_a_file_saves_no_position_for_it(persona, monkeypatch):
    _write(persona, "a.jsonl", GOOD1, BAD_JSON)

    def crash(*_a, **_k):
        raise RuntimeError("the process died inside the file")

    monkeypatch.setattr(jsonl_nul_repair, "_repair_one", crash)
    with pytest.raises(RuntimeError):
        run_jsonl_nul_repair(persona)

    assert _position(persona) == {}  # the file was not finished, so a resume does it again


def test_b7_c6_a_crash_in_a_resumed_run_leaves_the_saved_position_as_it_was(persona, monkeypatch):
    _write(persona, "a.jsonl", GOOD1, BAD_JSON)
    _write(persona, "b.jsonl", GOOD1, BAD_JSON)
    job_progress.save_progress(persona, PROGRESS, {"after": "a.jsonl"})

    def crash(*_a, **_k):
        raise RuntimeError("the process died inside the file")

    monkeypatch.setattr(jsonl_nul_repair, "_repair_one", crash)
    with pytest.raises(RuntimeError):
        run_jsonl_nul_repair(persona)

    assert _position(persona) == {"after": "a.jsonl"}  # the run neither cleared nor moved it


def test_b7_c6_a_file_left_for_the_next_cycle_still_moves_the_position_past_it(persona):
    held = _write(persona, "active_conversations/s1.jsonl", GOOD1, BAD_JSON)
    _write(persona, "active_conversations/s2.jsonl", GOOD1, BAD_JSON)
    assert acquire_compaction_lock(persona, "s1")  # this live process stands in for compaction
    before = _snapshot(held)

    report = run_jsonl_nul_repair(persona, should_pause=lambda: True)

    assert report.skipped == ["active_conversations/s1.jsonl"] and report.paused and _snapshot(held) == before
    assert _position(persona) == {"after": "active_conversations/s1.jsonl"}  # the run moves on; the file waits for the next cycle


# ---- C10 / C11: throttled warnings, the file's mode -------------------------------------------------------------------------


def _bad_file_warnings(caplog) -> list[logging.LogRecord]:
    return [r for r in caplog.records if r.levelno == logging.WARNING and "skipping" in r.getMessage()]


def test_c10_reading_one_damaged_file_ten_times_warns_once_through_either_reader(persona, caplog):
    p = _write(persona, "x.jsonl", GOOD1, BAD_JSON, GOOD2)
    caplog.set_level(logging.DEBUG)

    for _ in range(5):
        read_jsonl(p)  # json_io's reader
        list(iter_jsonl_raw(p))
    from brain.health.jsonl_reader import iter_jsonl_skipping_corrupt

    for _ in range(5):
        list(iter_jsonl_skipping_corrupt(p))  # jsonl_reader's reader

    assert len(_bad_file_warnings(caplog)) == 1  # one key per file for both readers
    assert any(r.levelno == logging.DEBUG and "skipping" in r.getMessage() for r in caplog.records)
    assert all(not r.exc_info for r in caplog.records if "skipping" in r.getMessage())  # no traceback: no exception is active
    msg = _bad_file_warnings(caplog)[0].getMessage()
    assert "line 2" in msg and str(p) in msg and "Expecting" in msg and "torn" in msg  # line number, file, reason, content


def test_c10_a_second_damaged_file_warns_for_itself_and_each_kind_of_bad_line_is_throttled(persona, caplog):
    a = _write(persona, "a.jsonl", GOOD1, BAD_JSON, BAD_UTF8, NOT_OBJECT)
    b = _write(persona, "b.jsonl", GOOD1, NOT_OBJECT)
    caplog.set_level(logging.DEBUG)

    from brain.health.jsonl_reader import iter_jsonl_skipping_corrupt

    list(iter_jsonl_skipping_corrupt(a))
    list(iter_jsonl_skipping_corrupt(b))

    warned = _bad_file_warnings(caplog)
    assert len(warned) == 2 and str(a) in warned[0].getMessage() and str(b) in warned[1].getMessage()
    assert "non-dict" in warned[1].getMessage()


def test_c10_each_reader_warns_once_per_file_not_once_for_all_files(persona, caplog):
    a = _write(persona, "a.jsonl", GOOD1, BAD_JSON, BAD_UTF8)
    b = _write(persona, "b.jsonl", GOOD1, NOT_OBJECT)
    caplog.set_level(logging.DEBUG)

    for p in (a, b):
        list(iter_jsonl_raw(p))
        list(iter_jsonl_raw(p))

    warned = _bad_file_warnings(caplog)  # json_io's raw reader: the first bad line of each file, once
    assert len(warned) == 2 and str(a) in warned[0].getMessage() and str(b) in warned[1].getMessage()


def test_c10_the_window_reader_is_throttled_the_same_way(persona, caplog):
    p = _write(persona, "x.jsonl", GOOD1, BAD_JSON, BAD_UTF8, GOOD2)
    caplog.set_level(logging.DEBUG)

    json_io.read_jsonl_tail(p, 10)
    json_io.read_jsonl_tail(p, 10)

    assert len(_bad_file_warnings(caplog)) == 1  # two reads, two bad lines in the window: one WARNING for the file


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX permission bits")
def test_c11_a_rewritten_file_keeps_its_permission_bits(persona):
    p = _write(persona, "x.jsonl", GOOD1, BAD_JSON)
    p.chmod(0o600)

    run_jsonl_nul_repair(persona)

    assert p.read_bytes() == GOOD1 + b"\n" and (p.stat().st_mode & 0o777) == 0o600


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX permission bits")
def test_c11_write_jsonl_bytes_takes_the_mode_of_the_new_file(tmp_path):
    p = tmp_path / "m.jsonl"

    write_jsonl_bytes(p, b'{"a": 1}\n', mode=0o600)

    assert (p.stat().st_mode & 0o777) == 0o600 and p.read_bytes() == b'{"a": 1}\n'
