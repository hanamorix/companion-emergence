"""#838 step 16 (spec 9.1, A-28): the yearly archives, one read, the order of 9.1, the pass's archive walk.

Synthetic audit rows and a synthetic persona folder only (the persona folder passed holds every archive, so the keep-aside decision
is PERSONA; no KINDLED_HOME is set). Damaged archives are built from gzip members so what decompresses before the damage is known:
``tail`` = a valid member of rows 0 to 2 followed by garbage (the stream raises after row 2), ``truncated`` = a valid stream cut
short (how much decompresses depends on zlib, so only set relations are asserted), ``zero`` = zero bytes, ``garbage`` = not gzip.
"""

from __future__ import annotations

import gzip
import json
import os
import threading
from datetime import UTC, datetime
from pathlib import Path

import pytest

from brain.bridge.supervisor import _run_log_rotation_tick
from brain.health import json_io, jsonl_nul_repair, log_rotation
from brain.health.json_io import JsonFileError, iter_jsonl_raw
from brain.health.jsonl_nul_repair import run_jsonl_nul_repair
from brain.health.log_rotation import (
    is_year_archive_name,
    read_year_archive,
    repair_year_archive,
    rotate_age_archive_yearly,
    year_archives,
)
from brain.soul.audit import iter_audit_full
from brain.utils import atomic_write

NAME = "soul_audit.2024.jsonl.gz"
BAK = "soul_audit.2024.jsonl.gz.bak"
NOW = datetime(2026, 6, 1, tzinfo=UTC)


def _row(n: int) -> str:
    return json.dumps({"ts": "2024-06-01T00:00:00+00:00", "n": n})


def _gz(rows: list[int]) -> bytes:
    # mtime=0: the header otherwise holds the write time, so two builds of one member differ across a second
    return gzip.compress("".join(_row(n) + "\n" for n in rows).encode(), mtime=0)


def _damaged(kind: str) -> bytes:
    full = _gz([0, 1, 2, 3, 4, 5])
    return {
        "tail": _gz([0, 1, 2]) + b"garbage that is not a gzip member",
        "truncated": full[: len(full) // 2],
        "zero": b"",
        "garbage": b"this is not a gzip file at all",
    }[kind]


@pytest.fixture(autouse=True)
def _fresh_pass_state():
    jsonl_nul_repair._CLEAN_ARCHIVES.clear()
    log_rotation._REPAIR_FAILED.clear()
    yield
    jsonl_nul_repair._CLEAN_ARCHIVES.clear()
    log_rotation._REPAIR_FAILED.clear()


@pytest.fixture
def persona(tmp_path: Path) -> Path:
    folder = tmp_path / "Nell"
    folder.mkdir()
    return folder


@pytest.fixture
def saves(monkeypatch):
    """Every call of the archive's atomic save, with its chain argument."""
    calls: list[tuple[str, bool]] = []
    real = log_rotation.save_bytes_atomic

    def spy(path, data, **kwargs):
        calls.append((Path(path).name, bool(kwargs.get("keep_backups"))))
        return real(path, data, **kwargs)

    monkeypatch.setattr(log_rotation, "save_bytes_atomic", spy)
    return calls


def _stamp_folders(persona: Path) -> list[Path]:
    root = persona / "damaged_files"
    return sorted(root.iterdir()) if root.exists() else []


def _ns(archive: Path, persona: Path | None = None) -> list[int]:
    return [rec["n"] for _text, rec in read_year_archive(archive, persona, repair=False).rows]


def _snapshot(folder: Path) -> dict[str, tuple[bytes, int]]:
    return {
        str(p.relative_to(folder)): (p.read_bytes(), p.stat().st_mtime_ns) for p in sorted(folder.rglob("*")) if p.is_file()
    }


# ---------------------------------------------------------------------------------------------------------------------------
# names and the walk
# ---------------------------------------------------------------------------------------------------------------------------


def test_the_archive_name_is_anchored_and_the_walk_lists_one_stem_oldest_first(persona):
    for name in ("soul_audit.2025.jsonl.gz", NAME, "initiate_audit.2023.jsonl.gz", NAME + ".bak1", "soul_audit.2024.jsonl", "x.jsonl.1.gz"):
        (persona / name).write_bytes(_gz([1]))
    assert [p.name for p in year_archives(persona, "soul_audit")] == [NAME, "soul_audit.2025.jsonl.gz"]
    assert [is_year_archive_name(n) for n in (NAME, NAME + ".bak1", "x.jsonl.1.gz", "soul_audit.24.jsonl.gz")] == [True, False, False, False]
    assert year_archives(persona / "missing", "soul_audit") == []


def test_iter_jsonl_raw_decides_gzip_by_suffix_unless_told(persona):
    named = persona / "copy.bin"
    named.write_bytes(_gz([7]))
    assert [r["n"] for _t, r in iter_jsonl_raw(persona / "none.gz", recover=json_io.Recovery.RAISE)] == []
    assert [r["n"] for _t, r in iter_jsonl_raw(named, gzip_stream=True)] == [7]
    plain = persona / "a.jsonl.gz"
    plain.write_bytes(_gz([8]))
    assert [r["n"] for _t, r in iter_jsonl_raw(plain)] == [8]


# ---------------------------------------------------------------------------------------------------------------------------
# C1, C3, C5: the repair
# ---------------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("kind", "backup"),
    [(k, b) for k in ("tail", "truncated", "zero", "garbage") for b in (False, True)],
    ids=[f"{k}-{'bak' if b else 'nobak'}" for k in ("tail", "truncated", "zero", "garbage") for b in (False, True)],
)
def test_c1_a_damaged_stream_is_repaired_in_one_write_in_the_order_of_9_1(persona, saves, kind, backup):
    archive = persona / NAME
    bad = _damaged(kind)
    archive.write_bytes(bad)
    if backup:
        (persona / (BAK + "1")).write_bytes(_gz([0, 1, 2, 3, 4]))
    result = read_year_archive(archive, persona)
    assert result.damaged is True
    stamps = _stamp_folders(persona)
    assert len(stamps) == 1 and (stamps[0] / NAME).read_bytes() == bad  # kept aside, the damaged bytes
    assert not [p for p in persona.iterdir() if "corrupt" in p.name]
    assert saves == [(NAME, False)]  # ONE write, and no chain (E3)
    again = read_year_archive(archive, persona, repair=False)
    assert again.damaged is False  # the live archive is a valid stream now
    ns = [rec["n"] for _t, rec in again.rows]
    assert ns == [rec["n"] for _t, rec in result.rows]
    if kind == "tail":
        assert ns == ([0, 1, 2, 3, 4] if backup else [0, 1, 2])
    elif kind in ("zero", "garbage"):
        assert ns == ([0, 1, 2, 3, 4] if backup else [])
    elif backup:
        assert sorted(set(ns) & {0, 1, 2, 3, 4}) == [0, 1, 2, 3, 4] and len(ns) == len(set(ns))
    else:
        assert ns == list(range(len(ns)))  # a prefix of the original rows, in order
    assert (persona / (BAK + "1")).exists() is backup


def test_c1_a_row_held_twice_stays_twice_and_the_backup_adds_only_what_is_missing(persona):
    archive = persona / NAME
    archive.write_bytes(_gz([0, 0, 1]) + b"junk")
    (persona / (BAK + "1")).write_bytes(_gz([0, 1, 1, 2]))
    read_year_archive(archive, persona)
    assert _ns(archive) == [0, 0, 1, 1, 2]  # recovered 0,0,1 then the backup's missing 1 and 2, count-aware


def test_c2_a_failed_write_leaves_the_damaged_archive_and_the_next_run_repairs_it(persona, monkeypatch):
    archive = persona / NAME
    bad = _damaged("tail")
    archive.write_bytes(bad)
    monkeypatch.setattr(log_rotation, "save_bytes_atomic", lambda *a, **k: (_ for _ in ()).throw(OSError("disk full")))
    with pytest.raises(OSError):
        repair_year_archive(archive, persona)
    assert archive.read_bytes() == bad and len(_stamp_folders(persona)) == 1
    monkeypatch.undo()
    assert repair_year_archive(archive, persona) is not None
    assert len(_stamp_folders(persona)) == 2  # [#838 s16 E4] the accepted duplicate: one more stamp folder
    assert _ns(archive) == [0, 1, 2]


def test_c3_bad_lines_in_a_good_stream_are_kept_aside_and_left_out(persona, saves):
    archive = persona / NAME
    lines = [_row(0).encode(), b"not json", _row(1).encode(), b'{"n": 9, "t": "\xff"}', b"[1, 2]"]
    archive.write_bytes(gzip.compress(b"\n".join(lines) + b"\n"))
    result = read_year_archive(archive, persona)
    assert result.damaged is True and [r["n"] for _t, r in result.rows] == [0, 1]
    (stamp,) = _stamp_folders(persona)
    kept = [json.loads(line) for line in (stamp / (NAME + ".damaged.jsonl")).read_text().splitlines()]
    assert [k["line"] for k in kept] == [2, 4, 5]
    assert not (stamp / NAME).exists()  # the stream was intact: the archive itself is not kept aside
    assert saves == [(NAME, False)] and _ns(archive) == [0, 1]


def test_c3_a_healthy_archive_is_read_without_a_lock_a_write_or_a_row(persona, saves):
    archive = persona / NAME
    archive.write_bytes(_gz([0, 1]))
    before = _snapshot(persona)
    names = {p.name for p in persona.iterdir()}
    result = read_year_archive(archive, persona)
    assert result.damaged is False and [r["n"] for _t, r in result.rows] == [0, 1]
    assert {p.name for p in persona.iterdir()} == names and _snapshot(persona) == before and saves == []
    assert read_year_archive(persona / "none.2024.jsonl.gz", persona) == ([], False)


def test_c4_the_newest_valid_backup_is_chosen_by_content(persona):
    archive = persona / NAME
    archive.write_bytes(b"")
    full = _gz([5, 6])
    for broken in (b"", b"garbage", full[: len(full) - 6], _gz([1]) + b"trailing garbage"):
        (persona / (BAK + "1")).write_bytes(broken)
        (persona / (BAK + "2")).write_bytes(_gz([5, 6]))
        (persona / (BAK + "3")).write_bytes(_gz([9]))
        archive.write_bytes(b"")
        read_year_archive(archive, persona)
        assert _ns(archive) == [5, 6], broken
    for i in (1, 2, 3):
        (persona / f"{BAK}{i}").write_bytes(b"garbage")
    archive.write_bytes(b"")
    read_year_archive(archive, persona)
    assert _ns(archive) == []


def test_c4_a_backup_that_cannot_be_read_is_an_io_fault_not_damage_and_nothing_is_repaired(persona, monkeypatch):
    archive = persona / NAME
    archive.write_bytes(_damaged("tail"))
    (persona / (BAK + "1")).write_bytes(_gz([0, 1, 2, 3]))
    real = gzip.open

    def refuse_backup(path, *args, **kwargs):
        if str(path).endswith(".bak1"):
            raise PermissionError("denied")
        return real(path, *args, **kwargs)

    monkeypatch.setattr(json_io.gzip, "open", refuse_backup)
    with pytest.raises(JsonFileError):
        read_year_archive(archive, persona)
    assert archive.read_bytes() == _damaged("tail") and not (persona / "damaged_files").exists()


def test_c4_a_folder_in_a_backups_place_is_not_passed_over_as_an_empty_copy(persona, monkeypatch):
    archive = persona / NAME
    archive.write_bytes(_damaged("tail"))
    (persona / (BAK + "1")).mkdir()
    (persona / (BAK + "2")).write_bytes(_gz([0, 1, 2, 3]))
    real = log_rotation.stat_path

    def as_on_windows(path):  # a folder there has size 0
        found = real(path)
        return found._replace(size=0) if found is not None and found.is_dir else found

    monkeypatch.setattr(log_rotation, "stat_path", as_on_windows)
    with pytest.raises(JsonFileError):
        read_year_archive(archive, persona)
    assert archive.read_bytes() == _damaged("tail") and not (persona / "damaged_files").exists()


def test_c5_the_repair_leaves_the_chain_as_it_was_even_when_the_publish_fails_three_times(persona, monkeypatch):
    archive = persona / NAME
    archive.write_bytes(_damaged("tail"))
    valid1, valid2 = _gz([0, 1, 2, 3]), _gz([0, 1])
    (persona / (BAK + "1")).write_bytes(valid1)
    (persona / (BAK + "2")).write_bytes(valid2)
    real = atomic_write.replace_file

    def refuse_publish(src, dst):
        if Path(dst) == archive:
            raise OSError("antivirus lock")
        return real(src, dst)

    monkeypatch.setattr(atomic_write, "replace_file", refuse_publish)
    for _ in range(3):
        with pytest.raises(OSError):
            repair_year_archive(archive, persona)
    assert (persona / (BAK + "1")).read_bytes() == valid1 and (persona / (BAK + "2")).read_bytes() == valid2
    assert not (persona / (BAK + "3")).exists()
    monkeypatch.undo()
    repair_year_archive(archive, persona)
    assert (persona / (BAK + "1")).read_bytes() == valid1 and (persona / (BAK + "2")).read_bytes() == valid2
    assert _ns(archive) == [0, 1, 2, 3]


# ---------------------------------------------------------------------------------------------------------------------------
# C6: the merge
# ---------------------------------------------------------------------------------------------------------------------------


def test_c6_the_merge_repairs_and_adds_in_one_write_then_rewrites_the_log(persona, saves):
    archive = persona / NAME
    archive.write_bytes(_damaged("tail"))
    (persona / (BAK + "1")).write_bytes(_gz([0, 1, 2, 3]))
    log = persona / "soul_audit.jsonl"
    log.write_text(_row(10) + "\n" + json.dumps({"ts": "2026-05-01T00:00:00+00:00", "n": 11}) + "\n")
    rotate_age_archive_yearly(log, now=NOW, timestamp_field="ts", persona_dir=persona)
    assert saves == [(NAME, False)]
    assert _ns(archive) == [0, 1, 2, 3, 10]
    assert [json.loads(line)["n"] for line in log.read_text().splitlines()] == [11]
    assert len(_stamp_folders(persona)) == 1


def test_c6_without_a_persona_folder_a_damaged_archive_raises_and_the_log_keeps_its_rows(persona, saves):
    archive = persona / NAME
    bad = _damaged("tail")
    archive.write_bytes(bad)
    log = persona / "soul_audit.jsonl"
    log.write_text(_row(10) + "\n")
    with pytest.raises(OSError):
        rotate_age_archive_yearly(log, now=NOW, timestamp_field="ts")
    assert archive.read_bytes() == bad and log.read_text() == _row(10) + "\n" and saves == []
    assert not (persona / "damaged_files").exists()


def test_c6_a_clean_archive_with_rows_to_add_keeps_the_chain(persona, saves):
    archive = persona / NAME
    archive.write_bytes(_gz([0]))
    log = persona / "soul_audit.jsonl"
    log.write_text(_row(1) + "\n")
    rotate_age_archive_yearly(log, now=NOW, timestamp_field="ts", persona_dir=persona)
    assert saves == [(NAME, True)] and (persona / (BAK + "1")).read_bytes() == _gz([0]) and _ns(archive) == [0, 1]


# ---------------------------------------------------------------------------------------------------------------------------
# C7: the readers
# ---------------------------------------------------------------------------------------------------------------------------


def test_c7_the_soul_reader_repairs_a_damaged_archive_and_still_yields_its_rows_before_the_active_log(persona):
    (persona / NAME).write_bytes(_damaged("tail"))
    (persona / "soul_audit.2025.jsonl.gz").write_bytes(_gz([7]))
    (persona / "soul_audit.jsonl").write_text(_row(9) + "\n")
    assert [e["n"] for e in iter_audit_full(persona)] == [0, 1, 2, 7, 9]
    assert len(_stamp_folders(persona)) == 1 and _ns(persona / NAME) == [0, 1, 2]


def test_c7_the_initiate_reader_repairs_a_damaged_archive(persona):
    from brain.initiate.audit import iter_initiate_audit_full

    (persona / "initiate_audit.2024.jsonl.gz").write_bytes(b"garbage")
    assert list(iter_initiate_audit_full(persona)) == []
    assert len(_stamp_folders(persona)) == 1


# ---------------------------------------------------------------------------------------------------------------------------
# C8 to C10: dry run, I/O fault, root decision
# ---------------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["tail", "truncated", "zero", "garbage", "lines"])
def test_c8_a_dry_run_reads_only(persona, kind):
    archive = persona / NAME
    if kind == "lines":
        archive.write_bytes(gzip.compress(_row(0).encode() + b"\nnot json\n"))
    else:
        archive.write_bytes(_damaged(kind))
    (persona / (BAK + "1")).write_bytes(_gz([0, 1, 2]))
    before = _snapshot(persona)
    result = read_year_archive(archive, persona, repair=False)
    assert result.damaged is True and _snapshot(persona) == before
    assert not (persona / "damaged_files").exists() and not list(persona.glob("*.lock"))
    expected = {"tail": [0, 1, 2], "zero": [0, 1, 2], "garbage": [0, 1, 2], "lines": [0]}
    if kind in expected:
        assert [r["n"] for _t, r in result.rows] == expected[kind]
    assert read_year_archive(archive, persona, repair=False).damaged is True  # nothing was fixed


def test_c9_an_archive_that_cannot_be_opened_is_not_damage(persona, monkeypatch):
    archive = persona / NAME
    archive.write_bytes(_gz([0]))

    def refuse(*args, **kwargs):
        raise PermissionError("denied")

    monkeypatch.setattr(json_io.gzip, "open", refuse)
    with pytest.raises(JsonFileError) as info:
        read_year_archive(archive, persona)
    assert info.value.kind == "io"
    log = persona / "soul_audit.jsonl"
    log.write_text(_row(1) + "\n")
    with pytest.raises(JsonFileError):
        rotate_age_archive_yearly(log, now=NOW, timestamp_field="ts", persona_dir=persona)
    assert not (persona / "damaged_files").exists()


def test_c10_a_folder_that_does_not_hold_the_archive_repairs_nothing(persona, tmp_path):
    archive = persona / NAME
    bad = _damaged("tail")
    archive.write_bytes(bad)
    other = tmp_path / "Other"
    other.mkdir()
    for folder in (other, None):
        result = read_year_archive(archive, folder)
        assert result.damaged is True and [r["n"] for _t, r in result.rows] == [0, 1, 2]
    assert archive.read_bytes() == bad and not (other / "damaged_files").exists() and not (persona / "damaged_files").exists()
    with pytest.raises(JsonFileError):
        repair_year_archive(archive, other)
    log = persona / "soul_audit.jsonl"
    log.write_text(_row(1) + "\n")
    with pytest.raises(OSError):
        rotate_age_archive_yearly(log, now=NOW, timestamp_field="ts", persona_dir=other)
    assert archive.read_bytes() == bad


# ---------------------------------------------------------------------------------------------------------------------------
# C11: reports and locks
# ---------------------------------------------------------------------------------------------------------------------------


def _rows_of_alarm_log(persona: Path) -> list[dict]:
    log = persona / "heartbeats.log.jsonl"
    return [a for line in log.read_text().splitlines() for a in json.loads(line)["anomalies"]] if log.exists() else []


def test_c11_one_repair_is_one_row_naming_the_archive_and_its_kept_copy(persona):
    (persona / NAME).write_bytes(_damaged("tail"))
    read_year_archive(persona / NAME, persona)
    (row,) = _rows_of_alarm_log(persona)
    stamp = _stamp_folders(persona)[0].name
    assert (row["file"], row["kind"], row["action"]) == (NAME, "json_parse_error", "kept_aside")
    assert row["quarantine_path"] == f"damaged_files/{stamp}/{NAME}"
    read_year_archive(persona / NAME, persona)  # healthy now: no second row, no second folder
    assert len(_rows_of_alarm_log(persona)) == 1 and len(_stamp_folders(persona)) == 1


def test_c11_a_reader_that_waited_for_the_lock_finds_the_archive_repaired_and_does_nothing(persona, monkeypatch):
    archive = persona / NAME
    archive.write_bytes(_damaged("tail"))
    waiting = threading.Event()
    real_guard = log_rotation._heal_guard
    results: list = []

    def guard(path):
        if threading.current_thread().name == "reader":
            waiting.set()
        return real_guard(path)

    monkeypatch.setattr(log_rotation, "_heal_guard", guard)

    def reader():
        results.append(read_year_archive(archive, persona))

    with real_guard(archive):  # the lock is held by someone else (another process repairing)
        thread = threading.Thread(target=reader, name="reader")
        thread.start()
        assert waiting.wait(10)
        archive.write_bytes(_gz([0, 1, 2]))  # ... which repairs it, by plain means, before releasing
    thread.join(10)
    assert not thread.is_alive() and [r["n"] for _t, r in results[0].rows] == [0, 1, 2]
    assert not (persona / "damaged_files").exists() and _rows_of_alarm_log(persona) == []


def test_c11_a_failed_repair_on_the_read_path_is_one_io_fault_row_and_is_not_retried_until_the_file_changes(persona, monkeypatch):
    archive = persona / NAME
    bad = _damaged("tail")
    archive.write_bytes(bad)
    (persona / (BAK + "1")).write_bytes(_gz([0, 1, 2, 3]))
    monkeypatch.setattr(log_rotation, "save_bytes_atomic", lambda *a, **k: (_ for _ in ()).throw(OSError("disk full")))
    first = read_year_archive(archive, persona)
    second = read_year_archive(archive, persona)
    assert [r["n"] for _t, r in first.rows] == [0, 1, 2, 3] == [r["n"] for _t, r in second.rows]
    assert archive.read_bytes() == bad and len(_stamp_folders(persona)) == 1
    assert [(r["kind"], r["action"]) for r in _rows_of_alarm_log(persona)] == [("io_fault", "alarmed_unrecoverable")]
    os.utime(archive, ns=(1, 1))  # the file changed: tried again
    read_year_archive(archive, persona)
    assert len(_stamp_folders(persona)) == 2


# ---------------------------------------------------------------------------------------------------------------------------
# C12: the pass
# ---------------------------------------------------------------------------------------------------------------------------


def test_c12_the_pass_repairs_year_archives_and_walks_no_backup_or_rolling_archive(persona, monkeypatch):
    (persona / NAME).write_bytes(_damaged("tail"))
    (persona / (NAME + ".bak1")).write_bytes(b"garbage")
    (persona / "heartbeats.log.jsonl.1.gz").write_bytes(b"garbage")
    (persona / "backups").mkdir()
    (persona / "backups" / "soul_audit.2023.jsonl.gz").write_bytes(b"garbage")
    seen: list[str] = []
    real = jsonl_nul_repair.repair_year_archive
    monkeypatch.setattr(jsonl_nul_repair, "repair_year_archive", lambda path, p: (seen.append(Path(path).name), real(path, p))[1])
    report = run_jsonl_nul_repair(persona)
    assert seen == [NAME] and report.kept_aside == {NAME: 1} and report.failed == []
    assert (persona / (NAME + ".bak1")).read_bytes() == b"garbage" and (persona / "heartbeats.log.jsonl.1.gz").read_bytes() == b"garbage"
    assert _ns(persona / NAME) == [0, 1, 2]


def test_c12_an_unchanged_archive_is_not_read_again_in_this_process_and_a_changed_one_is(persona, monkeypatch):
    archive = persona / NAME
    archive.write_bytes(_gz([0, 1]))
    loads: list[str] = []
    real = log_rotation._load_archive
    monkeypatch.setattr(log_rotation, "_load_archive", lambda path, **kw: (loads.append(Path(path).name), real(path, **kw))[1])
    run_jsonl_nul_repair(persona)
    run_jsonl_nul_repair(persona)
    assert loads == [NAME]
    archive.write_bytes(_damaged("tail"))  # changed (size and time): checked again, repaired
    report = run_jsonl_nul_repair(persona)
    assert loads == [NAME] * 3 and report.kept_aside == {NAME: 1}  # one unlocked read, one under the lock
    run_jsonl_nul_repair(persona)  # the repaired archive is remembered as clean
    assert loads == [NAME] * 3


def test_c12_a_failed_archive_is_one_failure_and_the_pass_goes_on(persona, monkeypatch):
    (persona / NAME).write_bytes(_damaged("tail"))
    monkeypatch.setattr(log_rotation, "save_bytes_atomic", lambda *a, **k: (_ for _ in ()).throw(OSError("disk full")))
    report = run_jsonl_nul_repair(persona)
    assert report.failed == [NAME] and report.kept_aside == {}


def test_c12_the_rotation_tick_passes_the_persona_folder(persona):
    (persona / NAME).write_bytes(_damaged("tail"))
    (persona / "soul_audit.jsonl").write_text(_row(10) + "\n")

    class Bus:
        def publish(self, event):
            pass

    _run_log_rotation_tick(persona, Bus(), now=NOW)
    assert _ns(persona / NAME) == [0, 1, 2, 10] and len(_stamp_folders(persona)) == 1


# ---------------------------------------------------------------------------------------------------------------------------
# step 16a: the shared save's check of the archive (spec 7.1, A-28)
# ---------------------------------------------------------------------------------------------------------------------------


def _merge_over_an_archive_that_goes_bad(persona: Path, monkeypatch, damaged: bytes | None, folder: Path | None):
    """Two clean merges (so ``.bak1`` exists), then a third during which ``damaged`` (None: nothing) replaces the archive after
    the merge's read and before its write. Returns the archive and ``.bak1``'s bytes before that third merge, then those of the
    archive the third merge found."""
    archive = persona / NAME
    log_rotation._merge_into_year_archive(archive, [_row(0), _row(1)], persona_dir=persona)
    log_rotation._merge_into_year_archive(archive, [_row(2)], persona_dir=persona)
    older, current = (persona / (BAK + "1")).read_bytes(), archive.read_bytes()
    real = log_rotation._load_archive

    def load_then_damage(path, **kw):
        loaded = real(path, **kw)
        if damaged is not None:
            path.write_bytes(damaged)
        return loaded

    monkeypatch.setattr(log_rotation, "_load_archive", load_then_damage)
    log_rotation._merge_into_year_archive(archive, [_row(3)], persona_dir=folder)
    monkeypatch.setattr(log_rotation, "_load_archive", real)
    return archive, older, current


_BAD_LINE = gzip.compress((_row(0) + "\nnot json\n").encode(), mtime=0)


@pytest.mark.parametrize(
    "damaged, held",
    [
        (None, True),
        (_damaged("truncated"), True),
        (_damaged("zero"), True),
        (_BAD_LINE, True),
        (_damaged("truncated"), False),
    ],
    ids=["healthy", "truncated", "zero", "bad-line", "no-persona-folder"],
)
def test_s16a_a_merge_never_rotates_an_archive_that_went_bad_into_the_backups(persona, monkeypatch, damaged, held):
    archive, older, current = _merge_over_an_archive_that_goes_bad(persona, monkeypatch, damaged, persona if held else None)

    assert _ns(archive) == [0, 1, 2, 3]
    bak1 = (persona / (BAK + "1")).read_bytes()
    kept = [p.read_bytes() for folder in _stamp_folders(persona) for p in folder.iterdir()]
    rows = [(r["file"], r["action"]) for r in _rows_of_alarm_log(persona)]
    if damaged is None:
        assert (bak1, kept, rows) == (current, [], [])
    elif held:
        assert (bak1, kept, rows) == (older, [damaged], [(NAME, "kept_aside")])
        assert not (persona / (BAK + "2")).exists()
    else:  # nowhere to keep it: it rotates, as every chained save does (7.1)
        assert (bak1, kept, rows) == (damaged, [], [])


@pytest.mark.parametrize(
    "target, name",
    [(log_rotation, "_archive_damage"), (atomic_write, "move_aside")],
    ids=["check", "set-aside"],
)
def test_s16a_the_merge_is_written_when_the_check_or_the_set_aside_raises(persona, monkeypatch, target, name):
    def boom(*_args, **_kwargs):
        raise OSError("injected")

    monkeypatch.setattr(target, name, boom)
    archive, _older, _current = _merge_over_an_archive_that_goes_bad(persona, monkeypatch, _damaged("truncated"), persona)

    assert _ns(archive) == [0, 1, 2, 3]
    assert (persona / (BAK + "1")).read_bytes() == _damaged("truncated")
