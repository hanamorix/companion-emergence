"""#838 step 3 (spec 5.1, 5.2): a heal keeps the damaged bytes under ``<persona>/damaged_files/<stamp>/<relative path>``.

The reads go through ``json_io._read``'s ``persona_dir`` keyword, the one the public reads feed since step 4 (their own tests are in
``test_json_io_persona_rows.py``); a heal with none keeps nothing aside. Synthetic files only.
"""

from __future__ import annotations

import errno
import logging
import os
import stat
from contextlib import contextmanager
from pathlib import Path

import pytest

from brain.health import json_io as jio
from brain.utils import damaged_files
from brain.utils.time import _filename_safe_timestamp
from tests.home_support import home_is_tmp_path  # noqa: F401  (a fixture, used by name)

STAMP = "2026-04-25T18-30-00.123456Z"


@pytest.fixture
def persona(tmp_path, monkeypatch) -> Path:
    """A persona folder under a data home (KINDLED_HOME), as the app lays it out."""
    home = tmp_path / "home"
    folder = home / "personas" / "Nell"
    folder.mkdir(parents=True)
    monkeypatch.setenv("KINDLED_HOME", str(home))
    return folder


def _read(path: Path, persona_dir: Path | None, recover=jio.Recovery.HEAL, default=lambda: {"d": 1}):
    return jio._read(path, default, recover, jio._json_kind(None, None), (), False, persona_dir=persona_dir)


def _kept(persona: Path) -> dict[str, bytes]:
    """Path below ``damaged_files/<stamp>/`` (posix) -> bytes, for every file kept aside."""
    root = persona / "damaged_files"
    return {Path(*f.relative_to(root).parts[1:]).as_posix(): f.read_bytes() for f in sorted(root.rglob("*")) if f.is_file()}


def _stamp_folders(persona: Path) -> list[Path]:
    return sorted(p for p in (persona / "damaged_files").iterdir() if p.is_dir())


def _beside(folder: Path) -> list[Path]:
    return sorted(folder.rglob("*.corrupt-*"))


# ---- C2: reset and restore, with a persona folder -------------------------------------------------------------------------


def test_a_reset_keeps_the_damaged_bytes_under_the_stamp_folder(persona):
    p = persona / "s.json"
    p.write_bytes(b'{"a": ')
    r = _read(p, persona)
    stamp = _filename_safe_timestamp(r.anomaly.timestamp)
    assert (r.outcome, r.anomaly.action) == ("reset", "reset_to_default")
    assert p.read_text(encoding="utf-8").strip().startswith("{")  # the default was written
    assert [f.name for f in _stamp_folders(persona)] == [stamp]
    assert _kept(persona) == {"s.json": b'{"a": '}
    assert r.anomaly.quarantine_path == f"damaged_files/{stamp}/s.json"
    assert ":" not in r.anomaly.quarantine_path
    assert _beside(persona) == []


def test_a_restore_keeps_the_damaged_bytes_and_consumes_the_backup(persona):
    p = persona / "s.json"
    p.write_bytes(b"{nope")
    (persona / "s.json.bak1").write_bytes(b'{"b": 2}')
    r = _read(p, persona)
    stamp = _filename_safe_timestamp(r.anomaly.timestamp)
    assert (r.data, r.outcome, r.anomaly.action) == ({"b": 2}, "restored", "restored_from_bak1")
    assert _kept(persona) == {"s.json": b"{nope"}
    assert r.anomaly.quarantine_path == f"damaged_files/{stamp}/s.json"
    assert not (persona / "s.json.bak1").exists()
    assert _beside(persona) == []


def test_a_nested_file_keeps_its_relative_path(persona):
    (persona / "state").mkdir()
    p = persona / "state" / "x.json"
    p.write_bytes(b"\xff\xfe not utf-8")
    r = _read(p, persona)
    stamp = _filename_safe_timestamp(r.anomaly.timestamp)
    assert _kept(persona) == {"state/x.json": b"\xff\xfe not utf-8"}  # the bytes the reader judged, invalid UTF-8 included
    assert r.anomaly.quarantine_path == f"damaged_files/{stamp}/state/x.json"


def test_the_kept_file_is_a_hard_link_where_links_work(persona):
    p = persona / "s.json"
    p.write_bytes(b"{nope")
    (persona / "s.json.bak1").write_bytes(b'{"b": 2}')
    os.chmod(p, 0o640)
    inode_before = p.stat().st_ino
    _read(p, persona)
    [kept] = (persona / "damaged_files").glob("*/s.json")
    assert kept.stat().st_ino == inode_before  # the very inode the reader judged: a link, not a copy
    if os.name != "nt":
        assert stat.S_IMODE(kept.stat().st_mode) == 0o640


def test_the_kept_file_is_a_copy_with_the_same_mode_where_links_do_not_work(persona, monkeypatch):
    p = persona / "s.json"
    p.write_bytes(b"{nope")
    (persona / "s.json.bak1").write_bytes(b'{"b": 2}')
    os.chmod(p, 0o640)
    inode_before = p.stat().st_ino
    seen = []
    real_link = os.link

    def no_link(src, dst, **k):
        seen.append(dst)
        raise OSError(errno.EPERM, "links not supported")

    monkeypatch.setattr(os, "link", no_link)
    _read(p, persona)
    monkeypatch.setattr(os, "link", real_link)
    assert seen and _kept(persona) == {"s.json": b"{nope"}
    [kept] = (persona / "damaged_files").glob("*/s.json")
    assert kept.stat().st_ino != inode_before  # a copy: not the inode the reader judged
    if os.name != "nt":
        assert stat.S_IMODE(kept.stat().st_mode) == 0o640  # copystat


def test_the_live_path_is_never_absent_during_a_persona_heal(persona):
    """#439's bound with a persona folder: the damaged bytes are linked, never renamed away from the live path."""
    import threading

    p = persona / "persona_config.json"
    (persona / "persona_config.json.bak1").write_text('{"a": 1}', encoding="utf-8")
    p.write_bytes(b"{torn")
    absent: list[bool] = []
    stop = threading.Event()

    def poll() -> None:
        while not stop.is_set():
            absent.append(not p.exists())

    t = threading.Thread(target=poll)
    t.start()
    try:
        r = _read(p, persona)
    finally:
        stop.set()
        t.join()
    assert r.anomaly.action == "restored_from_bak1" and not any(absent)
    assert _kept(persona) == {"persona_config.json": b"{torn"}


# ---- C3: corrupt backups ----------------------------------------------------------------------------------------------------


def test_corrupt_backups_are_kept_under_the_same_stamp_and_leave_their_old_names(persona):
    p = persona / "s.json"
    p.write_bytes(b"{nope")
    (persona / "s.json.bak1").write_bytes(b"corrupt one")
    (persona / "s.json.bak2").write_bytes(b"corrupt two")
    (persona / "s.json.bak3").write_bytes(b'{"good": 3}')
    r = _read(p, persona)
    assert r.data == {"good": 3} and r.anomaly.action == "restored_from_bak3"
    assert _kept(persona) == {"s.json": b"{nope", "s.json.bak1": b"corrupt one", "s.json.bak2": b"corrupt two"}
    assert len(_stamp_folders(persona)) == 1  # the file and both backups share the heal's stamp
    assert not (persona / "s.json.bak1").exists() and not (persona / "s.json.bak2").exists()
    assert _beside(persona) == []


def test_a_failed_move_of_a_backup_leaves_the_backup_and_the_heal_succeeds(persona, monkeypatch, caplog):
    p = persona / "s.json"
    p.write_bytes(b"{nope")
    (persona / "s.json.bak1").write_bytes(b"corrupt one")
    (persona / "s.json.bak2").write_bytes(b'{"good": 2}')
    real = damaged_files.replace_file  # the corrupt backup is moved by the shared mover, which binds its own replace_file

    def move(src, dst):
        if Path(src).name == "s.json.bak1":
            raise OSError(errno.EIO, "disk")
        return real(src, dst)

    monkeypatch.setattr(damaged_files, "replace_file", move)
    with caplog.at_level(logging.WARNING):
        r = _read(p, persona)
    assert r.data == {"good": 2}
    assert (persona / "s.json.bak1").read_bytes() == b"corrupt one"  # not moved, not deleted
    assert _kept(persona) == {"s.json": b"{nope"}
    assert any("could not move corrupt backup" in rec.getMessage() for rec in caplog.records)


def test_a_backup_a_writer_rotates_in_just_before_the_move_is_kept_whole_not_lost(persona, monkeypatch):
    """The heal lock is not the writers' lock: a valid backup rotated in after the re-check must survive in the kept folder."""
    p = persona / "s.json"
    p.write_bytes(b"{nope")
    (persona / "s.json.bak1").write_bytes(b"corrupt one")
    (persona / "s.json.bak2").write_bytes(b'{"good": 2}')
    real = damaged_files.replace_file

    def rotate_then_move(src, dst):
        if Path(src).name == "s.json.bak1":
            Path(src).write_text('{"someone": "saved a backup"}')  # a writer rotates a new backup in right before the rename
        return real(src, dst)

    monkeypatch.setattr(damaged_files, "replace_file", rotate_then_move)
    assert _read(p, persona).data == {"good": 2}
    assert _kept(persona)["s.json.bak1"] == b'{"someone": "saved a backup"}'  # the bytes exist, whole
    assert not (persona / "s.json.bak1").exists()


def test_a_backup_that_vanishes_before_its_move_is_reported_as_changed_and_the_heal_goes_on(persona, monkeypatch, caplog):
    p = persona / "s.json"
    p.write_bytes(b"{nope")
    (persona / "s.json.bak1").write_bytes(b"corrupt one")
    (persona / "s.json.bak2").write_bytes(b'{"good": 2}')
    real = damaged_files.replace_file

    def vanish_then_move(src, dst):
        if Path(src).name == "s.json.bak1":
            Path(src).unlink()  # another process removed it right before the rename
        return real(src, dst)

    monkeypatch.setattr(damaged_files, "replace_file", vanish_then_move)
    with caplog.at_level(logging.WARNING):
        r = _read(p, persona)
    assert r.data == {"good": 2} and "s.json.bak1" not in _kept(persona)
    assert any("changed during the heal; left alone" in rec.getMessage() for rec in caplog.records)


def test_a_backup_that_changed_before_its_move_is_left_in_place_and_the_heal_goes_on(persona, monkeypatch, caplog):
    p = persona / "s.json"
    p.write_bytes(b"{nope")
    (persona / "s.json.bak1").write_bytes(b"corrupt one")
    (persona / "s.json.bak2").write_bytes(b'{"good": 2}')
    monkeypatch.setattr(jio, "_seam", lambda name, path: path.write_text("changed") if name == "before_quarantine_backup" else None)
    with caplog.at_level(logging.WARNING):
        r = _read(p, persona)
    assert (r.data, r.outcome, r.anomaly.action) == ({"good": 2}, "restored", "restored_from_bak2")
    assert (persona / "s.json.bak1").read_text() == "changed" and "s.json.bak1" not in _kept(persona)
    assert any("changed during the heal; left alone" in rec.getMessage() for rec in caplog.records)


# ---- C4: a taken name inside a stamp folder -----------------------------------------------------------------------------------


def test_a_taken_name_inside_the_stamp_folder_takes_a_number(persona, monkeypatch):
    monkeypatch.setattr(jio, "_filename_safe_timestamp", lambda now: STAMP)
    folder = persona / "damaged_files" / STAMP
    folder.mkdir(parents=True)
    (folder / "s.json").write_bytes(b"older kept bytes")
    (folder / "s.json-1").write_bytes(b"older still")
    (folder / "s.json.bak1-0x").write_bytes(b"unrelated")
    p = persona / "s.json"
    p.write_bytes(b"{nope")
    (persona / "s.json.bak1").write_bytes(b"corrupt one")
    (folder / "s.json.bak1").write_bytes(b"taken backup name")
    (persona / "s.json.bak2").write_bytes(b'{"good": 2}')
    r = _read(p, persona)
    assert r.anomaly.quarantine_path == f"damaged_files/{STAMP}/s.json-2"
    assert _kept(persona)["s.json"] == b"older kept bytes" and _kept(persona)["s.json-1"] == b"older still"
    assert _kept(persona)["s.json-2"] == b"{nope"
    assert _kept(persona)["s.json.bak1"] == b"taken backup name" and _kept(persona)["s.json.bak1-1"] == b"corrupt one"


def test_no_free_name_after_a_hundred_attempts_is_a_reported_io_error(persona, monkeypatch):
    monkeypatch.setattr(jio, "_filename_safe_timestamp", lambda now: STAMP)
    folder = persona / "damaged_files" / STAMP
    folder.mkdir(parents=True)
    (folder / "s.json").write_bytes(b"0")
    for n in range(1, 100):
        (folder / f"s.json-{n}").write_bytes(b"x")
    p = persona / "s.json"
    p.write_bytes(b"{nope")
    with pytest.raises(jio.JsonFileError) as exc:
        _read(p, persona)
    assert exc.value.kind == "io" and p.read_bytes() == b"{nope"


# ---- C5: no persona folder ----------------------------------------------------------------------------------------------------


@pytest.mark.usefixtures("home_is_tmp_path")
@pytest.mark.parametrize("through", ["private", "public"])
def test_with_no_persona_folder_nothing_is_kept_and_the_heal_still_restores_or_resets(tmp_path, through):
    def heal(p):
        if through == "public":
            return jio.read_json_result(p, default=lambda: {"d": 1}, recover=jio.Recovery.HEAL)
        return _read(p, None)

    reset = tmp_path / "reset.json"
    reset.write_bytes(b"{nope")
    r = heal(reset)
    assert (r.outcome, r.anomaly.action, r.anomaly.quarantine_path) == ("reset", "reset_to_default", None)
    restored = tmp_path / "restored.json"
    restored.write_bytes(b"{nope")
    (tmp_path / "restored.json.bak1").write_bytes(b'{"b": 2}')
    (tmp_path / "restored.json.bak2").write_bytes(b"corrupt")  # a corrupt backup behind a valid one is not walked
    (tmp_path / "walked.json").write_bytes(b"{nope")
    (tmp_path / "walked.json.bak1").write_bytes(b"corrupt")
    (tmp_path / "walked.json.bak2").write_bytes(b'{"c": 3}')
    r2 = heal(restored)
    r3 = heal(tmp_path / "walked.json")
    assert (r2.data, r2.anomaly.quarantine_path) == ({"b": 2}, None)
    assert (r3.data, r3.anomaly.quarantine_path) == ({"c": 3}, None)
    assert (tmp_path / "walked.json.bak1").read_bytes() == b"corrupt"  # the corrupt backup stays where it was
    assert not (tmp_path / "damaged_files").exists() and _beside(tmp_path) == []


def test_the_heal_says_what_it_kept_aside_or_says_nothing(persona, caplog):
    p = persona / "s.json"
    p.write_bytes(b"{nope")
    with caplog.at_level(logging.WARNING):
        r = _read(p, persona)
    assert any(f"kept aside as {r.anomaly.quarantine_path}" in rec.getMessage() for rec in caplog.records)
    caplog.clear()
    q = persona / "q.json"
    q.write_bytes(b"{nope")
    with caplog.at_level(logging.WARNING):
        _read(q, None)
    assert not any("kept aside" in rec.getMessage() or "quarantined" in rec.getMessage() for rec in caplog.records)


# ---- C6: where the file is --------------------------------------------------------------------------------------------------


def test_a_file_under_the_home_but_outside_the_persona_folder_is_healed_with_nothing_kept(persona):
    p = persona.parent.parent / "files" / "protected_identities.json"
    p.parent.mkdir()
    p.write_bytes(b"{nope")
    r = _read(p, persona)
    assert (r.outcome, r.anomaly.quarantine_path) == ("reset", None)
    assert not (persona / "damaged_files").exists() and not (p.parent / "damaged_files").exists()


def test_a_file_under_neither_root_is_not_repaired(persona, tmp_path, caplog):
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    p = outside / "s.json"
    p.write_bytes(b"{nope")
    (outside / "s.json.bak1").write_bytes(b'{"b": 2}')
    with caplog.at_level(logging.DEBUG):
        with pytest.raises(jio.JsonFileError) as exc:
            _read(p, persona)
    assert exc.value.kind == "io" and "s.json" in str(exc.value)
    assert p.read_bytes() == b"{nope" and (outside / "s.json.bak1").read_bytes() == b'{"b": 2}'  # untouched
    assert sorted(f.name for f in outside.iterdir()) == ["s.json", "s.json.bak1"]  # no heal sidecar, no damaged_files
    assert not (persona / "damaged_files").exists()
    assert any("not repaired" in rec.getMessage() for rec in caplog.records)


@pytest.mark.no_base_failure(reason="pins the wrapper's contract (the heal's word for a file that vanished) through the move of the loop into damaged_files.link_aside (#838 step 19); the old loop passes it")
def test_a_damaged_copy_of_a_file_that_vanished_is_the_heals_changed_error(persona):
    with pytest.raises(jio._ChangedError, match="vanished"):
        jio._quarantine_copy(persona / "gone.json", persona, STAMP)
    assert not [f for f in (persona / "damaged_files").rglob("*") if f.is_file()]


def test_a_damaged_files_that_is_a_regular_file_is_a_reported_io_error(persona):
    (persona / "damaged_files").write_bytes(b"in the way")
    p = persona / "s.json"
    p.write_bytes(b"{nope")
    with pytest.raises(jio.JsonFileError) as exc:
        _read(p, persona)
    assert exc.value.kind == "io" and p.read_bytes() == b"{nope"


def test_a_stamp_folder_that_is_a_regular_file_is_a_reported_io_error(persona, monkeypatch):
    monkeypatch.setattr(jio, "_filename_safe_timestamp", lambda now: STAMP)
    (persona / "damaged_files").mkdir()
    (persona / "damaged_files" / STAMP).write_bytes(b"in the way")
    p = persona / "s.json"
    p.write_bytes(b"{nope")
    calls = []
    real = damaged_files.kept_aside_path
    monkeypatch.setattr(damaged_files, "kept_aside_path", lambda *a, **k: calls.append(1) or real(*a, **k))  # link_aside's call
    with pytest.raises(jio.JsonFileError) as exc:
        _read(p, persona)
    assert exc.value.kind == "io" and p.read_bytes() == b"{nope"
    assert calls == [1]  # the mkdir failure reached the caller at once; the loop did not spin on it


def test_a_value_error_out_of_the_path_function_is_a_reported_io_error(persona, monkeypatch):
    def refuse(*a, **k):
        raise ValueError("not inside")

    monkeypatch.setattr(damaged_files, "kept_aside_path", refuse)  # link_aside's call (the damaged copy is kept first)
    p = persona / "s.json"
    p.write_bytes(b"{nope")
    with pytest.raises(jio.JsonFileError) as exc:
        _read(p, persona)
    assert exc.value.kind == "io" and p.read_bytes() == b"{nope"


def test_a_restore_file_with_no_valid_copy_is_not_moved_and_nothing_is_kept(persona):
    """5.2: a RESTORE file with no valid copy keeps failing closed in place (A-16)."""
    p = persona / "daily_budget.json"
    p.write_bytes(b'{"date": "2026-10-17", "cou')
    (persona / "daily_budget.json.bak1").write_bytes(b"also bad")
    with pytest.raises(jio.JsonFileError) as exc:
        _read(p, persona, jio.Recovery.RESTORE)
    assert exc.value.kind == "malformed"
    assert p.read_bytes() == b'{"date": "2026-10-17", "cou' and (persona / "daily_budget.json.bak1").read_bytes() == b"also bad"
    assert not (persona / "damaged_files").exists() and _beside(persona) == []


# ---- C6c: the persona folder survives the re-read paths -----------------------------------------------------------------------


def test_a_heal_reached_through_the_wait_for_a_heal_in_progress_keeps_the_bytes(persona, monkeypatch):
    p = persona / "s.json"
    (persona / "s.json.heal.lock").write_bytes(b"")  # a heal sidecar exists: a heal may be in progress
    real_guard = jio._heal_guard

    @contextmanager
    def guard(path):
        with real_guard(path) as held:
            if not p.exists():
                p.write_bytes(b"{nope")  # the heal in progress left a damaged file behind
            yield held

    monkeypatch.setattr(jio, "_heal_guard", guard)
    r = _read(p, persona)
    assert r.anomaly is not None and _kept(persona) == {"s.json": b"{nope"}


def test_a_restore_of_a_missing_file_that_reappears_damaged_keeps_the_bytes(persona, monkeypatch):
    p = persona / "s.json"
    (persona / "s.json.bak1").write_bytes(b'{"b": 2}')
    (persona / "s.json.bak2").write_bytes(b'{"c": 3}')

    def reappears(path, kind, fallbacks, keep_root=None, write=True):
        path.write_bytes(b"{nope")  # someone put a damaged file back while the restore waited for the lock
        return None, True

    monkeypatch.setattr(jio, "_restore_missing_locked", reappears)
    r = _read(p, persona, jio.Recovery.RESTORE)
    assert r.data == {"b": 2} and _kept(persona) == {"s.json": b"{nope"}


def test_a_restore_of_a_missing_file_keeps_nothing_aside(persona):
    p = persona / "s.json"
    (persona / "s.json.bak1").write_bytes(b'{"b": 2}')
    r = _read(p, persona, jio.Recovery.RESTORE)
    assert (r.data, r.outcome) == ({"b": 2}, "restored")
    assert not (persona / "damaged_files").exists()
