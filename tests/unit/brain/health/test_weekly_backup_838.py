"""#838 step 29 (spec 7.8, 7.9, 9.2, A-47, A-48, build answer S17Q1): the weekly backup zips and the put-back of a damaged
upload from ``backups/uploads.zip``. Synthetic files in a synthetic persona folder only.
"""

from __future__ import annotations

import bz2
import errno
import hashlib
import io
import json
import lzma
import os
import random
import re
import shutil
import struct
import zipfile
from pathlib import Path

import pytest

from brain import dev_constants
from brain.health import backup_zip, weekly_backup
from brain.health.backup_zip import add_to_zip, own_name
from brain.health.daily_copy import run_daily_copies
from brain.health.weekly_backup import run_weekly_backups
from brain.images import read_image_bytes, save_image_bytes
from brain.ingest.buffer import append_archive
from brain.tools.impls import _read_cache
from brain.tools.impls.read_file import read_file
from brain.utils import log_throttle

SID = "sess_one"
PNG = b"\x89PNG\r\n\x1a\n" + b"pixels" * 100
BUFFER_NAME = f"active_conversations/{SID}.jsonl"
SEGMENT_NAME = f"archived_conversations/{SID}.000.jsonl"


@pytest.fixture(autouse=True)
def _fresh_throttle(monkeypatch):
    monkeypatch.setattr(log_throttle, "_last", {})


@pytest.fixture
def persona(tmp_path) -> Path:
    folder = tmp_path / "home" / "personas" / "Bob"
    (folder / "active_conversations").mkdir(parents=True)
    return folder


def _turn(text: str) -> dict:
    return {"session_id": SID, "speaker": "user", "text": text, "ts": f"2026-12-01T10:00:0{len(text)}+00:00"}


def _zip(persona: Path, name: str) -> Path:
    return persona / dev_constants.BACKUPS_DIRNAME / name


def _members(persona: Path, name: str) -> dict[str, bytes]:
    with zipfile.ZipFile(_zip(persona, name)) as zf:
        assert all(info.compress_type == zipfile.ZIP_BZIP2 for info in zf.infolist())
        return {info.filename: zf.read(info) for info in zf.infolist()}


def _copy(persona: Path, relative: str) -> Path:
    return persona / dev_constants.BACKUPS_DIRNAME / relative


def _actions(persona: Path) -> list[str]:
    log = persona / dev_constants.HEARTBEAT_LOG_NAME
    if not log.exists():
        return []
    return [a["action"] for line in log.read_text().splitlines() for a in json.loads(line)["anomalies"]]


def _ended_conversation(persona: Path, sid: str = SID) -> None:
    """A conversation copied by the daily step, then closed: its last turns went to the archive just before the buffer went."""
    buffer = persona / f"active_conversations/{sid}.jsonl"
    buffer.write_bytes(json.dumps(_turn("a") | {"session_id": sid}).encode() + b"\n")
    append_archive(persona, sid, [_turn("bb") | {"session_id": sid}])
    run_daily_copies(persona)
    append_archive(persona, sid, [_turn("a") | {"session_id": sid}])
    buffer.unlink()


def test_an_ended_conversation_moves_into_the_zip_with_its_last_turns(persona: Path) -> None:
    _ended_conversation(persona)
    buffer_copy = _copy(persona, BUFFER_NAME).read_bytes()

    run_weekly_backups(persona)

    assert _members(persona, "conversations.zip") == {
        BUFFER_NAME: buffer_copy,
        SEGMENT_NAME: (persona / SEGMENT_NAME).read_bytes(),
    }
    assert not _copy(persona, BUFFER_NAME).exists() and not _copy(persona, SEGMENT_NAME).exists()
    run_daily_copies(persona)  # a file whose copy is in the zip is not copied again
    assert not _copy(persona, SEGMENT_NAME).exists()
    assert _actions(persona) == []


def test_a_live_conversation_stays_out_of_the_zip(persona: Path) -> None:
    (persona / BUFFER_NAME).write_bytes(json.dumps(_turn("a")).encode() + b"\n")
    run_daily_copies(persona)

    run_weekly_backups(persona)

    assert _copy(persona, BUFFER_NAME).exists() and not _zip(persona, "conversations.zip").exists()


def test_a_zip_that_holds_a_different_member_keeps_it_and_the_copy_stays(persona: Path) -> None:
    _ended_conversation(persona)
    target = _zip(persona, "conversations.zip")
    with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_BZIP2) as zf:
        zf.writestr("active_conversations/other.jsonl", b"an earlier conversation\n")
        zf.writestr(SEGMENT_NAME, b"something else\n")

    run_weekly_backups(persona)

    assert _copy(persona, SEGMENT_NAME).exists()
    assert "alarmed_unrecoverable" in _actions(persona)
    assert _members(persona, "conversations.zip")[SEGMENT_NAME] == b"something else\n"  # neither replaced nor removed


# -- a damaged zip is made new (#838 7.8, B55 Q3) -------------------------------

ZIPS = ("uploads", "conversations")
DAMAGE = ("a-flipped-member", "a-flipped-list", "a-short-list", "cut", "cannot-be-read")


def _filled(persona: Path, half: str) -> tuple[Path, dict[str, bytes]]:
    """A zip of ``half`` holding three members that nothing on the disk has and the members of ``half``'s own files, then one more
    file to add, so that the next run writes the zip."""
    target = _zip(persona, f"{half}.zip")
    only_zip = {f"files/{i}-only-in-the-zip": bytes([i]) * 400 for i in range(1, 4)}
    add_to_zip(target, [(name, lambda data=data: data) for name, data in only_zip.items()])
    if half == "uploads":
        sha = save_image_bytes(persona, PNG, "image/png").sha
        new = {f"images/{sha}.png": PNG}
    else:
        _ended_conversation(persona)
        new = {name: (persona / name).read_bytes() for name in (SEGMENT_NAME,)}
    return target, only_zip | new


def _readable(target: Path) -> dict[str, bytes]:
    """Every member of ``target`` that can still be read."""
    found: dict[str, bytes] = {}
    try:
        with zipfile.ZipFile(target) as zf:
            for info in zf.infolist():
                try:
                    found[info.filename] = zf.read(info)
                except Exception:  # noqa: BLE001 - a damaged member
                    pass
    except Exception:  # noqa: BLE001 - a damaged list
        pass
    return found


def _damage(target: Path, damage: str, monkeypatch) -> None:
    with zipfile.ZipFile(target) as zf:
        infos, start = zf.infolist(), zf.start_dir
    if damage == "a-flipped-member":
        _flip(target, _data_offset(infos[1]))
    elif damage == "a-flipped-list":
        _flip(target, start)  # the first entry's signature
    elif damage == "a-short-list":  # the first entry's extra length: the entries behind it vanish without an error
        _flip(target, start + 31)
    elif damage == "cut":
        target.write_bytes(target.read_bytes()[:-30])
    else:
        _refuse_reads(target, monkeypatch, PermissionError(13, "Permission denied"))


def _refuse_reads(target: Path, monkeypatch, fault: OSError) -> None:
    """Every read open of the zip raises ``fault`` for as long as this file is at its place. A ``PermissionError`` stands for
    missing rights: Windows gives a held file the same error and is asked which it is, so that answer is given too."""
    if isinstance(fault, PermissionError):
        monkeypatch.setattr(backup_zip, "_access_denied", lambda _path: True)
    real, inode = io.open, target.stat().st_ino

    def open_(file, mode="r", *args, **kwargs):
        if str(file) == str(target) and "r" in mode and os.stat(file).st_ino == inode:
            raise fault
        return real(file, mode, *args, **kwargs)

    monkeypatch.setattr(io, "open", open_)
    monkeypatch.setattr("builtins.open", open_)


def _kept(persona: Path) -> list[Path]:
    return sorted((persona / dev_constants.DAMAGED_FILES_DIRNAME).glob("*/backups/*.zip"))


def _rows(persona: Path) -> list[dict]:
    log = persona / dev_constants.HEARTBEAT_LOG_NAME
    return [a for line in log.read_text().splitlines() for a in json.loads(line)["anomalies"]]


@pytest.mark.large_grid(reason="#838 A-47 and A-48 ask for each damaged zip of both zips", ids=10)
@pytest.mark.parametrize("damage", DAMAGE)
@pytest.mark.parametrize("half", ZIPS)
def test_a_damaged_zip_is_made_new_from_what_still_reads(persona: Path, monkeypatch, half: str, damage: str) -> None:
    target, members = _filled(persona, half)
    _damage(target, damage, monkeypatch)
    old_bytes = None if damage == "cannot-be-read" else target.read_bytes()
    still = {} if old_bytes is None else _readable(target)

    run_weekly_backups(persona)
    if damage == "cannot-be-read":  # left for the next weekly run; then it counts as damaged
        assert _kept(persona) == []
        assert json.loads((persona / "questions.json").read_text())["files"][f"backups/{half}.zip"]["weekly"] is True
        run_weekly_backups(persona)
    run_weekly_backups(persona)
    run_weekly_backups(persona)

    new = _members(persona, f"{half}.zip")
    assert still.items() <= new.items()
    on_disk = set(members) - {name for name in members if name.startswith("files/")}
    assert on_disk <= set(new)
    (kept,) = _kept(persona)
    if old_bytes is not None:
        assert kept.read_bytes() == old_bytes
    (row,) = [a for a in _rows(persona) if a["action"] == "kept_aside"]
    assert row["quarantine_path"] == kept.relative_to(persona).as_posix()
    assert (set(members) - set(new)) <= {name for name in members if name.startswith("files/")}
    if damage == "a-flipped-member":
        assert all(name in row["detail"] for name in set(members) - set(new))  # named
    else:
        assert "could not be read" in row["detail"]
    assert _left(target.parent) == sorted({f"{half}.zip"} | {p.name for p in target.parent.glob("*.zip")})
    assert not target.with_name(f"{target.name}.next").exists()


def test_the_daily_step_noting_an_unreadable_zip_is_not_the_first_weekly_run(persona: Path, monkeypatch) -> None:
    target, _members_before = _filled(persona, "conversations")
    _refuse_reads(target, monkeypatch, PermissionError(13, "Permission denied"))
    run_daily_copies(persona)

    run_weekly_backups(persona)

    assert _kept(persona) == []


@pytest.mark.parametrize(
    "fault",
    [OSError(errno.ENOSPC, "No space left on device"), OSError(errno.EBUSY, "Device or resource busy")],
    ids=["full", "held"],
)
def test_a_held_zip_or_a_full_disk_changes_nothing(persona: Path, monkeypatch, fault: OSError) -> None:
    target, _members_before = _filled(persona, "uploads")
    before = target.read_bytes()
    _refuse_reads(target, monkeypatch, fault)

    for _ in range(3):
        run_weekly_backups(persona)

    monkeypatch.undo()
    assert target.read_bytes() == before and _kept(persona) == []
    assert "weekly" not in (persona / "questions.json").read_text()


def test_a_full_disk_before_a_rebuild_changes_nothing(persona: Path, monkeypatch) -> None:
    target, _members_before = _filled(persona, "uploads")
    _damage(target, "a-flipped-member", monkeypatch)
    before = target.read_bytes()
    usage = shutil.disk_usage(persona)
    monkeypatch.setattr(shutil, "disk_usage", lambda _path: usage._replace(free=len(before)))

    run_weekly_backups(persona)

    assert target.read_bytes() == before and _kept(persona) == []
    assert _left(target.parent) == ["uploads.zip"]


class _Killed(BaseException):
    """A killed process: nothing of the code's own handlers runs on it but ``finally``, which a kill would not run either; the
    checks below hold at the moment it is raised."""


def _keep_by(mode: str, monkeypatch) -> None:
    """How the damaged zip can be set aside: a hard link, a copy where there are none, or only a move."""

    def refused(*_args, **_kwargs):
        raise OSError(errno.EOPNOTSUPP, "no hard links")  # not EPERM: a PermissionError reads as a held file on Windows

    if mode != "hard-links":
        monkeypatch.setattr(os, "link", refused)
    if mode == "move-only":
        monkeypatch.setattr(weekly_backup, "link_aside", refused)


@pytest.mark.large_grid(reason="each way of setting the old zip aside has its own steps to be killed between, in both zips", ids=6)
@pytest.mark.parametrize("mode", ["hard-links", "copy", "move-only"])
@pytest.mark.parametrize("half", ZIPS)
def test_a_rebuild_killed_between_any_two_steps_loses_nothing(persona: Path, monkeypatch, half: str, mode: str) -> None:
    """At every write, link, copy and rename of a rebuild: every member the old zip still gave is in the zip at its place, in a
    kept-aside copy or in the checked new file; and the next run ends with all of them in the zip."""
    target, _members_before = _filled(persona, half)
    _damage(target, "a-flipped-member", monkeypatch)
    still = _readable(target)
    _keep_by(mode, monkeypatch)
    staged = target.with_name(f"{target.name}.next")

    def held_somewhere() -> None:
        for name, data in still.items():
            assert any(_readable(path).get(name) == data for path in [target, staged, *_kept(persona)]), name

    steps: list[str] = []
    real = {"writestr": zipfile.ZipFile.writestr, "link": os.link, "replace": os.replace}

    def stepping(label: str):
        def step(*args, **kwargs):
            held_somewhere()
            steps.append(label)
            if len(steps) == kill_at:
                raise _Killed
            result = real[label](*args, **kwargs)
            held_somewhere()
            return result

        return step

    kill_at = 0
    untouched = persona.with_name("untouched")
    shutil.copytree(persona, untouched)
    while True:
        kill_at += 1
        steps.clear()
        shutil.rmtree(persona)
        shutil.copytree(untouched, persona)
        with monkeypatch.context() as patched:
            patched.setattr(zipfile.ZipFile, "writestr", stepping("writestr"))
            if mode == "hard-links":
                patched.setattr(os, "link", stepping("link"))
            patched.setattr(os, "replace", stepping("replace"))
            try:
                run_weekly_backups(persona)
                break
            except _Killed:
                pass
        held_somewhere()
        run_weekly_backups(persona)
        assert still.items() <= _members(persona, f"{half}.zip").items(), steps
    assert kill_at > len(still)


@pytest.mark.parametrize(
    ("damage", "after"),
    [("a-flipped-member", 1), ("a-flipped-list", 0)],
    ids=["while-the-old-members-are-carried", "while-the-disk-is-added"],
)
def test_a_stopped_rebuild_leaves_the_old_zip(persona: Path, monkeypatch, damage: str, after: int) -> None:
    target, _members_before = _filled(persona, "uploads")
    save_image_bytes(persona, PNG + b"2", "image/png")  # a second file of the disk, so the stop falls between two
    _damage(target, damage, monkeypatch)
    before = target.read_bytes()
    carried: list[int] = []
    real = zipfile.ZipFile.writestr

    def writestr(zf, *args, **kwargs):
        real(zf, *args, **kwargs)
        if zf.mode == "w":  # the rebuild's new file, not the ordinary add's copy
            carried.append(1)

    monkeypatch.setattr(zipfile.ZipFile, "writestr", writestr)

    run_weekly_backups(persona, lambda: len(carried) > after - 1 and bool(carried))

    assert target.read_bytes() == before and _kept(persona) == [] and _left(target.parent) == ["uploads.zip"]


@pytest.mark.parametrize("mode", ["hard-links", "move-only"])
def test_a_refused_replace_keeps_the_damaged_zip_in_place_and_keeps_no_second_name(persona: Path, monkeypatch, mode: str) -> None:
    target, _members_before = _filled(persona, "uploads")
    _damage(target, "a-flipped-member", monkeypatch)
    _keep_by(mode, monkeypatch)
    before = target.read_bytes()
    real = os.replace
    swaps: list[str] = []

    def refused(src, dst, *args, **kwargs):
        if str(dst) == str(target) and str(src).endswith(".next"):
            swaps.append(str(src))
            raise OSError(errno.EBUSY, "Device or resource busy")
        return real(src, dst, *args, **kwargs)

    monkeypatch.setattr(os, "replace", refused)

    run_weekly_backups(persona)

    assert swaps and target.read_bytes() == before and _kept(persona) == []


@pytest.mark.parametrize("free", [None, 10], ids=["room", "little-room"])
def test_a_refused_swap_of_a_sound_zip_is_reported_and_nothing_is_rebuilt(persona: Path, monkeypatch, free: int | None) -> None:
    target, members_before = _filled(persona, "uploads")
    added = save_image_bytes(persona, PNG + b"later", "image/png").sha
    before = target.read_bytes()
    real = os.replace

    def refused(src, dst, *args, **kwargs):
        if str(dst) == str(target):  # both names, as the system gives them
            raise PermissionError(errno.EACCES, "Permission denied", str(src), None, str(dst))
        return real(src, dst, *args, **kwargs)

    monkeypatch.setattr(os, "replace", refused)
    if free is not None:
        usage = shutil.disk_usage(persona)
        monkeypatch.setattr(shutil, "disk_usage", lambda _path: usage._replace(free=free))

    run_weekly_backups(persona)

    (row,) = _rows(persona)
    assert "Permission denied" in row["detail"] and "no room" not in row["detail"]
    assert target.read_bytes() == before and _kept(persona) == [] and _left(target.parent) == ["uploads.zip"]
    monkeypatch.undo()
    run_weekly_backups(persona)
    assert set(_readable(target)) == set(members_before) | {f"images/{added}.png"}


def test_a_damaged_zip_that_cannot_be_kept_aside_says_so(persona: Path, monkeypatch) -> None:
    target, _members_before = _filled(persona, "uploads")
    _damage(target, "a-flipped-member", monkeypatch)
    before = target.read_bytes()

    def refused(*_args, **_kwargs):
        raise PermissionError(errno.EACCES, "Permission denied", str(persona / dev_constants.DAMAGED_FILES_DIRNAME))

    monkeypatch.setattr(backup_zip, "_access_denied", lambda _path: True)  # Windows: missing rights, not a held file
    monkeypatch.setattr(weekly_backup, "link_aside", refused)
    monkeypatch.setattr(weekly_backup, "move_aside", refused)

    run_weekly_backups(persona)

    (row,) = _rows(persona)
    assert row["detail"].startswith(f"the damaged zip could not be kept in {dev_constants.DAMAGED_FILES_DIRNAME}/: ")
    assert "Permission denied" in row["detail"]
    assert target.read_bytes() == before and _kept(persona) == [] and _left(target.parent) == ["uploads.zip"]


def test_a_damaged_upload_is_put_back_before_its_damaged_zip_is_made_new(persona: Path, monkeypatch) -> None:
    sha = save_image_bytes(persona, PNG, "image/png").sha
    run_weekly_backups(persona)
    target = _zip(persona, "uploads.zip")
    add_to_zip(target, [("files/only", lambda: b"o" * 400)])
    with zipfile.ZipFile(target) as zf:
        _flip(target, _data_offset(zf.getinfo("files/only")))
    (persona / "images" / f"{sha}.png").write_bytes(b"damaged")
    save_image_bytes(persona, PNG + b"2", "image/png")

    run_weekly_backups(persona)

    assert (persona / "images" / f"{sha}.png").read_bytes() == PNG
    (row,) = [a for a in _rows(persona) if a["action"] == "kept_aside"]
    assert "files/only" in row["detail"] and sha not in row["detail"]


def test_a_lost_member_that_is_still_on_the_disk_is_not_named(persona: Path) -> None:
    """A conversation's archive file is still there; its buffer is gone with the conversation."""
    _ended_conversation(persona)
    run_weekly_backups(persona)
    target = _zip(persona, "conversations.zip")
    with zipfile.ZipFile(target) as zf:
        offsets = [_data_offset(zf.getinfo(name)) for name in (BUFFER_NAME, SEGMENT_NAME)]
    for offset in offsets:
        _flip(target, offset)
    _ended_conversation(persona, "sess_two")

    run_weekly_backups(persona)

    (row,) = [a for a in _rows(persona) if a["action"] == "kept_aside"]
    assert BUFFER_NAME in row["detail"] and SEGMENT_NAME not in row["detail"]


def test_no_flipped_byte_loses_a_member_without_saying_so(persona: Path, monkeypatch) -> None:
    """Every byte of a small zip in turn: after one run that adds a file, each old member is either still given or named."""
    target = _zip(persona, "uploads.zip")
    a, b = (f"files/{hashlib.sha256(data).hexdigest()}" for data in (b"a" * 8, b"b" * 8))  # an upload is named by its content
    add_to_zip(target, [(a, lambda: b"a" * 8), (b, lambda: b"b" * 8)])
    whole = target.read_bytes()
    sha = save_image_bytes(persona, PNG, "image/png").sha
    log = persona / dev_constants.HEARTBEAT_LOG_NAME
    # Every digit of a member's name takes one path, so of each run of them only the first and the last are flipped.
    inner = {i for found in re.finditer(rb"[0-9a-f]{64}", whole) for i in range(found.start() + 1, found.end() - 1)}
    for offset in sorted(set(range(len(whole))) - inner):
        target.write_bytes(whole)
        _flip(target, offset)
        log.unlink(missing_ok=True)

        run_weekly_backups(persona)

        new = _readable(target)
        said = log.read_text() if log.exists() else ""
        for name, data in ((a, b"a" * 8), (b, b"b" * 8)):
            # named as the list has it, which the flip may have changed
            assert new.get(name) == data or "lost from the backup: " in said or "could not be read" in said, (offset, name)
        assert f"images/{sha}.png" in new or "io_fault" in said, offset
        shutil.rmtree(persona / dev_constants.DAMAGED_FILES_DIRNAME, ignore_errors=True)


def _left(folder: Path) -> list[str]:
    return sorted(p.name for p in folder.iterdir() if p.is_file())


def _stop_from(call: int | None, on_stop=lambda: None):
    """A stop that is asked for from the ``call``-th question on (never for None); ``on_stop`` runs at that question."""
    asked: list[int] = []

    def stop() -> bool:
        asked.append(1)
        if len(asked) == call:
            on_stop()
        return call is not None and len(asked) >= call

    return stop


def test_the_entry_of_a_folder_is_no_member(persona: Path) -> None:
    members = _app_members("conversations")
    target = _zip_of(persona, "conversations", members)
    # Written as files and then renamed: not every Python packs a name that ends in "/".
    methods = {"fold-s_": zipfile.ZIP_STORED, "fold-d_": zipfile.ZIP_DEFLATED, "fold-b_": zipfile.ZIP_BZIP2}
    with zipfile.ZipFile(target, "a") as zf:
        for name, method in methods.items():
            zf.writestr(name, b"", compress_type=method)
    for name in methods:
        for in_header in (True, False):
            _rename(target, name, name.replace("_", "/"), in_header=in_header)
    folders = {"fold-s/", "fold-d/", "fold-b/"}
    added = _one_more(persona, "conversations")

    run_weekly_backups(persona)

    assert _readable(target).keys() == members.keys() | added.keys() | folders  # sound: nothing is made new

    _flip(target, _data_offset(_places_of(target)[0]))
    entry = _places(target)[1][1]  # and the second reads as an empty member by its entry: it comes back
    _poke(target, entry + _ENTRY_FIELDS["crc"], bytes(4))
    _poke(target, entry + _ENTRY_FIELDS["size"], bytes(4))
    _ended_conversation(persona, "sess_two")
    run_weekly_backups(persona)

    assert not folders & _readable(target).keys() and _readable(target)[SECOND] == members[SECOND]
    (row,) = [a["detail"] for a in _rows(persona) if a["action"] == "kept_aside"]
    assert f"lost from the backup: {FIRST};" in row, row
    assert "entries that look like folders were not taken over: fold-s/, fold-d/, fold-b/" in row, row


def test_too_little_memory_damages_an_lzma_member_and_no_bzip2_one(persona: Path, monkeypatch) -> None:
    def no_memory(*args, **kwargs):
        raise MemoryError

    members = _app_members("conversations")
    target = _zip(persona, "conversations.zip")
    target.parent.mkdir(parents=True)
    with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_LZMA) as zf:
        for name, data in members.items():
            zf.writestr(name, data)
    added = _one_more(persona, "conversations")
    monkeypatch.setattr(lzma, "LZMADecompressor", no_memory)

    run_weekly_backups(persona)

    assert _members(persona, "conversations.zip") == added
    monkeypatch.setattr(bz2, "BZ2Decompressor", no_memory)
    with pytest.raises(MemoryError):
        backup_zip.read_member(target, SEGMENT_NAME)


def _flip(path: Path, offset: int) -> None:
    with open(path, "rb+") as fh:
        fh.seek(offset)
        byte = fh.read(1)[0]
        fh.seek(offset)
        fh.write(bytes([byte ^ 0xFF]))


def _data_offset(info: zipfile.ZipInfo) -> int:
    return info.header_offset + 30 + len(info.filename) + 10  # the local header, the name, then into the packed bytes


# -- whole members behind a damaged list (#838 step 50, B67) --------------------

SEGMENTS = [f"archived_conversations/sess_old.{n:03}.jsonl" for n in range(2)] + ["active_conversations/sess_gone.jsonl"]


def _app_members(half: str) -> dict[str, bytes]:
    """Three members of ``half``'s zip under names the app gives, with nothing of them on the disk."""
    if half == "conversations":
        return {name: json.dumps(_turn("a") | {"text": f"turn {i} " * 30}).encode() + b"\n" for i, name in enumerate(SEGMENTS)}
    blobs = [b"a stored note\n" * 20, PNG + b"first", b"another stored note\n" * 20]
    folders = [("files/", ""), ("images/", ".png"), ("files/", "")]
    return {
        f"{folder}{hashlib.sha256(data).hexdigest()}{ext}": data for data, (folder, ext) in zip(blobs, folders, strict=True)
    }


def _zip_of(persona: Path, half: str, members: dict[str, bytes]) -> Path:
    target = _zip(persona, f"{half}.zip")
    add_to_zip(target, [(name, lambda data=data: data) for name, data in members.items()])
    return target


def _one_more(persona: Path, half: str) -> dict[str, bytes]:
    """A file of the disk that the next run adds, so that it writes the zip."""
    if half == "uploads":
        data = PNG + b"new"
        return {f"images/{save_image_bytes(persona, data, 'image/png').sha}.png": data}
    _ended_conversation(persona)
    return {BUFFER_NAME: _copy(persona, BUFFER_NAME).read_bytes(), SEGMENT_NAME: (persona / SEGMENT_NAME).read_bytes()}


def _places(target: Path) -> tuple[list[zipfile.ZipInfo], list[int], int]:
    """The entries of a sound zip, where each stands in the list, and where the end record stands."""
    with zipfile.ZipFile(target) as zf:
        infos, at = zf.infolist(), zf.start_dir
    entries = []
    for info in infos:
        entries.append(at)
        at += 46 + len(info.filename)
    return infos, entries, at


def _poke(path: Path, offset: int, new: bytes) -> None:
    with open(path, "rb+") as fh:
        fh.seek(offset)
        fh.write(new)


# (where, offset in it): the second member's entry, the end record, or the second member's own header
_ENTRY_FIELDS = {
    "signature": 0, "made-by": 4, "needed": 6, "flags": 8, "method": 10, "time": 12, "crc": 16, "packed-size": 20,
    "size": 24, "name-length": 28, "extra-length": 30, "comment-length": 32, "disk": 34, "attributes": 38,
    "place": 42, "name": 46 + 20,
}
_END_FIELDS = {"signature": 0, "disk": 4, "list-disk": 6, "count-here": 8, "count": 10, "list-size": 12, "list-place": 16, "comment": 20}
_HEADER_FIELDS = {"signature": 0, "needed": 4, "flags": 6, "method": 8, "crc": 14, "packed-size": 18, "size": 22, "name-length": 26, "extra-length": 28, "name": 30 + 20}
_DAMAGED_PARTS = (
    [("entry", field) for field in _ENTRY_FIELDS]
    + [("end", field) for field in _END_FIELDS]
    + [("header", field) for field in _HEADER_FIELDS]
    + [("cut", "inside-the-list"), ("data", "and-the-list")]
)


@pytest.mark.large_grid(reason="#838 A-47 asks for each part of the list and of the end record, in both zips", ids=72)
@pytest.mark.parametrize(("where", "field"), _DAMAGED_PARTS, ids=[f"{w}-{f}" for w, f in _DAMAGED_PARTS])
@pytest.mark.parametrize("half", ZIPS)
def test_every_whole_member_of_a_damaged_zip_is_in_the_new_one(persona: Path, half: str, where: str, field: str) -> None:
    members = _app_members(half)
    target = _zip_of(persona, half, members)
    infos, entries, end = _places(target)
    whole = dict(members)
    if where == "entry":
        _flip(target, entries[1] + _ENTRY_FIELDS[field])
    elif where == "end":
        _flip(target, end + _END_FIELDS[field])
    elif where == "header":
        _flip(target, infos[1].header_offset + _HEADER_FIELDS[field])
    elif where == "cut":
        target.write_bytes(target.read_bytes()[: entries[1] + 10])
    else:
        _flip(target, _data_offset(infos[1]))
        _flip(target, entries[0])
        del whole[infos[1].filename]
    added = _one_more(persona, half)

    run_weekly_backups(persona)

    new = _members(persona, f"{half}.zip")
    assert new.items() >= (whole | added).items()
    assert set(new) <= set(members) | set(added)
    if where == "data":
        (row,) = [a for a in _rows(persona) if a["action"] == "kept_aside"]
        assert "others can be missing" in row["detail"]


@pytest.mark.parametrize(
    "damage",
    ["every-place-up", "every-place-down", "two-places-swapped", "one-place-moved-over-an-entry", "an-entry-listed-twice", "check-number-and-header-name", "numbers-zeroed", "stored-and-holding-nothing"],
)
def test_a_member_gets_no_name_from_an_entry_that_describes_another(persona: Path, damage: str) -> None:
    """A damaged place in the list can be another member's header: each keeps its own name, and all come back."""
    members = _app_members("conversations")
    target = _zip_of(persona, "conversations", members)
    infos, entries, end = _places(target)
    places = [struct.pack("<L", info.header_offset) for info in infos]
    if damage.startswith("every-place"):  # the end record's list place, off by one member's length: all places shift with it
        step = infos[1].header_offset if damage.endswith("down") else -infos[1].header_offset
        list_place = _central_start(target)
        _poke(target, end + 16, struct.pack("<L", list_place + step))
    elif damage == "two-places-swapped":
        _poke(target, entries[0] + 42, places[1])
        _poke(target, entries[1] + 42, places[0])
    elif damage == "one-place-moved-over-an-entry":  # the first entry points at the second member and hides its entry
        _poke(target, entries[0] + 42, places[1])
        _poke(target, entries[0] + 32, struct.pack("<H", entries[2] - entries[1]))
    elif damage == "numbers-zeroed":  # check number and sizes: zipfile would read an empty member with a right check number
        _poke(target, entries[0] + 16, bytes(12))
    elif damage == "stored-and-holding-nothing":  # packed bytes left: a stored member of no size reads as empty, check right
        _poke(target, entries[0] + 10, bytes(2))
        _poke(target, entries[0] + 16, bytes(4))
        _poke(target, entries[0] + 24, bytes(4))
    elif damage == "an-entry-listed-twice":
        _poke(target, entries[1], target.read_bytes()[entries[0] : entries[1]])
    else:
        _flip(target, entries[0] + _ENTRY_FIELDS["crc"])
        _rename(target, FIRST, NO_NAME, in_header=True)
    added = _one_more(persona, "conversations")

    run_weekly_backups(persona)

    assert _members(persona, "conversations.zip") == members | added
    (row,) = [a for a in _rows(persona) if a["action"] == "kept_aside"]
    assert "no member that could be named is lost" in row["detail"], row["detail"]


def test_a_lost_member_is_named_though_another_reads_with_the_same_bytes(persona: Path) -> None:
    target = _zip_of(persona, "conversations", {FIRST: b"same\n", SECOND: b"same\n"})
    _flip(target, _data_offset(_places_of(target)[0]))
    _one_more(persona, "conversations")

    run_weekly_backups(persona)

    (row,) = [a for a in _rows(persona) if a["action"] == "kept_aside"]
    assert f"lost from the backup: {FIRST}" in row["detail"]


@pytest.mark.parametrize(
    ("damaged", "said", "not_said"),
    [
        ("list-signature", ["its list of members was damaged", "header: 3", "only the header gives", "others can be missing"], []),
        ("list-place", ["its list of members was damaged", "header: 3"], ["others can be missing", "only the header"]),
        ("one-header", ["header: 1"], ["list of members was damaged", "only the header", "others can be missing"]),
    ],
)
def test_the_row_says_how_the_members_came_back(persona: Path, damaged: str, said: list[str], not_said: list[str]) -> None:
    target = _zip_of(persona, "conversations", _app_members("conversations"))
    infos, entries, end = _places(target)
    _flip(target, {"list-signature": entries[0], "list-place": end + 16, "one-header": infos[1].header_offset}[damaged])
    _one_more(persona, "conversations")

    run_weekly_backups(persona)

    (row,) = [a for a in _rows(persona) if a["action"] == "kept_aside"]
    assert all(text in row["detail"] for text in said), row["detail"]
    assert not any(text in row["detail"] for text in not_said), row["detail"]
    assert "no member that could be named is lost" in row["detail"]


def _rename(target: Path, name: str, new: str, *, in_header: bool) -> None:
    """Write ``new``, of the same length, over ``name`` in its header (the first place) or in its entry (the last)."""
    data = target.read_bytes()
    assert len(new) == len(name)
    _poke(target, data.find(name.encode()) if in_header else data.rfind(name.encode()), new.encode())


FIRST, SECOND, BUFFER = SEGMENTS
OTHER = FIRST.replace(".000.", ".007.")
NO_NAME = FIRST.replace("archived", "archivad")


@pytest.mark.parametrize(
    ("list_name", "header_name", "list_broken", "kept_as", "said"),
    [
        (OTHER, None, False, "own", [f"names it {OTHER} and the header names it {FIRST}; it is kept under neither, as {OTHER}."]),
        (SECOND, None, False, "own", [f"names it {SECOND} and the header names it {FIRST}; it is kept under neither, as {SECOND}."]),
        (NO_NAME, None, False, FIRST, []),
        (None, OTHER, True, OTHER, [f"only the header gives: {OTHER}"]),
        (NO_NAME, NO_NAME.replace("archivad", "archivid"), False, None, [f"lost from the backup: {NO_NAME}"]),
    ],
    ids=["both-count-and-differ", "the-list-name-is-a-siblings", "the-list-name-is-none", "no-list", "neither-counts"],
)
def test_a_conversation_found_again_is_named_by_the_list_then_its_header(
    persona: Path, list_name: str | None, header_name: str | None, list_broken: bool, kept_as: str | None, said: list[str]
) -> None:
    members = _app_members("conversations")
    target = _zip_of(persona, "conversations", members)
    if list_name is not None:
        _rename(target, FIRST, list_name, in_header=False)
    if header_name is not None:
        _rename(target, FIRST, header_name, in_header=True)
    if list_broken:
        _flip(target, _places(target)[1][0])
    added = _one_more(persona, "conversations")

    run_weekly_backups(persona)

    expected = {name: data for name, data in members.items() if name != FIRST} | added
    if kept_as == "own":  # under neither name: made from the list's and the text's check number
        kept_as = own_name(list_name, members[FIRST])
    if kept_as is not None:
        expected[kept_as] = members[FIRST]
    assert _members(persona, "conversations.zip") == expected
    (row,) = [a for a in _rows(persona) if a["action"] == "kept_aside"]
    assert all(text.rstrip(".") in row["detail"] for text in said), row["detail"]


@pytest.mark.parametrize(
    "header_name", [FIRST, SECOND.replace("archived", "archivad")], ids=["both-read-through-the-list", "one-by-the-list-only"]
)
def test_two_texts_that_claim_one_name_are_both_kept_under_names_of_their_own(persona: Path, header_name: str) -> None:
    """Nobody takes the name. The live file is added again under it, and a later rebuild keeps both texts (B80)."""
    members = _app_members("conversations")
    target = _zip_of(persona, "conversations", members)
    _rename(target, SECOND, header_name, in_header=True)
    _rename(target, SECOND, FIRST, in_header=False)
    added = _one_more(persona, "conversations")

    run_weekly_backups(persona)

    own = {own_name(FIRST, members[name]): members[name] for name in (FIRST, SECOND)}
    expected = own | {BUFFER: members[BUFFER]} | added
    assert _members(persona, "conversations.zip") == expected
    (row,) = [a for a in _rows(persona) if a["action"] == "kept_aside"]
    assert f"more than one file claimed the name {FIRST}" in row["detail"] and all(name in row["detail"] for name in own), row["detail"]
    assert "only the header" not in row["detail"], row["detail"]

    (persona / FIRST).write_bytes(members[FIRST])
    run_daily_copies(persona)
    run_weekly_backups(persona)

    assert _members(persona, "conversations.zip") == expected | {FIRST: members[FIRST]}

    _flip(target, _places(target)[1][0])  # the list again: every member is now found by its header
    later = "archived_conversations/sess_two.000.jsonl"
    (persona / later).write_bytes(members[FIRST])
    run_daily_copies(persona)
    run_weekly_backups(persona)

    assert _members(persona, "conversations.zip") == expected | {FIRST: members[FIRST], later: members[FIRST]}
    header_only = _rows(persona)[-1]["detail"].partition("only the header gives: ")[2].partition(";")[0]
    assert BUFFER in header_only and not any(name in header_only for name in own), header_only


@pytest.mark.parametrize(
    ("method", "list_broken"),
    [(zipfile.ZIP_STORED, False), (zipfile.ZIP_DEFLATED, True), (zipfile.ZIP_LZMA, False)],
    ids=["stored", "deflate-with-a-damaged-list", "lzma"],
)
def test_a_zip_packed_again_by_hand_is_read(persona: Path, method: int, list_broken: bool) -> None:
    members = _app_members("uploads")
    target = _zip_of(persona, "uploads", members)
    with zipfile.ZipFile(target, "w", compression=method) as zf:
        for name, data in members.items():
            zf.writestr(name, data)
    if list_broken:
        _flip(target, _central_start(target))
    added = _one_more(persona, "uploads")

    run_weekly_backups(persona)

    assert _readable(target) == members | added  # a sound one keeps the packing it has
    rows = [a["detail"] for a in _rows(persona) if a["action"] == "kept_aside"]
    assert len(rows) == list_broken and all("no member that could be named is lost" in row for row in rows), rows


@pytest.mark.parametrize("kind", ["image", "file"])
def test_an_upload_whose_names_are_both_damaged_is_named_by_its_content(persona: Path, kind: str) -> None:
    members = _app_members("uploads")
    target = _zip_of(persona, "uploads", members)
    name = next(name for name in members if name.startswith(f"{kind}s/"))
    for letter, in_header in (("y", True), ("x", False)):
        _rename(target, name, letter * len(name), in_header=in_header)
    added = _one_more(persona, "uploads")

    run_weekly_backups(persona)

    assert _members(persona, "uploads.zip") == members | added


@pytest.mark.parametrize("field", ["size", "crc"])
def test_a_member_with_a_wrong_size_or_check_number_is_not_taken(persona: Path, field: str) -> None:
    members = _app_members("uploads")
    target = _zip_of(persona, "uploads", members)
    infos, entries, _end = _places(target)
    _flip(target, entries[0])  # only the header is left to go by
    _flip(target, infos[1].header_offset + _HEADER_FIELDS[field])
    added = _one_more(persona, "uploads")

    run_weekly_backups(persona)

    lost = infos[1].filename
    assert _members(persona, "uploads.zip") == {n: d for n, d in members.items() if n != lost} | added


def test_a_member_of_zip64_size_with_a_damaged_header_comes_back(persona: Path, monkeypatch) -> None:
    monkeypatch.setattr(zipfile, "ZIP64_LIMIT", 100)  # every member and place here needs the long fields
    members = _app_members("uploads")
    target = _zip_of(persona, "uploads", members)
    infos = _places_of(target)
    _flip(target, infos[0].header_offset)  # found by its entry, past the header's long field
    added = _one_more(persona, "uploads")

    run_weekly_backups(persona)

    assert _members(persona, "uploads.zip") == members | added
    _flip(target, _central_start(target))  # and by the headers, whose sizes are in that field
    save_image_bytes(persona, PNG + b"later", "image/png")

    run_weekly_backups(persona)

    assert _members(persona, "uploads.zip").items() >= (members | added).items()


def _places_of(target: Path) -> list[zipfile.ZipInfo]:
    with zipfile.ZipFile(target) as zf:
        return zf.infolist()


def _central_start(target: Path) -> int:
    with zipfile.ZipFile(target) as zf:
        return zf.start_dir


def test_a_member_found_again_leaves_a_different_copy_on_the_disk(persona: Path) -> None:
    _ended_conversation(persona)
    target = _zip_of(persona, "conversations", {SEGMENT_NAME: b"what the zip held\n"})
    _flip(target, _central_start(target))

    run_weekly_backups(persona)

    assert _members(persona, "conversations.zip")[SEGMENT_NAME] == b"what the zip held\n"
    assert _copy(persona, SEGMENT_NAME).read_bytes() == (persona / SEGMENT_NAME).read_bytes()
    assert "alarmed_unrecoverable" in _actions(persona)


@pytest.mark.parametrize(
    ("fault", "passing"),
    [("stop", False), ("a-passing-fault", True), ("a-piece-that-does-not-read", False)],
)
def test_a_walk_over_the_headers_that_cannot_finish(persona: Path, monkeypatch, fault: str, passing: bool) -> None:
    """A stop, or a fault that may pass, publishes nothing; a part of the file that stays unreadable is passed over."""
    members = _app_members("uploads")
    target = _zip_of(persona, "uploads", members)
    infos = _places_of(target)
    _flip(target, _central_start(target))
    before = target.read_bytes()
    third = infos[2].header_offset
    real = backup_zip._read_at

    def read_at(fh, place: int, size: int) -> bytes:
        if place == third and fault != "stop":
            raise OSError(errno.EIO, "Input/output error")
        return real(fh, place, size)

    monkeypatch.setattr(backup_zip, "_read_at", read_at)
    asked: list[int] = []

    def rebuild():
        return backup_zip.rebuild_zip(
            target,
            [],
            new_bytes=lambda _old: 0,
            before_swap=lambda _rebuilt: target,
            name_of=weekly_backup._upload_name,
            any_fault_is_damage=not passing,
            should_stop=(lambda: asked.append(1) or len(asked) > 1) if fault == "stop" else None,
        )

    if passing:
        with pytest.raises(OSError, match="Input/output"):
            rebuild()
    else:
        assert rebuild().published is (fault != "stop")

    if fault == "a-piece-that-does-not-read":
        assert set(_members(persona, "uploads.zip")) == set(members) - {infos[2].filename}
    else:
        assert target.read_bytes() == before and _left(target.parent) == ["uploads.zip"]


@pytest.mark.parametrize("state", ["missing-beside-a-sound-zip", "moved-aside-before-the-zip-is-new"])
def test_an_upload_the_zip_holds_and_the_disk_lacks_is_put_back(persona: Path, state: str) -> None:
    members = _app_members("uploads")
    target = _zip_of(persona, "uploads", members)
    name, data = next(iter(members.items()))
    (persona / name).parent.mkdir(parents=True, exist_ok=True)
    if state == "moved-aside-before-the-zip-is-new":
        (persona / name).write_bytes(b"damaged")
        _flip(target, _central_start(target))  # nothing can be put back from the zip as it is
        _one_more(persona, "uploads")

    run_weekly_backups(persona)

    assert (persona / name).read_bytes() == data
    assert all((persona / other).read_bytes() == members[other] for other in members)
    assert "blob_put_back" in _actions(persona)


def test_a_put_back_that_fails_does_not_stop_the_others(persona: Path) -> None:
    members = _app_members("uploads")
    target = _zip_of(persona, "uploads", members)
    infos = _places_of(target)
    first = min(members)
    _flip(target, _data_offset(next(info for info in infos if info.filename == first)))

    run_weekly_backups(persona)

    assert not (persona / first).exists()
    assert all((persona / name).read_bytes() == members[name] for name in members if name != first)


def test_a_stop_leaves_the_put_back_for_the_next_run(persona: Path) -> None:
    _zip_of(persona, "uploads", _app_members("uploads"))

    run_weekly_backups(persona, lambda: True)

    assert not (persona / "files").exists()


def _entry_of(info: zipfile.ZipInfo) -> tuple:
    """What a whole entry gives."""
    return info.filename, info.compress_type, info.header_offset, info.CRC, info.compress_size, info.file_size


def _random_damage(persona: Path, half: str, rounds: int) -> None:
    """``rounds`` times: a few random bytes, runs of zeros or a cut in a small zip, then ``rebuild_zip``. A member whose data is
    whole and whose entry or header is whole is in the new zip; nothing is in it with other bytes; every round ends."""
    members = _app_members(half)
    name_of = weekly_backup._upload_name if half == "uploads" else weekly_backup._conversation_name
    target = _zip_of(persona, half, members)
    sound = target.read_bytes()
    listed = {info.filename: info for info in _places_of(target)}
    spans = {
        name: (info.header_offset, info.header_offset + 30 + len(name), info.compress_size) for name, info in listed.items()
    }
    chance = random.Random(50)
    for turn in range(rounds):
        damaged = bytearray(sound)
        for _ in range(chance.randint(1, 3)):
            at = chance.randrange(len(damaged))
            kind = chance.choice(["byte", "byte", "byte", "zeros", "cut"])
            if kind == "byte":
                damaged[at] ^= chance.randrange(1, 256)
            elif kind == "zeros":
                run = len(damaged[at : at + chance.randint(1, 40)])
                damaged[at : at + run] = bytes(run)
            else:
                del damaged[max(at, 1) :]
        target.write_bytes(damaged)
        try:
            with zipfile.ZipFile(target) as zf:
                entries = {_entry_of(info) for info in zf.infolist()}
        except Exception:  # noqa: BLE001 - a damaged list
            entries = set()

        backup_zip.rebuild_zip(
            target, [], new_bytes=lambda _old: 0, before_swap=lambda _rebuilt: target, name_of=name_of, any_fault_is_damage=False
        )

        new = _readable(target)
        assert set(new.values()) <= set(members.values()), turn
        listed_names = {entry[0] for entry in entries}
        for name, content in new.items():
            original = next(sound_name for sound_name, data in members.items() if data == content)
            header, data, _size = spans[original]
            # Another name only from a damaged header, or from an entry's damaged name; never one an entry has for another,
            # unless the text is under a name of its own (B80: a name in doubt).
            assert (
                name == original
                or damaged[header:data] != sound[header:data]
                or name in listed_names - set(members)
                or name.endswith(own_name("", content))
            ), turn
        for name, (header, data, size) in spans.items():
            whole_data = damaged[data : data + size] == sound[data : data + size]
            if whole_data and (damaged[header:data] == sound[header:data] or _entry_of(listed[name]) in entries):
                assert members[name] in new.values(), (turn, name)


@pytest.mark.parametrize("half", ZIPS)
def test_no_random_damage_loses_a_whole_member_or_takes_wrong_bytes(persona: Path, half: str) -> None:
    _random_damage(persona, half, 120)


def test_a_failed_run_leaves_the_old_zip_and_nothing_unfinished(persona: Path) -> None:
    target = _zip(persona, "uploads.zip")
    add_to_zip(target, [("files/old", lambda: b"old")])
    before = target.read_bytes()

    def second() -> bytes:
        raise OSError("the disk failed")

    with pytest.raises(OSError, match="the disk failed"):
        add_to_zip(target, [("files/one", lambda: b"one"), ("files/two", second)])

    assert target.read_bytes() == before
    assert _left(target.parent) == ["uploads.zip"]


@pytest.mark.parametrize("half", ["uploads", "conversations"])
def test_a_stopped_run_publishes_what_it_has_and_the_next_run_adds_the_rest(persona: Path, half: str) -> None:
    if half == "uploads":
        names = [f"images/{save_image_bytes(persona, PNG + extra, 'image/png').sha}.png" for extra in (b"1", b"2")]
    else:
        _ended_conversation(persona)
        names = [BUFFER_NAME, SEGMENT_NAME]
    zip_path = _zip(persona, f"{half}.zip")
    begun: list[int] = []

    def stop() -> bool:
        if zip_path.with_name(f"{zip_path.name}.next").exists():
            begun.append(1)
        return bool(begun)  # from the second file on

    def loose() -> set[str]:
        return {name for name in names if _copy(persona, name).exists()}

    run_weekly_backups(persona, stop)

    first = set(_members(persona, zip_path.name))
    assert len(first) == 1 and first < set(names)
    assert not zip_path.with_name(f"{zip_path.name}.next").exists()
    if half == "conversations":
        assert loose() == set(names) - first  # a copy goes only when the published zip holds it

    run_weekly_backups(persona)

    assert set(_members(persona, zip_path.name)) == set(names)
    if half == "conversations":
        assert loose() == set()


def test_a_stopped_run_whose_check_fails_keeps_the_loose_copies(persona: Path) -> None:
    _ended_conversation(persona)
    target = _zip(persona, "conversations.zip")
    add_to_zip(target, [("active_conversations/other.jsonl", lambda: b"an earlier conversation\n")])
    before = target.read_bytes()
    staged = target.with_name("conversations.zip.next")

    run_weekly_backups(persona, _stop_from(3, lambda: _flip(staged, 10)))

    assert target.read_bytes() == before and not staged.exists()
    assert _copy(persona, SEGMENT_NAME).exists() and _copy(persona, BUFFER_NAME).exists()


def test_a_stop_that_adds_nothing_still_drops_a_copy_the_zip_holds(persona: Path) -> None:
    _ended_conversation(persona)
    run_daily_copies(persona)  # the segment's copy is up to date, so the sweep leaves it as it is
    held = _copy(persona, SEGMENT_NAME).read_bytes()
    add_to_zip(_zip(persona, "conversations.zip"), [(SEGMENT_NAME, lambda: held)])

    run_weekly_backups(persona, _stop_from(2))

    assert not _copy(persona, SEGMENT_NAME).exists() and _copy(persona, BUFFER_NAME).exists()


@pytest.mark.parametrize(
    ("fault", "stops"),
    [("old-bytes", True), ("old-bytes", False), ("list-missing", True), ("list-missing", False), ("list-size", True), ("new-member", True)],
)
def test_a_run_whose_check_fails_keeps_the_old_zip(persona: Path, monkeypatch, fault: str, stops: bool) -> None:
    target = _zip(persona, "uploads.zip")
    staged = target.with_name("uploads.zip.next")
    add_to_zip(target, [("files/old", lambda: b"old")])
    before = target.read_bytes()
    real_close, real_writestr = zipfile.ZipFile.close, zipfile.ZipFile.writestr

    def close(zf) -> None:
        if zf.mode == "a" and zf.fp is not None and str(zf.filename) == str(staged):
            if fault == "list-missing":
                del zf.filelist[0]
            else:
                zf.filelist[0].file_size += 1
        real_close(zf)

    def writestr(zf, name, data) -> None:
        real_writestr(zf, name, data)
        zf.fp.flush()
        _flip(staged, _data_offset(zf.getinfo(name)))

    if fault.startswith("list"):
        monkeypatch.setattr(zipfile.ZipFile, "close", close)
    if fault == "new-member":
        monkeypatch.setattr(zipfile.ZipFile, "writestr", writestr)
    # The third question comes after the first new member is written. Byte 10 is in the old member's local header, which
    # no member test reads.
    on_third = (lambda: _flip(staged, 10)) if fault == "old-bytes" else (lambda: None)
    stop = _stop_from(3, on_third)
    asked: list[int] = []

    def not_stopped() -> bool:
        asked.append(1)
        if len(asked) == 3:
            on_third()
        return False

    with pytest.raises(OSError):
        add_to_zip(target, [("files/one", lambda: b"one"), ("files/two", lambda: b"two")], should_stop=stop if stops else not_stopped)

    assert target.read_bytes() == before
    assert _left(target.parent) == ["uploads.zip"]


@pytest.mark.parametrize(
    ("damaged", "stop_from", "published"),
    [(0, None, False), (0, 3, True), (1, 4, True), (0, 4, False)],
    ids=["no-stop", "stop-before-the-old-members", "stop-between-two", "damage-before-the-stop"],
)
def test_the_old_members_are_tested_only_until_a_stop(persona: Path, damaged: int, stop_from, published: bool) -> None:
    target = _zip(persona, "uploads.zip")
    add_to_zip(target, [("files/a", lambda: b"a" * 400), ("files/b", lambda: b"b" * 400)])
    with zipfile.ZipFile(target) as zf:
        offset = _data_offset(zf.infolist()[damaged])
    _flip(target, offset)
    before = target.read_bytes()

    # Questions: before the new file, after the copy of the old zip, then before each old member.
    if published:
        assert add_to_zip(target, [("files/new", lambda: b"new")], should_stop=_stop_from(stop_from)) == {"files/new": True}
        with zipfile.ZipFile(target) as zf:
            assert zf.namelist() == ["files/a", "files/b", "files/new"]
    else:
        with pytest.raises(OSError):
            add_to_zip(target, [("files/new", lambda: b"new")], should_stop=_stop_from(stop_from))
        assert target.read_bytes() == before

    assert _left(target.parent) == ["uploads.zip"]


def test_a_stop_during_the_copy_of_the_old_zip_publishes_nothing(persona: Path) -> None:
    target = _zip(persona, "uploads.zip")
    old = os.urandom(4 * io.DEFAULT_BUFFER_SIZE)  # does not compress: the zip is several pieces long
    add_to_zip(target, [("files/old", lambda: old)])
    before = target.read_bytes()
    staged = target.with_name("uploads.zip.next")

    def stop() -> bool:
        return staged.exists() and staged.stat().st_size < len(before)  # only ever true while the copy is unfinished

    assert add_to_zip(target, [("files/new", lambda: b"new")], should_stop=stop) == {}

    assert target.read_bytes() == before
    assert _left(target.parent) == ["uploads.zip"]


def test_a_stop_during_the_refresh_leaves_the_conversations_not_reached_as_they_are(persona: Path) -> None:
    sids = ("sess_a", "sess_b")
    for sid in sids:
        _ended_conversation(persona, sid)
    later = _copy(persona, f"archived_conversations/{sids[1]}.000.jsonl")
    later_before = later.read_bytes()
    asked: list[int] = []

    def stop_once() -> bool:  # asked between the two conversations; it does not stay set
        asked.append(1)
        return len(asked) == 1

    run_weekly_backups(persona, stop_once)

    assert later.read_bytes() == later_before  # not refreshed, and not in the zip
    assert f"archived_conversations/{sids[1]}.000.jsonl" not in _members(persona, "conversations.zip")
    assert f"archived_conversations/{sids[0]}.000.jsonl" in _members(persona, "conversations.zip")


def test_a_conversation_whose_copy_cannot_be_written_keeps_its_loose_copies(persona: Path) -> None:
    _ended_conversation(persona)  # the segment is newer than its copy
    (persona / dev_constants.BACKUPS_DIRNAME / f"{SEGMENT_NAME}.next").mkdir()

    run_weekly_backups(persona)

    assert _copy(persona, SEGMENT_NAME).exists() and _copy(persona, BUFFER_NAME).exists()


def test_uploads_are_added_once_and_a_damaged_one_is_not(persona: Path) -> None:
    sha = save_image_bytes(persona, PNG, "image/png").sha
    bad = persona / "files" / hashlib.sha256(b"what was stored").hexdigest()
    bad.parent.mkdir()
    bad.write_bytes(b"not what was stored")

    run_weekly_backups(persona)
    first = _zip(persona, "uploads.zip").read_bytes()
    run_weekly_backups(persona)

    assert _members(persona, "uploads.zip") == {f"images/{sha}.png": PNG}
    assert _zip(persona, "uploads.zip").read_bytes() == first
    assert not bad.exists() and _actions(persona) == ["blob_moved_aside"]


def test_the_tool_can_read_an_upload_it_refused_once_it_is_put_back(persona: Path) -> None:
    data = b"a stored note\n"
    sha = hashlib.sha256(data).hexdigest()
    target = persona / "files" / sha
    target.parent.mkdir()
    target.write_bytes(data)
    run_weekly_backups(persona)
    target.write_bytes(b"damaged")
    _read_cache.reset()

    assert "error" in read_file(str(target), persona_dir=persona)
    assert "a stored note" in json.dumps(read_file(str(target), persona_dir=persona))


@pytest.mark.parametrize(
    ("member", "restored", "actions"),
    [
        (PNG, True, ["blob_moved_aside", "blob_put_back"]),
        (b"other bytes", False, ["blob_moved_aside"]),
        (None, False, ["blob_moved_aside"]),
        ("a-torn-zip", False, ["alarmed_unrecoverable", "blob_moved_aside"]),
    ],
    ids=["good-member", "wrong-member", "no-zip", "torn-zip"],
)
def test_a_damaged_upload_is_put_back_from_the_zip(persona: Path, member, restored: bool, actions: list[str]) -> None:
    sha = save_image_bytes(persona, PNG, "image/png").sha
    target = persona / "images" / f"{sha}.png"
    zip_path = _zip(persona, "uploads.zip")
    zip_path.parent.mkdir()
    if isinstance(member, bytes):
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_BZIP2) as zf:
            zf.writestr(f"images/{sha}.png", member)
    elif member is not None:
        zip_path.write_bytes(b"PK\x03\x04 torn")
    target.write_bytes(b"damaged")

    if restored:
        assert read_image_bytes(persona, sha, "image/png") == PNG
    else:
        with pytest.raises(FileNotFoundError):
            read_image_bytes(persona, sha, "image/png")

    assert target.exists() is restored
    assert _actions(persona) == actions
