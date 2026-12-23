"""#838 step 29 (spec 7.8, 7.9, 9.2, A-47, A-48, build answer S17Q1): the weekly backup zips and the put-back of a damaged
upload from ``backups/uploads.zip``. Synthetic files in a synthetic persona folder only.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import zipfile
from pathlib import Path

import pytest

from brain import dev_constants
from brain.health.backup_zip import add_to_zip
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


@pytest.mark.parametrize("state", ["a-different-member", "a-truncated-zip"])
def test_a_zip_that_cannot_take_a_copy_is_left_and_the_copy_stays(persona: Path, state: str) -> None:
    _ended_conversation(persona)
    target = _zip(persona, "conversations.zip")
    with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_BZIP2) as zf:
        zf.writestr("active_conversations/other.jsonl", b"an earlier conversation\n")
        if state == "a-different-member":
            zf.writestr(SEGMENT_NAME, b"something else\n")
    if state == "a-truncated-zip":
        target.write_bytes(target.read_bytes()[:-30])
    before = target.read_bytes()

    run_weekly_backups(persona)

    assert _copy(persona, SEGMENT_NAME).exists()
    assert "alarmed_unrecoverable" in _actions(persona)
    if state == "a-truncated-zip":
        assert target.read_bytes() == before and _copy(persona, BUFFER_NAME).exists()
    else:
        assert _members(persona, "conversations.zip")[SEGMENT_NAME] == b"something else\n"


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


def _flip(path: Path, offset: int) -> None:
    with open(path, "rb+") as fh:
        fh.seek(offset)
        byte = fh.read(1)[0]
        fh.seek(offset)
        fh.write(bytes([byte ^ 0xFF]))


def _data_offset(info: zipfile.ZipInfo) -> int:
    return info.header_offset + 30 + len(info.filename) + 10  # the local header, the name, then into the packed bytes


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
