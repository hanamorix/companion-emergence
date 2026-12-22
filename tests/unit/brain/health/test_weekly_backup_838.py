"""#838 step 29 (spec 7.8, 7.9, 9.2, A-47, A-48, build answer S17Q1): the weekly backup zips and the put-back of a damaged
upload from ``backups/uploads.zip``. Synthetic files in a synthetic persona folder only.
"""

from __future__ import annotations

import hashlib
import json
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


def _ended_conversation(persona: Path) -> None:
    """A conversation copied by the daily step, then closed: its last turns went to the archive just before the buffer went."""
    buffer = persona / BUFFER_NAME
    buffer.write_bytes(json.dumps(_turn("a")).encode() + b"\n")
    append_archive(persona, SID, [_turn("bb")])
    run_daily_copies(persona)
    append_archive(persona, SID, [_turn("a")])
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


@pytest.mark.parametrize("ends", ["a-failed-read", "a-stop"])
def test_an_uploads_run_that_ends_early_leaves_the_old_zip_and_nothing_unfinished(persona: Path, ends: str) -> None:
    target = _zip(persona, "uploads.zip")
    add_to_zip(target, [("files/old", lambda: b"old")])
    before = target.read_bytes()
    asked: list[str] = []

    def second() -> bytes:
        raise OSError("the disk failed")

    def stop() -> bool:
        asked.append("asked")
        return len(asked) > 1  # between the first file and the second

    sources = [("files/one", lambda: b"one"), ("files/two", second)]
    if ends == "a-stop":
        assert add_to_zip(target, sources, should_stop=stop) == {}
    else:
        with pytest.raises(OSError, match="the disk failed"):
            add_to_zip(target, sources)

    assert target.read_bytes() == before
    assert sorted(p.name for p in target.parent.iterdir()) == ["uploads.zip"]


def test_the_weekly_run_passes_the_stop_to_the_uploads(persona: Path) -> None:
    save_image_bytes(persona, PNG, "image/png")

    run_weekly_backups(persona, lambda: True)

    assert not _zip(persona, "uploads.zip").exists()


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
