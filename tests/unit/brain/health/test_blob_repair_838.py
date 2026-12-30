"""#838 step 17 (spec 9.2, 5.1, 6.1, A-29): a stored blob whose bytes no longer hash to its name is damaged.

``brain.health.blob_repair`` is the one check (``_judge``), the move aside into ``damaged_files/<stamp>/...`` and the report. These tests
use synthetic personas under ``tmp_path`` only. Where the root decision matters (a persona folder that does not hold the blob), the
home is set with ``KINDLED_HOME`` and ``tests.home_support.home_is_tmp_path`` is NOT used.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
from pathlib import Path

import pytest

from brain import dev_constants, file_store, images
from brain.health import blob_repair
from brain.health.blob_repair import BlobCheck, BlobDamagedError, BlobState, CheckedReader
from brain.utils import damaged_files, log_throttle
from brain.utils.file_lock import file_lock
from brain.utils.file_ops import stat_path

PNG = b"\x89PNG\r\n\x1a\n" + bytes(range(256)) * 8
LOG_NAME = dev_constants.HEARTBEAT_LOG_NAME


@pytest.fixture(autouse=True)
def _fresh_throttle(monkeypatch):
    monkeypatch.setattr(log_throttle, "_last", {})


@pytest.fixture
def home(tmp_path, monkeypatch) -> Path:
    folder = tmp_path / "home"
    (folder / "personas" / "Nell").mkdir(parents=True)
    monkeypatch.setenv("KINDLED_HOME", str(folder))
    return folder


@pytest.fixture
def persona(home) -> Path:
    return home / "personas" / "Nell"


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _store_image(persona: Path, data: bytes = PNG) -> Path:
    rec = images.save_image_bytes(persona, data, "image/png")
    return persona / "images" / f"{rec.sha}.png"


def _store_file(persona: Path, data: bytes) -> Path:
    return file_store.file_path(persona, file_store.save_file_bytes(persona, data).sha)


def _flip(data: bytes, at: int = 100) -> bytes:
    return data[:at] + bytes([data[at] ^ 0x01]) + data[at + 1 :]


def _rows(persona: Path) -> list[dict]:
    log = persona / LOG_NAME
    return [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()] if log.exists() else []


def _kept(persona: Path) -> dict[str, bytes]:
    root = persona / dev_constants.DAMAGED_FILES_DIRNAME
    return {p.relative_to(root).as_posix().split("/", 1)[1]: p.read_bytes() for p in root.rglob("*") if p.is_file()} if root.exists() else {}


def _stamp_folders(persona: Path) -> list[Path]:
    root = persona / dev_constants.DAMAGED_FILES_DIRNAME
    return sorted(root.iterdir()) if root.exists() else []


# ---- C1: the check ---------------------------------------------------------------------------------------------------------


def test_c1_a_file_whose_bytes_hash_to_its_name_is_ok_and_carries_the_stat_key(persona):
    blob = _store_image(persona)
    checked = blob_repair.check_blob(blob)
    assert checked.state is BlobState.OK and checked.error is None
    st = blob.stat()
    assert checked.key == (st.st_ino, st.st_mtime_ns, st.st_size)
    data, via_bytes = blob_repair.read_blob_bytes(blob)
    assert data == PNG and via_bytes == checked


@pytest.mark.parametrize(
    "damage",
    [lambda d: _flip(d), lambda d: b"", lambda d: d + b"\x00"],
    ids=["flipped-byte", "emptied", "appended-byte"],
)
def test_c1_damaged_bytes_are_a_mismatch_by_both_reads(persona, damage):
    blob = _store_image(persona)
    blob.write_bytes(damage(PNG))
    assert blob_repair.check_blob(blob).state is BlobState.MISMATCH
    data, checked = blob_repair.read_blob_bytes(blob)
    assert data == damage(PNG) and checked.state is BlobState.MISMATCH and checked.key is not None


def test_c1_a_missing_file_is_missing_and_read_blob_bytes_raises(persona):
    blob = persona / "images" / f"{_sha(PNG)}.png"
    assert blob_repair.check_blob(blob) == BlobCheck(BlobState.MISSING, None, None)
    with pytest.raises(FileNotFoundError):
        blob_repair.read_blob_bytes(blob)


def test_c1_a_name_that_is_not_a_blob_name_is_a_value_error(persona):
    (persona / "files").mkdir()
    other = persona / "files" / "notes.txt"
    other.write_bytes(b"x")
    with pytest.raises(ValueError):
        blob_repair.check_blob(other)
    assert blob_repair.name_sha(other) is None
    assert blob_repair.name_sha(Path(f"{_sha(b'a')}.png")) == _sha(b"a")
    assert blob_repair.name_sha(Path(_sha(b"a"))) == _sha(b"a")
    assert blob_repair.name_sha(Path(f"{_sha(b'a')}.tar.gz")) is None


def test_c1_an_open_that_raises_is_unreadable_and_carries_the_error(persona, monkeypatch):
    blob = _store_image(persona)

    def deny(path):
        raise PermissionError(13, "denied")

    monkeypatch.setattr(blob_repair, "open_read", deny)  # patched on the module's own binding
    checked = blob_repair.check_blob(blob)
    assert checked.state is BlobState.UNREADABLE and isinstance(checked.error, PermissionError) and checked.key is None


class _Flaky:
    """A handle over a real file that reads the first chunk and then raises, standing in for a disk error in the middle of the digest."""

    def __init__(self, real, fail_after: int = 1):
        self._real, self._left = real, fail_after

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self._real.close()

    def readable(self):
        return True

    def fileno(self):
        return self._real.fileno()

    def readinto(self, buffer):
        if self._left <= 0:
            raise OSError(5, "Input/output error")
        self._left -= 1
        return self._real.readinto(buffer)

    def read(self, *args):
        raise AssertionError("the digest must stream with readinto, never read the whole file with read()")


def test_c1_a_read_error_in_the_middle_of_the_digest_is_unreadable_not_a_raise(persona, monkeypatch):
    blob = _store_file(persona, os.urandom(3 * 1024 * 1024))
    monkeypatch.setattr(blob_repair, "open_read", lambda path: _Flaky(open(path, "rb")))
    checked = blob_repair.check_blob(blob)
    assert checked.state is BlobState.UNREADABLE and isinstance(checked.error, OSError)


def test_c1_a_good_file_is_hashed_by_streaming_never_by_one_read(persona, monkeypatch):
    blob = _store_file(persona, os.urandom(3 * 1024 * 1024))
    monkeypatch.setattr(blob_repair, "open_read", lambda path: _Flaky(open(path, "rb"), fail_after=10**9))
    assert blob_repair.check_blob(blob).state is BlobState.OK  # read() raises AssertionError if it is ever used


def test_c1_every_comparison_goes_through_the_one_judge(persona, monkeypatch):
    blob = _store_image(persona)
    seen: list[str] = []
    real = blob_repair._judge

    def spy(path, digest, key):
        seen.append(path.name)
        return real(path, digest, key)

    monkeypatch.setattr(blob_repair, "_judge", spy)
    blob_repair.check_blob(blob)
    blob_repair.read_blob_bytes(blob)
    with CheckedReader(open(blob, "rb"), blob, _sha(PNG)) as reader:
        while reader.read(64):
            pass
    assert seen == [blob.name] * 3


# ---- CheckedReader ----------------------------------------------------------------------------------------------------------


def _reader(path: Path) -> CheckedReader:
    return CheckedReader(open(path, "rb"), path, blob_repair.name_sha(path))


def test_the_reader_passes_a_good_blob_through_and_judges_it_at_the_end(persona):
    blob = _store_file(persona, b"line one\nline two\n")
    with _reader(blob) as reader:
        assert reader.checked() is None
        assert reader.read(4) == b"line"
        assert reader.read(0) == b""  # not the end of the stream
        assert reader.checked() is None
        assert reader.read(1024) == b" one\nline two\n"
        assert reader.read(1024) == b"" and reader.checked().state is BlobState.OK


def test_the_reader_raises_at_the_end_of_a_damaged_blob_carrying_the_verdict(persona):
    blob = _store_file(persona, b"line one\nline two\n")
    blob.write_bytes(b"line one\nline TWO\n")
    with _reader(blob) as reader:
        assert reader.read(5) == b"line "
        assert reader.read(1024) == b"one\nline TWO\n"
        with pytest.raises(BlobDamagedError) as bad:
            reader.read(1024)
    assert bad.value.checked.state is BlobState.MISMATCH and bad.value.checked.key is not None


def test_a_read_after_the_verdict_of_a_damaged_blob_raises_again(persona):
    blob = _store_file(persona, b"abcdef")
    blob.write_bytes(b"abcdeX")
    with _reader(blob) as reader:
        assert reader.read(100) == b"abcdeX"
        for _ in range(2):
            with pytest.raises(BlobDamagedError):
                reader.read(100)


def test_a_read_of_the_rest_decides_too(persona):
    blob = _store_file(persona, b"abcdef")
    blob.write_bytes(b"abcdeX")
    with _reader(blob) as reader, pytest.raises(BlobDamagedError):
        reader.read()


def test_finish_reads_the_rest_and_decides_once_and_repeats_the_verdict(persona, monkeypatch):
    blob = _store_file(persona, os.urandom(300_000))
    blob.write_bytes(_flip(blob.read_bytes(), 200_000))
    calls: list[int] = []
    real = blob_repair._judge
    monkeypatch.setattr(blob_repair, "_judge", lambda *a: (calls.append(1), real(*a))[1])
    with _reader(blob) as reader:
        reader.read(10)
        for _ in range(2):
            with pytest.raises(BlobDamagedError):
                reader.finish()
    assert calls == [1]  # compared once; the second finish repeated the verdict


def test_finish_of_a_good_blob_is_quiet_and_leaving_the_with_never_judges(persona, monkeypatch):
    blob = _store_file(persona, b"abcdef")
    blob.write_bytes(b"abcdeX")
    with _reader(blob) as reader:
        reader.read(2)  # the caller stops early: leaving the with must not judge
    assert reader.checked() is None
    good = _store_file(persona, b"good bytes")
    with _reader(good) as reader:
        reader.finish()
        reader.finish()
    assert reader.checked().state is BlobState.OK


def test_a_reader_built_without_an_expected_sha_is_a_plain_pass_through(tmp_path):
    p = tmp_path / "plain.txt"
    p.write_bytes(b"anything")
    with CheckedReader(open(p, "rb"), p, None) as reader:
        assert reader.read(3) == b"any" and reader.read() == b"thing" and reader.read() == b""
        reader.finish()
    assert reader.checked() is None


# ---- C2: read_image_bytes ---------------------------------------------------------------------------------------------------


def test_c2_a_good_image_is_returned_with_no_row_and_no_stamp_folder(persona):
    blob = _store_image(persona)
    assert images.read_image_bytes(persona, _sha(PNG), "image/png") == PNG
    assert _rows(persona) == [] and _stamp_folders(persona) == [] and blob.read_bytes() == PNG


def test_c2_a_damaged_image_is_moved_aside_reported_once_and_read_as_missing(persona):
    blob = _store_image(persona)
    damaged = _flip(PNG)
    blob.write_bytes(damaged)
    with pytest.raises(FileNotFoundError):
        images.read_image_bytes(persona, _sha(PNG), "image/png")
    assert not blob.exists()
    folders = _stamp_folders(persona)
    assert len(folders) == 1
    assert _kept(persona) == {f"images/{blob.name}": damaged}
    rows = _rows(persona)
    assert len(rows) == 1
    a = rows[0]["anomalies"][0]
    assert (a["kind"], a["action"], a["file"]) == ("blob_mismatch", "blob_moved_aside", blob.name)
    assert a["quarantine_path"] == f"damaged_files/{folders[0].name}/images/{blob.name}"
    # a second read finds a missing file: it does not hash anything, keep anything or write a row
    with pytest.raises(FileNotFoundError):
        images.read_image_bytes(persona, _sha(PNG), "image/png")
    assert len(_stamp_folders(persona)) == 1 and len(_rows(persona)) == 1


def test_c2_a_missing_image_raises_and_writes_nothing(persona):
    with pytest.raises(FileNotFoundError):
        images.read_image_bytes(persona, _sha(PNG), "image/png")
    assert _rows(persona) == [] and not (persona / dev_constants.DAMAGED_FILES_DIRNAME).exists()


def test_c2_an_unreadable_image_raises_as_before_with_one_throttled_io_fault_row(persona, monkeypatch):
    _store_image(persona)

    def deny(path):
        raise PermissionError(13, "denied")

    monkeypatch.setattr(blob_repair, "read_bytes_stat", deny)  # the module's own binding
    for _ in range(2):
        with pytest.raises(PermissionError):
            images.read_image_bytes(persona, _sha(PNG), "image/png")
    rows = _rows(persona)
    assert len(rows) == 1
    a = rows[0]["anomalies"][0]
    assert (a["kind"], a["action"], a["quarantine_path"]) == ("io_fault", "alarmed_unrecoverable", None)


# ---- C3: save_blob_once through both savers ---------------------------------------------------------------------------------


@pytest.mark.parametrize("which", ["image", "file"])
def test_c3_an_existing_matching_blob_is_left_alone(persona, which, monkeypatch):
    blob = _store_image(persona) if which == "image" else _store_file(persona, b"file bytes")
    before = (blob.stat().st_ino, blob.stat().st_mtime_ns)
    monkeypatch.setattr(blob_repair, "move_aside", lambda *a: pytest.fail("a good blob must not be moved"))
    if which == "image":
        images.save_image_bytes(persona, PNG, "image/png")
    else:
        file_store.save_file_bytes(persona, b"file bytes")
    assert (blob.stat().st_ino, blob.stat().st_mtime_ns) == before
    assert _rows(persona) == [] and _stamp_folders(persona) == []


@pytest.mark.parametrize("which", ["image", "file"])
def test_c3_an_existing_damaged_blob_is_moved_aside_and_the_new_bytes_are_written(persona, which):
    data = PNG if which == "image" else b"file bytes"
    blob = _store_image(persona) if which == "image" else _store_file(persona, data)
    damaged = _flip(data, 3)
    blob.write_bytes(damaged)
    if which == "image":
        images.save_image_bytes(persona, data, "image/png")
    else:
        file_store.save_file_bytes(persona, data)
    assert blob.read_bytes() == data and _sha(blob.read_bytes()) == blob_repair.name_sha(blob)
    folder = blob.parent.name
    assert _kept(persona) == {f"{folder}/{blob.name}": damaged}
    rows = _rows(persona)
    assert len(rows) == 1 and rows[0]["anomalies"][0]["action"] == "blob_moved_aside"


@pytest.mark.parametrize("which", ["image", "file"])
def test_c3_an_existing_blob_that_cannot_be_read_is_not_replaced_and_nothing_raises(persona, which, monkeypatch):
    data = PNG if which == "image" else b"file bytes"
    blob = _store_image(persona) if which == "image" else _store_file(persona, data)
    blob.write_bytes(_flip(data, 3))  # damaged AND unreadable: the unreadable bytes must not be replaced
    damaged = blob.read_bytes()

    def deny(path):
        raise PermissionError(13, "denied")

    monkeypatch.setattr(blob_repair, "open_read", deny)
    for _ in range(2):
        if which == "image":
            images.save_image_bytes(persona, data, "image/png")
        else:
            file_store.save_file_bytes(persona, data)
    assert blob.read_bytes() == damaged and _stamp_folders(persona) == []
    rows = _rows(persona)
    assert len(rows) == 1 and rows[0]["anomalies"][0]["kind"] == "io_fault"  # throttled: two saves, one row


def test_c3_a_target_that_vanished_between_the_exists_test_and_the_check_is_written(persona, monkeypatch):
    """save_blob_once tests exists() and then asks the check: a blob deleted in between is MISSING, and the new bytes must be written."""
    target = persona / "images" / f"{_sha(PNG)}.png"
    target.parent.mkdir()
    assert blob_repair.existing_blob_ok(persona, target) is False
    real = blob_repair.existing_blob_ok

    def delete_then_ask(persona_dir, t):
        t.unlink()  # another process removed it right after the exists() test
        return real(persona_dir, t)

    target.write_bytes(_flip(PNG))
    monkeypatch.setattr(blob_repair, "existing_blob_ok", delete_then_ask)
    blob_repair.save_blob_checked(persona, target, PNG)
    assert target.read_bytes() == PNG and _rows(persona) == []


# ---- C5: the root decision, a failing move, name clashes -------------------------------------------------------------------


def test_c5_the_root_decision_runs_before_any_path_is_asked_for(persona, monkeypatch):
    blob = _store_image(persona)
    blob.write_bytes(_flip(PNG))
    order: list[str] = []
    real_decide, real_path, real_move = blob_repair.keep_aside_decision, damaged_files.kept_aside_path, blob_repair.move_aside
    monkeypatch.setattr(blob_repair, "keep_aside_decision", lambda *a: (order.append("decision"), real_decide(*a))[1])
    monkeypatch.setattr(damaged_files, "kept_aside_path", lambda *a, **k: (order.append("path"), real_path(*a, **k))[1])
    monkeypatch.setattr(blob_repair, "move_aside", lambda *a: (order.append("move"), real_move(*a))[1])
    with pytest.raises(FileNotFoundError):
        images.read_image_bytes(persona, _sha(PNG), "image/png")
    assert order == ["decision", "move", "path"]


@pytest.mark.parametrize("where", ["under_home", "outside_home"])
def test_c5_a_persona_folder_that_does_not_hold_the_blob_moves_nothing(persona, home, tmp_path, where, caplog, monkeypatch):
    blob = _store_image(persona)
    blob.write_bytes(_flip(PNG))
    mtime = blob.stat().st_mtime_ns
    stranger = (home / "personas" / "Other") if where == "under_home" else (tmp_path / "elsewhere")
    stranger.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(damaged_files, "kept_aside_path", lambda *a, **k: pytest.fail("no path may be asked for"))
    checked = blob_repair.check_blob(blob)
    with caplog.at_level("WARNING"):
        assert blob_repair.move_damaged_blob_aside(stranger, blob, checked) is False
        assert blob_repair.existing_blob_ok(stranger, blob) is True  # save_blob_once then returns without writing
    assert blob.read_bytes() == _flip(PNG) and blob.stat().st_mtime_ns == mtime
    assert _rows(persona) == [] and _rows(stranger) == []
    assert any("left where it is" in r.getMessage() for r in caplog.records)
    assert not (stranger / (dev_constants.DAMAGED_BLOB_MOVE_LOCK_NAME + ".lock")).exists()  # the root decision runs before the lock


def test_c5_a_move_that_fails_leaves_the_file_reports_an_io_fault_and_raises_nothing(persona, monkeypatch):
    blob = _store_image(persona)
    damaged = _flip(PNG)
    blob.write_bytes(damaged)

    def too_long(src, dst):
        raise OSError(36, "File name too long")

    monkeypatch.setattr(damaged_files, "replace_file", too_long)
    images.save_image_bytes(persona, PNG, "image/png")  # the existing damaged blob could not be moved: nothing is written over it
    assert blob.read_bytes() == damaged
    with pytest.raises(FileNotFoundError):
        images.read_image_bytes(persona, _sha(PNG), "image/png")
    rows = _rows(persona)
    assert len(rows) == 1 and rows[0]["anomalies"][0]["kind"] == "io_fault"  # throttled: the save and the read are one file


# ---- C5b: two readers, a reader against a writer ----------------------------------------------------------------------------


def test_c5b_the_second_reader_of_one_damaged_blob_finds_it_gone_and_writes_nothing(persona):
    blob = _store_image(persona)
    blob.write_bytes(_flip(PNG))
    _, first = blob_repair.read_blob_bytes(blob)
    _, second = blob_repair.read_blob_bytes(blob)  # both judged it damaged before either moved it
    assert blob_repair.move_damaged_blob_aside(persona, blob, first) is True
    assert blob_repair.move_damaged_blob_aside(persona, blob, second) is True  # already gone: no row, no second folder
    assert len(_rows(persona)) == 1 and len(_stamp_folders(persona)) == 1 and not blob.exists()


def test_c5b_a_good_copy_stored_since_the_check_is_not_moved(persona):
    blob = _store_image(persona)
    blob.write_bytes(_flip(PNG))
    _, checked = blob_repair.read_blob_bytes(blob)
    fresh = blob.with_name("incoming")
    fresh.write_bytes(PNG)
    os.replace(fresh, blob)  # a writer stored the content between the reader's check and its move
    assert blob_repair.move_damaged_blob_aside(persona, blob, checked) is True
    assert blob.read_bytes() == PNG and _rows(persona) == [] and _stamp_folders(persona) == []


def _replace_with(blob, data):
    """Replace ``blob`` by a NEW file holding ``data`` (a writer's temp file renamed over it), so the file's identity changes on every
    OS. Rewriting in place is not enough: the stat key is (inode, mtime_ns, size), and on Windows a same-size rewrite inside one
    clock tick leaves all three unchanged (CI windows-latest at 3bc93e41), so the re-check this test needs would not run."""
    fresh = blob.with_name("incoming")
    fresh.write_bytes(data)
    os.replace(fresh, blob)


def test_c5b_a_file_replaced_since_the_check_that_cannot_be_read_now_is_an_io_fault_and_is_not_moved(persona, monkeypatch):
    blob = _store_image(persona)
    blob.write_bytes(_flip(PNG))
    _, checked = blob_repair.read_blob_bytes(blob)
    _replace_with(blob, _flip(PNG, 7))  # replaced since the check: the key differs, so it is checked again
    assert stat_path(blob).key != checked.key  # the apparatus: the premise of the test holds on this OS

    def deny(path):
        raise PermissionError(13, "denied")

    monkeypatch.setattr(blob_repair, "open_read", deny)
    assert blob_repair.move_damaged_blob_aside(persona, blob, checked) is False
    assert blob.read_bytes() == _flip(PNG, 7) and _stamp_folders(persona) == []
    rows = _rows(persona)
    assert len(rows) == 1 and rows[0]["anomalies"][0]["kind"] == "io_fault"


def test_c5b_a_second_damaged_state_is_moved_with_its_own_key(persona):
    blob = _store_image(persona)
    blob.write_bytes(_flip(PNG))
    _, checked = blob_repair.read_blob_bytes(blob)
    _replace_with(blob, _flip(PNG, 7))  # damaged again, differently: still damaged, so it is moved
    assert blob_repair.move_damaged_blob_aside(persona, blob, checked) is True
    assert not blob.exists() and list(_kept(persona).values()) == [_flip(PNG, 7)]


def test_c5b_a_file_another_reader_moves_between_the_stat_and_the_rename_is_not_a_fault(persona, monkeypatch):
    blob = _store_image(persona)
    blob.write_bytes(_flip(PNG))
    _, checked = blob_repair.read_blob_bytes(blob)

    def gone(src, dst):
        raise FileNotFoundError(2, "moved by the other reader")

    monkeypatch.setattr(damaged_files, "replace_file", gone)
    assert blob_repair.move_damaged_blob_aside(persona, blob, checked) is True
    assert _rows(persona) == []  # no row of either kind: the other reader writes the repair row


def test_c5b_concurrent_readers_of_one_damaged_image_move_it_once(persona):
    blob = _store_image(persona)
    blob.write_bytes(_flip(PNG))
    barrier = threading.Barrier(6)
    errors: list[BaseException] = []

    def read():
        try:
            barrier.wait()
            with pytest.raises(FileNotFoundError):
                images.read_image_bytes(persona, _sha(PNG), "image/png")
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=read) for _ in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []
    assert len(_kept(persona)) == 1 and len(_rows(persona)) == 1 and not blob.exists()


def test_c5b_the_mover_holds_the_persona_lock_at_its_stat_and_at_its_rename(persona, monkeypatch):
    """Two renames of one path that overlap can both succeed on Windows (CI run 49887770788: two rows for one move), so the
    stat and the rename of a damaged blob run under one lock per persona folder. A competing mover is injected at each of the two
    points: a non-blocking attempt at the same lock, which a mover that held it would refuse. No thread and no sleep."""
    blob = _store_image(persona)
    blob.write_bytes(_flip(PNG))
    _, checked = blob_repair.read_blob_bytes(blob)
    lock_path = persona / dev_constants.DAMAGED_BLOB_MOVE_LOCK_NAME
    at_stat: list[bool] = []
    at_rename: list[bool] = []
    taken: list[tuple] = []

    def probe(into: list[bool]) -> None:
        with file_lock(lock_path, blocking=False) as got:
            into.append(got)

    real_stat, real_replace, real_lock = blob_repair.stat_path, damaged_files.replace_file, blob_repair.file_lock

    def stat(path):
        probe(at_stat)
        return real_stat(path)

    def replace(src, dst):
        probe(at_rename)
        real_replace(src, dst)

    def lock(path, **kwargs):
        taken.append((path, kwargs))
        return real_lock(path, **kwargs)

    monkeypatch.setattr(blob_repair, "stat_path", stat)
    monkeypatch.setattr(damaged_files, "replace_file", replace)
    monkeypatch.setattr(blob_repair, "file_lock", lock)
    assert blob_repair.move_damaged_blob_aside(persona, blob, checked) is True
    assert at_stat == [False] and at_rename == [False]  # held at both points
    assert taken == [(lock_path, {})]  # one lock, the persona folder's, taken blocking (no blocking=False)
    assert len(_kept(persona)) == 1 and len(_rows(persona)) == 1 and not blob.exists()
    with file_lock(lock_path, blocking=False) as free:
        assert free is True  # released afterwards


def test_c5b_the_mover_holds_the_persona_lock_at_its_re_check_of_a_replaced_file(persona, monkeypatch):
    blob = _store_image(persona)
    blob.write_bytes(_flip(PNG))
    _, checked = blob_repair.read_blob_bytes(blob)
    _replace_with(blob, _flip(PNG, 7))  # replaced since the check: the key differs, so the mover reads it again before it moves it
    assert stat_path(blob).key != checked.key  # the apparatus: the re-check runs on this OS
    lock_path = persona / dev_constants.DAMAGED_BLOB_MOVE_LOCK_NAME
    at_recheck: list[bool] = []
    real_check = blob_repair.check_blob

    def check(path):
        with file_lock(lock_path, blocking=False) as got:
            at_recheck.append(got)
        return real_check(path)

    monkeypatch.setattr(blob_repair, "check_blob", check)
    assert blob_repair.move_damaged_blob_aside(persona, blob, checked) is True
    assert at_recheck == [False]  # a competing mover is refused while the re-read runs
    assert list(_kept(persona).values()) == [_flip(PNG, 7)] and len(_rows(persona)) == 1


def test_c5b_a_lock_that_cannot_be_opened_is_an_io_fault_and_the_blob_stays(persona):
    blob = _store_image(persona)
    damaged = _flip(PNG)
    blob.write_bytes(damaged)
    _, checked = blob_repair.read_blob_bytes(blob)
    (persona / (dev_constants.DAMAGED_BLOB_MOVE_LOCK_NAME + ".lock")).mkdir()  # the sidecar's path is a folder: it cannot be opened
    assert blob_repair.move_damaged_blob_aside(persona, blob, checked) is False
    assert blob.read_bytes() == damaged and _stamp_folders(persona) == []
    rows = _rows(persona)
    assert len(rows) == 1 and rows[0]["anomalies"][0]["kind"] == "io_fault"


# ---- the mover, and the layout the tests rely on ---------------------------------------------------------------------------


def test_the_move_keeps_the_exact_bytes_and_the_layout_of_the_persona_folder(persona):
    blob = _store_file(persona, b"upload")
    blob.write_bytes(b"upload!")
    _, checked = blob_repair.read_blob_bytes(blob)
    assert blob_repair.move_damaged_blob_aside(persona, blob, checked) is True
    assert _kept(persona) == {f"files/{blob.name}": b"upload!"}
    a = _rows(persona)[0]["anomalies"][0]
    assert a["quarantine_path"].startswith("damaged_files/") and a["quarantine_path"].endswith(f"/files/{blob.name}")
    assert (persona / a["quarantine_path"]).read_bytes() == b"upload!"
