"""#176: age-based reaping of stale lock archives + corruption quarantines."""

from __future__ import annotations

import contextlib
import errno
import logging
import os
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from brain import dev_constants
from brain.health import sidecar_sweep
from brain.health.sidecar_sweep import sweep_stale_sidecars
from brain.utils.damaged_files import until_words
from brain.utils.time import _filename_safe_timestamp, parse_filename_safe_timestamp, to_local

_NOW = datetime(2026, 9, 4, 12, 0, tzinfo=UTC)


def _touch(path: Path, *, age_days: float) -> Path:
    path.write_bytes(b"")
    ts = (_NOW - timedelta(days=age_days)).timestamp()
    os.utime(path, (ts, ts))
    return path


def test_reaps_old_stale_locks_and_corrupt_quarantines(tmp_path: Path) -> None:
    old_stale = _touch(tmp_path / "bridge.json.lock.stale-20260801T000000Z", age_days=30)
    old_corrupt = _touch(tmp_path / "emotion_vocabulary.json.corrupt-20260801T000000Z", age_days=30)
    old_bak_corrupt = _touch(tmp_path / "soul.json.bak1.corrupt-20260801T000000Z", age_days=30)

    removed = sweep_stale_sidecars(tmp_path, now=_NOW)

    assert set(removed) == {old_stale, old_corrupt, old_bak_corrupt}
    assert not old_stale.exists() and not old_corrupt.exists() and not old_bak_corrupt.exists()


def test_keeps_young_sidecars_and_live_locks(tmp_path: Path) -> None:
    young_stale = _touch(tmp_path / "bridge.json.lock.stale-20260903T000000Z", age_days=2)
    young_corrupt = _touch(tmp_path / "state.json.corrupt-20260903T000000Z", age_days=2)
    live_lock = _touch(tmp_path / "pending_candidates.jsonl.lock", age_days=400)
    data = _touch(tmp_path / "memories.db", age_days=400)

    removed = sweep_stale_sidecars(tmp_path, now=_NOW)

    assert removed == []
    for p in (young_stale, young_corrupt, live_lock, data):
        assert p.exists()


def test_missing_dir_is_a_noop(tmp_path: Path) -> None:
    assert sweep_stale_sidecars(tmp_path / "nope", now=_NOW) == []


# ---- #838 step 3 (spec 5.3): the stamp folders of damaged_files/, dated by their NAME ------------------------------------


def _stamp(age: timedelta) -> str:
    return _filename_safe_timestamp(_NOW - age)


def _folder(persona: Path, name: str, *, files: tuple[str, ...] = ("memories.db",), mtime_age_days: float | None = None) -> Path:
    folder = persona / "damaged_files" / name
    folder.mkdir(parents=True)
    for rel in files:
        target = folder / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"damaged")
        if mtime_age_days is not None:
            ts = (_NOW - timedelta(days=mtime_age_days)).timestamp()
            os.utime(target, (ts, ts))
    with contextlib.suppress(ValueError):  # the folder's own date, as that of one made when its name says
        ts = parse_filename_safe_timestamp(name).timestamp()
        os.utime(folder, (ts, ts))
    return folder


_NOON = "2026-01-01T12-00-00.000000Z"


_UNTIL = f" until {to_local(datetime(2026, 1, 15, 12, tzinfo=UTC)).date().isoformat()}"  # the local day


@pytest.mark.parametrize(
    ("kept", "words"),
    [
        (f"damaged_files/{_NOON}", _UNTIL),
        (Path("/k/bob/damaged_files") / _NOON / "data" / "works.db", _UNTIL),
        (f"damaged_files/pending_writes.jsonl.{_NOON}", ""),
        ("works.db", ""),
    ],
    ids=["the-folder", "a-file-in-it", "a-queue-file", "not-kept-aside"],
)
def test_what_is_kept_aside_is_named_with_the_day_it_goes(kept, words) -> None:
    assert until_words(kept) == words


def test_the_window_says_the_days_the_sweep_keeps_a_file() -> None:
    source = Path(__file__).parents[4] / "app" / "src" / "lib" / "damageNote.ts"
    assert f"const KEPT_DAYS = {dev_constants.DAMAGED_FILES_MAX_AGE_DAYS};" in source.read_text(encoding="utf-8")


def test_stamp_folders_are_deleted_only_when_more_than_14_days_old(tmp_path: Path) -> None:
    young = _folder(tmp_path, _stamp(timedelta(days=13)))
    edge = _folder(tmp_path, _stamp(timedelta(days=14)))  # exactly 14 days: not "more than"
    just_over = _folder(tmp_path, _stamp(timedelta(days=14, seconds=1)), files=("a/b/c.json", "x.db"))
    old = _folder(tmp_path, _stamp(timedelta(days=15)))
    removed = sweep_stale_sidecars(tmp_path, now=_NOW)
    assert set(removed) == {just_over, old}
    assert young.is_dir() and edge.is_dir() and not just_over.exists() and not old.exists()  # deleted whole, nested files too


def test_the_date_is_the_folders_and_never_any_files_modified_time(tmp_path: Path) -> None:
    fresh_files_in_an_old_folder = _folder(tmp_path, _stamp(timedelta(days=15)), mtime_age_days=0)
    old_files_in_a_new_folder = _folder(tmp_path, _stamp(timedelta(days=1)), mtime_age_days=400)  # a hard link keeps the old time
    moved_by_a_repair = _folder(tmp_path, _stamp(timedelta(days=20)))  # its own date is the later one (B66)
    two_days_ago = (_NOW - timedelta(days=2)).timestamp()
    os.utime(moved_by_a_repair, (two_days_ago, two_days_ago))
    removed = sweep_stale_sidecars(tmp_path, now=_NOW)
    assert removed == [fresh_files_in_an_old_folder]
    assert old_files_in_a_new_folder.is_dir() and (old_files_in_a_new_folder / "memories.db").exists()
    assert moved_by_a_repair.is_dir()


def test_an_empty_stamp_folder_from_a_crash_is_reaped_by_its_date(tmp_path: Path) -> None:
    partial = _folder(tmp_path, _stamp(timedelta(days=20)), files=())
    assert sweep_stale_sidecars(tmp_path, now=_NOW) == [partial] and not partial.exists()


def _assert_left_alone_and_logged(tmp_path: Path, caplog, names: list[str]) -> None:
    folders = [_folder(tmp_path, n) for n in names]
    with caplog.at_level(logging.DEBUG, logger="brain.health.sidecar_sweep"):
        removed = sweep_stale_sidecars(tmp_path, now=_NOW)
    assert removed == [] and all(f.is_dir() for f in folders)
    for n in names:
        assert any(n in rec.getMessage() and "not a stamp" in rec.getMessage() for rec in caplog.records), n


@pytest.mark.parametrize(
    "names",
    [
        # Names every OS can create: Windows refuses a colon and drops a trailing space (the two rows below keep those forms on POSIX).
        pytest.param(
            lambda: [
                "junk_a838", "unfixed", "2026-04-25T18-30", _stamp(timedelta(days=30)) + "-1", _stamp(timedelta(days=30)) + "_x",
                "9999-12-31T00-00-00Z",  # no date 14 days after it: taken as not a stamp
            ],
            id="not-stamps",
        ),
        pytest.param(
            lambda: ["2026-04-25T18:30:00Z"],
            marks=pytest.mark.skipif(sys.platform == "win32", reason="Windows cannot create a folder named with colons"),
            id="colon-form",
        ),
        pytest.param(
            lambda: [_stamp(timedelta(days=30)) + " "],
            marks=pytest.mark.skipif(sys.platform == "win32", reason="Windows drops a trailing space from a folder name"),
            id="trailing-space",
        ),
    ],
)
def test_a_name_that_is_not_a_stamp_is_left_alone_and_logged(tmp_path: Path, caplog, names) -> None:
    _assert_left_alone_and_logged(tmp_path, caplog, names())


def test_a_stamp_dated_ahead_of_now_is_left_alone_logged_and_reaped_once_the_clock_passes_it(tmp_path: Path, caplog) -> None:
    ahead = _folder(tmp_path, _filename_safe_timestamp(_NOW + timedelta(days=365)))
    with caplog.at_level(logging.DEBUG, logger="brain.health.sidecar_sweep"):
        assert sweep_stale_sidecars(tmp_path, now=_NOW) == []
    assert ahead.is_dir() and any("ahead of the clock" in rec.getMessage() for rec in caplog.records)
    assert sweep_stale_sidecars(tmp_path, now=_NOW + timedelta(days=365 + 13)) == []
    assert sweep_stale_sidecars(tmp_path, now=_NOW + timedelta(days=365 + 15)) == [ahead]


@pytest.mark.no_base_failure(reason="a row of the table whose delete rows bite: a plain file is never reaped, and the old sweep never looked in damaged_files")
def test_a_plain_file_in_damaged_files_is_left_alone(tmp_path: Path) -> None:
    (tmp_path / "damaged_files").mkdir()
    stamp_named_file = tmp_path / "damaged_files" / _stamp(timedelta(days=40))
    stamp_named_file.write_bytes(b"not a folder")
    assert sweep_stale_sidecars(tmp_path, now=_NOW) == [] and stamp_named_file.read_bytes() == b"not a folder"


@pytest.mark.no_base_failure(reason="a row of the table whose delete rows bite: a missing or regular-file damaged_files raises nothing, as the old sweep did")
def test_a_missing_or_file_damaged_files_is_a_noop(tmp_path: Path) -> None:
    assert sweep_stale_sidecars(tmp_path, now=_NOW) == []
    (tmp_path / "damaged_files").write_bytes(b"in the way")
    assert sweep_stale_sidecars(tmp_path, now=_NOW) == []


def test_a_folder_that_cannot_be_deleted_does_not_stop_the_others_or_raise(tmp_path: Path, monkeypatch) -> None:
    bad = _folder(tmp_path, _stamp(timedelta(days=30)))
    good = _folder(tmp_path, _stamp(timedelta(days=31)))
    real = sidecar_sweep.delete_tree

    def flaky(path):
        if Path(path) == bad:
            raise PermissionError(errno.EACCES, "denied")
        return real(path)

    monkeypatch.setattr(sidecar_sweep, "delete_tree", flaky)
    removed = sweep_stale_sidecars(tmp_path, now=_NOW)
    assert removed == [good] and bad.is_dir()  # the failed folder is not reported as removed


@pytest.mark.no_base_failure(reason="a row of the table whose delete rows bite: a symlinked stamp folder is never followed, and the old sweep never looked in damaged_files")
def test_a_symlinked_stamp_folder_is_not_followed_or_deleted(tmp_path: Path, requires_symlinks) -> None:
    target = tmp_path / "somewhere_else"
    target.mkdir()
    (target / "keep.db").write_bytes(b"x")
    (tmp_path / "damaged_files").mkdir()
    link = tmp_path / "damaged_files" / _stamp(timedelta(days=30))
    os.symlink(target, link)
    assert sweep_stale_sidecars(tmp_path, now=_NOW) == [] and (target / "keep.db").exists() and link.is_symlink()


def test_a_stat_error_on_one_name_does_not_stop_the_others_and_each_reaped_folder_is_logged(tmp_path: Path, monkeypatch, caplog) -> None:
    unreadable = _folder(tmp_path, _stamp(timedelta(days=30)))
    reaped = _folder(tmp_path, _stamp(timedelta(days=31)))
    real = sidecar_sweep.stat_path

    def flaky(path):
        if Path(path) == unreadable:
            raise PermissionError(errno.EACCES, "denied")
        return real(path)

    monkeypatch.setattr(sidecar_sweep, "stat_path", flaky)
    with caplog.at_level(logging.INFO, logger="brain.health.sidecar_sweep"):
        removed = sweep_stale_sidecars(tmp_path, now=_NOW)
    assert removed == [reaped] and unreadable.is_dir()
    assert any("removed kept-aside folder" in rec.getMessage() and str(reaped) in rec.getMessage() for rec in caplog.records)


def test_a_naive_now_is_read_as_utc(tmp_path: Path) -> None:
    old = _folder(tmp_path, _stamp(timedelta(days=15)))
    assert sweep_stale_sidecars(tmp_path, now=_NOW.replace(tzinfo=None)) == [old]


def test_max_age_days_is_honoured_by_the_folder_step(tmp_path: Path) -> None:
    two_days = _folder(tmp_path, _stamp(timedelta(days=2)))
    assert sweep_stale_sidecars(tmp_path, now=_NOW) == []
    assert sweep_stale_sidecars(tmp_path, now=_NOW, max_age_days=1) == [two_days]


def test_the_older_patterns_still_reap_beside_the_new_step(tmp_path: Path) -> None:
    old_corrupt = _touch(tmp_path / "emotion_vocabulary.json.corrupt-20260801T000000Z", age_days=30)
    young_corrupt = _touch(tmp_path / "state.json.corrupt-20260903T000000Z", age_days=2)
    old_folder = _folder(tmp_path, _stamp(timedelta(days=30)))
    assert set(sweep_stale_sidecars(tmp_path, now=_NOW)) == {old_corrupt, old_folder}
    assert young_corrupt.exists()
