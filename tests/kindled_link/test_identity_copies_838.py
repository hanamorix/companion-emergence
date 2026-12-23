"""The link key's second copy, fingerprint record and load check (#838 spec 9.3, A-30). Every key here is made by the test."""
from __future__ import annotations

import json
import logging
import os
import shutil
import stat
import threading
from pathlib import Path

import pytest

from brain.health import question_notice, unreadable
from brain.kindled_link.identity import KindledIdentity
from brain.utils.file_lock import file_lock
from tests.unit.brain.health.test_unreadable_838 import Locked

# three private keys, each of one printable byte, so that a leak into a row or a log is easy to see
A, B, C = b"A" * 32, b"Q" * 32, b"Z" * 32
BAD = b"A" * 31
KEY = "kindled_link/identity_ed25519.key"
SIB = "kindled_link/identity_ed25519.copy.key"
REC = "kindled_link/identity_fingerprint.json"
posix = os.name != "nt"


def _id(raw: bytes) -> str:
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    return KindledIdentity(Ed25519PrivateKey.from_private_bytes(raw)).key_id


@pytest.fixture
def persona(tmp_path, monkeypatch) -> Path:
    monkeypatch.setenv("KINDLED_HOME", str(tmp_path))
    folder = tmp_path / "personas" / "bob"
    folder.mkdir(parents=True)
    return folder


@pytest.fixture
def locked(monkeypatch) -> Locked:
    return Locked(monkeypatch)


def _plant(persona: Path, key: bytes | None, sib: bytes | None, rec: str | None) -> None:
    (persona / "kindled_link").mkdir(exist_ok=True)
    for rel, data in ((KEY, key), (SIB, sib)):
        if data is not None:
            (persona / rel).write_bytes(data)
            os.chmod(persona / rel, 0o644)  # a hand-restored copy: what is kept aside must still be owner-only
    if rec is not None:
        record = {"fingerprint": _id(rec) if isinstance(rec, bytes) else rec}
        (persona / REC).write_text(json.dumps(record), encoding="utf-8")


def _bytes(path: Path) -> bytes | None:
    return path.read_bytes() if path.exists() else None


def _record(persona: Path) -> str | None:
    path = persona / REC
    return json.loads(path.read_text(encoding="utf-8"))["fingerprint"] if path.exists() else None


def _rows(persona: Path) -> list[tuple[str, str, str]]:
    log = persona / "heartbeats.log.jsonl"
    if not log.exists():
        return []
    return [
        (a["file"], a["kind"], a["action"])
        for line in log.read_text(encoding="utf-8").splitlines()
        for a in json.loads(line)["anomalies"]
    ]


def _kept(persona: Path) -> dict[str, bytes]:
    found = sorted((persona / "damaged_files").glob("*/kindled_link/*"))
    if posix:
        assert [stat.S_IMODE(p.stat().st_mode) for p in found] == [0o600] * len(found)
    return {p.name.split(".key")[0] + ".key": p.read_bytes() for p in found}


def _assert_no_key_bytes(persona: Path, caplog) -> None:
    log = persona / "heartbeats.log.jsonl"
    said = caplog.text + (log.read_text(encoding="utf-8") if log.exists() else "")
    for raw in (A, B, C):
        assert raw[:8].decode() not in said
        assert raw[:8].hex() not in said


KEY_NAME, SIB_NAME, REC_NAME = (Path(p).name for p in (KEY, SIB, REC))
RESTORED = "key_restored"
STUCK = "alarmed_unrecoverable"


# start: key, sibling, record (the key whose fingerprint it names, or other text). End: the key used, what was kept aside, rows.
@pytest.mark.parametrize(
    "key, sib, rec, used, kept, rows",
    [
        pytest.param(A, A, A, A, {}, [], id="all-agree"),
        pytest.param(A, A, None, A, {}, [], id="record-missing"),
        pytest.param(A, A, "kid_other", A, {}, [(REC_NAME, RESTORED)], id="record-names-neither-of-equal"),
        pytest.param(A, None, None, A, {}, [(SIB_NAME, RESTORED)], id="existing-install"),
        pytest.param(BAD, A, A, A, {KEY_NAME: BAD}, [(KEY_NAME, RESTORED)], id="key-damaged"),
        pytest.param(BAD, A, None, A, {KEY_NAME: BAD}, [(KEY_NAME, RESTORED)], id="key-damaged-no-record"),
        pytest.param(None, A, A, A, {}, [(KEY_NAME, RESTORED)], id="key-missing"),
        pytest.param(A, BAD, A, A, {SIB_NAME: BAD}, [(SIB_NAME, RESTORED)], id="sibling-damaged"),
        pytest.param(B, A, A, A, {KEY_NAME: B}, [(KEY_NAME, RESTORED)], id="flipped-key"),
        pytest.param(A, B, A, A, {SIB_NAME: B}, [(SIB_NAME, RESTORED)], id="flipped-sibling-or-stopped-after-the-second-copy"),
        pytest.param(B, B, A, B, {}, [(REC_NAME, RESTORED)], id="stopped-between-key-and-record"),
        pytest.param(A, B, None, A, {}, [(KEY_NAME, STUCK)], id="differ-record-missing"),
        pytest.param(A, B, "kid_other", A, {}, [(KEY_NAME, STUCK)], id="differ-record-names-neither"),
    ],
)
def test_load_check(persona, caplog, key, sib, rec, used, kept, rows):
    caplog.set_level(logging.DEBUG)
    _plant(persona, key, sib, rec)
    (persona / f"{KEY}.bak1").write_bytes(C)  # the key keeps no chain: a hand-made backup, newer than the rest, is not used

    for _ in range(2):  # the second load finds nothing more to do, and a state that stays is not written again
        assert KindledIdentity.load_or_create(persona).key_id == _id(used)

    assert _kept(persona) == kept
    assert _rows(persona) == [(name, "key_invalid", action) for name, action in rows]
    decided = not (rows and rows[0][1] == STUCK)
    assert _bytes(persona / KEY) == (used if decided else key)
    assert _bytes(persona / SIB) == (used if decided else sib)
    assert _record(persona) == (_id(used) if decided else (None if rec is None else "kid_other"))
    _assert_no_key_bytes(persona, caplog)


PAST = 1_700_000_000  # an even second, long before any write a test makes


def _date(persona: Path, rel: str, seconds: float, grain: int = 1) -> None:
    """Date ``rel`` at ``PAST + seconds``, as a file clock that keeps ``grain`` seconds would."""
    ns = int((PAST + seconds) // grain * grain) * 1_000_000_000
    os.utime(persona / rel, ns=(ns, ns))


# both files hold a key, they differ, the record names the second copy's (A). Dates: key file, second copy, record.
@pytest.mark.parametrize(
    "dates, grain, used",
    [
        pytest.param((60, 0, 0), 1, B, id="older-app-rotated-or-put-back-with-a-new-date"),
        pytest.param((-3600, 0, 0), 1, A, id="put-back-with-its-old-date"),
        pytest.param((0, 0, 1), 1, A, id="a-flipped-byte-keeps-the-date"),
        pytest.param((0, 0, 0), 1, A, id="equal-dates"),
        pytest.param((1.5, 0, 0), 2, A, id="coarse-clock-rotated-within-its-step"),
        pytest.param((2, 0, 1), 1, B, id="folder-copied-without-dates-with-a-flipped-byte"),  # accepted: the damaged key
    ],
)
def test_two_good_keys_and_their_dates(persona, caplog, dates, grain, used):
    caplog.set_level(logging.DEBUG)
    _plant(persona, B, A, A)
    for rel, seconds in zip((KEY, SIB, REC), dates, strict=True):
        _date(persona, rel, seconds, grain)

    for _ in range(2):
        assert KindledIdentity.load_or_create(persona).key_id == _id(used)

    replaced, lost = (SIB, A) if used == B else (KEY, B)
    name = Path(replaced).name
    assert _kept(persona) == {name: lost}
    assert _rows(persona) == [(name, "key_invalid", RESTORED)]
    said = (persona / "heartbeats.log.jsonl").read_text(encoding="utf-8")
    assert f"holds {_id(lost)}, not {_id(used)}" in said
    assert (_bytes(persona / KEY), _bytes(persona / SIB), _record(persona)) == (used, used, _id(used))
    if posix:
        for rel in {KEY, replaced}:  # planted 0644, as a hand-restored key is
            assert stat.S_IMODE((persona / rel).stat().st_mode) == 0o600
    _assert_no_key_bytes(persona, caplog)


AHEAD = 2_000_000_000 - PAST  # for ``_date``: a time long after any run of this test
NEITHER = [(REC_NAME, "key_invalid", RESTORED)]


# the same key in both files (or the second copy gone). Dates of key file and record, in seconds after PAST.
@pytest.mark.parametrize(
    "key, sib, rec, key_date, rec_date, rows",
    [
        pytest.param(BAD, A, A, 0, 0, [(KEY_NAME, "key_invalid", RESTORED)], id="after-a-repair-of-the-key-file"),
        pytest.param(A, A, A, 60, 0, [], id="key-dated-later-than-the-record"),
        pytest.param(A, A, A, AHEAD, 0, [], id="key-ahead"),
        pytest.param(A, A, A, 0, AHEAD, [], id="record-ahead"),
        pytest.param(A, A, A, AHEAD, AHEAD, [], id="both-ahead"),
        pytest.param(A, A, None, AHEAD, 0, [], id="record-missing-key-ahead"),
        pytest.param(A, A, "kid_other", AHEAD, AHEAD, NEITHER, id="record-names-neither"),
        pytest.param(A, None, A, AHEAD, AHEAD, [(SIB_NAME, "key_invalid", RESTORED)], id="second-copy-missing"),
    ],
)
def test_dates_that_cannot_be_right_get_all_three_written_anew(persona, caplog, key, sib, rec, key_date, rec_date, rows):
    _plant(persona, key, sib, rec)
    for rel, seconds in ((KEY, key_date), (SIB, 0), (REC, rec_date)):
        if (persona / rel).exists():
            _date(persona, rel, seconds)
    marker = persona / "marker"
    marker.write_bytes(b"")  # dated by the same clock as the files the load writes

    assert KindledIdentity.load_or_create(persona).key_id == _id(A)

    for rel in (KEY, SIB, REC):
        assert marker.stat().st_mtime_ns <= (persona / rel).stat().st_mtime_ns < (PAST + AHEAD) * 10**9
    assert _rows(persona) == rows
    assert _record(persona) == _id(A)
    if posix:
        assert [stat.S_IMODE((persona / p).stat().st_mode) for p in (KEY, SIB)] == [0o600, 0o600]
    _assert_no_key_bytes(persona, caplog)

    _flip_key_keeping_its_date(persona)

    assert KindledIdentity.load_or_create(persona).key_id == _id(A)


def _flip_key_keeping_its_date(persona: Path) -> None:
    """One byte of the key file changed on the disk: the date stays."""
    date = (persona / KEY).stat().st_mtime_ns
    (persona / KEY).write_bytes(B)
    os.utime(persona / KEY, ns=(date, date))


def _dated_ahead(persona: Path) -> None:
    """A loadable key whose three files are all dated ahead of the clock."""
    _plant(persona, A, A, A)
    for rel in (KEY, SIB, REC):
        _date(persona, rel, AHEAD)


@pytest.mark.parametrize("failing", [SIB_NAME, KEY_NAME, REC_NAME], ids=["second-copy", "key-file", "record"])
def test_a_failed_write_of_the_renewal_is_reported_and_the_key_still_loads(persona, monkeypatch, caplog, failing):
    _dated_ahead(persona)
    real = os.replace

    def replace(src, dst):
        if Path(dst).name == failing:
            raise OSError(28, "disk full")
        return real(src, dst)

    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", replace)
        assert KindledIdentity.load_or_create(persona).key_id == _id(A)

    assert (failing, "io_fault", STUCK) in _rows(persona)
    _assert_no_key_bytes(persona, caplog)

    def renewed() -> bool:
        return all((persona / rel).stat().st_mtime_ns < (PAST + AHEAD) * 10**9 for rel in (KEY, REC))

    # a second copy that fails stops nothing: this very load renews the other two
    assert renewed() is (failing == SIB_NAME)

    assert KindledIdentity.load_or_create(persona).key_id == _id(A)
    assert renewed()  # the next load tries again; a second copy that failed already holds this key
    assert _bytes(persona / SIB) == A

    _flip_key_keeping_its_date(persona)

    assert KindledIdentity.load_or_create(persona).key_id == _id(A)


def _killing_replace(monkeypatch, writes: int) -> list[str]:
    """Patch ``os.replace`` to end the process, as it were, after the ``writes``-th write of the key's files; their names."""
    real, done = os.replace, []

    def replace(src, dst):
        real(src, dst)
        if Path(dst).name in (KEY_NAME, SIB_NAME, REC_NAME):
            done.append(Path(dst).name)
            if len(done) == writes:
                raise _Killed

    monkeypatch.setattr(os, "replace", replace)
    return done


@pytest.mark.parametrize("writes", [1, 2, 3], ids=["after-the-second-copy", "after-the-key-file", "after-the-record"])
def test_a_renewal_killed_after_each_of_its_writes_leaves_the_key(persona, monkeypatch, caplog, writes):
    _dated_ahead(persona)
    with monkeypatch.context() as patch:
        done = _killing_replace(patch, writes)
        with pytest.raises(_Killed):
            KindledIdentity.load_or_create(persona)
    assert done == [SIB_NAME, KEY_NAME, REC_NAME][:writes]

    assert KindledIdentity.load_or_create(persona).key_id == _id(A)
    assert (_bytes(persona / KEY), _bytes(persona / SIB), _record(persona)) == (A, A, _id(A))
    _assert_no_key_bytes(persona, caplog)


@pytest.mark.parametrize(
    "ahead, writes",
    [pytest.param(False, [], id="healthy"), pytest.param(True, [SIB_NAME, KEY_NAME, REC_NAME], id="dates-ahead")],
)
def test_two_loads_at_once_write_no_more_than_once(persona, monkeypatch, caplog, ahead, writes):
    if ahead:
        _dated_ahead(persona)
    else:
        KindledIdentity.load_or_create(persona)
    done = _killing_replace(monkeypatch, 0)  # 0: only counts
    used: list[str] = []
    threads = [
        threading.Thread(target=lambda: used.append(KindledIdentity.load_or_create(persona).key_id)) for _ in range(2)
    ]

    with file_lock(persona / KEY):
        for thread in threads:
            thread.start()
    for thread in threads:
        thread.join(10)

    assert not any(thread.is_alive() for thread in threads)
    assert len(used) == 2 and used[0] == used[1]
    assert done == writes
    _assert_no_key_bytes(persona, caplog)


@pytest.mark.parametrize(
    "key, sib, rec, used",
    [
        pytest.param(A, B, A, A, id="second-copy-unreadable"),
        pytest.param(A, B, "kid_other", A, id="differ-and-the-record-names-neither"),
        pytest.param(B, A, A, B, id="second-copy-cannot-be-kept-aside"),
    ],
)
def test_the_record_is_not_made_newer_while_the_copies_are_not_one(persona, locked, request, key, sib, rec, used):
    _plant(persona, key, sib, rec)
    for rel, seconds in ((KEY, 60), (SIB, 0), (REC, 0)):
        _date(persona, rel, seconds)
    if "unreadable" in request.node.callspec.id:
        locked.lock(persona / SIB)
    elif "kept-aside" in request.node.callspec.id:
        (persona / "damaged_files").write_bytes(b"in the way")
    before = ((persona / REC).read_bytes(), (persona / REC).stat().st_mtime_ns)

    assert KindledIdentity.load_or_create(persona).key_id == _id(used)

    assert ((persona / REC).read_bytes(), (persona / REC).stat().st_mtime_ns) == before


class _Killed(BaseException):
    """Not an ``Exception``: no writer of the key catches it, as none would catch the process ending."""


@pytest.mark.parametrize(
    "writes, new_is_used",
    [
        pytest.param(1, False, id="after-the-second-copy"),
        pytest.param(2, True, id="after-the-key-file"),
        pytest.param(3, True, id="after-the-record"),
    ],
)
def test_a_rotate_killed_after_each_of_its_writes(persona, monkeypatch, writes, new_is_used):
    old = KindledIdentity.load_or_create(persona)

    with monkeypatch.context() as patch:
        done = _killing_replace(patch, writes)
        with pytest.raises(_Killed):
            KindledIdentity.rotate(persona)
    assert done == [SIB_NAME, KEY_NAME, REC_NAME][:writes]

    used = KindledIdentity.load_or_create(persona)

    assert (used.key_id != old.key_id) is new_is_used
    assert (persona / SIB).read_bytes() == (persona / KEY).read_bytes()
    assert _record(persona) == used.key_id


@pytest.mark.parametrize(
    "key, sib, rec",
    [
        pytest.param(BAD, BAD, None, id="both-damaged"),
        pytest.param(BAD, None, None, id="key-damaged-no-sibling"),
        pytest.param(None, BAD, None, id="key-missing-sibling-damaged"),
        pytest.param(None, None, A, id="only-the-record-is-left"),
    ],
)
def test_no_usable_copy_raises_and_makes_no_key(persona, caplog, key, sib, rec):
    _plant(persona, key, sib, rec)

    with pytest.raises((ValueError, OSError)):
        KindledIdentity.load_or_create(persona)

    assert (_bytes(persona / KEY), _bytes(persona / SIB)) == (key, sib)
    assert _record(persona) == (None if rec is None else _id(rec))
    assert _rows(persona) == [(KEY_NAME, "key_invalid", STUCK), (KEY_NAME, "key_invalid", "new_key_offered")]
    assert question_notice.read(persona)["files"][KEY]["state"] == question_notice.ASK
    assert _kept(persona) == {Path(rel).name: data for rel, data in ((KEY, key), (SIB, sib)) if data is not None}
    _assert_no_key_bytes(persona, caplog)


def _press(persona: Path, answer: str) -> None:
    body = {"question": "new_key", "answer": answer, "files": [KEY]}
    (persona / "question_request_0000000000001.json").write_text(json.dumps(body), encoding="utf-8")
    unreadable.answer_requests(persona)


def _new_key_offered(persona: Path) -> None:
    with pytest.raises((ValueError, OSError)):
        KindledIdentity.load_or_create(persona)
    assert question_notice.read(persona)["files"][KEY]["question"] == "new_key"


@pytest.mark.parametrize(
    "key, sib", [pytest.param(BAD, BAD, id="both-damaged"), pytest.param(None, None, id="both-missing-with-a-record")]
)
def test_a_yes_makes_a_new_key_with_its_copy_and_record_and_a_no_makes_none(persona, caplog, key, sib):
    _plant(persona, key, sib, A)
    _new_key_offered(persona)

    _press(persona, "no")
    assert (_bytes(persona / KEY), _bytes(persona / SIB)) == (key, sib)
    assert question_notice.read(persona)["files"][KEY]["state"] == question_notice.NO
    unreadable.run_unreadable_pass(persona, at_start=True)  # asked again at the next start
    assert question_notice.read(persona)["files"][KEY]["state"] == question_notice.ASK

    _press(persona, "yes")

    assert (persona / SIB).read_bytes() == (persona / KEY).read_bytes() != A
    assert _record(persona) == KindledIdentity.load_or_create(persona).key_id != _id(A)
    assert question_notice.read(persona)["files"] == {}
    kept = list((persona / "damaged_files").glob("*/kindled_link/*"))
    assert len(kept) == (0 if key is None else 4)  # kept when asked, and once more before the new key
    assert (KEY_NAME, "key_invalid", "new_key_answered") in _rows(persona)


@pytest.mark.parametrize(
    "case, outcome",
    [
        pytest.param("a-copy-came-back", "key-stays", id="a-copy-came-back"),
        pytest.param("good-copy-cannot-be-put-back", "no", id="good-copy-cannot-be-put-back"),
        pytest.param("cannot-keep-aside", "no", id="cannot-keep-aside"),
        pytest.param("sibling-unreadable", "no", id="sibling-unreadable"),
    ],
)
def test_a_yes_makes_no_key(persona, locked, case, outcome):
    _plant(persona, BAD, BAD, None)
    _new_key_offered(persona)
    shutil.rmtree(persona / "damaged_files")
    if case == "a-copy-came-back":
        (persona / SIB).write_bytes(B)
    elif case == "good-copy-cannot-be-put-back":
        (persona / SIB).write_bytes(B)
        (persona / "damaged_files").write_bytes(b"in the way")
    elif case == "cannot-keep-aside":
        (persona / "damaged_files").write_bytes(b"in the way")
    else:
        locked.lock(persona / SIB)
    key = (persona / KEY).read_bytes()

    _press(persona, "yes")

    listed = question_notice.read(persona)["files"]
    if outcome == "key-stays":
        assert KindledIdentity.load_or_create(persona).key_id == _id(B)
        assert KEY not in listed
    else:
        assert (persona / KEY).read_bytes() == key
        assert listed[KEY]["state"] == question_notice.NO
        assert question_notice.read(persona)["info"]


@pytest.mark.parametrize("case", ["keep-aside-fails", "sibling-unreadable"])
def test_no_new_key_is_asked_about_while_a_copy_may_be_good_or_cannot_be_kept(persona, locked, case):
    _plant(persona, BAD, BAD, A)
    if case == "keep-aside-fails":
        (persona / "damaged_files").write_bytes(b"in the way")
    else:
        locked.lock(persona / SIB)

    with pytest.raises((ValueError, OSError)):
        KindledIdentity.load_or_create(persona)

    assert question_notice.read(persona)["files"].get(KEY, {}).get("question") != "new_key"
    locked.unlock()
    assert ((persona / KEY).read_bytes(), (persona / SIB).read_bytes()) == (BAD, BAD)


@pytest.mark.parametrize("write", ["create", "rotate"])
def test_every_key_write_writes_the_copy_and_the_record(persona, write):
    used = KindledIdentity.load_or_create(persona)
    if write == "rotate":
        used, _old = KindledIdentity.rotate(persona)

    assert (persona / SIB).read_bytes() == (persona / KEY).read_bytes()
    assert _record(persona) == used.key_id
    if posix:
        assert [stat.S_IMODE((persona / p).stat().st_mode) for p in (KEY, SIB)] == [0o600, 0o600]


@pytest.mark.parametrize(
    "failing",
    [
        pytest.param([SIB], id="sibling"),
        pytest.param([REC], id="record"),
        pytest.param([SIB, REC], id="both"),
        pytest.param([SIB, KEY], id="sibling-and-key"),
    ],
)
def test_a_failed_copy_or_record_write_does_not_undo_a_rotation(persona, monkeypatch, failing):
    old = KindledIdentity.load_or_create(persona)
    real, names = os.replace, [Path(p).name for p in failing]
    rotates = KEY not in failing

    def replace(src, dst):
        if Path(dst).name in names:
            raise OSError(28, "disk full")
        return real(src, dst)

    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", replace)
        if rotates:
            new, _old = KindledIdentity.rotate(persona)
        else:
            new = old
            with pytest.raises(OSError):
                KindledIdentity.rotate(persona)

    # a second copy that was not written is removed, but only once the key file holds the new key
    assert (persona / SIB).exists() is (SIB not in failing or not rotates)
    assert {(name, "io_fault", STUCK) for name in names if name != KEY_NAME} <= set(_rows(persona))
    assert KindledIdentity.load_or_create(persona).key_id == new.key_id
    assert (persona / SIB).read_bytes() == (persona / KEY).read_bytes()
    assert _record(persona) == new.key_id


@pytest.mark.parametrize(
    "key, sib, rec, loads",
    [
        pytest.param(BAD, A, A, False, id="the-key-cannot-be-replaced"),
        pytest.param(B, A, A, False, id="the-wrong-key-cannot-be-replaced"),
        pytest.param(A, BAD, A, True, id="the-sibling-cannot-be-replaced"),
    ],
)
def test_a_copy_that_cannot_be_kept_aside_is_not_replaced(persona, key, sib, rec, loads):
    _plant(persona, key, sib, rec)
    (persona / "damaged_files").write_bytes(b"in the way")

    if loads:
        assert KindledIdentity.load_or_create(persona).key_id == _id(A)
    else:
        with pytest.raises(OSError):
            KindledIdentity.load_or_create(persona)

    assert ((persona / KEY).read_bytes(), (persona / SIB).read_bytes()) == (key, sib)


def test_with_a_linked_second_copy_no_damaged_copy_is_kept_again_at_each_load(persona, tmp_path, requires_symlinks):
    _plant(persona, BAD, None, A)
    (tmp_path / "linked").write_bytes(BAD)
    (persona / SIB).symlink_to(tmp_path / "linked")

    with pytest.raises(OSError):
        KindledIdentity.load_or_create(persona)

    assert not (persona / "damaged_files").exists()


@pytest.mark.parametrize(
    "key, loads",
    [pytest.param(A, True, id="key-there"), pytest.param(None, False, id="key-missing")],
)
def test_an_unreadable_sibling_is_neither_rewritten_nor_moved(persona, locked, key, loads):
    _plant(persona, key, B, A)
    locked.lock(persona / SIB)

    if loads:
        assert KindledIdentity.load_or_create(persona).key_id == _id(A)
    else:
        with pytest.raises(OSError):
            KindledIdentity.load_or_create(persona)
    unreadable.run_unreadable_pass(persona)

    assert (persona / SIB).exists() and not (persona / "damaged_files").exists()
    assert _bytes(persona / KEY) == key
    assert (SIB_NAME, "io_fault", STUCK) in _rows(persona)
    assert (KEY_NAME, "key_invalid", STUCK) not in _rows(persona)  # no row says there is no copy to use (B44)


@pytest.mark.parametrize("fails", [False, True], ids=["second-copy-written", "second-copy-not-written"])
def test_a_record_that_names_another_key_is_rewritten_after_the_second_copy(persona, monkeypatch, fails):
    _plant(persona, A, None, B)
    real = os.replace

    def replace(src, dst):
        if fails and Path(dst).name == SIB_NAME:
            raise OSError(28, "disk full")
        return real(src, dst)

    monkeypatch.setattr(os, "replace", replace)

    assert KindledIdentity.load_or_create(persona).key_id == _id(A)

    assert _record(persona) == _id(B if fails else A)
    said = (persona / "heartbeats.log.jsonl").read_text(encoding="utf-8")
    assert (_id(B) in said and _id(A) in said) is not fails


def test_an_unreadable_record_leaves_two_differing_copies(persona, locked):
    _plant(persona, A, B, B)
    locked.lock(persona / REC)

    assert KindledIdentity.load_or_create(persona).key_id == _id(A)
    unreadable.run_unreadable_pass(persona)  # moved aside, the record would no longer stand in the way of a new key

    assert ((persona / KEY).read_bytes(), (persona / SIB).read_bytes()) == (A, B)
    assert (persona / REC).exists() and not (persona / "damaged_files").exists()
    assert (KEY_NAME, "key_invalid", STUCK) in _rows(persona)


def test_a_key_folder_linked_out_of_the_persona_folder_is_not_repaired(persona, requires_symlinks):
    outside = persona.parent.parent / "elsewhere"
    outside.mkdir()
    (persona / "kindled_link").symlink_to(outside, target_is_directory=True)
    _plant(persona, BAD, A, A)  # no copy of what would be replaced could be kept

    with pytest.raises(OSError):
        KindledIdentity.load_or_create(persona)

    assert ((persona / KEY).read_bytes(), (persona / SIB).read_bytes()) == (BAD, A)


def test_a_load_waits_for_the_keys_lock(persona):
    _plant(persona, A, None, None)
    done = threading.Event()

    def load() -> None:
        KindledIdentity.load_or_create(persona)
        done.set()

    with file_lock(persona / KEY):
        thread = threading.Thread(target=load)
        thread.start()
        assert not done.wait(0.3)
        assert not (persona / SIB).exists()
    thread.join(10)

    assert done.is_set() and (persona / SIB).exists()


def test_a_second_copy_the_record_does_not_name_is_not_offered(persona, locked):
    _plant(persona, A, B, A)
    locked.lock(persona / KEY)
    with pytest.raises(OSError):
        KindledIdentity.load_or_create(persona)

    unreadable.run_unreadable_pass(persona)

    assert question_notice.read(persona)["files"][KEY]["state"] == question_notice.FOUND_ONCE
    assert (persona / SIB).read_bytes() == B and _record(persona) == _id(A)


def test_an_unreadable_key_is_offered_its_second_copy_and_a_yes_puts_it_back(persona, locked):
    _plant(persona, A, A, A)
    (persona / f"{KEY}.bak1").write_bytes(C)  # the key keeps no chain: a hand-made one is not used
    locked.lock(persona / KEY)
    with pytest.raises(OSError):
        KindledIdentity.load_or_create(persona)

    unreadable.run_unreadable_pass(persona)
    assert question_notice.read(persona)["files"][KEY]["state"] == question_notice.ASK
    answer = persona / "question_request_0000000000001.json"
    answer.write_text(json.dumps({"question": "replace", "answer": "yes", "files": [KEY]}), encoding="utf-8")
    unreadable.answer_requests(persona)

    locked.unlock()  # the kept copy is a second name of the file that could not be read
    assert KindledIdentity.load_or_create(persona).key_id == _id(A)
    assert question_notice.read(persona)["files"] == {}
    assert _kept(persona) == {KEY_NAME: A}
    if posix:
        assert stat.S_IMODE((persona / KEY).stat().st_mode) == 0o600
