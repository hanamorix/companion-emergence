"""#838 step 35 (spec 3.10, 6.5, 8.7; A-57, A-58): the salvage offer of voice.md and the add-back offer. Synthetic persona only."""

from __future__ import annotations

import errno
import json
import math
import os
import shutil
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from brain import dev_constants
from brain.bridge import daemon, db_repair
from brain.chat.voice import DEFAULT_VOICE_TEMPLATE, load_voice
from brain.health import damage_note, question_notice, unreadable, walker
from brain.health.alarm import compute_pending_alarms
from brain.memory.hebbian import MAX_WEIGHT, HebbianMatrix
from brain.memory.store import Memory, MemoryStore
from brain.recovery import engine as recovery
from brain.utils.time import local_display
from tests.unit.brain.bridge.test_db_repair_838 import (
    PAIR,
    Killed,
    _contents,
    _damage,
    _kept,
    _note,
    _remember,
    _stage,
    _write_note,
    persona,
    starts,
)
from tests.unit.brain.bridge.test_replay_838 import _copy, _repair, _two_in_a_row
from tests.unit.brain.health.test_unreadable_838 import _rows as _anomalies

__all__ = ["persona", "starts"]  # the fixtures

STARTER = DEFAULT_VOICE_TEMPLATE.format(persona_name="bob")


def _rows(persona: Path) -> list[tuple[str, str, str]]:
    return [(a["file"], a["kind"], a["action"]) for a in _anomalies(persona)]


def _files(persona: Path) -> dict:
    return question_notice.read(persona)["files"]


def _info(persona: Path) -> list[str]:
    return [entry["why"] for entry in question_notice.read(persona)["info"]]


def _press(persona: Path, question: str, answer: str, name: str, stamp: int = 1) -> None:
    body = {"question": question, "answer": answer, "files": [name]}
    (persona / f"question_request_{stamp:013d}.json").write_text(json.dumps(body), encoding="utf-8")
    unreadable.answer_requests(persona)


def _kept_voice(persona: Path, name: str = "voice.md") -> list[bytes]:
    return [path.read_bytes() for path in (persona / "damaged_files").glob(f"*/{name}")]


def _walk_reads(persona: Path, name: str) -> None:
    """The read that makes the offer: the reply's read of voice.md, the health walk's of voicecraft.md."""
    load_voice(persona) if name == "voice.md" else walker.read_hand_written(persona, name)


# (the file, its damaged bytes, whether it has a chain of damaged backups, what a yes writes (None: the file's default),
# what the question says of it)
_DAMAGED_TEXTS = [
    pytest.param(b"my\x00\x00 voice\xff\xfe!", False, b"my!~~~! voice!~~~!!", "4 bytes in 2 places would be removed", id="nul-and-bad-bytes"),
    pytest.param(b"a\r\n\x80b\r\n", True, b"a\r\n!~~~!b\r\n", "1 bytes in 1 places would be removed", id="damaged-backups-line-ends-kept"),
    pytest.param(b"\x00\x00\x00", True, None, "nothing in it can be read", id="only-nul"),
]


@pytest.mark.parametrize(
    "name, damaged, chain, written, said",
    [
        *(pytest.param(name, *case.values, id=f"{name}-{case.id}") for name in ("voice.md", "voicecraft.md") for case in _DAMAGED_TEXTS),
        pytest.param("voice.md", b"", False, None, "starter voice", id="voice.md-empty"),
    ],
)
def test_a_damaged_voice_is_offered_and_changed_only_on_a_yes(persona, name, damaged, chain, written, said):
    path = persona / name
    path.write_bytes(damaged)
    if chain:
        for number in (1, 2):
            (persona / f"{name}.bak{number}").write_bytes(b"\x00")
    default = STARTER.replace("\n", os.linesep).encode() if name == "voice.md" else b""

    _walk_reads(persona, name)

    assert path.read_bytes() == damaged
    why = _files(persona)[name]["why"]
    assert _files(persona)[name]["state"] == question_notice.ASK and str(path) in why and said in why
    assert why.startswith("Bob's ")  # the kindled's name, from its folder
    assert ("starter voice" if name == "voice.md" else "an empty file") in why or written is not None
    assert f"kept in {persona / 'damaged_files'} for 14 days" in why
    assert (name, "json_parse_error", "voice_offered") in _rows(persona)
    _press(persona, "voice", "no", name)
    _walk_reads(persona, name)
    unreadable.run_unreadable_pass(persona)
    assert path.read_bytes() == damaged and _files(persona)[name]["state"] == question_notice.NO
    unreadable.run_unreadable_pass(persona, at_start=True)
    assert _files(persona)[name]["state"] == question_notice.ASK

    _press(persona, "voice", "yes", name, 2)

    assert path.read_bytes() == (default if written is None else written)
    assert damaged in _kept_voice(persona, name)
    assert _files(persona) == {}
    (why,) = _info(persona)
    assert str(path) in why and str(persona / "damaged_files") in why and f"{name} until 2" in why
    assert (name, "json_parse_error", "voice_answered") in _rows(persona)


@pytest.mark.parametrize(
    "name, change",
    [
        ("voice.md", "repaired-by-hand"),
        ("voice.md", "removed"),
        ("voicecraft.md", "repaired-by-hand"),
        ("voicecraft.md", "removed"),
        ("voicecraft.md", "emptied"),
    ],
)
def test_a_voice_offer_whose_problem_is_gone_leaves_and_its_yes_changes_nothing(persona, name, change):
    path = persona / name
    path.write_bytes(b"x\x00")
    _walk_reads(persona, name)
    if change == "removed":
        path.unlink()
    else:
        path.write_bytes(b"" if change == "emptied" else b"mine")

    _press(persona, "voice", "yes", name)
    unreadable.run_unreadable_pass(persona)

    assert _files(persona) == {} and not _kept_voice(persona, name)
    assert not path.exists() or path.read_bytes() == (b"" if change == "emptied" else b"mine")


@pytest.mark.parametrize(
    "name, link", [("voice.md", "absolute"), ("voicecraft.md", "relative"), ("voice.md", "chain"), ("voice.md", "gone")]
)
def test_a_yes_about_a_damaged_linked_voice_replaces_the_link_and_nothing_behind_it(
    persona, tmp_path, requires_symlinks, name, link
):
    outside, path = tmp_path / "outside.md", persona / name
    outside.write_bytes(b"x\x00")
    os.utime(outside, (1_700_000_000, 1_700_000_000))
    target = Path(os.path.relpath(outside, persona)) if link == "relative" else outside
    if link == "chain":
        target = tmp_path / "middle.md"
        target.symlink_to(outside)
    path.symlink_to(target)

    _walk_reads(persona, name)
    assert "a plain file takes the place of the link" in _files(persona)[name]["why"]
    _press(persona, "voice", "no", name)
    assert path.is_symlink() and not _kept_voice(persona, name)
    unreadable.run_unreadable_pass(persona, at_start=True)
    if link == "gone":
        outside.unlink()
    _press(persona, "voice", "yes", name, 2)

    if link == "gone":
        assert path.is_symlink() and not outside.exists() and not _kept_voice(persona, name) and _files(persona) == {}
        return
    assert not path.is_symlink() and path.read_bytes() == b"x!~~~!"
    assert (outside.read_bytes(), outside.stat().st_mtime, outside.stat().st_nlink) == (b"x\x00", 1_700_000_000, 1)
    (kept,) = (persona / "damaged_files").glob(f"*/{name}")
    assert not kept.is_symlink() and kept.read_bytes() == b"x\x00" and (link != "chain" or target.is_symlink())
    (why,) = _info(persona)
    assert f"{path} was a link to {os.path.realpath(outside)}" in why and str(kept) in why


@pytest.mark.parametrize("name", ["voice.md", "voicecraft.md"])
def test_a_voice_put_back_from_its_backup_is_told_with_the_time_and_the_kept_copy(persona, name):
    (persona / name).write_bytes(b"x\x00")
    backup = persona / f"{name}.bak1"
    backup.write_bytes(b"mine")
    os.utime(backup, (1_700_000_000, 1_700_000_000))

    _walk_reads(persona, name)

    assert (persona / name).read_bytes() == b"mine" and _files(persona) == {}
    (why,) = _info(persona)
    assert local_display("2023-11-14T22:13:20Z") in why and str(persona / "damaged_files") in why and f"{name} until 2" in why


# ── the add-back ────────────────────────────────────────────────────────────


def _lost_newer(persona: Path) -> None:
    """Make a repair whose replay cannot run: the copy holds "old", the live memories.db three memories more."""
    _remember(persona, "old")
    _copy(persona)
    for text in ("newer", "newest", "latest"):  # three log rows after the copy, so that two can go
        _remember(persona, text)
    _two_in_a_row(persona)
    _damage(persona / "hebbian.db")
    _write_note(persona)


def _offer(persona: Path) -> tuple[str, dict]:
    ((name, entry),) = _files(persona).items()
    assert entry["question"] == "add_back" and entry["state"] == question_notice.ASK
    return name, entry


def test_the_offer_is_written_before_a_file_moves_and_a_kill_keeps_the_first_one(
    persona, starts, _no_real_stop, monkeypatch
):
    _lost_newer(persona)
    real = db_repair.move_database_aside
    seen = []

    def move(*args, **kwargs):
        seen.append(dict(_files(persona)))
        return real(*args, **kwargs)

    monkeypatch.setattr(db_repair, "move_database_aside", move)
    _stage(monkeypatch, db_repair.damage_note, "remove_note", 1, Killed())
    with pytest.raises(Killed):
        _repair(persona)
    name, entry = _offer(persona)
    assert seen and seen[0] == {name: entry} and _note(persona) is not None

    _repair(persona)

    assert _note(persona) is None
    after_name, after = _offer(persona)
    assert after_name == name and set(entry["folders"]) < set(after["folders"]), "one question, which takes the new folder"
    entry = after  # the words are written anew by an attempt that cannot replay
    assert "Those files are kept at least until 2" in entry["why"] and entry["why"].endswith("the next time it starts.")
    assert (persona / name / "memories.db").exists()
    assert sum(row[2] == "add_back_offered" for row in _rows(persona)) == 1


@pytest.mark.parametrize(
    ("name", "nth"),
    [
        pytest.param("move_database_aside", 1, id="before-the-first-move"),
        pytest.param("move_database_aside", 2, id="keeping-hebbian"),
        pytest.param("replace_file", 3, id="before-the-first-rename"),
        pytest.param("replace_file", 4, id="between-the-renames"),
        pytest.param("set_change_log_aside", 1, id="after-the-renames"),
    ],
)
def test_after_a_kill_the_offer_names_the_folder_with_the_damaged_original(
    persona, starts, _no_real_stop, monkeypatch, name, nth
):
    _lost_newer(persona)
    original = (persona / "memories.db").read_bytes()
    with monkeypatch.context() as patch:
        _stage(patch, db_repair, name, nth, Killed())
        with pytest.raises(Killed):
            _repair(persona)

    _repair(persona)

    folder, entry = _offer(persona)
    kept = [persona / name / "memories.db" for name in entry["folders"]]
    assert any(one.read_bytes() == original for one in kept if one.exists())
    _press(persona, "add_back", "yes", folder)
    assert _contents(persona) == ["latest", "newer", "newest", "old"]


def test_a_yes_keeps_a_question_that_took_a_folder_it_did_not_read(persona, monkeypatch):
    """Build answer B83."""
    name = "damaged_files/20261223T000000.000000Z"
    _pair(persona, {}, [])
    _pair(persona / name, {"a": "good"}, [])
    question_notice.offer(persona, "add_back", name, "why", folders=[name])
    real = recovery.add_back

    def add_back(*args):  # a further folder comes in while the yes runs
        words = real(*args)
        question_notice.update(persona, lambda data: data["files"][name]["folders"].append("damaged_files/later"))
        return words

    with monkeypatch.context() as patch:
        patch.setattr(recovery, "add_back", add_back)
        _press(persona, "add_back", "yes", name)
    assert _offer(persona)[0] == name and _contents(persona) == ["good"]
    _press(persona, "add_back", "yes", name, 2)
    assert _files(persona) == {}


def _unwritable_notice(monkeypatch) -> list[bool]:
    """The notice cannot be written while the list's one item is True."""
    broken = [True]
    real = question_notice.update

    def update(folder, change):
        if broken[0]:
            raise OSError(errno.ENOSPC, "no room", str(question_notice.notice_path(folder)))
        return real(folder, change)

    monkeypatch.setattr(question_notice, "update", update)
    return broken


def test_an_offer_that_cannot_be_written_is_held_and_holds_up_nothing(persona, starts, _no_real_stop, monkeypatch):
    _lost_newer(persona)
    original = (persona / "memories.db").read_bytes()
    found_at = _note(persona)["found_at"]
    broken = _unwritable_notice(monkeypatch)
    waited: list = []

    def sleep(seconds: float) -> None:
        waited.append((seconds, len(starts), daemon.lock_holder(persona)))
        if len(waited) == 3:
            damage_note.write_note(persona, list(PAIR), "a later finding")
            broken[0] = False

    db_repair.run_repair(persona, sleep=sleep)

    assert waited == [(30.0, 1, None), (60.0, 1, None), (300.0, 1, None)], "started, the lock free, at the delays"
    folder, entry = _offer(persona)
    assert entry["found_at"] == found_at
    assert (persona / folder / "memories.db").read_bytes() == original
    assert len(_kept(persona, "memories.db")) == 1, "one restore, one kept set"
    assert [a["kind"] for a in _anomalies(persona) if a["file"] == "questions.json"] == ["io_fault"]


def test_a_held_offer_is_tried_while_the_app_does_not_start(persona, starts, _no_real_stop, monkeypatch):
    _lost_newer(persona)
    broken = _unwritable_notice(monkeypatch)
    offered: list = []

    def start(args, **kwargs):
        offered.append(bool(_files(persona)))
        return 0 if offered[-1] else 1

    monkeypatch.setattr(daemon, "cmd_start", start)

    def sleep(seconds: float) -> None:
        broken[0] = False

    db_repair.run_repair(persona, sleep=sleep)

    assert offered == [False, True]


def test_a_held_offer_ends_when_the_kept_folder_is_gone(persona, starts, _no_real_stop, monkeypatch):
    _lost_newer(persona)
    broken = _unwritable_notice(monkeypatch)
    waited: list = []

    def sleep(seconds: float) -> None:
        waited.append(seconds)
        assert len(waited) < 4, "still trying"
        if len(waited) == 2:
            shutil.rmtree(persona / dev_constants.DAMAGED_FILES_DIRNAME)

    db_repair.run_repair(persona, sleep=sleep)

    assert waited == [30.0, 60.0]
    broken[0] = False
    assert _files(persona) == {}


@pytest.mark.parametrize("empty", [Path.unlink, lambda path: path.write_bytes(b"")], ids=["missing", "zero-bytes"])
def test_no_offer_when_the_damaged_memories_db_held_nothing(persona, starts, _no_real_stop, empty):
    _lost_newer(persona)
    empty(persona / "memories.db")

    _repair(persona)

    assert _note(persona) is None and _files(persona) == {}
    assert "restored_without_replay" in [a["action"] for a in _anomalies(persona)]


def test_a_yes_adds_what_the_restored_database_lacks(persona, starts, _no_real_stop):
    _lost_newer(persona)
    _repair(persona)
    name, _entry = _offer(persona)
    assert _contents(persona) == ["old"]

    _press(persona, "add_back", "no", name)
    assert _contents(persona) == ["old"] and _files(persona)[name]["state"] == question_notice.NO
    unreadable.run_unreadable_pass(persona, at_start=True)
    _press(persona, "add_back", "yes", name, 2)

    assert _contents(persona) == ["latest", "newer", "newest", "old"]
    assert _files(persona) == {}
    (why,) = _info(persona)
    assert why.startswith("3 memories were added back")
    assert "Some of what the app kept could not be read or added" in why  # the kept hebbian.db is the damaged one
    assert not (persona / "source-manifest.json").exists()
    assert sum(row[2] == "add_back_answered" for row in _rows(persona)) == 2


def _pair(folder: Path, memories: dict[str, str], links: list[tuple[str, str, float]]) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    with closing(MemoryStore(folder / "memories.db")) as store:
        for mid, text in memories.items():
            memory = Memory.create_new(content=text, memory_type="event", domain="d")
            memory.id = mid
            store.create(memory)
    with closing(HebbianMatrix(folder / "hebbian.db")) as hebbian:
        for a, b, weight in links:
            hebbian.ensure_edge(a, b, weight)


def test_an_offer_and_a_late_answer_name_the_database_and_raise_no_alarm(persona):
    name = "damaged_files/20261223T000000.000000Z"
    _pair(persona / name, {"a": "good"}, [])

    question_notice.offer(persona, "add_back", name, "why")
    _press(persona, "add_back", "no", name)

    assert _rows(persona) == [("memories.db", "io_fault", f"add_back_{verb}") for verb in ("offered", "answered")]
    assert compute_pending_alarms(persona) == []


def test_a_yes_adds_only_and_holds_link_weights_to_their_range(persona, monkeypatch):
    name = "damaged_files/20261223T000000.000000Z"
    _pair(persona, {"a": "kept", "b": "faded"}, [("a", "gone", 0.5)])
    with closing(MemoryStore(persona / "memories.db")) as store:
        store._conn.execute("UPDATE memories SET state = 'fading', content = 'short' WHERE id = 'b'")
        store._conn.commit()
    _pair(
        persona / name,
        {"a": "another text", "b": "faded", "c": "new"},
        [("a", "c", MAX_WEIGHT * 3), ("b", "c", -1.0), ("a", "b", math.inf), ("c", "missing", 1.0)],
    )
    question_notice.offer(persona, "add_back", name, "why")
    folded = []
    monkeypatch.setattr(MemoryStore, "_notify_committed", lambda *args: folded.append(args))

    _press(persona, "add_back", "yes", name)

    assert not folded, "no feeling is folded in"

    with closing(MemoryStore(persona / "memories.db")) as store:
        rows = {r["id"]: (r["content"], r["state"]) for r in store._conn.execute("SELECT * FROM memories")}
    assert rows == {"a": ("kept", "active"), "b": ("short", "fading"), "c": ("new", "active")}
    with closing(HebbianMatrix(persona / "hebbian.db")) as hebbian:
        links = {(r[0], r[1]): r[2] for r in hebbian._conn.execute("SELECT memory_a, memory_b, weight FROM hebbian_edges")}
    assert links == {("a", "gone"): 0.5, ("a", "c"): MAX_WEIGHT, ("b", "c"): 0.0}, "nothing pruned, nothing changed"


def _break_the_index(db: Path) -> None:
    """Overwrite the page of an index that SQLite would list the rows from."""
    with closing(sqlite3.connect(db)) as conn:
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        (size,) = conn.execute("PRAGMA page_size").fetchone()
        (root,) = conn.execute("SELECT rootpage FROM sqlite_master WHERE name = 'idx_memories_active'").fetchone()
    with db.open("r+b") as stream:
        stream.seek((root - 1) * size)
        stream.write(b"\xff" * size)


@pytest.mark.parametrize(
    "kept, added",
    [
        pytest.param("a-value-that-is-no-text", ["good", "\ufffd"], id="a-value-that-is-no-text"),
        pytest.param("a-damaged-index", ["bad", "good"], id="a-damaged-index"),
        pytest.param("a-time-that-does-not-read", ["good"], id="a-time-that-does-not-read"),
        pytest.param("damaged-links-and-no-memories", [], id="damaged-links-and-no-memories"),
        pytest.param("not-a-database", None, id="not-a-database"),
        pytest.param("deleted", None, id="deleted"),
    ],
)
def test_an_add_back_from_a_damaged_or_deleted_kept_file(persona, kept, added):
    name = "damaged_files/20261223T000000.000000Z"
    _pair(persona, {}, [])
    _pair(persona / name, {"a": "good", "b": "bad"}, [])
    question_notice.offer(persona, "add_back", name, "why")
    database = persona / name / "memories.db"
    if kept == "a-value-that-is-no-text":
        with closing(MemoryStore(database)) as store:
            store._conn.execute("UPDATE memories SET content = CAST(X'FF' AS TEXT) WHERE id = 'b'")
            store._conn.commit()
    elif kept == "a-damaged-index":
        _break_the_index(database)
    elif kept == "a-time-that-does-not-read":
        with closing(MemoryStore(database)) as store:
            store._conn.execute("UPDATE memories SET created_at = 'garbled' WHERE id = 'b'")
            store._conn.commit()
    elif kept == "damaged-links-and-no-memories":
        with closing(MemoryStore(database)) as store:
            store._conn.execute("DELETE FROM memories")
            store._conn.commit()
        _damage(persona / name / "hebbian.db")
    elif kept == "not-a-database":
        _damage(database)
    else:
        shutil.rmtree(persona / name)
        unreadable.run_unreadable_pass(persona)
        assert _files(persona) == {}
        return

    _press(persona, "add_back", "yes", name)

    assert _contents(persona) == (added or [])
    (why,) = _info(persona)
    if added is None:  # nothing was read: the yes is not settled, and is asked again at the next start
        assert "could not be fully carried out" in why and _files(persona)[name]["state"] == question_notice.NO
    else:  # a value that no copy has is counted: a damaged time as left out (#838 B62), bad bytes as replaced (S233)
        counted = {
            "a-time-that-does-not-read": "1 memories could be read but not added",
            "a-value-that-is-no-text": "In 1 memories a damaged value was replaced",
        }
        said = counted.get(kept, "could not be read")
        assert said in why and _files(persona) == {}
