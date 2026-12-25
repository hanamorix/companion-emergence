"""#838 spec 6.5, build answer B29: the question notice, the answer files and the replace offer. The persona is synthetic."""

from __future__ import annotations

import hashlib
import json
import threading
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from brain import cli, dev_constants
from brain.bridge import daemon, runner, state_file, stop_everything
from brain.bridge import supervisor as supervisor_module
from brain.forgetting import SoulExemptionsUnavailableError, _load_soul_linked_ids
from brain.health import damage_note, db_copy, question_notice, unreadable
from brain.health.backup_zip import add_to_zip
from brain.health.damage_note import noted_databases, write_note_once
from brain.health.unreadable import answer_requests, run_unreadable_pass, start_look
from brain.memory.hebbian import HebbianMatrix
from brain.memory.store import MemoryStore
from brain.utils.file_lock import file_lock
from brain.utils.time import iso_utc
from tests.unit.brain.bridge.test_supervisor_db_overhead import _drive_one_maintenance_tick
from tests.unit.brain.health.test_unreadable_838 import Locked, _kept, _rows, _write

LIVE = b'{"v": "live"}\n'
GOOD = b'{"v": "good"}\n'
BLOB = b"the upload"
BLOB_NAME = hashlib.sha256(BLOB).hexdigest()


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("KINDLED_HOME", str(tmp_path))
    return tmp_path


@pytest.fixture
def persona(home):
    folder = home / "personas" / "bob"
    folder.mkdir(parents=True)
    return folder


@pytest.fixture
def locked(monkeypatch):
    return Locked(monkeypatch)


def _state(persona: Path, name: str) -> str | None:
    return question_notice.read(persona)["files"].get(name, {}).get("state")


def _answer(persona: Path, answer: str, *files: str, stamp: int = 1, question: str = "replace") -> Path:
    path = persona / f"question_request_{stamp:013d}.json"
    path.write_text(json.dumps({"question": question, "answer": answer, "files": list(files)}), encoding="utf-8")
    return path


def _requests(persona: Path) -> list[str]:
    return sorted(p.name for p in persona.glob("question_request*.json"))


def _unreadable(persona: Path, locked: Locked, name: str, data: bytes = LIVE) -> Path:
    path = _write(persona / name, data)
    locked.lock(path)
    question_notice.note(path)
    return path


def _asked(persona: Path, locked: Locked, name: str = "persona_config.json", good: bytes = GOOD) -> Path:
    _write(persona / f"{name}.bak1", good)
    path = _unreadable(persona, locked, name)
    run_unreadable_pass(persona)
    assert _state(persona, name) == "ask"
    return path


def _zip(persona: Path, zip_name: str, member: str, data: bytes) -> None:
    (persona / "backups").mkdir(exist_ok=True)
    add_to_zip(persona / "backups" / zip_name, [(member, lambda: data)])


@pytest.mark.parametrize(
    "name, place, copy, offered",
    [
        ("persona_config.json", "persona_config.json.bak1", GOOD, True),
        ("persona_config.json", "persona_config.json.bak1", b"{", False),
        ("voice.md", "voice.md.bak2", b"my voice", True),
        ("voice.md", "voice.md.bak1", b"nul\x00", False),
        ("voice.md", "voice.md.bak1", b"\xff\xfe", False),
        ("consolidation_archive.jsonl", "backups/consolidation_archive.jsonl", GOOD, True),
        ("active_conversations/s1.jsonl", "backups/active_conversations/s1.jsonl", GOOD, True),
        ("active_conversations/s1.jsonl", "zip:conversations.zip", GOOD, True),
        ("archived_conversations/s1.jsonl", "zip:conversations.zip", b"{\n", False),
        (f"files/{BLOB_NAME}", "zip:uploads.zip", BLOB, True),
        (f"images/{BLOB_NAME}.png", "zip:uploads.zip", b"other bytes", False),
        ("interests.json", None, None, False),
        ("forgetting_state.json.unknown", None, None, False),
    ],
    ids=lambda v: str(v)[:30] if not isinstance(v, bytes) else v[:6].hex(),
)
def test_only_a_file_with_a_valid_backup_is_asked_about_and_a_yes_puts_it_back(persona, locked, name, place, copy, offered):
    path = _write(persona / name, LIVE)
    if place and place.startswith("zip:"):
        _zip(persona, place.removeprefix("zip:"), name, copy)
    elif place:
        _write(persona / place, copy)
    locked.lock(path)
    question_notice.note(path)

    run_unreadable_pass(persona)
    assert (_state(persona, name) == "ask") is offered
    assert _kept(persona) == []  # nothing without a yes
    _answer(persona, "yes", name)
    answer_requests(persona)

    if offered:
        assert path.read_bytes() == copy
        assert [p.name for p in _kept(persona)] == [path.name]  # the unreadable file, kept
        assert _state(persona, name) is None
        actions = [row["action"] for row in _rows(persona)]
        assert "replace_offered" in actions and "replace_answered" in actions
    else:
        assert locked.holds(path) and _kept(persona) == []
    assert _requests(persona) == []


@pytest.mark.parametrize("case", ["no answer", "no", "reads again", "not asked", "other question", "malformed"])
def test_nothing_is_replaced_without_a_yes_for_a_question(persona, locked, case):
    path = _asked(persona, locked)
    if case == "no":
        _answer(persona, "no", "persona_config.json")
    elif case == "reads again":
        _answer(persona, "yes", "persona_config.json")
        locked.unlock()
    elif case == "not asked":  # found once only, though it has a backup and could be replaced
        _write(persona / "interests.json.bak1", GOOD)
        path = _unreadable(persona, locked, "interests.json")
        _answer(persona, "yes", "interests.json", "voice.md", "../bob/persona_config.json")
    elif case == "other question":
        _answer(persona, "yes", "persona_config.json", question="salvage")
    elif case == "malformed":
        (persona / "question_request_0000000000001.json").write_text("{", encoding="utf-8")

    answer_requests(persona)
    locked.unlock()

    assert path.read_bytes() == LIVE and _kept(persona) == []
    assert (persona / "persona_config.json").read_bytes() == LIVE
    assert _state(persona, "persona_config.json") == {"no": "no", "reads again": None}.get(case, "ask")
    assert _requests(persona) == (["question_request_0000000000001.json"] if case == "other question" else [])


def test_the_last_answer_for_a_file_wins_and_one_read_twice_does_no_harm(persona, locked):
    path = _asked(persona, locked)
    _answer(persona, "yes", "persona_config.json", stamp=1)
    _answer(persona, "no", "persona_config.json", stamp=2)
    answer_requests(persona)
    assert locked.holds(path) and _state(persona, "persona_config.json") == "no"

    run_unreadable_pass(persona, at_start=True)
    for _ in range(2):
        _answer(persona, "yes", "persona_config.json")
        answer_requests(persona)
    assert path.read_bytes() == GOOD and len(_kept(persona)) == 1


def test_an_app_killed_between_two_files_carries_the_answer_out_at_the_next_start(persona, locked):
    first = _asked(persona, locked, "interests.json")
    second = _asked(persona, locked, "persona_config.json")
    _answer(persona, "yes", "interests.json", "persona_config.json")
    real = unreadable.save_bytes_atomic

    def killed(target, *args, **kwargs):
        if target == second:
            raise KeyboardInterrupt
        return real(target, *args, **kwargs)

    with patch.object(unreadable, "save_bytes_atomic", killed), pytest.raises(KeyboardInterrupt):
        answer_requests(persona)
    assert first.read_bytes() == GOOD and locked.holds(second)
    assert _requests(persona) and _state(persona, "persona_config.json") == "ask"

    run_unreadable_pass(persona, at_start=True)
    assert second.read_bytes() == GOOD and _requests(persona) == []


def test_a_yes_that_fails_stays_no_for_that_start_and_tells_the_user_until_closed(persona, locked):
    path = _asked(persona, locked)
    (persona / "persona_config.json.bak1").unlink()
    _answer(persona, "yes", "persona_config.json")

    run_unreadable_pass(persona, at_start=True)

    assert locked.holds(path) and _state(persona, "persona_config.json") == "no"
    [info] = question_notice.read(persona)["info"]
    assert info["file"] == "persona_config.json" and info["why"]
    _answer(persona, "close", "persona_config.json")
    answer_requests(persona)
    assert question_notice.read(persona)["info"] == []


@pytest.mark.parametrize("case", ["locked by a writer", "raises", "changes meanwhile"])
def test_a_yes_that_cannot_be_carried_out_holds_nothing_else_up(persona, locked, monkeypatch, case):
    stuck = _asked(persona, locked, "interests.json")
    other = _asked(persona, locked, "persona_config.json")
    _answer(persona, "yes", "interests.json", "persona_config.json")
    monkeypatch.setattr(dev_constants, "SETTINGS_FILE_LOCK_WAIT_S", 0.2)
    real_link = unreadable.link_aside

    def link(path, *args):
        if path == stuck:
            if case == "raises":
                raise RuntimeError("boom")
            stuck.write_bytes(LIVE + b" ")  # another writer, after the first look at the file
        return real_link(path, *args)

    if case != "locked by a writer":
        monkeypatch.setattr(unreadable, "link_aside", link)
        answer_requests(persona)
    else:
        with file_lock(stuck):
            answer_requests(persona)

    assert other.read_bytes() == GOOD and _requests(persona) == []
    assert _state(persona, "interests.json") == "no"
    assert [entry["file"] for entry in question_notice.read(persona)["info"]] == ["interests.json"]


@pytest.mark.parametrize("case", ["another database is noted", "the note cannot be written"])
def test_a_yes_the_damage_note_cannot_take_counts_as_no(persona, monkeypatch, case):
    _pair(persona, monkeypatch)
    run_unreadable_pass(persona)
    _answer(persona, "yes", "memories.db")
    stops: list[object] = []
    monkeypatch.setattr(stop_everything, "stop_for_damage", lambda *a: stops.append(a))

    def full_disk(*_args):
        raise OSError("disk full")

    if case == "another database is noted":
        write_note_once(persona, ["works.db"], "test")
    else:
        monkeypatch.setattr(damage_note, "write_note_once", full_disk)

    answer_requests(persona)

    assert stops == [] and _requests(persona) == []
    assert _state(persona, "memories.db") == "no"
    assert [entry["file"] for entry in question_notice.read(persona)["info"]] == ["memories.db"]


def test_a_file_behind_a_linked_folder_is_not_asked_about_though_it_has_a_backup(persona, locked, tmp_path):
    elsewhere = tmp_path.parent / f"{tmp_path.name}-elsewhere"
    elsewhere.mkdir()
    (persona / "active_conversations").symlink_to(elsewhere, target_is_directory=True)
    _write(persona / "backups" / "active_conversations" / "s1.jsonl", GOOD)
    _unreadable(persona, locked, "active_conversations/s1.jsonl")

    run_unreadable_pass(persona)

    assert _state(persona, "active_conversations/s1.jsonl") == "found_once"


def test_a_dry_run_command_notes_nothing(persona, monkeypatch):
    monkeypatch.setattr(cli, "offer_dry_run_repairs", lambda *_a, **_k: None)

    def handler(_args):
        question_notice.note(persona / "voice.md")
        return 0

    assert cli._offers_repair(handler)(SimpleNamespace(dry_run=True, persona="bob")) == 0
    assert list(persona.iterdir()) == []


def test_a_no_is_asked_again_at_a_start_and_a_gone_file_leaves(persona, locked):
    path = _asked(persona, locked)
    _answer(persona, "no", "persona_config.json")
    run_unreadable_pass(persona)
    assert _state(persona, "persona_config.json") == "no"  # a maintenance look leaves it

    run_unreadable_pass(persona, at_start=True)
    assert _state(persona, "persona_config.json") == "ask"

    path.unlink()
    run_unreadable_pass(persona, at_start=True)
    assert question_notice.read(persona)["files"] == {}


@pytest.mark.parametrize("name", ["persona_config.json", "arcs_state.json", "forgetting_state.json"])
def test_a_failed_read_is_found_once_on_disk_and_a_start_only_asks(persona, locked, name):
    _write(persona / f"{name}.bak1", GOOD)
    path = _unreadable(persona, locked, name)
    assert json.loads((persona / "questions.json").read_text())["files"][name]["state"] == "found_once"

    run_unreadable_pass(persona, at_start=True)

    # the data-loss file becomes a question; the others wait for a maintenance pass
    assert _state(persona, name) == ("ask" if name == "persona_config.json" else "found_once")
    assert locked.holds(path) and _kept(persona) == []


def test_a_finder_that_meets_a_listed_file_changes_nothing(persona, locked):
    _asked(persona, locked)
    _answer(persona, "no", "persona_config.json")
    answer_requests(persona)
    before = (persona / "questions.json").read_bytes()
    question_notice.note(persona / "persona_config.json")
    assert (persona / "questions.json").read_bytes() == before


def test_two_writers_at_once_lose_nothing_and_a_dry_run_notes_nothing(persona):
    names = [f"research/{i}.md" for i in range(40)]
    threads = [
        threading.Thread(target=lambda part: [question_notice.note(persona / n) for n in part], args=(names[i::2],))
        for i in range(2)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)
    with question_notice.muted():
        question_notice.note(persona / "voice.md")

    assert sorted(question_notice.read(persona)["files"]) == sorted(names)


def test_a_home_file_is_listed_in_the_homes_notice_and_never_asked_about(persona, home, locked):
    path = _write(home / "tunables.json", LIVE)
    _write(home / "tunables.json.bak1", GOOD)
    locked.lock(path)
    question_notice.note(path)

    assert run_unreadable_pass(persona) == [path]
    assert question_notice.read(home)["files"]["tunables.json"]["state"] == "found_once"


@pytest.mark.parametrize("name", ["persona_config.json", "source-manifest.json", "arcs_state.json"])
def test_a_single_linked_file_is_only_reported(persona, locked, tmp_path, name):
    """B33: asked about, restored or rebuilt without asking, a link is left as the user made it."""
    target = _write(tmp_path.parent / f"{tmp_path.name}-{name}", LIVE)
    (persona / name).symlink_to(target)
    _write(persona / f"{name}.bak1", GOOD)
    locked.lock(target)
    question_notice.note(persona / name)

    for at_start in (False, True):
        run_unreadable_pass(persona, at_start=at_start)

    assert (persona / name).is_symlink() and locked.holds(target) and _state(persona, name) == "found_once"
    assert (persona / "heartbeats.log.jsonl").exists()


SOUL = "soul_candidates.jsonl"
CANDIDATE = b'{"memory_id": "m1", "status": "pending"}\n'


def _held_back(persona: Path) -> bool:
    """Whether forgetting is paused because it cannot tell which memories the soul list protects."""
    try:
        _load_soul_linked_ids(persona)
    except SoulExemptionsUnavailableError:
        return True
    return False


def test_the_soul_list_with_no_backup_is_moved_only_on_a_yes(persona, locked):
    """B73: asked at each start; a no and a press not yet carried out change nothing; the memory it names is not let go."""
    path = _unreadable(persona, locked, SOUL, CANDIDATE)

    run_unreadable_pass(persona, at_start=True)
    assert _state(persona, SOUL) == "ask"
    run_unreadable_pass(persona)
    _answer(persona, "no", SOUL)
    run_unreadable_pass(persona)
    assert _state(persona, SOUL) == "no" and locked.holds(path) and _kept(persona) == [] and _held_back(persona)

    run_unreadable_pass(persona, at_start=True)
    assert _state(persona, SOUL) == "ask"
    _answer(persona, "yes", SOUL, stamp=2)  # the app stops here: the next start carries it out
    assert path.exists() and _held_back(persona)
    run_unreadable_pass(persona, at_start=True)

    assert not path.exists() and [k.name for k in _kept(persona)] == [SOUL]
    assert _state(persona, SOUL) is None and _requests(persona) == [] and not _held_back(persona)
    assert "reset_to_default" in [row["action"] for row in _rows(persona)]


@pytest.mark.parametrize("case", ["a backup", "a backup that cannot be read", "linked", "linked after the question"])
def test_the_soul_list_is_not_asked_about_or_moved(persona, locked, tmp_path, case):
    path = _write(persona / SOUL, CANDIDATE)
    if case.startswith("a backup"):
        _write(persona / f"{SOUL}.bak1", CANDIDATE)
        if case == "a backup that cannot be read":
            locked.lock(persona / f"{SOUL}.bak1")
    target = _write(tmp_path.parent / f"{tmp_path.name}-soul", CANDIDATE)
    if case == "linked":
        path.unlink()
        path.symlink_to(target)
    locked.lock(path)
    question_notice.note(path)

    run_unreadable_pass(persona, at_start=True)

    if case == "linked after the question":
        assert _state(persona, SOUL) == "ask"
        _answer(persona, "yes", SOUL)
        path.unlink()
        path.symlink_to(target)
        locked.lock(target)
        answer_requests(persona)
        assert path.is_symlink() and locked.holds(target) and _kept(persona) == []
    else:
        assert _state(persona, SOUL) == "found_once" and path.exists() and _kept(persona) == []


def test_a_single_linked_queue_file_is_not_moved_aside(persona, locked, tmp_path):
    target = _write(tmp_path.parent / f"{tmp_path.name}-queue", LIVE)
    queue = persona / "pending_candidates.jsonl"
    queue.symlink_to(target)
    locked.lock(target)

    assert unreadable.move_queue_aside(persona, [queue]) is False
    assert queue.is_symlink() and not (persona / dev_constants.DAMAGED_FILES_DIRNAME).exists()


def test_a_persona_folder_reached_through_a_link_is_no_linked_file(home, locked, tmp_path):
    elsewhere = tmp_path.parent / f"{tmp_path.name}-bob"
    elsewhere.mkdir()
    (home / "personas").mkdir()
    persona = home / "personas" / "bob"
    persona.symlink_to(elsewhere, target_is_directory=True)

    _asked(persona, locked)


# -- databases ---------------------------------------------------------------------------------------------------------------


def _pair(persona: Path, monkeypatch) -> list[Path]:
    """The two databases of the pair with their copies, both reading as unreadable."""
    MemoryStore(persona / "memories.db").close()
    HebbianMatrix(persona / "hebbian.db").close()
    assert db_copy.copy_databases(persona)
    pair = [persona / "memories.db", persona / "hebbian.db"]
    monkeypatch.setattr(unreadable, "_database_fault", lambda path: OSError("disk I/O error"))
    for path in pair:
        question_notice.note(path)
    return pair


@pytest.mark.parametrize("at_start", [False, True], ids=["running", "start"])
def test_a_yes_for_one_database_of_the_pair_writes_the_note_for_both_last(persona, locked, monkeypatch, at_start):
    other = _asked(persona, locked)
    _pair(persona, monkeypatch)
    run_unreadable_pass(persona)
    assert (_state(persona, "memories.db"), _state(persona, "hebbian.db")) == ("ask", "ask")
    stops: list[tuple] = []

    def stop(folder, names, finder):
        stops.append((names, other.read_bytes(), _requests(persona), _state(persona, "memories.db")))

    monkeypatch.setattr(stop_everything, "stop_for_damage", stop)
    _answer(persona, "yes", "memories.db", "persona_config.json")

    run_unreadable_pass(persona, at_start=at_start)

    assert noted_databases(persona) == ["hebbian.db", "memories.db"]
    assert other.read_bytes() == GOOD
    assert question_notice.read(persona)["files"] == {}  # the noted databases are not asked about
    # the running bridge stops only after the other files, the entries and the answer are done; a start does not stop here
    expected = [] if at_start else [(["hebbian.db", "memories.db"], GOOD, [], None)]
    assert stops == expected


@pytest.mark.parametrize("spoil", ["record", "copy"])
def test_a_pair_without_matching_copies_is_not_asked_about(persona, monkeypatch, spoil):
    _pair(persona, monkeypatch)
    if spoil == "record":
        (persona / "db_pair_copy.json").write_text("{}", encoding="utf-8")
    else:
        (persona / "hebbian.db.bak1").write_bytes(b"not a database")

    run_unreadable_pass(persona)

    assert _state(persona, "memories.db") == "found_once"
    _answer(persona, "yes", "memories.db")
    answer_requests(persona)
    assert noted_databases(persona) == []


def test_a_database_another_program_only_holds_is_not_unreadable(persona):
    import sqlite3

    path = persona / "crystallizations.db"
    holder = sqlite3.connect(path, isolation_level=None)
    holder.execute("CREATE TABLE t(x)")
    holder.execute("BEGIN EXCLUSIVE")
    try:
        with patch.object(unreadable, "open_copy_source", lambda p: sqlite3.connect(p, timeout=0)):
            assert unreadable.read_fault(path) is None
    finally:
        holder.close()


# -- the start: one look, before anything reads -------------------------------------------------------------------------------


@pytest.mark.parametrize("age_s, looks", [(0, False), (3600, True)])
def test_the_mark_of_a_start_command_is_used_once_and_only_while_fresh(persona, age_s, looks):
    stamp = iso_utc(datetime.now(UTC) - timedelta(seconds=age_s))
    question_notice.update(persona, lambda data: data.__setitem__("looked_at", stamp))

    assert start_look(persona, marked_within_s=50) is looks
    assert start_look(persona, marked_within_s=50) is True


@pytest.mark.parametrize("entry", ["start", "run", "runner"])
def test_every_start_looks_before_it_reads_the_kindled_files(persona, monkeypatch, entry):
    calls: list[str] = []
    monkeypatch.setattr(unreadable, "run_unreadable_pass", lambda folder, **kw: calls.append(f"look {kw['at_start']}"))
    monkeypatch.setattr(daemon, "_rebuild_needed", lambda *a: calls.append("rebuild check") or False)
    monkeypatch.setattr(runner, "run_bridge_foreground", lambda *a, **kw: calls.append("bridge") or 0)
    monkeypatch.setattr(state_file, "is_running", lambda folder: False)
    monkeypatch.setattr(daemon, "_service_installed", lambda name: False)
    monkeypatch.setattr(daemon, "spawn_detached", lambda *a: calls.append("spawn") or 4242)
    monkeypatch.setattr(daemon, "_await_readiness", lambda *a: 0)
    args = SimpleNamespace(persona="bob", idle_shutdown=0, client_origin="cli")

    if entry == "start":
        assert daemon.cmd_start(args) == 0
        assert calls == ["look True", "rebuild check", "spawn"]
        assert start_look(persona, marked_within_s=50) is False  # the bridge it spawned does not look again
    elif entry == "run":
        assert daemon.cmd_run(args) == 0
        assert calls == ["look True", "rebuild check", "bridge"]
    else:
        assert runner.main(["--persona-dir", str(persona)]) == 0
        assert calls == ["look True", "bridge"]


@pytest.mark.parametrize("entry, code", [("start", 2), ("run", 0), ("runner", 0)])
def test_a_yes_for_a_database_stops_the_same_start_and_starts_the_repair(
    persona, monkeypatch, _no_real_stop, entry, code
):
    _pair(persona, monkeypatch)
    run_unreadable_pass(persona)
    _answer(persona, "yes", "memories.db")
    calls: list[str] = []
    monkeypatch.setattr(daemon, "_rebuild_needed", lambda *a: calls.append("rebuild check") or False)
    monkeypatch.setattr(runner, "run_bridge_foreground", lambda *a, **kw: calls.append("bridge") or 0)
    monkeypatch.setattr(state_file, "is_running", lambda folder: False)
    monkeypatch.setattr(daemon, "_service_installed", lambda name: False)
    monkeypatch.setattr(daemon, "spawn_detached", lambda *a: calls.append("spawn") or 4242)
    args = SimpleNamespace(persona="bob", idle_shutdown=0, client_origin="cli")
    starts = {
        "start": lambda: daemon.cmd_start(args),
        "run": lambda: daemon.cmd_run(args),
        "runner": lambda: runner.main(["--persona-dir", str(persona)]),
    }

    assert starts[entry]() == code

    assert noted_databases(persona) == ["hebbian.db", "memories.db"]
    assert [call[:2] for call in _no_real_stop] == [("spawn", persona)]  # the repair, and no process ended
    assert calls == []  # nothing is read and no bridge is started after the note
    assert _requests(persona) == []


def test_the_bridge_runner_that_finds_a_note_looks_at_nothing(persona, monkeypatch, _no_real_stop):
    from brain.health import damage_note

    damage_note.write_note(persona, ["works.db"], "test")
    monkeypatch.setattr(unreadable, "start_look", lambda *a, **kw: pytest.fail("looked"))

    assert runner.main(["--persona-dir", str(persona)]) == 0


def test_a_held_start_lock_leaves_the_look_to_its_holder(persona, monkeypatch):
    monkeypatch.setattr(unreadable, "run_unreadable_pass", lambda *a, **kw: pytest.fail("looked"))
    fd = daemon.acquire_lock(persona)
    try:
        assert daemon._look_before_start(persona) is None
    finally:
        daemon.release_lock(persona, fd)


def test_a_replacement_waits_for_the_files_writers(persona, locked):
    path = _asked(persona, locked)
    _answer(persona, "yes", "persona_config.json")
    worker = threading.Thread(target=answer_requests, args=(persona,))
    with file_lock(path):
        worker.start()
        worker.join(timeout=0.3)
        assert worker.is_alive()
    worker.join(timeout=30)
    assert path.read_bytes() == GOOD


def test_the_supervisor_loop_carries_out_answers_each_pass(persona):
    seen: list[Path] = []
    with patch.object(supervisor_module, "answer_requests", seen.append):
        _drive_one_maintenance_tick(persona, throttle_grants=True)
    assert seen == [persona]
