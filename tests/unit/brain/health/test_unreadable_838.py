"""#838 spec 2.3, 2.4: a saved file whose bytes cannot be read, and the one list of what each file is.

A read is made to fail at the read seams (``builtins.open``, ``io.open``, ``sqlite3``'s opener), never by ``chmod``, which Windows
ignores. The persona is synthetic.
"""

from __future__ import annotations

import ast
import builtins
import contextlib
import io
import json
import re
import sqlite3
from fnmatch import fnmatchcase
from pathlib import Path

import pytest

from brain.health import question_notice, unreadable
from brain.health.damage_note import REBUILDABLE_DATABASES
from brain.health.json_io import Recovery, read_json, read_jsonl
from brain.health.unreadable import FileClass, classify, run_unreadable_pass
from brain.utils.file_lock import file_lock
from tests.source_tree import brain_trees
from tests.unit.brain.bridge.test_supervisor_db_overhead import (
    _drive_one_maintenance_tick,
    _persona_dir,
)

OLD = b'{"v": "old"}\n'
NEW = b'{"v": "live"}\n'


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("KINDLED_HOME", str(tmp_path))
    return tmp_path


@pytest.fixture
def persona(home):
    folder = home / "personas" / "bob"
    folder.mkdir(parents=True)
    return folder


class Locked:
    """Every read open of a named file fails with PermissionError while the file holds the same inode (so a replacement reads),
    under its own name or one that starts with it (a file moved aside). The name is compared too because a file system gives a
    deleted file's inode to the next new file, such as the question notice."""

    def __init__(self, monkeypatch):
        self.files: set[tuple[int, str]] = set()
        real_open = builtins.open

        def guarded(file, mode="r", *args, **kwargs):
            if "r" in mode and "+" not in mode and not isinstance(file, int):
                with contextlib.suppress(FileNotFoundError):
                    if self.holds(Path(file)):
                        raise PermissionError(13, "locked", str(file))
            return real_open(file, mode, *args, **kwargs)

        monkeypatch.setattr(builtins, "open", guarded)
        monkeypatch.setattr(io, "open", guarded)

    def lock(self, path: Path) -> None:
        self.files.add((path.stat().st_ino, path.resolve().name))

    def unlock(self) -> None:
        self.files.clear()

    def holds(self, path: Path) -> bool:
        inode = path.stat().st_ino
        return any(inode == held and path.resolve().name.startswith(name) for held, name in self.files)


@pytest.fixture
def locked(monkeypatch):
    return Locked(monkeypatch)


def _write(path: Path, data: bytes) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def _kept(persona: Path) -> list[Path]:
    return [p for p in (persona / "damaged_files").rglob("*") if p.is_file()]


def _rows(persona: Path) -> list[dict]:
    log = persona / "heartbeats.log.jsonl"
    if not log.exists():
        return []
    return [a for line in log.read_text().splitlines() for a in json.loads(line)["anomalies"]]


@pytest.mark.parametrize(
    "name, copy, expected, action",
    [
        # data loss: never put over, however good the backup is
        ("persona_config.json", "persona_config.json.bak1", None, None),
        ("pending_writes/1.json", "pending_writes/1.json.bak1", None, None),
        ("pending_candidates.jsonl", "pending_candidates.jsonl.bak1", None, None),
        ("initiate_candidates.jsonl", None, None, None),
        ("consolidation_quarantine.jsonl", None, None, None),
        ("monologue_digest.jsonl", "monologue_digest.jsonl.bak1", None, None),
        ("pending_candidates.processing.jsonl", None, None, None),
        ("pending_candidates.settled.jsonl", None, None, None),
        # restored without asking, from the chain or the daily copy
        ("source-manifest.json", "source-manifest.json.bak1", OLD, "restored_from_bak1"),
        ("felt_time_state.json", "felt_time_state.json.bak2", OLD, "restored_from_bak2"),
        ("forgotten_memories.jsonl", "backups/forgotten_memories.jsonl", OLD, "restored_from_copy"),
        ("forgetting_state.json", "forgetting_state.json.bak1", OLD, "restored_from_bak1"),
        # no valid backup: moved aside (the restored and class C files: the table below)
        ("arcs_state.json", None, b"", "reset_to_default"),
        ("active_conversations/poison/s1.span.jsonl", None, b"", "reset_to_default"),
        ("active_conversations/s1.cursor", None, b"", "reset_to_default"),
        ("archived_conversations/s1.archived", None, b"", "reset_to_default"),
        # the engine's own files, the live process records and the judge's pointer
        ("state/emotion_state.json", "state/emotion_state.json.bak1", None, None),
        ("models/relevance_judge/current", "models/relevance_judge/current.bak1", None, None),
        ("models/relevance_judge/adapter-0/config.json", "models/relevance_judge/adapter-0/config.json.bak1", None, None),
        ("bridge.json", "bridge.json.bak1", None, None),
        ("active_conversations/s1.rolled_to", None, None, None),  # which conversation follows: nothing can rebuild it
        # in no list
        ("something_new.json", "something_new.json.bak1", None, None),
    ],
    ids=lambda v: None if isinstance(v, bytes) else str(v),
)
def test_the_pass_applies_each_files_class(persona, locked, name, copy, expected, action):
    path = _write(persona / name, NEW)
    if copy:
        _write(persona / copy, OLD)
    locked.lock(path)
    question_notice.note(path)

    offers = run_unreadable_pass(persona)

    locked.unlock()
    offered = classify(name) is FileClass.OFFER
    assert offers == ([path] if offered else [])
    if expected is None:  # left as it is, and reported
        assert path.read_bytes() == NEW
        assert _kept(persona) == []
        asked = ["replace_offered"] if copy and classify(name) is FileClass.OFFER else []
        assert [r["action"] for r in _rows(persona)] == [*asked, "alarmed_unrecoverable"]
        return
    if expected == b"":  # moved aside: the next read finds it missing
        assert not path.exists()
    else:
        assert path.read_bytes() == expected
    assert [k.read_bytes() for k in _kept(persona)] == [NEW]  # the unreadable bytes are kept
    assert [(r["kind"], r["action"]) for r in _rows(persona)] == [("io_fault", action)]
    assert question_notice.noted(persona) == []


#: The files restored without asking and the class C files (2.4), one name of each kind, and what a look does with one that
#: has no backup (B73).
NOT_OFFERED = {
    "felt_time_state.json": "moved",
    "forgotten_memories.jsonl": "moved",
    "soul_audit.jsonl": "moved",
    "soul_audit.2025.jsonl.gz": "moved",
    "initiate_audit.jsonl": "moved",
    "initiate_audit.2025.jsonl.gz": "moved",
    "initiate_d_calls.jsonl": "moved",
    "d_calibration.jsonl": "moved",
    "source-manifest.json": "moved",
    "dreams.log.jsonl": "moved",
    "emotion_growth.log.jsonl": "moved",
    "heartbeats.log.jsonl": "moved",
    "behavioral_log.jsonl": "moved",
    "learned_patterns.jsonl": "moved",
    "attunement/learned_patterns.jsonl": "moved",
    "attunement/backfill_state.json": "moved",
    "attunement/current_read.json": "moved",
    "forgetting_state.json": "moved",
    "research_log.json": "moved",
    "research_recovery_state.json": "moved",
    "soul_candidates.jsonl": "asked",  # missing, it reads as "no candidates"
    "pass2_queue.json": "left",  # its queue's own code moves it where the drain looks
}


def test_the_table_of_files_that_are_not_offered_is_whole():
    patterns = [
        pattern
        for file_class, group in unreadable.PERSONA_FILES
        if file_class in (FileClass.RESTORE, FileClass.CLASS_C)
        for pattern in group
    ]
    assert [p for p in patterns if not any(fnmatchcase(name, p) for name in NOT_OFFERED)] == []


@pytest.mark.parametrize("name, outcome", NOT_OFFERED.items(), ids=list(NOT_OFFERED))
def test_a_file_not_offered_with_no_backup(persona, locked, name, outcome):
    path = _write(persona / name, NEW)
    locked.lock(path)
    question_notice.note(path)

    run_unreadable_pass(persona)

    locked.unlock()
    if outcome == "moved":
        # the alarm log itself is there again at once: the row about it starts the new one
        assert path.exists() is (name == "heartbeats.log.jsonl")
        assert [k.read_bytes() for k in _kept(persona)] == [NEW]
        assert question_notice.noted(persona) == []
        assert question_notice.read(persona)["info"] == []  # nothing in the window
        assert [r["action"] for r in _rows(persona)] == ["reset_to_default"]
    else:
        assert path.read_bytes() == NEW and _kept(persona) == []
        state = question_notice.read(persona)["files"][name]["state"]
        assert (state == "ask") is (outcome == "asked")


@pytest.mark.parametrize(
    "name",
    [
        pattern.replace("*", "x")
        for file_class, group in unreadable.PERSONA_FILES
        if file_class is FileClass.OFFER
        for pattern in group
        if not pattern.endswith(".db")  # probed through SQLite: its own tests
    ],
)
def test_an_offered_file_with_no_backup_is_never_moved(persona, locked, name):
    path = _write(persona / name, NEW)
    locked.lock(path)
    question_notice.note(path)

    run_unreadable_pass(persona)

    locked.unlock()
    assert path.read_bytes() == NEW and _kept(persona) == []
    assert question_notice.read(persona)["files"][name]["state"] != "ask"


@pytest.mark.parametrize(
    "live",
    ["pending_candidates.jsonl", "pending_candidates.settled.jsonl", "initiate_candidates.jsonl", "pass2_queue.json"],
)
def test_a_lock_or_temp_beside_a_set_aside_queue_file_is_not_one(persona, live):
    dated = f"{live}.2026-01-02T03-04-05Z"
    for name in (dated, f"{dated}-1", f"{dated}.lock", f"{dated}.heal.lock", f"{dated}.t1-ab.new"):
        _write(persona / "damaged_files" / name, b"{}")

    assert [p.name for p in unreadable.queue_leftovers(persona / live)] == [dated, f"{dated}-1"]


@pytest.mark.parametrize(
    "name, offered",
    [("active_conversations/s1.jsonl", True), ("active_conversations/poison/s1.span.jsonl", False)],
    ids=["conversation", "rebuildable"],
)
def test_a_file_in_a_linked_folder_is_offered_or_left(persona, locked, tmp_path, name, offered):
    elsewhere = tmp_path.parent / f"{tmp_path.name}-elsewhere"
    elsewhere.mkdir()
    (persona / "active_conversations").symlink_to(elsewhere, target_is_directory=True)
    path = _write(persona / name, NEW)
    locked.lock(path)
    question_notice.note(path)

    offers = run_unreadable_pass(persona)

    locked.unlock()
    assert offers == ([path] if offered else [])
    assert path.read_bytes() == NEW and _kept(persona) == []
    assert [r["action"] for r in _rows(persona)] == ["alarmed_unrecoverable"]


@pytest.mark.parametrize("bad", [b"{", b""], ids=["unparsable", "empty"])
def test_an_invalid_backup_is_refused_for_an_older_valid_one(persona, locked, bad):
    path = _write(persona / "source-manifest.json", NEW)
    _write(persona / "source-manifest.json.bak1", bad)
    _write(persona / "source-manifest.json.bak2", OLD)
    locked.lock(path)
    question_notice.note(path)

    run_unreadable_pass(persona)

    locked.unlock()
    assert path.read_bytes() == OLD


@pytest.mark.parametrize("name", ["source-manifest.json", "arcs_state.json"], ids=["restore", "rebuild"])
def test_a_backup_that_cannot_be_read_leaves_the_file(persona, locked, name):
    path = _write(persona / name, NEW)
    bak = _write(persona / f"{name}.bak1", OLD)
    _write(persona / f"{name}.bak2", OLD)
    locked.lock(path)
    locked.lock(bak)
    question_notice.note(path)

    run_unreadable_pass(persona)

    locked.unlock()
    assert path.read_bytes() == NEW and _kept(persona) == []
    assert path in question_notice.noted(persona)


@pytest.mark.parametrize(
    "name, recover",
    [("source-manifest.json", r) for r in Recovery] + [("arcs.log.jsonl", Recovery.DEFAULT)],
    ids=lambda v: str(getattr(v, "value", v)),
)
def test_the_read_itself_changes_nothing(persona, locked, name, recover):
    path = _write(persona / name, NEW)
    _write(persona / f"{name}.bak1", OLD)
    locked.lock(path)
    with contextlib.suppress(OSError):
        if path.suffix == ".jsonl":
            read_jsonl(path, recover=recover)
        else:
            read_json(path, default=dict, recover=recover, persona_dir=persona)

    locked.unlock()
    assert path.read_bytes() == NEW and _kept(persona) == []
    assert path in question_notice.noted(persona)


def test_a_file_that_reads_again_before_the_lock_is_not_touched(persona, locked, monkeypatch):
    """Spec 2.3: the writer that makes the file good between the pass's first look and its lock wins."""
    path = _write(persona / "source-manifest.json", NEW)
    _write(persona / "source-manifest.json.bak1", OLD)
    locked.lock(path)
    question_notice.note(path)
    real_lock = unreadable.file_lock

    def lock_after_a_writer(target, **kwargs):
        if target == path:
            locked.unlock()
            path.write_bytes(b'{"v": "newest"}\n')
        return real_lock(target, **kwargs)

    monkeypatch.setattr(unreadable, "file_lock", lock_after_a_writer)

    run_unreadable_pass(persona)

    assert path.read_bytes() == b'{"v": "newest"}\n'
    assert _kept(persona) == [] and question_notice.noted(persona) == []


@pytest.mark.parametrize(
    "name, step",
    [("source-manifest.json", "_newest_valid_backup"), ("source-manifest.json", "link_aside"), ("arcs_state.json", "_newest_valid_backup")],
    ids=["before-keep", "before-replace", "before-move"],
)
def test_a_file_replaced_while_the_pass_works_is_not_overwritten(persona, locked, monkeypatch, name, step):
    """A writer that takes no lock: the stat key is checked before anything changes and again before the replace."""
    path = _write(persona / name, NEW)
    if name == "source-manifest.json":
        _write(persona / f"{name}.bak1", OLD)
    locked.lock(path)
    question_notice.note(path)
    real = getattr(unreadable, step)

    def then_a_writer(*args):
        result = real(*args)
        other = _write(persona / "incoming.tmp", b'{"v": "newest"}\n')
        other.replace(path)
        return result

    monkeypatch.setattr(unreadable, step, then_a_writer)

    run_unreadable_pass(persona)

    assert path.read_bytes() == b'{"v": "newest"}\n'


@pytest.mark.parametrize("suffix", ["", ".heal"], ids=["appender", "whole-file-save"])
def test_a_file_whose_writer_holds_its_lock_waits_for_the_next_pass(persona, locked, suffix):
    path = _write(persona / "source-manifest.json", NEW)
    _write(persona / "source-manifest.json.bak1", OLD)
    locked.lock(path)
    question_notice.note(path)

    with file_lock(path.with_name(path.name + suffix)):
        run_unreadable_pass(persona)

    locked.unlock()
    assert path.read_bytes() == NEW and path in question_notice.noted(persona)


def test_a_put_over_carries_the_backups_mode(persona, locked):
    path = _write(persona / "source-manifest.json", NEW)
    backup = _write(persona / "source-manifest.json.bak1", OLD)
    backup.chmod(0o600)
    locked.lock(path)
    question_notice.note(path)

    run_unreadable_pass(persona)

    assert path.stat().st_mode == backup.stat().st_mode


@pytest.mark.parametrize(
    "step, error",
    [("link_aside", OSError), ("save_bytes_atomic", OSError), ("_newest_valid_backup", ValueError)],
    ids=["keep", "write", "bug"],
)
def test_a_put_over_that_fails_leaves_the_file_and_the_others_go_on(persona, locked, monkeypatch, step, error):
    first = _write(persona / "felt_time_state.json", NEW)
    _write(persona / "felt_time_state.json.bak1", OLD)
    second = _write(persona / "maker_charge.json", NEW)  # sorts after the failing one; no backup: moved aside
    for path in (first, second):
        locked.lock(path)
        question_notice.note(path)

    real = getattr(unreadable, step)

    def fail(*args, **kwargs):
        if first in args:
            raise error("disk full")
        return real(*args, **kwargs)

    monkeypatch.setattr(unreadable, step, fail)

    run_unreadable_pass(persona)

    locked.unlock()
    assert first.read_bytes() == NEW
    assert not second.exists()
    assert [k.name for k in _kept(persona)] == [second.name]  # nothing kept for the file that stayed
    assert first in question_notice.noted(persona)


@pytest.mark.parametrize(
    "name, survives",
    [("tunables.toml", True), ("files/protected_identities.json", False), ("usage/background_calls.json", False)],
)
def test_files_of_no_persona(home, persona, locked, name, survives):
    path = _write(home / name, NEW)
    locked.lock(path)
    question_notice.note(path)

    offers = run_unreadable_pass(persona)

    assert path.exists() is survives
    assert offers == ([path] if survives else [])
    assert _kept(persona) == []


@pytest.mark.parametrize("error, offered", [("disk I/O error", True), ("database disk image is malformed", False)])
def test_a_database_is_probed_through_sqlite_and_never_opened_as_a_file(persona, monkeypatch, error, offered):
    path = persona / "memories.db"
    with contextlib.closing(sqlite3.connect(path)) as conn:
        conn.execute("CREATE TABLE t (x)")
    before = path.read_bytes()
    question_notice.note(path)
    cls = sqlite3.OperationalError if offered else sqlite3.DatabaseError

    def fail(_path):
        raise cls(error)

    monkeypatch.setattr(unreadable, "open_copy_source", fail)
    monkeypatch.setattr(unreadable, "open_read", lambda _p: pytest.fail("a database was opened as a plain file"))

    assert run_unreadable_pass(persona) == ([path] if offered else [])
    assert path.read_bytes() == before
    assert (path in question_notice.noted(persona)) is offered  # damage reads, and is not this pass's


def _walk_reader(persona):
    from brain.felt_time.state import load_or_recover

    load_or_recover(persona)


def _works_reader(persona):
    from brain.works.storage import read_markdown

    read_markdown(persona, "0123456789ab")


def _notes_reader(persona):
    from brain.engines.research_notes import read_notes_tail

    read_notes_tail(persona, "stars")


def _draft_reader(persona):
    from brain.initiate.draft import read_drafts_since

    read_drafts_since(persona, "2000-01-01T00:00:00Z")


def _key_reader(persona):
    from brain.kindled_link.identity import KindledIdentity

    KindledIdentity.load_or_create(persona)


def _toml_reader(persona):
    from brain.utils.toml_io import read_toml_result

    read_toml_result(persona / "persona.toml")


@pytest.mark.parametrize(
    "name, read",
    [
        ("felt_time_state.json", _walk_reader),
        ("data/works/0123456789ab.md", _works_reader),
        ("research/stars.md", _notes_reader),
        ("draft_space.md", _draft_reader),
        ("kindled_link/identity_ed25519.key", _key_reader),
        ("persona.toml", _toml_reader),
    ],
    ids=["walk", "works", "notes", "draft", "key", "toml"],
)
def test_each_reader_notes_its_fault(persona, locked, name, read):
    path = _write(persona / name, NEW)
    locked.lock(path)

    with contextlib.suppress(OSError):
        read(persona)

    assert path in question_notice.noted(persona)


# --- the one list -------------------------------------------------------------------------------------------------------------

#: File names the code spells that are not files the app saves and reads back: bundled with the app, another program's, read once
#: by the importer, never read back, or a name's tail.
NOT_SAVED = re.compile(
    r"^(nell[_-].*|default_.*|og_.*)$"
    r"|^(memories_v2\.json|memories\.json|soul_template\.json|soul\.json|hebbian_state\.json|personality\.json|emotion_blends\.json"
    r"|self_model\.json|example-voice\.md|adapter_config\.json|prompt_strings\.toml|pyproject\.toml|credentials\.toml|credentials\.tfrc\.json"
    r"|\.claude\.json|CLAUDE\.md|CLAUDE\.local\.md|migration-report\.md|embeddings\.db|k\.db|turns\.jsonl)$"
    r"|^\.(000|damaged|span)\.jsonl$"
)
#: Names whose class is a folder's pattern that takes any name, spelled with that folder here.
BELOW = {
    "daily_budget.json": "attunement/",
    "transport.jsonl": "kindled_link/",
    "emotion_state.json": "state/",
    "emotion_pending.jsonl": "state/",
}
#: Pattern ends that would take any name of their kind, so they class no spelled name.
ANY_NAME = {"*", "*.json", "*.jsonl", "*.md", "*.jsonl.gz"}
NAME = re.compile(r"^\.?[A-Za-z0-9][A-Za-z0-9_.\-]*\.(json|jsonl|md|db|toml|key)$")


def _spelled_names() -> set[str]:
    return {
        node.value
        for tree in brain_trees().values()
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and NAME.match(node.value)
    }


def _classes(name: str) -> set[FileClass]:
    """The classes of the patterns that name this file, under whatever folder."""
    if name in BELOW:
        return {classify(BELOW[name] + name)} - {None}
    return {
        file_class
        for table in (unreadable.PERSONA_FILES, unreadable.HOME_FILES)
        for file_class, patterns in table
        for end in (pattern.split("/")[-1] for pattern in patterns)
        if end not in ANY_NAME and fnmatchcase(name, end)
    }


def test_every_saved_file_name_is_on_a_list():
    """2.4: a new saved-file kind is classed once; a database is offered or on the rebuildable list."""
    window_only = {"app_config.json"}  # B33: on no list, the named exception
    assert all(classify(name, home=True) is None for name in window_only)
    names = {n for n in _spelled_names() if not NOT_SAVED.match(n) and n not in REBUILDABLE_DATABASES | window_only}
    missing = sorted(n for n in names if not (FileClass.OFFER in _classes(n) if n.endswith(".db") else _classes(n)))

    assert missing == []
    assert all(classify(name) is None for name in REBUILDABLE_DATABASES)


def test_the_maintenance_job_runs_the_pass(tmp_path, home, locked):
    persona = _persona_dir(tmp_path)
    path = _write(persona / "source-manifest.json", NEW)
    _write(persona / "source-manifest.json.bak1", OLD)
    locked.lock(path)
    question_notice.note(path)

    _drive_one_maintenance_tick(persona, throttle_grants=True)

    assert path.read_bytes() == OLD
