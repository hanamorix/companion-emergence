"""#838 S99, S5Q5: a read given a dry run's collector walks the file and its backups, writes nothing, and records a present main it could not use."""

from __future__ import annotations

import json
import threading
from pathlib import Path

import pytest

from brain.cli import offer_dry_run_repairs
from brain.emotion import persona_loader, vocabulary, vocabulary_file
from brain.health import entries
from brain.health.json_io import (
    DryRunReads,
    Recovery,
    read_json,
    read_json_result,
    read_text_result,
)
from tests.dry_run_support import DAMAGED_BYTES, folder_listing
from tests.home_support import home_is_tmp_path  # noqa: F401  (a fixture, used by name)

pytestmark = pytest.mark.usefixtures("home_is_tmp_path")

_MAIN, _BACKUP, _DEFAULT = {"v": "main"}, {"v": "backup"}, {"v": "default"}


def _setup(tmp_path: Path, state: str) -> Path:
    path = tmp_path / "thing.json"
    bak = path.with_name("thing.json.bak1")
    if state == "healthy":
        path.write_text(json.dumps(_MAIN), encoding="utf-8")
    elif state == "damaged_with_backup":
        path.write_bytes(DAMAGED_BYTES)
        bak.write_text(json.dumps(_BACKUP), encoding="utf-8")
    elif state == "damaged_no_copy":
        path.write_bytes(DAMAGED_BYTES)
    return path


# state -> (data the read returns, the copy named, or "not recorded" for a file that is not damaged)
_CASES = {
    "healthy": (_MAIN, "not recorded"),
    "damaged_with_backup": (_BACKUP, "bak1"),
    "damaged_no_copy": (_DEFAULT, None),
}


@pytest.mark.parametrize("state", list(_CASES))
def test_a_read_with_a_collector_walks_for_a_damaged_file_and_writes_nothing(state: str, tmp_path: Path) -> None:
    path = _setup(tmp_path, state)
    reads = DryRunReads(tmp_path)
    before = folder_listing(tmp_path)
    res = read_json_result(path, default=lambda: dict(_DEFAULT), recover=Recovery.HEAL, expect=dict, dry_reads=reads)
    data, copy = _CASES[state]
    assert res.data == data
    assert folder_listing(tmp_path) == before
    if copy == "not recorded":
        assert reads.damaged == ()
    else:
        (found,) = reads.damaged
        assert (found.path, found.state, found.copy) == (path, "damaged", copy)
        assert found.repair is not None


_PARTS = entries.Parts({"v": entries.Members(lambda _v: None)})

_READS = {
    "heal": lambda p, **kw: read_json_result(p, default=dict, recover=Recovery.HEAL, expect=dict, persona_dir=p.parent, **kw),
    "restore": lambda p, **kw: read_json_result(p, default=dict, recover=Recovery.RESTORE, expect=dict, persona_dir=p.parent, **kw),
    "default": lambda p, **kw: read_json_result(p, default=dict, recover=Recovery.DEFAULT, expect=dict, **kw),
    "content": lambda p, **kw: read_json_result(p, default=dict, recover=Recovery.CONTENT, expect=dict, **kw),
    "raise": lambda p, **kw: read_json_result(p, recover=Recovery.RAISE, expect=dict, **kw),
    "entries": lambda p, **kw: read_json_result(p, default=dict, recover=Recovery.HEAL, entries=_PARTS, persona_dir=p.parent, **kw),
    "entries restore": lambda p, **kw: read_json_result(p, default=dict, recover=Recovery.RESTORE, entries=_PARTS, persona_dir=p.parent, **kw),
    "text": lambda p, **kw: read_text_result(p, default=lambda: "standard", persona_dir=p.parent, **kw),
}


def _outcome(read, path: Path, **kw) -> object:
    try:
        return read(path, **kw).data
    except OSError as exc:
        folder = str(path.parent)  # the system's own words quote it, on Windows with each backslash doubled
        return (type(exc).__name__, str(exc).replace(folder, "<folder>").replace(repr(folder)[1:-1], "<folder>"))


@pytest.mark.large_grid(reason="B70: each policy takes its own way for a missing file and for an unreadable one", ids=16)
@pytest.mark.parametrize("state", ["missing", "unreadable"])
@pytest.mark.parametrize("kind", list(_READS))
def test_a_file_that_is_not_damaged_reads_in_a_dry_run_as_in_the_real_run(kind: str, state: str, tmp_path: Path) -> None:
    """B70: beside a backup holding another value, the dry read's value or error is the real read's on a copy of the folder;
    nothing is written, and only an unreadable file is recorded."""
    dry_dir, real_dir = tmp_path / "dry", tmp_path / "real"
    for folder in (dry_dir, real_dir):
        folder.mkdir()
        if state == "unreadable":
            (folder / "thing.json").mkdir()
        (folder / "thing.json.bak1").write_text(json.dumps({"v": {"a": "backup"}}), encoding="utf-8")
    reads = DryRunReads(dry_dir)
    before = folder_listing(dry_dir)

    dry = _outcome(_READS[kind], dry_dir / "thing.json", dry_reads=reads)

    assert folder_listing(dry_dir) == before
    assert dry == _outcome(_READS[kind], real_dir / "thing.json")
    assert [(f.path.name, f.state, f.repair) for f in reads.damaged] == ([("thing.json", "unreadable", None)] if state == "unreadable" else [])


def test_a_damaged_file_with_entries_takes_a_bad_entry_from_the_next_backup(tmp_path: Path, capsys) -> None:
    def text(value: object) -> None:
        if not isinstance(value, str):
            raise ValueError("not text")

    shape = entries.Parts({"items": entries.Members(text)})
    path = tmp_path / "thing.json"
    path.write_bytes(DAMAGED_BYTES)
    path.with_name("thing.json.bak1").write_text(json.dumps({"items": {"a": "new", "b": 5}}), encoding="utf-8")
    path.with_name("thing.json.bak2").write_text(json.dumps({"items": {"a": "old", "b": "old"}}), encoding="utf-8")
    reads = DryRunReads(tmp_path)
    before = folder_listing(tmp_path)

    assert read_json(path, default=dict, entries=shape, dry_reads=reads) == {"items": {"a": "new", "b": "old"}}
    assert folder_listing(tmp_path) == before
    assert [f.copy for f in reads.damaged] == ["merged"]
    offer_dry_run_repairs(reads, tmp_path, ask=False)
    assert "good entries were read together with the backups" in capsys.readouterr().err


@pytest.mark.parametrize("recover", [Recovery.CONTENT, Recovery.RAISE, Recovery.RESTORE])
def test_whatever_the_policy_the_read_walks_to_the_backup_and_records_the_damage(recover: Recovery, tmp_path: Path) -> None:
    path = _setup(tmp_path, "damaged_with_backup")
    reads = DryRunReads(tmp_path)
    assert read_json(path, default=dict, recover=recover, dry_reads=reads) == _BACKUP
    assert [f.copy for f in reads.damaged] == ["bak1"]


def test_a_yes_repairs_as_the_real_read_does_and_keeps_the_damaged_bytes_aside(tmp_path: Path) -> None:
    path = _setup(tmp_path, "damaged_with_backup")
    reads = DryRunReads(tmp_path)
    read_json(path, default=dict, recover=Recovery.HEAL, dry_reads=reads)
    ((found, result),) = reads.repair()
    assert found.path == path and not isinstance(result, OSError)
    assert json.loads(path.read_text(encoding="utf-8")) == _BACKUP
    assert [p.read_bytes() for p in (tmp_path / "damaged_files").rglob("thing.json")] == [DAMAGED_BYTES]
    assert reads.damaged == ()  # each repair runs once


def test_two_reads_of_one_file_keep_the_file_own_heal_read_for_a_yes(tmp_path: Path) -> None:
    """The raw-keys read of user_preferences.json (CONTENT, default {}) comes first, the loader's HEAL read second: a yes resets to the loader's default."""
    path = _setup(tmp_path, "damaged_no_copy")
    reads = DryRunReads(tmp_path)
    read_json(path, default=dict, recover=Recovery.CONTENT, expect=dict, dry_reads=reads)
    read_json(path, default=lambda: {"k": 1}, recover=Recovery.HEAL, expect=dict, dry_reads=reads)
    reads.repair()
    assert json.loads(path.read_text(encoding="utf-8")) == {"k": 1}


@pytest.mark.parametrize("state", ["healthy", "damaged_with_backup", "missing_no_copy"])
def test_a_text_read_with_a_collector_writes_nothing_not_even_the_default_of_a_missing_file(state: str, tmp_path: Path) -> None:
    path = tmp_path / "voice.md"
    if state == "healthy":
        path.write_text("hello\n", encoding="utf-8")
    elif state == "damaged_with_backup":
        path.write_bytes(b"bad\x00bytes")
        path.with_name("voice.md.bak1").write_text("from backup\n", encoding="utf-8")
    reads = DryRunReads(tmp_path)
    before = folder_listing(tmp_path)
    res = read_text_result(path, default=lambda: "default text", dry_reads=reads)
    assert res.data == {"healthy": "hello\n", "damaged_with_backup": "from backup\n", "missing_no_copy": "default text"}[state]
    assert folder_listing(tmp_path) == before
    assert [f.copy for f in reads.damaged] == (["bak1"] if state == "damaged_with_backup" else [])


def test_the_collector_keeps_every_file_recorded_from_many_threads(tmp_path: Path) -> None:
    reads = DryRunReads(tmp_path)
    paths = []
    for i in range(8):
        p = tmp_path / f"f{i}.json"
        p.write_bytes(DAMAGED_BYTES)
        paths.append(p)
    threads = [threading.Thread(target=read_json, args=(p,), kwargs={"default": dict, "dry_reads": reads}) for p in paths]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert sorted(f.path for f in reads.damaged) == sorted(paths)


# --------------------------------------------------------------------------------------------------
# Her vocabulary file (B6, B11 Q5)
# --------------------------------------------------------------------------------------------------


def _entry(name: str) -> dict:
    return {"name": name, "description": "d", "category": "persona_extension", "decay_half_life_days": 5.0}


@pytest.fixture
def vocab(tmp_path: Path):
    vocabulary.clear_file_copy()
    path = tmp_path / "emotion_vocabulary.json"
    path.write_text(json.dumps({"version": 1, "emotions": [_entry("from backup zz")]}), encoding="utf-8")
    path.with_name(path.name + ".bak1").write_bytes(path.read_bytes())
    path.write_bytes(DAMAGED_BYTES)
    yield path
    vocabulary.clear_file_copy()


@pytest.mark.parametrize("how", ["first load", "reload"])
def test_a_process_that_is_not_the_owner_hands_a_damaged_vocabulary_file_to_the_repair(how: str, vocab: Path, tmp_path: Path) -> None:
    vocabulary.set_bridge_owner(False)
    if how == "reload":
        vocab.write_text(json.dumps({"version": 1, "emotions": [_entry("held zz")]}), encoding="utf-8")
        persona_loader.load_persona_vocabulary(vocab, read_only=True)
        vocab.write_bytes(DAMAGED_BYTES)  # the backup holds the other name
        assert vocabulary.get("from backup zz") is not None  # the read after the file changed reloads, and the reload repairs
    else:
        persona_loader.load_persona_vocabulary(vocab, read_only=True)
    assert [e["name"] for e in json.loads(vocab.read_text(encoding="utf-8"))["emotions"]] == ["from backup zz"]
    assert vocabulary.get("from backup zz") is not None


def test_a_dry_run_reads_a_damaged_vocabulary_by_the_walk_and_a_yes_repairs_it_through_the_accessor(vocab: Path, tmp_path: Path) -> None:
    vocabulary.set_bridge_owner(False)
    reads = DryRunReads(tmp_path)
    before = folder_listing(tmp_path)
    persona_loader.adopt_copy(vocab, dry_reads=reads)
    vocabulary.follow_file()
    assert folder_listing(tmp_path) == before
    assert vocabulary.get("from backup zz") is not None  # the registry holds the walk's copy
    assert [(f.path, f.copy) for f in reads.damaged] == [(vocab, "bak1")]
    main_key = vocab.stat()
    assert vocabulary.copy_matches(vocab, (main_key.st_ino, main_key.st_mtime_ns, main_key.st_size))  # the key noted is the main's, not the backup's
    ((_found, result),) = reads.repair()
    assert not isinstance(result, OSError)
    assert [e["name"] for e in json.loads(vocab.read_text(encoding="utf-8"))["emotions"]] == ["from backup zz"]
    assert [p.read_bytes() for p in (tmp_path / "damaged_files").rglob(vocab.name)] == [DAMAGED_BYTES]
    assert vocabulary_file.read(vocab, recover=Recovery.RAISE).data["emotions"]  # valid now
