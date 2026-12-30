"""#803 step 16 (VC1) and #838 step 6: the damaged-file repair of her vocabulary goes through the accessor.

Any process repairs a damaged `emotion_vocabulary.json` through `vocabulary_file.repair`: json_io's heal run whole under the vocabulary
file's own lock, ending with the copy matching the repaired file. `walk_persona` does it before any other reader, so the walk reports what
was done, and reports a file it cannot read or repair. All personas here are tmp directories with synthetic entries.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
from pathlib import Path

import pytest

from brain import dev_constants
from brain.cli import main
from brain.emotion import persona_loader, vocab_heal_marker, vocabulary, vocabulary_file
from brain.emotion.vocabulary import Emotion
from brain.growth import scheduler
from brain.health import json_io
from brain.health.walker import walk_persona
from brain.memory.hebbian import HebbianMatrix
from brain.memory.store import Memory, MemoryStore
from brain.utils import file_lock, file_ops
from tests.home_support import home_is_tmp_path  # noqa: F401  (a fixture, used by name)

pytestmark = pytest.mark.usefixtures("home_is_tmp_path")  # a heal applies 5.1's root order: the test's files are under the data home

VOCAB = "emotion_vocabulary.json"


def _entry(name: str, description: str = "her own words") -> dict:
    return {"name": name, "description": description, "category": "persona_extension", "decay_half_life_days": 6.0, "intensity_clamp": 10.0}


def _write_file(path: Path, entries: list[dict]) -> None:
    path.write_text(json.dumps({"version": 1, "emotions": entries}), encoding="utf-8")


def _register(name: str) -> None:
    vocabulary.register(Emotion(name, "registered by hand", "persona_extension", 6.0))


def _in_registry(name: str) -> bool:
    """Registry membership with the check off, so a lazy reload by the read itself cannot answer for the repair."""
    with vocabulary.suspended():
        return vocabulary.get(name) is not None


@pytest.fixture
def persona(tmp_path: Path) -> Path:
    persona_dir = tmp_path / "personas" / "testpersona"
    persona_dir.mkdir(parents=True)
    MemoryStore(db_path=persona_dir / "memories.db").close()
    HebbianMatrix(db_path=persona_dir / "hebbian.db").close()
    return persona_dir


@pytest.fixture
def path(persona: Path) -> Path:
    return persona / VOCAB


@pytest.fixture
def owner() -> None:
    vocabulary.set_bridge_owner(True)  # the autouse registry fixture puts the flag back


# ----------------------------------------------------------------------------------------------------------------
# Criterion 1: a repair through the accessor updates the copy
# ----------------------------------------------------------------------------------------------------------------


def test_a_reset_to_the_default_drops_the_entries_the_copy_held(path, owner):
    _register("only in the copy")
    path.write_text("{ not json", encoding="utf-8")
    res = vocabulary_file.read(path)  # the HEAL default
    assert res.anomaly is not None and res.anomaly.action == "reset_to_default"
    assert not _in_registry("only in the copy")  # the copy follows the repaired file: an empty one


def test_a_restore_from_a_backup_gives_the_copy_the_backups_entries(path, owner):
    _register("only in the copy")
    _write_file(path.with_name(VOCAB + ".bak1"), [_entry("from the backup")])
    path.write_text("{ not json", encoding="utf-8")
    res = vocabulary_file.read(path)
    assert res.anomaly is not None and res.anomaly.action.startswith("restored_from_bak")
    assert _in_registry("from the backup")
    assert not _in_registry("only in the copy")


def test_the_repair_leaves_a_followed_copy_matching_the_repaired_file(path, owner):
    _write_file(path, [_entry("kept one")])
    persona_loader.load_persona_vocabulary(path)
    path.write_text("{ not json", encoding="utf-8")
    vocabulary_file.read(path)
    # no read of the copy has happened: the key the repair noted is the key of the file it left
    assert vocabulary.copy_matches(path, file_ops.stat_path(path).key)
    assert not _in_registry("kept one")


def test_the_growth_schedulers_read_repairs_through_the_accessor(path, persona, owner):
    _register("only in the copy")
    path.write_text("{ not json", encoding="utf-8")
    names, anomaly = scheduler._read_current_vocabulary_names(persona)
    assert anomaly is not None and anomaly.action == "reset_to_default"
    assert "only_in_the_copy" not in names
    assert not _in_registry("only in the copy")


def test_walk_persona_in_the_bridge_repairs_through_the_accessor(path, persona, owner):
    _register("only in the copy")
    path.write_text("{ not json", encoding="utf-8")
    anomalies = walk_persona(persona)
    vocab = [a for a in anomalies if a.file == VOCAB]
    assert len(vocab) == 1 and vocab[0].action == "reset_to_default"
    assert not _in_registry("only in the copy")
    assert json.loads(path.read_text(encoding="utf-8")) == {"version": 1, "emotions": []}


def test_a_repair_deletes_the_heal_marker_and_a_healthy_read_keeps_it(path, persona, owner):
    """#784 A4 item 2: a repaired file can have lost names her memories use, so the repair deletes the final heal's marker and the next
    store-carrying load heals again. A healthy file is not repaired and keeps the marker."""
    _write_file(path, [_entry("kept one")])
    vocab_heal_marker.mark_healed(path, 0)
    walk_persona(persona)
    assert vocab_heal_marker.is_healed(path)

    path.write_text("{ not json", encoding="utf-8")
    walk_persona(persona)
    assert not vocab_heal_marker.is_healed(path)


def test_the_loaders_heal_branch_leaves_the_copy_matching_the_repaired_file(path, owner):
    _write_file(path, [_entry("kept one")])
    persona_loader.load_persona_vocabulary(path)
    path.write_text("{ not json", encoding="utf-8")
    _count, anomaly = persona_loader.load_persona_vocabulary_with_anomaly(path)
    assert anomaly is not None and anomaly.action == "reset_to_default"
    assert not _in_registry("kept one")
    assert vocabulary.copy_matches(path, file_ops.stat_path(path).key)


# ----------------------------------------------------------------------------------------------------------------
# #838 step 6: the walk repairs in any process and says what it did
# ----------------------------------------------------------------------------------------------------------------

_DAMAGE = [
    pytest.param(b"", id="empty"),
    pytest.param(b"{ not json", id="malformed"),
    pytest.param(b"\xff\xfe\x00bad", id="encoding"),
    pytest.param(b"[1, 2]", id="schema-not-a-dict"),
    pytest.param(b'{"version": 1, "emotions": 3}', id="schema-no-list"),
]


@pytest.mark.parametrize("damaged", _DAMAGE)
def test_the_walk_of_a_process_that_is_not_the_owner_repairs_and_reports_the_damage(persona, path, damaged):
    """The walk reads her vocabulary before the reflex-arc load, whose own lookup would repair it unreported."""
    assert not vocabulary.is_bridge_owner()
    path.write_bytes(damaged)
    # a file that parses but lacks the list keeps the rest and gets an empty list: a repair, not a reset
    action = "entries_left_out" if damaged.startswith(b'{"version"') else "reset_to_default"
    assert [a.action for a in walk_persona(persona) if a.file == VOCAB] == [action]
    assert json.loads(path.read_text(encoding="utf-8")) == {"version": 1, "emotions": []}


@pytest.mark.parametrize(("backup", "action"), [(True, "restored_from_bak1"), (False, "reset_to_default")], ids=["backup", "none"])
def test_nell_health_check_names_a_damaged_vocabulary_file_with_what_was_done(monkeypatch, tmp_path, persona, path, capsys, backup, action):
    monkeypatch.setenv("NELLBRAIN_HOME", str(tmp_path))
    assert not vocabulary.is_bridge_owner()  # the checking process is not the bridge
    if backup:
        _write_file(path.with_name(VOCAB + ".bak1"), [_entry("from the backup")])
    path.write_text("{ not json", encoding="utf-8")
    assert main(["health", "check", "--persona", "testpersona"]) == 0
    out = capsys.readouterr().out
    assert f"{VOCAB}: {action}" in out and f"{VOCAB}: OK" not in out


def test_the_walk_in_the_bridge_cleans_what_a_restored_backup_holds(persona, path, owner):
    _write_file(path.with_name(VOCAB + ".bak1"), [_entry("tender longing"), _entry("tender_longing", "second"), _entry("joy")])
    path.write_text("{ not json", encoding="utf-8")
    walk_persona(persona)
    assert [e["name"] for e in json.loads(path.read_text(encoding="utf-8"))["emotions"]] == ["tender longing"]


def _cannot(fault: str, path: Path, monkeypatch) -> contextlib.AbstractContextManager:
    """Make her vocabulary file impossible to read or repair in one of three ways; the context to run the walk in."""
    if fault == "unreadable":
        real_read = json_io.read_bytes_stat

        def read_bytes_stat(p, *args, **kwargs):
            if Path(p) == path:
                raise PermissionError("disk said no")
            return real_read(p, *args, **kwargs)

        monkeypatch.setattr(json_io, "read_bytes_stat", read_bytes_stat)
        return contextlib.nullcontext()
    path.write_text("{ not json", encoding="utf-8")
    if fault == "lock timeout":
        monkeypatch.setattr(dev_constants, "EMOTION_VOCABULARY_LOCK_WAIT_S", 0.05)
        return file_lock.file_lock(path)  # another writer holds her file's lock
    real_heal = json_io._heal_locked

    def heal_locked(p, *args, **kwargs):
        if Path(p) == path:
            raise OSError("no room for the repaired file")
        return real_heal(p, *args, **kwargs)

    monkeypatch.setattr(json_io, "_heal_locked", heal_locked)
    return contextlib.nullcontext()


_FAULTS = ["unreadable", "lock timeout", "failed repair"]


@pytest.mark.parametrize(
    ("fault", "in_bridge"),
    [("unreadable", True), ("unreadable", False), ("lock timeout", True), ("failed repair", False)],
    ids=["unreadable-bridge", "unreadable", "lock timeout-bridge", "failed repair"],
)
def test_a_vocabulary_that_cannot_be_read_or_repaired_is_reported_and_the_walk_goes_on(persona, path, monkeypatch, caplog, fault, in_bridge):
    vocabulary.set_bridge_owner(in_bridge)  # the autouse registry fixture puts the flag back
    _write_file(path, [_entry("kept one")])
    (persona / "user_preferences.json").write_text("{not json", encoding="utf-8")
    (persona / "memories.db").write_bytes(b"not sqlite data at all")
    with _cannot(fault, path, monkeypatch), caplog.at_level(logging.WARNING):
        anomalies = walk_persona(persona)
    assert [(a.kind, a.action) for a in anomalies if a.file == VOCAB] == [("io_fault", "alarmed_unrecoverable")]
    assert any(a.file == "user_preferences.json" for a in anomalies)
    assert any(a.kind == "sqlite_integrity_fail" for a in anomalies)
    assert any(VOCAB in r.getMessage() for r in caplog.records if r.name == "brain.health.walker")


@pytest.mark.parametrize("fault", _FAULTS)
def test_nell_health_check_does_not_print_an_unrepaired_vocabulary_as_ok_or_healed(monkeypatch, tmp_path, persona, path, capsys, fault):
    monkeypatch.setenv("NELLBRAIN_HOME", str(tmp_path))
    _write_file(path, [_entry("kept one")])
    with _cannot(fault, path, monkeypatch):
        assert main(["health", "check", "--persona", "testpersona"]) == 2
    out = capsys.readouterr().out
    assert f"{VOCAB}: could not be read or repaired" in out
    assert f"{VOCAB}: OK" not in out and "0 file(s) healed" in out


def test_a_vocabulary_reset_by_a_process_without_the_store_gets_its_memory_names_back_at_the_next_load(monkeypatch, tmp_path, persona, path):
    """#838 B13Q2: `nell interest list` resets a damaged file with no backup; the repair clears the heal marker."""
    monkeypatch.setenv("NELLBRAIN_HOME", str(tmp_path))
    _write_file(path, [_entry("tidepool_wonder")])
    vocab_heal_marker.mark_healed(path, 0)
    store = MemoryStore(db_path=persona / "memories.db")
    try:
        store.create(Memory.create_new(content="a quiet evening", memory_type="conversation", domain="us", emotions={"tidepool_wonder": 3.0}))
        path.write_text("{ not json", encoding="utf-8")
        assert main(["interest", "list", "--persona", "testpersona"]) == 0
        assert json.loads(path.read_text(encoding="utf-8"))["emotions"] == []
        persona_loader.load_persona_vocabulary(path, store=store)
    finally:
        store.close()
    assert [e["name"] for e in json.loads(path.read_text(encoding="utf-8"))["emotions"]] == ["tidepool_wonder"]


def test_a_healthy_or_missing_file_gives_a_process_that_is_not_the_owner_no_anomaly(persona, path):
    assert [a for a in walk_persona(persona) if a.file == VOCAB] == []  # absent
    _write_file(path, [_entry("fine")])
    assert [a for a in walk_persona(persona) if a.file == VOCAB] == []


@pytest.mark.parametrize(
    ("read_kind", "anomaly_kind"),
    [("empty", "json_parse_error"), ("malformed", "json_parse_error"), ("encoding", "json_parse_error"), ("shape", "schema_mismatch"), ("schema", "schema_mismatch")],
)
def test_the_anomaly_kind_of_a_read_kind_is_the_one_mapping_json_io_heals_with(read_kind, anomaly_kind):
    assert json_io.anomaly_kind_for(read_kind) == anomaly_kind


# ----------------------------------------------------------------------------------------------------------------
# Criterion 3: a failed repair
# ----------------------------------------------------------------------------------------------------------------


def test_a_failed_repair_leaves_the_file_and_the_copy_and_logs(path, owner, monkeypatch, caplog):
    _write_file(path, [_entry("kept one")])
    persona_loader.load_persona_vocabulary(path)
    path.write_text("{ not json", encoding="utf-8")
    before = (path.read_bytes(), path.stat().st_mtime_ns)

    def refuse(p, *_a, **_k):
        raise json_io.JsonFileError(p, "io", "no room for the kept copy")

    monkeypatch.setattr(json_io, "_heal_locked", refuse)  # the repair cannot start
    with caplog.at_level(logging.WARNING), pytest.raises(json_io.JsonFileError):
        vocabulary_file.read(path)
    assert (path.read_bytes(), path.stat().st_mtime_ns) == before
    assert _in_registry("kept one")  # the copy is as it was
    assert any("repair" in r.getMessage() and VOCAB in r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING)


def test_a_repair_that_cannot_get_the_lock_leaves_the_file_and_the_copy_and_logs(path, owner, monkeypatch, caplog):
    _write_file(path, [_entry("kept one")])
    persona_loader.load_persona_vocabulary(path)
    path.write_text("{ not json", encoding="utf-8")
    before = (path.read_bytes(), path.stat().st_mtime_ns)
    monkeypatch.setattr(dev_constants, "EMOTION_VOCABULARY_LOCK_WAIT_S", 0.05)
    with file_lock.file_lock(path):  # another writer holds her file's lock
        with caplog.at_level(logging.WARNING), pytest.raises(OSError):
            vocabulary_file.read(path)
    assert (path.read_bytes(), path.stat().st_mtime_ns) == before
    assert _in_registry("kept one")
    assert any("repair" in r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING)


# ----------------------------------------------------------------------------------------------------------------
# Criterion 5: the owner's reload repairs a damaged file
# ----------------------------------------------------------------------------------------------------------------


def test_the_owners_reload_repairs_a_damaged_file_and_the_copy_matches(path, owner, caplog):
    _write_file(path, [_entry("kept one")])
    persona_loader.load_persona_vocabulary(path)
    path.write_text("{ not json", encoding="utf-8")
    with caplog.at_level(logging.WARNING):
        assert vocabulary.get("kept one") is None  # the next read of the copy found the damage, repaired it, and the copy follows
    assert json.loads(path.read_text(encoding="utf-8")) == {"version": 1, "emotions": []}
    # no persona folder is passed yet (#838 5.1): no damaged copy is kept, none beside the file
    assert not [p for p in path.parent.iterdir() if ".corrupt-" in p.name] and not (path.parent / "damaged_files").exists()
    assert any("emotion_vocabulary anomaly detected" in r.getMessage() for r in caplog.records)
    assert vocabulary.copy_matches(path, file_ops.stat_path(path).key)


def test_the_owners_reload_restores_a_backup_and_cleans_what_the_backup_holds(path, owner):
    _write_file(path, [_entry("kept one")])
    persona_loader.load_persona_vocabulary(path)
    _write_file(path.with_name(VOCAB + ".bak1"), [_entry("tender longing"), _entry("tender_longing", "second"), _entry("joy")])
    path.write_text("{ not json", encoding="utf-8")
    assert vocabulary.get("tender longing") is not None
    names = [e["name"] for e in json.loads(path.read_text(encoding="utf-8"))["emotions"]]
    assert names == ["tender longing"]  # the core entry is removed, the twins merged under the first spelling


# ----------------------------------------------------------------------------------------------------------------
# Criterion 6: lock order
# ----------------------------------------------------------------------------------------------------------------


def test_the_heal_runs_inside_her_files_lock(path, owner, monkeypatch):
    path.write_text("{ not json", encoding="utf-8")
    seen: dict[str, bool] = {}
    real = json_io._heal_locked

    def spy(*args, **kwargs):
        with file_lock.file_lock(path, blocking=False) as acquired:
            seen["free"] = acquired  # False: the repair holds the vocabulary file's own lock while json_io heals
        return real(*args, **kwargs)

    monkeypatch.setattr(json_io, "_heal_locked", spy)
    res = vocabulary_file.read(path)
    assert seen == {"free": False}
    assert res.anomaly is not None


# ----------------------------------------------------------------------------------------------------------------
# Criterion 7: a healthy or missing file takes no lock
# ----------------------------------------------------------------------------------------------------------------


@pytest.mark.no_base_failure(reason="control: the old HEAL read took no vocabulary lock for a healthy or missing file either; this pins that the repair keeps it")
def test_a_healthy_or_missing_file_takes_no_lock_and_writes_nothing(path, owner, monkeypatch):
    def forbidden(*_a, **_k):
        raise AssertionError("the vocabulary lock was taken")

    monkeypatch.setattr(file_lock, "locked_within", forbidden)
    assert vocabulary_file.read(path).outcome == "missing"
    _write_file(path, [_entry("fine")])
    before = (path.read_bytes(), path.stat().st_mtime_ns)
    res = vocabulary_file.read(path)
    assert res.outcome == "ok" and res.anomaly is None
    assert (path.read_bytes(), os.stat(path).st_mtime_ns) == before
