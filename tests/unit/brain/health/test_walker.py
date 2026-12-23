"""Tests for brain.health.walker."""

from __future__ import annotations

import io
import json
import os
import sys
from pathlib import Path

import pytest

from brain import cli
from brain.health import json_io, question_notice
from brain.health.unreadable import run_unreadable_pass
from brain.health.walker import walk_persona
from brain.initiate.adaptive import load_d_mode
from brain.memory.hebbian import HebbianMatrix
from brain.memory.store import MemoryStore
from tests.home_support import home_is_tmp_path  # noqa: F401  (a fixture, used by name)
from tests.unit.brain.health.test_unreadable_838 import Locked

pytestmark = pytest.mark.usefixtures("home_is_tmp_path")  # a heal applies 5.1's root order: the test's files are under the data home


def _setup_persona(tmp_path: Path) -> Path:
    persona = tmp_path / "persona"
    persona.mkdir()
    MemoryStore(db_path=persona / "memories.db").close()
    HebbianMatrix(db_path=persona / "hebbian.db").close()
    return persona


def test_walk_clean_persona_no_anomalies(tmp_path: Path) -> None:
    persona = _setup_persona(tmp_path)
    anomalies = walk_persona(persona)
    assert anomalies == []


def test_walk_detects_corrupt_atomic_rewrite_file(tmp_path: Path) -> None:
    persona = _setup_persona(tmp_path)
    (persona / "user_preferences.json").write_text("{not json", encoding="utf-8")
    anomalies = walk_persona(persona)
    assert len(anomalies) == 1
    assert anomalies[0].file == "user_preferences.json"
    # File is healed (reset to default since no .bak)
    assert (persona / "user_preferences.json").exists()


def test_walk_detects_sqlite_corruption(tmp_path: Path) -> None:
    persona = tmp_path / "persona"
    persona.mkdir()
    (persona / "memories.db").write_bytes(b"not sqlite")
    HebbianMatrix(db_path=persona / "hebbian.db").close()  # clean
    anomalies = walk_persona(persona)
    assert any(a.kind == "sqlite_integrity_fail" for a in anomalies)


def test_walk_returns_multiple_anomalies(tmp_path: Path) -> None:
    persona = _setup_persona(tmp_path)
    (persona / "user_preferences.json").write_text("{not json", encoding="utf-8")
    (persona / "persona_config.json").write_text("{also not json", encoding="utf-8")
    anomalies = walk_persona(persona)
    assert len(anomalies) >= 2
    files = {a.file for a in anomalies}
    assert "user_preferences.json" in files
    assert "persona_config.json" in files


def test_walk_detects_corrupt_crystallizations_db(tmp_path: Path) -> None:
    """Post-audit fix: walker now scans crystallizations.db (added in SP-5).

    Previously, soul corruption went undetected by `nell health check`.
    """
    persona = tmp_path / "persona"
    persona.mkdir()
    MemoryStore(db_path=persona / "memories.db").close()
    HebbianMatrix(db_path=persona / "hebbian.db").close()
    # Corrupt crystallizations.db with invalid SQLite header
    (persona / "crystallizations.db").write_bytes(b"not a sqlite database")

    anomalies = walk_persona(persona)
    soul_anomalies = [a for a in anomalies if a.file == "crystallizations.db"]
    assert len(soul_anomalies) == 1
    assert soul_anomalies[0].kind == "sqlite_integrity_fail"
    assert soul_anomalies[0].action == "alarmed_unrecoverable"


def test_walk_clean_persona_with_soul_db_no_anomalies(tmp_path: Path) -> None:
    """A persona with a clean crystallizations.db should NOT raise an anomaly."""
    from brain.soul.store import SoulStore

    persona = _setup_persona(tmp_path)
    SoulStore(db_path=persona / "crystallizations.db").close()  # init clean db

    anomalies = walk_persona(persona)
    assert anomalies == []


def test_walk_missing_soul_db_no_anomaly(tmp_path: Path) -> None:
    """A persona that has never crystallized has no soul db — that's expected,
    not an anomaly. Walker should skip silently."""
    persona = _setup_persona(tmp_path)
    # No crystallizations.db on disk
    anomalies = walk_persona(persona)
    assert all(a.file != "crystallizations.db" for a in anomalies)


def test_walk_missing_voicecraft_no_anomaly(tmp_path: Path) -> None:
    """voicecraft.md is optional — most personas don't have one. Missing
    should NOT raise an anomaly (that would noise up `nell health check`
    for every persona that doesn't author the voice-craft reference doc)."""
    persona = _setup_persona(tmp_path)
    # No voicecraft.md on disk — common case
    anomalies = walk_persona(persona)
    assert all(a.file != "voicecraft.md" for a in anomalies)


def test_walk_clean_voicecraft_no_anomaly(tmp_path: Path) -> None:
    """voicecraft.md present and well-formed → no anomaly."""
    persona = _setup_persona(tmp_path)
    (persona / "voicecraft.md").write_text(
        "# Voice Craft\n\nReal content here.\n", encoding="utf-8"
    )
    anomalies = walk_persona(persona)
    assert all(a.file != "voicecraft.md" for a in anomalies)


def test_walk_corrupt_voicecraft_quarantines_and_heals(tmp_path: Path) -> None:
    """voicecraft.md with a NUL byte (damage to plain text) → walker heals from .bak1 if present."""
    persona = _setup_persona(tmp_path)
    # Healthy backup
    (persona / "voicecraft.md.bak1").write_text(
        "# Voice Craft\n\nGood prior content.\n", encoding="utf-8"
    )
    (persona / "voicecraft.md").write_bytes(b"# Voice Craft\n\x00\x00 torn")

    anomalies = walk_persona(persona)
    voicecraft_anomalies = [a for a in anomalies if a.file == "voicecraft.md"]
    assert len(voicecraft_anomalies) == 1
    assert voicecraft_anomalies[0].action == "restored_from_bak1"
    # Live file has been restored from .bak1
    assert "Good prior content" in (persona / "voicecraft.md").read_text(encoding="utf-8")


@pytest.mark.parametrize("damaged", [b"caf\xe9 \xff", b"# Voice Craft\n\x00 torn"], ids=["bad-utf8", "nul"])
def test_a_damaged_voicecraft_with_no_backup_is_left_and_reported(tmp_path: Path, damaged: bytes) -> None:
    """It is written by hand (#838 3.10 [S218]): never reset, nothing kept aside, a row in the log."""
    persona = _setup_persona(tmp_path)
    (persona / "voicecraft.md").write_bytes(damaged)

    anomalies = walk_persona(persona)

    assert [a.action for a in anomalies if a.file == "voicecraft.md"] == ["alarmed_unrecoverable"]
    assert (persona / "voicecraft.md").read_bytes() == damaged
    assert not (persona / "damaged_files").exists()
    assert "voicecraft.md" in (persona / "heartbeats.log.jsonl").read_text()


def test_the_notice_about_voicecraft_stays_closed_until_a_start_and_goes_when_the_file_is_sound(tmp_path, capsys) -> None:
    persona = tmp_path / "personas" / "bob"
    persona.mkdir(parents=True)
    craft = persona / "voicecraft.md"
    craft.write_bytes(b"caf\xe9")
    notice = persona / "questions.json"

    def shown() -> list[str]:
        return [e["why"] for e in question_notice.read(persona)["info"] if e["file"] == "voicecraft.md"]

    walk_persona(persona)
    (first,) = shown()
    assert str(craft) in first and "codec can't decode" in first  # the path and what is wrong in it
    before = notice.read_bytes()
    walk_persona(persona)
    run_unreadable_pass(persona)
    assert notice.read_bytes() == before  # the same words are not written again

    (persona / "question_request_1.json").write_text(
        json.dumps({"question": "replace", "answer": "close", "files": ["voicecraft.md"]})
    )
    run_unreadable_pass(persona)
    walk_persona(persona)
    assert shown() == []

    run_unreadable_pass(persona, at_start=True)
    assert shown() == [first]

    assert cli.main(["health", "check", "--persona", "bob"]) == 2
    assert "voicecraft.md" in capsys.readouterr().out

    craft.write_text("sound again", encoding="utf-8")
    run_unreadable_pass(persona)
    assert shown() == [] and "voicecraft.md" not in question_notice.read(persona)["files"]


def test_a_noticed_voicecraft_that_can_no_longer_be_read_becomes_a_read_fault(tmp_path, monkeypatch) -> None:
    persona = tmp_path / "personas" / "bob"
    persona.mkdir(parents=True)
    craft = persona / "voicecraft.md"
    craft.write_bytes(b"caf\xe9")
    walk_persona(persona)

    real = io.open

    def refused(file, *args, **kwargs):
        if str(file) == str(craft):
            raise PermissionError(13, "Permission denied")
        return real(file, *args, **kwargs)

    monkeypatch.setattr(io, "open", refused)
    monkeypatch.setattr("builtins.open", refused)
    run_unreadable_pass(persona)

    notice = question_notice.read(persona)
    assert notice["files"]["voicecraft.md"]["question"] == "replace" and notice["info"] == []


def _bob(tmp_path: Path) -> Path:  # under the data home: the module's home fixture points it at tmp_path
    persona = tmp_path / "personas" / "bob"
    persona.mkdir(parents=True)
    return persona


def _told(persona: Path) -> dict[str, str]:
    """The window's information entries: file -> words."""
    return {e["file"]: e["why"] for e in question_notice.read(persona)["info"]}


@pytest.mark.parametrize(
    "damaged, wrong", [(b'{"mode": "\xff"}', "codec can't decode"), (b'{"mode": ', "Expecting value")], ids=["bad-byte", "unparsable"]
)
def test_a_damaged_d_mode_with_no_backup_is_left_reported_and_told(tmp_path, capsys, damaged, wrong) -> None:
    """#838 3.10 [S229]: never reset; its own box says the path, what is wrong and that the standard value is used."""
    persona = _bob(tmp_path)
    d_mode = persona / "d_mode.json"
    d_mode.write_bytes(damaged)

    anomalies = walk_persona(persona)

    assert [a.action for a in anomalies if a.file == "d_mode.json"] == ["alarmed_unrecoverable"]
    why = _told(persona)["d_mode.json"]
    assert why.count(str(d_mode)) == 1 and wrong in why and why.endswith("Until then the app uses the standard value.")
    assert load_d_mode(persona) == "stateless" and d_mode.read_bytes() == damaged
    assert "d_mode.json" in (persona / "heartbeats.log.jsonl").read_text()
    assert cli.main(["health", "check", "--persona", "bob"]) == 2
    assert "d_mode.json" in capsys.readouterr().out


def test_each_hand_written_file_has_its_own_notice(tmp_path) -> None:
    persona = _bob(tmp_path)
    craft, d_mode = persona / "voicecraft.md", persona / "d_mode.json"
    craft.write_bytes(b"caf\xe9")
    d_mode.write_bytes(b"[1]")
    walk_persona(persona)
    assert sorted(_told(persona)) == ["d_mode.json", "voicecraft.md"]

    d_mode.write_text('{"mode": "adaptive"}', encoding="utf-8")
    run_unreadable_pass(persona)
    assert list(_told(persona)) == ["voicecraft.md"]

    d_mode.write_bytes(b"[1]")
    walk_persona(persona)
    (persona / "question_request_1.json").write_text(
        json.dumps({"question": "replace", "answer": "close", "files": ["d_mode.json"]})
    )
    run_unreadable_pass(persona)
    walk_persona(persona)
    assert list(_told(persona)) == ["voicecraft.md"]

    run_unreadable_pass(persona, at_start=True)
    assert sorted(_told(persona)) == ["d_mode.json", "voicecraft.md"]

    craft.write_text("sound again", encoding="utf-8")
    run_unreadable_pass(persona)
    assert list(_told(persona)) == ["d_mode.json"]


@pytest.mark.parametrize(
    "name, damaged_first", [("voicecraft.md", True), ("d_mode.json", True), ("d_mode.json", False)]
)
def test_an_unreadable_hand_written_file_goes_as_an_unreadable_file(tmp_path, monkeypatch, name, damaged_first) -> None:
    persona = _bob(tmp_path)
    target = persona / name
    target.write_bytes(b"\xff")
    if damaged_first:
        walk_persona(persona)
    (persona / "memories.db").write_bytes(b"not a database")  # read after the hand-written files

    real = io.open

    def refused(file, *args, **kwargs):
        if str(file) == str(target):
            raise PermissionError(13, "Permission denied")
        return real(file, *args, **kwargs)

    monkeypatch.setattr(io, "open", refused)
    monkeypatch.setattr("builtins.open", refused)
    run_unreadable_pass(persona)
    anomalies = walk_persona(persona)

    assert [a.kind for a in anomalies if a.file == name] == ["io_fault"]
    assert any(a.file == "memories.db" for a in anomalies)
    assert question_notice.read(persona)["files"][name]["question"] == "replace" and _told(persona) == {}
    assert load_d_mode(persona) == "stateless"


@pytest.mark.parametrize(
    "files, actions",
    [
        pytest.param(
            {"d_mode.json": '{"mode": "sideways"}'},
            [],
            id="unknown-word",
            marks=pytest.mark.no_base_failure(reason="pin: a sound file with an unknown word stays in the log alone (B59 Q1)"),
        ),
        pytest.param(
            {"d_mode.json": "{", "d_mode.json.bak1": '{"mode": "adaptive"}'}, ["restored_from_bak1"], id="good-backup"
        ),
    ],
)
def test_a_d_mode_that_needs_no_notice(tmp_path, files, actions) -> None:
    persona = _bob(tmp_path)
    for name, text in files.items():
        (persona / name).write_text(text, encoding="utf-8")

    anomalies = walk_persona(persona)

    assert [a.action for a in anomalies if a.file == "d_mode.json"] == actions
    assert _told(persona) == {}


def test_walk_empty_voicecraft_is_not_damaged(tmp_path: Path) -> None:
    """An empty file is damage only where the reader's default is not empty (#838 spec 2.2); voicecraft's default is empty."""
    persona = _setup_persona(tmp_path)
    (persona / "voicecraft.md").write_text("", encoding="utf-8")
    (persona / "voicecraft.md.bak1").write_text("an older copy", encoding="utf-8")
    assert all(a.file != "voicecraft.md" for a in walk_persona(persona))
    assert (persona / "voicecraft.md").read_bytes() == b""


@pytest.mark.no_base_failure(reason="pin: the old walker's exists() checks already kept a missing voice.md and voicecraft.md missing; the text read would create them")
def test_walk_creates_neither_text_file(tmp_path: Path) -> None:
    """A missing voice.md or voicecraft.md stays missing: the text read would create it, so the walker checks first."""
    persona = _setup_persona(tmp_path)
    walk_persona(persona)
    assert not (persona / "voicecraft.md").exists() and not (persona / "voice.md").exists()


# ---- the six JSON files are read through each file's own loader (#838 step 8, spec 3.11, L2-7) ----------------------------------


def _file_default(name: str) -> bytes:
    """What a reset of ``name`` writes: the loader's own default, serialized as json_io writes it."""
    import json

    from brain.engines.reflex import DEFAULT_ARCS_PATH
    from brain.persona_config import _default_persona_config_dict

    if name == "persona_config.json":
        data = _default_persona_config_dict()
    else:
        assert name == "reflex_arcs.json"
        data = json.loads(DEFAULT_ARCS_PATH.read_text(encoding="utf-8"))
    return (json.dumps(data, indent=2, ensure_ascii=True) + "\n").encode("utf-8")


@pytest.mark.no_base_failure(
    reason="four of the six ids (user_preferences, heartbeat_config, heartbeat_state, interests) pass on the old walker, whose copy of "
    "their default equals the loader's; the persona_config and reflex_arcs ids and the loader-spy test below are what bite on base"
)
@pytest.mark.parametrize(
    "name",
    [
        "user_preferences.json",
        "persona_config.json",
        "heartbeat_config.json",
        "heartbeat_state.json",
        "interests.json",
        "reflex_arcs.json",
    ],
)
def test_each_json_file_damaged_is_one_anomaly_for_that_file(tmp_path: Path, name: str) -> None:
    persona = _setup_persona(tmp_path)
    (persona / name).write_text("{not json", encoding="utf-8")
    anomalies = walk_persona(persona)
    assert [(a.file, a.action) for a in anomalies] == [(name, "reset_to_default")]
    if name in ("persona_config.json", "reflex_arcs.json"):
        # the two files whose loader's default differs from the walker's old copy of it
        assert (persona / name).read_bytes() == _file_default(name)


@pytest.mark.parametrize(
    ("name", "content"),
    [("interests.json", "{}"), ("reflex_arcs.json", '{"version": 1}')],
    ids=["interests", "reflex_arcs"],
)
def test_a_wrong_shape_file_is_healed_by_the_loader_validator(tmp_path: Path, name: str, content: str) -> None:
    """The walker's old read had no validator: a valid-JSON file of the wrong shape passed. The interests loader requires an
    ``interests`` list and the reflex loader an ``arcs`` list."""
    persona = _setup_persona(tmp_path)
    (persona / name).write_text(content, encoding="utf-8")
    anomalies = walk_persona(persona)
    assert [(a.file, a.kind) for a in anomalies] == [(name, "schema_mismatch")]


@pytest.mark.no_base_failure(reason="pin: the old walker wrote nothing for a missing file either; the loaders must keep that")
def test_missing_json_files_are_no_anomaly_and_nothing_is_written(tmp_path: Path) -> None:
    persona = _setup_persona(tmp_path)
    before = sorted(p.name for p in persona.iterdir())
    assert walk_persona(persona) == []
    assert sorted(p.name for p in persona.iterdir()) == before


def test_the_walker_calls_each_loader_once_in_the_old_order_with_the_bundled_defaults(tmp_path: Path, monkeypatch) -> None:
    from brain.engines._interests import DEFAULT_INTERESTS_PATH, InterestSet
    from brain.engines.heartbeat import HeartbeatConfig, HeartbeatState
    from brain.engines.reflex import DEFAULT_ARCS_PATH, ReflexArcSet
    from brain.persona_config import PersonaConfig
    from brain.user_preferences import UserPreferences

    persona = _setup_persona(tmp_path)
    calls: list[tuple[str, Path, Path | None]] = []

    def spy(cls, label: str, method: str = "load_with_anomaly"):
        real = getattr(cls, method)

        def wrapper(path, *args, **kwargs):
            calls.append((label, Path(path), kwargs.get("default_path")))
            return real(path, *args, **kwargs)

        monkeypatch.setattr(cls, method, staticmethod(wrapper))

    for cls in (UserPreferences, PersonaConfig, HeartbeatState, InterestSet, ReflexArcSet):
        spy(cls, cls.__name__)
    spy(HeartbeatConfig, "HeartbeatConfig", "_load_internal_with_anomaly")  # its own file, without the preferences merge
    assert walk_persona(persona) == []
    assert calls == [
        ("UserPreferences", persona / "user_preferences.json", None),
        ("PersonaConfig", persona / "persona_config.json", None),
        ("HeartbeatConfig", persona / "heartbeat_config.json", None),
        ("HeartbeatState", persona / "heartbeat_state.json", None),
        ("InterestSet", persona / "interests.json", DEFAULT_INTERESTS_PATH),
        ("ReflexArcSet", persona / "reflex_arcs.json", DEFAULT_ARCS_PATH),
    ]


_NO_CHMOD = sys.platform == "win32" or os.geteuid() == 0


_UNREADABLE_CASES = [
    (name, "folder")
    for name in (
        "user_preferences.json",
        "persona_config.json",
        "heartbeat_config.json",
        "heartbeat_state.json",
        "interests.json",
        "reflex_arcs.json",
        "voice.md",
        "voicecraft.md",
        "d_mode.json",
    )
] +[(name, how) for name in ("user_preferences.json", "voice.md", "voicecraft.md") for how in ("no_rights", "held")]


@pytest.mark.parametrize(("name", "how"), _UNREADABLE_CASES)
def test_an_unreadable_file_is_named_and_the_walk_goes_on(tmp_path: Path, monkeypatch, name: str, how: str) -> None:
    if how == "no_rights" and _NO_CHMOD:
        pytest.skip("chmod does not take read rights away on Windows or from root")
    persona = _setup_persona(tmp_path)
    (persona / "hebbian.db").unlink()
    (persona / "hebbian.db").mkdir()  # a later check of the walk: it must still be made
    path = persona / name
    content = b'{"dream_every_hours": 5}'  # for the preferences file: a key the heartbeat config's merge would read
    if how == "folder":
        path.mkdir()
    else:
        path.write_bytes(content)
    locked = Locked(monkeypatch)
    if how == "held":
        locked.lock(path)
    elif how == "no_rights":
        path.chmod(0)

    anomalies = walk_persona(persona)

    locked.unlock()
    assert [(a.file, a.kind, a.action) for a in anomalies] == [
        (name, "io_fault", "alarmed_unrecoverable"),
        ("hebbian.db", "io_fault", "alarmed_unrecoverable"),
    ]
    if how == "folder":
        assert list(path.iterdir()) == []
    else:
        path.chmod(0o600)
        assert path.read_bytes() == content
    assert not (persona / "damaged_files").exists()


@pytest.mark.parametrize("name", ["voicecraft.md", "d_mode.json"])
def test_an_unreadable_hand_written_file_keeps_its_own_fault_beside_an_unreadable_notice(tmp_path: Path, name: str) -> None:
    persona = _setup_persona(tmp_path)
    (persona / "questions.json").mkdir()
    (persona / name).mkdir()
    [found] = walk_persona(persona)
    assert found.file == name
    assert name in found.detail and "questions.json" not in found.detail


def test_a_repair_that_meets_a_competing_writer_is_not_marked_as_having_its_log_row(tmp_path: Path, monkeypatch) -> None:
    persona = _setup_persona(tmp_path)
    d_mode = persona / "d_mode.json"
    d_mode.write_bytes(b"{")

    def competing(*args, **kwargs):
        d_mode.write_bytes(b"[")  # another writer, and its content is bad too: the repair raises and writes no row
        raise json_io._ChangedError("someone else acted")

    monkeypatch.setattr(json_io, "_heal_locked", competing)
    found = walk_persona(persona)
    assert [(a.file, a.row_written) for a in found] == [("d_mode.json", False)]
    assert not (persona / "heartbeats.log.jsonl").exists()


@pytest.mark.skipif(_NO_CHMOD, reason="chmod does not take search rights away on Windows or from root")
@pytest.mark.filterwarnings("ignore:works_db_path")
@pytest.mark.parametrize(
    ("name", "found"),
    [("data", []), ("voice.md", ["voice.md"]), ("voicecraft.md", ["voicecraft.md"]), ("memories.db", ["memories.db"])],
    ids=["old_works_folder", "voice_link", "voicecraft_link", "database_link"],
)
def test_a_folder_that_cannot_be_searched_does_not_stop_the_walk(tmp_path: Path, name: str, found: list[str]) -> None:
    """The old works folder itself, or a file that is a link into such a folder."""
    persona = _setup_persona(tmp_path)
    closed = persona / "data" if name == "data" else tmp_path / "closed"
    closed.mkdir()
    if name != "data":
        (persona / name).unlink(missing_ok=True)
        (persona / name).symlink_to(closed / name)
    (persona / "crystallizations.db").mkdir()  # a later check of the walk
    closed.chmod(0)
    try:
        assert [a.file for a in walk_persona(persona)] == [*found, "crystallizations.db"]
    finally:
        closed.chmod(0o700)
