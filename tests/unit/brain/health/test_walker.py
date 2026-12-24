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


def test_the_notice_about_a_linked_voicecraft_stays_closed_until_a_start_and_goes_when_the_file_is_sound(
    tmp_path, capsys, requires_symlinks
) -> None:
    """#838 3.10, B69: the one file left as it is. No question, nothing kept aside, nothing changed behind the link."""
    persona = tmp_path / "personas" / "bob"
    persona.mkdir(parents=True)
    craft, outside = persona / "voicecraft.md", tmp_path / "outside.md"
    outside.write_bytes(b"caf\xe9")
    craft.symlink_to(outside)
    notice = persona / "questions.json"

    def shown() -> list[str]:
        return [e["why"] for e in question_notice.read(persona)["info"] if e["file"] == "voicecraft.md"]

    anomalies = walk_persona(persona)
    assert [a.action for a in anomalies if a.file == "voicecraft.md"] == ["alarmed_unrecoverable"]
    (first,) = shown()
    assert str(craft) in first and "codec can't decode" in first  # the path and what is wrong in it
    assert question_notice.read(persona)["files"]["voicecraft.md"]["question"] == question_notice.HAND_WRITTEN
    assert outside.read_bytes() == b"caf\xe9" and craft.is_symlink() and not (persona / "damaged_files").exists()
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


def test_a_linked_voicecraft_put_back_from_its_backup_keeps_that_news_and_loses_the_box(tmp_path, requires_symlinks) -> None:
    persona = _bob(tmp_path)
    craft, outside = persona / "voicecraft.md", tmp_path / "outside.md"
    outside.write_bytes(b"caf\xe9")
    craft.symlink_to(outside)
    walk_persona(persona)
    (persona / "voicecraft.md.bak1").write_bytes(b"mine")

    walk_persona(persona)

    assert "put back from its backup" in _told(persona)["voicecraft.md"]
    assert len(question_notice.read(persona)["info"]) == 1 and question_notice.read(persona)["files"] == {}
    assert outside.read_bytes() == b"caf\xe9"


@pytest.mark.parametrize("linked", [False, True], ids=["plain", "linked"])
def test_a_noticed_voicecraft_that_can_no_longer_be_read_becomes_a_read_fault(
    tmp_path, monkeypatch, request, linked
) -> None:
    persona = tmp_path / "personas" / "bob"
    persona.mkdir(parents=True)
    craft = persona / "voicecraft.md"
    if linked:
        request.getfixturevalue("requires_symlinks")
        (tmp_path / "outside.md").write_bytes(b"caf\xe9")
        craft.symlink_to(tmp_path / "outside.md")
    else:
        craft.write_bytes(b"caf\xe9")
    walk_persona(persona)

    real = io.open

    def refused(file, *args, **kwargs):
        if str(file) == str(craft):
            raise PermissionError(13, "Permission denied")
        return real(file, *args, **kwargs)

    monkeypatch.setattr(io, "open", refused)
    monkeypatch.setattr("builtins.open", refused)
    run_unreadable_pass(persona)  # the look takes the question back
    walk_persona(persona)  # and the next read notes the fault, as for voice.md

    notice = question_notice.read(persona)
    assert notice["files"]["voicecraft.md"]["question"] == "replace" and notice["info"] == []


def _bob(tmp_path: Path) -> Path:  # under the data home: the module's home fixture points it at tmp_path
    persona = tmp_path / "personas" / "bob"
    persona.mkdir(parents=True)
    return persona


def _told(persona: Path) -> dict[str, str]:
    """The window's information entries: file -> words."""
    return {e["file"]: e["why"] for e in question_notice.read(persona)["info"]}


def _kept(persona: Path, name: str) -> list[bytes]:
    return [path.read_bytes() for path in (persona / "damaged_files").glob(f"*/{name}")]


@pytest.mark.large_grid(reason="B69: each way d_mode.json is damaged or put back, read first by either of its two readers", ids=8)
@pytest.mark.parametrize("first", ["walk", "reflection"])
@pytest.mark.parametrize(
    "damaged, backup",
    [
        pytest.param(b'{"mode": "\xff"}', None, id="bad-byte"),
        pytest.param(b'{"mode": ', None, id="unparsable"),
        pytest.param(b"[1]", None, id="not-an-object"),
        pytest.param(b'{"mode": ', "adaptive", id="backup"),
    ],
)
def test_a_damaged_d_mode_is_put_back_or_reset_and_told_by_either_reader(tmp_path, first, damaged, backup) -> None:
    """#838 3.10, B69: one record, so put back or reset whole; the notice says the value now and where the damaged file is."""
    persona = _bob(tmp_path)
    d_mode = persona / "d_mode.json"
    d_mode.write_bytes(damaged)
    if backup:
        (persona / "d_mode.json.bak1").write_text(json.dumps({"mode": backup}), encoding="utf-8")
    value = backup or "stateless"

    if first == "walk":
        actions = [a.action for a in walk_persona(persona) if a.file == "d_mode.json"]
        assert actions == ["restored_from_bak1" if backup else "reset_to_default"]
    assert load_d_mode(persona) == value
    walk_persona(persona)

    assert json.loads(d_mode.read_text(encoding="utf-8")) == {"mode": value}
    assert _kept(persona, "d_mode.json") == [damaged]
    (why,) = [e["why"] for e in question_notice.read(persona)["info"]]
    assert f'mode is now "{value}"' in why and str(persona / "damaged_files") in why
    assert question_notice.read(persona)["files"] == {}


def test_a_linked_d_mode_becomes_a_plain_file_and_what_it_pointed_at_is_not_touched(tmp_path, requires_symlinks) -> None:
    persona = _bob(tmp_path)
    d_mode, outside = persona / "d_mode.json", tmp_path / "outside.json"
    outside.write_bytes(b"{")
    d_mode.symlink_to(outside)

    walk_persona(persona)

    assert not d_mode.is_symlink() and json.loads(d_mode.read_text(encoding="utf-8")) == {"mode": "stateless"}
    assert outside.read_bytes() == b"{"


def test_both_hand_written_files_damaged_at_once_get_the_question_and_the_notice(tmp_path) -> None:
    persona = _bob(tmp_path)
    (persona / "voicecraft.md").write_bytes(b"caf\xe9")
    (persona / "d_mode.json").write_bytes(b"[1]")

    walk_persona(persona)

    assert {name: e["question"] for name, e in question_notice.read(persona)["files"].items()} == {"voicecraft.md": "voice"}
    assert list(_told(persona)) == ["d_mode.json"]


@pytest.mark.large_grid(reason="B69: an old entry, open or closed, for each file and each reader that can meet it first", ids=10)
@pytest.mark.parametrize("state", ["ask", "no"])
@pytest.mark.parametrize(
    "name, damaged, first",
    [
        ("voicecraft.md", b"caf\xe9", "start"),
        ("voicecraft.md", b"caf\xe9", "walk"),
        ("d_mode.json", b"[1]", "start"),
        ("d_mode.json", b"[1]", "walk"),
        ("d_mode.json", b"[1]", "reflection"),
    ],
    ids=["voicecraft-start", "voicecraft-walk", "d_mode-start", "d_mode-walk", "d_mode-reflection"],
)
def test_an_entry_of_the_version_before_keeps_no_question_out_and_takes_no_notice_with_it(
    tmp_path, name, damaged, first, state
) -> None:
    persona = _bob(tmp_path)
    (persona / name).write_bytes(damaged)
    old = "it is left as it is"
    (persona / "questions.json").write_text(
        json.dumps(
            {
                "files": {name: {"question": "hand_written", "state": state}},
                "info": [{"question": "replace", "file": name, "why": old, "at": "2026-12-01T00:00:00+00:00"}],
            }
        ),
        encoding="utf-8",
    )

    if first == "start":
        run_unreadable_pass(persona, at_start=True)
    elif first == "walk":
        walk_persona(persona)
    else:
        load_d_mode(persona)
    walk_persona(persona)

    notice = question_notice.read(persona)
    assert old not in [e["why"] for e in notice["info"]]
    if name == "voicecraft.md":
        assert notice["files"][name]["question"] == "voice" and notice["files"][name]["state"] == "ask"
    else:
        assert notice["files"] == {} and list(_told(persona)) == [name] and "repaired" in _told(persona)[name]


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
    assert question_notice.read(persona)["files"][name]["question"] == "replace"
    # the repair's own notice from the first walk stays; an unreadable file gets none
    assert list(_told(persona)) == ([name] if name == "d_mode.json" and damaged_first else [])
    assert load_d_mode(persona) == "stateless"


@pytest.mark.no_base_failure(reason="pin: a sound file with an unknown word stays in the log alone (B59 Q1)")
def test_a_d_mode_with_an_unknown_word_gets_no_notice(tmp_path) -> None:
    persona = _bob(tmp_path)
    (persona / "d_mode.json").write_text('{"mode": "sideways"}', encoding="utf-8")

    anomalies = walk_persona(persona)

    assert [a for a in anomalies if a.file == "d_mode.json"] == [] and _told(persona) == {}


@pytest.mark.parametrize("sound", [b"", b" \n\n"], ids=["empty", "blank"])
def test_walk_empty_voicecraft_is_not_damaged(tmp_path: Path, sound: bytes) -> None:
    """An empty file is damage only where the reader's default is not empty (#838 spec 2.2); voicecraft's default is empty."""
    persona = _setup_persona(tmp_path)
    (persona / "voicecraft.md").write_bytes(sound)
    (persona / "voicecraft.md.bak1").write_text("an older copy", encoding="utf-8")
    assert all(a.file != "voicecraft.md" for a in walk_persona(persona))
    assert (persona / "voicecraft.md").read_bytes() == sound
    assert question_notice.read(persona)["files"] == {} and _told(persona) == {}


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
