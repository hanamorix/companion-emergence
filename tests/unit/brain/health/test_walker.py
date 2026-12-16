"""Tests for brain.health.walker."""

from __future__ import annotations

from pathlib import Path

import pytest

from brain.health.walker import walk_persona
from brain.memory.hebbian import HebbianMatrix
from brain.memory.store import MemoryStore
from tests.home_support import home_is_tmp_path  # noqa: F401  (a fixture, used by name)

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


def test_walk_corrupt_voicecraft_no_bak_resets_to_empty(tmp_path: Path) -> None:
    """voicecraft.md with invalid UTF-8 + no .bak → walker writes the empty default + flags anomaly.

    Empty default (rather than fabricated content) is intentional: voicecraft
    is reference content the user wrote; we don't pretend to reconstruct it.
    The anomaly tells the user it was lost; they restore from VCS. No damaged copy is kept until step 9 of #838 passes the
    persona folder at every read site (an accepted interim edge, noted in the walker).
    """
    persona = _setup_persona(tmp_path)
    (persona / "voicecraft.md").write_bytes(b"caf\xe9 \xff")  # corrupt, no bak

    anomalies = walk_persona(persona)
    voicecraft_anomalies = [a for a in anomalies if a.file == "voicecraft.md"]
    assert len(voicecraft_anomalies) == 1
    assert voicecraft_anomalies[0].action == "reset_to_default"
    assert (persona / "voicecraft.md").read_bytes() == b""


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

    def spy(cls, label: str):
        real = cls.load_with_anomaly

        def wrapper(path, *args, **kwargs):
            calls.append((label, Path(path), kwargs.get("default_path")))
            return real(path, *args, **kwargs)

        monkeypatch.setattr(cls, "load_with_anomaly", staticmethod(wrapper))

    for cls in (UserPreferences, PersonaConfig, HeartbeatConfig, HeartbeatState, InterestSet, ReflexArcSet):
        spy(cls, cls.__name__)
    assert walk_persona(persona) == []
    assert calls == [
        ("UserPreferences", persona / "user_preferences.json", None),
        ("PersonaConfig", persona / "persona_config.json", None),
        ("HeartbeatConfig", persona / "heartbeat_config.json", None),
        ("HeartbeatState", persona / "heartbeat_state.json", None),
        ("InterestSet", persona / "interests.json", DEFAULT_INTERESTS_PATH),
        ("ReflexArcSet", persona / "reflex_arcs.json", DEFAULT_ARCS_PATH),
    ]


def test_the_bundled_default_paths_are_the_files_the_package_ships() -> None:
    from brain.engines._interests import DEFAULT_INTERESTS_PATH
    from brain.engines.reflex import DEFAULT_ARCS_PATH

    assert DEFAULT_INTERESTS_PATH.name == "default_interests.json" and DEFAULT_INTERESTS_PATH.is_file()
    assert DEFAULT_ARCS_PATH.name == "default_reflex_arcs.json" and DEFAULT_ARCS_PATH.is_file()
    assert DEFAULT_INTERESTS_PATH.parent == DEFAULT_ARCS_PATH.parent
