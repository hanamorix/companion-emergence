"""#838 step 57 (build answer B75): a saved file that is a link whose target is gone. Synthetic persona only."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from brain import paths, tunables
from brain.bridge.server import build_app
from brain.chat.voice import DEFAULT_VOICE_TEMPLATE, load_voice
from brain.creative.dna import load_creative_dna
from brain.emotion import vocab_heal_marker, vocabulary, vocabulary_file
from brain.emotion.persona_loader import load_persona_vocabulary
from brain.health import question_notice, unreadable
from brain.health.json_io import JsonFileError, Recovery, read_json
from brain.kindled_link import identity
from brain.memory.store import Memory, MemoryStore

pytestmark = pytest.mark.usefixtures("requires_symlinks")


@pytest.fixture
def persona() -> Path:
    folder = paths.get_home() / "personas" / "bob"
    folder.mkdir(parents=True)
    return folder


def _link(path: Path) -> None:
    """``path`` becomes a link to a file that is not there."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.unlink(missing_ok=True)
    path.symlink_to(paths.get_home() / "gone" / path.name)


def _told(persona: Path) -> list[str]:
    return sorted(entry["file"] for entry in question_notice.read(persona)["info"])


def _voice(persona: Path) -> None:
    assert load_voice(persona)[0] == DEFAULT_VOICE_TEMPLATE.format(persona_name="bob")


def _dna(persona: Path) -> None:
    assert load_creative_dna(persona)["tendencies"]


def _vocabulary(persona: Path) -> None:
    """A memory names a feeling of her own, so the missing file would be rebuilt."""
    path = persona / "emotion_vocabulary.json"
    path.unlink()
    entry = {"description": "d", "category": "persona_extension", "decay_half_life_days": 3.0, "intensity_clamp": 10.0}
    vocabulary_file.add(path, [("zorble", entry)], persona_dir=persona)
    store = MemoryStore(persona / "memories.db")
    try:
        store.create(Memory.create_new(content="x", memory_type="conversation", domain="us", emotions={"zorble": 5.0}))
        _link(path)
        vocab_heal_marker.mark_healed(path, 0)
        load_persona_vocabulary(path, store=store, persona_dir=persona)
    finally:
        store.close()
    assert vocabulary.get("zorble") is not None
    assert not vocab_heal_marker.is_healed(path, persona_dir=persona)  # a later, smaller file of hers is healed


def _restore(persona: Path) -> None:
    (persona / "felt_time_state.json.bak1").write_text('{"a": 1}', encoding="utf-8")
    assert read_json(persona / "felt_time_state.json", default=dict, recover=Recovery.RESTORE, persona_dir=persona) == {"a": 1}


@pytest.mark.parametrize(
    ("name", "use", "told"),
    [("voice.md", _voice, True), ("creative_dna.json", _dna, True), ("emotion_vocabulary.json", _vocabulary, True),
     ("felt_time_state.json", _restore, False)],
    ids=["voice", "dna", "vocabulary", "restore"],
)
def test_nothing_is_written_at_a_gone_link(persona: Path, caplog, name: str, use, told: bool) -> None:
    path = persona / name
    _link(path)

    use(persona)

    assert path.is_symlink() and not path.exists()
    assert f"{name} is a link to a place that is not there" in caplog.text
    assert _told(persona) == ([name] if told else [])
    if told:
        press = {"question": "replace", "answer": "close", "files": [name]}
        (persona / "question_request_0000000000001.json").write_text(json.dumps(press), encoding="utf-8")
        unreadable.run_unreadable_pass(persona)
        question_notice.link_gone(path, persona)
        assert _told(persona) == []  # closed stays closed
        unreadable.run_unreadable_pass(persona, at_start=True)
        assert _told(persona) == [name]  # until the next start
        (paths.get_home() / "gone").mkdir()
        path.write_text("{}", encoding="utf-8")  # through the link: the target is back
        unreadable.run_unreadable_pass(persona)
        assert _told(persona) == []


def test_a_bridge_start_writes_neither_settings_file_over_a_gone_link(persona: Path) -> None:
    (persona / "active_conversations").mkdir()
    links = [persona / "persona_config.json", paths.get_home() / tunables.FILE_NAME]
    for path in links:
        _link(path)

    with TestClient(build_app(persona_dir=persona, background_threads=False)):
        pass
    unreadable.run_unreadable_pass(persona)

    assert [path.is_symlink() and not path.exists() for path in links] == [True, True]
    assert _told(persona) == ["persona_config.json", "tunables.toml"]  # the home file is looked at in the home
    for path in links:
        path.unlink()
    unreadable.run_unreadable_pass(persona)
    assert _told(persona) == []


@pytest.mark.parametrize(
    ("linked", "others", "loads"),
    [("identity_ed25519.key", False, False), ("identity_ed25519.key", True, False),
     ("identity_ed25519.copy.key", True, True), ("identity_fingerprint.json", True, True)],
    ids=["key-alone", "key", "copy", "record"],
)
def test_the_link_key_is_never_written_over_a_gone_link(persona: Path, linked: str, others: bool, loads: bool) -> None:
    key_id = identity.KindledIdentity.load_or_create(persona).key_id if others else None
    path = persona / "kindled_link" / linked
    _link(path)

    if loads:
        assert identity.KindledIdentity.load_or_create(persona).key_id == key_id
    else:
        with pytest.raises(JsonFileError):
            identity.KindledIdentity.load_or_create(persona)

    assert path.is_symlink() and not path.exists()
    assert _told(persona) == ([] if loads else ["kindled_link/identity_ed25519.key"])
