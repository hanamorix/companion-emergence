"""#838 step 9: a read of a persona file names its folder, so a damaged file is kept aside and reported, one row each."""

from __future__ import annotations

import contextlib
import gzip
import json
import os
from datetime import UTC, datetime
from pathlib import Path

import pytest

from brain.bridge.persisted_cadence import load_cadence
from brain.chat.voice import load_voice, read_own_voice
from brain.dev_constants import HEARTBEAT_LOG_NAME
from brain.emotion import vocabulary_file
from brain.engines.daemon_state import load_daemon_state
from brain.engines.heartbeat import HeartbeatConfig
from brain.forgetting import graveyard
from brain.health.json_io import (
    Recovery,
    iter_jsonl,
    read_jsonl,
    read_jsonl_tail,
    read_keeping_damaged,
)
from brain.initiate.reflection import build_system_message
from brain.initiate.voice_reflection import run_voice_reflection_tick
from brain.paths import cadence_state_path
from brain.persona_config import PersonaConfig
from brain.soul import review as soul_review
from brain.utils.memory import days_since_human


@pytest.fixture
def persona(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("KINDLED_HOME", str(tmp_path))
    folder = tmp_path / "personas" / "Nell"
    folder.mkdir(parents=True)
    return folder


def _rows(persona: Path) -> list[dict]:
    log = persona / HEARTBEAT_LOG_NAME
    if not log.exists():
        return []
    return [a for line in log.read_text(encoding="utf-8").splitlines() for a in json.loads(line)["anomalies"]]


def _kept(persona: Path, name: str) -> list[bytes]:
    return [p.read_bytes() for p in (persona / "damaged_files").glob(f"*/{name}")]


@pytest.mark.parametrize(
    ("name", "good", "read"),
    [
        (
            "persona_config.json",
            b'{"provider": "claude-cli", "searcher": "ddgs", "user_name": "Bob"}',
            lambda p: PersonaConfig.load(p / "persona_config.json", persona_dir=p),
        ),
        (
            "heartbeat_config.json",
            b"{}",
            lambda p: HeartbeatConfig.load(p / "heartbeat_config.json", persona_dir=p),
        ),
        ("daemon_state.json", b"{}", load_daemon_state),
        (
            "emotion_vocabulary.json",
            b'{"version": 1, "emotions": []}',
            lambda p: vocabulary_file.repair(p / "emotion_vocabulary.json", persona_dir=p),
        ),
        ("voice.md", b"I am Nell.\n", load_voice),
    ],
    ids=["persona-config", "heartbeat-config", "daemon-state", "vocabulary", "voice"],
)
def test_a_damaged_file_is_restored_kept_aside_and_rowed_once(persona: Path, name: str, good: bytes, read) -> None:
    (persona / name).write_bytes(good)
    (persona / f"{name}.bak1").write_bytes(good)
    read(persona)
    assert _rows(persona) == [] and (persona / name).read_bytes() == good  # a healthy file reads as before
    (persona / name).write_bytes(b"\x00broken")

    read(persona)

    assert (persona / name).read_bytes() == good
    assert _kept(persona, name) == [b"\x00broken"]
    assert [(row["file"], row["action"]) for row in _rows(persona)] == [(name, "restored_from_bak1")]


@pytest.mark.parametrize(
    "read",
    [
        lambda p, path: list(iter_jsonl(path, persona_dir=p)),
        lambda p, path: read_jsonl(path, persona_dir=p),
        lambda p, path: read_jsonl_tail(path, 3, persona_dir=p),
        # names its folder itself (it keeps damaged lines there): with none, the read it makes has nothing to name
        lambda p, path: p and read_keeping_damaged(path, p),
    ],
    ids=["iter", "read", "tail", "keeping-damaged"],
)
def test_an_unreadable_jsonl_file_is_rowed_only_when_the_folder_is_named(persona: Path, read) -> None:
    (persona / "x.jsonl").mkdir()  # opening a folder is an I/O fault
    with contextlib.suppress(OSError):
        read(None, persona / "x.jsonl")
    assert _rows(persona) == []

    with contextlib.suppress(OSError):
        read(persona, persona / "x.jsonl")

    assert [(row["file"], row["kind"]) for row in _rows(persona)] == [("x.jsonl", "io_fault")]


def test_a_gzip_stream_that_does_not_decompress_is_not_rowed_as_an_io_fault(persona: Path) -> None:
    (persona / "x.jsonl.gz").write_bytes(gzip.compress(b'{"a": 1}\n')[:-6])
    list(iter_jsonl(persona / "x.jsonl.gz", persona_dir=persona))
    assert _rows(persona) == []


def test_the_alarm_log_read_under_its_own_lock_writes_no_row_into_itself(persona: Path) -> None:
    """The row's append takes the log's lock: a row from a read made under that lock would wait for itself."""
    (persona / HEARTBEAT_LOG_NAME).mkdir()
    with pytest.raises(OSError):
        list(iter_jsonl(persona / HEARTBEAT_LOG_NAME, recover=Recovery.RAISE, persona_dir=persona))
    assert list((persona / HEARTBEAT_LOG_NAME).iterdir()) == []
    assert not (persona / f"{HEARTBEAT_LOG_NAME}.lock").exists()


@pytest.mark.parametrize("read_only", [True, False], ids=["dry-run", "real-run"])
@pytest.mark.parametrize(
    ("name", "read"),
    [
        ("soul_candidates.jsonl", lambda p, ro: soul_review._load_soul_candidates(p, read_only=ro)),
        ("forgotten_memories.jsonl", lambda p, ro: graveyard.read_all(p, read_only=ro)),
    ],
    ids=["soul-candidates", "graveyard"],
)
def test_a_dry_run_writes_no_row_for_an_unreadable_file(persona: Path, name: str, read, read_only: bool) -> None:
    (persona / name).mkdir(parents=True)
    with contextlib.suppress(OSError):
        read(persona, read_only)
    assert bool(_rows(persona)) is not read_only


def test_an_unreadable_cadence_file_is_rowed(persona: Path) -> None:
    cadence_state_path(persona, "c.json").mkdir(parents=True)
    load_cadence(persona, "c.json")

    assert [(row["file"], row["kind"]) for row in _rows(persona)] == [("c.json", "io_fault")]


@pytest.mark.parametrize(
    ("damaged", "backup", "expected"),
    [
        (b"\x00", None, ""),
        (b"\x00", b"I am Nell.\n", "I am Nell.\n"),
        (b"I am Nell.\n", None, "I am Nell.\n"),
    ],
    ids=["no-backup", "backup", "healthy"],
)
def test_the_persona_voice_is_never_the_starter_template(
    persona: Path, damaged: bytes, backup: bytes | None, expected: str
) -> None:
    (persona / "voice.md").write_bytes(damaged)
    if backup is not None:
        (persona / "voice.md.bak1").write_bytes(backup)
    assert read_own_voice(persona) == expected


@pytest.mark.skipif(os.name != "posix" or os.geteuid() == 0, reason="needs a file the user may not read")
@pytest.mark.parametrize("read_only", [True, False], ids=["dry-run", "real-run"])
def test_a_dry_run_writes_no_row_for_an_unreadable_conversation(persona: Path, read_only: bool) -> None:
    buffer = persona / "active_conversations" / "s1.jsonl"
    buffer.parent.mkdir()
    buffer.write_bytes(b"{}\n")
    buffer.chmod(0)
    days_since_human(datetime.now(UTC), persona_dir=persona, read_only=read_only)
    assert bool(_rows(persona)) is not read_only


def test_the_outreach_gate_gets_no_template_as_the_voice_anchor(persona: Path) -> None:
    (persona / "voice.md").write_bytes(b"\x00")
    system = build_system_message(companion_name="Nell", user_name="Bob", voice_template_path=persona / "voice.md")
    assert "=== Your voice ===" not in system


def test_no_voice_file_reads_as_no_voice_and_creates_none(persona: Path) -> None:
    assert read_own_voice(persona) == ""
    assert not (persona / "voice.md").exists()


def test_voice_reflection_sends_no_template_for_a_damaged_voice(persona: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (persona / "voice.md").write_bytes(b"\x00")
    prompts: list[str] = []

    class Provider:
        def complete(self, prompt: str, *a, **k) -> str:
            prompts.append(prompt)
            return "{}"

        generate = complete

    evidence = [{"ts": "2026-01-01T00:00:00Z", "text": "x"}] * 3
    run_voice_reflection_tick(
        persona,
        provider=Provider(),
        crystallizations=evidence,
        dreams=evidence,
        companion_name="Nell",
    )

    starter = load_voice(persona)[0]
    assert prompts and all(starter not in prompt for prompt in prompts)
