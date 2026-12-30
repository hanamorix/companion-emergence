"""#838 step 36 (spec 8.13, S73, acceptance A-61), narrowed by B108: the graveyard guard.

A memory that returns after a restore (the replay could not run) and is forgotten again gets a second line in
``forgotten_memories.jsonl`` only if its text differs, and only the newest line is read; the graveyard is read once per
forgetting pass.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from brain import dev_constants
from brain.felt_time.state import FeltTimeState
from brain.felt_time.state import persist as persist_felt_time
from brain.forgetting import FORGETTING_STATE_FILENAME, graveyard, run_pass
from brain.forgetting.graveyard import GRAVEYARD_FILENAME
from brain.forgetting.salience import SalienceInputs
from brain.health.json_io import write_json
from brain.health.jsonl_reader import UnloadableJsonlLineError
from brain.memory.store import Memory, MemoryStore

INPUTS = SalienceInputs(emotion=0, hebbian=0, recall=0, soul=0, freshness=0)
# Valid JSON the parser cannot load (an integer past the digit limit): read_all raises on it (S75, #646).
UNLOADABLE = b'{"a": ' + b"1" * 4301 + b"}\n"


def _memory(mem_id: str) -> Memory:
    m = Memory.create_new(content=f"body of {mem_id}", memory_type="episodic", domain="chat", emotions={})
    object.__setattr__(m, "id", mem_id)
    object.__setattr__(m, "created_at", datetime.now(UTC) - timedelta(days=40))
    return m


def _persona(tmp_path: Path, ids: list[str]) -> Path:
    """A persona whose memories are fading with one low pass counted, so the next pass loses each of them."""
    persist_felt_time(FeltTimeState(lived_age_hours=100.0, last_tick_ts="2026-05-18T00:00:00+00:00"), tmp_path)
    _add_fading(tmp_path, ids)
    return tmp_path


def _add_fading(persona: Path, ids: list[str]) -> None:
    store = MemoryStore(persona / "memories.db")
    for mem_id in ids:
        store.create(_memory(mem_id))
        store.fade(mem_id, summary="faded")
    store.close()
    state_path = persona / FORGETTING_STATE_FILENAME
    state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else {}
    state.update(dict.fromkeys(ids, 1))
    write_json(state_path, state)


def _append(persona: Path, mem_id: str, **kwargs) -> bool:
    return graveyard.append(
        persona, memory=_memory(mem_id), salience_at_drop=0.05, inputs=INPUTS, lived_age_hours=1.0, reason="x", **kwargs
    )


def _lines(persona: Path) -> list[bytes]:
    path = persona / GRAVEYARD_FILENAME
    return path.read_bytes().splitlines() if path.exists() else []


def _ids(persona: Path) -> list[str]:
    return [json.loads(line)["memory_id"] for line in _lines(persona)]


def _remaining(persona: Path) -> set[str]:
    store = MemoryStore(persona / "memories.db")
    try:
        rows = store._conn.execute("SELECT id FROM memories").fetchall()
    finally:
        store.close()
    return {r[0] for r in rows}


def _rows(persona: Path) -> list[dict]:
    log = persona / dev_constants.HEARTBEAT_LOG_NAME
    return [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()] if log.exists() else []


@pytest.fixture
def count_reads(monkeypatch):
    calls: list[Path] = []
    real = graveyard.read_all

    def spy(persona_dir):
        calls.append(persona_dir)
        return real(persona_dir)

    monkeypatch.setattr(graveyard, "read_all", spy)
    return calls


def test_c1_a_returned_memory_forgotten_again_with_another_text_is_shown_once_with_the_newer(tmp_path, count_reads):
    persona = _persona(tmp_path, ["mem_a", "mem_b"])
    assert _append(persona, "mem_a") is True  # the line from its first forgetting, before the restore
    before = _lines(persona)
    assert len(before) == 1
    count_reads.clear()

    summary = run_pass(persona, event_bus=MagicMock())

    assert summary["lost"] == 2
    after = _lines(persona)
    assert after[0] == before[0]  # the first line is untouched
    assert _ids(persona) == ["mem_a", "mem_a", "mem_b"]  # "faded" is not the text of mem_a's first line
    assert [(e["memory_id"], e["summary"]) for e in graveyard.read_all(persona)] == [("mem_a", "faded"), ("mem_b", "faded")]
    assert _remaining(persona) == set()


@pytest.mark.no_base_failure(reason="control arm: a first forgetting wrote its line before the guard too; the guard must not remove it")
def test_c3_a_first_forgetting_still_writes_its_line(tmp_path):
    persona = _persona(tmp_path, ["mem_a"])
    run_pass(persona, event_bus=MagicMock())
    entry = json.loads(_lines(persona)[0])
    assert entry["memory_id"] == "mem_a"
    assert entry["summary"] == "faded"
    assert entry["graveyard_reason"].startswith("salience<")


def test_c2_the_ids_are_read_once_per_pass_not_once_per_memory(tmp_path, count_reads):
    persona = _persona(tmp_path, ["mem_a", "mem_b", "mem_c"])
    summary = run_pass(persona, event_bus=MagicMock())
    assert summary["lost"] == 3
    assert len(count_reads) == 1
    assert _ids(persona) == ["mem_a", "mem_b", "mem_c"]


@pytest.mark.no_base_failure(reason="pins that the read is lazy; the base never read the graveyard in a pass, so it holds there by construction")
def test_c6_a_pass_that_loses_nothing_does_not_read_the_graveyard(tmp_path, count_reads):
    persona = _persona(tmp_path, [])
    store = MemoryStore(persona / "memories.db")
    store.create(_memory("mem_active"))  # an active memory: the pass fades it, nothing is lost
    store.close()
    summary = run_pass(persona, event_bus=MagicMock())
    assert summary["lost"] == 0
    assert count_reads == []


def test_c4_append_writes_no_line_for_a_held_id_and_returns_false(tmp_path):
    assert _append(tmp_path, "mem_a") is True
    first = _lines(tmp_path)
    assert _append(tmp_path, "mem_a") is False
    assert _lines(tmp_path) == first


def test_c4_a_supplied_map_is_used_without_a_read_and_a_written_text_joins_it(tmp_path, count_reads):
    held: dict[str, str] = {}
    assert _append(tmp_path, "mem_a", held=held) is True
    assert held == {"mem_a": "body of mem_a"}
    assert _append(tmp_path, "mem_a", held=held) is False
    assert count_reads == []
    assert _ids(tmp_path) == ["mem_a"]


def test_only_the_last_line_of_an_id_is_read_and_searched(tmp_path):
    lines = [
        {"memory_id": "mem_a", "summary": "walrus", "forgotten_at_iso": "2026-02-02"},
        {"memory_id": "mem_a", "summary": "otter", "forgotten_at_iso": "2026-01-01"},  # last in the file, dated earlier
        {"summary": "no id"},
        {"memory_id": 7, "summary": "not text"},
        {"memory_id": 7, "summary": "not text"},
    ]
    (tmp_path / GRAVEYARD_FILENAME).write_text("".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8")
    assert graveyard.read_all(tmp_path) == lines[1:]
    assert graveyard.search(tmp_path, "walrus otter") == [lines[1]]


def test_c5_a_graveyard_that_cannot_be_read_skips_the_guard_and_reports_once(tmp_path, count_reads):
    persona = _persona(tmp_path, ["mem_a", "mem_b"])
    (persona / GRAVEYARD_FILENAME).write_bytes(UNLOADABLE)
    with pytest.raises(UnloadableJsonlLineError):  # the apparatus: the unloadable line really makes the reader raise
        graveyard.read_all(persona)
    count_reads.clear()

    summary = run_pass(persona, event_bus=MagicMock())

    assert summary["lost"] == 2  # the pass went on
    assert len(count_reads) == 1  # one failed read for two losses
    assert _lines(persona)[0] == UNLOADABLE.rstrip(b"\n")
    assert [json.loads(line)["memory_id"] for line in _lines(persona)[1:]] == ["mem_a", "mem_b"]  # written as before
    rows = _rows(persona)
    assert len(rows) == 1
    anomaly = rows[0]["anomalies"][0]
    assert (anomaly["kind"], anomaly["action"], anomaly["file"]) == ("io_fault", "alarmed_unrecoverable", GRAVEYARD_FILENAME)

    # A second failing pass in the same process reads once more and adds no second row (the 6-hour throttle).
    _add_fading(persona, ["mem_c"])
    count_reads.clear()
    assert run_pass(persona, event_bus=MagicMock())["lost"] == 1
    assert len(count_reads) == 1
    assert len(_rows(persona)) == 1
