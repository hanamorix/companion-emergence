"""#428: supervisor reads that fall back to a safe default on error say so in the log, once per interval."""

from __future__ import annotations

import logging
import sqlite3
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import pytest

from brain.bridge import supervisor
from brain.memory.store import Memory, MemoryStore
from brain.soul.crystallization import Crystallization
from brain.soul.store import SoulStore
from brain.utils import log_throttle


class _Provider:
    def __init__(self) -> None:
        self.prompts: list[str] = []

    def complete(self, prompt: str) -> str:
        self.prompts.append(prompt)
        return '{"should_propose": false}'


def _boom(*_a: object, **_k: object) -> None:
    raise RuntimeError("state unusable")


def test_a_failed_read_warns_once_and_the_tick_goes_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setenv("KINDLED_HOME", str(tmp_path))
    provider = _Provider()
    bus = SimpleNamespace(publish=lambda _event: None)

    def voice(persona: Path) -> None:
        supervisor._run_voice_reflection_tick(persona, provider, bus)
        assert "Recent crystallizations:" in provider.prompts[-1] and "Recent dreams:" in provider.prompts[-1]

    def felt_time(persona: Path) -> None:
        drivers = supervisor._derive_intensity_drivers(persona, chat_turns_in_tick=0, wall_clock_s_in_tick=60.0)
        assert drivers.narrative_weight == 0.0

    def review(persona: Path) -> None:
        supervisor._run_initiate_review_tick(persona, provider, bus)

    def junk(name: str) -> Callable[[Path], None]:
        return lambda persona: (persona / name).write_bytes(b"this is not a database " * 200)

    # (what the warning names, the damage, the supervisor step that reads it). The last two reads swallow every damaged
    # file themselves, so only a raising reader gets to the supervisor's own handler.
    cases: list[tuple[str, Callable[[Path], None], Callable[[Path], None]]] = [
        ("recent crystallizations", junk("crystallizations.db"), voice),
        ("recent dreams", junk("memories.db"), voice),
        ("narrative weight", lambda persona: (persona / "arcs_state.json").mkdir(), felt_time),
        ("user presence", lambda _p: monkeypatch.setattr(supervisor, "compute_user_presence", _boom), review),
        ("energy level", lambda _p: monkeypatch.setattr("brain.felt_time.state.read_energy_level", _boom), review),
    ]
    problems: list[str] = []
    for n, (what, damage, step) in enumerate(cases):
        persona = tmp_path / "personas" / f"p{n}"
        persona.mkdir(parents=True)
        damage(persona)
        monkeypatch.setattr(log_throttle, "_last", {})
        caplog.clear()
        try:
            step(persona)
            step(persona)
        except Exception as exc:  # noqa: BLE001 - reported with the other cases
            problems.append(f"{what}: the step did not finish ({exc!r})")
            continue
        found = [
            r for r in caplog.records
            if r.levelno >= logging.WARNING and r.name == supervisor.__name__ and f"{what} read failed" in r.getMessage()
        ]
        if len(found) != 1 or not (found[0].exc_info or "Traceback" in found[0].getMessage()):
            problems.append(f"{what}: {len(found)} warning(s) over two runs, wanted one with its traceback")
    assert not problems, "\n".join(problems)


def test_a_badly_encoded_row_does_not_put_its_text_in_the_log(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """SQLite quotes the column's text in its error for a row that is not UTF-8."""
    monkeypatch.setenv("KINDLED_HOME", str(tmp_path))
    monkeypatch.setattr(log_throttle, "_last", {})
    persona = tmp_path / "personas" / "nell"
    persona.mkdir(parents=True)
    memories = MemoryStore(persona / "memories.db")
    memories.create(Memory.create_new(content="x", memory_type="dream", domain="self"))
    memories.close()
    soul = SoulStore(persona / "crystallizations.db")
    soul.create(Crystallization("c1", "x", "storge", "it stayed", datetime.now(UTC)))
    soul.close()
    for db, table, column in (("memories.db", "memories", "content"), ("crystallizations.db", "crystallizations", "moment")):
        conn = sqlite3.connect(persona / db)
        conn.execute(f"UPDATE {table} SET {column} = CAST('a secret line' || x'ff' AS TEXT)")
        conn.commit()
        conn.close()

    with caplog.at_level(logging.DEBUG):
        for _ in range(2):  # the second failure logs at DEBUG
            supervisor._run_voice_reflection_tick(persona, _Provider(), SimpleNamespace(publish=lambda _event: None))

    for what in ("recent crystallizations", "recent dreams"):
        (found,) = [r for r in caplog.records if r.levelno >= logging.WARNING and f"{what} read failed" in r.getMessage()]
        assert "OperationalError" in found.getMessage() and "store.py" in found.getMessage()
    assert "secret line" not in caplog.text
