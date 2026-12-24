"""#428: a prompt block whose data can't be read is left out of the turn, and the log says so.

Every case damages what a block really reads (a file, a table, a stored row) and assembles the whole tail with
`build_volatile_context`, so the test goes through the path a chat turn takes. Temp persona dirs only.
"""

from __future__ import annotations

import json
import logging
import shutil
import sqlite3
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

import pytest

from brain.attunement.schemas import CurrentRead
from brain.behavioral.log import append_behavioral_event
from brain.chat.prompt import build_system_message, build_volatile_context
from brain.emotion.engine import Reading
from brain.engines.daemon_state import DaemonState
from brain.felt_time.state import FeltTimeState, persist
from brain.memory import known_names
from brain.memory.store import Memory, MemoryStore
from brain.narrative_memory.arc import Arc
from brain.narrative_memory.state import ArcsState, save_state
from brain.self_model.gap import Gap
from brain.self_model.state import SelfModelState
from brain.self_model.state import save as save_self_model
from brain.soul.crystallization import Crystallization
from brain.soul.store import SoulStore
from brain.utils import log_throttle
from brain.works import Work
from brain.works.store import WorksStore

_RARE = "anchor basket candle drawer engine fabric garden hammer island jacket"
# Ten rare words fill the first keyword search; "weather" is in more memories, so it is left for the second one.
_MESSAGE = f"Marlowe {_RARE} weather"
_AUDIT_ID = "audit-1"


def _memory(content: str, memory_type: str = "conversation") -> Memory:
    return Memory.create_new(content=content, memory_type=memory_type, domain="us")


def populate(persona: Path) -> None:
    """A persona where every block of the tail has something to show."""
    persona.mkdir(parents=True)
    now = datetime.now(UTC)
    stamp = now.isoformat()
    store = MemoryStore(persona / "memories.db")
    try:
        store.create(_memory(f"near the door: {_RARE}"))
        store.create(_memory("Marlowe came to tea"))
        for n in range(3):
            store.create(_memory(f"weather note {n}"))
        store.create(_memory("how tides work", "research"))
        journal = _memory("a private line", "journal_entry")
        journal.metadata = {"source": "manual"}
        store.create(journal)
    finally:
        store.close()
    known_names.admit_names(persona, ["Marlowe"], "tool")
    soul = SoulStore(persona / "crystallizations.db")
    try:
        soul.create(Crystallization("c1", "the light left on", "storge", "it stayed", now))
    finally:
        soul.close()
    works = WorksStore(persona / "works.db")
    try:
        works.insert(
            Work(id="0123456789ab", title="Salt", type="story", created_at=now, session_id=None, word_count=2,
                 summary=None, disposition="private", origin="maker"),
            content="a story",
        )
    finally:
        works.close()
    persist(FeltTimeState(lived_age_hours=200.0), persona)
    arc = Arc(
        id="a1", state="open", seed_anchor_type="dream", seed_anchor_ref="dreams.log.jsonl:1", seed_memory_ids=("m1",),
        title="an open thread", opened_at_iso=stamp, lived_age_at_open=0.0, last_extended_at_iso=stamp,
        closed_at_iso=None, lived_age_at_close=None, members=(), max_member_emotion_normalised=0.8,
    )
    save_state(persona, ArcsState(open={"a1": arc}))
    gap = Gap(per_channel={"joy": 2.0}, magnitude=2.0, unnamed_pressure=0.0, note="a drift", status="open",
              first_seen_ts=stamp, last_seen_ts=stamp, sustained_ticks=1, channel_cooldowns={}, directions={"joy": 1})
    save_self_model(persona, SelfModelState(current_gap=gap))
    read = CurrentRead(stamp, "t1", "warm", "short lines", "slow", "long gaps", 0.5, 0.5, "winding down", "1")
    (persona / "attunement").mkdir(exist_ok=True)
    (persona / "attunement" / "current_read.json").write_text(json.dumps(read.__dict__), encoding="utf-8")
    append_behavioral_event(persona / "behavioral_log.jsonl", kind="climax_event", name="crest", timestamp=now)
    row = {
        "audit_id": _AUDIT_ID, "candidate_id": "i1", "ts": stamp, "kind": "message", "subject": "the boat",
        "tone_rendered": "hello", "decision": "send_quiet", "decision_reasoning": "", "gate_check": {},
        "delivery": {"delivered_at": stamp, "state_transitions": [], "current_state": "delivered"},
    }
    (persona / "initiate_audit.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")


def assemble(persona: Path, builder: Callable[..., str] = build_volatile_context) -> str:
    store = MemoryStore(persona / "memories.db", integrity_check=False)
    soul = SoulStore(persona / "crystallizations.db")
    try:
        return builder(
            persona, voice_md="plain voice", daemon_state=DaemonState(), soul_store=soul, store=store,
            user_input=_MESSAGE, reply_to_audit_id=_AUDIT_ID,
        )
    finally:
        soul.close()
        store.close()


def _sql(db: str, statement: str) -> Callable[[Path], None]:
    def run(persona: Path) -> None:
        conn = sqlite3.connect(persona / db)
        try:
            conn.execute(statement)
            conn.commit()
        finally:
            conn.close()

    return run


def _unreadable(name: str) -> Callable[[Path], None]:
    """A directory where the file should be: no process can read it, on any system or as any user."""

    def run(persona: Path) -> None:
        (persona / name).unlink(missing_ok=True)
        (persona / name).mkdir()

    return run


def _not_a_database(name: str) -> Callable[[Path], None]:
    def run(persona: Path) -> None:
        for suffix in ("-wal", "-shm"):
            (persona / (name + suffix)).unlink(missing_ok=True)
        (persona / name).write_bytes(b"this is not a database " * 200)

    return run


def _felt_time_unreadable(persona: Path) -> None:
    for path in persona.glob("felt_time_state.json*"):
        path.unlink()
    (persona / "dreams.log.jsonl").mkdir()


# (the damage, {the block named in the warning: the heading that must be gone, None for a step of the recall block}).
_CASES: list[tuple[Callable[[Path], None], dict[str, str | None]]] = [
    (_unreadable("creative_dna.json"), {"creative dna": "── creative dna"}),
    (_unreadable("initiate_audit.jsonl"),
     {"outbound recall": "Recent outbound:", "reply to outbound": "── replying to your earlier outbound"}),
    (_sql("crystallizations.db", "UPDATE crystallizations SET crystallized_at = 'never'"), {"soul highlights": "soul:\n"}),
    (_felt_time_unreadable, {"felt time": "felt time\n"}),
    (_unreadable("arcs_state.json"), {"current arc": "arcs\n"}),
    (_unreadable("attunement/current_read.json"), {"attunement": "# What you sense"}),
    (_unreadable("behavioral_log.jsonl"), {"recent growth": "── recent growth"}),
    # A database that fails its integrity check stops the app (#838 spec 8.5), so these two cannot be opened instead.
    (_unreadable("works.db"), {"maker awareness": "── what you've been making"}),
    (_sql("memories.db", "UPDATE memories SET content = x'ff00' WHERE memory_type = 'research'"),
     {"research awareness": "── what you've been turning over"}),
    (_unreadable("hebbian.db"), {"recall: association weights": None}),
    (_sql("memories.db", "UPDATE memories SET created_at = 'never' WHERE content = 'weather note 1'"),
     {"recall: extra words": None}),
    (_sql("memories.db", "UPDATE memories SET created_at = 'never' WHERE content LIKE '%door%' OR content LIKE '%tea'"),
     {"recall: keyword search": "near the door", "recall: name search": "came to tea"}),
]


@pytest.fixture
def template(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, emotion_engine_stub) -> Path:
    monkeypatch.setenv("KINDLED_HOME", str(tmp_path))
    emotion_engine_stub.readings = {"joy": Reading(6.0, 5.0, 1.0, 0)}
    persona = tmp_path / "template" / "nell"
    populate(persona)
    return persona


def _warnings(caplog: pytest.LogCaptureFixture, block: str) -> list[logging.LogRecord]:
    return [
        r for r in caplog.records
        if r.levelno >= logging.WARNING and r.name == "brain.chat.prompt" and f"{block} failed" in r.getMessage()
    ]


def test_a_block_that_cannot_be_read_is_left_out_and_warned_about_once(
    template: Path, tmp_path: Path, emotion_engine_stub, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(log_throttle, "_last", {})
    healthy = assemble(template)
    fresh = tmp_path / "fresh" / "nell"
    fresh.mkdir(parents=True)
    assemble(fresh)
    # Neither a working persona nor a new one, whose files do not exist yet, is a failure.
    assert not _warnings(caplog, "")
    problems: list[str] = []

    def check(persona: Path, expected: dict[str, str | None]) -> None:
        monkeypatch.setattr(log_throttle, "_last", {})
        caplog.clear()
        try:
            turns = [assemble(persona), assemble(persona)]
        except Exception as exc:  # noqa: BLE001 - reported with the other cases
            problems.append(f"{list(expected)}: the turn did not build ({exc!r})")
            return
        for block, heading in expected.items():
            found = _warnings(caplog, block)
            if len(found) != 1 or not found[0].exc_info:
                problems.append(f"{block}: {len(found)} warning(s) over two turns, wanted one with its traceback")
            if heading and heading not in healthy:
                problems.append(f"{block}: {heading!r} is missing from the healthy prompt, so its absence proves nothing")
            if heading and any(heading in turn for turn in turns):
                problems.append(f"{block}: {heading!r} is still in the prompt")
        if not all("── visible reply" in turn for turn in turns):
            problems.append(f"{list(expected)}: the reply frame is missing")

    for n, (damage, expected) in enumerate(_CASES):
        persona = tmp_path / f"case{n}" / "nell"
        shutil.copytree(template, persona)
        damage(persona)
        check(persona, expected)

    def no_answer() -> None:
        raise RuntimeError("engine state unusable")

    # The real engine's `read` swallows a damaged state file and answers nothing, so only a raising engine reaches these two.
    monkeypatch.setattr(emotion_engine_stub, "read", no_answer)
    check(template, {"body": "── body ──", "emotion summary": "current emotions:"})

    # The self-model's own loader repairs or reports every fault of its file (#838) and never raises, so only the render can.
    monkeypatch.setattr("brain.self_model.ambient.render_block", lambda *_a, **_k: no_answer())
    check(template, {"self-model gap": "a drift"})

    assert not problems, "\n".join(problems)


def test_the_image_path_warns_for_the_blocks_it_assembles_itself(
    template: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """`build_system_message` has its own copy of these three handlers."""
    monkeypatch.setattr(log_throttle, "_last", {})
    persona = tmp_path / "image" / "nell"
    shutil.copytree(template, persona)
    _unreadable("initiate_audit.jsonl")(persona)
    _not_a_database("works.db")(persona)
    _sql("memories.db", "UPDATE memories SET content = x'ff00' WHERE memory_type = 'research'")(persona)

    message = assemble(persona, build_system_message)

    counts = {b: len(_warnings(caplog, b)) for b in ("outbound recall", "maker awareness", "research awareness")}
    assert counts == {"outbound recall": 1, "maker awareness": 1, "research awareness": 1}
    assert "── visible reply" in message


def test_an_unreadable_journal_is_not_reported_as_an_empty_week(
    template: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(log_throttle, "_last", {})
    empty = tmp_path / "empty" / "nell"
    shutil.copytree(template, empty)
    _sql("memories.db", "DELETE FROM memories WHERE memory_type = 'journal_entry'")(empty)
    _sql("memories.db", "UPDATE memories SET created_at = 'never' WHERE memory_type = 'journal_entry'")(template)

    assert "\n\n(no journal entries this week)" in assemble(empty)  # a journal that reads fine and is empty still says so
    assert not _warnings(caplog, "recent journal")

    turns = [assemble(template), assemble(template)]

    assert not [t for t in turns if "── recent journal" in t or "no journal entries" in t]
    assert all("── recent growth" in t for t in turns)
    found = _warnings(caplog, "recent journal")
    assert len(found) == 1 and found[0].exc_info


def test_a_badly_encoded_row_does_not_put_its_text_in_the_log(
    template: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """SQLite quotes the column's text in its error for a row that is not UTF-8."""
    monkeypatch.setattr(log_throttle, "_last", {})
    bad = "CAST('a secret line' || x'ff' AS TEXT)"
    _sql("memories.db", f"UPDATE memories SET content = {bad} WHERE memory_type = 'journal_entry'")(template)
    _sql("crystallizations.db", f"UPDATE crystallizations SET moment = {bad}")(template)

    with caplog.at_level(logging.DEBUG):
        turns = [assemble(template), assemble(template)]  # the second failure logs at DEBUG

    assert not [t for t in turns if "── recent journal" in t or "soul:\n" in t]
    for block in ("recent journal", "soul highlights"):
        (found,) = _warnings(caplog, block)
        trace = logging.Formatter().format(found)
        assert "OperationalError" in trace and "store.py" in trace  # what failed, and where
    assert "secret line" not in caplog.text
