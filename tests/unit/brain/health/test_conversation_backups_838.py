"""#838 step 29 (spec 4.1, 7.8, A-64, build answer B16Q3): the daily copy of each conversation file and its put-back, and the
damaged lines kept aside by every step that rewrites or deletes a buffer.

Synthetic conversations in a synthetic persona folder only.
"""

from __future__ import annotations

import base64
import importlib
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from brain import dev_constants
from brain.bridge import supervisor
from brain.bridge.chat import ChatResponse
from brain.chat.compaction import cascade_conversation, compact_conversation
from brain.chat.compaction_migration import _migrate_one_session_sections
from brain.chat.rollover import perform_rollover
from brain.health import daily_copy
from brain.health.daily_copy import run_daily_copies
from brain.health.json_io import split_jsonl
from brain.ingest.buffer import (
    acquire_compaction_lock,
    append_archive,
    ingest_turn,
    read_archive,
    read_session,
    write_cursor,
    write_rolled_to,
)
from brain.ingest.pipeline import _delete_ghost_buffer, close_session
from brain.memory.hebbian import HebbianMatrix
from brain.memory.store import MemoryStore
from brain.utils import log_throttle

SID = "sess_one"
NEXT = "sess_two"
BASE = datetime.now(UTC) - timedelta(days=5)


class _Provider:
    """Answers a fold prompt with a short memory and an extraction with no items."""

    def generate(self, prompt: str, *, system: str | None = None, **kw) -> str:
        return "[]" if "JSON" in prompt else "a short faded memory of it"

    def name(self) -> str:
        return "stub"

    def chat(self, messages, *, tools=None, options=None):
        return ChatResponse(content="[]", tool_calls=())


@pytest.fixture(autouse=True)
def _fresh_throttle(monkeypatch):
    monkeypatch.setattr(log_throttle, "_last", {})


@pytest.fixture
def persona(tmp_path) -> Path:
    folder = tmp_path / "home" / "personas" / "Bob"
    (folder / "active_conversations").mkdir(parents=True)
    (folder / "persona_config.json").write_text('{"provider": "fake", "searcher": "fake"}', encoding="utf-8")
    return folder


def _row(text: str, minute: int = 0, speaker: str = "user", sid: str = SID) -> dict:
    return {"session_id": sid, "speaker": speaker, "text": text, "ts": (BASE + timedelta(minutes=minute)).isoformat(timespec="seconds")}


SUMMARY = _row("what came before", 0, "summary")
ONE, TWO, THREE, FOUR = (_row(t, i) for i, t in enumerate(["one", "two", "three", "four"], start=1))


def _buffer(persona: Path, sid: str = SID) -> Path:
    return persona / "active_conversations" / f"{sid}.jsonl"


def _body(*rows: dict | bytes) -> bytes:
    return b"".join((row if isinstance(row, bytes) else json.dumps(row).encode()) + b"\n" for row in rows)


def _write(persona: Path, *rows: dict | bytes, sid: str = SID) -> None:
    _buffer(persona, sid).write_bytes(_body(*rows))


def _texts(persona: Path, sid: str = SID) -> list[str]:
    return [r["text"] for r in read_session(persona, sid)]


def _actions(persona: Path) -> list[str]:
    log = persona / dev_constants.HEARTBEAT_LOG_NAME
    if not log.exists():
        return []
    return [a["action"] for line in log.read_text().splitlines() for a in json.loads(line)["anomalies"]]


def _kept(persona: Path, pattern: str) -> list[Path]:
    return list((persona / dev_constants.DAMAGED_FILES_DIRNAME).rglob(pattern))


def _close(persona: Path) -> None:
    store = MemoryStore(persona / "memories.db")
    hebbian = HebbianMatrix(persona / "hebbian.db")
    try:
        close_session(persona, SID, store=store, hebbian=hebbian, provider=_Provider())
    finally:
        store.close()
        hebbian.close()


def _compact(persona: Path) -> None:
    write_cursor(persona, SID, FOUR["ts"])
    compact_conversation(
        persona, SID, older_than=timedelta(0), fold_existing_summary=True, provider=_Provider(), min_keep_tail=1
    )


def _cascade(persona: Path) -> None:
    write_cursor(persona, SID, FOUR["ts"])
    cascade_conversation(persona, SID, provider=_Provider(), min_keep_tail=1)


def _migrate(persona: Path) -> None:
    _migrate_one_session_sections(persona, SID, now=datetime.now(UTC))


def _rollover(persona: Path) -> None:
    write_cursor(persona, SID, FOUR["ts"])
    assert perform_rollover(persona, SID, "Bob", seed_mode="tiers_plus_tail") is not None


@pytest.mark.parametrize("change", [lambda p: ingest_turn(p, FOUR), _compact, _cascade, _rollover, _close],
                         ids=["grew", "compaction", "cascade", "rollover", "close"])
def test_what_the_app_does_itself_is_not_a_loss(persona: Path, change) -> None:
    _write(persona, SUMMARY, ONE, TWO, THREE)
    run_daily_copies(persona)
    change(persona)

    assert run_daily_copies(persona) == set()
    assert "records_put_back" not in _actions(persona)
    live = _buffer(persona)
    if live.exists():
        assert (persona / dev_constants.BACKUPS_DIRNAME / "active_conversations" / live.name).read_bytes() == live.read_bytes()


@pytest.mark.parametrize(
    ("left", "expected"),
    [
        (b"", ["what came before", "one", "two", "three"]),
        (_body(SUMMARY, ONE), ["what came before", "one", "two", "three"]),
        (_body(SUMMARY, ONE, FOUR), ["what came before", "one", "two", "three", "four"]),
        (None, ["what came before", "one", "two", "three"]),
        (_body(ONE, TWO, THREE), ["what came before", "one", "two", "three"]),
        (_body(SUMMARY, ONE, b"{torn", THREE), ["what came before", "one", "two", "three"]),
        (_body(_row("a newer memory", 9, "summary")), ["a newer memory", "one", "two", "three"]),
    ],
    ids=["emptied", "cut", "cut-and-grown", "missing", "no-summary", "damaged-line", "only-a-newer-summary"],
)
def test_lost_turns_are_put_back_ahead_of_newer_ones(persona: Path, left: bytes | None, expected: list[str]) -> None:
    _write(persona, SUMMARY, ONE, TWO, THREE)
    run_daily_copies(persona)
    if left is None:
        _buffer(persona).unlink()
    else:
        _buffer(persona).write_bytes(left)

    run_daily_copies(persona)
    run_daily_copies(persona)  # quiet: nothing is put back or reported twice

    assert _texts(persona) == expected
    assert _actions(persona).count("records_put_back") == 1
    assert [p.read_bytes() for p in _kept(persona, f"{SID}.jsonl")] == [_body(SUMMARY, ONE, TWO, THREE)]


def test_equal_turns_are_counted_and_a_rejected_copy_line_is_not_taken(persona: Path) -> None:
    _write(persona, ONE, ONE, TWO, b"{torn")
    run_daily_copies(persona)
    _write(persona, ONE)

    run_daily_copies(persona)

    assert _texts(persona) == ["one", "one", "two"]
    assert b"torn" not in _buffer(persona).read_bytes()


def test_a_cut_segment_is_repaired_before_the_buffer_is_judged(persona: Path) -> None:
    _write(persona, ONE, TWO, THREE)
    run_daily_copies(persona)
    append_archive(persona, SID, [ONE, TWO])
    _write(persona, SUMMARY, THREE)  # as a compaction leaves it
    run_daily_copies(persona)
    segment = persona / "archived_conversations" / f"{SID}.000.jsonl"
    segment.write_bytes(b"")

    run_daily_copies(persona)

    assert [r["text"] for r in read_archive(persona, SID)] == ["one", "two"]
    assert _texts(persona) == ["what came before", "three"]


@pytest.mark.parametrize("unreadable", ["segment", "pointer"])
def test_a_file_that_cannot_be_read_stops_the_buffer_and_its_compaction(persona: Path, monkeypatch, unreadable: str) -> None:
    _write(persona, ONE, TWO)
    run_daily_copies(persona)
    _write(persona)
    if unreadable == "segment":
        (persona / "archived_conversations").mkdir()
        (persona / "archived_conversations" / f"{SID}.000.jsonl").mkdir()  # a folder where a file is read: an OSError
    else:
        (persona / "active_conversations" / f"{SID}.rolled_to").write_text("{torn", encoding="utf-8")
    folded: list[str] = []
    monkeypatch.setattr("brain.chat.compaction.cascade_conversation", lambda _p, sid, **kw: folded.append(sid))

    supervisor._run_compaction_tick(persona, _Provider())

    assert _buffer(persona).read_bytes() == b""
    assert folded == []
    assert "alarmed_unrecoverable" in _actions(persona)


def test_a_held_compaction_marker_leaves_the_put_back_for_the_next_run(persona: Path) -> None:
    _write(persona, ONE, TWO)
    run_daily_copies(persona)
    _write(persona, ONE)
    assert acquire_compaction_lock(persona, SID)

    assert run_daily_copies(persona) == {SID}
    assert _texts(persona) == ["one"]


def test_the_conversation_that_continued_is_made_whole_first(persona: Path) -> None:
    """The old buffer is gone and its turns are in its successor, which was emptied: they come back there, once."""
    _write(persona, ONE, TWO)
    run_daily_copies(persona)
    _write(persona, ONE, TWO, sid=NEXT)
    write_rolled_to(persona, SID, NEXT)
    _buffer(persona).unlink()
    run_daily_copies(persona)
    _write(persona, sid=NEXT)

    run_daily_copies(persona)

    assert not _buffer(persona).exists()
    assert _texts(persona, NEXT) == ["one", "two"]


@pytest.mark.parametrize("only", [None, {SID}], ids=["daily", "the-sweep's-subset"])
def test_a_waiting_continuation_holds_its_predecessor_back(persona: Path, only) -> None:
    """The successor's put-back waits (its marker is held), so the predecessor is not judged against a successor that is not whole."""
    _write(persona, ONE, TWO)
    run_daily_copies(persona)
    _write(persona, ONE, TWO, sid=NEXT)
    write_rolled_to(persona, SID, NEXT)
    _buffer(persona).unlink()
    run_daily_copies(persona)
    _write(persona, sid=NEXT)
    assert acquire_compaction_lock(persona, NEXT)

    assert daily_copy.run_conversation_copies(persona, only=only) == {SID, NEXT}
    assert not _buffer(persona).exists()


@pytest.mark.parametrize("step", ["compaction", "cascade", "close"])
def test_a_line_damaged_while_the_step_runs_is_kept_aside_too(persona: Path, step: str) -> None:
    class _Damaging(_Provider):
        def generate(self, prompt: str, *, system: str | None = None, **kw) -> str:
            with _buffer(persona).open("ab") as fh:
                fh.write(b"{torn late\n")
            return super().generate(prompt, system=system)

    _write(persona, SUMMARY, ONE, TWO, THREE, FOUR)
    write_cursor(persona, SID, FOUR["ts"])
    if step == "compaction":
        compact_conversation(persona, SID, older_than=timedelta(0), fold_existing_summary=True, provider=_Damaging(), min_keep_tail=1)
    elif step == "cascade":
        cascade_conversation(persona, SID, provider=_Damaging(), min_keep_tail=1)
    else:
        (persona / "active_conversations" / f"{SID}.cursor").unlink()
        store, hebbian = MemoryStore(persona / "memories.db"), HebbianMatrix(persona / "hebbian.db")
        try:
            close_session(persona, SID, store=store, hebbian=hebbian, provider=_Damaging())
        finally:
            store.close()
            hebbian.close()

    kept = b"".join(p.read_bytes() for p in _kept(persona, f"{SID}.damaged.jsonl"))
    assert base64.b64encode(b"{torn late") in kept


@pytest.mark.parametrize(
    ("step", "slow_part"),
    [(_migrate, "brain.chat.compaction._render_sections"), (_rollover, "brain.chat.rollover.cascade_conversation")],
    ids=["migration", "rollover"],
)
def test_a_record_damaged_between_the_first_look_and_the_rewrite_survives(persona: Path, monkeypatch, step, slow_part: str) -> None:
    """The NUL-damaged record arrives while the step's slow part runs, so only the look just before the rewrite or delete sees it."""
    late = b"\x00\x00" + json.dumps(_row("late", 9)).encode()
    module_name, name = slow_part.rsplit(".", 1)
    real = getattr(importlib.import_module(module_name), name)

    def then_damage(*args, **kwargs):
        result = real(*args, **kwargs)
        with _buffer(persona).open("ab") as fh:
            fh.write(late + b"\n")
        return result

    monkeypatch.setattr(slow_part, then_damage)
    _write(persona, SUMMARY, ONE, TWO, THREE, FOUR)

    step(persona)

    kept = b"".join(p.read_bytes() for p in _kept(persona, f"{SID}.damaged.jsonl"))
    assert base64.b64encode(late) in kept
    assert {"one", "two", "three", "four", "late"} <= _everywhere(persona)


def test_a_pointer_that_cannot_be_read_leaves_the_segments_looked_after(persona: Path) -> None:
    _write(persona, THREE)
    append_archive(persona, SID, [ONE, TWO])
    run_daily_copies(persona)
    (persona / "active_conversations" / f"{SID}.rolled_to").write_text("{torn", encoding="utf-8")
    segment = persona / "archived_conversations" / f"{SID}.000.jsonl"
    segment.write_bytes(b"")

    assert run_daily_copies(persona) == {SID}
    assert [r["text"] for r in read_archive(persona, SID)] == ["one", "two"]


def _everywhere(persona: Path) -> set[str]:
    """Every readable turn text in any buffer or archive."""
    found: set[str] = set()
    for folder in ("active_conversations", "archived_conversations"):
        for path in (persona / folder).glob("*.jsonl"):
            found.update(rec["text"] for _line, rec in split_jsonl(path.read_bytes(), path) if rec and "text" in rec)
    return found


@pytest.mark.parametrize(
    ("step", "rows"),
    [
        (_compact, None),
        (_cascade, None),
        (_migrate, None),
        (_rollover, None),
        (_close, None),
        (lambda p: _delete_ghost_buffer(p, SID), ()),
    ],
    ids=["compaction", "cascade", "migration", "rollover", "close", "ghost"],
)
def test_a_step_that_rewrites_or_deletes_a_buffer_keeps_its_damaged_lines(persona: Path, step, rows) -> None:
    """``rows`` None: a whole conversation around the damaged lines; (): the damaged lines alone, which reads as a ghost only
    until the NUL-damaged record is recovered."""
    damaged = (b"{torn", b"\x00\x00" + json.dumps(TWO).encode())
    _write(persona, *((SUMMARY, ONE, *damaged, THREE, FOUR) if rows is None else damaged))

    step(persona)

    kept = b"".join(p.read_bytes() for p in _kept(persona, f"{SID}.damaged.jsonl"))
    assert base64.b64encode(b"{torn") in kept and base64.b64encode(damaged[1]) in kept
    assert "two" in _everywhere(persona)  # the recovered record is in a buffer or an archive


@pytest.mark.parametrize(
    ("left", "copied", "stays", "work"),
    [
        (_body(b"{torn"), True, True, True),
        (b"", True, True, False),
        (b"", False, False, True),
    ],
    ids=["every-line-damaged", "emptied", "really-empty"],
)
def test_the_ghost_clean_up_deletes_only_a_really_empty_buffer(persona: Path, left, copied, stays, work) -> None:
    if copied:
        _write(persona, ONE)
        run_daily_copies(persona)
    _buffer(persona).write_bytes(left)

    assert supervisor._snapshot_has_work(persona) is work
    _delete_ghost_buffer(persona, SID)

    assert _buffer(persona).exists() is stays
