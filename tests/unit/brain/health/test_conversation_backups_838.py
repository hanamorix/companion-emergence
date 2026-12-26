"""#838 step 29 (spec 4.1, 7.8, A-64, build answer B16Q3): the daily copy of each conversation file and its put-back, and the
damaged lines kept aside by every step that rewrites or deletes a buffer.

Synthetic conversations in a synthetic persona folder only.
"""

from __future__ import annotations

import base64
import importlib
import json
import shutil
import threading
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from brain import dev_constants
from brain.bridge import server, supervisor
from brain.bridge.chat import ChatResponse
from brain.chat import compaction, rollover
from brain.chat.compaction import cascade_conversation, compact_conversation, emergency_fold_24h
from brain.chat.compaction_migration import (
    _migrate_one_session_sections,
    run_backlog_migration,
    run_sections_migration,
)
from brain.chat.rollover import maybe_weekly_rollover, perform_rollover
from brain.chat.session import registry_lock
from brain.health import daily_copy
from brain.health.daily_copy import run_daily_copies
from brain.health.json_io import split_jsonl
from brain.ingest.buffer import (
    NotNow,
    acquire_compaction_lock,
    append_archive,
    ingest_turn,
    keep_damaged_turns_aside,
    list_active_sessions,
    read_archive,
    read_session,
    session_append_lock,
    write_cursor,
    write_rolled_to,
)
from brain.ingest.pipeline import _delete_ghost_buffer, close_session
from brain.memory.hebbian import HebbianMatrix
from brain.memory.store import MemoryStore
from brain.tools.impls.compact_history import compact_history
from brain.utils import log_throttle
from brain.utils.file_lock import file_lock
from tests.thread_support import finish_threads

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

    assert daily_copy.run_conversation_copies(persona) == daily_copy.Unsettled({}, set())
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


def _segment_folder(persona: Path, sid: str = SID) -> str:
    """A folder where an archive segment is read: the daily step cannot read it. Returns its persona-relative path."""
    (persona / "archived_conversations" / f"{sid}.000.jsonl").mkdir(parents=True)
    return f"archived_conversations/{sid}.000.jsonl"


def _copy_folder(persona: Path) -> str:
    """A folder where the buffer's copy is read. Returns its persona-relative path."""
    (persona / dev_constants.BACKUPS_DIRNAME / "active_conversations" / f"{SID}.jsonl").mkdir(parents=True)
    return f"backups/active_conversations/{SID}.jsonl"


def _rows(persona: Path) -> list[dict]:
    log = persona / dev_constants.HEARTBEAT_LOG_NAME
    if not log.exists():
        return []
    return [a for line in log.read_text().splitlines() for a in json.loads(line)["anomalies"]]


def _held_reports(persona: Path) -> list[str]:
    """The files named by the rows that say a conversation is not being shortened."""
    return [a["file"] for a in _rows(persona) if daily_copy.NOT_SHORTENED in (a["detail"] or "")]


def _tick(persona: Path) -> None:
    supervisor._run_compaction_tick(persona, _Provider())


def _weekly(persona: Path) -> None:
    maybe_weekly_rollover(persona, SID, "Bob", weekly_age=timedelta(0), quiet_gap=timedelta(0), provider=_Provider())


def _stale(persona: Path) -> None:
    perform_rollover(persona, SID, "Bob", seed_mode="summary_only", provider=_Provider())


def _reply_fold(persona: Path) -> None:
    emergency_fold_24h(persona, SID, provider=_Provider(), min_keep_tail=1)


def _history(persona: Path) -> None:
    compact_history(0, persona_dir=persona, session_id=SID)


def _sections(persona: Path) -> None:
    run_sections_migration(persona)


def _backlog(persona: Path) -> None:
    run_backlog_migration(persona, provider=_Provider())


# Each path that rewrites, rolls over or closes a conversation.
PATHS = {
    "tick": _tick,
    "weekly-rollover": _weekly,
    "launch-rollover": _stale,
    "reply-fold": _reply_fold,
    "compaction": _compact,
    "cascade": _cascade,
    "compact-history": _history,
    "sections-migration": _sections,
    "backlog-migration": _backlog,
    "close": _close,
    "ghost": lambda p: _delete_ghost_buffer(p, SID),
}

# More turns than the 40 a fold keeps, all extracted and days old, so that every path but the ghost clean-up rewrites them.
LONG = (SUMMARY, *[_row(f"turn {i}", i) for i in range(1, 46)])


def _long_conversation(persona: Path, path: str) -> tuple[dict, ...]:
    rows = (SUMMARY,) if path == "ghost" else LONG
    _write(persona, *rows)
    write_cursor(persona, SID, LONG[-1]["ts"])
    return rows


def _folders_stat_as_on_windows(monkeypatch, empty_file: Path) -> None:
    """A folder has size 0, and one made next to ``empty_file`` may carry its modified time."""
    real, written = daily_copy.stat_path, empty_file.stat().st_mtime_ns

    def stat(path):
        st = real(path)
        return st._replace(size=0, mtime_ns=written) if st is not None and st.is_dir else st

    monkeypatch.setattr(daily_copy, "stat_path", stat)


# The paths that delete an emptied buffer.
EMPTIED = {"ghost": PATHS["ghost"], "close-emptied": _close}


@pytest.mark.parametrize("path", [*PATHS, "close-emptied"])
def test_a_path_leaves_a_conversation_it_cannot_judge(persona: Path, monkeypatch, path: str) -> None:
    rows = _long_conversation(persona, path)
    if path in EMPTIED:
        rows = ()
        _write(persona)
    unreadable = _copy_folder(persona)  # only the daily step reads the copy: nothing else stops the path
    if path in EMPTIED:  # an empty buffer and a folder can look alike to a stat
        _folders_stat_as_on_windows(monkeypatch, _buffer(persona))

    (PATHS | EMPTIED)[path](persona)

    assert _buffer(persona).read_bytes() == _body(*rows)
    assert list_active_sessions(persona) == [SID]
    assert _held_reports(persona) == [unreadable]
    assert not list((persona / "archived_conversations").glob(".*_migrated"))


@pytest.mark.parametrize("path", PATHS)
def test_a_path_puts_a_lost_summary_back_before_it_goes_on(persona: Path, path: str) -> None:
    rows = _long_conversation(persona, path)
    run_daily_copies(persona)
    _write(persona, *rows[1:])  # the summary is lost

    PATHS[path](persona)

    assert _actions(persona).count("records_put_back") == 1
    assert _held_reports(persona) == []
    changed = not _buffer(persona).exists() or _buffer(persona).read_bytes() != _body(*rows)
    assert changed is (path != "ghost")


def test_a_backlog_migration_with_nothing_to_fold_is_not_finished_while_a_conversation_waits(persona: Path) -> None:
    _write(persona, ONE)  # no cursor: nothing could be folded
    _segment_folder(persona)

    assert run_backlog_migration(persona, provider=_Provider()).marker_written is False


@pytest.mark.parametrize("folder", ["active_conversations", "archived_conversations"])
def test_a_conversation_folder_linked_elsewhere_is_backed_up_and_shortened(
    persona: Path, tmp_path: Path, requires_symlinks, folder: str
) -> None:
    (tmp_path / "elsewhere").mkdir()
    if (persona / folder).exists():
        (persona / folder).rmdir()
    (persona / folder).symlink_to(tmp_path / "elsewhere", target_is_directory=True)
    _write(persona, SUMMARY, ONE, TWO, THREE, FOUR)
    append_archive(persona, SID, [_row("earlier", 0)])

    _compact(persona)

    assert "one" not in _texts(persona)
    assert _held_reports(persona) == []
    assert (persona / dev_constants.BACKUPS_DIRNAME / folder).is_dir()


@pytest.mark.parametrize(
    "cause", ["live", "live-beside-an-empty-copy", "copy", "segment", "pointer", "successor", "folder", "file-over-busy"]
)
def test_what_cannot_be_told_is_not_now_and_names_the_file(persona: Path, monkeypatch, cause: str) -> None:
    _write(persona, ONE, TWO)
    run_daily_copies(persona)
    copy = persona / dev_constants.BACKUPS_DIRNAME / "active_conversations" / f"{SID}.jsonl"
    if cause == "live":
        _buffer(persona).unlink()
        _buffer(persona).mkdir()
        fault = f"active_conversations/{SID}.jsonl"
    elif cause == "live-beside-an-empty-copy":
        copy.write_bytes(b"")
        _buffer(persona).unlink()
        _buffer(persona).mkdir()
        _folders_stat_as_on_windows(monkeypatch, copy)
        fault = f"active_conversations/{SID}.jsonl"
    elif cause == "copy":
        _write(persona, ONE)
        copy.unlink()
        copy.mkdir()
        fault = f"backups/active_conversations/{SID}.jsonl"
    elif cause == "segment":
        fault = _segment_folder(persona)
    elif cause == "pointer":
        (persona / "active_conversations" / f"{SID}.rolled_to").write_text("{torn", encoding="utf-8")
        fault = f"active_conversations/{SID}.rolled_to"
    elif cause == "successor":
        _write(persona, THREE, sid=NEXT)
        write_rolled_to(persona, SID, NEXT)
        fault = _segment_folder(persona, NEXT)
    elif cause == "folder":
        (persona / "archived_conversations").write_bytes(b"x")  # a file where a folder is listed
        fault = "archived_conversations"
    else:  # the conversation that continued it is busy, this one has a file at fault
        _write(persona, THREE, sid=NEXT)
        write_rolled_to(persona, SID, NEXT)
        run_daily_copies(persona)
        _write(persona, sid=NEXT)
        assert acquire_compaction_lock(persona, NEXT)
        fault = _segment_folder(persona)

    held = keep_damaged_turns_aside(persona, SID)
    assert isinstance(held, NotNow) and held.file == fault
    assert fault in _held_reports(persona)


def test_a_busy_conversation_is_not_now_and_is_not_reported(persona: Path) -> None:
    _write(persona, ONE, TWO)
    run_daily_copies(persona)
    _write(persona, ONE)
    assert acquire_compaction_lock(persona, SID)

    assert keep_damaged_turns_aside(persona, SID) == NotNow(None)
    assert _texts(persona) == ["one"]
    assert _rows(persona) == []


def test_under_a_held_append_lock_nothing_waits_for_the_registry_lock(persona: Path) -> None:
    """The close's second look holds the append lock while another thread may hold the registry lock and wait for it."""
    _write(persona, THREE)
    _write(persona, ONE, TWO, sid=NEXT)
    write_rolled_to(persona, SID, NEXT)
    run_daily_copies(persona)
    _write(persona, sid=NEXT)  # its put-back takes the registry lock
    answered: list[object] = []

    def look() -> None:
        with session_append_lock(persona, SID):
            answered.append(keep_damaged_turns_aside(persona, SID, lock_held=True))

    worker = threading.Thread(target=look, daemon=True)
    with registry_lock():
        worker.start()
        worker.join(timeout=10)
        waited = worker.is_alive()
    worker.join(timeout=10)

    assert not waited
    assert answered == [NotNow(None)]


@pytest.mark.parametrize("fails", ["the-copy", "keeping-the-old-copy"])
def test_only_the_new_copy_failing_does_not_stop_the_rewrite(persona: Path, monkeypatch, fails: str) -> None:
    _write(persona, SUMMARY, ONE, TWO, THREE, FOUR)
    run_daily_copies(persona)
    if fails == "the-copy":
        (persona / dev_constants.BACKUPS_DIRNAME / "active_conversations" / f"{SID}.jsonl.next").mkdir()
        _write(persona, SUMMARY, ONE, TWO, THREE, FOUR, _row("five", 5))  # the copy is older than the file
    else:
        def refuse(*args, **kwargs):
            raise OSError("no permission")

        monkeypatch.setattr(daily_copy, "link_aside", refuse)
        _write(persona, ONE, TWO, THREE, FOUR)

    assert keep_damaged_turns_aside(persona, SID) == 0
    assert _texts(persona)[0] == "what came before"
    assert _held_reports(persona) == []
    if fails == "the-copy":
        assert daily_copy.run_conversation_copies(persona) == daily_copy.Unsettled({}, {SID})
        assert "alarmed_unrecoverable" in _actions(persona)
        _compact(persona)
        assert "one" not in _texts(persona)


@pytest.mark.parametrize("step", ["compaction", "close", "rollover"])
def test_turns_lost_during_a_slow_part_come_back_under_the_locks_the_step_holds(persona: Path, monkeypatch, step: str) -> None:
    """The second look runs with the marker (compaction), the append lock (close) or both (rollover) already held."""
    left = {"compaction": (SUMMARY, ONE, TWO, THREE), "close": (), "rollover": (SUMMARY, ONE)}[step]
    cut = lambda: _write(persona, *left)  # noqa: E731

    class _Cutting(_Provider):
        def generate(self, prompt: str, *, system: str | None = None, **kw) -> str:
            cut()
            return super().generate(prompt, system=system)

    _write(persona, SUMMARY, ONE, TWO, THREE, FOUR)
    if step == "compaction":
        write_cursor(persona, SID, FOUR["ts"])
        compact_conversation(persona, SID, older_than=timedelta(0), fold_existing_summary=True, provider=_Cutting(), min_keep_tail=1)
        assert "four" in _texts(persona)
    elif step == "close":
        store, hebbian = MemoryStore(persona / "memories.db"), HebbianMatrix(persona / "hebbian.db")
        try:
            assert close_session(persona, SID, store=store, hebbian=hebbian, provider=_Cutting()).reached_end
        finally:
            store.close()
            hebbian.close()
        assert not _buffer(persona).exists()
    else:
        real = rollover.cascade_conversation
        monkeypatch.setattr(rollover, "cascade_conversation", lambda *a, **k: (real(*a, **k), cut())[0])
        _rollover(persona)

    assert "records_put_back" in _actions(persona)
    assert {"one", "two", "three", "four"} <= _everywhere(persona)


@pytest.mark.parametrize(
    ("fault", "opens_old"),
    [("segment", True), ("fold-only", True), ("continuation", False), ("another-reason", False)],
)
def test_the_launch_opens_the_old_conversation_when_it_cannot_be_rewritten_now(
    persona: Path, monkeypatch, fault: str, opens_old: bool
) -> None:
    _write(persona, ONE, TWO, THREE)
    if fault == "segment":
        _segment_folder(persona)
    elif fault == "fold-only":  # the fold is told "not now" and leaves nothing to seed
        held = compaction.CompactionResult(False, 0, 0, False, False, reason="not_now", not_now=NotNow(None))
        monkeypatch.setattr(rollover, "compact_conversation", lambda *a, **k: held)
    elif fault == "continuation":
        write_rolled_to(persona, SID, NEXT)
        _buffer(persona, NEXT).mkdir()
    else:
        monkeypatch.setattr(rollover, "_extraction_allows_rollover", lambda *a, **k: False)

    answer = server._sessions_active_blocking(persona, "Bob", _Provider())

    assert answer == {"session_id": SID if opens_old else None}
    assert _buffer(persona).read_bytes() == _body(ONE, TWO, THREE)


@pytest.mark.parametrize("why", ["busy", "file"])
def test_the_tool_says_why_it_folded_nothing(persona: Path, why: str) -> None:
    _write(persona, ONE, TWO)
    if why == "busy":
        assert acquire_compaction_lock(persona, SID)
        expected = "could not be worked on just now"
    else:
        expected = _segment_folder(persona)

    result = compact_history(0, persona_dir=persona, session_id=SID)

    assert result["compacted"] is False
    assert expected in result["reason"]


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

    assert daily_copy.run_conversation_copies(persona, only=only).held == {SID: NotNow(None), NEXT: NotNow(None)}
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

    assert set(daily_copy.run_conversation_copies(persona).held) == {SID}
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
        (b"", "a-folder", True, False),  # the daily step's to report: not due at every idle pass
    ],
    ids=["every-line-damaged", "emptied", "really-empty", "a-folder-for-a-copy"],
)
def test_the_ghost_clean_up_deletes_only_a_really_empty_buffer(persona: Path, monkeypatch, left, copied, stays, work) -> None:
    if copied is True:
        _write(persona, ONE)
        run_daily_copies(persona)
    _buffer(persona).write_bytes(left)
    if copied == "a-folder":
        _copy_folder(persona)
        _folders_stat_as_on_windows(monkeypatch, _buffer(persona))

    assert supervisor._snapshot_has_work(persona) is work
    _delete_ghost_buffer(persona, SID)

    assert _buffer(persona).exists() is stays
    assert (persona / dev_constants.BACKUPS_DIRNAME / "active_conversations" / f"{SID}.jsonl").exists() is bool(copied)


class _During(_Provider):
    """Runs ``during`` inside the first model call, and notes for every call whether the buffer's append lock was free."""

    def __init__(self, persona: Path, during) -> None:
        self.persona, self.during, self.free = persona, during, []

    def generate(self, prompt: str, *, system: str | None = None, **kw) -> str:
        with file_lock(_buffer(self.persona), blocking=False) as free:
            self.free.append(free)
        if len(self.free) == 1:
            self.during()
        return super().generate(prompt)


# A summary whose 24h section has aged out of its band, so a fold that finds no turn to archive still graduates it.
GRADUATING = SUMMARY | {
    "compaction": {
        "gen": 1,
        "sections": {
            "24h": {
                "text": "what came before",
                "covers_from_ts": (datetime.now(UTC) - timedelta(hours=50)).isoformat(timespec="seconds"),
                "covers_until_ts": ONE["ts"],
            }
        },
    }
}
LATE = _row("late", 9)
# the rewrite, and the buffer it finds
FOLDS = {
    "compaction": (
        lambda p, provider: compact_conversation(
            p, SID, older_than=timedelta(0), fold_existing_summary=True, provider=provider, min_keep_tail=1
        ),
        (SUMMARY, ONE, TWO, THREE, FOUR),
    ),
    "cascade": (lambda p, provider: cascade_conversation(p, SID, provider=provider, min_keep_tail=1), (SUMMARY, ONE, TWO, THREE, FOUR)),
    "emergency": (lambda p, provider: emergency_fold_24h(p, SID, provider=provider, min_keep_tail=1), (SUMMARY, ONE, TWO, THREE, FOUR)),
    "graduation": (lambda p, provider: cascade_conversation(p, SID, provider=provider, min_keep_tail=1), (GRADUATING, ONE)),
}


@pytest.mark.parametrize("step", [*FOLDS, "migration"])
def test_a_message_saved_just_before_the_replace_is_kept(persona: Path, monkeypatch, step: str) -> None:
    """#838 B31: the message waits for the rewrite and goes into the new file; a line damaged before the lock is kept aside; no
    model call runs under the lock. A rewrite that took the lock twice would hang here until the test's time limit."""
    late = b"\x00\x00" + json.dumps(LATE).encode()

    def damage() -> None:
        with _buffer(persona).open("ab") as fh:
            fh.write(late + b"\n")

    appender = threading.Thread(target=ingest_turn, args=(persona, _row("saved meanwhile", 10)))
    real_replace = compaction.rewrite_session_atomic

    def replace_after_an_append(*args):
        appender.start()
        appender.join(0.2)  # a probe: long enough for an append that nothing holds back to land before the replace
        real_replace(*args)

    for module in ("compaction", "compaction_migration"):
        monkeypatch.setattr(f"brain.chat.{module}.rewrite_session_atomic", replace_after_an_append)
    provider = _During(persona, damage)
    if step == "migration":  # no model call: the line arrives between its two looks
        real_render = compaction._render_sections
        monkeypatch.setattr(compaction, "_render_sections", lambda sections: (damage(), real_render(sections))[1])
        _write(persona, SUMMARY, ONE)
        _migrate(persona)
        assert "sections" in read_session(persona, SID)[0]["compaction"]
    else:
        fold, rows = FOLDS[step]
        _write(persona, *rows)
        write_cursor(persona, SID, FOUR["ts"])
        assert fold(persona, provider).compacted
        assert provider.free and all(provider.free)
    finish_threads(appender)

    assert _texts(persona)[-2:] == ["late", "saved meanwhile"]
    kept = b"".join(p.read_bytes() for p in _kept(persona, f"{SID}.damaged.jsonl"))
    assert base64.b64encode(late) in kept


@pytest.mark.parametrize(
    ("step", "saved_after"),
    [("compaction", False), ("compaction", True), ("cascade", False), ("emergency", True), ("graduation", True)],
    ids=["compaction", "compaction-then-a-message", "cascade", "emergency-then-a-message", "graduation-then-a-message"],
)
def test_a_conversation_closed_during_the_model_call_stays_closed(persona: Path, step: str, saved_after: bool) -> None:
    """#838 B31: nothing is written, the archive included, so it holds each turn once."""
    fold, rows = FOLDS[step]
    _write(persona, *rows)
    write_cursor(persona, SID, FOUR["ts"])

    def close() -> None:
        _close(persona)
        assert not _buffer(persona).exists()
        if saved_after:
            shutil.rmtree(persona / dev_constants.BACKUPS_DIRNAME)  # no daily copy, which would put the summary back
            ingest_turn(persona, _row("after the close", 10))

    result = fold(persona, _During(persona, close))

    assert (result.compacted, result.reason) == (False, "nothing_aged")  # what a backlog migration counts as done
    if saved_after:
        assert _texts(persona) == ["after the close"]
    else:
        assert not _buffer(persona).exists()
    # the close's stats row has no text; every conversation row, the summary included, is there once
    assert [r["text"] for r in read_archive(persona, SID) if "text" in r] == [r["text"] for r in rows]
