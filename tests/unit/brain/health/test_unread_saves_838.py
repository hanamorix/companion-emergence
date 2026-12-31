"""#838 B72: no save is made from a read that could not read the file, in the files that hold something built up.

The persona is synthetic; a read is made to fail at the read seams (``Locked``).
"""

from __future__ import annotations

import contextlib
from datetime import UTC, datetime

import pytest

from brain import attunement, dev_constants, forgetting, maker
from brain.attunement import backfill
from brain.engines import research_recovery
from brain.health import question_notice
from brain.ingest import buffer, extraction_backfill, ingest_utils
from brain.initiate import presence_state
from brain.maker import charge
from brain.self_model import resolve, state
from brain.self_model.gap import Gap
from tests.unit.brain.attunement.test_move_old_patterns import _pattern, _write
from tests.unit.brain.health.test_unreadable_838 import Locked, _rows

NOW = datetime(2026, 1, 2, tzinfo=UTC)


class Held(Locked):
    """``Locked``, which can also let go after the first read it fails."""

    once = False

    def lock(self, path, *, once=False):
        super().lock(path)
        self.once = once

    def holds(self, path):
        held = super().holds(path)
        if held and self.once:
            self.unlock()
        return held


@pytest.fixture
def locked(monkeypatch):
    # One try per read, as on Linux and macOS: Windows retries a held read, so a file held for one open would read.
    monkeypatch.setattr(dev_constants, "FILE_READ_ATTEMPTS", 1)
    return Held(monkeypatch)


def _charge(p, intensity=7.0):
    charge.accumulate(p, emotional_intensity=intensity, soul_delta=0, dream_count=0, now=NOW, w_emotion=1.0, w_soul=0.0,
                      w_dream=0.0, decay_per_hour=1.0)


def _forget(p, memory="m1"):
    forgetting._persist_forgetting_state(p, {**forgetting._load_forgetting_state(p), memory: 3})


def _gap_history(p):
    gap = Gap({"joy": 1.0}, 1.0, 0.0, first_seen_ts="2026-01-01T00:00:00Z")
    state.save(p, state.SelfModelState(gap_history=[gap]))


def _self_model(p):
    state.save(p, state.load_or_recover(p)[0])


def _archive(p, text="hi"):
    buffer.archive_once(p, "s1", [{"ts": "2026-01-01T00:00:00Z", "speaker": "user", "text": text}], new_gen=1)


def _twice(p):
    resolve.increment_reconciles(p)
    resolve.increment_reconciles(p)


def _research(p):
    research_recovery.write_json(p / research_recovery.STATE_FILE, {"done": False, "counts": {"recovered": 2}})


@pytest.mark.parametrize(
    "name, seed, act",
    [
        ("presence_state.json", lambda p: presence_state.fold_reply_lag(p, 9.0),
         lambda p: presence_state.fold_reply_lag(p, 1.0)),
        ("maker_charge.json", _charge, lambda p: _charge(p, 1.0)),
        ("forgetting_state.json", _forget, lambda p: _forget(p, "m2")),
        ("self_model_state.json", _gap_history, _self_model),
        ("self_model_audit.json", _twice, resolve.increment_reconciles),
        ("extraction_chunked_since.json",lambda p: ingest_utils.mark_chunked_extraction(p, "s1", NOW),
         lambda p: ingest_utils.mark_chunked_extraction(p, "s2", NOW)),
        ("extraction_backfill_state.json", lambda p: extraction_backfill.arm(p, "heads"),
         lambda p: extraction_backfill.arm(p, "all")),
        ("research_recovery_state.json", _research, lambda p: research_recovery.run_recovery(p, None)),
        ("archived_conversations/s1.archived", _archive, lambda p: _archive(p, "bye")),
    ],
    ids=lambda v: v if isinstance(v, str) else "",
)
def test_nothing_is_saved_over_a_file_that_cannot_be_read(tmp_path, locked, name, seed, act):
    seed(tmp_path)
    path = tmp_path / name
    before = path.read_bytes()

    for once in (True, False):  # a file held for one read, then one that stays unreadable
        locked.lock(path, once=once)
        with contextlib.suppress(OSError):
            act(tmp_path)
        locked.unlock()

    assert path.read_bytes() == before
    assert [r["file"] for r in _rows(tmp_path) if r["kind"] == "io_fault"] == [path.name]


def test_what_depends_on_an_unreadable_file_waits(tmp_path, locked, monkeypatch):
    from brain.maker import wiring

    extraction_backfill.arm(tmp_path, "heads")
    _charge(tmp_path)
    _archive(tmp_path)
    _research(tmp_path)
    journal = tmp_path / research_recovery.JOURNAL_FILE
    journal.write_text('{"key": "k", "memory_id": "m"}\n')
    for path in (extraction_backfill.state_path(tmp_path), tmp_path / "maker_charge.json", journal,
                 tmp_path / "archived_conversations/s1.archived"):
        locked.lock(path)
    shared = []
    monkeypatch.setattr(wiring, "flip_ready_shares", lambda *a, **k: shared.append(True))

    maker.run_maker_tick(tmp_path, store=None, provider=None)

    assert shared  # the other half of the tick still ran
    assert not extraction_backfill.has_work(tmp_path)
    assert not research_recovery.has_recovery_work(tmp_path)
    assert buffer.keep_damaged_turns_aside(tmp_path, "s1").file == "archived_conversations/s1.archived"
    with pytest.raises(OSError):
        research_recovery.run_recovery(tmp_path, None)
    locked.unlock()
    assert research_recovery.has_recovery_work(tmp_path)  # not stalled: it runs once the journal reads


def test_a_damaged_attunement_state_is_not_counted_again(tmp_path, monkeypatch):
    path = tmp_path / "attunement" / "backfill_state.json"
    path.parent.mkdir()
    path.write_bytes(b"{")

    def unreadable(_persona):
        raise PermissionError("locked")

    monkeypatch.setattr(attunement.store, "read_learned_patterns", unreadable)
    with pytest.raises(OSError):
        backfill.read_state_file(tmp_path)
    assert path.read_bytes() == b"{"

    monkeypatch.setattr(attunement.store, "read_learned_patterns", lambda _persona: ["a pattern"])
    assert backfill.read_state_file(tmp_path)["status"] == "complete"


def test_an_old_pattern_file_that_cannot_be_read_is_noted_and_keeps_the_backfill_state(tmp_path, locked):
    """#854: no pattern shows until the file is in the database, which must not read as "nothing learned"."""
    state, old = (tmp_path / "attunement" / name for name in ("backfill_state.json", "learned_patterns.jsonl"))
    _write(tmp_path, _pattern("a"))
    state.write_bytes(b"{")
    locked.lock(old)
    with pytest.raises(OSError):
        backfill.read_state_file(tmp_path)
    assert state.read_bytes() == b"{" and question_notice.noted(tmp_path) == [old]

    locked.unlock()
    assert backfill.read_state_file(tmp_path)["status"] == "complete" and not old.exists()
