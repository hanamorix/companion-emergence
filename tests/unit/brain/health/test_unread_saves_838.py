"""#838 B72: no save is made from a read that could not read the file, in the files that hold something built up.

The persona is synthetic; a read is made to fail at the read seams (``Locked``).
"""

from __future__ import annotations

import contextlib
from datetime import UTC, datetime

import pytest

from brain import attunement, forgetting, maker
from brain.attunement import backfill
from brain.engines import research_recovery
from brain.ingest import buffer, extraction_backfill, ingest_utils
from brain.initiate import presence_state
from brain.maker import charge
from brain.self_model import resolve, state
from tests.unit.brain.health.test_unreadable_838 import Locked, _rows

NOW = datetime(2026, 1, 2, tzinfo=UTC)


@pytest.fixture
def locked(monkeypatch):
    return Locked(monkeypatch)


def _charge(p):
    charge.accumulate(p, emotional_intensity=7.0, soul_delta=0, dream_count=0, now=NOW, w_emotion=1.0, w_soul=0.0,
                      w_dream=0.0, decay_per_hour=1.0)


def _forget(p):
    forgetting._persist_forgetting_state(p, {**forgetting._load_forgetting_state(p), "m1": 3})


def _self_model(p):
    state.save(p, state.load_or_recover(p)[0])


def _archive(p):
    buffer.archive_once(p, "s1", [{"ts": "2026-01-01T00:00:00Z", "speaker": "user", "text": "hi"}], new_gen=1)


def _research(p):
    research_recovery.write_json(p / research_recovery.STATE_FILE, {"done": False, "counts": {"recovered": 2}})


@pytest.mark.parametrize(
    "name, seed, act",
    [
        ("presence_state.json", lambda p: presence_state.fold_reply_lag(p, 9.0),
         lambda p: presence_state.fold_reply_lag(p, 1.0)),
        ("maker_charge.json", _charge, _charge),
        ("forgetting_state.json", _forget, _forget),
        ("self_model_state.json", _self_model, _self_model),
        ("self_model_audit.json", resolve.increment_reconciles, resolve.increment_reconciles),
        ("extraction_chunked_since.json",lambda p: ingest_utils.mark_chunked_extraction(p, "s1", NOW),
         lambda p: ingest_utils.mark_chunked_extraction(p, "s2", NOW)),
        ("extraction_backfill_state.json", lambda p: extraction_backfill.arm(p, "heads"),
         lambda p: extraction_backfill.arm(p, "all")),
        ("research_recovery_state.json", _research, lambda p: research_recovery.run_recovery(p, None)),
        ("archived_conversations/s1.archived", _archive, _archive),
    ],
    ids=lambda v: v if isinstance(v, str) else "",
)
def test_nothing_is_saved_over_a_file_that_cannot_be_read(tmp_path, locked, name, seed, act):
    seed(tmp_path)
    path = tmp_path / name
    before = path.read_bytes()
    locked.lock(path)

    for _ in range(2):  # one read, and a later one while the fault lasts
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
    assert buffer.keep_damaged_turns_aside(tmp_path, "s1") == buffer.NotNow("archived_conversations/s1.archived")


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
    assert not backfill.should_run_backfill(tmp_path)
