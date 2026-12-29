"""Tests for P3 retention rework, Change 3 — importance re-rating on recall,
via the pending queue.

Covers C3.1-C3.3 from changes/p3-retention/1.5-criteria.md.

Naming: synthetic user = Bob, persona = Canary, model = Claude. No real persona or user names.
"""

from __future__ import annotations

from unittest.mock import patch

import pytest

from brain.chat.prompt import _build_recall_block
from brain.emotion.engine_utils import day_of
from brain.engines.consolidation import Reappraisal, run_consolidation
from brain.memory.pending import PendingQueue
from brain.memory.store import Memory, MemoryStore


def _mem(content: str, *, importance: float = 3.0) -> Memory:
    return Memory.create_new(
        content=content, memory_type="conversation", domain="us", importance=importance
    )


# --------------------------------------------------------------------------- C3.1
def test_c3_1_reappraise_updates_existing_row_no_new_row(tmp_path):
    """Enqueue an existing-memory re-appraise item, run the gate with an
    injected fake appraiser returning a known importance, assert the
    existing row's importance is updated to that value AND no new row was
    created (row count unchanged). Fail-test: an INSERT path (new row) or an
    unchanged importance would flag."""
    store = MemoryStore(tmp_path / "memories.db")
    mem = _mem("Bob's home address is 12 Elm Street", importance=3.0)
    store.create(mem)
    before_count = store.count(active_only=False)

    PendingQueue(tmp_path).enqueue_reappraisal(mem.id, source="recall")

    known_value = 7.25

    def _fake_reappraiser(m: Memory) -> Reappraisal:
        return Reappraisal(known_value)

    result = run_consolidation(
        store, persona_dir=tmp_path,
        reappraiser=_fake_reappraiser,
    )
    assert result.reappraised == 1

    got = store.get(mem.id, bump=False)
    assert got.importance == pytest.approx(known_value)
    assert store.count(active_only=False) == before_count  # no INSERT — same row count
    # A normal reappraise update does not clobber unrelated fields.
    assert got.content == "Bob's home address is 12 Elm Street"
    assert got._stored_emotions == {}
    store.close()


def test_c3_1_default_noop_reappraiser_leaves_importance_unchanged(tmp_path):
    """With no provider and no injected reappraiser, the default is a no-op
    (STAGE-3 CORRECTION finding #2) — importance is unchanged, not ratcheted."""
    store = MemoryStore(tmp_path / "memories.db")
    mem = _mem("a stable fact", importance=4.5)
    store.create(mem)
    PendingQueue(tmp_path).enqueue_reappraisal(mem.id, source="recall")

    result = run_consolidation(store, persona_dir=tmp_path)
    assert result.reappraised == 1
    got = store.get(mem.id, bump=False)
    assert got.importance == pytest.approx(4.5)
    store.close()


# --------------------------------------------------------------------------- C3.2
def test_c3_2_row_deleted_mid_window_no_resurrection_no_crash(tmp_path):
    """A re-appraise item whose target row is hard-deleted BETWEEN the
    handler's store.get and its store.update (injected deterministically via
    the fake reappraiser's own side effect, which runs in that exact
    window) does not resurrect the row and does not crash — the update is
    skipped. Fail-test: a version that INSERTs on missing target
    (resurrection) or raises an unhandled KeyError would flag."""
    store = MemoryStore(tmp_path / "memories.db")
    mem = _mem("a memory that will be deleted mid-appraisal", importance=2.0)
    store.create(mem)
    before_count = store.count(active_only=False)
    PendingQueue(tmp_path).enqueue_reappraisal(mem.id, source="recall")

    def _deleting_reappraiser(m: Memory) -> Reappraisal:
        # Fires strictly between the handler's store.get (already returned
        # `m`) and its store.update — the HARDER window (finding #3).
        store.hard_delete(m.id)
        return Reappraisal(9.9)

    result = run_consolidation(
        store, persona_dir=tmp_path,
        reappraiser=_deleting_reappraiser,
    )
    # No crash (the try/except KeyError around store.update absorbed it).
    assert result.reappraised == 0  # the update was skipped, not counted
    assert store.get(mem.id, bump=False) is None  # not resurrected
    assert store.count(active_only=False) == before_count - 1  # genuinely gone, no phantom row
    store.close()


def test_c3_2_row_already_missing_at_read_is_skipped(tmp_path):
    """A re-appraise item whose target was already gone BEFORE the read
    (the simpler window) is also skipped, not resurrected."""
    store = MemoryStore(tmp_path / "memories.db")
    PendingQueue(tmp_path).enqueue_reappraisal("nonexistent-id", source="recall")

    def _fake_reappraiser(m: Memory) -> Reappraisal:
        raise AssertionError("reappraiser must never be called for a missing row")

    result = run_consolidation(
        store, persona_dir=tmp_path,
        reappraiser=_fake_reappraiser,
    )
    assert result.reappraised == 0
    assert store.get("nonexistent-id", bump=False) is None
    store.close()


# --------------------------------------------------------------------------- C3.3
def test_c3_3_recall_enqueues_only_the_full_inject_not_inline(tmp_path):
    """Exercising the recall-block hook enqueues a re-appraise request for a
    memory opened in full (full_ids) and none for a snippet (bump_targets)
    surfaced memory (S72, invariant I5), and does NOT invoke any
    appraiser/provider inline: importance is bit-for-bit unchanged
    immediately after the call (appraisal only ever happens later, at the
    gate's own tick)."""
    store = MemoryStore(tmp_path / "memories.db")
    hi = _mem("lighthouse beacon primary marker signal", importance=9.5)  # -> full_ids
    lo = _mem("lighthouse beacon secondary marker signal", importance=2.0)  # -> bump_targets
    store.create(hi)
    store.create(lo)

    block = _build_recall_block(store, "lighthouse beacon marker", persona_dir=tmp_path)
    assert block.strip() != ""
    assert lo.id in block  # the snippet surfaced, yet is not queued below

    # Enqueue-only: no inline appraisal happened — importance untouched.
    assert store.get(hi.id, bump=False).importance == pytest.approx(9.5)
    assert store.get(lo.id, bump=False).importance == pytest.approx(2.0)

    entries = PendingQueue(tmp_path).drain()
    reappraise_ids = {
        e["memory_id"] for e in entries if e.get("_route") == "reappraise_importance"
    }
    assert hi.id in reappraise_ids
    assert lo.id not in reappraise_ids
    store.close()


def test_c3_3_batch_enqueue_uses_a_single_lock_and_write(tmp_path):
    """Hot-path fix: enqueuing multiple surfaced ids from one recall turn
    acquires `file_lock` exactly ONCE and performs exactly ONE write, not
    one lock/open/write per id (the finding this batch API addresses).
    Fail-test: a version that still loops per-id internally would report
    call counts equal to the number of ids instead of 1."""
    from brain.utils.file_lock import file_lock as real_file_lock

    ids = ["id-a", "id-b", "id-c"]
    queue = PendingQueue(tmp_path)

    with patch("brain.health.json_io.file_lock", wraps=real_file_lock) as mock_lock:
        written = queue.enqueue_reappraisals(ids, source="recall")

    assert written == 3
    assert mock_lock.call_count == 1  # ONE lock acquisition for all 3 ids

    entries = queue.drain()
    reappraise_ids = {
        e["memory_id"] for e in entries if e.get("_route") == "reappraise_importance"
    }
    assert reappraise_ids == set(ids)


def test_c3_3_batch_enqueue_empty_list_is_a_noop(tmp_path):
    """An empty id list writes nothing and does not touch the queue file."""
    queue = PendingQueue(tmp_path)
    written = queue.enqueue_reappraisals([], source="recall")
    assert written == 0
    assert queue.drain() == []


def test_a_shown_memory_waits_for_a_later_day_and_an_idle_chat(tmp_path, monkeypatch):
    monkeypatch.setattr("brain.engines.consolidation.day_of", day_of)  # the real day
    store = MemoryStore(tmp_path / "memories.db")
    for text, stamp in [("Bob keeps bees", None), ("Bob sold a boat", "2020-01-01"), ("Bob has a dog", "2020-01-01")]:
        PendingQueue(tmp_path).enqueue_reappraisal(store.create(_mem(text)), source="recall", stamp=stamp)  # None: now
    # The answers to "is the chat idle" in each run: one for each item that is due, none for today's.
    for idle, done in [([False], 0), ([True, False], 1), ([True], 1), ([], 0)]:
        monkeypatch.setattr("brain.bridge.cli_throttle.is_chat_idle", iter(idle).__next__)
        assert run_consolidation(store, persona_dir=tmp_path).reappraised == done
