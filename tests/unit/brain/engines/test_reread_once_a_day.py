"""A shown memory is re-read once, after the local day of the showing has ended (#1065). Made-up data: the user is Bob."""

from __future__ import annotations

from datetime import datetime, timedelta

import pytest

from brain.bridge import cli_throttle
from brain.engines import consolidation
from brain.engines.consolidation import Reappraisal, run_consolidation
from brain.health.json_io import read_jsonl
from brain.memory import pending as pending_mod
from brain.memory.pending import PendingQueue
from brain.memory.store import Memory, MemoryStore

_NOON = datetime(2031, 5, 6, 12, 0).astimezone()  # local noon


class _Clock(datetime):
    at = _NOON

    @classmethod
    def now(cls, tz=None):
        return cls.at.astimezone(tz)


@pytest.fixture
def world(tmp_path, monkeypatch, emotion_engine_stub):
    emotion_engine_stub.live = True
    _Clock.at = _NOON
    monkeypatch.setattr(consolidation, "datetime", _Clock)
    monkeypatch.setattr(pending_mod, "datetime", _Clock)
    store = MemoryStore(tmp_path / "memories.db")
    yield tmp_path, store, PendingQueue(tmp_path)
    store.close()


def _memory(store, text="Bob keeps bees"):
    mem = Memory.create_new(content=text, memory_type="observation", domain="us", importance=3.0)
    store.create(mem, fold=False)
    return mem


def _run(tmp, store, *, rate=lambda m: Reappraisal(8.0), tag=lambda m: {}, **kw):
    return run_consolidation(store, persona_dir=tmp, reappraiser=rate, emotion_tagger=tag, **kw)


def _waiting(tmp) -> list[tuple[str, str]]:
    """(route, memory id) of every item not settled, the claimed ones first."""
    queue = PendingQueue(tmp)
    rows = [*queue._unsettled_processing(), *read_jsonl(queue.path)]
    return [(r["_route"], r["memory_id"]) for r in rows]


def _reread(mem):
    return ("reread_importance", mem.id)


def test_five_showings_of_a_day_give_one_reread_the_next_day(world):
    tmp, store, queue = world
    mem = _memory(store)  # no feelings, so that a tagger call at a showing would be seen
    calls = []

    def rate(m):
        calls.append("rate")
        return Reappraisal(8.0)

    def tag(m):
        calls.append("tag")
        return {"joy": 4.0}

    for hour in range(5):
        _Clock.at = _NOON + timedelta(hours=hour)
        queue.enqueue_reappraisal(mem.id, source="recall")
        _run(tmp, store, rate=rate, tag=tag)
    assert calls == []
    assert _waiting(tmp) == [_reread(mem)]
    shown = store.get(mem.id, bump=False)
    assert (shown.created_at, shown.importance) == (_NOON + timedelta(hours=4), 3.0)  # faded and dated, not re-rated

    _Clock.at = _NOON + timedelta(days=1)
    _run(tmp, store, rate=rate, tag=tag)
    _run(tmp, store, rate=rate, tag=tag)

    assert calls == ["tag", "rate"]
    read = store.get(mem.id, bump=False)
    assert (read.importance, read.created_at) == (8.0, shown.created_at)  # a re-read does not touch the date
    assert _waiting(tmp) == []


def test_a_chat_stops_the_rereads_before_the_next_one(world, monkeypatch):
    tmp, store, queue = world
    first, second = _memory(store, "alpha"), _memory(store, "bravo")
    for mem in (first, second):
        queue.enqueue_reread({"memory_id": mem.id})  # no stamp: due at once
    idle = [True]
    monkeypatch.setattr(cli_throttle, "is_chat_idle", lambda: idle[0])

    def chat_arrives(m):
        idle[0] = False
        return Reappraisal(8.0)

    assert _run(tmp, store, rate=chat_arrives).reappraised == 1
    assert _waiting(tmp) == [_reread(second)]


def test_a_failed_reread_goes_behind_the_others_with_its_stamp_and_ends_the_rereads(world):
    tmp, store, queue = world
    first, second = _memory(store, "alpha"), _memory(store, "bravo")
    stamp = (_NOON - timedelta(hours=13)).isoformat()  # 11 PM yesterday: due by the day, not by 24 hours
    for mem in (first, second):
        queue.enqueue_reread({"memory_id": mem.id, "_source": "recall", "_enqueued_at": stamp})

    class Down:  # behind the default re-appraiser, which must let the failure out
        def generate(self, *a, **k):
            raise RuntimeError("network is out")

    run_consolidation(store, persona_dir=tmp, provider=Down(), emotion_tagger=lambda m: {})

    assert _waiting(tmp) == [_reread(second), _reread(first)]
    requeued = read_jsonl(queue.path)
    assert [(r["_enqueued_at"], r["_source"]) for r in requeued] == [(stamp, "recall")]
    assert _run(tmp, store).reappraised == 2


def test_new_memories_go_first_and_their_failure_does_not_stop_the_rereads(world):
    tmp, store, queue = world
    mem = _memory(store)
    queue.enqueue_reread({"memory_id": mem.id})
    queue.enqueue(Memory.create_new(content="Bob has a boat", memory_type="dream", domain="us"), source="x")
    order = []

    def classify(cand, context):
        order.append("candidate")
        raise RuntimeError("judge down")

    def rate(m):
        order.append("reread")
        return Reappraisal(8.0)

    _run(tmp, store, rate=rate, classifier=classify)

    assert order == ["candidate", "reread"]
