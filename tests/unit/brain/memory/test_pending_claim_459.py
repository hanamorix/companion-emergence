"""PendingQueue.claim: the crash-safe replacement for `drain` inside the consolidation gate (#459).

`drain` empties the queue BEFORE any item is processed, so a kill or an exception during the slow per-item work loses every
undone item. `claim` first writes the batch to a processing file (atomically), then empties the queue; each item is recorded in a
settled file once it is dealt with; the next `claim` recovers whatever was left. `drain` itself is unchanged.
"""

from __future__ import annotations

import threading

import pytest

from brain.health.json_io import read_jsonl, write_jsonl
from brain.memory.pending import PendingQueue
from brain.memory.store import Memory

_PROCESSING = "pending_candidates.processing.jsonl"
_SETTLED = "pending_candidates.settled.jsonl"


def _mem(content: str) -> Memory:
    return Memory.create_new(content=content, memory_type="dream", domain="us", emotions={})


def _contents(entries) -> list[str]:
    return [e["content"] for e in entries]


def test_claim_of_an_empty_queue_with_no_files_creates_no_files(tmp_path):
    batch = PendingQueue(tmp_path).claim()

    assert batch.entries == []
    batch.close()
    assert not (tmp_path / _PROCESSING).exists() and not (tmp_path / _SETTLED).exists()


def test_claim_takes_the_queue_into_the_processing_file_and_empties_the_queue(tmp_path):
    q = PendingQueue(tmp_path)
    for c in ("a", "b"):
        q.enqueue(_mem(c), source="dream")

    batch = q.claim()

    assert _contents(batch.entries) == ["a", "b"]
    assert all(e["_claim_id"] for e in batch.entries) and all(e["_source"] == "dream" for e in batch.entries)
    assert _contents(read_jsonl(tmp_path / _PROCESSING)) == ["a", "b"]
    assert read_jsonl(q.path) == []


def test_close_with_everything_settled_removes_both_files(tmp_path):
    q = PendingQueue(tmp_path)
    q.enqueue(_mem("a"), source="dream")
    batch = q.claim()
    for e in batch.entries:
        batch.settle(e)

    batch.close()

    assert not (tmp_path / _PROCESSING).exists() and not (tmp_path / _SETTLED).exists()


def test_close_with_an_unsettled_entry_leaves_both_files_and_the_next_claim_returns_only_that_entry(tmp_path):
    q = PendingQueue(tmp_path)
    for c in ("a", "b"):
        q.enqueue(_mem(c), source="dream")
    batch = q.claim()
    batch.settle(batch.entries[0])
    batch.close()

    assert (tmp_path / _PROCESSING).exists() and (tmp_path / _SETTLED).exists()
    again = q.claim()
    assert _contents(again.entries) == ["b"]


def test_a_killed_run_is_recovered_before_the_queue_and_new_entries_follow(tmp_path):
    q = PendingQueue(tmp_path)
    q.enqueue(_mem("old"), source="dream")
    q.claim()  # "killed": never settled, never closed
    q.enqueue(_mem("new"), source="dream")

    batch = q.claim()

    assert _contents(batch.entries) == ["old", "new"]


def test_claim_recovers_when_the_processing_file_exists_and_the_queue_file_is_absent(tmp_path):
    # C459-q(4): `drain()` returns [] when the queue file is missing; `claim()` must not copy that.
    entry = {**_mem("left over").to_dict(), "_source": "dream", "_enqueued_at": "t", "_claim_id": "old1"}
    write_jsonl(tmp_path / _PROCESSING, [entry])
    q = PendingQueue(tmp_path)
    assert not q.path.exists()

    batch = q.claim()

    assert _contents(batch.entries) == ["left over"]


def test_stale_settled_ids_never_skip_an_entry_of_a_new_claim(tmp_path):
    # C459-q(1): the settled file is keyed by claim id and claim ids are restamped, so ids left over from an older
    # processing file cannot match the new batch.
    leftover = {**_mem("p1").to_dict(), "_source": "dream", "_enqueued_at": "t", "_claim_id": "n1"}
    write_jsonl(tmp_path / _PROCESSING, [leftover])
    write_jsonl(tmp_path / _SETTLED, [{"id": "zzz-stale"}])
    q = PendingQueue(tmp_path)
    q.enqueue(_mem("q1"), source="dream")

    batch = q.claim()

    assert _contents(batch.entries) == ["p1", "q1"]


def test_an_unreadable_processing_file_makes_claim_raise_before_changing_anything(tmp_path):
    # C459-r: an I/O fault on the processing file (a directory in its place).
    q = PendingQueue(tmp_path)
    q.enqueue(_mem("a"), source="dream")
    before = q.path.read_bytes()
    (tmp_path / _PROCESSING).mkdir()

    with pytest.raises(OSError):
        q.claim()

    assert q.path.read_bytes() == before


@pytest.mark.parametrize("failing_write", [1, 2, 3], ids=["processing", "settled-reset", "queue-empty"])
def test_claim_is_crash_ordered_at_each_of_its_three_writes(tmp_path, monkeypatch, failing_write):
    # C459-r: inject a failure at each write of `claim`. The processing file is written FIRST, so nothing is ever lost:
    # at (1) the queue is byte-identical and there is no processing file; at (2) and (3) the entries are in BOTH files.
    import brain.memory.pending as pending_mod

    q = PendingQueue(tmp_path)
    for c in ("a", "b"):
        q.enqueue(_mem(c), source="dream")
    before = q.path.read_bytes()
    real = pending_mod.write_jsonl
    calls = {"n": 0}

    def flaky(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == failing_write:
            raise OSError("injected")
        return real(*args, **kwargs)

    monkeypatch.setattr(pending_mod, "write_jsonl", flaky)
    with pytest.raises(OSError):
        q.claim()
    monkeypatch.setattr(pending_mod, "write_jsonl", real)

    if failing_write == 1:
        assert q.path.read_bytes() == before and not (tmp_path / _PROCESSING).exists()
    else:
        assert _contents(read_jsonl(tmp_path / _PROCESSING)) == ["a", "b"]
        assert _contents(read_jsonl(q.path)) == ["a", "b"]
    # Recovery: everything is still there (duplicates are expected after a mid-claim crash; the gate drops exact repeats).
    got = _contents(q.claim().entries)
    assert sorted(set(got)) == ["a", "b"]


def test_enqueue_during_a_claimed_run_lands_in_the_queue_not_the_processing_file(tmp_path):
    q = PendingQueue(tmp_path)
    q.enqueue(_mem("a"), source="dream")
    batch = q.claim()

    q.enqueue(_mem("late"), source="dream")

    assert _contents(read_jsonl(q.path)) == ["late"]
    assert _contents(read_jsonl(tmp_path / _PROCESSING)) == ["a"]
    batch.close()


def test_drain_is_unchanged(tmp_path):
    q = PendingQueue(tmp_path)
    q.enqueue(_mem("a"), source="dream")

    assert _contents(q.drain()) == ["a"]
    assert q.drain() == []


def test_no_entry_is_lost_or_claimed_twice_under_an_enqueue_claim_race(tmp_path):
    # C459-s2: like the existing C10 test for `drain` (tests/test_consolidation_gate.py), for `claim`.
    q = PendingQueue(tmp_path)
    n = 60
    claimed: list[str] = []
    lock = threading.Lock()
    start = threading.Event()

    def enqueue_worker():
        start.wait()
        for i in range(n):
            q.enqueue(_mem(f"race {i}"), source="dream")

    def claim_worker():
        start.wait()
        for _ in range(30):
            batch = q.claim()
            for e in batch.entries:
                batch.settle(e)
            batch.close()
            with lock:
                claimed.extend(_contents(batch.entries))

    threads = [threading.Thread(target=enqueue_worker), threading.Thread(target=claim_worker)]
    for t in threads:
        t.start()
    start.set()
    for t in threads:
        t.join()
    final = q.claim()
    claimed.extend(_contents(final.entries))

    assert len(claimed) == n and len(set(claimed)) == n


# ---------------------------------------------------------------------------
# G3 evidence: a settle record that cannot be written names the entry (code review, part 2)
# ---------------------------------------------------------------------------


def test_a_failed_settle_record_names_the_entry_and_keeps_it_unsettled(tmp_path, monkeypatch, caplog):
    import logging

    import brain.memory.pending as pending_mod

    q = PendingQueue(tmp_path)
    q.enqueue(_mem("alpha"), source="dream")
    batch = q.claim()
    entry = batch.entries[0]

    def boom(*a, **k):
        raise OSError("disk full")

    monkeypatch.setattr(pending_mod, "append_jsonl", boom)
    with caplog.at_level(logging.WARNING):
        batch.settle(entry)

    text = caplog.text
    assert entry["_claim_id"] in text and entry["id"] in text and "disk full" in text
    monkeypatch.undo()
    batch.close()
    assert (tmp_path / _PROCESSING).exists()  # still unsettled: the next claim replays it
    assert _contents(q.claim().entries) == ["alpha"]


# ---------------------------------------------------------------------------
# O3: a damaged line is kept aside (raw bytes, with evidence), never skipped and then rewritten away
# ---------------------------------------------------------------------------

_DAMAGED = "pending_candidates.damaged.jsonl"
_BAD_LINE = b'{"id": "torn", "content": \xff\xfe not json'


def _good_line(content: str, claim_id: str | None = None) -> bytes:
    import json

    entry = {**_mem(content).to_dict(), "_source": "dream", "_enqueued_at": "t"}
    if claim_id:
        entry["_claim_id"] = claim_id
    return json.dumps(entry).encode("utf-8")


def _stamp_folders(tmp_path) -> list:
    """The stamp folders under ``damaged_files/`` (#838 4.1), in name (time) order."""
    folder = tmp_path / "damaged_files"
    return sorted(folder.iterdir()) if folder.exists() else []


def _kept_aside(tmp_path) -> list[dict]:
    """Every record kept aside in ``damaged_files/<stamp>/pending_candidates.damaged.jsonl``, oldest folder first (#838 4.1)."""
    out: list[dict] = []
    for stamp in _stamp_folders(tmp_path):
        p = stamp / _DAMAGED
        if p.exists():
            out.extend(read_jsonl(p))
    return out


def _decoded(record: dict) -> bytes:
    import base64

    return base64.b64decode(record["raw_b64"])


@pytest.mark.parametrize("where", ["processing", "queue"])
def test_claim_keeps_a_damaged_line_aside_with_evidence(tmp_path, caplog, where):
    import logging

    q = PendingQueue(tmp_path)
    body = _good_line("alpha", "c1") + b"\n" + _BAD_LINE + b"\n" + _good_line("beta", "c2") + b"\n"
    if where == "processing":
        (tmp_path / _PROCESSING).write_bytes(body)
    else:
        q.path.write_bytes(body)

    with caplog.at_level(logging.WARNING):
        batch = q.claim()

    assert _contents(batch.entries) == ["alpha", "beta"]
    kept = _kept_aside(tmp_path)
    assert len(kept) == 1 and _decoded(kept[0]) == _BAD_LINE
    assert kept[0]["from"] == (_PROCESSING if where == "processing" else "pending_candidates.jsonl")
    assert kept[0]["kept_at"] and kept[0]["line"] == 2
    assert "damaged" in caplog.text
    # #838 4.1: the line is kept in ONE stamp folder under damaged_files/, and nothing is written at the persona root any more
    from brain.utils.time import parse_filename_safe_timestamp

    (stamp,) = _stamp_folders(tmp_path)
    parse_filename_safe_timestamp(stamp.name)
    assert (stamp / _DAMAGED).exists()
    assert not (tmp_path / _DAMAGED).exists()


def test_drain_keeps_a_damaged_line_aside_too(tmp_path):
    q = PendingQueue(tmp_path)
    q.path.write_bytes(_good_line("alpha") + b"\n" + _BAD_LINE + b"\n")

    got = q.drain()

    assert _contents(got) == ["alpha"]
    kept = _kept_aside(tmp_path)
    assert len(kept) == 1 and _decoded(kept[0]) == _BAD_LINE and kept[0]["from"] == "pending_candidates.jsonl"
    assert len(_stamp_folders(tmp_path)) == 1 and not (tmp_path / _DAMAGED).exists()


def test_a_keep_aside_write_failure_makes_claim_raise_before_changing_anything(tmp_path, monkeypatch):
    import brain.health.json_io as json_io_mod

    q = PendingQueue(tmp_path)
    q.path.write_bytes(_good_line("alpha") + b"\n" + _BAD_LINE + b"\n")
    before = q.path.read_bytes()
    real = json_io_mod.append_jsonl

    def flaky(path, *a, **k):
        if str(path).endswith(_DAMAGED):
            raise OSError("read-only")
        return real(path, *a, **k)

    monkeypatch.setattr(json_io_mod, "append_jsonl", flaky)

    with pytest.raises(OSError):
        q.claim()

    assert q.path.read_bytes() == before and not (tmp_path / _PROCESSING).exists()


def test_the_older_root_file_is_neither_read_nor_changed_by_a_keep_aside(tmp_path):
    # #838 row 13: "the root file stays". An older version's records are still counted by the alarm (6.3) and are not moved.
    root = tmp_path / _DAMAGED
    root.write_bytes(b'{"kept_at": "2026-10-01T00:00:00+00:00", "from": "pending_candidates.jsonl", "line": 1}\n')
    before = (root.read_bytes(), root.stat().st_mtime_ns)
    q = PendingQueue(tmp_path)
    q.path.write_bytes(_good_line("alpha") + b"\n" + _BAD_LINE + b"\n")

    q.claim()

    assert (root.read_bytes(), root.stat().st_mtime_ns) == before
    assert len(_kept_aside(tmp_path)) == 1


def test_a_claim_with_damage_in_both_files_keeps_each_aside_and_reports_each(tmp_path):
    # #838 4.1, 6.1: the two legs of a claim are two keep-asides, one report row each, named by their own source file.
    q = PendingQueue(tmp_path)
    (tmp_path / _PROCESSING).write_bytes(_good_line("alpha", "c1") + b"\n" + _BAD_LINE + b"\n")
    q.path.write_bytes(_BAD_LINE + b"\n" + _good_line("beta") + b"\n")

    batch = q.claim()

    assert _contents(batch.entries) == ["alpha", "beta"]
    assert sorted(r["from"] for r in _kept_aside(tmp_path)) == ["pending_candidates.jsonl", _PROCESSING]
    rows = read_jsonl(tmp_path / "heartbeats.log.jsonl")
    assert sorted(r["anomalies"][0]["file"] for r in rows) == ["pending_candidates.jsonl", _PROCESSING]
    assert {(r["anomalies"][0]["kind"], r["anomalies"][0]["action"]) for r in rows} == {("json_parse_error", "kept_aside")}


@pytest.mark.parametrize("call", ["claim", "drain"])
def test_the_queue_hands_each_file_to_the_shared_step_with_its_persona_folder_and_name(tmp_path, monkeypatch, call):
    # The queue holds no copy of the keep-aside step (#838 4.1): every read goes to json_io.read_keeping_damaged with the persona
    # folder the queue was made with and the shared kept-aside file name.
    import brain.memory.pending as pending_mod

    seen: list[tuple[str, object, object]] = []
    real = pending_mod.read_keeping_damaged

    def spy(path, persona_dir, **kwargs):
        seen.append((path.name, persona_dir, kwargs.get("damaged_name")))
        return real(path, persona_dir, **kwargs)

    monkeypatch.setattr(pending_mod, "read_keeping_damaged", spy)
    q = PendingQueue(tmp_path)
    (tmp_path / _PROCESSING).write_bytes(_good_line("alpha", "c1") + b"\n")
    q.path.write_bytes(_good_line("beta") + b"\n")

    getattr(q, call)()

    expected = [("pending_candidates.jsonl", tmp_path, _DAMAGED)]
    if call == "claim":
        expected = [(_PROCESSING, tmp_path, _DAMAGED), *expected]
    assert seen == expected
    assert not hasattr(q, "damaged_path") and not hasattr(q, "_read_keeping_damaged")


def test_a_claim_whose_second_leg_fails_to_keep_aside_stops_with_the_first_legs_row_and_repeats_that_leg_next_time(
    tmp_path, monkeypatch
):
    # [#838 s13 E1], C4's last sentence: the processing leg keeps its line aside and reports it; the queue leg's keep-aside then fails,
    # so the claim raises with both files unchanged; the next claim keeps the processing leg's line aside again (the accepted duplicate).
    import brain.health.json_io as json_io_mod

    q = PendingQueue(tmp_path)
    processing = _good_line("alpha", "c1") + b"\n" + _BAD_LINE + b"\n"
    queue_body = _BAD_LINE + b"\n" + _good_line("beta") + b"\n"
    (tmp_path / _PROCESSING).write_bytes(processing)
    q.path.write_bytes(queue_body)
    real = json_io_mod.append_jsonl
    calls = {"n": 0}

    def flaky(path, *a, **k):
        if str(path).endswith(_DAMAGED):
            calls["n"] += 1
            if calls["n"] == 2:  # the queue leg's append
                raise OSError("read-only")
        return real(path, *a, **k)

    monkeypatch.setattr(json_io_mod, "append_jsonl", flaky)
    with pytest.raises(OSError):
        q.claim()

    assert (tmp_path / _PROCESSING).read_bytes() == processing and q.path.read_bytes() == queue_body
    actions = [(r["anomalies"][0]["file"], r["anomalies"][0]["action"]) for r in read_jsonl(tmp_path / "heartbeats.log.jsonl")]
    assert actions == [(_PROCESSING, "kept_aside"), ("pending_candidates.jsonl", "alarmed_unrecoverable")]
    assert [r["from"] for r in _kept_aside(tmp_path)] == [_PROCESSING]

    monkeypatch.setattr(json_io_mod, "append_jsonl", real)
    batch = q.claim()

    assert _contents(batch.entries) == ["alpha", "beta"]
    assert sorted(r["from"] for r in _kept_aside(tmp_path)) == [
        "pending_candidates.jsonl", _PROCESSING, _PROCESSING,
    ]  # fmt: skip


def test_a_failed_write_after_the_keep_aside_repeats_it_at_the_next_claim_one_duplicate(tmp_path, monkeypatch):
    # [#838 s13 E1] (spec 4.1, acceptance A-25 "one duplicate, pinned"): the damaged line is kept aside BEFORE the claim's writes; a
    # failed write leaves the line in its file, and the next claim keeps it aside again into the file of its own stamp folder.
    import brain.health.json_io as json_io_mod
    import brain.memory.pending as pending_mod

    stamps = iter(["2026-12-16T05-00-00.000000Z", "2026-12-16T05-00-01.000000Z"])  # two calls can tie on a coarse clock
    monkeypatch.setattr(json_io_mod, "_filename_safe_timestamp", lambda _now: next(stamps))
    q = PendingQueue(tmp_path)
    q.path.write_bytes(_good_line("alpha") + b"\n" + _BAD_LINE + b"\n")
    before = q.path.read_bytes()
    real = pending_mod.write_jsonl
    calls = {"n": 0}

    def flaky(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            raise OSError("injected")
        return real(*args, **kwargs)

    monkeypatch.setattr(pending_mod, "write_jsonl", flaky)
    with pytest.raises(OSError):
        q.claim()
    assert q.path.read_bytes() == before and len(_kept_aside(tmp_path)) == 1

    batch = q.claim()

    assert _contents(batch.entries) == ["alpha"]
    kept = _kept_aside(tmp_path)
    assert len(kept) == 2 and _decoded(kept[0]) == _decoded(kept[1]) == _BAD_LINE
    assert [f.name for f in _stamp_folders(tmp_path)] == ["2026-12-16T05-00-00.000000Z", "2026-12-16T05-00-01.000000Z"]


# ---------------------------------------------------------------------------
# O4: reappraise items are not piled up. The dedup is in `claim()` ONLY (#470 review item 4): the enqueue on the prompt-build
# hot path is one locked append that reads nothing.
# ---------------------------------------------------------------------------


def _reappraise_ids(entries) -> list[str]:
    return [e["memory_id"] for e in entries if e.get("_route") == "reappraise_importance"]


def _reappraise_line(memory_id: str) -> bytes:
    return (
        b'{"_route": "reappraise_importance", "memory_id": "%s", "_source": "recall", "_enqueued_at": "t"}\n'
        % memory_id.encode()
    )


def test_enqueue_reappraisals_is_one_plain_append_that_does_not_dedupe(tmp_path):
    # The hot path writes what it is given; the collapse of repeats is the claim's job (#470 review item 4).
    q = PendingQueue(tmp_path)

    assert q.enqueue_reappraisals(["m1", "m2", "m1"], source="recall") == 3
    assert q.enqueue_reappraisals(["m2", "m3"], source="recall") == 2
    q.enqueue_reappraisal("m1", source="recall")

    assert _reappraise_ids(read_jsonl(q.path)) == ["m1", "m2", "m1", "m2", "m3", "m1"]


def test_enqueue_reappraisals_reads_neither_the_queue_nor_the_processing_file(tmp_path, monkeypatch):
    # Fails before the change: the dedup read both files (the cost grew with their size, on every prompt build).
    import builtins
    import io
    import os

    import brain.memory.pending as pending_mod

    q = PendingQueue(tmp_path)
    q.path.write_bytes(b"".join(_reappraise_line(f"q{i}") for i in range(200)))
    write_jsonl(tmp_path / _PROCESSING, [{"_route": "reappraise_importance", "memory_id": f"p{i}", "_claim_id": f"c{i}"} for i in range(200)])
    queue_before = q.path.read_bytes()

    def _boom(*_a, **_k):
        raise AssertionError("the hot path read a queue file")

    for name in ("read_jsonl", "iter_jsonl_raw"):
        monkeypatch.setattr(pending_mod, name, _boom)
    monkeypatch.setattr(PendingQueue, "_unsettled_processing", _boom)
    monkeypatch.setattr(pending_mod, "read_keeping_damaged", _boom)

    reads: list[str] = []
    real_open = io.open

    def spy(file, mode="r", *args, **kwargs):
        name = os.fspath(file) if isinstance(file, (str, os.PathLike)) else ""
        if name.endswith((".jsonl",)) and "r" in mode and "+" not in mode:
            reads.append(f"{os.path.basename(name)} {mode}")
        if os.path.basename(name) == _PROCESSING:
            reads.append(f"{_PROCESSING} {mode}")
        return real_open(file, mode, *args, **kwargs)

    monkeypatch.setattr(io, "open", spy)
    monkeypatch.setattr(builtins, "open", spy)

    assert q.enqueue_reappraisals(["m1", "q3", "p4"], source="recall") == 3

    assert reads == []  # no read-mode open of a queue file, and the processing file is not opened at all
    assert q.path.read_bytes().startswith(queue_before)  # an append, nothing rewritten
    assert _reappraise_ids(read_jsonl(q.path))[-3:] == ["m1", "q3", "p4"]


def test_claim_collapses_the_duplicates_enqueued_since_an_earlier_claim_and_leaves_one_line_per_id(tmp_path):
    q = PendingQueue(tmp_path)
    q.enqueue_reappraisals(["m1", "m2", "m1"], source="recall")
    q.enqueue_reappraisals(["m2", "m3"], source="recall")

    batch = q.claim()

    assert _reappraise_ids(batch.entries) == ["m1", "m2", "m3"]  # one per memory, first seen order
    assert _reappraise_ids(read_jsonl(tmp_path / _PROCESSING)) == ["m1", "m2", "m3"]  # the duplicates are in neither file
    assert read_jsonl(q.path) == []


def test_claim_collapses_a_new_duplicate_against_an_unsettled_leftover(tmp_path):
    q = PendingQueue(tmp_path)
    q.enqueue_reappraisals(["m1", "m2"], source="recall")
    batch = q.claim()
    batch.settle(batch.entries[0])  # m1 is dealt with; m2 is still held (an outage)

    q.enqueue_reappraisals(["m1", "m2"], source="recall")  # recall touches both again
    second = q.claim()

    assert _reappraise_ids(second.entries) == ["m2", "m1"]  # the held m2 once (leftover first), the settled m1 again
    assert _reappraise_ids(read_jsonl(tmp_path / _PROCESSING)) == ["m2", "m1"]
    assert read_jsonl(q.path) == []


def test_the_files_do_not_grow_with_the_number_of_ticks_in_an_outage(tmp_path):
    # An outage: every tick the recall enqueues the same ids again and the gate settles none of them.
    q = PendingQueue(tmp_path)
    ids = [f"m{i}" for i in range(20)]
    sizes = []
    for _ in range(30):
        q.enqueue_reappraisals(ids, source="recall")
        q.enqueue_reappraisals(ids[:5], source="recall")  # the second recall pass of the same turn
        batch = q.claim()
        assert _reappraise_ids(batch.entries) == ids
        batch.close()  # nothing settled: both files stay for the next claim
        sizes.append((len(read_jsonl(q.path)), len(read_jsonl(tmp_path / _PROCESSING))))
    assert set(sizes) == {(0, 20)}  # queue emptied by each claim; processing file = one line per distinct id, every tick
    assert read_jsonl(tmp_path / _SETTLED) == []

    final = q.claim()  # the login is back: everything is settled
    for e in final.entries:
        final.settle(e)
    final.close()
    assert not (tmp_path / _PROCESSING).exists() and not (tmp_path / _SETTLED).exists()


def test_a_settled_reappraisal_can_be_enqueued_and_claimed_again(tmp_path):
    q = PendingQueue(tmp_path)
    q.enqueue_reappraisal("m1", source="recall")
    first = q.claim()
    for e in first.entries:
        first.settle(e)
    first.close()

    q.enqueue_reappraisal("m1", source="recall")

    assert _reappraise_ids(q.claim().entries) == ["m1"]


def test_claim_deduplicates_reappraise_items_already_piled_up(tmp_path):
    q = PendingQueue(tmp_path)
    q.path.write_bytes(_reappraise_line("m1") * 3 + _good_line("alpha") + b"\n")

    batch = q.claim()

    assert _reappraise_ids(batch.entries) == ["m1"] and _contents([e for e in batch.entries if "content" in e]) == ["alpha"]


# ---------------------------------------------------------------------------
# N3: claimed candidates are still visible to read_recent while they wait
# ---------------------------------------------------------------------------


def test_read_recent_sees_unsettled_claimed_candidates_but_not_settled_ones(tmp_path):
    q = PendingQueue(tmp_path)
    for c in ("held", "done"):
        q.enqueue(_mem(c), source="dream")
    batch = q.claim()
    batch.settle(next(e for e in batch.entries if e["content"] == "done"))
    q.enqueue(_mem("newest"), source="dream")

    got = [m.content for m in q.read_recent("dream", limit=10)]

    assert got == ["newest", "held"]  # newest first; the settled one is gone, the held one is not invisible


def test_read_recent_does_not_list_an_entry_twice_after_a_mid_claim_crash(tmp_path):
    q = PendingQueue(tmp_path)
    q.enqueue(_mem("alpha"), source="dream")
    rows = read_jsonl(q.path)
    write_jsonl(tmp_path / _PROCESSING, [{**r, "_claim_id": "c1"} for r in rows])  # entries in BOTH files

    assert [m.content for m in q.read_recent("dream", limit=10)] == ["alpha"]


# ---------------------------------------------------------------------------
# NB1: a queue holding only damaged lines is emptied once they are kept aside
# ---------------------------------------------------------------------------


def test_a_queue_with_only_a_damaged_line_is_emptied_and_kept_aside_once(tmp_path):
    q = PendingQueue(tmp_path)
    q.path.write_bytes(_BAD_LINE + b"\n")

    for _ in range(5):
        batch = q.claim()
        assert batch.entries == []

    assert len(_kept_aside(tmp_path)) == 1 and _decoded(_kept_aside(tmp_path)[0]) == _BAD_LINE
    assert q.path.read_bytes() == b""  # emptied after the first claim: nothing is re-kept on later ticks


def test_leftovers_plus_a_damaged_only_queue_keep_the_line_aside_once(tmp_path):
    q = PendingQueue(tmp_path)
    q.enqueue(_mem("held"), source="dream")
    q.claim()  # "killed": an unsettled leftover in the processing file
    q.path.write_bytes(_BAD_LINE + b"\n")

    first = q.claim()
    second = q.claim()
    third = q.claim()

    assert _contents(first.entries) == ["held"] and _contents(second.entries) == ["held"] and _contents(third.entries) == ["held"]
    assert len(_kept_aside(tmp_path)) == 1
    assert q.path.read_bytes() == b""


def test_a_processing_file_holding_only_damaged_lines_is_cleared_and_kept_aside_once(tmp_path):
    q = PendingQueue(tmp_path)
    (tmp_path / _PROCESSING).write_bytes(_BAD_LINE + b"\n")

    for _ in range(3):
        assert q.claim().entries == []

    assert len(_kept_aside(tmp_path)) == 1
