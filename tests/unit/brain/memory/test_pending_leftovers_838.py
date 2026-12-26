"""#838 2.3, A-65: the pending queue's files when they cannot be read, driven through the real gate run.

A read fault is simulated at ``builtins.open`` / ``io.open`` by inode (appends included, as a real permission fault refuses them),
never by ``chmod``, which Windows ignores. The persona is synthetic.
"""

from __future__ import annotations

import builtins
import contextlib
import io
import json
import logging
import os
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from brain import dev_constants
from brain.emotion import nudge_scale_fix
from brain.engines.consolidation import Decision, UnusableClassifierReply, run_consolidation
from brain.health import sidecar_sweep, unreadable
from brain.health.sidecar_sweep import sweep_stale_sidecars
from brain.health.unreadable import queue_leftovers, run_unreadable_pass
from brain.memory import pending as pending_module
from brain.memory.pending import PendingQueue
from brain.memory.store import Memory, MemoryStore
from brain.utils import damaged_files, file_ops


class Faults:
    """Unreadable files (by inode, so a rename keeps the fault and a new file under the old name reads), under their own name or
    one that starts with it (a file moved aside; the name is compared too because a file system gives a deleted file's inode to
    the next new file), and files another program holds: their rename or delete is refused (by name)."""

    def __init__(self, monkeypatch):
        self.locked: set[tuple[int, str]] = set()
        self.no_rename: set[str] = set()
        self.no_delete: set[str] = set()
        real_open, real_replace, real_delete = builtins.open, file_ops.replace_file, file_ops.delete_file

        def guarded(file, mode="r", *args, **kwargs):
            if ("r" in mode or "+" in mode) and not isinstance(file, int):
                with contextlib.suppress(FileNotFoundError):
                    if self._holds(Path(file)):
                        raise PermissionError(13, "locked", str(file))
            return real_open(file, mode, *args, **kwargs)

        def replace(src, dst):
            if Path(src).name in self.no_rename:
                raise PermissionError(13, "held", str(src))
            real_replace(src, dst)

        def delete(path):
            name = Path(path).name
            if "damaged_files" in Path(path).parts and any(name == n or name.startswith(f"{n}.") for n in self.no_delete):
                raise PermissionError(13, "held", str(path))
            real_delete(path)

        monkeypatch.setattr(builtins, "open", guarded)
        monkeypatch.setattr(io, "open", guarded)
        monkeypatch.setattr(unreadable, "replace_file", replace)
        monkeypatch.setattr(damaged_files, "replace_file", replace)
        monkeypatch.setattr(file_ops, "delete_file", delete)
        monkeypatch.setattr(sidecar_sweep, "delete_file", delete)

    def lock(self, path: Path) -> None:
        self.locked.add((path.stat().st_ino, path.resolve().name))

    def _holds(self, path: Path) -> bool:
        inode = path.stat().st_ino
        return any(inode == held and path.resolve().name.startswith(name) for held, name in self.locked)

    def clear(self) -> None:
        self.locked.clear()
        self.no_rename.clear()
        self.no_delete.clear()


@pytest.fixture
def faults(monkeypatch):
    return Faults(monkeypatch)


@pytest.fixture
def persona(tmp_path, monkeypatch):
    monkeypatch.setenv("KINDLED_HOME", str(tmp_path))
    folder = tmp_path / "personas" / "bob"
    folder.mkdir(parents=True)
    return folder


@pytest.fixture
def store(persona):
    opened = MemoryStore(persona / "memories.db")
    yield opened
    opened.close()


def _mem(content: str) -> Memory:
    return Memory.create_new(content=content, memory_type="dream", domain="us", emotions={})


def _add(queue: PendingQueue, content: str) -> None:
    queue.enqueue(_mem(content), source="dream")


def _gate(store: MemoryStore, persona: Path):
    return run_consolidation(store, persona_dir=persona, classifier=lambda _cand, _context: Decision("new"))


def _stored(store: MemoryStore) -> list[str]:
    return sorted(m.content for m in store.list_by_type("dream"))


STAMP = "2026-12-01T00-00-00Z"


def _leftovers(persona: Path) -> list[Path]:
    """The queue files in ``damaged_files/``."""
    return sorted(persona.glob("damaged_files/pending_candidates*"))


def _aside(persona: Path, live: Path) -> Path:
    """Move a queue file into ``damaged_files/``, as a fault would."""
    return damaged_files.move_aside(live, persona, STAMP, flat=True)


def _claimed_batch(queue: PendingQueue) -> None:
    """An interrupted gate run: "alpha" promoted and marked, "bravo" still to do."""
    _add(queue, "alpha apples")
    _add(queue, "bravo boats")
    batch = queue.claim()
    batch.settle(batch.entries[0])
    batch.close()


def _reported(persona: Path) -> set[str]:
    log = persona / "heartbeats.log.jsonl"
    if not log.exists():
        return set()
    return {a["file"] for line in log.read_text().splitlines() for a in json.loads(line)["anomalies"] if a["kind"] == "io_fault"}


@pytest.mark.parametrize("met_by", ["write", "gate"])
@pytest.mark.parametrize("end", ["reads again after 13 days", "cleaned up after 14 days"])
def test_an_unreadable_queue_file_goes_to_damaged_files_and_is_taken_in_or_cleaned_up(persona, store, faults, met_by, end):
    queue = PendingQueue(persona)
    _add(queue, "old orchard")
    faults.lock(queue.path)
    if met_by == "gate":
        _gate(store, persona)
        assert not queue.path.exists()
    _add(queue, "new nettle")

    (moved,) = _leftovers(persona)
    assert moved.name.startswith(f"{queue.path.name}.") and moved.parent == persona / "damaged_files"
    _gate(store, persona)
    sweep_stale_sidecars(persona, now=datetime.now(UTC) + timedelta(days=13))

    assert _stored(store) == ["new nettle"]
    assert moved.exists() and moved.name in _reported(persona)
    assert run_unreadable_pass(persona) == []  # reported, not offered for replacement

    if end.startswith("cleaned"):
        sweep_stale_sidecars(persona, now=datetime.now(UTC) + timedelta(days=15))
        assert not moved.exists()
    faults.clear()
    _gate(store, persona)
    _gate(store, persona)

    assert _stored(store) == (["new nettle"] if end.startswith("cleaned") else ["new nettle", "old orchard"])
    assert _leftovers(persona) == []


@pytest.mark.parametrize("locked", ["processing_path", "settled_path"])
def test_the_processing_file_and_its_marks_are_set_aside_and_come_back_together(persona, store, faults, locked):
    queue = PendingQueue(persona)
    _claimed_batch(queue)
    faults.lock(getattr(queue, locked))
    _add(queue, "cedar cones")

    _gate(store, persona)

    assert _stored(store) == ["cedar cones"]
    (processing,) = queue_leftovers(queue.processing_path)
    stamp = processing.name.removeprefix(f"{queue.processing_path.name}.")
    assert [mark.name for mark in queue_leftovers(queue.settled_path)] == [f"{queue.settled_path.name}.{stamp}"]

    faults.clear()
    _gate(store, persona)

    assert _stored(store) == ["bravo boats", "cedar cones"]  # "alpha" was marked: not promoted again
    assert _leftovers(persona) == []


def test_a_stop_between_the_two_moves_is_finished_before_anything_is_promoted(persona, store):
    queue = PendingQueue(persona)
    _claimed_batch(queue)
    _aside(persona, queue.processing_path)

    queue.scale_up_small_making_candidates(store)  # the next start runs before the next gate run
    _gate(store, persona)

    assert _stored(store) == ["bravo boats"]
    assert _leftovers(persona) == []


@pytest.mark.parametrize("locked", ["path", "processing_path", "settled_path"])
def test_the_start_up_fix_renames_nothing_and_loses_nothing(persona, store, faults, locked):
    queue = PendingQueue(persona)
    _claimed_batch(queue)
    _add(queue, "cedar cones")
    faults.lock(getattr(queue, locked))

    queue.scale_up_small_making_candidates(store)

    assert _leftovers(persona) == []
    faults.clear()
    _gate(store, persona)
    assert _stored(store) == ["bravo boats", "cedar cones"]


@pytest.mark.parametrize(
    ("locked", "half_moved", "held"),
    [
        ("settled_path", None, "settled_path"),
        ("settled_path", None, "processing_path"),
        ("processing_path", None, "processing_path"),
        (None, "processing_path", "settled_path"),
    ],
    ids=["marks-held", "other-half-held", "batch-held", "finishing-refused"],
)
def test_a_pair_that_cannot_be_renamed_fails_the_gate_run_and_keeps_every_claimed_memory(
    persona, store, faults, locked, half_moved, held
):
    queue = PendingQueue(persona)
    _claimed_batch(queue)
    if half_moved:
        _aside(persona, getattr(queue, half_moved))
    if locked:
        faults.lock(getattr(queue, locked))
    faults.no_rename.add(getattr(queue, held).name)

    with pytest.raises(OSError):
        _gate(store, persona)

    assert _stored(store) == []
    faults.clear()
    _gate(store, persona)
    assert _stored(store) == ["bravo boats"]
    assert _leftovers(persona) == []


def test_a_queue_file_that_cannot_be_renamed_refuses_the_write_and_is_left_by_the_gate(persona, store, faults):
    queue = PendingQueue(persona)
    _claimed_batch(queue)
    _add(queue, "old orchard")
    faults.lock(queue.path)
    faults.no_rename.add(queue.path.name)

    with pytest.raises(PermissionError):
        _add(queue, "new nettle")
    before = queue.path.stat()
    _gate(store, persona)

    assert _stored(store) == ["bravo boats"]
    assert queue.path.stat() == before and queue.path.name in _reported(persona)
    faults.clear()
    _gate(store, persona)
    assert _stored(store) == ["bravo boats", "old orchard"]


@pytest.mark.parametrize("kind", ["queue file", "claimed batch"])
def test_a_set_aside_file_that_cannot_be_deleted_is_not_worked_on(persona, store, faults, kind):
    queue = PendingQueue(persona)
    if kind == "queue file":
        _add(queue, "bravo boats")
        live = queue.path
    else:
        _claimed_batch(queue)
        live = queue.processing_path
    faults.lock(live)
    _gate(store, persona)
    faults.clear()
    faults.no_delete.add(live.name)
    _add(queue, "cedar cones")

    _gate(store, persona)
    _gate(store, persona)

    assert _stored(store) == ["cedar cones"]
    assert any(p.name.startswith(f"{live.name}.") for p in _leftovers(persona))
    faults.clear()
    _gate(store, persona)
    assert _stored(store) == ["bravo boats", "cedar cones"]
    assert _leftovers(persona) == []


def test_a_second_process_meeting_the_same_fault_renames_nothing(persona, faults, monkeypatch):
    queue = PendingQueue(persona)
    _add(queue, "old orchard")
    faults.lock(queue.path)
    real_lock = pending_module.file_lock

    @contextlib.contextmanager
    def after_the_other(path, **kwargs):
        monkeypatch.setattr(pending_module, "file_lock", real_lock)
        _add(PendingQueue(persona), "their thistle")  # the other process gets the lock first
        with real_lock(path, **kwargs) as held:
            yield held

    monkeypatch.setattr(pending_module, "file_lock", after_the_other)

    _add(queue, "my maple")

    assert len(_leftovers(persona)) == 1
    assert [json.loads(line)["content"] for line in queue.path.read_text().splitlines()] == ["their thistle", "my maple"]


def test_a_full_disk_renames_nothing(persona, monkeypatch):
    queue = PendingQueue(persona)
    _add(queue, "old orchard")

    def full(*_args, **_kwargs):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(pending_module, "append_jsonl", full)

    with pytest.raises(OSError, match="No space left"):
        _add(queue, "new nettle")

    assert queue.path.exists() and _leftovers(persona) == []


def test_a_stop_before_the_delete_leaves_the_entries_to_their_file_until_it_goes(persona, store, faults, monkeypatch):
    queue = PendingQueue(persona)
    _add(queue, "bravo boats")
    _aside(persona, queue.path)

    def stop(path):
        raise SystemExit("stopped")

    with monkeypatch.context() as stopped:
        stopped.setattr(file_ops, "delete_file", stop)
        with pytest.raises(SystemExit):
            _gate(store, persona)
    faults.lock(_leftovers(persona)[0])  # and then it cannot be read either
    _gate(store, persona)

    assert _stored(store) == []
    faults.clear()
    _gate(store, persona)
    assert _stored(store) == ["bravo boats"]
    assert _leftovers(persona) == []


def test_an_entry_whose_id_is_already_in_the_database_does_not_stop_the_run(persona, store):
    queue = PendingQueue(persona)
    stored = _mem("old orchard")
    store.create(stored)
    queue.enqueue(replace(stored, content="another text entirely"), source="dream")  # the database refuses the id
    _aside(persona, queue.path)
    _add(queue, "new nettle")

    _gate(store, persona)

    assert _stored(store) == ["new nettle", "old orchard"]
    assert _leftovers(persona) == []


@pytest.mark.parametrize("kind", ["memory", "weigh-again request"])
def test_an_entry_that_cannot_be_set_aside_waits_alone_and_the_ones_behind_it_are_saved(persona, store, monkeypatch, kind):
    quarantine = persona / "consolidation_quarantine.jsonl"
    quarantine.mkdir()  # the append to it fails
    queue = PendingQueue(persona)
    if kind == "memory":
        _add(queue, "bravo boats")
    else:
        row = _mem("delta dunes")
        store.create(row)
        queue.enqueue_reappraisals([row.id], source="recall")
        real_get = store.get

        def get(memory_id, **kwargs):
            if memory_id == row.id:
                raise ValueError("this row cannot be read")
            return real_get(memory_id, **kwargs)

        monkeypatch.setattr(store, "get", get)
    _add(queue, "cedar cones")

    def classify_one(cand, _context):
        if cand.content == "bravo boats":
            raise UnusableClassifierReply("no verdict", "")
        return Decision("new")

    def run():
        return run_consolidation(store, persona_dir=persona, classifier=classify_one)

    run()

    assert "cedar cones" in _stored(store)
    assert quarantine.name in _reported(persona)
    assert queue.processing_path.exists()

    quarantine.rmdir()
    result = run()

    assert result.quarantined == 1
    (line,) = quarantine.read_text().splitlines()
    assert ("bravo boats" if kind == "memory" else row.id) in line
    assert _stored(store).count("cedar cones") == 1 and not queue.processing_path.exists()


_P, _S = "pending_candidates.processing.jsonl", "pending_candidates.settled.jsonl"


@pytest.mark.parametrize(
    ("unreadable_half", "undeletable", "moved", "stays", "stored"),
    [
        (None, None, "pair", [_P, _S], ["bravo boats"]),
        (None, None, "pair, taken name", [_P, _S], ["bravo boats"]),
        ("processing_path", None, "pair", [], []),
        ("settled_path", None, "pair", [], []),
        ("settled_path", _P, "pair", [_P, _S], []),
        ("processing_path", _S, "pair", [_S], []),
        (None, None, "marks alone", [], []),
    ],
    ids=["reads", "reads-taken-name", "entries-unreadable", "marks-unreadable", "entries-held", "marks-held", "marks-alone"],
)
def test_the_clean_up_takes_a_set_aside_pair_as_one(persona, store, faults, unreadable_half, undeletable, moved, stays, stored):
    queue = PendingQueue(persona)
    _claimed_batch(queue)
    _add(queue, "old orchard")
    alone = _aside(persona, queue.path)  # same date, not part of the pair
    faults.lock(alone)
    if unreadable_half:
        faults.lock(getattr(queue, unreadable_half))
    if moved != "marks alone":
        entries = _aside(persona, queue.processing_path)
        if moved.endswith("taken name"):
            entries.rename(entries.with_name(f"{entries.name}-1"))
    else:
        queue.processing_path.unlink()
    _aside(persona, queue.settled_path)
    if undeletable:
        faults.no_delete.add(f"{undeletable}.{STAMP}")
    _add(queue, "later larch")  # a later batch, looked at after the pair: a failed delete must not spare it
    queue.path.rename(queue.processing_path)
    faults.lock(queue.processing_path)
    damaged_files.move_aside(queue.processing_path, persona, "2026-12-01T00-00-01Z", flat=True)

    sweep_stale_sidecars(persona, now=datetime(2026, 12, 16, tzinfo=UTC))

    assert [p.name.partition(f".{STAMP}")[0] for p in _leftovers(persona)] == stays
    faults.clear()
    if not unreadable_half:
        _gate(store, persona)
        _gate(store, persona)
        assert _stored(store) == stored and _leftovers(persona) == []


def test_a_set_aside_file_with_no_readable_date_is_left_by_the_clean_up_and_still_taken_in(persona, store, faults):
    queue = PendingQueue(persona)
    _add(queue, "bravo boats")
    undated = _aside(persona, queue.path)
    undated = undated.rename(undated.with_name(f"{queue.path.name}.someday"))
    faults.lock(undated)

    sweep_stale_sidecars(persona, now=datetime.now(UTC) + timedelta(days=400))

    assert undated.exists()
    faults.clear()
    _gate(store, persona)
    assert _stored(store) == ["bravo boats"] and _leftovers(persona) == []


def _unlistable(monkeypatch, folder: Path) -> None:
    real = os.listdir

    def listdir(path="."):
        if Path(path) == folder:
            raise PermissionError(13, "denied", str(path))
        return real(path)

    monkeypatch.setattr(os, "listdir", listdir)


@pytest.mark.parametrize("folder", ["damaged_files/2026-12-01T00-00-00Z", "damaged_files"])
def test_only_damaged_files_itself_unlistable_stops_the_gate_run(persona, store, monkeypatch, folder):
    queue = PendingQueue(persona)
    _add(queue, "old orchard")
    _aside(persona, queue.path)
    _add(queue, "new nettle")
    (persona / "damaged_files" / STAMP).mkdir()
    with monkeypatch.context() as broken:
        _unlistable(broken, persona / folder)
        if folder == "damaged_files":
            before = queue.path.read_bytes()
            with pytest.raises(PermissionError):
                _gate(store, persona)
            assert _stored(store) == [] and queue.path.read_bytes() == before and "damaged_files" in _reported(persona)
        else:
            _gate(store, persona)
            assert _stored(store) == ["new nettle", "old orchard"]

    _gate(store, persona)

    assert _stored(store) == ["new nettle", "old orchard"]


@pytest.mark.parametrize("where", ["set aside", "live"])
def test_a_claim_id_of_the_wrong_type_does_not_stop_the_gate_run(persona, store, where):
    queue = PendingQueue(persona)
    _claimed_batch(queue)
    bravo = json.loads(queue.processing_path.read_text().splitlines()[1])
    odd = {**bravo, "id": "odd", "content": "cedar cones", "_claim_id": ["x"]}
    with queue.processing_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(odd) + "\n")
    with queue.settled_path.open("a", encoding="utf-8") as fh:
        fh.write('{"id": {"a": 1}}\n')
    if where == "set aside":
        _aside(persona, queue.processing_path)
        _aside(persona, queue.settled_path)

    _gate(store, persona)

    assert _stored(store) == ["bravo boats", "cedar cones"]


def _making(feelings: dict[str, float]) -> Memory:
    return Memory.create_new(content="a small song", memory_type="making", domain="interior", emotions=feelings)


@pytest.mark.parametrize(
    ("feelings", "steps", "expected"),
    [
        ({"pride": 0.12, "tenderness": 0.08}, "aside fix claim claim", {"pride": 1.2, "tenderness": 0.8}),
        ({"pride": 0.12, "tenderness": 0.08}, "lock fix unlock claim claim", {"pride": 1.2, "tenderness": 0.8}),
        ({"pride": 0.22}, "fix claim claim", {"pride": 2.2}),
        ({"tenderness": 0.08}, "fix claim claim", {"tenderness": 0.8}),
        ({"tenderness": 0.8}, "fix claim", {"tenderness": 0.8}),
        ({"pride": 0.12}, "claim", {"pride": 0.12}),
        ({}, "fix claim claim", {}),
        ({"pride": 0.12}, "rows claim", {"pride": 0.12}),
    ],
    ids=[
        "set-aside file that reads again",
        "live file that reads again",
        "second claim",
        "one feeling of 0.08",
        "at the limit",
        "claim before the fix has run",
        "no feelings",
        "claim with only the rows done",
    ],
)
def test_a_waiting_making_is_scaled_exactly_once(persona, store, faults, feelings, steps, expected):
    queue = PendingQueue(persona)
    queue.enqueue(_making(feelings), source="maker")
    entry = None
    for step in steps.split():
        if step == "aside":
            _aside(persona, queue.path)
        elif step == "lock":
            faults.lock(queue.path)
        elif step == "unlock":
            faults.clear()
        elif step == "fix":
            nudge_scale_fix.scale_up_small_feelings(persona)
        elif step == "rows":
            store.set_x10_progress(dev_constants.NUDGE_SCALE_FIX_PROGRESS_ROWS_DONE)
        else:
            (entry,) = queue.claim(store).entries  # never settled: the next claim takes it again

    assert entry["emotions"] == pytest.approx(expected)
    assert entry["score"] == pytest.approx(sum(expected.values()))


def test_the_gate_promotes_a_making_the_start_up_fix_skipped_at_its_new_size(persona, store, faults, caplog):
    caplog.set_level(logging.INFO, logger="brain.memory.pending")
    queue = PendingQueue(persona)
    making = _making({"pride": 0.12})
    queue.enqueue(making, source="maker")
    faults.lock(queue.path)
    nudge_scale_fix.scale_up_small_feelings(persona)
    faults.clear()

    _gate(store, persona)

    (row,) = store.list_by_type("making")
    assert row._stored_emotions == pytest.approx({"pride": 1.2}) and row._stored_score == pytest.approx(1.2)
    (line,) = [r.getMessage() for r in caplog.records if "claimed candidate" in r.getMessage()]
    assert making.id in line
