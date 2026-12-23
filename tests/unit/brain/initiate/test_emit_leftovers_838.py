"""#838 2.3, A-65: the outreach queue when it cannot be read, driven through the real review tick. The persona is synthetic."""

from __future__ import annotations

import builtins
import contextlib
import io
import itertools
import json
import os
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from brain.health.sidecar_sweep import sweep_stale_sidecars
from brain.initiate import emit
from brain.initiate.emit import emit_initiate_candidate, read_candidates
from brain.initiate.review import run_initiate_review_tick
from brain.initiate.schemas import SemanticContext
from brain.utils import damaged_files, unreadable_marks
from tests.unit.brain.initiate.test_review import _promote_all_reflection_run

OLD_TIME = datetime(2020, 1, 1, tzinfo=UTC)


@pytest.fixture(autouse=True)
def _setup(monkeypatch):
    monkeypatch.setattr("brain.initiate.review.reflection_run", _promote_all_reflection_run)
    yield
    for path in unreadable_marks.noted():
        unreadable_marks.forget(path)


@pytest.fixture
def locked(monkeypatch):
    """The inodes whose reads and appends fail."""
    inodes: set[int] = set()
    real_open = builtins.open

    def guarded(file, mode="r", *args, **kwargs):
        if ("r" in mode or "+" in mode) and not isinstance(file, int):
            with contextlib.suppress(FileNotFoundError):
                if Path(file).stat().st_ino in inodes:
                    raise PermissionError(13, "locked", str(file))
        return real_open(file, mode, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", guarded)
    monkeypatch.setattr(io, "open", guarded)
    return inodes


def _queue(persona: Path) -> Path:
    return persona / "initiate_candidates.jsonl"


def _emit(persona: Path, source_id: str, **kwargs) -> None:
    emit_initiate_candidate(
        persona,
        kind="message",
        source="dream",
        source_id=source_id,
        semantic_context=SemanticContext(linked_memory_ids=[], topic_tags=["dream"]),
        **kwargs,
    )


def _tick(persona: Path) -> None:
    provider = MagicMock()
    provider.complete = MagicMock(
        side_effect=itertools.cycle(["subject", "tone", '{"decision": "send_quiet", "reasoning": "x"}'])
    )
    run_initiate_review_tick(persona, provider=provider, voice_template="x", cap_per_tick=10)


def _sent(persona: Path) -> list[str]:
    """The candidate id of every audit row, one per reach-out the review acted on."""
    log = persona / "initiate_audit.jsonl"
    return [json.loads(line)["candidate_id"] for line in log.read_text().splitlines()] if log.exists() else []


def _leftovers(persona: Path) -> list[Path]:
    """The queue files in ``damaged_files/``."""
    return sorted(persona.glob("damaged_files/initiate_candidates.jsonl.*"))


def _aside(persona: Path, stamp: str = "2026-12-01T00-00-00Z") -> Path:
    """Move the queue into ``damaged_files/``, as a fault would."""
    return damaged_files.move_aside(_queue(persona), persona, stamp, flat=True)


@pytest.mark.parametrize("folder", ["damaged_files/2026-12-01T00-00-00Z", "damaged_files"])
def test_only_damaged_files_itself_unlistable_stops_the_review(tmp_path, monkeypatch, folder):
    _emit(tmp_path, "a")
    (tmp_path / "damaged_files" / "2026-12-01T00-00-00Z").mkdir(parents=True)
    real = os.listdir

    def listdir(path="."):
        if Path(path) == tmp_path / folder:
            raise PermissionError(13, "denied", str(path))
        return real(path)

    with monkeypatch.context() as broken:
        broken.setattr(os, "listdir", listdir)
        if folder == "damaged_files":
            with pytest.raises(PermissionError):
                _tick(tmp_path)
            assert _sent(tmp_path) == []
            (row,) = (tmp_path / "heartbeats.log.jsonl").read_text().splitlines()
            assert json.loads(row)["anomalies"][0]["file"] == "damaged_files"
        else:
            _tick(tmp_path)
            assert len(_sent(tmp_path)) == 1

    _tick(tmp_path)

    assert len(_sent(tmp_path)) == 1


@pytest.mark.parametrize("met_by", ["emit", "review"])
def test_an_unreadable_queue_is_moved_and_its_entries_keep_their_time_and_id_when_taken_in(tmp_path, locked, met_by):
    _emit(tmp_path, "old", now=OLD_TIME)
    (old,) = read_candidates(tmp_path)
    locked.add(_queue(tmp_path).stat().st_ino)
    if met_by == "review":
        _tick(tmp_path)
    _emit(tmp_path, "new")
    (new,) = read_candidates(tmp_path)

    _tick(tmp_path)

    assert _sent(tmp_path) == [new.candidate_id]
    sweep_stale_sidecars(tmp_path, now=datetime.now(UTC) + timedelta(days=13))
    assert len(_leftovers(tmp_path)) == 1

    locked.clear()
    emit.take_in_leftover_candidates(tmp_path)
    assert [(c.candidate_id, c.ts) for c in read_candidates(tmp_path)] == [(old.candidate_id, old.ts)]  # no age limit
    assert _leftovers(tmp_path) == []
    _tick(tmp_path)
    assert _sent(tmp_path) == [new.candidate_id, old.candidate_id]

    locked.add(_queue(tmp_path).stat().st_ino)
    _emit(tmp_path, "later")
    sweep_stale_sidecars(tmp_path, now=datetime.now(UTC) + timedelta(days=15))
    assert _leftovers(tmp_path) == []


@pytest.mark.parametrize("fault",["write-fails", "delete-fails", "stop-before-delete"])
def test_a_take_in_that_does_not_finish_sends_nothing_twice(tmp_path, monkeypatch, fault):
    _emit(tmp_path, "a")
    _emit(tmp_path, "b")
    _aside(tmp_path)
    real_append = emit.append_jsonl

    def failing_append(path, record, **kwargs):
        return None if record["source_id"] == "b" else real_append(path, record, **kwargs)  # a failed append is only logged

    def failing_delete(path):
        raise (SystemExit if fault == "stop-before-delete" else PermissionError)("held")

    with monkeypatch.context() as broken:
        if fault == "write-fails":
            broken.setattr(emit, "append_jsonl", failing_append)
        else:
            broken.setattr(emit, "delete_file", failing_delete)
        with contextlib.suppress(SystemExit):
            _tick(tmp_path)
        if fault != "stop-before-delete":
            _emit(tmp_path, "fresh")
            with contextlib.suppress(SystemExit):
                _tick(tmp_path)
            assert len(_sent(tmp_path)) == 1  # outreach outside the set-aside file goes on; nothing from it is sent
    if fault == "write-fails":
        _emit(tmp_path, "b")  # its source emits it again while the old file is still there
        with monkeypatch.context() as broken:
            broken.setattr(emit, "delete_file", failing_delete)
            _tick(tmp_path)
        assert len(_sent(tmp_path)) == 1

    _tick(tmp_path)
    _tick(tmp_path)

    expected = 2 if fault == "stop-before-delete" else 3
    assert len(_sent(tmp_path)) == expected
    assert read_candidates(tmp_path) == []
    assert _leftovers(tmp_path) == []


@pytest.mark.parametrize("later", ["the set-aside file cannot be read", "the queue cannot be renamed, then reads"])
def test_entries_already_queued_from_a_file_still_there_stay_unsent(tmp_path, locked, monkeypatch, later):
    _emit(tmp_path, "a")
    leftover = _aside(tmp_path)

    def refuse(*_args):
        raise PermissionError(13, "held")

    with monkeypatch.context() as broken:
        broken.setattr(emit, "delete_file", refuse)
        emit.take_in_leftover_candidates(tmp_path)  # queued, but its file stays
    with monkeypatch.context() as broken:
        broken.setattr(emit, "delete_file", refuse)
        if later == "the set-aside file cannot be read":
            locked.add(leftover.stat().st_ino)
        else:
            broken.setattr(emit, "move_queue_aside", lambda *_args: False)
        _tick(tmp_path)

    assert _sent(tmp_path) == []
    locked.clear()
    _tick(tmp_path)
    _tick(tmp_path)
    assert len(_sent(tmp_path)) == 1 and _leftovers(tmp_path) == []


def test_a_queue_that_cannot_be_renamed_refuses_the_write_and_the_next_one_tries_again(tmp_path, locked, monkeypatch):
    _emit(tmp_path, "old")
    locked.add(_queue(tmp_path).stat().st_ino)

    with monkeypatch.context() as held:

        def refuse(src, dst):
            raise PermissionError(13, "held", str(src))

        held.setattr(damaged_files, "replace_file", refuse)
        with pytest.raises(OSError, match="locked"):
            _emit(tmp_path, "new")
        with pytest.raises(OSError):
            _tick(tmp_path)

    assert _leftovers(tmp_path) == []
    _emit(tmp_path, "new")
    assert len(_leftovers(tmp_path)) == 1


def test_a_record_that_is_no_candidate_is_kept_aside_and_the_others_are_sent(tmp_path):
    _emit(tmp_path, "good")
    with _queue(tmp_path).open("a", encoding="utf-8") as fh:
        fh.write('not json\n{"candidate_id": "x", "ts": "2026-01-01", "kind": "message", "source": "dream", ')
        fh.write('"source_id": "bad", "semantic_context": 5}\n')
        fh.write('{"candidate_id": "y", "ts": "2026-01-01", "kind": "message", "source": "dream", "source_id": [1], ')
        fh.write('"semantic_context": {}}\n')
    _aside(tmp_path)

    _tick(tmp_path)

    assert len(_sent(tmp_path)) == 1
    assert _leftovers(tmp_path) == []
    (kept,) = (tmp_path / "damaged_files").rglob("initiate_candidates.damaged.jsonl")
    assert len(kept.read_text().splitlines()) == 3


@pytest.mark.parametrize("keeping", ["works", "fails"])
def test_taking_an_entry_out_keeps_a_damaged_line_aside_first(tmp_path, monkeypatch, keeping):
    _emit(tmp_path, "a")
    _emit(tmp_path, "b")
    with _queue(tmp_path).open("a", encoding="utf-8") as fh:
        fh.write("not json\n")
    before = _queue(tmp_path).read_bytes()
    taken, stays = read_candidates(tmp_path)
    if keeping == "fails":

        def refused(*_args, **_kwargs):
            raise PermissionError(13, "held")

        monkeypatch.setattr(emit, "keep_lines_aside", refused)

    out = emit.remove_candidate(tmp_path, taken.candidate_id)

    kept = list((tmp_path / "damaged_files").rglob("initiate_candidates.damaged.jsonl"))
    if keeping == "fails":
        assert not out and _queue(tmp_path).read_bytes() == before and kept == []
    else:
        assert out and [c.candidate_id for c in read_candidates(tmp_path)] == [stays.candidate_id]
        assert [json.loads(line)["raw"] for line in kept[0].read_text().splitlines()] == ["not json"]
