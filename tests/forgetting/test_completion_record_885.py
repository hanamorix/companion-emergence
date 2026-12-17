"""#838 B9 Q1 (issue 885): forgetting's clean finish leaves a completion record in its job_progress file in place of clearing it.

Real ``run_pass`` on synthetic personas (the shape of test_orchestrator.py). The job-level behaviour (skip, clear, stop and kill
cases) is in tests/unit/brain/bridge/test_maintenance_jsonl_pass_838.py.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from unittest.mock import MagicMock

import pytest

import brain.forgetting as forgetting
from brain.bridge import job_progress
from brain.felt_time.state import FeltTimeState
from brain.felt_time.state import persist as persist_felt_time
from brain.forgetting import FORGETTING_STATE_FILENAME, run_pass
from brain.memory.store import Memory, MemoryStore

RECORD = {"completed": True}


@pytest.fixture
def persona(tmp_path):
    """A persona with two old, emotionless memories: one pass fades both, a second deletes both."""
    persist_felt_time(FeltTimeState(lived_age_hours=100.0, last_tick_ts="2026-05-18T00:00:00+00:00"), tmp_path)
    store = MemoryStore(tmp_path / "memories.db")
    ids = []
    for body in ("boring old memory one", "boring old memory two"):
        m = Memory.create_new(content=body, memory_type="episodic", domain="chat", emotions={})
        object.__setattr__(m, "created_at", datetime.now(UTC) - timedelta(days=40))
        store.create(m)
        ids.append(m.id)
    store.close()
    return tmp_path, sorted(ids)


def _states(persona_dir, ids):
    store = MemoryStore(persona_dir / "memories.db")
    try:
        out = {}
        for i in ids:
            row = store._conn.execute("SELECT state FROM memories WHERE id = ?", (i,)).fetchone()
            out[i] = None if row is None else row["state"]
        return out
    finally:
        store.close()


def test_a_clean_finish_leaves_the_completion_record_in_place_of_the_cursor(persona):
    persona_dir, _ids = persona

    run_pass(persona_dir, event_bus=MagicMock())

    assert job_progress.load_progress(persona_dir, "forgetting") == RECORD
    assert (persona_dir / "cadence" / "forgetting_progress.json").exists()
    assert forgetting.completion_recorded(persona_dir)


def test_a_pause_leaves_the_cursor_not_the_record(persona):
    persona_dir, ids = persona
    out: dict[str, bool] = {}

    run_pass(persona_dir, event_bus=MagicMock(), should_pause=lambda: True, progress_out=out)

    assert out == {"paused": True}
    assert job_progress.load_progress(persona_dir, "forgetting") == {"last_id": ids[0]}
    assert not forgetting.completion_recorded(persona_dir)


def test_a_pass_started_over_the_record_reads_it_as_no_cursor_and_walks_every_memory(persona):
    persona_dir, ids = persona
    run_pass(persona_dir, event_bus=MagicMock())
    assert set(_states(persona_dir, ids).values()) == {"fading"}

    summary = run_pass(persona_dir, event_bus=MagicMock())  # the record is still there: the second counted pass deletes both

    assert summary["lost"] == 2
    assert set(_states(persona_dir, ids).values()) == {None}
    assert forgetting.completion_recorded(persona_dir)


@pytest.mark.parametrize(
    "content",
    [{"completed": True, "last_id": "m1"}, {"completed": 1}, {"completed": False}, {"last_id": "m1"}, {}, {"completed": True, "x": 1}],
    ids=["with-last-id", "truthy-int", "false", "cursor", "empty", "extra-key"],
)
@pytest.mark.no_base_failure(reason="the unchanged half: a cursor or an empty file was never a record; `completion_recorded` is new, so the base fails on the import")
def test_only_exactly_the_record_is_a_record(tmp_path, content):
    job_progress.save_progress(tmp_path, "forgetting", content)

    assert not forgetting.completion_recorded(tmp_path)


def test_a_corrupt_or_missing_progress_file_is_not_a_record(tmp_path):
    assert not forgetting.completion_recorded(tmp_path)
    path = tmp_path / "cadence" / "forgetting_progress.json"
    path.parent.mkdir(parents=True)
    path.write_text("{not json", encoding="utf-8")

    assert not forgetting.completion_recorded(tmp_path)


def test_clear_completion_record_removes_the_record_and_never_a_cursor(tmp_path):
    job_progress.save_progress(tmp_path, "forgetting", RECORD)
    forgetting.clear_completion_record(tmp_path)
    assert not (tmp_path / "cadence" / "forgetting_progress.json").exists()

    job_progress.save_progress(tmp_path, "forgetting", {"last_id": "m1"})
    forgetting.clear_completion_record(tmp_path)
    assert job_progress.load_progress(tmp_path, "forgetting") == {"last_id": "m1"}
    forgetting.clear_completion_record(tmp_path / "nowhere")  # no file, no error


def test_a_record_that_cannot_be_removed_is_warned_about(tmp_path, monkeypatch, caplog):
    job_progress.save_progress(tmp_path, "forgetting", RECORD)
    monkeypatch.setattr(job_progress, "clear_progress", lambda *a, **k: None)  # an unlink that failed

    forgetting.clear_completion_record(tmp_path)

    assert forgetting.completion_recorded(tmp_path)
    assert any("could not remove the completion record" in r.getMessage() for r in caplog.records)


def test_a_failed_record_write_leaves_the_cursor_and_the_next_pass_counts_nothing_twice(persona, monkeypatch):
    persona_dir, ids = persona
    real_save = job_progress.save_progress

    def drop_the_record(pd, job, progress):
        if progress != RECORD:
            real_save(pd, job, progress)

    monkeypatch.setattr(job_progress, "save_progress", drop_the_record)
    run_pass(persona_dir, event_bus=MagicMock())
    assert not forgetting.completion_recorded(persona_dir)
    assert job_progress.load_progress(persona_dir, "forgetting") == {"last_id": ids[-1]}  # the cursor at the last memory
    state_bytes = (persona_dir / FORGETTING_STATE_FILENAME).read_bytes()

    monkeypatch.setattr(job_progress, "save_progress", real_save)
    summary = run_pass(persona_dir, event_bus=MagicMock())

    assert summary["lost"] == 0 and summary["faded"] == 0  # nothing left to walk after the cursor
    assert (persona_dir / FORGETTING_STATE_FILENAME).read_bytes() == state_bytes
    assert set(_states(persona_dir, ids).values()) == {"fading"}
    assert forgetting.completion_recorded(persona_dir)


@pytest.mark.no_base_failure(reason="a guard that the new record is not written where nothing finished: the base wrote nothing there either")
def test_the_early_returns_write_no_record_and_leave_a_cursor_alone(persona, monkeypatch, tmp_path_factory):
    persona_dir, _ids = persona
    job_progress.save_progress(persona_dir, "forgetting", {"last_id": "m1"})

    def unavailable(*_a, **_k):
        raise forgetting.SoulExemptionsUnavailableError("could not read the soul files")

    monkeypatch.setattr(forgetting, "_load_soul_linked_ids", unavailable)
    run_pass(persona_dir, event_bus=MagicMock())
    assert job_progress.load_progress(persona_dir, "forgetting") == {"last_id": "m1"}

    no_db = tmp_path_factory.mktemp("nodb")
    persist_felt_time(FeltTimeState(lived_age_hours=100.0, last_tick_ts="2026-05-18T00:00:00+00:00"), no_db)
    monkeypatch.undo()
    run_pass(no_db, event_bus=MagicMock())
    assert not (no_db / "cadence" / "forgetting_progress.json").exists()
