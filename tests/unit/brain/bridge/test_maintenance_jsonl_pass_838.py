"""#838 step 14 (spec 4.4, A-25): the maintenance job runs the JSONL pass, last, in a slot of its own; the start-up call is gone.

The job table is the production one (``supervisor._build_gated_jobs``); the model-facing steps are stood in for, the pass is real
unless a test says it is a recorder. Synthetic personas only.
"""

from __future__ import annotations

import ast
import json
import threading
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from brain import forgetting
from brain.bridge import job_progress, supervisor
from brain.bridge.central_cadence import JobOutcome
from brain.bridge.events import EventBus
from brain.bridge.provider import FakeProvider
from brain.felt_time.state import FeltTimeState
from brain.felt_time.state import persist as persist_felt_time
from brain.forgetting import run_pass as forgetting_run_pass
from brain.health import jsonl_nul_repair
from brain.health.jsonl_nul_repair import PassReport
from brain.memory.store import Memory, MemoryStore
from tests.source_tree import brain_sources
from tests.unit.brain.bridge.test_central_cadence import NOW, _pass, _persona, _real_jobs, _seed

GOOD = b'{"id": "a"}\n'
BAD = b'{"id": "torn"\n'


def _maintenance_job(persona_dir: Path):
    return {j.name: j for j in _real_jobs(persona_dir)}["maintenance"]


@pytest.fixture
def steps(monkeypatch):
    """Stand in for every step of the maintenance job but the pass; record the order they run in."""
    order: list[str] = []
    slot = {"held": False, "opened": 0}

    @contextmanager
    def tracking_slot(*, now=None):  # noqa: ARG001
        slot["opened"] += 1
        slot["held"] = True
        try:
            yield True
        finally:
            slot["held"] = False

    monkeypatch.setattr(supervisor.cli_throttle, "background_slot", tracking_slot)
    monkeypatch.setattr(supervisor, "forgetting_run_pass", lambda *a, **k: order.append("forgetting"))
    monkeypatch.setattr(supervisor, "_run_narrative_memory_pass", lambda *a, **k: order.append("narrative"))
    monkeypatch.setattr("brain.files.pending.sweep_expired", lambda *a, **k: order.append("expiry"))
    monkeypatch.setattr(supervisor, "_run_pending_reconcile_tick", lambda *a, **k: order.append("reconcile"))
    monkeypatch.setattr("brain.health.sidecar_sweep.sweep_stale_sidecars", lambda *a, **k: order.append("sweep"))
    return order, slot


def test_c8a_the_maintenance_job_repairs_a_damaged_file_with_the_real_pass(tmp_path, steps):
    persona = _persona(tmp_path)
    x = persona / "x.jsonl"
    x.write_bytes(GOOD + BAD + GOOD)

    outcome = _maintenance_job(persona).run()

    assert outcome is JobOutcome.COMPLETED
    assert x.read_bytes() == GOOD + GOOD
    assert list((persona / "damaged_files").rglob("x.damaged.jsonl"))


def test_c8b_the_pass_runs_last_inside_a_slot_with_the_apps_pause_hook(tmp_path, steps, monkeypatch):
    order, slot = steps
    persona = _persona(tmp_path)
    seen: dict = {}

    def recorder(persona_dir, *, should_pause=None):
        order.append("pass")
        seen["slot"] = slot["held"]
        seen["hook"] = should_pause
        seen["opened"] = slot["opened"]
        return PassReport(scanned=0, kept_aside={}, failed=[], skipped=[], paused=False)

    monkeypatch.setattr(jsonl_nul_repair, "run_jsonl_nul_repair", recorder)

    outcome = _maintenance_job(persona).run()

    assert outcome is JobOutcome.COMPLETED
    assert order == ["forgetting", "narrative", "expiry", "reconcile", "sweep", "pass"]
    assert seen["slot"] is True and seen["opened"] == 2  # its own slot, after the model steps' slot was released
    assert callable(seen["hook"])


def test_c8c_a_pass_that_pauses_pauses_the_job_after_the_sweeps_have_run(tmp_path, steps, monkeypatch):
    """[#838 B9 Q2] The job is PAUSED when the pass pauses (its clock does not advance); forgetting is not repeated by the
    next run because of its completion record, and the pass keeps its saved position."""
    order, _slot = steps
    persona = _persona(tmp_path)
    monkeypatch.setattr(
        jsonl_nul_repair,
        "run_jsonl_nul_repair",
        lambda *a, **k: PassReport(scanned=1, kept_aside={}, failed=[], skipped=[], paused=True),
    )
    job_progress.save_progress(persona, jsonl_nul_repair._PROGRESS_JOB, {"after": "a.jsonl"})

    outcome = _maintenance_job(persona).run()

    assert outcome is JobOutcome.PAUSED
    assert order == ["forgetting", "narrative", "expiry", "reconcile", "sweep"]
    assert job_progress.load_progress(persona, jsonl_nul_repair._PROGRESS_JOB) == {"after": "a.jsonl"}


def test_c8c_a_chat_that_turns_active_pauses_the_real_pass_between_files_and_the_next_run_resumes(tmp_path, steps, monkeypatch):
    persona = _persona(tmp_path)
    a, b = persona / "a.jsonl", persona / "b.jsonl"
    a.write_bytes(GOOD + BAD)
    b.write_bytes(GOOD + BAD)
    chat_idle = {"idle": False}
    monkeypatch.setattr(supervisor.cli_throttle, "is_chat_idle", lambda *a, **k: chat_idle["idle"])  # the hook reads "chat is active"

    outcome = _maintenance_job(persona).run()

    assert outcome is JobOutcome.PAUSED
    assert a.read_bytes() == GOOD  # the first file is always done
    assert b.read_bytes() == GOOD + BAD  # the second is left for the next run
    assert job_progress.load_progress(persona, jsonl_nul_repair._PROGRESS_JOB) == {"after": "a.jsonl"}

    chat_idle["idle"] = True
    a.write_bytes(GOOD + BAD)  # damaged again: a second visit to it would show
    outcome = _maintenance_job(persona).run()

    assert outcome is JobOutcome.COMPLETED
    assert b.read_bytes() == GOOD and a.read_bytes() == GOOD + BAD  # resumed after a
    assert job_progress.load_progress(persona, jsonl_nul_repair._PROGRESS_JOB) == {}


@pytest.mark.no_base_failure(reason="the unchanged half: the stop-requested and forgetting-paused returns stay PAUSED, as on the base")
def test_c8c_a_forgetting_that_paused_keeps_the_job_paused_and_nothing_after_it_runs(tmp_path, steps, monkeypatch):
    order, _slot = steps

    def forgetting_that_pauses(*_a, progress_out=None, **_k):
        order.append("forgetting")
        progress_out["paused"] = True  # its own cursor is saved by the real pass; the job must not complete

    persona = _persona(tmp_path)
    monkeypatch.setattr(supervisor, "forgetting_run_pass", forgetting_that_pauses)
    monkeypatch.setattr(jsonl_nul_repair, "run_jsonl_nul_repair", lambda *a, **k: order.append("pass"))

    outcome = _maintenance_job(persona).run()

    assert outcome is JobOutcome.PAUSED and order == ["forgetting"]


def test_c8d_with_no_slot_for_the_pass_the_job_is_paused_and_the_pass_is_not_called(tmp_path, steps, monkeypatch):
    order, _slot = steps
    persona = _persona(tmp_path)
    job_progress.save_progress(persona, jsonl_nul_repair._PROGRESS_JOB, {"after": "a.jsonl"})
    grants = iter([True, False])

    @contextmanager
    def one_then_none(*, now=None):  # noqa: ARG001
        yield next(grants)

    monkeypatch.setattr(supervisor.cli_throttle, "background_slot", one_then_none)
    monkeypatch.setattr(jsonl_nul_repair, "run_jsonl_nul_repair", lambda *a, **k: order.append("pass"))

    outcome = _maintenance_job(persona).run()

    assert outcome is JobOutcome.PAUSED and "pass" not in order and order[-1] == "sweep"
    assert order.count("forgetting") == 1
    assert job_progress.load_progress(persona, jsonl_nul_repair._PROGRESS_JOB) == {"after": "a.jsonl"}  # the position is as it was


def _a_fading_memory(persona: Path) -> str:
    """One old memory with no emotion, recall or soul link: pass 1 of forgetting fades it, pass 2 deletes it
    (the shape of tests/forgetting/test_orchestrator.py)."""
    persist_felt_time(FeltTimeState(lived_age_hours=100.0, last_tick_ts="2026-05-18T00:00:00+00:00"), persona)
    store = MemoryStore(persona / "memories.db")
    m = Memory.create_new(content="boring old memory body", memory_type="episodic", domain="chat", emotions={})
    object.__setattr__(m, "created_at", datetime.now(UTC) - timedelta(days=40))
    store.create(m)
    store.close()
    return m.id


def _memory_state(persona: Path, memory_id: str) -> str | None:
    store = MemoryStore(persona / "memories.db")
    try:
        row = store._conn.execute("SELECT state FROM memories WHERE id = ?", (memory_id,)).fetchone()
    finally:
        store.close()
    return None if row is None else row["state"]


def _cycle_run(persona: Path, job) -> str:
    """One central pass over an overdue maintenance job; the outcome the job returned (its decision after "run")."""
    _seed(persona, "maintenance_cadence.json", NOW - timedelta(hours=1))
    decisions = _pass(persona, [job])
    assert decisions[0].action == "run"
    return decisions[1].action


def test_c8h_a_paused_pass_does_not_run_forgetting_twice_and_the_cycle_ends_when_the_walk_does(tmp_path, steps, monkeypatch):
    """[#838 B9 Q1, Q2] The real job table, the real forgetting pass (the narrative step and the sweeps are stood in for: they touch
    no counter) and the real JSONL pass, driven by the central cadence. Forgetting fades the memory on its first run and deletes
    it on its second. The pass pauses on two consecutive runs: the job is PAUSED each time (its clock does not advance, so each run
    is due at once), forgetting is not repeated (its completion record), and only when the walk ends does the job COMPLETE and clear
    the record; the next cycle's run counts the second pass and deletes the memory."""
    persona = _persona(tmp_path)
    memory_id = _a_fading_memory(persona)
    files = [persona / "a.jsonl", persona / "b.jsonl", persona / "c.jsonl"]
    for f in files:
        f.write_bytes(GOOD + BAD)
    monkeypatch.setattr(supervisor, "forgetting_run_pass", forgetting_run_pass)  # the real one, after the fixture stood in for it
    chat = {"busy": True}
    job = {j.name: j for j in _real_jobs(persona, between_items=lambda: chat["busy"])}["maintenance"]
    paused = 0
    outcome = None
    for _ in range(8):
        outcome = _cycle_run(persona, job)
        if outcome == JobOutcome.COMPLETED.value:
            break
        assert outcome == JobOutcome.PAUSED.value
        paused += 1
        assert forgetting.completion_recorded(persona)  # kept at every PAUSED return
        assert _memory_state(persona, memory_id) == "fading"  # forgetting was not run a second time
        assert json.loads((persona / "forgetting_state.json").read_text()) == {memory_id: 1}  # one counted pass
        if paused == 2:
            chat["busy"] = False  # the third run finds chat idle and the walk ends
    assert paused >= 2 and outcome == JobOutcome.COMPLETED.value
    assert all(f.read_bytes() == GOOD for f in files)
    assert not forgetting.completion_recorded(persona)  # cleared when the job returned COMPLETED
    assert job_progress.load_progress(persona, jsonl_nul_repair._PROGRESS_JOB) == {}
    assert _memory_state(persona, memory_id) == "fading"

    assert _cycle_run(persona, job) == JobOutcome.COMPLETED.value  # the next cycle: forgetting runs once more
    assert _memory_state(persona, memory_id) is None  # the second counted pass deleted it: the count is a real count


def test_b9q1_a_stop_after_forgetting_finished_does_not_repeat_forgetting_at_the_next_run(tmp_path, steps, monkeypatch):
    """[#838 B9 Q1, issue 885] The stop case. The stop line returns PAUSED after forgetting finished; the next run skips forgetting
    (the record), runs everything after it and completes; the run after that, a cycle later, deletes the memory."""
    order, _slot = steps
    persona = _persona(tmp_path)
    memory_id = _a_fading_memory(persona)
    monkeypatch.setattr(supervisor, "forgetting_run_pass", forgetting_run_pass)
    stop = {"now": True}
    job = {j.name: j for j in _real_jobs(persona, should_stop=lambda: stop["now"])}["maintenance"]

    assert _cycle_run(persona, job) == JobOutcome.PAUSED.value  # forgetting ran, the stop line came after it
    assert order == []  # narrative and the sweeps did not start
    assert forgetting.completion_recorded(persona)
    assert _memory_state(persona, memory_id) == "fading"

    stop["now"] = False
    state_bytes = (persona / "forgetting_state.json").read_bytes()
    assert _cycle_run(persona, job) == JobOutcome.COMPLETED.value  # forgetting skipped; narrative, sweeps, pass ran
    assert order == ["narrative", "expiry", "reconcile", "sweep"]
    assert (persona / "forgetting_state.json").read_bytes() == state_bytes
    assert _memory_state(persona, memory_id) == "fading"
    assert not forgetting.completion_recorded(persona)

    assert _cycle_run(persona, job) == JobOutcome.COMPLETED.value  # the next cycle counts the second pass
    assert _memory_state(persona, memory_id) is None


class _Killed(BaseException):
    """A process kill: not an Exception, so nothing in the job catches it and the job never returns."""


def test_b9q1_a_kill_after_forgetting_finished_does_not_repeat_forgetting_at_the_next_run(tmp_path, steps, monkeypatch):
    """[#838 B9 Q1, issue 885] The kill case: the process dies after forgetting wrote its record and before the job returned, so
    the cadence is not written (the job stays overdue). The next run skips forgetting."""
    persona = _persona(tmp_path)
    memory_id = _a_fading_memory(persona)
    monkeypatch.setattr(supervisor, "forgetting_run_pass", forgetting_run_pass)

    def killed(*_a, **_k):
        raise _Killed

    monkeypatch.setattr(supervisor, "_run_narrative_memory_pass", killed)
    job = {j.name: j for j in _real_jobs(persona)}["maintenance"]

    with pytest.raises(_Killed):
        _cycle_run(persona, job)
    assert forgetting.completion_recorded(persona)
    assert _memory_state(persona, memory_id) == "fading"

    monkeypatch.setattr(supervisor, "_run_narrative_memory_pass", lambda *a, **k: None)
    assert _cycle_run(persona, job) == JobOutcome.COMPLETED.value  # skipped forgetting, completed, record cleared
    assert _memory_state(persona, memory_id) == "fading"
    assert not forgetting.completion_recorded(persona)
    assert _cycle_run(persona, job) == JobOutcome.COMPLETED.value
    assert _memory_state(persona, memory_id) is None


@pytest.mark.parametrize("how", ["skipped", "forgetting_paused"])
def test_b9q1_the_record_is_left_alone_unless_the_job_completes(tmp_path, steps, monkeypatch, how):
    persona = _persona(tmp_path)
    job_progress.save_progress(persona, "forgetting", {"completed": True})
    if how == "skipped":

        @contextmanager
        def no_slot(*, now=None):  # noqa: ARG001
            yield False

        monkeypatch.setattr(supervisor.cli_throttle, "background_slot", no_slot)
        expected = JobOutcome.SKIPPED
    else:
        monkeypatch.setattr(supervisor, "forgetting_completion_recorded", lambda _p: False)
        monkeypatch.setattr(
            supervisor, "forgetting_run_pass", lambda *_a, progress_out=None, **_k: progress_out.update(paused=True)
        )
        expected = JobOutcome.PAUSED

    assert _maintenance_job(persona).run() is expected
    assert forgetting.completion_recorded(persona)


def test_b9q1_a_job_that_completes_clears_the_record_and_keeps_a_cursor(tmp_path, steps):
    persona = _persona(tmp_path)
    assert _maintenance_job(persona).run() is JobOutcome.COMPLETED  # no record: nothing to clear, no error
    job_progress.save_progress(persona, "forgetting", {"completed": True})
    assert _maintenance_job(persona).run() is JobOutcome.COMPLETED
    assert job_progress.load_progress(persona, "forgetting") == {}
    job_progress.save_progress(persona, "forgetting", {"last_id": "m1"})  # a cursor a pass left (nothing finished)
    assert _maintenance_job(persona).run() is JobOutcome.COMPLETED
    assert job_progress.load_progress(persona, "forgetting") == {"last_id": "m1"}


def test_b9q1_a_skipped_forgetting_publishes_nothing_and_leaves_its_state_alone(tmp_path, steps, monkeypatch):
    order, _slot = steps
    persona = _persona(tmp_path)
    (persona / "forgetting_state.json").write_text('{"m1": 1}')
    job_progress.save_progress(persona, "forgetting", {"completed": True})
    events: list = []

    class Recorder:
        publish = staticmethod(events.append)

    bus = Recorder()
    monkeypatch.setattr(supervisor, "forgetting_run_pass", forgetting_run_pass)
    job = {j.name: j for j in _real_jobs(persona, event_bus=bus)}["maintenance"]

    assert job.run() is JobOutcome.COMPLETED

    assert order == ["narrative", "expiry", "reconcile", "sweep"]
    assert (persona / "forgetting_state.json").read_text() == '{"m1": 1}'
    assert not any(e.get("type") == "forgetting_pass" for e in events)


def test_c8d_a_pass_that_raises_is_logged_and_the_job_still_completes(tmp_path, steps, monkeypatch, caplog):
    order, _slot = steps
    persona = _persona(tmp_path)

    def boom(*a, **k):
        raise RuntimeError("the pass blew up")

    monkeypatch.setattr(jsonl_nul_repair, "run_jsonl_nul_repair", boom)

    outcome = _maintenance_job(persona).run()

    assert outcome is JobOutcome.COMPLETED and order[-1] == "sweep"
    assert any("JSONL pass raised" in r.getMessage() for r in caplog.records)


def test_c8e_run_folded_no_longer_repairs_at_start_up(tmp_path):
    """The start-up call is gone (4.4): a NUL line in a persona's log is still there after run_folded's start-up, with the
    maintenance job off (``soul_review_interval_s=None``, the developer switch) and with it on but not yet due."""
    persona = tmp_path / "test-persona"
    persona.mkdir()
    (persona / "active_conversations").mkdir()
    (persona / "persona_config.json").write_text('{"provider": "fake", "searcher": "noop"}')
    log = persona / "heartbeats.log.jsonl"
    original = b'{"a":1}\n' + b"\0" * 20 + b'{"b":2}\n'
    log.write_bytes(original)
    stop = threading.Event()
    stop.set()

    supervisor.run_folded(
        stop,
        persona_dir=persona,
        provider=FakeProvider(),
        event_bus=EventBus(),
        tick_interval_s=0.1,
        heartbeat_interval_s=None,
        soul_review_interval_s=None,
    )

    assert log.read_bytes() == original
    assert not (persona / "damaged_files").exists()
    assert not (persona / "jsonl_nul_repair_state.json").exists()


def test_c8f_the_start_up_calls_nothing_of_the_jsonl_pass():
    from tests.unit.brain.bridge.test_central_cadence import _called_names, _run_folded_prelude

    prelude = _run_folded_prelude(Path(supervisor.__file__).read_text(encoding="utf-8"))

    called = _called_names(prelude)
    assert not {n for n in called if "jsonl_nul_repair" in n or "jsonl_pass" in n or n == "run_jsonl_nul_repair"}, called
    assert not any(
        isinstance(n, ast.Attribute) and n.attr == "run_jsonl_nul_repair" for stmt in prelude for n in ast.walk(stmt)
    )


@pytest.mark.no_base_failure(reason="a guard that nothing else runs the pass: it holds on the base too, where the supervisor's start-up was the only caller")
def test_c8g_only_the_supervisor_runs_the_pass_so_health_the_cli_and_the_heartbeat_never_do():
    users = sorted(
        rel
        for rel, source in brain_sources().items()
        if "run_jsonl_nul_repair" in source and rel not in ("brain/health/jsonl_nul_repair.py", "brain/bridge/supervisor.py")
    )
    assert users == []
