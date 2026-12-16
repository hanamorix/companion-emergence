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


def test_c8c_a_pass_that_pauses_completes_the_job_after_the_sweeps_have_run(tmp_path, steps, monkeypatch):
    """[#838 B7 S14M] The pass keeps its own position, so its pause is not the job's: forgetting and the steps before the pass
    are done, and a PAUSED job would run forgetting again as a full new pass at the next tick."""
    order, _slot = steps
    persona = _persona(tmp_path)
    monkeypatch.setattr(
        jsonl_nul_repair,
        "run_jsonl_nul_repair",
        lambda *a, **k: PassReport(scanned=1, kept_aside={}, failed=[], skipped=[], paused=True),
    )

    outcome = _maintenance_job(persona).run()

    assert outcome is JobOutcome.COMPLETED
    assert order == ["forgetting", "narrative", "expiry", "reconcile", "sweep"]


def test_c8c_a_chat_that_turns_active_pauses_the_real_pass_between_files_and_the_next_run_resumes(tmp_path, steps, monkeypatch):
    persona = _persona(tmp_path)
    a, b = persona / "a.jsonl", persona / "b.jsonl"
    a.write_bytes(GOOD + BAD)
    b.write_bytes(GOOD + BAD)
    chat_idle = {"idle": False}
    monkeypatch.setattr(supervisor.cli_throttle, "is_chat_idle", lambda *a, **k: chat_idle["idle"])  # the hook reads "chat is active"

    outcome = _maintenance_job(persona).run()

    assert outcome is JobOutcome.COMPLETED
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


def test_c8d_with_no_slot_for_the_pass_the_job_completes_and_the_pass_is_not_called(tmp_path, steps, monkeypatch):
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

    assert outcome is JobOutcome.COMPLETED and "pass" not in order and order[-1] == "sweep"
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


def test_c8h_a_paused_pass_does_not_run_forgetting_twice_and_the_next_run_resumes_it(tmp_path, steps, monkeypatch):
    """[#838 B7 S14M] The real job table, the real forgetting pass (the narrative step and the sweeps are stood in for: they touch
    no counter) and the real JSONL pass, driven by the central cadence. Forgetting fades the memory on its first run and deletes
    it on its second; a job PAUSED by its pass would run forgetting a second time at the very next pass of the central
    cadence, minutes after the first, and delete the memory."""
    persona = _persona(tmp_path)
    memory_id = _a_fading_memory(persona)
    a, b = persona / "a.jsonl", persona / "b.jsonl"
    a.write_bytes(GOOD + BAD)
    b.write_bytes(GOOD + BAD)
    monkeypatch.setattr(supervisor, "forgetting_run_pass", forgetting_run_pass)  # the real one, after the fixture stood in for it
    chat = {"busy": True}
    job = {j.name: j for j in _real_jobs(persona, between_items=lambda: chat["busy"])}["maintenance"]
    _seed(persona, "maintenance_cadence.json", NOW - timedelta(hours=1))

    first = _pass(persona, [job])  # forgetting, then the pass, which the hook stops after its first file

    assert [d.action for d in first] == ["run", JobOutcome.COMPLETED.value]
    assert _memory_state(persona, memory_id) == "fading"
    assert json.loads((persona / "forgetting_state.json").read_text()) == {memory_id: 1}  # one counted pass
    assert a.read_bytes() == GOOD and b.read_bytes() == GOOD + BAD
    assert job_progress.load_progress(persona, jsonl_nul_repair._PROGRESS_JOB) == {"after": "a.jsonl"}

    second = _pass(persona, [job])  # the same instant: the clock advanced, so the job is not due

    assert [d.action for d in second] == ["skip-not-due"]
    assert _memory_state(persona, memory_id) == "fading"  # forgetting was not run a second time

    chat["busy"] = False
    a.write_bytes(GOOD + BAD)  # damaged again: a second visit to it would show
    _seed(persona, "maintenance_cadence.json", NOW - timedelta(hours=1))
    third = _pass(persona, [job])  # the next maintenance run: forgetting runs once more, the pass resumes after a

    assert [d.action for d in third] == ["run", JobOutcome.COMPLETED.value]
    assert _memory_state(persona, memory_id) is None  # the second counted pass deleted it: the count is a real count
    assert b.read_bytes() == GOOD and a.read_bytes() == GOOD + BAD
    assert job_progress.load_progress(persona, jsonl_nul_repair._PROGRESS_JOB) == {}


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
