"""Integration test: supervisor wires FeltTime.tick() into the heartbeat cadence.

Verifies that after two heartbeat cadence cycles, FeltTime.tick was called
at least twice — i.e. the felt-time integration is present and fault-isolated.

Entry point under test: brain.bridge.supervisor.run_folded.
"""

from __future__ import annotations

import threading
from pathlib import Path
from unittest.mock import MagicMock

import pytest


def test_heartbeat_and_felt_time_passes_real_counts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """_heartbeat_and_felt_time must pass real chat_n and reflex_n to _run_felt_time_tick."""
    import brain.bridge.supervisor as sup_mod
    from brain.engines.heartbeat import HeartbeatResult
    from brain.ingest.buffer import ingest_turn

    persona_dir = tmp_path / "persona"
    persona_dir.mkdir()
    (persona_dir / "persona_config.json").write_text('{"provider": "fake", "searcher": "fake"}')

    # Seed two recent turns in an active session buffer
    import time as _time
    from datetime import UTC, datetime, timedelta

    now = datetime.now(UTC)
    session_id = "sess_testabcd"
    for i in range(2):
        ingest_turn(
            persona_dir,
            {
                "session_id": session_id,
                "speaker": "user",
                "text": f"turn {i}",
                "ts": (now - timedelta(seconds=i + 1)).isoformat(),
            },
        )

    # Heartbeat result carries two reflex firings
    fake_result = HeartbeatResult(
        trigger="background",
        elapsed_seconds=0.1,
        edges_pruned=0,
        dream_id=None,
        dream_gated_reason=None,
        research_deferred=False,
        heartbeat_memory_id=None,
        initialized=True,
        reflex_fired=("arc_x", "arc_y"),
    )
    monkeypatch.setattr(
        sup_mod, "_run_heartbeat_tick", lambda *a, **k: fake_result
    )

    # Capture what _run_felt_time_tick receives
    felt_time_calls: list[dict] = []
    real_felt_time_tick = sup_mod._run_felt_time_tick

    def _spy_felt_time_tick(persona_dir, *, wall_clock_s_since_last, heartbeats_since_last,
                            chat_turns_since_last, reflex_firings_since_last, heartbeat_interval_s):
        felt_time_calls.append({
            "chat_turns": chat_turns_since_last,
            "reflex_firings": reflex_firings_since_last,
            "heartbeat_interval_s": heartbeat_interval_s,
        })
        return real_felt_time_tick(
            persona_dir,
            wall_clock_s_since_last=wall_clock_s_since_last,
            heartbeats_since_last=heartbeats_since_last,
            chat_turns_since_last=chat_turns_since_last,
            reflex_firings_since_last=reflex_firings_since_last,
            heartbeat_interval_s=heartbeat_interval_s,
        )

    monkeypatch.setattr(sup_mod, "_run_felt_time_tick", _spy_felt_time_tick)

    provider = MagicMock()
    event_bus = MagicMock()
    last_heartbeat_at = _time.monotonic() - 60.0  # 60s ago

    sup_mod._heartbeat_and_felt_time(persona_dir, provider, event_bus, last_heartbeat_at, 450.0)

    assert len(felt_time_calls) == 1, "Expected exactly one _run_felt_time_tick call"
    call = felt_time_calls[0]
    assert call["heartbeat_interval_s"] == 450.0, "the loop's own heartbeat interval must reach the felt-time tick"
    assert call["chat_turns"] == 2, (
        f"Expected 2 chat turns (the seeded buffer), got {call['chat_turns']}"
    )
    assert call["reflex_firings"] == 2, (
        f"Expected 2 reflex firings (from fake HeartbeatResult), got {call['reflex_firings']}"
    )


def test_heartbeat_tick_returns_result_with_reflex_fired(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """_run_heartbeat_tick must return the HeartbeatResult from engine.run_tick."""
    from brain.bridge.supervisor import _run_heartbeat_tick
    from brain.engines.heartbeat import HeartbeatEngine, HeartbeatResult

    persona_dir = tmp_path / "persona"
    persona_dir.mkdir()
    (persona_dir / "persona_config.json").write_text('{"provider": "fake", "searcher": "fake"}')

    fake_result = HeartbeatResult(
        trigger="background",
        elapsed_seconds=0.1,
        edges_pruned=0,
        dream_id=None,
        dream_gated_reason=None,
        research_deferred=False,
        heartbeat_memory_id=None,
        initialized=True,
        reflex_fired=("arc_a", "arc_b"),
    )

    monkeypatch.setattr(
        HeartbeatEngine,
        "run_tick",
        lambda self, **kwargs: fake_result,
    )

    provider = MagicMock()
    event_bus = MagicMock()

    result = _run_heartbeat_tick(persona_dir, provider, event_bus)

    assert result is not None, "_run_heartbeat_tick must return the HeartbeatResult"
    assert len(result.reflex_fired) == 2, (
        f"Expected 2 reflex_fired entries, got {len(result.reflex_fired)}"
    )


def test_supervisor_invokes_felt_time_tick_on_heartbeat_cadence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """run_folded fires FeltTime.tick at least twice across two heartbeat cycles."""
    from brain.bridge.supervisor import run_folded

    persona_dir = tmp_path / "persona"
    persona_dir.mkdir()
    (persona_dir / "persona_config.json").write_text('{"provider": "fake", "searcher": "fake"}')

    # Count tick() calls via a fake FeltTime.
    tick_calls: list[tuple] = []

    class _FakeFeltTime:
        def __init__(self, *, persona_dir: Path) -> None:
            tick_calls.append(("init", persona_dir))

        def interval_start(self, now, wall_clock_s: float):
            return now

        def tick(self, ctx: object) -> None:
            tick_calls.append(("tick", ctx))

        def get_state(self) -> None:
            return None

    monkeypatch.setattr("brain.bridge.supervisor.FeltTime", _FakeFeltTime)

    stop_event = threading.Event()
    provider = MagicMock()
    event_bus = MagicMock()

    # After two tick() calls stop the loop.
    def _stop_after_two_ticks(*_args: object, **_kwargs: object) -> None:
        tick_count = sum(1 for c in tick_calls if c[0] == "tick")
        if tick_count >= 2:
            stop_event.set()

    monkeypatch.setattr(
        "brain.bridge.supervisor._run_heartbeat_tick",
        lambda *a, **k: _stop_after_two_ticks(),
    )

    run_folded(
        stop_event,
        persona_dir=persona_dir,
        provider=provider,
        event_bus=event_bus,
        tick_interval_s=0.05,
        heartbeat_interval_s=0.05,
        soul_review_interval_s=None,
        finalize_interval_s=None,
        log_rotation_interval_s=None,
        initiate_review_interval_s=None,
        voice_reflection_interval_s=None,
    )

    tick_count = sum(1 for c in tick_calls if c[0] == "tick")
    assert tick_count >= 2, f"Expected ≥2 felt-time tick() calls, got {tick_count}"


def test_supervisor_felt_time_tick_fault_isolated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A FeltTime.tick() raise must not crash the supervisor loop.

    The heartbeat tick still increments last_heartbeat_at and the loop
    continues running — fault-isolation is non-negotiable per spec.
    """
    from brain.bridge.supervisor import run_folded

    persona_dir = tmp_path / "persona"
    persona_dir.mkdir()
    (persona_dir / "persona_config.json").write_text('{"provider": "fake", "searcher": "fake"}')

    heartbeat_calls: list[int] = []

    # FeltTime that always raises on tick().
    class _ExplodingFeltTime:
        def __init__(self, *, persona_dir: Path) -> None:
            pass

        def interval_start(self, now, wall_clock_s: float):
            return now

        def tick(self, ctx: object) -> None:
            raise RuntimeError("felt-time tick exploded")

        def get_state(self) -> None:
            return None

    monkeypatch.setattr("brain.bridge.supervisor.FeltTime", _ExplodingFeltTime)

    stop_event = threading.Event()
    provider = MagicMock()
    event_bus = MagicMock()

    # Stop after two heartbeat ticks (loop survived the exploding tick).
    def _counting_heartbeat(*_args: object, **_kwargs: object) -> None:
        heartbeat_calls.append(1)
        if len(heartbeat_calls) >= 2:
            stop_event.set()

    monkeypatch.setattr(
        "brain.bridge.supervisor._run_heartbeat_tick",
        _counting_heartbeat,
    )

    # Should not raise — fault isolation prevents propagation.
    run_folded(
        stop_event,
        persona_dir=persona_dir,
        provider=provider,
        event_bus=event_bus,
        tick_interval_s=0.05,
        heartbeat_interval_s=0.05,
        soul_review_interval_s=None,
        finalize_interval_s=None,
        log_rotation_interval_s=None,
        initiate_review_interval_s=None,
        voice_reflection_interval_s=None,
    )

    assert len(heartbeat_calls) >= 2, (
        f"Loop should have run ≥2 heartbeat ticks despite exploding felt-time; "
        f"got {len(heartbeat_calls)}"
    )


def _open_arc(arc_id: str, *, lived_age_at_open: float, emotion: float):
    from brain.narrative_memory.arc import Arc

    return Arc(
        id=arc_id,
        state="open",
        seed_anchor_type="dream",
        seed_anchor_ref="dreams.log.jsonl:1",
        seed_memory_ids=("m1",),
        title="an open thread",
        opened_at_iso="2026-05-20T10:00:00+00:00",
        lived_age_at_open=lived_age_at_open,
        last_extended_at_iso="2026-05-20T10:00:00+00:00",
        closed_at_iso=None,
        lived_age_at_close=None,
        members=(),
        max_member_emotion_normalised=emotion,
    )


def test_derive_intensity_drivers_sets_narrative_weight(tmp_path: Path) -> None:
    from brain.bridge.supervisor import _derive_intensity_drivers
    from brain.felt_time.state import FeltTimeState, persist
    from brain.narrative_memory.state import ArcsState, save_state

    # lived age 200h; arc opened at 0h => 200 open lived-hours (> horizon),
    # emotion 0.8 => narrative_weight 0.8.
    persist(FeltTimeState(lived_age_hours=200.0), tmp_path)
    save_state(tmp_path, ArcsState(open={"a1": _open_arc("a1", lived_age_at_open=0.0, emotion=0.8)}))

    drivers = _derive_intensity_drivers(tmp_path, chat_turns_in_tick=0, wall_clock_s_in_tick=3600.0)
    assert drivers.narrative_weight == pytest.approx(0.8, abs=1e-9)


def test_derive_intensity_drivers_no_open_arcs_zero_weight(tmp_path: Path) -> None:
    from brain.bridge.supervisor import _derive_intensity_drivers
    from brain.felt_time.state import FeltTimeState, persist
    from brain.narrative_memory.state import ArcsState, save_state

    persist(FeltTimeState(lived_age_hours=200.0), tmp_path)
    save_state(tmp_path, ArcsState(open={}))

    drivers = _derive_intensity_drivers(tmp_path, chat_turns_in_tick=0, wall_clock_s_in_tick=3600.0)
    assert drivers.narrative_weight == 0.0


def test_run_felt_time_tick_appends_chat_log(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """_run_felt_time_tick must write a chat_turns.log.jsonl row after each tick."""
    from brain.bridge.supervisor import _run_felt_time_tick
    from brain.felt_time.chat_log import CHAT_TURNS_LOG_FILENAME

    monkeypatch.setattr("brain.bridge.supervisor.FeltTime", MagicMock())
    monkeypatch.setattr("brain.body.energy_inputs.gather_energy_inputs", MagicMock())

    _run_felt_time_tick(
        tmp_path,
        wall_clock_s_since_last=900.0,
        heartbeats_since_last=1,
        chat_turns_since_last=4,
        reflex_firings_since_last=0,
        heartbeat_interval_s=900.0,
    )

    log_path = tmp_path / CHAT_TURNS_LOG_FILENAME
    assert log_path.exists(), "chat_turns.log.jsonl should be written after tick"
    import json as _json
    row = _json.loads(log_path.read_text().strip())
    assert row["turns"] == 4


def test_run_felt_time_tick_steps_body_energy_from_the_interval_and_saves_it(
    tmp_path: Path, emotion_engine_stub
) -> None:
    """The through-path (#650 spec 1.2, 2.4): a message in the interval and a saved feeling reach the persisted level."""
    import json as _json
    from datetime import UTC, datetime, timedelta

    from brain.bridge.supervisor import _run_felt_time_tick
    from brain.emotion.engine import Reading
    from brain.ingest.buffer import ingest_turn

    emotion_engine_stub.readings = {"joy": Reading(short=3.0, long=3.0, difference=0.0, shift=0)}
    ingest_turn(
        tmp_path,
        {
            "session_id": "sess_a",
            "speaker": "assistant",
            "text": "a few words in a reply",
            "ts": (datetime.now(UTC) - timedelta(seconds=100)).isoformat(),
        },
    )
    _run_felt_time_tick(
        tmp_path,
        wall_clock_s_since_last=900.0,
        heartbeats_since_last=1,
        chat_turns_since_last=1,
        reflex_firings_since_last=0,
        heartbeat_interval_s=900.0,
    )
    saved = _json.loads((tmp_path / "felt_time_state.json").read_text())
    # Her only message: length factor 1, speaker weight 1, lh = dh = 0 (no saved feelings): the base cost at 6.5.
    from brain.body.energy import curve

    assert saved["energy_level"] == pytest.approx(6.5 - 0.075 * curve(6.5), abs=1e-9)
    assert saved["energy_level"] == pytest.approx(6.5 - 0.07204, abs=5e-6)  # spec A8: hers at 6.5
    assert saved["energy_feelings"] == {"joy": 3.0}
    assert saved["energy_long_weight"] == 1.0


def test_run_felt_time_tick_a_feeling_that_rose_since_the_saved_values_turns_her_message_into_a_rise(
    tmp_path: Path, emotion_engine_stub
) -> None:
    """The through-path of the message modifier (#650 spec 2.3, 1.10): pass 1 saves joy 3.0, pass 2 sees joy 6.0 and a message."""
    import json as _json
    from datetime import UTC, datetime

    from brain.body.energy import curve
    from brain.bridge.supervisor import _run_felt_time_tick
    from brain.emotion.engine import Reading
    from brain.ingest.buffer import ingest_turn

    def run_pass() -> dict:
        _run_felt_time_tick(
            tmp_path,
            wall_clock_s_since_last=900.0,
            heartbeats_since_last=1,
            chat_turns_since_last=1,
            reflex_firings_since_last=0,
            heartbeat_interval_s=900.0,
        )
        return _json.loads((tmp_path / "felt_time_state.json").read_text())

    emotion_engine_stub.readings = {"joy": Reading(short=3.0, long=3.0, difference=0.0, shift=0)}
    first = run_pass()
    assert first["energy_level"] == 6.5 and first["energy_feelings"] == {"joy": 3.0}
    ingest_turn(
        tmp_path,
        {"session_id": "sess_a", "speaker": "assistant", "text": "a few words in a reply", "ts": datetime.now(UTC).isoformat()},
    )
    emotion_engine_stub.readings = {"joy": Reading(short=6.0, long=3.0, difference=0.0, shift=0)}
    second = run_pass()
    # lh = (6 - 3) / 10 = 0.3: M = -2, her message gives +0.15 x m(6.5) (a small rise), not the plain drain
    assert second["energy_level"] == pytest.approx(6.5 + 0.15 * curve(6.5), abs=1e-9)
    assert second["energy_feelings"] == {"joy": 6.0}


def test_run_felt_time_tick_hands_the_supervisors_heartbeat_interval_to_the_energy_inputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One value, not two copies: the interval the loop runs on is the one the energy catch-up counts closed time in."""
    from brain.body import energy_inputs
    from brain.bridge.supervisor import _run_felt_time_tick

    seen: dict[str, float] = {}
    real_gather = energy_inputs.gather_energy_inputs

    def spy(persona_dir, *, interval_start, now, heartbeat_s):
        seen["heartbeat_s"] = heartbeat_s
        return real_gather(persona_dir, interval_start=interval_start, now=now, heartbeat_s=heartbeat_s)

    monkeypatch.setattr(energy_inputs, "gather_energy_inputs", spy)
    monkeypatch.setattr("brain.emotion.engine.engine_for", lambda persona_dir: _NoFeelingsEngine())
    _run_felt_time_tick(
        tmp_path,
        wall_clock_s_since_last=900.0,
        heartbeats_since_last=1,
        chat_turns_since_last=0,
        reflex_firings_since_last=0,
        heartbeat_interval_s=450.0,
    )
    assert seen == {"heartbeat_s": 450.0}


class _NoFeelingsEngine:
    """An engine that reads nothing (recovery pending): the energy step then has no feeling rises (lh = dh = 0)."""

    def read(self) -> dict:
        return {}

    def feels_high(self, name: str) -> bool:
        return False

    def note_active(self, now) -> None:  # noqa: ANN001 - the energy step applies queued changes first (nothing is queued here)
        return None


class _QueuedChangeEngine:
    """An engine holding one queued feeling change: `read()` shows it only after `note_active` applied it (as the real one)."""

    def __init__(self) -> None:
        from brain.emotion.engine import Reading

        self.applied = False
        self.calls: list[str] = []
        self._reading = Reading(short=4.0, long=4.0, difference=0.0, shift=0)

    def note_active(self, now) -> None:  # noqa: ANN001
        self.calls.append("note_active")
        self.applied = True

    def read(self) -> dict:
        self.calls.append("read")
        return {"joy": self._reading} if self.applied else {}

    def feels_high(self, name: str) -> bool:
        return False


def _run_pass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, engine: object, *, reply_starts: bool, last_heartbeat_at: float | None = None
):
    """One heartbeat pass through `_heartbeat_and_felt_time` with the heartbeat tick stubbed.

    With `reply_starts` the stub starts a reply (the reply begins during the pass, so it is not in flight at the start check
    but is when the felt-time part reaches its wait). Returns what the pass returned; a pass whose felt-time part raised is
    a failed test, not a quiet `FELT_TIME_FAILED`."""
    import time as _time
    from unittest.mock import MagicMock

    import brain.bridge.supervisor as sup_mod
    from brain.bridge import cli_throttle

    def _stub_heartbeat_tick(*args, **kwargs):  # noqa: ANN002, ANN003
        if reply_starts:
            cli_throttle.note_user_message()
        return None

    monkeypatch.setattr("brain.emotion.engine.engine_for", lambda persona_dir: engine)
    monkeypatch.setattr(sup_mod, "_run_heartbeat_tick", _stub_heartbeat_tick)
    started = _time.monotonic() - 900.0 if last_heartbeat_at is None else last_heartbeat_at
    result = sup_mod._heartbeat_and_felt_time(tmp_path, MagicMock(), MagicMock(), started, 900.0)
    assert result is not sup_mod._HeartbeatRan.FELT_TIME_FAILED, "the felt-time part raised"
    return result


def _run_tick_with_engine(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, engine: object) -> dict:
    import json as _json

    _run_pass(tmp_path, monkeypatch, engine, reply_starts=False)
    return _json.loads((tmp_path / "felt_time_state.json").read_text())


def test_the_energy_step_applies_the_engines_queued_changes_before_it_reads_the_engine(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#650 finding 5 (L2 item 10): pass 2's change is only queued until applied; the step applies it, then reads it."""
    from brain.bridge import cli_throttle

    cli_throttle.reset()
    engine = _QueuedChangeEngine()
    saved = _run_tick_with_engine(tmp_path, monkeypatch, engine)
    assert engine.calls[:2] == ["note_active", "read"]
    assert saved["energy_feelings"] == {"joy": 4.0}, "the queued change reached the step's saved feelings"


def _tick_parked_behind_a_reply(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, engine: object
) -> tuple[threading.Thread, dict]:
    """Start a heartbeat pass on its own thread during which a reply starts, and return once it is parked in the reply wait.

    The wait is the real `cli_throttle.wait_for_no_reply_in_flight`, wrapped so the test knows when the pass reached it
    (no sleeps). The caller ends the reply with `note_reply_end` and joins the thread."""
    import json as _json

    from brain.bridge import cli_throttle

    parked = threading.Event()
    real_wait = cli_throttle.wait_for_no_reply_in_flight

    def _spy() -> None:
        parked.set()
        real_wait()

    monkeypatch.setattr(cli_throttle, "wait_for_no_reply_in_flight", _spy)
    result: dict = {}

    def _run() -> None:
        try:
            _run_pass(tmp_path, monkeypatch, engine, reply_starts=True)
            result["saved"] = _json.loads((tmp_path / "felt_time_state.json").read_text())
        except BaseException as exc:  # noqa: BLE001 - handed to the test thread
            result["error"] = exc

    cli_throttle.reset()
    thread = threading.Thread(target=_run, name="energy-step-under-test", daemon=True)
    thread.start()
    if not parked.wait(timeout=10):
        cli_throttle.reset()  # frees the reply count so a thread parked late is not left waiting
        pytest.fail("the energy step never reached the reply wait")
    return thread, result


def test_the_energy_step_waits_for_a_reply_in_flight_then_applies_the_queued_changes_and_reads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#650 N1 (S84/S85): a reply in flight does not skip the apply; the step waits until it ends, then applies, then reads."""
    from brain.bridge import cli_throttle

    engine = _QueuedChangeEngine()
    thread, result = _tick_parked_behind_a_reply(tmp_path, monkeypatch, engine)
    try:
        assert thread.is_alive() and engine.calls == [], "the step must not apply or read while the reply is in flight"
        cli_throttle.note_reply_end()
        thread.join(timeout=10)
        assert not thread.is_alive(), "the step did not finish after the reply ended"
    finally:
        cli_throttle.reset()
    assert "error" not in result, result.get("error")
    assert engine.calls[:2] == ["note_active", "read"]
    assert result["saved"]["energy_feelings"] == {"joy": 4.0}, "the change queued behind the reply reached the step's saved feelings"


def test_the_energy_step_waiting_behind_a_reply_ends_when_the_reply_ends_not_at_a_stop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The reply-ended listener does not wake on a stop (cli_throttle.request_shutdown only wakes the slot wait): the step
    ends when the reply does, and the stop already waits for that reply (a counted "chat reply" task)."""
    from brain.bridge import cli_throttle

    engine = _QueuedChangeEngine()
    thread, result = _tick_parked_behind_a_reply(tmp_path, monkeypatch, engine)
    try:
        cli_throttle.request_shutdown()
        assert thread.is_alive() and engine.calls == [], "a stop alone must not release or run the step"
        cli_throttle.note_reply_end()
        thread.join(timeout=10)
        assert not thread.is_alive(), "the step did not finish after the reply ended"
    finally:
        cli_throttle.reset()
    assert "error" not in result, result.get("error")
    assert engine.calls[:2] == ["note_active", "read"]


# ---------------------------------------------------------------------------
# #650 S131 (A27b): after the reply wait, the energy step waits for that reply's feelings pass (pass 2's queue), bounded
# ---------------------------------------------------------------------------


def _queue_a_pass2_item(persona_dir: Path, side=None) -> None:
    from brain.chat import pass2_queue

    rid = pass2_queue.new_record_id()
    pass2_queue.register_test_side_effect(rid, side if side is not None else (lambda: None))
    pass2_queue.enqueue({"id": rid, "kind": "test_probe"}, persona_dir=persona_dir)


@pytest.fixture
def _pass2_clean():
    from brain.bridge import cli_throttle
    from brain.chat import pass2_queue

    cli_throttle.reset()
    yield
    cli_throttle.request_shutdown()  # frees a pass parked in the pass-2 wait if a test failed mid-way
    cli_throttle.reset()
    pass2_queue.reset()


def test_the_energy_step_waits_for_the_reply_then_for_pass_2s_queue_then_for_the_reply_again_then_applies(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, _pass2_clean: None
) -> None:
    """A27b order: reply wait, pass-2 wait (bounded by the dev constant, read at call time), reply wait again, apply."""
    import brain.bridge.supervisor as sup_mod
    from brain import dev_constants
    from brain.bridge import cli_throttle
    from brain.chat import pass2_queue

    order: list[str] = []
    pass2_args: list[tuple] = []
    real_reply_wait = cli_throttle.wait_for_no_reply_in_flight
    real_pass2_wait = pass2_queue.wait_until_drained
    real_apply = sup_mod._apply_queued_emotion_changes

    def _reply_wait() -> None:
        order.append("reply")
        real_reply_wait()

    def _pass2_wait(persona_dir, timeout_s):  # noqa: ANN001
        order.append("pass2")
        pass2_args.append((persona_dir, timeout_s))
        return real_pass2_wait(persona_dir, timeout_s)

    def _apply(persona_dir) -> None:  # noqa: ANN001
        order.append("apply")
        real_apply(persona_dir)

    monkeypatch.setattr(dev_constants, "BODY_ENERGY_PASS2_WAIT_S", 7.5)
    monkeypatch.setattr(cli_throttle, "wait_for_no_reply_in_flight", _reply_wait)
    monkeypatch.setattr(pass2_queue, "wait_until_drained", _pass2_wait)
    monkeypatch.setattr(sup_mod, "_apply_queued_emotion_changes", _apply)
    _run_pass(tmp_path, monkeypatch, _QueuedChangeEngine(), reply_starts=False)
    assert order == ["reply", "pass2", "reply", "apply"]
    assert pass2_args == [(tmp_path, 7.5)], "the wait takes the persona dir and the constant's current value"


def test_the_energy_step_waits_for_pass_2_to_drain_then_applies_that_replys_changes_in_the_same_heartbeat(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, _pass2_clean: None
) -> None:
    """A27b: a heartbeat that starts while the reply's pass 2 is still running applies that reply's changes when pass 2
    finishes. The drain is the real `drain_in_own_thread` over a probe item; the wake is the real slot release."""
    import json as _json
    import threading as _threading

    from brain.bridge import cli_throttle
    from brain.chat import pass2_queue
    from tests.thread_support import finish_threads

    parked = _threading.Semaphore(0)
    real_wait = cli_throttle.wait_for_background_release

    def _spy(after: int, timeout_s: float) -> bool:
        parked.release()
        return real_wait(after, timeout_s)

    monkeypatch.setattr(cli_throttle, "wait_for_background_release", _spy)
    _queue_a_pass2_item(tmp_path)
    engine = _QueuedChangeEngine()
    result: dict = {}

    def _run() -> None:
        try:
            _run_pass(tmp_path, monkeypatch, engine, reply_starts=False)
            result["saved"] = _json.loads((tmp_path / "felt_time_state.json").read_text())
        except BaseException as exc:  # noqa: BLE001 - handed to the test thread
            result["error"] = exc

    thread = _threading.Thread(target=_run, name="energy-step-under-test", daemon=True)
    thread.start()
    # The bound is the verdict: a step that never waits for pass 2 never parks and would leave this to deadlock.
    reached = parked.acquire(timeout=60)
    try:
        assert reached, "the step never waited for pass 2's queue"
        assert engine.calls == [], "the step must not apply or read while pass 2's queue is still full"
    finally:
        pass2_queue.drain_in_own_thread(tmp_path)  # lets a parked step go on even when an assert failed
    finish_threads(thread)
    assert "error" not in result, result.get("error")
    assert engine.calls[:2] == ["note_active", "read"]
    assert result["saved"]["energy_feelings"] == {"joy": 4.0}, "the change pass 2 landed reached the step's saved feelings"


def test_past_the_bound_the_energy_step_applies_what_has_landed_and_goes_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, _pass2_clean: None
) -> None:
    """A27b: a queue that never drains does not hold the heartbeat past `BODY_ENERGY_PASS2_WAIT_S`. The bound is patched to
    0.05 s and really runs out: the bound is the behaviour under test, so no clock is injected (0.05 s)."""
    from brain import dev_constants
    from brain.chat import pass2_queue

    monkeypatch.setattr(dev_constants, "BODY_ENERGY_PASS2_WAIT_S", 0.05)
    _queue_a_pass2_item(tmp_path)
    engine = _QueuedChangeEngine()
    saved = _run_tick_with_engine(tmp_path, monkeypatch, engine)
    assert engine.calls[:2] == ["note_active", "read"]
    assert saved["energy_feelings"] == {"joy": 4.0}
    assert pass2_queue.queue_length(tmp_path) == 1, "the wait must leave the queue alone"


def test_a_failing_pass_2_wait_never_fails_the_energy_step(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, _pass2_clean: None
) -> None:
    import logging

    from brain.chat import pass2_queue

    def _boom(persona_dir, timeout_s):  # noqa: ANN001
        raise RuntimeError("queue unreadable")

    monkeypatch.setattr(pass2_queue, "wait_until_drained", _boom)
    engine = _QueuedChangeEngine()
    with caplog.at_level(logging.WARNING):
        saved = _run_tick_with_engine(tmp_path, monkeypatch, engine)
    assert engine.calls[:2] == ["note_active", "read"]
    assert saved["energy_feelings"] == {"joy": 4.0}
    assert any("waiting for pass 2's queue failed" in r.getMessage() for r in caplog.records)


def test_a_reply_that_starts_during_the_pass_2_wait_holds_the_step_until_it_ends_and_the_apply_follows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, _pass2_clean: None
) -> None:
    """A follow-up reply pauses pass 2's own drain, so the pass-2 wait can run to its bound with the reply in flight. The step
    then waits for that reply again before the apply (which skips while a reply is in flight)."""
    import json as _json
    import threading as _threading

    from brain import dev_constants
    from brain.bridge import cli_throttle
    from brain.chat import pass2_queue
    from tests.thread_support import finish_threads

    second_reply_wait = _threading.Event()
    reply_waits: list[int] = []
    real_reply_wait = cli_throttle.wait_for_no_reply_in_flight
    real_pass2_wait = pass2_queue.wait_until_drained

    def _reply_wait() -> None:
        reply_waits.append(1)
        if len(reply_waits) == 2:
            second_reply_wait.set()
        real_reply_wait()

    def _a_reply_starts_during_the_pass_2_wait(persona_dir, timeout_s):  # noqa: ANN001
        cli_throttle.note_user_message()
        return real_pass2_wait(persona_dir, timeout_s)

    monkeypatch.setattr(dev_constants, "BODY_ENERGY_PASS2_WAIT_S", 0.05)
    monkeypatch.setattr(cli_throttle, "wait_for_no_reply_in_flight", _reply_wait)
    monkeypatch.setattr(pass2_queue, "wait_until_drained", _a_reply_starts_during_the_pass_2_wait)
    _queue_a_pass2_item(tmp_path)
    engine = _QueuedChangeEngine()
    result: dict = {}

    def _run() -> None:
        try:
            _run_pass(tmp_path, monkeypatch, engine, reply_starts=False)
            result["saved"] = _json.loads((tmp_path / "felt_time_state.json").read_text())
        except BaseException as exc:  # noqa: BLE001 - handed to the test thread
            result["error"] = exc

    thread = _threading.Thread(target=_run, name="energy-step-under-test", daemon=True)
    thread.start()
    # The bound is the verdict: a step with no second reply wait never reaches it.
    reached = second_reply_wait.wait(timeout=60)
    try:
        assert reached, "the step never waited for the reply that started during the pass-2 wait"
        assert engine.calls == [], "the step must not apply or read while that reply is in flight"
    finally:
        cli_throttle.note_reply_end()  # lets a parked step go on even when an assert failed
    finish_threads(thread)
    assert "error" not in result, result.get("error")
    assert engine.calls[:2] == ["note_active", "read"]


def test_a_heartbeat_run_by_a_job_holding_a_background_slot_does_not_wait_for_pass_2(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, _pass2_clean: None
) -> None:
    """Pass 2's thread needs the slot the caller holds, so waiting could only run to the bound: the pass-2 wait is skipped
    (the reply waits and the apply stay)."""
    import time as _time

    import brain.bridge.supervisor as sup_mod
    from brain.chat import pass2_queue

    waits: list[object] = []
    monkeypatch.setattr(pass2_queue, "wait_until_drained", lambda *a, **k: waits.append(a) or True)
    monkeypatch.setattr("brain.emotion.engine.engine_for", lambda persona_dir: _QueuedChangeEngine())
    monkeypatch.setattr(sup_mod, "_run_heartbeat_tick", lambda *a, **k: None)
    _queue_a_pass2_item(tmp_path)
    started = _time.monotonic() - 900.0
    result = sup_mod._heartbeat_and_felt_time(tmp_path, MagicMock(), MagicMock(), started, 900.0, holds_slot=True)
    assert result is not sup_mod._HeartbeatRan.FELT_TIME_FAILED
    assert waits == [], "a caller holding the slot must not wait for pass 2"
    result = sup_mod._heartbeat_and_felt_time(tmp_path, MagicMock(), MagicMock(), started, 900.0)
    assert result is not sup_mod._HeartbeatRan.FELT_TIME_FAILED
    assert len(waits) == 1, "any other caller waits"


def test_a_chat_turn_logged_while_the_pass_waits_for_a_reply_is_counted_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#650 N1 follow-up (Q4): the chat count is taken after the wait, so a turn logged during it is counted by this pass,
    not lost, and not counted again by the next pass (whose window starts when this one ends)."""
    import time as _time
    from datetime import UTC, datetime, timedelta

    import brain.bridge.supervisor as sup_mod
    from brain.bridge import cli_throttle
    from brain.ingest.buffer import ingest_turn

    counts: list[int] = []
    real_tick = sup_mod._run_felt_time_tick

    def _spy_tick(persona_dir, **kwargs):  # noqa: ANN001, ANN003
        counts.append(kwargs["chat_turns_since_last"])
        return real_tick(persona_dir, **kwargs)

    real_wait = cli_throttle.wait_for_no_reply_in_flight

    waits: list[int] = []

    def _log_a_turn_then_end_the_reply_then_wait() -> None:
        waits.append(1)
        if len(waits) > 1:  # only the first pass has a reply to wait for; the second wait returns at once
            real_wait()
            return
        # The turn is stamped a few seconds back so it stays clear of clock granularity: after this pass's window starts
        # (about 900 s ago), before the next pass's (the end of this pass).
        ingest_turn(
            tmp_path,
            {
                "session_id": "sess_during_wait",
                "speaker": "user",
                "text": "a turn logged during the wait",
                "ts": (datetime.now(UTC) - timedelta(seconds=5)).isoformat(),
            },
        )
        cli_throttle.note_reply_end()
        real_wait()

    cli_throttle.reset()
    monkeypatch.setattr(sup_mod, "_run_felt_time_tick", _spy_tick)
    monkeypatch.setattr(cli_throttle, "wait_for_no_reply_in_flight", _log_a_turn_then_end_the_reply_then_wait)
    try:
        _run_pass(tmp_path, monkeypatch, _NoFeelingsEngine(), reply_starts=True)
        next_window_start = _time.monotonic()  # what the caller records when a pass that ran returns
        _run_pass(tmp_path, monkeypatch, _NoFeelingsEngine(), reply_starts=False, last_heartbeat_at=next_window_start)
    finally:
        cli_throttle.reset()
    assert counts == [1, 0], "the turn logged during the wait is counted by this pass once and by the next not at all"


def test_derive_intensity_drivers_chat_activity_uses_rolling_baseline(tmp_path: Path) -> None:
    """When chat_turns.log.jsonl has enough data, rolling mean is used as baseline.

    Uses values that produce different results under fixed vs rolling baseline:
      wall_clock_s = 3600s → fixed baseline = max(0.1, 6.0*1.0) = 6.0
      5 ticks at 10 turns → rolling mean = 10.0
      5 turns in tick → fixed gives min(1.0, 5/6)≈0.833; rolling gives min(1.0, 5/10)=0.5
    """
    from datetime import UTC, datetime, timedelta

    from brain.bridge.supervisor import _derive_intensity_drivers
    from brain.felt_time.chat_log import append_chat_tick

    now = datetime.now(UTC)
    for i in range(5):
        append_chat_tick(tmp_path, ts=now - timedelta(hours=i + 1), turns=10)

    # Rolling mean = 10 → 5 turns gives chat_activity = 0.5
    drivers = _derive_intensity_drivers(tmp_path, chat_turns_in_tick=5, wall_clock_s_in_tick=3600.0)
    assert drivers.chat_activity == pytest.approx(0.5)


def test_derive_intensity_drivers_chat_activity_fallback_without_log(tmp_path: Path) -> None:
    """Without chat_turns.log.jsonl the fixed 6-turns/h baseline is used."""
    from brain.bridge.supervisor import _derive_intensity_drivers

    # 900s tick, fixed baseline = 6 * (900/3600) = 1.5 turns/tick
    # 3 turns → chat_activity = min(1.0, 3/1.5) = 1.0
    drivers = _derive_intensity_drivers(tmp_path, chat_turns_in_tick=3, wall_clock_s_in_tick=900.0)
    assert drivers.chat_activity == pytest.approx(1.0)


def _make_emotion_memory(store, *, channel: str, value: float, days_ago: float):
    from datetime import UTC, datetime, timedelta

    from brain.memory.store import Memory

    m = Memory.create_new(
        content="x", memory_type="episodic", domain="chat", emotions={channel: value}
    )
    object.__setattr__(m, "created_at", datetime.now(UTC) - timedelta(days=days_ago))
    store.create(m)


def test_derive_intensity_drivers_emotional_intensity_high_deviation(tmp_path: Path, register_feelings) -> None:
    """A memory with sorrow far above the 15-memory baseline saturates the driver."""
    register_feelings("sorrow", persona_dir=tmp_path)  # a feeling her vocabulary holds beyond the framework's own
    from brain.bridge.supervisor import _dormant_emotional_intensity
    from brain.felt_time.state import FeltTimeState, persist
    from brain.memory.store import MemoryStore

    persist(FeltTimeState(lived_age_hours=200.0), tmp_path)
    store = MemoryStore(tmp_path / "memories.db")
    # 15 memories at sorrow=1.0 establish baseline mean ≈ 1.0
    for i in range(15):
        _make_emotion_memory(store, channel="sorrow", value=1.0, days_ago=20 + i)
    # 1 recent memory at sorrow=9.0 drives aggregate max high
    _make_emotion_memory(store, channel="sorrow", value=9.0, days_ago=0.1)
    store.close()

    intensity = _dormant_emotional_intensity(tmp_path)
    # deviation >> 3σ → clipped to 1.0
    assert intensity == pytest.approx(1.0)


def test_derive_intensity_drivers_emotional_intensity_zero_when_no_memories(tmp_path: Path) -> None:
    """No memories.db → emotional_intensity falls back to 0.0."""
    from brain.bridge.supervisor import _dormant_emotional_intensity

    intensity = _dormant_emotional_intensity(tmp_path)
    assert intensity == 0.0


def test_derive_intensity_drivers_emotional_intensity_zero_below_sample_threshold(
    tmp_path: Path,
) -> None:
    """Fewer than 10 samples per channel → no baseline → emotional_intensity stays 0.0."""
    from brain.bridge.supervisor import _dormant_emotional_intensity
    from brain.memory.store import MemoryStore

    store = MemoryStore(tmp_path / "memories.db")
    for i in range(5):  # only 5 — below the 10-sample minimum
        _make_emotion_memory(store, channel="sorrow", value=9.0, days_ago=20 + i)
    store.close()

    intensity = _dormant_emotional_intensity(tmp_path)
    assert intensity == 0.0


def test_derive_intensity_drivers_emotional_intensity_zero_when_at_baseline(tmp_path: Path) -> None:
    """When all memories share the same emotion value, sigma=0 → intensity stays 0."""
    from brain.bridge.supervisor import _dormant_emotional_intensity
    from brain.memory.store import MemoryStore

    store = MemoryStore(tmp_path / "memories.db")
    # All memories at exactly sorrow=3.0 — mean=3.0, sigma=0, deviation undefined
    for i in range(15):
        _make_emotion_memory(store, channel="sorrow", value=3.0, days_ago=20 + i)
    store.close()

    intensity = _dormant_emotional_intensity(tmp_path)
    assert intensity == 0.0


# ── the felt-time drivers from the engine's read ─────────────────────


def _live_drivers(tmp_path: Path, stub, readings: dict[str, float], *, high: set[str] | None = None):
    """`high` is what the engine's `feels_high` says (default: nothing is high, whatever the numbers)."""
    from brain.bridge.supervisor import _derive_intensity_drivers
    from brain.emotion.engine import Reading

    stub.high = set(high or ())
    stub.readings = {n: Reading(short=v, long=0.0, difference=0.0, shift=0) for n, v in readings.items()}
    return _derive_intensity_drivers(tmp_path, chat_turns_in_tick=0, wall_clock_s_in_tick=900.0)


@pytest.mark.parametrize(
    "readings",
    [
        {},
        {"rest_need": 8.0},
        dict.fromkeys(("rest_need", "love", "joy", "awe", "grief", "calm", "desire", "arousal"), 9.0),
    ],
    ids=["empty", "partial", "full"],
)
def test_live_drivers_are_finite_in_unit_range_and_emotional_intensity_is_unplugged(
    tmp_path: Path, emotion_engine_stub, readings
) -> None:
    import math

    from brain.felt_time.state import FeltTimeState, persist
    from brain.memory.store import MemoryStore

    persist(FeltTimeState(lived_age_hours=200.0), tmp_path)
    store = MemoryStore(tmp_path / "memories.db")
    # The old path would saturate emotional_intensity from these rows (a stored spike over a flat baseline).
    for i in range(15):
        _make_emotion_memory(store, channel="sorrow", value=1.0, days_ago=20 + i)
    _make_emotion_memory(store, channel="sorrow", value=9.0, days_ago=0.1)
    store.close()
    drivers = _live_drivers(tmp_path, emotion_engine_stub, readings)
    assert drivers.emotional_intensity == 0.0
    for value in (drivers.body_strain, drivers.chat_activity, drivers.narrative_weight):
        assert math.isfinite(value) and 0.0 <= value <= 1.0


@pytest.mark.parametrize(
    ("level", "strain"),
    [(1.0, 0.9), (6.5, 0.35), (10.0, 0.0), (6.326923076923077, 1.0 - 0.6326923076923077), (2.25, 0.775)],
)
def test_live_body_strain_is_one_minus_the_saved_level_over_ten(
    tmp_path: Path, emotion_engine_stub, level: float, strain: float
) -> None:
    from brain.felt_time.state import FeltTimeState, persist

    persist(FeltTimeState(energy_level=level), tmp_path)
    assert _live_drivers(tmp_path, emotion_engine_stub, {}).body_strain == pytest.approx(strain)


def test_live_body_strain_follows_the_saved_level_not_the_feelings_or_the_store(
    tmp_path: Path, emotion_engine_stub
) -> None:
    from brain.felt_time.state import FeltTimeState, persist
    from brain.memory.store import MemoryStore

    persist(FeltTimeState(energy_level=8.0), tmp_path)
    store = MemoryStore(tmp_path / "memories.db")
    for i in range(3):
        _make_emotion_memory(store, channel="rest_need", value=9.0, days_ago=0.1 + i)
    store.close()
    names = ("rest_need", "love", "joy", "awe", "grief", "calm", "desire", "arousal")
    quiet = _live_drivers(tmp_path, emotion_engine_stub, {})
    loud = _live_drivers(tmp_path, emotion_engine_stub, dict.fromkeys(names, 9.0), high=set(names))
    assert quiet.body_strain == pytest.approx(0.2) == pytest.approx(loud.body_strain)


def test_live_body_strain_without_a_saved_level_is_the_baseline_and_the_engine_is_not_read(
    tmp_path: Path, emotion_engine_stub
) -> None:
    """No `felt_time_state.json`: the accessor's 6.5 baseline gives strain 0.35. A raising engine read changes nothing,
    because strain no longer reads the feelings."""

    def boom():
        raise RuntimeError("engine fault")

    emotion_engine_stub.read = boom
    from brain.bridge.supervisor import _derive_intensity_drivers

    drivers = _derive_intensity_drivers(tmp_path, chat_turns_in_tick=0, wall_clock_s_in_tick=900.0)
    assert drivers.body_strain == pytest.approx(0.35) and drivers.emotional_intensity == 0.0
