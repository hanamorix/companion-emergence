"""#849: a background job that was refused the slot did not run, so its schedule must not move.

The voice reflection, the soul review and the vocabulary repair run outside the central cadence. Each test drives the real
supervisor loop with the real job and a fake model, and changes the chat state between passes. The kindled-link reflection
is driven through the function the loop calls.
"""
from __future__ import annotations

import json
import threading
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from brain.bridge import cli_throttle, supervisor
from brain.bridge.events import EventBus
from brain.health.reconstruct import PLACEHOLDER_DESCRIPTION
from brain.initiate.draft import append_draft_fragment, load_draft_review_cursor

_FRAGMENT = "A thought set aside, not sent."


class _Model:
    """A fake model that records each prompt; `reply` may be an exception to raise."""

    def __init__(self, reply: str | Exception) -> None:
        self.reply = reply
        self.prompts: list[str] = []
        self.builds = 0  # how often a job asked for its provider, so how often one was started

    def complete(self, prompt: str) -> str:
        self.prompts.append(prompt)
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply

    def generate(self, prompt: str, *, system: str | None = None) -> str:
        return self.complete(prompt)


class _Passes(threading.Event):
    """The loop's stop event: each wait at the end of a pass runs the next step, and the loop stops after the last one."""

    def __init__(self, *steps: Callable[[], object]) -> None:
        super().__init__()
        self._steps = list(steps)

    def wait(self, timeout: float | None = None) -> bool:
        if self._steps:
            self._steps.pop(0)()
        else:
            self.set()
        return self.is_set()


def _nothing() -> None:
    """A step that leaves everything as it is."""


@pytest.fixture
def run_loop(persona_dir: Path, monkeypatch: pytest.MonkeyPatch):
    """Run the real loop for one pass per step plus one, with only the asked-for cadence on."""

    def _run(model: _Model, *steps: Callable[[], object], on_pass: Callable[[], object] = _nothing, **cadence: float) -> None:
        def _build(*_a, **_k) -> _Model:
            model.builds += 1
            return model

        monkeypatch.setattr(supervisor, "build_tier_provider", _build)
        monkeypatch.setattr(supervisor.central_cadence, "run_central_pass", lambda *_a, **_k: on_pass())
        off = dict.fromkeys(
            (
                "heartbeat_interval_s", "soul_review_interval_s", "finalize_interval_s", "log_rotation_interval_s",
                "initiate_review_interval_s", "voice_reflection_interval_s", "self_model_interval_s",
                "compaction_interval_s", "calibration_interval_s", "interest_sweep_interval_s",
                "judge_selftune_interval_s", "clustering_interval_s", "vocab_repair_interval_s",
                "pending_reconcile_interval_s",
            )
        )
        supervisor.run_folded(
            _Passes(*steps),
            persona_dir=persona_dir,
            provider=model,
            event_bus=EventBus(),
            tick_interval_s=0.01,
            maker_enabled=False,
            notes_enabled=False,
            kindled_link_enabled=False,
            **(off | cadence),
        )

    return _run


@pytest.fixture
def slot_lost_after_the_check(monkeypatch: pytest.MonkeyPatch) -> Callable[[], None]:
    """Another job holds the slot although the check before the job still says it is free. Returns the release."""
    real_check = cli_throttle.slot_available
    monkeypatch.setattr(cli_throttle, "slot_available", lambda **_k: True)
    assert cli_throttle.acquire_background()

    def _release() -> None:
        cli_throttle.release_background()
        monkeypatch.setattr(cli_throttle, "slot_available", real_check)

    return _release


def _state_file(persona_dir: Path, name: str, content: dict) -> Path:
    path = persona_dir / "cadence" / name
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(content), encoding="utf-8")
    return path


def _overdue(persona_dir: Path, name: str) -> Path:
    return _state_file(persona_dir, name, {"next_at": (datetime.now(UTC) - timedelta(hours=1)).isoformat()})


def _hours_until(path: Path, key: str = "next_at") -> float:
    due = datetime.fromisoformat(json.loads(path.read_text(encoding="utf-8"))[key])
    return (due - datetime.now(UTC)).total_seconds() / 3600


# --- voice reflection (24 h) -------------------------------------------------------------------------------------------

_VOICE = {"voice_reflection_interval_s": 86400.0}
_NO_PROPOSAL = '{"should_propose": false}'


def test_voice_reflection_waits_for_chat_and_runs_on_the_first_free_pass(persona_dir, run_loop):
    state = _overdue(persona_dir, "voice_reflection_cadence.json")
    before = state.read_bytes()
    model = _Model(_NO_PROPOSAL)
    seen: list[tuple[int, bool]] = []

    def _look() -> None:
        seen.append((model.builds, state.read_bytes() == before))

    cli_throttle.mark_interactive_active()
    run_loop(model, _look, lambda: (_look(), cli_throttle.reset()), _look, **_VOICE)

    assert seen == [(0, True), (0, True), (1, False)]
    assert len(model.prompts) == model.builds == 1  # and not again on the pass after
    assert _hours_until(state) > 23


def test_voice_reflection_that_loses_the_slot_after_the_check_stays_due(persona_dir, run_loop, slot_lost_after_the_check):
    state = _overdue(persona_dir, "voice_reflection_cadence.json")
    before = state.read_bytes()
    model = _Model(_NO_PROPOSAL)
    unchanged: list[bool] = []

    run_loop(model, lambda: (unchanged.append(state.read_bytes() == before), slot_lost_after_the_check()), **_VOICE)

    assert unchanged == [True]
    assert len(model.prompts) == 1
    assert _hours_until(state) > 23


def test_a_refused_first_voice_reflection_writes_no_state(persona_dir, run_loop):
    cli_throttle.mark_interactive_active()
    run_loop(_Model(_NO_PROPOSAL), _nothing, **_VOICE)
    assert not (persona_dir / "cadence" / "voice_reflection_cadence.json").exists()


@pytest.mark.no_base_failure(reason="guards the back-off the fix must not lose: a failing call is not retried every pass")
@pytest.mark.parametrize("reply", [RuntimeError("429"), cli_throttle.ThrottleDeferred("login expired"), "not json"])
def test_a_failed_voice_reflection_still_waits_a_day(persona_dir, run_loop, reply):
    state = _overdue(persona_dir, "voice_reflection_cadence.json")
    model = _Model(reply)
    run_loop(model, _nothing, _nothing, **_VOICE)
    assert len(model.prompts) == 1
    assert _hours_until(state) > 23


@pytest.mark.no_base_failure(reason="guards the back-off the fix must not lose: a crash before the model call waits too")
def test_a_voice_reflection_that_crashes_early_still_waits_a_day(persona_dir, run_loop, monkeypatch):
    state = _overdue(persona_dir, "voice_reflection_cadence.json")
    calls: list[int] = []

    def _crash(*_a, **_k):
        calls.append(1)
        raise OSError("disk")

    monkeypatch.setattr(supervisor, "_read_recent_dreams", _crash)
    run_loop(_Model(_NO_PROPOSAL), _nothing, _nothing, **_VOICE)
    assert len(calls) == 1
    assert _hours_until(state) > 23


# --- soul review (6 h, 30 min with a backlog) --------------------------------------------------------------------------

_SOUL = {"soul_review_interval_s": 6 * 3600.0}
_REJECT = json.dumps({"decision": "reject", "confidence": 9, "reasoning": "not mine"})


def _soul_setup(persona_dir: Path) -> Path:
    row = {"id": "c1", "text": "a meaningful moment", "label": "test", "importance": 8.0, "status": "auto_pending"}
    (persona_dir / "soul_candidates.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
    append_draft_fragment(persona_dir, timestamp="2026-06-04T10:00:00", source="emotion_spike", body=_FRAGMENT)
    past = (datetime.now(UTC) - timedelta(hours=1)).isoformat()
    return _state_file(persona_dir, "soul_review_state.json", {"next_review_at": past, "consecutive_failures": 3})


def test_soul_review_waits_for_chat_and_runs_on_the_first_free_pass(persona_dir, run_loop):
    state = _soul_setup(persona_dir)
    before = state.read_bytes()
    model = _Model(_REJECT)
    seen: list[tuple[int, bool, str]] = []

    def _look() -> None:
        seen.append((model.builds, state.read_bytes() == before, load_draft_review_cursor(persona_dir)))

    cli_throttle.mark_interactive_active()
    run_loop(model, _look, lambda: (_look(), cli_throttle.reset()), **_SOUL)

    assert seen == [(0, True, ""), (0, True, "")]
    assert len(model.prompts) == 1 and _FRAGMENT in model.prompts[0]
    assert load_draft_review_cursor(persona_dir) != ""
    assert _hours_until(state, "next_review_at") > 5


@pytest.mark.parametrize("lost_to", ["another job", "a chat message"])
def test_soul_review_that_loses_the_slot_after_the_check_stays_due(persona_dir, run_loop, monkeypatch, request, lost_to):
    state = _soul_setup(persona_dir)
    before = state.read_bytes()
    model = _Model(_REJECT)
    if lost_to == "another job":
        free = request.getfixturevalue("slot_lost_after_the_check")
    else:  # it gets the slot, then a message arrives before the first candidate
        monkeypatch.setattr(cli_throttle, "should_yield", lambda **_k: True)

        def free() -> None:
            monkeypatch.setattr(cli_throttle, "should_yield", lambda **_k: False)

    seen: list[tuple[bool, str]] = []

    def _look_then_free() -> None:
        seen.append((state.read_bytes() == before, load_draft_review_cursor(persona_dir)))
        free()

    run_loop(model, _look_then_free, **_SOUL)

    assert seen == [(True, "")]
    assert len(model.prompts) == 1 and _FRAGMENT in model.prompts[0]
    assert _hours_until(state, "next_review_at") > 5


@pytest.mark.no_base_failure(reason="guards what must not change: a failed review backs off and moves past its drafts")
def test_a_failed_soul_review_backs_off_and_moves_past_the_drafts(persona_dir, run_loop):
    state = _soul_setup(persona_dir)
    model = _Model(RuntimeError("prompt too long"))
    run_loop(model, _nothing, _nothing, **_SOUL)
    assert len(model.prompts) == 1  # not retried on every pass
    assert json.loads(state.read_text(encoding="utf-8"))["consecutive_failures"] == 4
    assert _hours_until(state, "next_review_at") > 3  # the 4th step, 4 h
    # Nothing limits the size of the fragments: kept, a batch too big for the model would fail every later review too.
    assert load_draft_review_cursor(persona_dir) != ""


# --- vocabulary repair (6 h) -------------------------------------------------------------------------------------------

_VOCAB = {"vocab_repair_interval_s": 6 * 3600.0}


def _write_vocabulary(persona_dir: Path, *undescribed: str) -> None:
    """The undescribed entries, and two spellings of one name for the part of the job that needs no model."""

    def _entry(name: str, description: str) -> dict:
        return {
            "name": name, "description": description, "category": "persona_extension",
            "decay_half_life_days": 14.0, "intensity_clamp": 10.0,
        }

    entries = [
        *(_entry(name, PLACEHOLDER_DESCRIPTION) for name in undescribed or ("emergence",)),
        _entry("love_grief_blend", "braided"),
        _entry("grief_love_blend", "braided"),
    ]
    text = json.dumps({"version": 1, "emotions": entries})
    (persona_dir / "emotion_vocabulary.json").write_text(text, encoding="utf-8")


def _descriptions(persona_dir: Path) -> dict[str, str]:
    data = json.loads((persona_dir / "emotion_vocabulary.json").read_text(encoding="utf-8"))
    return {e["name"]: e["description"] for e in data["emotions"]}


def _vocabulary_on_first_pass(persona_dir: Path, *undescribed: str) -> Callable[[], None]:
    """The vocabulary appears on the loop's first pass, so the start-up repair finds nothing to do."""

    def _write_once() -> None:
        if not (persona_dir / "emotion_vocabulary.json").exists():
            _write_vocabulary(persona_dir, *undescribed)

    return _write_once


@pytest.fixture
def repairs(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """One item per real repair run."""
    runs: list[int] = []
    real = supervisor._vocab_repair_run

    def _counted(*args, **kwargs):
        runs.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(supervisor, "_vocab_repair_run", _counted)
    return runs


def test_vocabulary_repair_does_its_cheap_part_once_and_describes_when_the_slot_frees(persona_dir, run_loop, repairs):
    state = _overdue(persona_dir, "vocab_repair_cadence.json")
    before = state.read_bytes()
    model = _Model('{"emergence": "Coming into being."}')
    seen: list[tuple[int, int, bool, list[str]]] = []

    def _look() -> None:
        seen.append((len(repairs), len(model.prompts), state.read_bytes() == before, sorted(_descriptions(persona_dir))))

    cli_throttle.mark_interactive_active()
    run_loop(
        model, _look, _look, lambda: (_look(), cli_throttle.reset()), _nothing,
        on_pass=_vocabulary_on_first_pass(persona_dir), **_VOCAB,
    )

    # Chat active: the twins are merged on the due pass, as before, and the repair is not repeated on the next ones.
    assert seen == [(1, 0, True, ["emergence", "love_grief_blend"])] * 3
    assert (len(repairs), len(model.prompts)) == (2, 1)
    assert _descriptions(persona_dir)["emergence"] == "Coming into being."
    assert _hours_until(state) > 5


def test_vocabulary_repair_that_loses_the_slot_after_the_check_stays_due(
    persona_dir, run_loop, repairs, slot_lost_after_the_check
):
    state = _overdue(persona_dir, "vocab_repair_cadence.json")
    before = state.read_bytes()
    model = _Model('{"emergence": "Coming into being."}')
    unchanged: list[bool] = []
    run_loop(
        model, lambda: (unchanged.append(state.read_bytes() == before), slot_lost_after_the_check()),
        on_pass=_vocabulary_on_first_pass(persona_dir), **_VOCAB,
    )
    assert unchanged == [True]
    assert _descriptions(persona_dir)["emergence"] == "Coming into being."
    assert _hours_until(state) > 5


@pytest.mark.no_base_failure(reason="guards the back-off the fix must not lose: a failing call is not retried every pass")
@pytest.mark.parametrize("reply", [RuntimeError("429"), cli_throttle.ThrottleDeferred("login expired"), "not json"])
def test_a_failed_vocabulary_repair_still_waits_six_hours(persona_dir, run_loop, repairs, reply):
    state = _overdue(persona_dir, "vocab_repair_cadence.json")
    model = _Model(reply)
    run_loop(model, _nothing, _nothing, on_pass=_vocabulary_on_first_pass(persona_dir), **_VOCAB)
    assert (len(repairs), len(model.prompts)) == (1, 1)
    assert _hours_until(state) > 5


@pytest.mark.no_base_failure(reason="guards the back-off: a repair whose first call failed did run, even if a later one was refused")
def test_a_vocabulary_repair_refused_after_its_first_call_waits_six_hours(persona_dir, run_loop, repairs, monkeypatch):
    state = _overdue(persona_dir, "vocab_repair_cadence.json")
    monkeypatch.setattr("brain.health.vocab_repair._DESCRIBE_BATCH", 1)
    model = _Model(RuntimeError("429"))

    def _chat_starts_during_the_call(prompt: str, *, system: str | None = None) -> str:
        cli_throttle.mark_interactive_active()
        return _Model.generate(model, prompt)

    model.generate = _chat_starts_during_the_call
    first_pass = _vocabulary_on_first_pass(persona_dir, "emergence", "stillness")
    run_loop(model, cli_throttle.reset, _nothing, on_pass=first_pass, **_VOCAB)
    assert (len(repairs), len(model.prompts)) == (1, 1)
    assert _hours_until(state) > 5


@pytest.mark.no_base_failure(reason="guards what must not change: with nothing to describe, no slot is needed")
def test_vocabulary_repair_with_nothing_to_describe_moves_on_during_chat(persona_dir, run_loop):
    state = _overdue(persona_dir, "vocab_repair_cadence.json")
    cli_throttle.mark_interactive_active()
    run_loop(_Model("{}"), **_VOCAB)
    assert _hours_until(state) > 5


# --- kindled-link relationship reflection (24 h, asked on the link's own 5-minute tick) ---------------------------------

_T0 = datetime(2026, 6, 21, 12, 0, tzinfo=UTC)
_UNCHANGED = '{"proposed_stage": "stranger", "trust_score": 0.1, "evidence": []}'


@pytest.fixture
def link_tick(persona_dir: Path, monkeypatch: pytest.MonkeyPatch) -> Callable[[object, int], None]:
    """The function the loop calls, `n` link intervals after the start, with one paired peer and a relay that does nothing."""
    from brain.kindled_link.store import KindledLinkStore, kindled_db_path

    class _Relay:
        def __init__(self, *_a, **_k) -> None: ...

        def register(self) -> None: ...

        def push(self, _envelope: object) -> None: ...

        def fetch(self) -> list:
            return []

    monkeypatch.setattr("brain.kindled_link.relay_client.RelayClient", _Relay)
    config = {"kindled_link_enabled": True, "kindled_relay_url": "https://relay.test"}
    (persona_dir / "persona_config.json").write_text(json.dumps(config), encoding="utf-8")
    kindled_db_path(persona_dir).parent.mkdir(exist_ok=True)
    store = KindledLinkStore(kindled_db_path(persona_dir))
    store.upsert_peer(
        peer_id="kid_a", identity_pub_hex="00" * 32, fingerprint="kid_a", consent_state="paired",
        relay_url="https://relay.test", relay_mailbox="mbx_a", now=_T0,
    )
    store.close()

    def _tick(provider: object, n: int) -> None:
        supervisor._run_kindled_link_tick(persona_dir, provider=provider, now=_T0 + timedelta(minutes=5 * n))

    return _tick


def test_link_reflection_waits_for_chat_and_runs_on_the_first_free_tick(persona_dir, link_tick, monkeypatch):
    from brain.kindled_link import tick

    started: list[int] = []
    real = tick.run_relationship_reflection
    monkeypatch.setattr(tick, "run_relationship_reflection", lambda **k: (started.append(1), real(**k))[1])
    state = persona_dir / "kindled_link" / "relationship_cadence.json"
    model = _Model(_UNCHANGED)
    cli_throttle.mark_interactive_active()
    link_tick(model, 0)
    link_tick(model, 1)
    assert started == [] and not state.exists()
    cli_throttle.reset()
    link_tick(model, 2)
    link_tick(model, 3)
    assert len(started) == len(model.prompts) == 1
    assert json.loads(state.read_text(encoding="utf-8"))["last_run"] == (_T0 + timedelta(minutes=10)).isoformat()


def test_every_paired_peer_gets_its_daily_reflection(persona_dir, link_tick):
    """#927: the first peer's reflection used to count for all of them."""
    from brain.kindled_link.store import KindledLinkStore, kindled_db_path

    store = KindledLinkStore(kindled_db_path(persona_dir))
    store.upsert_peer(
        peer_id="kid_b", identity_pub_hex="11" * 32, fingerprint="kid_b", consent_state="paired",
        relay_url="https://relay.test", relay_mailbox="mbx_b", now=_T0,
    )
    store.close()
    model = _Model(_UNCHANGED)
    calls: list[int] = []
    for n in (0, 1, 24 * 12):  # the link ticks every 5 minutes
        link_tick(model, n)
        calls.append(len(model.prompts))
    assert calls == [2, 2, 4]


def test_link_reflection_that_loses_the_slot_after_the_check_stays_due(persona_dir, link_tick, slot_lost_after_the_check):
    state = persona_dir / "kindled_link" / "relationship_cadence.json"
    model = _Model(_UNCHANGED)
    link_tick(model, 0)
    assert not state.exists()
    slot_lost_after_the_check()
    link_tick(model, 1)
    assert len(model.prompts) == 1 and state.exists()


@pytest.mark.no_base_failure(reason="guards the back-off the fix must not lose: a failing call is not retried every tick")
@pytest.mark.parametrize("reply", [RuntimeError("429"), cli_throttle.ThrottleDeferred("login expired"), "not json"])
def test_a_failed_link_reflection_still_waits_a_day(link_tick, reply):
    model = _Model(reply)
    for n in range(3):
        link_tick(model, n)
    assert len(model.prompts) == 1


@pytest.mark.no_base_failure(reason="guards what must not change: no provider, or no calls left today, waits a day too")
@pytest.mark.parametrize("why", ["no provider", "day cap"])
def test_a_link_reflection_that_cannot_call_a_model_still_waits_a_day(persona_dir, link_tick, monkeypatch, why):
    model = None if why == "no provider" else _Model(_UNCHANGED)
    if why == "day cap":
        monkeypatch.setattr("brain.dev_constants.KINDLED_LINK_DAILY_PROVIDER_CAP", 0)
    link_tick(model, 0)
    link_tick(model, 1)
    state = json.loads((persona_dir / "kindled_link" / "relationship_cadence.json").read_text(encoding="utf-8"))
    assert state["last_run"] == _T0.isoformat()
    assert model is None or model.prompts == []
