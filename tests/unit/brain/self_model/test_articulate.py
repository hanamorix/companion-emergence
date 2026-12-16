"""Tests for brain/self_model/articulate.py — budgeted+throttled Haiku gap articulation.

R-D1: daily budget exhausted → None, no provider call.
Fail-soft: provider raises → None, no exception propagated.
Threshold gate: gap below _GAP_THRESHOLD → None, no provider call.
Routing: build_self_model_provider builds the self-model-articulate job's provider (haiku by default) regardless of
  the persona's configured chat model, mirroring brain/chat/compaction.py's
  build_compaction_provider. The usage log's model= must reflect the model the
  provider actually used, not a disconnected hardcoded label (was: model="haiku"
  hardcoded at articulate.py:162 even when a mis-routed provider ran something
  else entirely).

Throttle-denial fix (self-model-note-null-fix): the note went silently null on
every tick since PR #151 because cli_throttle.background_slot()'s 300s idle bar
was essentially never met on a chatty persona. articulate() raises
cli_throttle.ThrottleDeferred on denial instead of silently returning None —
see C1/C2/C3/C5 below. ram-spike-fix INC-6 (C4) later retired the short
(30s, tunable) per-caller idle window this module originally requested —
articulate() now shares the single registered chat.idle_lull_seconds lull
(default 600s) with every other background/cadence caller, same as every
other former min_idle override. The zero-side-effects invariant (C9: a denied
attempt must cost nothing) lives in brain/bridge/supervisor.py's pre-flight
peek, tested in test_supervisor_self_model.py, not here — this file only
covers articulate()'s own contract (the authoritative real-acquire fallback).
"""
from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path

import pytest

from brain.bridge import cli_throttle
from brain.bridge.provider import ClaudeCliProvider
from brain.self_model.articulate import (
    _DAILY_ARTICULATE_BUDGET,
    _GAP_THRESHOLD,
    articulate,
    build_self_model_provider,
)
from brain.self_model.gap import Gap
from tests.home_support import home_is_tmp_path  # noqa: F401  (a fixture, used by name)

pytestmark = pytest.mark.usefixtures("home_is_tmp_path")  # a heal applies 5.1's root order: the test's files are under the data home


def _gap(magnitude: float) -> Gap:
    return Gap(
        per_channel={"grief": magnitude},
        magnitude=magnitude,
        unnamed_pressure=0.0,
    )


class _CountingProvider:
    """Minimal provider stub that counts generate() calls."""

    def __init__(self, *, raises: bool = False, response: str = "I notice a weight I haven't named.") -> None:
        self.calls: list[tuple[str, str | None]] = []
        self._raises = raises
        self._response = response

    def generate(self, prompt: str, *, system: str | None = None) -> str:
        self.calls.append((prompt, system))
        if self._raises:
            raise RuntimeError("provider failure")
        return self._response

    def name(self) -> str:
        return "counting-fake"


def test_below_threshold_returns_none_no_provider_call(tmp_path):
    """Gap below _GAP_THRESHOLD → None, provider is NOT called."""
    provider = _CountingProvider()
    gap = _gap(magnitude=_GAP_THRESHOLD - 0.01)
    result = articulate(gap, provider=provider, persona_dir=tmp_path)
    assert result is None
    assert len(provider.calls) == 0


def test_above_threshold_calls_provider_returns_note(tmp_path):
    """Gap above _GAP_THRESHOLD → exactly one provider call, returns the note string."""
    provider = _CountingProvider(response="I notice a weight I haven't named.")
    gap = _gap(magnitude=_GAP_THRESHOLD + 0.1)
    result = articulate(gap, provider=provider, persona_dir=tmp_path)
    assert result == "I notice a weight I haven't named."
    assert len(provider.calls) == 1


def test_provider_raises_returns_none_fail_soft(tmp_path):
    """Provider failure → None returned, no exception propagated (fail-soft)."""
    provider = _CountingProvider(raises=True)
    gap = _gap(magnitude=_GAP_THRESHOLD + 0.5)
    result = articulate(gap, provider=provider, persona_dir=tmp_path)
    assert result is None
    # The provider was reached (one call attempted before it raised)
    assert len(provider.calls) == 1


def _exhaust_budget(persona_dir: Path, *, cap: int) -> None:
    """Pre-fill the budget file so zero calls remain today."""
    today = datetime.now().astimezone().strftime("%Y-%m-%d")
    path = persona_dir / "self_model" / "daily_articulate_budget.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"date": today, "count": cap}))


def test_daily_budget_exhausted_returns_none_no_call(tmp_path):
    """R-D1: budget at cap → None, provider NOT called."""
    _exhaust_budget(tmp_path, cap=_DAILY_ARTICULATE_BUDGET)
    provider = _CountingProvider()
    gap = _gap(magnitude=_GAP_THRESHOLD + 0.5)
    result = articulate(gap, provider=provider, persona_dir=tmp_path)
    assert result is None
    assert len(provider.calls) == 0


def test_corrupt_budget_file_still_allows_call(tmp_path):
    """Corrupt budget file → fail-safe-permissive: call is allowed (infra error ≠ deny)."""
    budget_path = tmp_path / "self_model" / "daily_articulate_budget.json"
    budget_path.parent.mkdir(parents=True, exist_ok=True)
    budget_path.write_text("NOT VALID JSON {{{{")
    provider = _CountingProvider(response="Something shifts.")
    gap = _gap(magnitude=_GAP_THRESHOLD + 0.5)
    result = articulate(gap, provider=provider, persona_dir=tmp_path)
    assert result == "Something shifts."
    assert len(provider.calls) == 1


# ---------------------------------------------------------------------------
# Routing regression: the articulate note must run the self-model-articulate
# job's model (haiku by default), not whatever provider/model the caller happens
# to be threading through (the persona chat provider) — and the usage log must
# record the model that actually ran.
# ---------------------------------------------------------------------------


def test_build_self_model_provider_forces_haiku_regardless_of_chat_model(tmp_path):
    """build_self_model_provider builds the self-model-articulate JOB's provider ("haiku" by
    default) even when the install's chat model is something else (here Opus) — this is a
    cheap housekeeping call, not a chat reply, and must not inherit the chat model."""
    from brain.bridge.model_tier import (
        TIER_INTERACTIVE_CHAT,
        TIER_SELF_MODEL_ARTICULATE,
        set_job_models,
    )

    (tmp_path / "persona_config.json").write_text(
        json.dumps({"provider": "claude-cli", "searcher": "noop"})
    )
    set_job_models({TIER_INTERACTIVE_CHAT: "opus"})
    provider = build_self_model_provider(tmp_path)
    assert isinstance(provider, ClaudeCliProvider)
    assert provider._tier == TIER_SELF_MODEL_ARTICULATE  # noqa: SLF001
    assert provider._cli_model() == "haiku"  # noqa: SLF001 — NOT the chat model


class _ModelledProvider:
    """Provider stub that, unlike _CountingProvider, exposes ._model — the
    attribute real providers (ClaudeCliProvider/OllamaProvider) set, so the
    usage-log label can be derived from it."""

    def __init__(self, model: str, *, response: str = "Something shifts.") -> None:
        self._model = model
        self._response = response
        self.calls: list[tuple[str, str | None]] = []

    def generate(self, prompt: str, *, system: str | None = None) -> str:
        self.calls.append((prompt, system))
        return self._response

    def name(self) -> str:
        return f"claude-cli:{self._model}"


def _read_usage_rows(persona_dir: Path) -> list[dict]:
    path = persona_dir / "chat_usage.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def test_usage_log_derives_model_from_provider_not_hardcoded(tmp_path):
    """The usage log's model= must reflect the model the provider actually
    used. Proven by passing a provider whose ._model is deliberately NOT
    "haiku" and confirming the log records THAT value — a hardcoded
    model="haiku" label (the pre-fix bug) would fail this."""
    provider = _ModelledProvider("sonnet")  # deliberately not haiku
    gap = _gap(magnitude=_GAP_THRESHOLD + 0.5)
    result = articulate(gap, provider=provider, persona_dir=tmp_path)
    assert result == "Something shifts."

    rows = _read_usage_rows(tmp_path)
    assert rows, "expected a usage row to be logged"
    assert rows[-1]["call_type"] == "self_model_articulate"
    assert rows[-1]["model"] == "sonnet"


def test_usage_log_records_haiku_when_correctly_routed(tmp_path):
    """End-to-end shape of the fix: a provider built via
    build_self_model_provider (running "haiku") logs "haiku"."""
    provider = _ModelledProvider("haiku")
    gap = _gap(magnitude=_GAP_THRESHOLD + 0.5)
    articulate(gap, provider=provider, persona_dir=tmp_path)

    rows = _read_usage_rows(tmp_path)
    assert rows[-1]["model"] == "haiku"


def test_usage_log_falls_back_to_self_model_constant_without_model_attr(tmp_path):
    """A provider with no ._model (e.g. FakeProvider in tests) falls back to
    the self-model-articulate job's model rather than an unrelated hardcoded string."""
    provider = _CountingProvider(response="Something shifts.")
    gap = _gap(magnitude=_GAP_THRESHOLD + 0.5)
    articulate(gap, provider=provider, persona_dir=tmp_path)

    rows = _read_usage_rows(tmp_path)
    from brain.bridge.model_tier import TIER_SELF_MODEL_ARTICULATE, model_for_tier

    assert rows[-1]["model"] == model_for_tier(TIER_SELF_MODEL_ARTICULATE)


# ---------------------------------------------------------------------------
# Throttle-denial fix (self-model-note-null-fix, C1/C2/C3/C5) — the note went
# silently null on every tick since PR #151 because the 300s idle bar was
# essentially never met. articulate() now uses a short idle window and raises
# ThrottleDeferred (not a silent None) on denial.
# ---------------------------------------------------------------------------


def _read_error_rows(persona_dir: Path) -> list[dict]:
    path = persona_dir / "self_model_articulate_errors.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def test_throttle_denied_raises_threedeferred_and_logs(tmp_path):
    """C1: when the throttle denies the slot (chat too recently active for the
    shared lull), articulate() raises cli_throttle.ThrottleDeferred
    — NOT a silent None, the pre-fix behavior that made this bug invisible —
    and logs a self_model_articulate_deferred record. Oracle (H6): pre-fix
    code (background_slot() + `return None`) would return None here and write
    no jsonl row at all; this test would fail against that shape."""
    cli_throttle.mark_interactive_active()  # chat "just happened" — idle ~0s
    provider = _CountingProvider()
    gap = _gap(magnitude=_GAP_THRESHOLD + 0.5)

    with pytest.raises(cli_throttle.ThrottleDeferred):
        articulate(gap, provider=provider, persona_dir=tmp_path)

    assert len(provider.calls) == 0, "provider must not be called when the slot is denied"
    rows = _read_error_rows(tmp_path)
    assert len(rows) == 1
    assert rows[0]["kind"] == "self_model_articulate_deferred"


def test_provider_exception_logs_error_jsonl(tmp_path):
    """C2: a provider exception (the rarer secondary failure — slot IS
    acquired, provider.generate() itself raises) is logged with
    kind == self_model_articulate_failed and the exception message, and
    articulate() still returns None (fail-soft, unchanged)."""
    provider = _CountingProvider(raises=True)
    gap = _gap(magnitude=_GAP_THRESHOLD + 0.5)

    result = articulate(gap, provider=provider, persona_dir=tmp_path)

    assert result is None
    rows = _read_error_rows(tmp_path)
    assert len(rows) == 1
    assert rows[0]["kind"] == "self_model_articulate_failed"
    assert "provider failure" in rows[0]["error"]


def test_error_sink_write_failure_does_not_mask_denial(tmp_path, monkeypatch):
    """C3: if the error-sink write itself fails, articulate() still raises
    ThrottleDeferred on a throttle denial (not swallowed into a silent
    None), and no ADDITIONAL exception from the failed log write escapes."""
    import brain.self_model.articulate as articulate_mod

    def _boom(*_a, **_k):
        raise OSError("disk full")

    monkeypatch.setattr(articulate_mod, "_now_iso", _boom)
    cli_throttle.mark_interactive_active()
    provider = _CountingProvider()
    gap = _gap(magnitude=_GAP_THRESHOLD + 0.5)

    with pytest.raises(cli_throttle.ThrottleDeferred):
        articulate(gap, provider=provider, persona_dir=tmp_path)
    # No jsonl row — the write failed — but critically no OTHER exception
    # (e.g. OSError) escaped either; only ThrottleDeferred was raised.
    assert not (tmp_path / "self_model_articulate_errors.jsonl").exists()


def test_error_sink_write_failure_does_not_mask_provider_exception(tmp_path, monkeypatch):
    """C3: same guarantee on the provider-exception path — articulate()
    still returns None cleanly even if the error-sink write itself fails."""
    import brain.self_model.articulate as articulate_mod

    def _boom(*_a, **_k):
        raise OSError("disk full")

    monkeypatch.setattr(articulate_mod, "_now_iso", _boom)
    provider = _CountingProvider(raises=True)
    gap = _gap(magnitude=_GAP_THRESHOLD + 0.5)

    result = articulate(gap, provider=provider, persona_dir=tmp_path)

    assert result is None
    assert not (tmp_path / "self_model_articulate_errors.jsonl").exists()


def _record_sleeps_of_this_thread(monkeypatch) -> list[float]:
    """Patch ``time.sleep`` so the calling thread's sleeps are recorded (and skipped), and every OTHER thread's sleep is the real one.

    ``time.sleep`` is a process-wide attribute: patching it for everyone made this test count the sleeps of any unrelated thread that
    happened to be alive (CI, python windows-latest, once: 17789 sleeps of 0.2 s from a thread left over from another test, which also
    spun because its sleeps no longer slept). What the test means is that ARTICULATE, running on this thread, does not sleep.
    """
    import threading

    mine = threading.get_ident()
    real_sleep = time.sleep
    calls: list[float] = []

    def sleep(seconds: float) -> None:
        if threading.get_ident() == mine:
            calls.append(seconds)
        else:
            real_sleep(seconds)

    monkeypatch.setattr(time, "sleep", sleep)
    return calls


def test_single_attempt_no_sleep_on_denial(tmp_path, monkeypatch):
    """C5(i): denial is a SINGLE non-blocking check — no retry loop, no
    time.sleep anywhere. This is the direct regression test for the gate-3
    re-run-2 MAJOR (a sleep-based retry blocked the supervisor's single
    execution thread for up to ~45s roughly every 6h)."""
    calls = _record_sleeps_of_this_thread(monkeypatch)
    time.sleep(0)  # control: the recorder sees this thread's own sleeps (and skips them), so the empty-list assertion below can fail
    assert calls == [0]
    calls.clear()
    cli_throttle.mark_interactive_active()
    provider = _CountingProvider()
    gap = _gap(magnitude=_GAP_THRESHOLD + 0.5)

    with pytest.raises(cli_throttle.ThrottleDeferred):
        articulate(gap, provider=provider, persona_dir=tmp_path)

    assert calls == [], "articulate() must never sleep — the retry lives in the caller's cadence"
    assert provider.calls == []  # the denied call never reached the provider


def test_grant_calls_release_background_exactly_once(tmp_path, monkeypatch):
    """C5(ii): on a granted attempt, release_background() runs exactly once,
    after provider.generate() returns (success case)."""
    released: list[bool] = []
    original_release = cli_throttle.release_background

    def _tracking_release():
        released.append(True)
        original_release()

    monkeypatch.setattr(cli_throttle, "release_background", _tracking_release)
    provider = _CountingProvider(response="Something shifts.")
    gap = _gap(magnitude=_GAP_THRESHOLD + 0.5)

    result = articulate(gap, provider=provider, persona_dir=tmp_path)

    assert result == "Something shifts."
    assert len(released) == 1


def test_articulate_shares_the_one_lull_not_its_own_min_idle(tmp_path):
    """ram-spike-fix INC-6 (C4): articulate() no longer has its own shorter
    min_idle window — it shares the single registered chat.idle_lull_seconds
    lull with every other background/cadence caller. Superseded test:
    test_articulate_min_idle_seconds_is_public_and_matches_tunable_default
    (asserted the now-removed 30.0s override existed)."""
    assert not hasattr(
        __import__("brain.self_model.articulate", fromlist=["articulate_min_idle_seconds"]),
        "articulate_min_idle_seconds",
    )


# ── B2 phase B: each channel's direction label in the prompt ─────────────────


def test_prompt_carries_each_channels_direction_when_present(tmp_path):
    provider = _CountingProvider()
    gap = Gap(
        per_channel={"grief": 1.5, "joy": -1.0, "calm": 0.0},
        magnitude=2.5,
        unnamed_pressure=0.0,
        directions={"grief": 1, "joy": -1},
    )
    articulate(gap, provider=provider, persona_dir=tmp_path)
    prompt = provider.calls[0][0]
    assert "calm: +0.00," in prompt or "calm: +0.00." in prompt  # no direction for calm: no label
    assert "grief: +1.50 (rising)" in prompt
    assert "joy: -1.00 (fading)" in prompt


@pytest.mark.no_base_failure(reason="pins that an empty directions map leaves today's articulation text unchanged")
def test_prompt_is_todays_text_when_directions_is_empty(tmp_path):
    provider = _CountingProvider()
    gap = Gap(per_channel={"grief": 1.5, "joy": -1.0}, magnitude=2.5, unnamed_pressure=0.0)
    articulate(gap, provider=provider, persona_dir=tmp_path)
    prompt = provider.calls[0][0]
    assert "grief: +1.50, joy: -1.00. Unnamed pressure: 0.00" in prompt
    assert "rising" not in prompt and "fading" not in prompt
