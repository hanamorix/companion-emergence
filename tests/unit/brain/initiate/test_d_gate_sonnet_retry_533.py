"""#533: the D gate's retry runs on the background-writing model (Sonnet by default) and its rows say which model.

Spec: docs/source-spec/2026-11-28-533-d-gate-sonnet-retry-spec.md (sheet lines S6-S20). Every test runs one real
`run_initiate_review_tick` (and so the real `reflection.run`) on a temp persona. Only `build_tier_provider` is faked,
with a distinct fake per tier, and composing is recorded instead of run.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime

import pytest

_NOW = datetime(2026, 11, 28, 9, 30, tzinfo=UTC)


class _Fake:
    """A provider for one tier: answers each D call with the next canned reply (or raises it), and records the call."""

    def __init__(self, label: str, *replies) -> None:
        self._model = label
        self.replies = list(replies)
        self.calls: list[tuple[str, str]] = []

    def generate(self, prompt: str, *, system: str | None = None) -> str:
        self.calls.append((prompt, system or ""))
        reply = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        if isinstance(reply, BaseException):
            raise reply
        return reply


def _decisions(*items: tuple[int, str, str]) -> str:
    return json.dumps(
        {"decisions": [{"candidate_index": i, "decision": d, "reason": f"r{i}", "confidence": c} for i, d, c in items]}
    )


def _tick(tmp_path, monkeypatch, gate: _Fake, retry: _Fake, n: int = 2, slot_held: list | None = None):
    """Queue n candidates and run one real review tick; return (persona, candidate ids, composed ids)."""
    from brain.bridge.model_tier import TIER_BACKGROUND_GENERATIVE, TIER_BACKGROUND_HOUSEKEEPING
    from brain.initiate.emit import emit_initiate_candidate, read_candidates
    from brain.initiate.review import run_initiate_review_tick
    from brain.initiate.schemas import SemanticContext

    persona = tmp_path / "persona"
    for i in range(n):
        emit_initiate_candidate(
            persona, kind="message", source="dream", source_id=f"d{i + 1}", semantic_context=SemanticContext(), now=_NOW
        )
    ids = [c.candidate_id for c in read_candidates(persona)]
    composed: list[str] = []
    fakes = {TIER_BACKGROUND_HOUSEKEEPING: gate, TIER_BACKGROUND_GENERATIVE: retry}
    monkeypatch.setattr("brain.bridge.model_tier.build_tier_provider", lambda _pd, tier: fakes[tier])

    def compose(_pd, candidate, **_k):
        from brain.bridge import cli_throttle

        if slot_held is not None:
            slot_held.append(cli_throttle._inflight_background > 0)
        composed.append(candidate.candidate_id)

    monkeypatch.setattr("brain.initiate.review._process_one_candidate", compose)
    run_initiate_review_tick(persona, provider=object(), voice_template="", cap_per_tick=3, now=_NOW)
    return persona, ids, composed


def _d_rows(persona) -> list[dict]:
    path = persona / "initiate_d_calls.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def test_r1_an_unsure_first_reply_is_retried_once_on_the_generative_tier(tmp_path, monkeypatch) -> None:
    gate = _Fake("gate-haiku", _decisions((1, "promote", "low"), (2, "filter", "high")))
    retry = _Fake("retry-sonnet", _decisions((1, "promote", "high"), (2, "filter", "high")))
    persona, ids, composed = _tick(tmp_path, monkeypatch, gate, retry)
    assert len(gate.calls) == 1 and retry.calls == gate.calls  # once, with the same system and user text
    (row,) = _d_rows(persona)
    assert (row["model_tier_used"], row["model"]) == ("sonnet", "retry-sonnet")
    assert composed == [ids[0]]  # the retry's decisions are the ones applied


def test_r2_a_malformed_first_reply_is_retried_once_on_the_generative_tier(tmp_path, monkeypatch) -> None:
    gate = _Fake("gate-haiku", "not json at all")
    retry = _Fake("retry-sonnet", _decisions((1, "filter", "high"), (2, "promote", "high")))
    persona, ids, composed = _tick(tmp_path, monkeypatch, gate, retry)
    assert len(gate.calls) == 1 and retry.calls == gate.calls
    (row,) = _d_rows(persona)
    assert (row["model_tier_used"], row["model"], row["failure_type"]) == ("sonnet", "retry-sonnet", None)
    assert composed == [ids[1]]


_UNSURE = _decisions((1, "promote", "low"), (2, "filter", "high"))


@pytest.mark.parametrize(
    ("gate_reply", "retry_reply", "want"),
    [
        (TimeoutError("slow"), "unused", ("haiku", "timeout", "gate-haiku")),
        (RuntimeError("rate limit reached"), "unused", ("haiku", "rate_limit", "gate-haiku")),
        (RuntimeError("boom"), "unused", ("haiku", "provider_error", "gate-haiku")),
        (_UNSURE, TimeoutError("slow"), ("sonnet", "timeout", "retry-sonnet")),
        (_UNSURE, RuntimeError("boom"), ("sonnet", "provider_error", "retry-sonnet")),
        (_UNSURE, "still not json", ("sonnet", "malformed_json", "retry-sonnet")),
    ],
)
def test_r4_every_row_records_the_model_that_made_its_call(tmp_path, monkeypatch, gate_reply, retry_reply, want) -> None:
    persona, _ids, _composed = _tick(tmp_path, monkeypatch, _Fake("gate-haiku", gate_reply), _Fake("retry-sonnet", retry_reply))
    (row,) = _d_rows(persona)
    assert (row["model_tier_used"], row["failure_type"], row["model"]) == want


def test_r4_both_unsure_writes_a_sonnet_row_and_filters_with_the_existing_reason(tmp_path, monkeypatch) -> None:
    persona, ids, composed = _tick(tmp_path, monkeypatch, _Fake("gate-haiku", _UNSURE), _Fake("retry-sonnet", _UNSURE))
    (row,) = _d_rows(persona)
    assert (row["model_tier_used"], row["failure_type"], row["model"]) == ("sonnet", "both_low_confidence", "retry-sonnet")
    draft = (persona / "draft_space.md").read_text(encoding="utf-8")
    assert ids[0] in draft and "both my fast and slow voice were uncertain" in draft
    assert composed == []


def test_r12_a_rate_limited_retry_keeps_todays_rule(tmp_path, monkeypatch) -> None:
    from brain.initiate.emit import read_candidates

    persona, ids, composed = _tick(
        tmp_path, monkeypatch, _Fake("gate-haiku", _UNSURE), _Fake("retry-sonnet", RuntimeError("sonnet limit reached"))
    )
    (row,) = _d_rows(persona)
    assert (row["model_tier_used"], row["failure_type"], row["model"]) == ("sonnet", "rate_limit", "retry-sonnet")
    draft = (persona / "draft_space.md").read_text(encoding="utf-8")
    assert all(i in draft for i in ids) and read_candidates(persona) == [] and composed == []


def test_r5_a_deferred_retry_writes_no_row_and_keeps_the_queue(tmp_path, monkeypatch) -> None:
    from brain.bridge.cli_throttle import ThrottleDeferred
    from brain.initiate.emit import read_candidates

    persona, ids, composed = _tick(
        tmp_path, monkeypatch, _Fake("gate-haiku", _UNSURE), _Fake("retry-sonnet", ThrottleDeferred("busy"))
    )
    assert _d_rows(persona) == [] and composed == []
    assert [c.candidate_id for c in read_candidates(persona)] == ids


def test_r6_an_older_row_reads_back_with_no_model_and_a_new_row_always_writes_it() -> None:
    from brain.initiate.d_call_schema import DCallRow

    old = {
        "d_call_id": "dc_x", "ts": _NOW.isoformat(), "tick_id": "t", "model_tier_used": "haiku", "candidates_in": 1,
        "promoted_out": 1, "filtered_out": 0, "latency_ms": 0, "tokens_input": 0, "tokens_output": 0,
    }
    row = DCallRow.from_dict(old)
    assert row.model is None
    assert row.to_dict()["model"] is None and "model" in json.loads(row.to_jsonl())


def test_r14_a_label_that_is_not_a_string_is_written_as_null(tmp_path, monkeypatch) -> None:
    from unittest.mock import MagicMock

    gate = MagicMock()
    gate.generate.return_value = _decisions((1, "promote", "high"), (2, "filter", "high"))  # a reply string; the label is a mock
    persona, _ids, _composed = _tick(tmp_path, monkeypatch, gate, _Fake("retry-sonnet", "unused"))
    (row,) = _d_rows(persona)
    assert (row["model_tier_used"], row["model"]) == ("haiku", None)


class _SlotFake(_Fake):
    """A _Fake that also records whether the tick's background slot is held when it is called."""

    def __init__(self, *a) -> None:
        super().__init__(*a)
        self.slot_held: list[bool] = []

    def generate(self, prompt: str, *, system: str | None = None) -> str:
        from brain.bridge import cli_throttle

        self.slot_held.append(cli_throttle._inflight_background > 0)
        return super().generate(prompt, system=system)


def _count_slots(monkeypatch) -> list[int]:
    """Spy on the real background_slot: count the times it is entered."""
    from brain.bridge import cli_throttle

    entered: list[int] = []
    real = cli_throttle.background_slot

    def spy(*a, **k):
        entered.append(1)
        return real(*a, **k)

    monkeypatch.setattr(cli_throttle, "background_slot", spy)
    return entered


def test_r7_the_gate_and_the_retry_run_inside_the_ticks_one_slot(tmp_path, monkeypatch) -> None:
    entered = _count_slots(monkeypatch)
    gate, retry = _SlotFake("gate-haiku", _UNSURE), _SlotFake("retry-sonnet", _decisions((1, "promote", "high")))
    held: list[bool] = []
    _persona, ids, composed = _tick(tmp_path, monkeypatch, gate, retry, slot_held=held)
    assert gate.slot_held == [True] and retry.slot_held == [True] and held == [True, True]
    assert composed == [ids[0], ids[1]] and len(entered) == 1  # one slot for the whole tick, compose included


def test_r7_a_busy_slot_makes_no_d_call_and_writes_nothing(tmp_path, monkeypatch) -> None:
    from brain.bridge import cli_throttle
    from brain.initiate.emit import read_candidates

    gate, retry = _Fake("gate-haiku", _UNSURE), _Fake("retry-sonnet", _UNSURE)
    assert cli_throttle.acquire_background()  # another background job holds the only slot (the real semaphore)
    try:
        persona, ids, composed = _tick(tmp_path, monkeypatch, gate, retry)
    finally:
        cli_throttle.release_background()
    assert gate.calls == [] and retry.calls == [] and composed == []
    assert _d_rows(persona) == [] and not (persona / "draft_space.md").exists()
    assert [c.candidate_id for c in read_candidates(persona)] == ids


def _seed_failures(persona, n: int) -> None:
    """n earlier provider_error rows in the last hour, so the tick's own failure makes n + 1 in a row."""
    from brain.initiate.audit import append_d_call_row
    from brain.initiate.d_call_schema import DCallRow, make_d_call_id

    persona.mkdir(parents=True, exist_ok=True)
    for _ in range(n):
        append_d_call_row(persona, DCallRow(
            d_call_id=make_d_call_id(_NOW), ts=_NOW.isoformat(), tick_id="t_earlier", model_tier_used="haiku",
            candidates_in=2, promoted_out=0, filtered_out=0, latency_ms=0, tokens_input=0, tokens_output=0,
            failure_type="provider_error",
        ))


def test_r7_the_three_failure_promote_all_composes_inside_the_one_slot(tmp_path, monkeypatch) -> None:
    entered = _count_slots(monkeypatch)
    _seed_failures(tmp_path / "persona", 2)
    held: list[bool] = []
    _persona, ids, composed = _tick(
        tmp_path, monkeypatch, _Fake("gate-haiku", RuntimeError("boom")), _Fake("retry-sonnet", "x"), slot_held=held
    )
    assert composed == ids and len(entered) == 1 and held == [True, True]  # composed while the slot is held


@pytest.mark.no_base_failure(reason="#533 regression guard: the empty-queue return and the two earlier ticks already came first; the new slot must not move them")
def test_r8_an_empty_queue_takes_no_slot_and_the_two_earlier_ticks_still_run_first(tmp_path, monkeypatch) -> None:
    from brain.bridge import cli_throttle
    from brain.initiate.review import run_initiate_review_tick

    order: list[str] = []
    real_slot = cli_throttle.background_slot
    monkeypatch.setattr(cli_throttle, "background_slot", lambda *a, **k: (order.append("slot"), real_slot(*a, **k))[1])
    monkeypatch.setattr("brain.initiate.review.run_calibration_closer_tick", lambda *a, **k: order.append("calibration"))
    monkeypatch.setattr("brain.initiate.review.run_resonance_tick", lambda *a, **k: order.append("resonance"))
    monkeypatch.setattr("brain.bridge.model_tier.build_tier_provider", lambda *a, **k: order.append("build"))
    persona = tmp_path / "persona"
    persona.mkdir()
    run_initiate_review_tick(persona, provider=object(), voice_template="", cap_per_tick=3, now=_NOW)
    assert order == ["calibration", "resonance"]
    # with a queued candidate the same two run before the slot is taken
    order.clear()
    _tick(tmp_path / "second", monkeypatch, _Fake("gate-haiku", _decisions((1, "promote", "high"))), _Fake("r", "x"), n=1)
    assert order[:3] == ["calibration", "resonance", "slot"]


class _ChatStartsFake(_Fake):
    """A gate provider during whose call the user starts chatting."""

    def generate(self, prompt: str, *, system: str | None = None) -> str:
        from brain.bridge import cli_throttle

        cli_throttle.note_user_message()
        return super().generate(prompt, system=system)


def _r13(tmp_path, monkeypatch, path) -> None:
    from brain.initiate.emit import read_candidates

    if path == "compose_loop":
        gate = _ChatStartsFake("gate-haiku", _decisions((1, "promote", "high"), (2, "promote", "high")))
    else:
        _seed_failures(tmp_path / "persona", 2)
        gate = _ChatStartsFake("gate-haiku", RuntimeError("boom"))
    persona, ids, composed = _tick(tmp_path, monkeypatch, gate, _Fake("retry-sonnet", "x"))
    assert composed == []
    assert [c.candidate_id for c in read_candidates(persona)] == ids  # promoted candidates stay queued
    assert len(_d_rows(persona)) == (1 if path == "compose_loop" else 3)  # the tick's own D row is written


def test_r13_chat_that_starts_during_d_stops_the_three_failure_promote_all(tmp_path, monkeypatch) -> None:
    _r13(tmp_path, monkeypatch, "three_failure_promote_all")


@pytest.mark.no_base_failure(reason="#533 regression guard: before #533 the compose slot was taken after the filter demotes, so they ran during a chat; the moved slot must keep that")
def test_r13_the_pause_comes_after_the_filter_demotes(tmp_path, monkeypatch) -> None:
    """S20 stops composing only: a filter decision made in the same tick still goes to draft space."""
    from brain.initiate.emit import read_candidates

    gate = _ChatStartsFake("gate-haiku", _decisions((1, "filter", "high"), (2, "promote", "high")))
    persona, ids, composed = _tick(tmp_path, monkeypatch, gate, _Fake("retry-sonnet", "x"))
    assert composed == []
    assert ids[0] in (persona / "draft_space.md").read_text(encoding="utf-8")
    assert [c.candidate_id for c in read_candidates(persona)] == [ids[1]]


@pytest.mark.no_base_failure(reason="#533 regression guard: before #533 the compose loop's own slot already yielded to chat; the one slot must keep that")
def test_r13_chat_that_starts_during_d_stops_the_compose_loop(tmp_path, monkeypatch) -> None:
    _r13(tmp_path, monkeypatch, "compose_loop")


def test_r9_the_docstrings_say_what_the_retry_runs_on() -> None:
    from brain.initiate import reflection, review

    module = " ".join((reflection.__doc__ or "").split())
    assert "escalates to the background-writing model (Sonnet by default)" in module
    assert "Sonnet 4.6" not in module and "Haiku 4.5" not in module
    run_doc = " ".join((reflection.run.__doc__ or "").split())
    assert "re-call on Sonnet" not in run_doc and "background-writing model" in run_doc
    sonnet_doc = " ".join((review._make_sonnet_call.__doc__ or "").split())
    assert "generative tier" in sonnet_doc
    for stale in ("identical to _make_haiku_call", "Both wrappers call provider.generate() identically",
                  "future versions may inject separate provider instances per tier"):
        assert stale not in sonnet_doc, stale


def test_r3_a_clean_first_reply_makes_no_retry(tmp_path, monkeypatch) -> None:
    gate = _Fake("gate-haiku", _decisions((1, "promote", "high"), (2, "filter", "medium")))
    retry = _Fake("retry-sonnet", "unused")
    persona, ids, composed = _tick(tmp_path, monkeypatch, gate, retry)
    assert len(gate.calls) == 1 and retry.calls == []
    (row,) = _d_rows(persona)
    assert (row["model_tier_used"], row["model"]) == ("haiku", "gate-haiku")
    assert composed == [ids[0]]
