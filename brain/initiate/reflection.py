"""D-reflection: editorial layer between candidate emission and composition.

Spec: the 2026-05-12 initiate D-reflection design, never committed and lost (#797).

Once per non-empty heartbeat tick, D reads queued candidates and decides
which (if any) deserve to flow to the three-prompt composition pipeline.
Filtered candidates demote to draft_space.md.

Model tier: the housekeeping model (Haiku by default); escalates to the
background-writing model (Sonnet by default) on low-confidence/parse-fail (#533). Failure modes are dispatched by type per spec §E.

No daily cap limits D's model calls: D keeps no count of its own, and
background model calls have no shared daily budget (#799).
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Literal

from brain import prompt_strings
from brain.chat.voice import read_own_voice
from brain.health.parse_failures import record_parse_failure
from brain.initiate.d_call_schema import DCallRow, make_d_call_id
from brain.initiate.draft import add_draft_block
from brain.initiate.schemas import InitiateCandidate
from brain.utils.llm_output import extract_json_object, whole_text

logger = logging.getLogger(__name__)


DecisionKind = Literal["promote", "filter"]
Confidence = Literal["high", "medium", "low"]


@dataclass(frozen=True)
class DDecision:
    candidate_index: int
    decision: DecisionKind
    reason: str
    confidence: Confidence


@dataclass(frozen=True)
class DReflectionResult:
    decisions: list[DDecision]
    tick_note: str | None


_DECISIONS = ("promote", "filter")
_CONFIDENCES = ("high", "medium", "low")


def _parse_decision(item: object) -> DDecision:
    """One decision item, checked against the reply format the D task states (#841). Raises ValueError on any mismatch.

    A missing field or one of the wrong type (an index that is not a plain int, a text field that is not a string, null
    included) and a decision or confidence outside the stated values are all malformed, so the caller takes its malformed
    path (the retry, then promote all). Values are compared without regard to case and stored in lower case.
    """
    if not isinstance(item, dict):
        raise ValueError("D decision item is not an object")
    missing = [k for k in ("candidate_index", "decision", "reason", "confidence") if k not in item]
    if missing:
        raise ValueError(f"D decision item lacks {', '.join(missing)}")
    index = item["candidate_index"]
    if type(index) is not int:  # a bool is an int subclass, a "2" or a 2.0 is not the stated format
        raise ValueError(f"D candidate_index is not an integer: {index!r}")
    for key in ("decision", "reason", "confidence"):
        if not isinstance(item[key], str):
            raise ValueError(f"D {key} is not a string: {item[key]!r}")
    decision = item["decision"].lower()
    confidence = item["confidence"].lower()
    if decision not in _DECISIONS:
        raise ValueError(f"D decision is not promote or filter: {item['decision']!r}")
    if confidence not in _CONFIDENCES:
        raise ValueError(f"D confidence is not high, medium or low: {item['confidence']!r}")
    return DDecision(candidate_index=index, decision=decision, reason=whole_text(item["reason"]), confidence=confidence)  # type: ignore[arg-type]


def parse_structured_response(raw: str) -> DReflectionResult:
    """Parse a structured-output JSON blob into a DReflectionResult.

    Tolerant of prose wrapping (model sometimes adds preamble). Raises
    ValueError if no parseable JSON object is found OR if the structure
    doesn't match the expected schema.
    """
    try:
        candidate = extract_json_object(raw)
    except ValueError as exc:
        raise ValueError(f"no JSON object found in D response: {exc}") from exc
    try:
        data = json.loads(candidate, strict=False)
    except json.JSONDecodeError as exc:
        raise ValueError(f"D response is not valid JSON: {exc}") from exc

    decisions_raw = data.get("decisions")
    if not isinstance(decisions_raw, list):
        raise ValueError("D response missing 'decisions' list")
    decisions: list[DDecision] = []
    for item in decisions_raw:
        decisions.append(_parse_decision(item))
    tick_note = data.get("tick_note")
    if tick_note is not None and not isinstance(tick_note, str):
        tick_note = None  # tolerate type drift on optional field
    return DReflectionResult(decisions=decisions, tick_note=tick_note)


# Text externalized to prompt_strings.toml [initiate.reflection] (issue #129 stage 1).
_TASK_FRAME_TEMPLATE = prompt_strings.register("initiate.reflection.task_frame_template")

# Text externalized to prompt_strings.toml [initiate.reflection] (issue #129 stage 2a).
_USER_MESSAGE_SEGMENTS = prompt_strings.register_segments("initiate.reflection.user_message_segments")


def build_system_message(
    *,
    companion_name: str,
    user_name: str,
    voice_template_path: Path,
    persona_dir: Path | None = None,
) -> str:
    """Assemble D's full system message.

    Layers:
    1. Optional calibration block (adaptive-D, v0.0.11) — prepended when
       persona_dir is provided AND d_mode.json says "adaptive".
    2. Static task frame (universal template, parameterized).
    3. Voice anchor (the brain's voice template, appended).

    persona_dir defaults to None for back-compat with older callers / tests
    that don't have a persona_dir in scope. Without it, the calibration
    block is skipped (equivalent to stateless mode).
    """
    # Import inside the function to avoid potential circular imports —
    # adaptive.py doesn't import reflection.py, but the test load order
    # can confuse things if this import is at module top.
    from brain.initiate.adaptive import build_calibration_block, load_d_mode

    calibration_prefix = ""
    if persona_dir is not None and load_d_mode(persona_dir) == "adaptive":
        calibration_prefix = build_calibration_block(persona_dir, user_name=user_name) + "\n"

    frame = _TASK_FRAME_TEMPLATE.format(
        companion_name=companion_name,
        user_name=user_name,
    )
    if not voice_template_path.exists():
        return calibration_prefix + frame
    try:
        voice = read_own_voice(voice_template_path.parent).rstrip()
    except OSError as exc:
        logger.warning("voice template read failed (%s); omitting anchor", exc)
        return calibration_prefix + frame
    if not voice:  # damaged with no valid copy: no anchor rather than the starter template
        return calibration_prefix + frame
    return f"{calibration_prefix}{frame}\n\n=== Your voice ===\n{voice}\n"


def build_user_message(
    *,
    user_name: str,
    now: datetime,
    outbound_recall_block: str,
    candidate_summaries: list[str],
) -> str:
    """Render D's per-tick user message from queue state.

    `candidate_summaries` is a list of pre-rendered candidate blocks
    (one per candidate). The caller is responsible for the rendering —
    this function just concatenates them with indexed headers.
    """
    now_local = now.astimezone()
    part_of_day = _part_of_day(now_local.hour)
    weekday = now_local.strftime("%A")
    indexed = "\n\n".join(f"[{i + 1}] {summary}" for i, summary in enumerate(candidate_summaries))
    seg = _USER_MESSAGE_SEGMENTS
    return (
        seg[0]
        + user_name
        + seg[1]
        + now_local.isoformat(timespec="minutes")
        + seg[2]
        + part_of_day
        + seg[3]
        + weekday
        + seg[4]
        + outbound_recall_block
        + seg[5]
        + indexed
        + seg[6]
    )


def _part_of_day(hour: int) -> str:
    if 5 <= hour < 12:
        return "morning"
    if 12 <= hour < 17:
        return "afternoon"
    if 17 <= hour < 21:
        return "evening"
    return "night"


class DTimeoutError(Exception):
    """Raised by an LLMCall when the request exceeds its time budget."""


class DProviderError(Exception):
    """Raised by an LLMCall on generic provider error (5xx, connection, etc.)."""


class DRateLimitError(Exception):
    """Raised by an LLMCall on rate-limit / quota rejection (HTTP 429)."""


# (raw_text, latency_ms, tokens_in, tokens_out)
LLMCall = Callable[..., tuple[str, int, int, int]]


@dataclass(frozen=True)
class ReflectionDeps:
    """Injected dependencies — keeps reflection.run testable without real LLMs."""

    companion_name: str
    user_name: str
    voice_template_path: Path
    outbound_recall_block: str
    haiku_call: LLMCall
    sonnet_call: LLMCall
    now: datetime
    tick_id: str
    # #364: where a malformed D reply is kept. None = log line only.
    persona_dir: Path | None = None
    # #533: the model labels of the first call's and the retry's providers, written on each row as `model`
    gate_model: str | None = None
    retry_model: str | None = None


def _render_candidate_summary(c: InitiateCandidate, *, now: datetime) -> str:
    """Render a single candidate for D's user message."""
    try:
        c_ts = datetime.fromisoformat(c.ts)
        age_min = max(0, int((now - c_ts).total_seconds() / 60))  # an impulse can be from a clock that ran ahead (#994)
        age_str = f"{age_min} min ago"
    except ValueError:
        age_str = "unknown"
    delta_sigma = c.emotional_snapshot.delta_sigma if c.emotional_snapshot is not None else 0.0
    meta = c.semantic_context.source_meta or {}
    meta_summary = ", ".join(f"{k}={v}" for k, v in meta.items()) or "—"
    linked = ", ".join(c.semantic_context.linked_memory_ids) or "—"
    return (
        f"source: {c.source}  ·  ts: {age_str}  ·  Δσ: {delta_sigma:.2f}\n"
        f"  semantic_context: linked_memory_ids={linked}; {meta_summary}\n"
        f"  fragment-of-self: (subject-extracted at composition time)"
    )


def run(
    candidates: list[InitiateCandidate],
    *,
    deps: ReflectionDeps,
) -> tuple[DReflectionResult, DCallRow]:
    """Execute one D-reflection tick over the given candidates.

    Escalation rules:
      - If the first (housekeeping-model) response fails to parse OR contains ANY
        decision with confidence "low", retry once on the background-writing model
        (deps.sonnet_call, Sonnet by default, #533). The retry's result is the one
        written; the first attempt is recorded in retry_count.
      - If the retry's response ALSO contains a low-confidence decision,
        force that candidate's decision to "filter" with an ambivalence
        reason (conservative default at the edge of D's judgment).
      - On DTimeoutError / DProviderError / DRateLimitError raised by an
        LLMCall, capture into DCallRow.failure_type with empty decisions;
        caller (see Task 14/15) handles passthrough-retry / draft-space-demote.
    """
    system = build_system_message(
        companion_name=deps.companion_name,
        user_name=deps.user_name,
        voice_template_path=deps.voice_template_path,
        persona_dir=deps.persona_dir,  # an adaptive persona's calibration block (#841)
    )
    user = build_user_message(
        user_name=deps.user_name,
        now=deps.now,
        outbound_recall_block=deps.outbound_recall_block,
        candidate_summaries=[_render_candidate_summary(c, now=deps.now) for c in candidates],
    )

    def _empty_call_row(
        *, failure_type: str, model: str | None, latency_ms: int = 0, model_tier: str = "haiku"
    ) -> DCallRow:
        return DCallRow(
            d_call_id=make_d_call_id(deps.now),
            ts=deps.now.isoformat(),
            tick_id=deps.tick_id,
            model_tier_used=model_tier,  # type: ignore[arg-type]
            candidates_in=len(candidates),
            promoted_out=0,
            filtered_out=0,
            latency_ms=latency_ms,
            tokens_input=0,
            tokens_output=0,
            failure_type=failure_type,  # type: ignore[arg-type]
            retry_count=0,
            tick_note=None,
            model=model,
        )

    # First attempt on Haiku.
    try:
        raw_h, latency_h, tin_h, tout_h = deps.haiku_call(system=system, user=user)
    except DTimeoutError:
        return DReflectionResult(decisions=[], tick_note=None), _empty_call_row(
            failure_type="timeout", model=deps.gate_model
        )
    except DRateLimitError:
        return DReflectionResult(decisions=[], tick_note=None), _empty_call_row(
            failure_type="rate_limit", model=deps.gate_model
        )
    except DProviderError:
        return DReflectionResult(decisions=[], tick_note=None), _empty_call_row(
            failure_type="provider_error", model=deps.gate_model
        )

    haiku_result: DReflectionResult | None
    try:
        haiku_result = parse_structured_response(raw_h)
        haiku_low = any(d.confidence == "low" for d in haiku_result.decisions)
    except ValueError as exc:
        record_parse_failure(deps.persona_dir, site="d_reflection_haiku", raw=raw_h, error=str(exc))
        haiku_result = None
        haiku_low = True

    if haiku_result is not None and not haiku_low:
        promoted = sum(1 for d in haiku_result.decisions if d.decision == "promote")
        filtered = sum(1 for d in haiku_result.decisions if d.decision == "filter")
        d_call = DCallRow(
            d_call_id=make_d_call_id(deps.now),
            ts=deps.now.isoformat(),
            tick_id=deps.tick_id,
            model_tier_used="haiku",
            candidates_in=len(candidates),
            promoted_out=promoted,
            filtered_out=filtered,
            latency_ms=latency_h,
            tokens_input=tin_h,
            tokens_output=tout_h,
            failure_type=None,
            retry_count=0,
            tick_note=haiku_result.tick_note,
            model=deps.gate_model,
        )
        return haiku_result, d_call

    # Escalate to Sonnet.
    try:
        raw_s, latency_s, tin_s, tout_s = deps.sonnet_call(system=system, user=user)
    except DTimeoutError:
        return DReflectionResult(decisions=[], tick_note=None), _empty_call_row(
            failure_type="timeout",
            model=deps.retry_model,
            latency_ms=latency_h,
            model_tier="sonnet",
        )
    except DRateLimitError:
        return DReflectionResult(decisions=[], tick_note=None), _empty_call_row(
            failure_type="rate_limit",
            model=deps.retry_model,
            latency_ms=latency_h,
            model_tier="sonnet",
        )
    except DProviderError:
        return DReflectionResult(decisions=[], tick_note=None), _empty_call_row(
            failure_type="provider_error",
            model=deps.retry_model,
            latency_ms=latency_h,
            model_tier="sonnet",
        )

    try:
        sonnet_result = parse_structured_response(raw_s)
    except ValueError as exc:
        record_parse_failure(deps.persona_dir, site="d_reflection_sonnet", raw=raw_s, error=str(exc))
        # Sonnet also malformed — caller treats this as "promote all" per spec §E.
        return DReflectionResult(decisions=[], tick_note=None), DCallRow(
            d_call_id=make_d_call_id(deps.now),
            ts=deps.now.isoformat(),
            tick_id=deps.tick_id,
            model_tier_used="sonnet",
            candidates_in=len(candidates),
            promoted_out=0,
            filtered_out=0,
            latency_ms=latency_h + latency_s,
            tokens_input=tin_h + tin_s,
            tokens_output=tout_h + tout_s,
            failure_type="malformed_json",
            retry_count=1,
            tick_note=None,
            model=deps.retry_model,
        )

    forced: list[DDecision] = []
    both_low = False
    for d in sonnet_result.decisions:
        if d.confidence == "low":
            both_low = True
            forced.append(
                DDecision(
                    candidate_index=d.candidate_index,
                    decision="filter",
                    reason="ambivalent — both my fast and slow voice were uncertain",
                    confidence="low",
                )
            )
        else:
            forced.append(d)
    final_result = DReflectionResult(decisions=forced, tick_note=sonnet_result.tick_note)
    promoted = sum(1 for d in final_result.decisions if d.decision == "promote")
    filtered = sum(1 for d in final_result.decisions if d.decision == "filter")
    d_call = DCallRow(
        d_call_id=make_d_call_id(deps.now),
        ts=deps.now.isoformat(),
        tick_id=deps.tick_id,
        model_tier_used="sonnet",
        candidates_in=len(candidates),
        promoted_out=promoted,
        filtered_out=filtered,
        latency_ms=latency_h + latency_s,
        tokens_input=tin_h + tin_s,
        tokens_output=tout_h + tout_s,
        failure_type="both_low_confidence" if both_low else None,
        retry_count=1,
        tick_note=final_result.tick_note,
        model=deps.retry_model,
    )
    return final_result, d_call


def demote_to_draft_space(
    persona_dir: Path,
    *,
    candidate: InitiateCandidate,
    decision: DDecision,
    now: datetime,
) -> None:
    """Write a filtered candidate to draft_space.md with D-frontmatter.

    Adds its own block through ``add_draft_block``, not through
    ``append_draft_fragment`` (which doesn't accept arbitrary frontmatter).
    Blocks are only added — multiple demotions in one tick stack into the same file.
    Never raises; logs warning on OSError.
    """
    frontmatter = (
        "---\n"
        f"demoted_by: d_reflection\n"
        f"demoted_at: {now.isoformat()}\n"
        f"d_reason: {json.dumps(decision.reason, ensure_ascii=False)}\n"  # json-io: ok -- string escape for one frontmatter value, not JSON file I/O
        f"source: {candidate.source}\n"
        f"source_id: {candidate.source_id}\n"
        f"candidate_id: {candidate.candidate_id}\n"
        "---\n"
    )
    body_excerpt = (
        f"(candidate {candidate.candidate_id} from {candidate.source}; "
        f"subject-extraction skipped because D filtered)\n"
    )
    try:
        add_draft_block(persona_dir, "\n" + frontmatter + body_excerpt + "\n")
    except OSError as exc:
        logger.warning("draft-space demote failed for %s: %s", persona_dir / "draft_space.md", exc)
