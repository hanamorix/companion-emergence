"""Haiku-backed attunement detector.

Subscription-only: routes the LLM call through the Claude CLI subprocess
provider (ClaudeCliProvider), never the Anthropic SDK directly. The
ClaudeCliProvider.generate() path uses --system-prompt-file with a tempfile
to avoid the Windows CreateProcess argv length cap (WinError 206 — see
project gotchas list). No ANTHROPIC_API_KEY references here.
"""
from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from brain import dev_constants
from brain.attunement.prompts import build_detector_system_prompt
from brain.attunement.schemas import (
    CurrentRead,
    DetectorOutput,
    Evidence,
    LearnedPattern,
    PatternCandidate,
)
from brain.attunement.store import BufferTurn
from brain.health.json_io import append_jsonl
from brain.health.parse_failures import record_parse_failure
from brain.utils.llm_output import loads_json_object_ex

log = logging.getLogger(__name__)


def _now_iso() -> str:
    from datetime import UTC, datetime

    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _decline_output(source_turn_id: str) -> DetectorOutput:
    read = CurrentRead(
        ts=_now_iso(),
        source_turn_id=source_turn_id,
        tone_label="unknown",
        tone_justification="",
        cadence_label="unknown",
        cadence_justification="",
        mood_valence=0.0,
        mood_intensity=0.0,
        predicted_arc_shape="",
        schema_version=dev_constants.ATTUNEMENT_SCHEMA_VERSION,
    )
    return DetectorOutput(current_read=read, pattern_candidates=[])


def _format_buffer(buffer_slice: list[BufferTurn]) -> str:
    return "\n".join(f"[turn id={t.id}] {t.content}" for t in buffer_slice)


def _build_user_message(
    buffer_slice: list[BufferTurn],
    reply_text: str,
    *,
    companion_name: str = "",
    shown_patterns: Sequence[LearnedPattern] | None = None,
) -> str:
    """The per-turn message. *shown_patterns* (the live call only, #830) adds a list of the learned patterns her prompt
    could have shown, each with its id, so the ids the detector returns in addressed_pattern_ids are ones it was given."""
    if companion_name:
        reply_label = f"{companion_name.upper()}'S LATEST REPLY"
    else:
        reply_label = "LATEST REPLY"
    patterns_block = ""
    if shown_patterns:
        lines = "\n".join(f"- {p.id}: {' '.join(p.description.split())}" for p in shown_patterns)
        patterns_block = f"LEARNED PATTERNS:\n{lines}\n\n"
    return (
        "USER'S RECENT TURNS:\n"
        f"{_format_buffer(buffer_slice)}\n\n"
        f"{reply_label} (for context only, do not extract patterns from it):\n"
        f"{reply_text}\n\n"
        f"{patterns_block}"
        "Return JSON only. No prose."
    )


def _call_haiku(
    system_prompt: str,
    user_message: str,
    *,
    persona_dir: Path | None = None,
) -> str:
    """Call Haiku via the Claude CLI. Returns raw stdout (expected JSON).

    Routes through ClaudeCliProvider.generate() which uses
    --system-prompt-file with a tempfile to avoid the Windows CreateProcess
    argv length cap (WinError 206 — see project gotchas list).

    Returns empty string on any failure so callers can decline cleanly.
    """
    from brain.bridge.model_tier import TIER_ATTUNEMENT_DETECTOR
    from brain.bridge.provider import ClaudeCliProvider

    provider = ClaudeCliProvider(TIER_ATTUNEMENT_DETECTOR)
    from brain.bridge.cli_throttle import ThrottleDeferred

    pd: Path | None = Path(persona_dir) if isinstance(persona_dir, str) else persona_dir
    try:
        return provider.generate(user_message, system=system_prompt, persona_dir=pd)
    except ThrottleDeferred:
        # #456/#473: a refusal is "not now", not a failed call: no haiku_call_failed row, no decline output.
        raise
    except Exception as exc:  # noqa: BLE001
        log.warning("attunement detector: claude CLI call failed: %s", exc)
        if pd is not None:
            try:
                import traceback as _tb

                entry = {
                    "ts": _now_iso(),
                    "error": str(exc),
                    "kind": "haiku_call_failed",
                    "traceback": _tb.format_exc(),
                }
                append_jsonl(pd / "attunement_errors.jsonl", entry, on_error="log", nonfinite="null")
            except Exception:  # noqa: BLE001
                pass  # best-effort — never mask the graceful decline
        return ""


_DETECTOR_KEYS = frozenset({"current_read", "pattern_candidates", "addressed_pattern_ids"})


def _list_part(part: dict, key: str, dropped: list[str], *, of: type = object) -> list:
    """The list at *key*. What is no list, and an item that is not an *of*, is left out and noted in *dropped*."""
    value = part.get(key, [])
    if not isinstance(value, list):
        dropped.append(f"{key} is not a list")
        return []
    kept = [item for item in value if isinstance(item, of)]
    if len(kept) != len(value):
        dropped.append(f"{key}: an item is not an object")
    return kept


def _parse_output(raw: str, source_turn_id: str, persona_dir: Path | None = None) -> DetectorOutput:
    """Parse Haiku's JSON output into DetectorOutput. A bad part is left out and the rest is kept (#854).
    A reply that can't be read, and every part left out, is kept in the parse-failure log (#364)."""
    # One tolerance rule for every reply that should be one JSON object (#479): the whole reply, a fenced block, or an object with
    # prose before/after it (ClaudeCliProvider returns raw text, but some models wrap or chatter).
    try:
        payload: dict[str, Any]
        payload, in_prose = loads_json_object_ex(raw)
        if in_prose and payload and not (set(payload) & _DETECTOR_KEYS):
            # An object found in a sentence is only the answer if it looks like one; an empty object is a valid empty answer.
            raise ValueError("an object in the reply has none of the detector's keys")
    except ValueError as exc:  # JSONDecodeError is a ValueError
        record_parse_failure(persona_dir, site="attunement", raw=raw, error=f"non-JSON: {exc}")
        return _decline_output(source_turn_id)

    rejections: list[str] = []
    try:
        cr = payload.get("current_read", {})
        current_read = CurrentRead(
            ts=_now_iso(),
            source_turn_id=source_turn_id,
            tone_label=str(cr.get("tone_label") or "unknown"),  # `or`: a JSON null is not the text "None"
            tone_justification=str(cr.get("tone_justification") or ""),
            cadence_label=str(cr.get("cadence_label") or "unknown"),
            cadence_justification=str(cr.get("cadence_justification") or ""),
            mood_valence=float(cr.get("mood_valence") or 0.0),
            mood_intensity=float(cr.get("mood_intensity") or 0.0),
            predicted_arc_shape=str(cr.get("predicted_arc_shape") or ""),
            schema_version=dev_constants.ATTUNEMENT_SCHEMA_VERSION,
        )
    except (AttributeError, TypeError, ValueError, OverflowError) as exc:
        # Saved as "unknown", so an older read is not shown as "right now"; the patterns below are still read.
        rejections.append(f"current_read shape: {exc}")
        current_read = _decline_output(source_turn_id).current_read

    candidates: list[PatternCandidate] = []
    for raw_cand in _list_part(payload, "pattern_candidates", rejections, of=dict):
        try:
            evidence = [
                Evidence(quote=str(e.get("quote") or ""), turn_id=str(e.get("turn_id", "")))
                for e in _list_part(raw_cand, "evidence", rejections, of=dict)
            ]
            candidates.append(
                PatternCandidate(
                    category=str(raw_cand.get("category", "")),
                    canonical_key=str(raw_cand.get("canonical_key") or ""),
                    description=str(raw_cand.get("description") or ""),
                    evidence=evidence,
                )
            )
        except (TypeError, ValueError) as exc:
            rejections.append(f"invalid candidate: {exc}")

    addressed = [str(i) for i in _list_part(payload, "addressed_pattern_ids", rejections)]
    if rejections:
        record_parse_failure(
            persona_dir, site="attunement", raw=raw, error="; ".join(rejections),
            what="part of the model reply was dropped",
        )
    return DetectorOutput(
        current_read=current_read,
        pattern_candidates=candidates,
        addressed_pattern_ids=addressed,
        rejection_notes=rejections,
    )


def should_run_detector(
    buffer_slice: list[BufferTurn],
    user_message: str,
    reply_text: str,
    *,
    min_words: int = 5,
) -> bool:
    """Decide whether this turn warrants an attunement pass-2 run.

    Skip rules (any one → skip):
    - Buffer slice is empty
    - User message is empty / whitespace-only (tool-only turn)
    - User message has fewer than min_words tokens

    The `reply_text` parameter is accepted for symmetry with the pass-2
    spawn signature (Task 12) but is not currently a gating criterion —
    the detector reads the buffer slice, not Nell's reply.
    """
    if not buffer_slice:
        return False
    if not user_message.strip():
        return False
    if len(user_message.split()) < min_words:
        return False
    return True


def run_detector(
    buffer_slice: list[BufferTurn],
    reply_text: str,
    *,
    only_categories: frozenset[str] | None = None,
    companion_name: str = "",
    user_name: str = "",
    user_pronouns: object = None,
    persona_dir: Path | None = None,
    shown_patterns: Sequence[LearnedPattern] | None = None,
) -> DetectorOutput:
    """Run the Haiku attunement detector against a buffer slice + reply.

    *shown_patterns* is the learned-pattern list offered to the model with its ids (#830). Only the live per-turn call
    passes it, chosen by the same selection her prompt block uses and recomputed when the detector runs, so it can differ
    from what she saw (a pattern stamped by an earlier run, or one that just matured); a pattern inside its address cooldown
    is not offered, so naming it again does not refresh the cooldown. The start-up backfill passes none. With no list,
    rule 6 is still in the system prompt and ids the model invents are ignored by `mark_addressed`.

    When *only_categories* is provided, appends a restriction instruction to
    the system prompt so the model only emits candidates for those categories.
    Used by the supplementary backfill pass to avoid double-counting tone/cadence
    patterns that are already learned.

    Returns a decline output (unknown labels, empty candidates) when:
    - buffer_slice is empty
    - the CLI call fails (non-zero exit, timeout)
    - the response is malformed JSON

    A bad part (the current read, a list, a candidate, an evidence item) is left
    out and noted in rejection_notes; the rest is kept, a bad current read as
    unknown. Hallucinated quotes are caught downstream
    by validate_grounded at the store layer (defence-in-depth).
    """
    if not buffer_slice:
        return _decline_output(source_turn_id="")

    source_turn_id = buffer_slice[-1].id
    system_prompt = build_detector_system_prompt(
        only_categories=only_categories,
        companion_name=companion_name,
        user_name=user_name,
        user_pronouns=user_pronouns,
    )
    user_message = _build_user_message(
        buffer_slice, reply_text, companion_name=companion_name, shown_patterns=shown_patterns
    )

    raw = _call_haiku(system_prompt, user_message, persona_dir=persona_dir)
    if not raw:
        return _decline_output(source_turn_id)

    return _parse_output(raw, source_turn_id, persona_dir)
