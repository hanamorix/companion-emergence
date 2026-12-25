"""Three-prompt composition pipeline.

Subject -> Tone -> Decision. Each prompt has exactly one job; the three
together prevent LLM-trained instincts from collapsing all decisions
into emotional state.

Layer 1 (subject): what is the thing? No emotion in context.
Layer 2 (tone):    how do I say it in my voice, right now? Subject is immutable.
Layer 3 (decision): send_notify | send_quiet | hold | drop? Sees only the
                    rendered message + send history.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from brain import prompt_strings
from brain.health.parse_failures import record_parse_failure
from brain.initiate.schemas import Decision, InitiateCandidate
from brain.utils.llm_output import loads_json_object, whole_text

logger = logging.getLogger(__name__)

# Text externalized to prompt_strings.toml [initiate.compose] (issue #129 stage 2a).
_SUBJECT_PROMPT_SEGMENTS = prompt_strings.register_segments(
    "initiate.compose.subject_prompt_segments"
)
_DECISION_VOICE_EDIT_PROMPT_SEGMENTS = prompt_strings.register_segments(
    "initiate.compose.decision_voice_edit_prompt_segments"
)


@dataclass
class DecisionResult:
    decision: Decision
    reasoning: str


def compose_subject(
    provider: Any,
    candidate: InitiateCandidate,
    semantic_memory_excerpts: list[str],
    companion_name: str,
) -> str:
    """Return a single-sentence subject for this candidate.

    The provider must be an LLMProvider with a .complete(prompt) method.
    Prompt deliberately excludes emotional state — only candidate facts
    and recent semantic memory excerpts.
    """
    sources_line = f"Source: {candidate.source} (id: {candidate.source_id})"
    tags_line = f"Topic tags: {', '.join(candidate.semantic_context.topic_tags) or '(none)'}"
    excerpt_block = "\n".join(f"- {e}" for e in semantic_memory_excerpts[:5])

    seg = _SUBJECT_PROMPT_SEGMENTS
    prompt = (
        seg[0] + companion_name + seg[1] + sources_line + seg[2] + tags_line
        + seg[3] + excerpt_block + seg[4]
    )
    return whole_text(provider.complete(prompt)).strip()


def compose_tone(
    provider: Any,
    *,
    subject: str,
    candidate: InitiateCandidate,
    voice_template: str,
    user_name: str = "my user",
    companion_name: str,
    persona_dir: Path | None = None,
) -> str:
    """Render the subject in Nell's voice, coloured by current emotional state.

    The subject is treated as immutable — the tone prompt receives it as
    input but must NOT change the content. Voice template + emotional
    vector live in this prompt's context.
    """
    if candidate.emotional_snapshot is None:
        emotional_line = (
            "Emotional state right now: (no moment-in-time emotional snapshot "
            "for this candidate — it was emitted from a reflective/aggregate "
            "source rather than a felt moment)"
        )
    else:
        vector = candidate.emotional_snapshot.vector
        if vector:
            vector_str = ", ".join(f"{k}={v}" for k, v in vector.items())
            emotional_line = f"Emotional state right now: {vector_str}"
        else:
            emotional_line = "Emotional state right now: (no specific emotional vector available)"
    prompt = (
        f"You are {companion_name}. Render the following subject as a message to {user_name}, "
        "in your voice as defined below, coloured by your current "
        "emotional state. DO NOT change the subject itself — only how "
        "it is said.\n\n"
        f"Subject: {subject}\n\n"
        f"Voice template:\n{voice_template}\n\n"
        f"{emotional_line}\n\n"
        "Message (one paragraph):"
    )
    return whole_text(provider.complete(prompt)).strip()


def compose_decision(
    provider: Any,
    *,
    rendered_message: str,
    recent_send_history: list[dict],
    current_local_time: datetime,
    voice_edit_acceptance_rate: float | None,
    companion_name: str,
    persona_dir: Path | None = None,
) -> DecisionResult:
    """Decide send_notify | send_quiet | hold | drop on the finished message.

    Prompt forbids candidate metadata — sees only the artifact and history.
    Malformed JSON output defaults to 'hold' so a bad LLM day never
    accidentally fires a send.
    """
    history_block = (
        "\n".join(
            f"- {h['ts']} ({h['urgency']}): {h.get('subject_preview', '?')}"
            for h in recent_send_history[-8:]
        )
        or "(no recent outbound)"
    )

    rate_line = (
        f"Recent voice-edit acceptance rate: {voice_edit_acceptance_rate:.0%}"
        if voice_edit_acceptance_rate is not None
        else ""
    )

    prompt = (
        f"You are {companion_name}. A message has been composed. Decide whether to "
        "send it, and how. You see only the finished message and your "
        "recent outbound history — not what produced it.\n\n"
        f"Message:\n{rendered_message}\n\n"
        f"Recent outbound history:\n{history_block}\n\n"
        f"Current user-local time: {current_local_time.astimezone().strftime('%H:%M %A')}\n"
        f"{rate_line}\n\n"
        "Respond with a JSON object: "
        '{"decision": "send_notify"|"send_quiet"|"hold"|"drop", '
        '"reasoning": "<one sentence>"}\n\n'
        "Decision:"
    )
    raw = provider.complete(prompt).strip()
    try:
        parsed = loads_json_object(raw)
        decision = parsed["decision"]
        reasoning = parsed.get("reasoning", "")
        if decision not in ("send_notify", "send_quiet", "hold", "drop"):
            return DecisionResult(
                decision="hold",
                reasoning=f"unrecognised decision value: {decision!r}",
            )
        return DecisionResult(decision=decision, reasoning=reasoning)
    except (ValueError, KeyError, TypeError, AttributeError) as exc:
        record_parse_failure(persona_dir, site="initiate_compose", raw=raw, error=str(exc))
        return DecisionResult(
            decision="hold",
            reasoning=f"malformed decision output, parse error: {exc}",
        )


def compose_decision_voice_edit(
    provider: Any,
    *,
    proposal: dict[str, Any],
    current_voice_template: str,
    recent_voice_evolutions: list[dict],
    current_local_time: datetime,
    companion_name: str,
    persona_dir: Path | None = None,
) -> DecisionResult:
    """Decision prompt specifically for voice_edit_proposal candidates.

    Carries the gravity instruction explicitly: "this is a proposal to
    change who you are." Includes the full voice template and recent
    accepted edits so Nell can see her own evolution arc. The allowed
    decisions are narrower than the message-kind prompt — voice edits
    never use the urgent `send_notify` path. Malformed output defaults
    to `hold` to keep the bias safe.
    """
    def one_line(text: str) -> str:
        """#907: an edit's own line breaks are written as `\\n`, so a longer edit can't look like several past ones."""
        return "\\n".join(text.splitlines())

    recent_block = (
        "\n".join(
            f"- {e['accepted_at']}: {one_line(e['old_text'])} -> {one_line(e['new_text'])}"
            for e in recent_voice_evolutions[-5:]
        )
        or "(no recent voice edits)"
    )

    evidence_list = proposal.get("evidence") or []
    evidence_str = ", ".join(evidence_list) if evidence_list else "(none)"

    seg = _DECISION_VOICE_EDIT_PROMPT_SEGMENTS
    prompt = (
        seg[0] + companion_name
        + seg[1] + current_voice_template
        + seg[2] + repr(proposal.get("old_text", ""))
        + seg[3] + repr(proposal.get("new_text", ""))
        + seg[4] + proposal.get("rationale", "")
        + seg[5] + evidence_str
        + seg[6] + recent_block
        + seg[7] + current_local_time.astimezone().strftime("%H:%M %A")
        + seg[8]
    )
    raw = provider.complete(prompt).strip()
    try:
        parsed = loads_json_object(raw)
        decision = parsed["decision"]
        reasoning = parsed.get("reasoning", "")
        if decision not in ("send_quiet", "hold", "drop"):
            return DecisionResult(
                decision="hold",
                reasoning=f"voice-edit decision not in allowed set: {decision!r}",
            )
        return DecisionResult(decision=decision, reasoning=reasoning)
    except (ValueError, KeyError, TypeError, AttributeError) as exc:
        record_parse_failure(persona_dir, site="initiate_voice_edit", raw=raw, error=str(exc))
        return DecisionResult(
            decision="hold",
            reasoning=f"voice-edit decision parse failure: {exc}",
        )
