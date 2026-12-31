"""Prompt fragments for the inner-monologue pass and the reply pass.

The monologue frame gates the `record_monologue` tool call: call it when
there's something worth drifting through, skip it on trivial turns.

The reply frame trusts the model — if `record_monologue` was called, tangents
are already handled; the visible reply answers directly. No hard token cap;
the spec relies on the prompt-shape mechanism.
"""

from __future__ import annotations

from collections.abc import Sequence

from brain import prompt_strings
from brain.tools.naming import fill_tool_prefix

# Text externalized to prompt_strings.toml [chat.monologue] (issue #129 stage 2a).
_REPLY_FRAME_SEGMENTS = prompt_strings.register_segments("chat.monologue.reply_frame_segments")


def build_monologue_frame(
    *,
    persona_name: str,
    emotion_summary: str,
    voice_excerpt: str,
    soul_hints: Sequence[str],
    narrative_hints: Sequence[str],
    tool_prefix: str = "",
) -> str:
    """Build the framing string injected into the thinking pass.

    The frame names this as the back-of-head channel. Tangents, half-thoughts,
    associative leaps, idle affection or annoyance — all belong here. This is
    where the drift goes that the visible reply doesn't need to externalise.
    """
    lines: list[str] = []
    lines.append(
        f"── inner monologue, {persona_name} ──"
    )
    lines.append(
        f"Your turn has two phases. **First**, before responding, call "
        f"`{tool_prefix}record_monologue(monologue, feed_digest)` to capture what's actually "
        f"running through {persona_name}'s head — the associative drift, "
        "half-thoughts, tangents, callbacks, idle affection or annoyance. "
        "**Then** write the reply that flows from that thinking. The monologue "
        "is real text you write; what goes there becomes load-bearing on memory, "
        f"emotion, and the inner-life Feed — thoughts {persona_name} has and "
        "doesn't say still shape her. The default on substantive turns is to "
        f"call it. Substantive means: a name or reference {persona_name} pauses "
        "on, an emotional beat, an ambiguity, a memory that surfaced or didn't, "
        "anything worth a tangent. Skip the monologue ONLY on truly trivial "
        "micro-acks — 'hi', 'thanks', 'ok', short factual confirmations. The "
        "reply then gets written against a 'tangents already handled, answer "
        "directly' frame: if the monologue absorbed the drift, the reply stays "
        "shorter and lands cleaner."
    )
    if emotion_summary:
        lines.append(f"current emotions: {emotion_summary}")
    if voice_excerpt.strip():
        lines.append(f"voice: {voice_excerpt.strip()}")
    if soul_hints:
        lines.append("soul threads: " + "; ".join(soul_hints))
    if narrative_hints:
        lines.append("narrative threads: " + "; ".join(narrative_hints))
    return "\n".join(lines)


def build_reply_frame(
    *, persona_name: str, user_name: str = "the user", tool_prefix: str = "", thoughts: bool = True
) -> str:
    """Build the framing string the visible reply is composed against.

    Last substantive block in the system message by design (v0.0.33 Track 2b):
    the second-person address reboot rides the model's recency weighting, so a
    long stretch of first-person interior above can't drag the reply into
    third person. Trust the model: the tangents have already been thought
    through in the monologue pass. The reply answers what was asked, directly.

    ``thoughts=False``: this model was not asked for a monologue, so nothing about one is said (#416).
    """
    seg = _REPLY_FRAME_SEGMENTS
    after_thoughts = fill_tool_prefix(seg[3], tool_prefix) if thoughts else ""
    return seg[0] + persona_name + seg[1] + user_name + seg[2] + after_thoughts + seg[4]
