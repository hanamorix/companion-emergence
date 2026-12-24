"""Daily voice-edit reflection tick.

Pattern accumulation (NOT event reactivity) — voice-edit proposals
emit only when >=3 concrete observations point in a coherent direction.
Mirrors the autonomous-physiology principle: voice changes are
identity-modification; they earn a higher emission bar.
"""

from __future__ import annotations

import logging
import secrets
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from brain import prompt_strings
from brain.health.parse_failures import record_parse_failure
from brain.initiate.emit import emit_initiate_candidate
from brain.initiate.schemas import SemanticContext
from brain.utils.llm_output import loads_json_object

logger = logging.getLogger(__name__)

# Text externalized to prompt_strings.toml [initiate.voice_reflection] (issue #129 stage 2a).
_TICK_PROMPT_SEGMENTS = prompt_strings.register_segments("initiate.voice_reflection.tick_prompt_segments")


def _evidence_line(item: dict) -> str:
    ts = str(item.get("ts") or "")[:10]
    text = str(item.get("text") or "").replace("\n", " ").strip()
    return f"- {item.get('id')} ({ts}): {text}" if text else f"- {item.get('id')} ({ts})"


def run_voice_reflection_tick(
    persona_dir: Path,
    *,
    provider: Any,
    crystallizations: list[dict],
    dreams: list[dict],
    companion_name: str,
) -> None:
    """Reflect over the last week of internal life; maybe emit a voice-edit candidate.

    Emission gate: the reflection must produce a proposal with >=3 evidence
    items. Anything weaker is dropped silently.

    Raises ThrottleDeferred when the background slot is refused (#849).
    """
    voice_path = persona_dir / "voice.md"
    voice_template = voice_path.read_text(encoding="utf-8") if voice_path.exists() else ""

    # #202: each line carries a short excerpt so the >=3-evidence gate can be
    # met honestly — ids and timestamps alone gave the model nothing to cite.
    evidence_block = "\n".join(
        [
            "Recent crystallizations:",
            *[_evidence_line(c) for c in crystallizations[:10]],
            "",
            "Recent dreams:",
            *[_evidence_line(d) for d in dreams[:10]],
        ]
    )

    seg = _TICK_PROMPT_SEGMENTS
    prompt = seg[0] + companion_name + seg[1] + voice_template + seg[2] + evidence_block + seg[3]

    from brain.bridge import (
        cli_throttle,  # local import: avoids a circular dependency on brain.bridge
    )

    with cli_throttle.background_slot() as slot:
        if not slot:
            # #849: not a run. The supervisor leaves the cadence alone, so it re-fires next tick.
            raise cli_throttle.ThrottleDeferred("voice reflection: no background slot")

        try:
            raw = provider.complete(prompt).strip()
        except cli_throttle.ThrottleDeferred as exc:
            logger.info("voice reflection deferred: %s", exc)  # #246: not a failure
            return
        except Exception as exc:  # noqa: BLE001 -- the provider call itself failed
            logger.warning("voice reflection LLM call failed: %s", exc)
            return
        try:
            parsed = loads_json_object(raw)
        except ValueError as exc:
            record_parse_failure(persona_dir, site="voice_reflection", raw=raw, error=str(exc))
            return

        if not parsed.get("should_propose"):
            return

        evidence = parsed.get("evidence", [])
        if not isinstance(evidence, list) or len(evidence) < 3:
            logger.info(
                "voice reflection skipped — evidence count %d < 3",
                len(evidence) if isinstance(evidence, list) else 0,
            )
            return

        proposal = {
            # A text the model left out stays out: as "" a missing new_text would read as "remove the passage" (#907).
            **{key: parsed[key] for key in ("old_text", "new_text") if key in parsed},
            "diff": parsed.get("diff", ""),
            "rationale": parsed.get("rationale", ""),
            "evidence": evidence,
        }
        source_id = f"vr_{datetime.now(UTC).strftime('%Y-%m-%d')}_{secrets.token_hex(2)}"
        emit_initiate_candidate(
            persona_dir,
            kind="voice_edit_proposal",
            source="voice_reflection",
            source_id=source_id,
            # No emotional_snapshot: daily reflection looks back at the last
            # week of activity — there is no moment-in-time emotion to
            # capture, so None is more honest than zero-filled fields.
            semantic_context=SemanticContext(),
            proposal=proposal,
        )
