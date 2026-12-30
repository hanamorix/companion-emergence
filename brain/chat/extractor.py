"""Pass-2 extractor — reads the monologue thinking blocks after the reply
ships, emits structured side effects, applies them through existing engines.

Best-effort by design: every step is wrapped so a failure is logged to
`extractor_errors.jsonl` and never propagates back into the chat turn.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from functools import partial
from pathlib import Path

from pydantic import BaseModel, Field, ValidationError, field_validator

from brain import prompt_strings
from brain.bridge.cli_throttle import ThrottleDeferred
from brain.bridge.model_tier import TIER_BACKGROUND_CLASSIFIER, model_label_for_provider
from brain.bridge.provider import LLMProvider
from brain.health.json_io import append_jsonl, read_json, write_json
from brain.health.parse_failures import record_parse_failure
from brain.utils.llm_output import loads_json_object_ex
from brain.utils.log_throttle import count_throttled, warn_throttled

logger = logging.getLogger(__name__)

EXTRACTOR_TIMEOUT_SECONDS = 30
EXTRACTOR_ERROR_LOG = "extractor_errors.jsonl"
REFLEX_AUDIT_LOG = "reflex_audit.jsonl"
EXTRACTOR_SCORE_LOG = "extractor_scores.jsonl"


class MemoryWrite(BaseModel):
    """A single episode to commit to MemoryStore, stored with `memory_type="monologue"`.

    Note on `salience`: this is a normalised 0.0..1.0 score the extractor LLM
    returns. MemoryStore's underlying `importance` field is on a 0.0..10.0
    scale (see brain/memory/store.py). Task 4's `apply_side_effects` is
    responsible for the multiply-by-10 conversion when calling
    `Memory.create_new(importance=salience * 10.0)`. The schema deliberately
    keeps the 0..1 contract because that's the natural shape for an LLM
    judgment.

    Memories land with `memory_type="monologue"`, queryable by Feed source
    filtering via the existing MemoryStore.list_by_type("monologue", ...) API.
    """

    episode: str = Field(min_length=1, max_length=2000)
    salience: float = Field(ge=0.0, le=1.0)

    @field_validator("episode")
    @classmethod
    def _reject_whitespace_only(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("must not be whitespace-only")
        return v


class CrystallisationCandidate(BaseModel):
    """A recurring theme worth feeding into the soul-candidate pipeline."""

    theme: str = Field(min_length=1, max_length=200)
    evidence: str = Field(min_length=1, max_length=500)
    # Required (#640): the old default of 8 sat exactly on DEFAULT_SOUL_THRESHOLD, so an
    # unscored item was queued as a soul candidate. extract_from_thinking drops and records
    # an unscored item, and one this model rejects (#733), before validation, so it can't
    # take the rest of the reply with it.
    importance: int = Field(ge=1, le=10)

    # The extractor LLM occasionally returns a field longer than its cap. Truncate
    # (mode="before", so it runs ahead of the max_length constraint) rather than
    # raising — because the WHOLE ExtractorOutput is model_validate()'d at once, a
    # raise here drops the entire turn's extraction, not just this candidate.
    @field_validator("theme", mode="before")
    @classmethod
    def _truncate_theme(cls, v: object) -> object:
        return v[:200] if isinstance(v, str) else v

    @field_validator("evidence", mode="before")
    @classmethod
    def _truncate_evidence(cls, v: object) -> object:
        return v[:500] if isinstance(v, str) else v

    @field_validator("theme", "evidence")
    @classmethod
    def _reject_whitespace_only(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("must not be whitespace-only")
        return v


class ReflexAuditEntry(BaseModel):
    """A tool she should have called but didn't — observability only."""

    tool: str = Field(min_length=1, max_length=64)
    reason: str = Field(min_length=1, max_length=300)

    # Truncate over-length values (mode="before") instead of raising — see the
    # note on CrystallisationCandidate: a length raise drops the whole extraction.
    @field_validator("tool", mode="before")
    @classmethod
    def _truncate_tool(cls, v: object) -> object:
        return v[:64] if isinstance(v, str) else v

    @field_validator("reason", mode="before")
    @classmethod
    def _truncate_reason(cls, v: object) -> object:
        return v[:300] if isinstance(v, str) else v

    @field_validator("tool", "reason")
    @classmethod
    def _reject_whitespace_only(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("must not be whitespace-only")
        return v


class InterestCandidate(BaseModel):
    """A topic the user showed real, repeated enthusiasm for this turn.

    Feeds `spawn_interest` (brain.engines._interests) at apply time, capped
    per-day. Scalar (not a list) — at most one candidate per turn.
    """

    topic: str
    keywords: list[str] = Field(default_factory=list)
    why: str = ""

    @field_validator("topic")
    @classmethod
    def _reject_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("interest_candidate.topic must not be blank")
        return v.strip()[:100]


class EmotionDelta(BaseModel):
    """Intentionally empty placeholder.

    Not used as a field type — `ExtractorOutput.emotion_delta` is typed
    `dict[str, float]` and validated by the field_validator on the parent
    model. This class exists only as a stable importable name so future
    extractors that want to attach structure (per-channel reason, source
    span, confidence) can populate it without forcing a downstream import
    break. As of v0.0.26 it has no fields.
    """


class ExtractorOutput(BaseModel):
    """Structured output of pass 2.

    All fields default-empty so an empty thinking buffer yields a no-op output
    that applies cleanly with no side effects.
    """

    memory_writes: list[MemoryWrite] = Field(default_factory=list)
    emotion_delta: dict[str, float] = Field(default_factory=dict)
    crystallisation: list[CrystallisationCandidate] = Field(default_factory=list)
    reflex_audit: list[ReflexAuditEntry] = Field(default_factory=list)
    interest_candidate: InterestCandidate | None = None

    @field_validator("emotion_delta")
    @classmethod
    def _bound_delta_magnitudes(cls, v: dict[str, float]) -> dict[str, float]:
        for channel, magnitude in v.items():
            if not channel.strip():
                raise ValueError(
                    f"emotion_delta channel name must not be empty or whitespace-only: {channel!r}"
                )
            if not -1.0 <= magnitude <= 1.0:
                raise ValueError(
                    f"emotion_delta[{channel!r}] = {magnitude} out of bound [-1.0, 1.0]"
                )
        return v


# Text externalized to prompt_strings.toml [chat.extractor] (issue #129 stage 1).
_SYSTEM_PROMPT = prompt_strings.register("chat.extractor.system_prompt")


def _vocab_prompt_line() -> str:
    """Registered emotion names appended to the system prompt (soft assist).

    The pass-2 emotion_delta is folded into the emotion engine; this
    line steers the LLM away from inventing channel names. Fail-soft:
    any registry error → empty string, the extraction call proceeds unassisted.
    """
    try:
        from brain.emotion.vocabulary import list_all

        names = ", ".join(sorted(e.name for e in list_all()))
        return f"\nRegistered emotion channels — use ONLY these names in emotion_delta: {names}\n"
    except Exception:  # noqa: BLE001 — prompt assist must never break extraction
        logger.debug("_vocab_prompt_line failed; system prompt unassisted", exc_info=True)
        return ""


def _build_user_prompt(
    monologue_blocks: tuple[str, ...],
    visible_reply: str,
    recent_turn_context: tuple[str, ...],
) -> str:
    parts: list[str] = []
    if recent_turn_context:
        parts.append("<recent_user_messages>")
        for msg in recent_turn_context:
            parts.append(f"- {msg}")
        parts.append("</recent_user_messages>")
        parts.append("")
    parts.append("<inner_monologue>")
    for i, block in enumerate(monologue_blocks, start=1):
        parts.append(f'<block n="{i}">')
        parts.append(block)
        parts.append("</block>")
    parts.append("</inner_monologue>")
    parts.append("")
    parts.append("<visible_reply>")
    parts.append(visible_reply)
    parts.append("</visible_reply>")
    return "\n".join(parts)


def _drop_bad_crystallisation(data: dict) -> tuple[int, int]:
    """Remove the crystallisation items that would fail the reply from ``data`` in place, and
    return ``(unscored, invalid)``: how many had no ``importance`` (missing or null, #640) and
    how many ``CrystallisationCandidate`` rejects for any other reason (#733), such as a score
    of ``0``, ``11`` or ``"high"``, a whitespace-only theme, or an item that isn't an object.

    A bad item is a parse problem, not a soul-worthy one. Dropping it here, per item, keeps the
    rest of the reply: a whole-reply schema failure would also lose the scored items, memory
    writes and deltas. The kept items stay as the model sent them, so the whole-reply validation
    sees what it saw before. A ``crystallisation`` value that isn't a list is left to that
    validation. The caller records the drop once validation's outcome is known, naming only the
    counts, never reply text or pydantic's message (which quotes the input, #427)."""
    items = data.get("crystallisation")
    if not isinstance(items, list):
        return 0, 0
    kept: list = []
    unscored = invalid = 0
    for item in items:
        if isinstance(item, dict) and item.get("importance") is None:
            unscored += 1
            continue
        try:
            CrystallisationCandidate.model_validate(item)
        except ValidationError:
            invalid += 1
            continue
        kept.append(item)
    data["crystallisation"] = kept
    return unscored, invalid


def _drop_note(unscored: int, invalid: int) -> str:
    """The parse-failure note for the dropped items: counts only (#640, #733)."""
    parts = []
    if unscored:
        parts.append(f"{unscored} crystallisation item(s) without importance")
    if invalid:
        parts.append(f"{invalid} invalid crystallisation item(s)")
    return ", ".join(parts)


def _count_cut_fields(data: dict, out: ExtractorOutput) -> None:
    """Count each text field the models above cut to its limit (#426), by comparing the reply with what was kept.

    Not in the validators: a crystallisation item is validated twice. Spaces lost at either end are not a cut."""
    pairs = [
        *zip(data.get("crystallisation", ()), out.crystallisation, strict=True),
        *zip(data.get("reflex_audit", ()), out.reflex_audit, strict=True),
    ]
    if out.interest_candidate is not None:
        pairs.append((data["interest_candidate"], out.interest_candidate))
    for sent, kept in pairs:
        for field in ("theme", "evidence", "tool", "reason", "topic"):
            text = getattr(kept, field, None)
            if text is not None and len(sent[field].strip()) > len(text.strip()):
                count_throttled(
                    logger, f"extractor:cut_{field}", logging.INFO,
                    "extractor: %s was %d characters, cut to %d", field, len(sent[field]), len(text),
                )


def _log_scores(
    persona_dir: Path | None, provider: LLMProvider, model: str, outcome: str, *, scores: Sequence[int] = (), dropped: int = 0
) -> None:
    """One row per extraction tried (#639): when, which model, and the crystallisation scores it gave, never any text.

    ``model`` is what was asked for, ``answered_by`` what the provider says answered (empty when it doesn't say).
    ``scores`` are those of the well-formed items, ``dropped`` counts the others. On any ``outcome`` but ``ok`` nothing of the
    reply was used, whatever its scores."""
    if persona_dir is None:
        return
    try:
        row = {
            "ts": _utcnow_iso(),
            "model": model,
            "answered_by": getattr(provider, "last_answered_by", []),
            "outcome": outcome,
            "scores": scores,
            "dropped": dropped,
        }
        append_jsonl(persona_dir / EXTRACTOR_SCORE_LOG, row)
    except Exception:  # noqa: BLE001 -- the row is a record only: losing it must not lose the extraction
        warn_throttled(
            logger, "extractor:score_log", "extractor: could not write a row to %s", EXTRACTOR_SCORE_LOG,
            exc_message=False,  # the error being handled by the caller can quote the reply
        )


def extract_from_thinking(
    *,
    provider: LLMProvider,
    monologue_blocks: tuple[str, ...],
    visible_reply: str,
    recent_turn_context: tuple[str, ...],
    persona_dir: Path | None = None,
) -> ExtractorOutput:
    """Run the pass-2 extraction call. Returns empty output on any failure.

    Empty `monologue_blocks` short-circuits without an LLM call. A reply that
    doesn't parse is kept in the parse-failure log under ``persona_dir`` (#364).
    """
    if not monologue_blocks:
        return ExtractorOutput()

    prompt = _build_user_prompt(monologue_blocks, visible_reply, recent_turn_context)
    # Read before the call: a model Claude rejects makes the setting fall back during it.
    log_scores = partial(_log_scores, persona_dir, provider, model_label_for_provider(provider, TIER_BACKGROUND_CLASSIFIER))
    try:
        raw = provider.generate(prompt, system=_SYSTEM_PROMPT + _vocab_prompt_line())
    except ThrottleDeferred:
        raise  # #456/#473: "not now": the pass-2 record stays queued (see pass2_queue.drain_all_locked)
    except Exception as exc:  # noqa: BLE001
        logger.warning("extractor LLM call failed: %s", exc)
        log_scores("call_failed")
        return ExtractorOutput()

    reply = raw
    # One tolerance rule for every reply that should be one JSON object (#479): `loads_json_object` accepts the whole reply, a
    # fenced block, or an object with prose before/after it. ClaudeCliProvider returns raw text already; OllamaProvider passes
    # model output through verbatim, where fences and chatter are common.
    try:
        data, in_prose = loads_json_object_ex(raw)
        if in_prose and data and not (set(data) & set(ExtractorOutput.model_fields)):
            # An object found in a sentence is only the answer if it looks like one (any of its fields); the whole reply
            # being `{}` is still a valid empty answer.
            raise ValueError("an object in the reply has none of the extractor's fields")
    except ValueError as exc:  # JSONDecodeError is a ValueError
        record_parse_failure(persona_dir, site="extractor", raw=reply, error=f"non-JSON: {exc}")
        log_scores("not_json")
        return ExtractorOutput()

    # One row per reply (#640): if the reply fails validation anyway, the whole reply is
    # discarded, so the drop note rides on the single schema row instead of a row of its own.
    dropped = _drop_bad_crystallisation(data)
    note = _drop_note(*dropped)
    try:
        out = ExtractorOutput.model_validate(data)
    except Exception as exc:  # noqa: BLE001
        prefix = f"schema: {note}; " if note else "schema: "
        record_parse_failure(persona_dir, site="extractor", raw=reply, error=f"{prefix}{exc}")
        kept = data.get("crystallisation")  # each kept item passed on its own; another part of the reply failed
        scores = [CrystallisationCandidate.model_validate(c).importance for c in kept] if isinstance(kept, list) else []
        log_scores("invalid", scores=scores, dropped=sum(dropped))
        return ExtractorOutput()
    if note:
        record_parse_failure(persona_dir, site="extractor", raw=reply, error=f"{note} dropped")
    _count_cut_fields(data, out)
    log_scores("ok", scores=[c.importance for c in out.crystallisation], dropped=sum(dropped))
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Side-effect application — Task 4
# ─────────────────────────────────────────────────────────────────────────────


def _utcnow_iso() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def _append_jsonl(path: Path, entry: dict) -> None:
    append_jsonl(path, entry)


def _safely(step_name: str, persona_dir: Path, fn) -> None:
    """Run a side-effect step. On failure, log to extractor_errors.jsonl and continue."""
    try:
        fn()
    except Exception as exc:  # noqa: BLE001
        logger.warning("extractor side-effect %s failed: %s", step_name, exc)
        try:
            _append_jsonl(
                persona_dir / EXTRACTOR_ERROR_LOG,
                {"ts": _utcnow_iso(), "step": step_name, "error": str(exc)},
            )
        except Exception:  # noqa: BLE001
            pass


def apply_side_effects(out: ExtractorOutput, *, persona_dir: Path) -> None:
    """Apply pass-2 outputs to the relevant engines. Best-effort per step."""
    if out.memory_writes:
        _safely("memory_writes", persona_dir, lambda: _apply_memory_writes(out.memory_writes, persona_dir))
    if out.emotion_delta:
        _safely("emotion_delta", persona_dir, lambda: _apply_emotion_delta(out.emotion_delta, persona_dir))
    if out.interest_candidate is not None:
        _safely(
            "interest_candidate",
            persona_dir,
            lambda: _apply_interest_candidate(out.interest_candidate, persona_dir),
        )
    if out.crystallisation:
        _safely("crystallisation", persona_dir, lambda: _apply_crystallisation(out.crystallisation, persona_dir))
    if out.reflex_audit:
        _safely("reflex_audit", persona_dir, lambda: _apply_reflex_audit(out.reflex_audit, persona_dir))


def _apply_memory_writes(writes: list[MemoryWrite], persona_dir: Path) -> None:
    """Commit monologue episodes to MemoryStore.

    Salience (0.0..1.0 LLM judgment scale) is converted to MemoryStore's
    importance (0.0..10.0) by multiplying by 10. This conversion happens
    exactly once here, at the applier boundary.
    """
    from brain.memory.store import Memory, MemoryStore

    store = MemoryStore(persona_dir / "memories.db")
    try:
        for w in writes:
            mem = Memory.create_new(
                content=w.episode,
                memory_type="monologue",
                domain="monologue",
                importance=w.salience * 10.0,  # 0..1 → 0..10 scale
            )
            from brain.memory.pending import route_write

            route_write(store, mem, source="extractor")
    finally:
        store.close()


# Ceiling on the intensity one pass-2 emotion_delta can give a channel, on the 0..10 scale (the validated [-1.0, 1.0]
# delta times 10, capped). test_extractor_schema.py already states the intent, "so a malformed extractor can't slam the
# vector", but bounds the delta, not what the delta becomes. Sustained feeling still climbs across turns; one turn cannot
# peak her.
_MAX_DELTA_INTENSITY: float = 3.0


def signed_change_values(delta: Mapping[str, float]) -> dict[str, float]:
    """A [-1, 1] delta as signed 0-10-scale changes for the emotion engine: x10, capped at +/-_MAX_DELTA_INTENSITY.

    Keeps the sign, so a negative delta lowers the feeling once the engine is live (B1 PR 2). A zero change is skipped.
    """
    return {
        name: math.copysign(min(abs(v) * 10.0, _MAX_DELTA_INTENSITY), v)
        for name, v in delta.items()
        if abs(v) > 1e-9
    }


def _apply_emotion_delta(delta: dict[str, float], persona_dir: Path) -> None:
    """Fold the pass-2 emotion deltas into the emotion engine as signed changes; no memory row is written.

    Deltas are on a [-1.0, 1.0] scale from the extractor. ``signed_change_values`` maps each to a signed change on the
    0..10 scale (x10, capped at +/-_MAX_DELTA_INTENSITY), so a negative delta lowers the feeling and one extraction
    can't peg a channel (#94).

    The channel names are checked against her vocabulary by the engine's fold (`EmotionEngine.fold_change`): a name she does not
    have is added if it passes the gate (by the bridge), and discarded when no bridge can add it.
    """
    # PASS2-AT-LEAST-ONCE: a pass-2 crash/restart repeat (see
    # pass2_queue.py's drain_all_locked pop-after-process step) can call
    # this twice for one logical item, folding one extra emotion nudge.
    # Owner-accepted 2026-09-26: "the odds of it happening
    # are tiny, the consequence if it happens are small." See #240
    # (emotion-system untangle) for the durable fix.
    from brain.emotion import engine

    changes = signed_change_values(delta)
    if changes:
        outcome = engine.engine_for(persona_dir).fold_change(changes, None, "monologue_emotion")
        for _ in range(outcome.dropped_names):  # #426: the fold's own answer; a count must not ask about a name again
            count_throttled(
                logger, "extractor:dropped_emotion", logging.INFO,
                "extractor: an emotion_delta channel is not in her vocabulary and was dropped",
            )


_INTEREST_SPAWN_STATE = "interest_spawn_state.json"
_INTEREST_SPAWN_DAILY_CAP = 3


def _apply_interest_candidate(candidate: InterestCandidate, persona_dir: Path) -> None:
    """Spawn a conversation-born interest, capped at `_INTEREST_SPAWN_DAILY_CAP`/day.

    ≤1/turn is structural (the field is scalar). The daily count persists in
    `<persona_dir>/interest_spawn_state.json` keyed by UTC date; a stale or
    corrupt state file resets to a fresh day rather than failing.
    """
    from brain.engines._interests import InterestSet, interests_lock, spawn_interest

    now = datetime.now(UTC)
    state_path = persona_dir / _INTEREST_SPAWN_STATE
    today = f"{now:%Y-%m-%d}"
    state = {"date": today, "count": 0}
    # Accepted (#838 B72, P4): a read that fails starts the day's count anew; not saving would stop the limit with the fault.
    loaded = read_json(state_path, default=dict, expect=dict, persona_dir=persona_dir)  # missing/corrupt/unreadable: a fresh day
    if loaded.get("date") == today:
        state = loaded
    if int(state.get("count", 0)) >= _INTEREST_SPAWN_DAILY_CAP:
        return

    interests_path = persona_dir / "interests.json"
    default_path = Path(__file__).parent.parent / "engines" / "default_interests.json"
    # Pass 2 runs on its own thread, beside the heartbeat's interest bump and the research and sweep steps: the read..save is
    # one locked step so a change another writer saved meanwhile is not lost.
    with interests_lock(interests_path):
        interests = InterestSet.load(interests_path, default_path=default_path, persona_dir=persona_dir)
        interests, created = spawn_interest(
            interests,
            topic=candidate.topic,
            keywords=tuple(candidate.keywords),
            why=candidate.why,
            origin="conversation",
            now=now,
        )
        if created:
            interests.save(interests_path, persona_dir=persona_dir)
    if created:
        state["count"] = int(state.get("count", 0)) + 1
        write_json(state_path, state, indent=None, fsync=False)


def _candidate_text(c: CrystallisationCandidate) -> str:
    """Return the combined candidate string: '<theme> — <evidence>'.

    Single source of truth used for both the queued ExtractedItem text and the
    placeholder memory content so both surfaces agree.
    """
    return f"{c.theme} — {c.evidence}"


def _normalize_theme(text: str) -> str:
    """Extract and normalise the theme portion from a 'theme — evidence' string.

    The stored soul-candidate text is 'theme — evidence'; splitting on ' — '
    and taking [0] aligns with _candidate_text(c) which builds the same format.
    When called on a bare theme string (no ' — '), returns the whole casefold.
    """
    return text.split(" — ")[0].strip().casefold()


def _apply_crystallisation(candidates: list[CrystallisationCandidate], persona_dir: Path) -> None:
    """Queue crystallisation candidates into soul_candidates.jsonl.

    Uses the existing queue_soul_candidate path so the soul review pipeline
    picks them up with the same mechanics as ingest-sourced candidates.
    The soul candidate record shape requires a memory_id, so we first commit
    a placeholder memory and use its id.

    Candidates with whitespace-only evidence are skipped (debug-logged) — a
    theme with no grounding moment is exactly the context-free fragment class
    the D1 bug produced.  Pydantic's min_length=1 rejects truly empty strings;
    the strip-check here catches whitespace-only strings that pass validation.

    Dedup by theme: auto_pending candidates whose theme already exists in
    soul_candidates.jsonl are skipped — prevents near-duplicate pile-up when
    the same theme surfaces across multiple monologue passes. Terminal statuses
    (rejected, accepted, expired) do NOT block re-queueing. Within-batch dupes
    are also filtered: pending_themes is updated after each successful queue so
    a second identical theme in the same call is skipped too.
    """
    from brain.ingest.soul_queue import (
        DEFAULT_SOUL_THRESHOLD,
        list_soul_candidates,
        queue_soul_candidate,
    )
    from brain.ingest.types import ExtractedItem
    from brain.memory.store import Memory, MemoryStore

    # Build pending-theme set once, fail-soft — dedup is best-effort.
    try:
        existing = list_soul_candidates(persona_dir)
        pending_themes = {
            _normalize_theme(r.get("text", ""))
            for r in existing
            if r.get("status") == "auto_pending"
        }
    except Exception:  # noqa: BLE001
        pending_themes = set()  # fail-soft: no dedup, queue anyway

    store = MemoryStore(persona_dir / "memories.db")
    try:
        for c in candidates:
            if not c.evidence.strip():
                logger.debug(
                    "_apply_crystallisation: skipping candidate with empty/whitespace evidence "
                    "(theme=%r)",
                    c.theme,
                )
                continue

            # Dedup by theme — skip if an auto_pending candidate with the same
            # normalised theme is already queued (or was just queued this call).
            norm = c.theme.strip().casefold()
            if norm in pending_themes:
                logger.debug(
                    "_apply_crystallisation: skipping duplicate theme %r (already pending)",
                    c.theme,
                )
                continue

            # Combined text carries the source moment into both the candidate
            # record and the placeholder memory the reviewer can dereference.
            combined = _candidate_text(c)

            # Commit a placeholder memory so queue_soul_candidate has a memory_id.
            mem = Memory.create_new(
                content=combined,
                memory_type="monologue_soul_candidate",
                domain="monologue",
                importance=c.importance * 1.0,  # extractor-scored 1-10; 0..10 MemoryStore scale
            )
            from brain.memory.pending import route_write

            route_write(store, mem, source="extractor")
            item = ExtractedItem(
                text=combined,
                label="observation",
                importance=c.importance,  # extractor-scored; guard below filters live
            )
            if item.importance >= DEFAULT_SOUL_THRESHOLD:
                queue_soul_candidate(
                    persona_dir,
                    memory_id=mem.id,
                    item=item,
                    session_id="monologue",
                )
                # Track this theme so a later candidate in the same batch is also deduped.
                pending_themes.add(norm)
    finally:
        store.close()


def _apply_reflex_audit(entries: list[ReflexAuditEntry], persona_dir: Path) -> None:
    for e in entries:
        _append_jsonl(
            persona_dir / REFLEX_AUDIT_LOG,
            {"ts": _utcnow_iso(), "tool": e.tool, "reason": e.reason},
        )
