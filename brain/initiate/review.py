"""Initiate review tick — orchestrator that ties emit + compose + audit + gates.

Single entry point: run_initiate_review_tick(persona_dir, provider, ...).

Per tick:
  1. Read up to cap_per_tick candidates from initiate_candidates.jsonl
  2. For each: run three-prompt pipeline (subject -> tone -> decision)
  3. If decision is a send, check the cost-cap gate
  4. For a send: remove the candidate from the queue, then write the audit row,
     then send. Otherwise (held, dropped, errored): write the row, then remove it

A send takes the candidate out of the queue BEFORE its audit row is written and
before it is sent (#838 B24): an entry that cannot be taken out is not sent, and
a filtered one is written to the draft space only once it is out. An entry that
cannot be taken out ends the tick: the next one would meet the same fault after
the same model calls. Accepted edge (P4): an app that stops in the moment after
taking an entry out loses that outreach (a voice proposal included), or that
line of the draft space.

Fault isolation: a per-candidate exception is logged + recorded as
decision="error"; the candidate is removed (not requeued) so the queue
doesn't accumulate poison rows. A fresh emission on the same source_id
will rejoin the queue if the underlying event is still relevant. A "not now" (a
ThrottleDeferred, or a failure while the bridge is stopping or the login is
expired) is no failure: the candidate stays queued and the refusal goes on (#1014).
"""

from __future__ import annotations

import json
import logging
import re
import secrets
import subprocess
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from brain import prompt_strings
from brain.chat.voice import read_own_voice, read_sound_voice
from brain.dev_constants import MONOLOGUE_UNRETRIEVED_TYPES
from brain.health.report import report_io_fault
from brain.initiate.adaptive import detect_drift
from brain.initiate.audit import (
    append_audit_row,
    append_d_call_row,
    read_recent_audit,
    read_recent_d_calls,
    run_calibration_closer_tick,
    update_audit_state,
)
from brain.initiate.compose import (
    compose_decision,
    compose_decision_voice_edit,
    compose_subject,
    compose_tone,
)
from brain.initiate.emit import (
    queue_key,
    read_candidates,
    remove_candidate,
    take_in_leftover_candidates,
    waits_on_a_leftover,
)
from brain.initiate.gates import check_send_allowed
from brain.initiate.memory import write_initiate_memory
from brain.initiate.reflection import (
    DDecision,
    DProviderError,
    DRateLimitError,
    DTimeoutError,
    ReflectionDeps,
    demote_to_draft_space,
)
from brain.initiate.reflection import (
    run as reflection_run,
)
from brain.initiate.resonance import run_resonance_tick
from brain.initiate.schemas import AuditRow, InitiateCandidate, make_audit_id
from brain.initiate.user_pattern import UserPresence
from brain.initiate.voice_edit import whole_lines, why_not_applicable, without_blank_edges
from brain.memory.store import MemoryStore
from brain.utils.log_throttle import without_messages

logger = logging.getLogger(__name__)

# Energy threshold for the soft rest gate on recall-resonance outbound.
# When body energy is at or below this value, recall_resonance is suppressed
# so she rests that autonomous source.  Other initiate sources (dreams,
# crystallizations) are unaffected — this is a targeted soft gate, not a
# global silence.  Fail-open: if body state is unreadable she keeps firing.
_REST_ENERGY_THRESHOLD: int = 3

# Text externalized to prompt_strings.toml [initiate.review] (issue #129 stage 2a).
_VOICE_EDIT_TONE_RENDERED_SEGMENTS = prompt_strings.register_segments(
    "initiate.review.voice_edit_tone_rendered_segments"
)


def _rest_state_from_energy(energy: float | None) -> bool:
    """Return True if the body is in a rest state (energy too low to reach out), comparing the unrounded level.

    Fail-open: None energy (unreadable body state) → False so a body-read
    failure never permanently silences recall-resonance outbound.
    """
    return energy is not None and energy <= _REST_ENERGY_THRESHOLD


def _build_send_history(persona_dir: Path, now: datetime) -> list[dict]:
    """Recent outbound shape for the decision prompt."""
    return [
        {
            "ts": row.ts,
            "urgency": "notify" if row.decision == "send_notify" else "quiet",
            "subject_preview": row.subject[:60],
        }
        for row in read_recent_audit(persona_dir, window_hours=24, now=now)
        if row.decision in ("send_notify", "send_quiet")
    ]


def _count_recalls(persona_dir: Path, memory_ids: list[str]) -> None:
    """One recall for each memory the model was shown, after its answer, as in a dream (#587, #1014). Fail-soft: a store
    error here can't cost the message."""
    try:
        store = MemoryStore(persona_dir / "memories.db", integrity_check=False)
        try:
            for memory_id in memory_ids:
                store.get(memory_id)
        finally:
            store.close()
    except Exception:  # json-io: ok -- #838 6.4, the shared open reports a refusal
        logger.exception("counting the recalls of a reach-out failed; the message goes on")


def _process_one_candidate(
    persona_dir: Path,
    candidate: InitiateCandidate,
    *,
    provider: Any,
    voice_template: str,
    now: datetime,
    user_name: str = "my user",
    companion_name: str,
    user_presence: UserPresence | None = None,
) -> bool:
    """Run the three-prompt pipeline on a single candidate, write audit, remove.

    True when the candidate could not be taken out of the queue, so the tick stops.

    Two routes by ``candidate.kind``:

    * ``message`` — full three-prompt path (subject -> tone -> decision)
      plus cost-cap gate for ``send_*`` decisions.
    * ``voice_edit_proposal`` — skip subject+tone (the proposal already
      carries the diff); use ``compose_decision_voice_edit`` with the
      current voice template + recent evolutions. Voice edits bypass the
      cost-cap gate (the daily reflection tick is the rate limiter).
    """
    from brain.bridge import cli_throttle, provider_auth
    from brain.bridge.cli_throttle import ThrottleDeferred

    audit_id = make_audit_id(now)
    # Read before the first model call and outside the `try`: an unreadable log raises here, so the candidate stays queued.
    send_history = [] if candidate.kind == "voice_edit_proposal" else _build_send_history(persona_dir, now)
    try:
        if candidate.kind == "voice_edit_proposal":
            proposal = candidate.proposal or {}
            subject = proposal.get("rationale", "voice edit proposal")
            tseg = _VOICE_EDIT_TONE_RENDERED_SEGMENTS
            tone_rendered = (
                tseg[0]
                + repr(proposal.get("old_text", ""))
                + tseg[1]
                + repr(proposal.get("new_text", ""))
                + tseg[2]
                + proposal.get("rationale", "")
                + tseg[3]
            )
            # Pull recent accepted voice evolutions so the decision prompt
            # can see Nell's evolution arc. Best-effort — a missing/locked
            # SoulStore degrades to "(no recent voice edits)".
            recent_evolutions: list[dict[str, Any]] = []
            try:
                from brain.soul.store import SoulStore

                soul_store = SoulStore(str(persona_dir / "crystallizations.db"))
                try:
                    recent_evolutions = [
                        {
                            "accepted_at": v.accepted_at,
                            "old_text": v.old_text,
                            "new_text": v.new_text,
                        }
                        for v in soul_store.list_voice_evolution()
                    ]
                finally:
                    soul_store.close()
            except Exception:  # json-io: ok -- #838 6.4, the shared open reports a refusal
                logger.exception(
                    "voice-edit review: SoulStore read failed for %s",
                    candidate.candidate_id,
                )
            current_voice = read_sound_voice(persona_dir)  # None: damaged, and the app is told so below
            decision_result = compose_decision_voice_edit(
                provider,
                proposal=proposal,
                current_voice_template=current_voice or "",
                recent_voice_evolutions=recent_evolutions,
                current_local_time=now,
                companion_name=companion_name,
                persona_dir=persona_dir,
            )
        else:
            # Hydrate semantic memory IDs into content excerpts. The compose
            # prompt needs the lived texture, not opaque "m_xyz" handles, or
            # the LLM has no signal to thread the message back to anything.
            # Best-effort: any failure falls back to the IDs so the pipeline
            # still produces *some* output rather than crashing the tick.
            excerpts: list[str]
            shown: list[str] = []
            try:
                mem_store = MemoryStore(
                    persona_dir / "memories.db",
                    integrity_check=False,
                )
                try:
                    excerpts = []
                    for mem_id in candidate.semantic_context.linked_memory_ids:
                        if len(shown) == 5:
                            break
                        mem = mem_store.get(mem_id, bump=False)  # counted as a recall below, once the model has answered
                        if mem is not None and mem.memory_type not in MONOLOGUE_UNRETRIEVED_TYPES:
                            excerpts.append(mem.content[:240])
                            shown.append(mem_id)
                finally:
                    mem_store.close()
            except Exception:  # json-io: ok -- #838 6.4, the shared open reports a refusal
                logger.exception(
                    "memory hydration for compose_subject failed; "
                    "using IDs as fallback for candidate %s",
                    candidate.candidate_id,
                )
                excerpts = list(candidate.semantic_context.linked_memory_ids[:5])
                shown = []  # the prompt holds only ids

            subject = compose_subject(
                provider,
                candidate,
                semantic_memory_excerpts=excerpts,
                companion_name=companion_name,
            )
            _count_recalls(persona_dir, shown)
            tone_rendered = compose_tone(
                provider,
                subject=subject,
                candidate=candidate,
                voice_template=voice_template,
                user_name=user_name,
                companion_name=companion_name,
                persona_dir=persona_dir,
            )
            decision_result = compose_decision(
                provider,
                rendered_message=tone_rendered,
                recent_send_history=send_history,
                current_local_time=now,
                voice_edit_acceptance_rate=None,
                companion_name=companion_name,
                persona_dir=persona_dir,
            )
    except ThrottleDeferred:
        # "Not now" (the bridge is stopping, the login expired) is no failure: the candidate stays queued, and the refusal
        # goes on to the central pass, which runs the job again instead of recording it as done (#1014).
        raise
    except Exception as exc:
        # The call that finds out fails instead of being refused; it is "not now" all the same. Only a login the provider
        # has marked expired counts, not the error text: the central pass waits for the next login check on that mark
        # alone, and without it would run the job again every minute.
        if cli_throttle.shutdown_requested():
            raise cli_throttle.ShutdownDeferred("bridge is stopping") from exc
        if provider_auth.login_expired():
            raise provider_auth.ProviderAuthDeferred("provider auth expired — deferred") from exc
        logger.exception("initiate composition failed for candidate %s", candidate.candidate_id)
        row = AuditRow(
            audit_id=audit_id,
            candidate_id=candidate.candidate_id,
            ts=now.isoformat(),
            kind=candidate.kind,
            subject="",
            tone_rendered="",
            decision="error",
            decision_reasoning=f"composition exception: {exc}",
            gate_check={"allowed": False, "reason": "composition_exception"},
            delivery=None,
        )
        append_audit_row(persona_dir, row)
        return not remove_candidate(persona_dir, candidate.candidate_id)

    final_decision = decision_result.decision
    final_reasoning = decision_result.reasoning
    gate_check: dict[str, Any] = {"allowed": True, "reason": None}

    # Voice-edit candidates are bucketed with `quiet` but bypass the cost-
    # cap gate — the daily reflection tick is the rate limiter (Task 14).
    if candidate.kind != "voice_edit_proposal" and final_decision in ("send_notify", "send_quiet"):
        urgency = "notify" if final_decision == "send_notify" else "quiet"
        allowed, reason = check_send_allowed(
            persona_dir, urgency=urgency, now=now, user_presence=user_presence
        )
        gate_check = {"allowed": allowed, "reason": reason}
        if not allowed:
            final_decision = "hold"
            final_reasoning = f"blocked_by_gate: {reason}"

    diff_payload: str | None = None
    old_text: str | None = None
    new_text: str | None = None
    if candidate.kind == "voice_edit_proposal":
        diff = proposal.get("diff")
        diff_payload = diff if isinstance(diff, str) and diff else None
        old_text, new_text = proposal.get("old_text"), proposal.get("new_text")
        # A missing or malformed text is never guessed at: "" and None are what `why_not_applicable` refuses.
        old_text = without_blank_edges(old_text) if isinstance(old_text, str) else ""
        new_text = without_blank_edges(new_text) if isinstance(new_text, str) else None
        old_text, new_text = whole_lines(old_text, new_text, diff_payload, current_voice or "")

    row = AuditRow(
        audit_id=audit_id,
        candidate_id=candidate.candidate_id,
        ts=now.isoformat(),
        kind=candidate.kind,
        subject=subject,
        tone_rendered=tone_rendered,
        decision=final_decision,
        decision_reasoning=final_reasoning,
        gate_check=gate_check,
        delivery=None,
        diff=diff_payload,
        old_text=old_text,
        new_text=new_text,
    )

    if final_decision in ("send_notify", "send_quiet"):
        # B24: out of the queue first, so it cannot be sent again; no row for a send that will not happen (the daily
        # limits and the pause between sends count the rows).
        if not remove_candidate(persona_dir, candidate.candidate_id):
            return True
        _record_send(persona_dir, row, at=now.isoformat())

        # Bridge event-bus publish — wakes the renderer's banner pipeline.
        # The ChatPanel listens for `initiate_delivered` and surfaces the
        # outreach inline; without this, the user never sees the message
        # the brain just decided to send. Best-effort: a publish failure
        # leaves the audit + memory rows intact so the next ambient recall
        # still has a record to surface.
        try:
            from brain.bridge import events

            events.publish(
                "initiate_delivered",
                audit_id=audit_id,
                body=tone_rendered,
                urgency="notify" if final_decision == "send_notify" else "quiet",
                state="delivered",
                timestamp=now.isoformat(),
                kind=candidate.kind,
                diff=diff_payload,
                old_text=old_text,
                new_text=new_text,
                cannot_apply=(
                    why_not_applicable(row, current_voice) if candidate.kind == "voice_edit_proposal" else None
                ),
            )
        except Exception:
            logger.exception(
                "publish initiate_delivered failed for audit %s (audit row still written)",
                audit_id,
            )

        # Episodic memory mirror — dual-write the lived-experience texture.
        # The audit row above is the durable forensic record; the memory
        # entry surfaces this outreach to ambient recall on later turns.
        # Failure here is degraded (no recall surface) but not fatal.
        try:
            from brain.persona_config import PersonaConfig
            from brain.pronouns import resolve as _resolve_pronouns

            try:
                _pron = _resolve_pronouns(
                    PersonaConfig.load(persona_dir / "persona_config.json", persona_dir=persona_dir).user_pronouns
                )
            except Exception:  # noqa: BLE001
                _pron = _resolve_pronouns(None)

            from brain.dev_constants import NUDGE_SCALE_FIX_PROGRESS_ROWS_DONE
            from brain.emotion.write_scale import writes_engine_scale
            from brain.initiate.reach_emotion import reach_emotions_for

            store = MemoryStore(persona_dir / "memories.db")
            try:
                # The reach-out's row goes straight to memories.db: the x10 fix's rows step (cut 1) rescales it (B1 PR 7).
                engine_scale = writes_engine_scale(persona_dir, store, cut=NUDGE_SCALE_FIX_PROGRESS_ROWS_DONE)
                write_initiate_memory(
                    store,
                    audit_id=audit_id,
                    subject=subject,
                    message=tone_rendered,
                    state="delivered",
                    ts=now.isoformat(),
                    user_name=user_name,
                    pronouns=_pron,
                    reach_emotions=reach_emotions_for(candidate.source, engine_scale=engine_scale),
                )
            finally:
                store.close()
        except Exception:  # json-io: ok -- #838 6.4, the shared open reports a refusal
            logger.exception("initiate memory write failed for audit %s", audit_id)
        return False

    append_audit_row(persona_dir, row)
    return not remove_candidate(persona_dir, candidate.candidate_id)


def _record_send(persona_dir: Path, row: AuditRow, *, at: str) -> None:
    """Write the audit row of a send and mark it delivered. The entry is already out of the queue, so a fault here is
    reported and never raised: the send goes on (#838 B24)."""
    try:
        if not append_audit_row(persona_dir, row):
            raise OSError("its record could not be written")
        if not update_audit_state(persona_dir, audit_id=row.audit_id, new_state="delivered", at=at):
            raise OSError("its record could not be marked as delivered")
    except Exception as exc:  # noqa: BLE001 - nothing here may stop the send
        logger.warning("initiate audit %s was not written", row.audit_id, exc_info=without_messages())
        # Accepted (#838 6.1): a read that failed under the two writes has its own row (what is wrong with the file) beside
        # this one (what follows). A lasting fault can reach the alarm sooner, which does no harm.
        report_io_fault(persona_dir, persona_dir / "initiate_audit.jsonl", exc, note="the message is sent all the same")


def run_initiate_review_tick(
    persona_dir: Path,
    *,
    provider: Any,
    voice_template: str,
    cap_per_tick: int = 3,
    now: datetime | None = None,
    user_presence: UserPresence | None = None,
    is_rest_state: bool = False,
    should_pause: Callable[[], bool] | None = None,
    paused_out: list[bool] | None = None,
) -> None:
    """Process up to cap_per_tick queued candidates through the pipeline.

    D-reflection runs between the candidate-fetch and the three-prompt
    composition loop.  Empty queue → D is skipped entirely.  Each
    candidate's D decision determines whether it reaches composition
    (promote) or draft_space.md (filter). The D-reflection gate itself is
    ONE batched call (2-plan §4.1: indivisible) — ``should_pause`` (INC-10,
    S14/S32) is checked only in the composition loop below, between
    candidates (item unit = one candidate); saved progress is
    ``initiate_candidates.jsonl`` itself (a promoted-and-composed candidate
    is removed from it by ``_process_one_candidate``/its callees, so a
    resumed pass never re-composes it).

    Fault-isolated per candidate: an exception in one candidate's
    processing does not block the others.
    """
    now = now or datetime.now(UTC)
    # Before anything reads the queue: files moved to damaged_files/ because they could not be read come back in (#838 2.3).
    # When damaged_files/ cannot be listed this raises, so the review and the two jobs below stand still until it can.
    held = take_in_leftover_candidates(persona_dir)
    try:
        run_calibration_closer_tick(persona_dir, now=now)
    except Exception:
        logger.exception("initiate review tick: could not bring the gate's track record up to date")
    run_resonance_tick(persona_dir, now=now, is_rest_state=is_rest_state)
    candidates = [
        c
        for c in read_candidates(persona_dir)
        if queue_key(c) not in held and not waits_on_a_leftover(persona_dir, c)
    ][:cap_per_tick]

    if not candidates:
        return
    _build_send_history(persona_dir, now)  # an unreadable log ends the tick here, before the gate's calls are paid for

    # --- D-reflection gate ---------------------------------------------------
    from brain.initiate.ambient import build_outbound_recall_block
    from brain.persona_config import PersonaConfig

    companion_name = persona_dir.name
    try:
        cfg = PersonaConfig.load(persona_dir / "persona_config.json", persona_dir=persona_dir)
        user_name = cfg.user_name or "you"
    except Exception:
        user_name = "you"

    try:
        outbound_block = build_outbound_recall_block(persona_dir, now=now) or "(no recent outbound)"
    except Exception:  # noqa: BLE001 — a block that cannot be built must never abort the review tick (#480)
        logger.warning("initiate review: could not build the outbound recall block", exc_info=True)
        outbound_block = "(no recent outbound)"
    voice_template_path = persona_dir / "voice.md"
    if voice_template_path.exists():
        voice_template = read_own_voice(persona_dir)
    tick_id = f"t_{now.strftime('%Y%m%dT%H%M%S')}_{secrets.token_hex(2)}"

    # #533 (S8, S11): one background slot for the whole tick, taken before the gate's providers are built and held
    # through every compose path (the 3-failure promote-all included), so the gate's own calls take a slot too. The
    # compose loop no longer takes its own: the slot is not re-entrant. A busy slot: no D call, nothing written.
    from brain.bridge import (
        cli_throttle,  # local import: avoids a circular dependency on brain.bridge
    )

    with cli_throttle.background_slot() as slot:
        if not slot:
            return  # deferred — cadence re-fires next tick

        # #154: the D-reflection gate is a classification/decision pass and must run on
        # Haiku, independent of `provider` (which feeds the compose pipeline below and
        # must stay on the persona's chat-quality model). Built fully internally, from
        # `persona_dir` (already this function's own first parameter) — no new parameter
        # is added anywhere in this chain (see the four-round history in this project's
        # guarded-change decisions log for why that matters here specifically).
        from brain.bridge.model_tier import (
            TIER_BACKGROUND_GENERATIVE,
            TIER_BACKGROUND_HOUSEKEEPING,
            build_tier_provider,
        )

        gate_provider = build_tier_provider(persona_dir, TIER_BACKGROUND_HOUSEKEEPING)
        # #533 (S6, S9): the retry escalates to the persona's background-writing model, Sonnet by default
        retry_provider = build_tier_provider(persona_dir, TIER_BACKGROUND_GENERATIVE)

        deps = ReflectionDeps(
            companion_name=companion_name,
            user_name=user_name,
            voice_template_path=voice_template_path,
            outbound_recall_block=outbound_block,
            haiku_call=_make_haiku_call(gate_provider),
            sonnet_call=_make_sonnet_call(retry_provider),
            now=now,
            tick_id=tick_id,
            persona_dir=persona_dir,
            gate_model=_label(gate_provider, TIER_BACKGROUND_HOUSEKEEPING),
            retry_model=_label(retry_provider, TIER_BACKGROUND_GENERATIVE),
        )

        from brain.bridge.cli_throttle import ThrottleDeferred

        try:
            result, dcall = reflection_run(candidates, deps=deps)
        except ThrottleDeferred as exc:
            # e.g. the provider's login is expired (ProviderAuthDeferred): a quiet defer,
            # not a failure. Nothing is recorded and every candidate stays queued, so the
            # 3-failure promote-all below is not reached; the cadence retries next tick.
            logger.info("initiate review: D-reflection deferred: %s", exc)
            return
        # candidate_index is the number the candidate was shown under in D's user message ("[1]", "[2]", ...), counting
        # from 1 (#841). The first decision for a candidate counts; one candidate gets one outcome.
        decided: dict[str, DDecision] = {}
        for d in result.decisions:
            if not 1 <= d.candidate_index <= len(candidates):
                logger.warning(
                    "D returned out-of-range candidate_index=%d (queue len=%d); skipping decision",
                    d.candidate_index,
                    len(candidates),
                )
            elif candidates[d.candidate_index - 1].candidate_id in decided:
                logger.warning(
                    "D returned a second decision for candidate_index=%d; keeping the first", d.candidate_index
                )
            else:
                decided[candidates[d.candidate_index - 1].candidate_id] = d
        # A candidate without a decision is recorded too (`decision` null): its impulse did come up.
        dcall.decisions = [
            {
                "candidate_id": c.candidate_id,
                "source": c.source,
                "source_id": c.source_id,
                "decision": d.decision if d else None,
                "confidence": d.confidence if d else None,
                "reason": d.reason if d else None,
            }
            for c in candidates
            for d in (decided.get(c.candidate_id),)
        ]
        append_d_call_row(persona_dir, dcall)

        if not result.decisions and dcall.failure_type is not None:
            # Failure-mode dispatch per spec §E.
            if dcall.failure_type in ("timeout", "provider_error"):
                # Walk d_call history newest-first to count consecutive failures.
                # append_d_call_row was already called above, so the current dcall
                # is included in read_recent_d_calls.  If we see 3 in a row,
                # fall through to promote-all so candidates aren't stranded.
                recent = list(read_recent_d_calls(persona_dir, window_hours=1, now=now))
                consecutive_failures = 0
                for r in reversed(recent):
                    if r.failure_type in ("timeout", "provider_error"):
                        consecutive_failures += 1
                        if consecutive_failures >= 3:
                            break
                    else:
                        break
                if consecutive_failures >= 3:
                    if cli_throttle.should_yield():  # #533 S20: chat began during D; compose nothing this tick
                        return
                    for c in candidates:
                        try:
                            stuck = _process_one_candidate(
                                persona_dir,
                                c,
                                provider=provider,
                                voice_template=voice_template,
                                now=now,
                                user_name=user_name,
                                companion_name=companion_name,
                                user_presence=user_presence,
                            )
                        except ThrottleDeferred:
                            raise  # the candidates after it would meet the same refusal (#1014)
                        except Exception:
                            logger.error(
                                "initiate review tick: unrecoverable error on candidate %s",
                                c.candidate_id,
                                exc_info=without_messages(),
                            )
                            continue
                        if stuck:
                            return
                    return
                # Fewer than 3 consecutive failures — passthrough retry.
                return
            if dcall.failure_type == "rate_limit":
                # Demote all to draft_space, remove from queue.
                for c in candidates:
                    synthetic = DDecision(
                        candidate_index=0,
                        decision="filter",
                        reason="rate_limit — D could not review this tick",
                        confidence="high",
                    )
                    if not remove_candidate(persona_dir, c.candidate_id):
                        return  # B24: not out, so no draft line: it would be written again at every tick
                    demote_to_draft_space(persona_dir, candidate=c, decision=synthetic, now=now)
                return
            if dcall.failure_type == "malformed_json":
                # Promote all — fall through to composition loop below.
                promote_ids = {c.candidate_id for c in candidates}
            else:
                # Unknown failure type — promote all as safe default.
                promote_ids = {c.candidate_id for c in candidates}
        else:
            promote_ids: set[str] = set()
            for c in candidates:
                d = decided.get(c.candidate_id)
                if d is not None and d.decision == "filter":
                    if not remove_candidate(persona_dir, c.candidate_id):
                        return  # B24: not out, so no draft line
                    demote_to_draft_space(persona_dir, candidate=c, decision=d, now=now)
                else:  # promoted, or not covered by a D decision (safe default)
                    promote_ids.add(c.candidate_id)

        # --- Three-prompt composition loop (promoted candidates only) -------
        # Yield to active chat before any LLM composition work (471f519e): a chat that began during D stops composing,
        # and the promoted candidates stay queued for the next tick, as a busy slot did before #533 (S20).
        if cli_throttle.should_yield():
            return
        for i, candidate in enumerate(candidates):
            if candidate.candidate_id not in promote_ids:
                continue
            try:
                if _process_one_candidate(
                    persona_dir,
                    candidate,
                    provider=provider,
                    voice_template=voice_template,
                    now=now,
                    user_name=user_name,
                    companion_name=companion_name,
                    user_presence=user_presence,
                ):
                    return
            except ThrottleDeferred:
                raise  # the candidates after it would meet the same refusal (#1014)
            except Exception:
                logger.exception(
                    "initiate review tick: unrecoverable error on candidate %s",
                    candidate.candidate_id,
                )
            if should_pause is not None and i < len(candidates) - 1 and should_pause():
                logger.info("initiate review tick: pausing between candidates for chat (INC-10)")
                if paused_out is not None:
                    paused_out.append(True)
                return

        # --- Drift check — emit operator-tier alert if D's promote-rate drifts ---
        # Runs only inside the throttle slot — a throttle-deferred tick also
        # skips drift detection intentionally (no candidates were processed, so
        # there are no new promote decisions to drift on).
        alert = detect_drift(persona_dir)
        if alert is not None:
            _emit_supervisor_event(
                {
                    "type": "d_reflection_drift_detected",
                    "ts": datetime.now(UTC).isoformat(),
                    "current_rate": alert.current_rate,
                    "historical_median": alert.historical_median,
                    "delta_sigma": alert.delta_sigma,
                }
            )


def _emit_supervisor_event(event: dict) -> None:
    """Emit a structured event to the supervisor telemetry channel.

    Routes through brain.bridge.events.publish when the event-bus is
    wired (supervisor runtime); falls back to a structured logger.warning
    so the event is never silently swallowed in test or offline contexts.
    The event is operator-tier (no user-facing surface).
    """
    try:
        from brain.bridge import events

        events.publish(event["type"], **{k: v for k, v in event.items() if k != "type"})
    except Exception:
        logger.warning("supervisor_event %s", json.dumps(event, ensure_ascii=False))


# A rate limit is recognised by the structured status the provider formats
# (`api_error_status=429`), a 429 named as an API/HTTP error, or the CLI's own
# limit wording ("You've hit your session limit", "You're out of extra usage",
# "5-hour limit reached"). A bare "429" / "rate" substring also matched "generate",
# "separate" and any number containing 429, and a rate-limit result demotes the
# whole queue to draft space (see run_initiate_review_tick), so every match is
# phrase-bound. `rate_limit_event` is excluded: it is the name of a routine
# stream frame that `_stdout_shape` lists in unrelated parse-failure details.
_RATE_LIMIT_RE = re.compile(
    r"api_error_status\s*[=:]\s*429\b"
    r"|\bapi error\b[^\n]{0,40}?\b429\b"
    r"|\bhttp[ /]*429\b"
    r"|\bstatus[ =:]+429\b"
    r"|\btoo many requests\b"
    r"|\brate[ _-]?limit(?!_event)(?:ed|s|ing)?(?![a-z])"
    r"|\b(?:session|usage|weekly|daily|monthly|opus|sonnet|haiku|\d+-(?:hour|day)) limit\b"
    r"|\b(?:hit|reached) your (?:(?:session|usage|weekly|daily|monthly|opus|sonnet) )?limit\b"
    r"|\bout of (?:extra )?usage\b"
)


def _is_rate_limit_text(msg: str) -> bool:
    """True if a (lower-cased) provider error message reports a rate / usage limit."""
    return _RATE_LIMIT_RE.search(msg) is not None


def _label(provider: Any, tier: str) -> str | None:
    """The model a provider would run, for the D row's `model` (#533, S10): best effort, None when not a string."""
    from brain.bridge.model_tier import model_label_for_provider

    try:
        label = model_label_for_provider(provider, tier)
    except Exception:  # noqa: BLE001 - a label must never break the tick
        return None
    return label if isinstance(label, str) else None


def _make_haiku_call(provider: Any):
    """Return an LLMCall wrapper around `provider` using the Haiku model tier.

    Signature: (*, system, user) -> (text, latency_ms, tokens_in, tokens_out).

    The v0.0.9 LLMProvider.generate(prompt, *, system) API returns only text.
    Latency is measured client-side; tokens_in / tokens_out are 0 (not available
    via the CLI surface — telemetry still works for latency + failure tracking).

    Exception mapping per spec §E:
      subprocess.TimeoutExpired / TimeoutError  → DTimeoutError
      rate-limit text (_is_rate_limit_text)     → DRateLimitError
      ThrottleDeferred (incl. auth deferral)    → re-raised unchanged: a quiet
                                                  defer, not a failure (#246)
      any other exception                        → DProviderError
    """
    # local import: avoids a circular dependency on brain.bridge
    from brain.bridge.cli_throttle import ThrottleDeferred

    def _call(*, system: str, user: str) -> tuple[str, int, int, int]:
        start = time.monotonic()
        try:
            text = provider.generate(user, system=system)
        except (TimeoutError, subprocess.TimeoutExpired) as exc:
            # Catch both Python TimeoutError and subprocess.TimeoutExpired.
            raise DTimeoutError(str(exc)) from exc
        except ThrottleDeferred:
            # Includes ProviderAuthDeferred (expired login): not a provider failure.
            # run_initiate_review_tick turns it into a quiet no-op, so it is never
            # recorded as a dcall failure and never counts toward the 3-failure promote-all.
            raise
        except Exception as exc:
            if _is_rate_limit_text(str(exc).lower()):
                raise DRateLimitError(str(exc)) from exc
            raise DProviderError(str(exc)) from exc
        latency_ms = int((time.monotonic() - start) * 1000)
        return text, latency_ms, 0, 0

    return _call


def _make_sonnet_call(provider: Any):
    """Return the LLMCall wrapper for D's retry around `provider`, the generative tier's provider (#533).

    `run_initiate_review_tick` builds that provider with
    ``build_tier_provider(persona_dir, TIER_BACKGROUND_GENERATIVE)``: the persona's
    background-writing model, Sonnet by default. The wrapping itself (latency,
    exception mapping, a quiet re-raise of ThrottleDeferred) is _make_haiku_call's.
    """
    return _make_haiku_call(provider)
