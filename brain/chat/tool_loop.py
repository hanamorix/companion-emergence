"""SP-6 tool loop — provider.chat() → dispatch → repeat.

Ported from OG NellBrain/nell_bridge.py:run_tool_loop (lines 243-301).

Key differences from OG:
  - Uses brain.bridge.chat.ChatMessage / ChatResponse typed objects (not dicts)
  - Uses brain.tools.dispatch.dispatch() (not nell_tools.dispatch())
  - No model param — provider encapsulates the model choice per SP-1
  - tool_calls is a tuple[ToolCall, ...] on ChatResponse (not raw dicts)
"""

from __future__ import annotations

import json
import logging
import traceback
from datetime import UTC, datetime
from itertools import count
from pathlib import Path
from typing import Any

from brain.attunement.ambient import select_surfaceable_patterns
from brain.attunement.budget import consume_call as _attunement_consume_call
from brain.attunement.budget import get_remaining as _attunement_budget_remaining
from brain.attunement.budget import lock as _attunement_budget_lock
from brain.attunement.crystallise import check_crystallisations
from brain.attunement.detector import run_detector, should_run_detector
from brain.attunement.store import (
    BufferTurn,
    mark_addressed,
    merge_into_learned,
    read_learned_patterns,
    write_current_read,
)
from brain.bridge.chat import ChatMessage, ChatResponse
from brain.bridge.cli_throttle import ThrottleDeferred
from brain.bridge.provider import LLMProvider
from brain.chat import pass2_queue
from brain.chat.extractor import apply_side_effects, extract_from_thinking
from brain.chat.reflection_gate import should_reflect
from brain.chat.tool_recruit import tools_for_capability
from brain.health.json_io import append_jsonl
from brain.memory.hebbian import HebbianMatrix
from brain.memory.store import MemoryStore
from brain.tools import MONOLOGUE_TOOLS, NELL_TOOL_NAMES
from brain.tools.dispatch import dispatch
from brain.tools.naming import (
    asks_for_thoughts_of,
    fill_tool_prefix,
    fill_tool_result,
    tool_prefix_of,
)
from brain.tools.schemas import build_schemas
from brain.utils.log_throttle import count_throttled

logger = logging.getLogger(__name__)

_pass2_counter = count(1)
_attunement_counter = count(1)

MAX_TOOL_ITERATIONS = 4
# The attunement window caps how many recent user turns the detector sees.
# It is independent of the time-based reflection debounce in reflection_gate.py.
_ATTUNEMENT_WINDOW = 8

# #93: re-offering one of these after it already fired this turn duplicates a
# real artefact — a second monologue trace, a second pending write, a second
# memory/journal/work row. Read-only tools are safe to call again with
# different arguments and stay available. reach_for_capability is here for a
# different reason: the rerun prompt explicitly tells her not to reach again,
# so the toolset should agree with the instruction.
_NEVER_REOFFER: frozenset[str] = frozenset({
    "add_journal",
    "add_memory",
    "propose_write",
    "record_monologue",
    "save_work",
    "reach_for_capability",
})


def run_pass2_monologue(
    *,
    monologue_text: str,
    visible_reply: str,
    recent_user_msgs: tuple[str, ...],
    persona_dir: Path,
) -> None:
    """The monologue pass-2 run body — UNCHANGED from the pre-INC-8 closure
    that used to live inside ``_spawn_pass2`` (S76: same operations, just a
    named top-level function now so ``pass2_queue._dispatch`` can call it
    by "kind" instead of the queue holding an unpicklable/unserializable
    closure). Called once per queued ``"monologue"`` record; a pass-2
    crash/restart repeat (see ``pass2_queue.drain_all_locked``'s
    pop-after-process step) can call this twice for one logical item."""
    try:
        from brain.bridge.model_tier import TIER_BACKGROUND_CLASSIFIER, build_tier_provider

        out = extract_from_thinking(
            provider=build_tier_provider(persona_dir, TIER_BACKGROUND_CLASSIFIER),
            monologue_blocks=(monologue_text,),
            visible_reply=visible_reply,
            recent_turn_context=recent_user_msgs,
            persona_dir=persona_dir,
        )
        apply_side_effects(out, persona_dir=persona_dir)
    except ThrottleDeferred:
        raise  # #456/#473: the record stays at the queue head for a later drain
    except Exception:  # noqa: BLE001
        logger.exception("pass-2 monologue extraction failed")


def _spawn_pass2(
    *,
    provider: LLMProvider,
    monologue_text: str,
    visible_reply: str,
    recent_user_msgs: tuple[str, ...],
    persona_dir: Path,
) -> None:
    """Enqueue pass-2 onto the persisted pass2_queue (INC-8: a serializable
    record, not a closure — see ``pass2_queue.py``'s module docstring). The
    worker drains the queue serially via cli_throttle (yields to
    interactive chat, respects the background-concurrency cap). Raw
    monologue text is persisted synchronously before this call, so a
    not-yet-drained item is durable across a restart (INC-8), not lost.

    ``provider`` is accepted but no longer used for the extraction call itself
    (#154): pass-2 extraction is a classifier-tier operation and must not
    inherit the live chat provider this parameter historically carried.
    ``run_pass2_monologue`` builds its own ``TIER_BACKGROUND_CLASSIFIER``
    provider from ``persona_dir`` instead. The parameter is kept (not
    removed) so existing callers/tests are unaffected — a signature change
    here is exactly the class of break #154's initiate/review.py rework hit
    four times running.
    """
    next(_pass2_counter)  # kept for label-numbering parity with prior behaviour
    record = {
        "id": pass2_queue.new_record_id(),
        "kind": "monologue",
        "monologue_text": monologue_text,
        "visible_reply": visible_reply,
        "recent_user_msgs": list(recent_user_msgs),
    }
    pass2_queue.enqueue(record, persona_dir=persona_dir)


def _attunement_now_iso() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _log_attunement_error(persona_dir: Path, turn_id: str, exc: BaseException) -> None:
    entry = {
        "ts": _attunement_now_iso(),
        "turn_id": turn_id,
        "error": str(exc),
        "traceback": traceback.format_exc(),
    }
    append_jsonl(persona_dir / "attunement_errors.jsonl", entry)


def _run_attunement_pass2(
    persona_dir: Path,
    turn_id: str,
    user_message: str,
    reply_text: str,
    buffer_slice: list[BufferTurn],
    write_read: bool = True,
) -> None:
    """``write_read`` False (queued work that may be older than work already run) leaves ``current_read.json`` alone."""
    try:
        user_name = ""
        user_pronouns = None
        try:  # same fail-soft PersonaConfig read as build_system_message
            from brain.persona_config import PersonaConfig

            cfg = PersonaConfig.load(persona_dir / "persona_config.json", persona_dir=persona_dir)
            user_name = cfg.user_name or ""
            user_pronouns = cfg.user_pronouns
        except Exception:  # noqa: BLE001
            pass
        # #473: check the daily budget now (read-only); charge it only after a detector call that was not refused
        # (success or another failure). The budget lock makes the check-then-charge one step (review O-7).
        with _attunement_budget_lock(persona_dir):
            if _attunement_budget_remaining(persona_dir, now=datetime.now(UTC)) <= 0:
                # Budget exhausted: this turn's attunement read is dropped, not queued again (#501).
                count_throttled(
                    logger, "attunement:daily_budget", logging.INFO,
                    "attunement: no daily budget left; this turn's read is skipped",
                )
                return
            # #830: offer the detector the patterns her prompt could show, by the same selection, read now (not stored on the
            # queued record). It can differ from what she saw: accepted.
            shown_patterns = select_surfaceable_patterns(read_learned_patterns(persona_dir))
            output = run_detector(
                buffer_slice=buffer_slice,
                reply_text=reply_text,
                companion_name=persona_dir.name,
                user_name=user_name,
                user_pronouns=user_pronouns,
                persona_dir=persona_dir,
                shown_patterns=shown_patterns,
            )
            _attunement_consume_call(persona_dir, now=datetime.now(UTC))
        if write_read:
            write_current_read(persona_dir, output.current_read)
        merge_into_learned(
            persona_dir,
            output.pattern_candidates,
            buffer_slice,
            now_iso=_attunement_now_iso(),
        )
        mark_addressed(persona_dir, output.addressed_pattern_ids, now_iso=_attunement_now_iso())
        check_crystallisations(persona_dir, now_iso=_attunement_now_iso())
    except ThrottleDeferred:
        raise  # #456/#473: no error row; the record stays at the queue head
    except Exception as exc:  # noqa: BLE001 — error isolation by design
        _log_attunement_error(persona_dir, turn_id, exc)


def _spawn_pass2_attunement(
    persona_dir: Path,
    turn_id: str,
    user_message: str,
    reply_text: str,
    buffer_slice: list[BufferTurn],
) -> None:
    """Enqueue the attunement pass-2 onto the persisted pass2_queue (INC-8:
    a serializable record, not a closure).

    Mirrors _spawn_pass2 — enqueues rather than spawning a per-turn daemon
    thread.  No-ops when the detector gate says this turn doesn't warrant a
    full attunement run (salience / reflection-gate short-circuit).
    """
    if not should_run_detector(buffer_slice, user_message, reply_text):
        return
    next(_attunement_counter)  # kept for label-numbering parity with prior behaviour
    record = {
        "id": pass2_queue.new_record_id(),
        "kind": "attunement",
        "turn_id": turn_id,
        "user_message": user_message,
        "reply_text": reply_text,
        "buffer_slice": [{"id": bt.id, "content": bt.content} for bt in buffer_slice],
    }
    pass2_queue.enqueue(record, persona_dir=persona_dir)


def _buffer_slice_from_messages(messages: list[ChatMessage]) -> list[BufferTurn]:
    """Build a recent-window BufferTurn slice from the user messages.

    Capped to the last _ATTUNEMENT_WINDOW user turns: the detector reads tone /
    cadence / mood from recent conversation, so the full multi-day buffer is
    both unnecessary and the #2 cost driver (a full-history-sized Haiku prompt
    every pass). The id is the index within the windowed slice — only needs to
    be stable within the single run_detector call it's passed to.
    """
    user_msgs = [m for m in messages if m.role == "user" and m.content_text().strip()]
    recent = user_msgs[-_ATTUNEMENT_WINDOW:]
    return [BufferTurn(id=f"msg-{i}", content=m.content_text()) for i, m in enumerate(recent)]


def monologue_texts(invocations: list[dict]) -> list[str]:
    """The thought of each captured record_monologue call, in call order."""
    return [
        inv["monologue_text"]
        for inv in invocations
        if inv.get("name") == "record_monologue" and inv.get("monologue_text")
    ]


def _find_monologue_text(invocations: list[dict]) -> str | None:
    """The first captured thought, if any."""
    return next(iter(monologue_texts(invocations)), None)


def build_tools_list(
    companion_name: str,
    *,
    allowed: list[str] | None = None,
    tool_prefix: str = "",
    thoughts: bool = True,
) -> list[dict]:
    """Build the tool schema list for provider.chat(tools=...).

    Wraps schemas in the {"type": "function", "function": <schema>} shape
    that Ollama accepts natively and the MCP server registers as tool
    descriptions for the Claude path.

    Parameters
    ----------
    companion_name:
        The companion's name — used to parameterise tool descriptions.
    allowed:
        Optional allowlist of tool names.  When provided, only tools whose
        names appear in *allowed* are included.  ``None`` (default) returns
        the full suite; existing callers are unaffected.
    thoughts:
        ``False`` leaves out the monologue tools, for a model that declines to write out its thinking (#416). Not done
        through *allowed*: the loop compares that list with the full suite to tell a slim turn.
    """
    schemas = build_schemas(companion_name, tool_prefix=tool_prefix)
    names: tuple[str, ...] | list[str]
    if allowed is None:
        names = NELL_TOOL_NAMES
    else:
        allowed_set = set(allowed)
        names = [n for n in NELL_TOOL_NAMES if n in allowed_set]
    if not thoughts:
        names = [n for n in names if n not in MONOLOGUE_TOOLS]
    return [{"type": "function", "function": schemas[name]} for name in names if name in schemas]


def _maybe_recruit_and_rerun(
    last_response: ChatResponse,
    invocations: list[dict],
    *,
    messages: list[ChatMessage],
    provider: LLMProvider,
    persona_dir: Path,
    companion_name: str,
    recruited_allowed: list[str] | None,
    chat_options: dict | None = None,
) -> ChatResponse | None:
    """If the model reached for a withheld faculty, re-invoke ONCE with the full
    tool suite so it can complete the reach this turn.

    Returns the new ChatResponse, or None to keep the original.
    Fails safe: errors → None (keep original reply, never crash the turn).
    The expansion is bounded to one because the re-run result is returned
    directly — it is NOT fed back into the recruit-check loop.

    Side effect: extends `invocations` in place with any tool calls the
    re-invoke dispatched.
    """
    reached = any(inv.get("name") == "reach_for_capability" for inv in invocations)
    if not reached or recruited_allowed is None:
        return None
    # Only expand if we were actually running a SLIM set (not already the full suite).
    if set(recruited_allowed) >= set(NELL_TOOL_NAMES):
        return None
    try:
        # Scope the re-invoke to the capability she reached for, not the full suite.
        # invocations entries carry "arguments" as a dict on both the tool_calls path
        # (tc.arguments is a dict) and the dispatched_invocations MCP path.
        reach_inv = next(
            (inv for inv in invocations if inv.get("name") == "reach_for_capability"),
            None,
        )
        capability = (reach_inv.get("arguments") or {}).get("capability", "") if reach_inv else ""
        # #93: only already-fired tools that are ALSO in _NEVER_REOFFER get
        # excluded — read-only tools (search_memories, etc.) stay offered even
        # if already called this turn. tools_for_capability itself is left
        # alone: its unknown-capability → full-suite branch is the agency
        # safety-valve, and it still applies, minus whatever must not repeat.
        already_fired = {inv.get("name") for inv in invocations}
        allowed_now = [
            t
            for t in tools_for_capability(capability)
            if t not in already_fired or t not in _NEVER_REOFFER
        ]
        if not allowed_now:
            return None
        prefix = tool_prefix_of(provider)
        tools = build_tools_list(
            companion_name, allowed=allowed_now, tool_prefix=prefix, thoughts=asks_for_thoughts_of(provider)
        )
        # Tell the model it already reached, so it uses the real tool now instead of re-reaching.
        rerun_messages = list(messages) + [
            ChatMessage(
                role="user",
                content=("[The faculty you reached for is now available to you this turn. "
                         f"Call the specific tool you need now (e.g. {prefix}search_memories, "
                         f"{prefix}read_file): do not call {prefix}reach_for_capability again.]"),
            )
        ]
        rerun = provider.chat(
            rerun_messages,
            tools=tools,
            options={"persona_dir": str(persona_dir), **(chat_options or {})},
        )
        if rerun.dispatched_invocations:
            invocations.extend(rerun.dispatched_invocations)
        return rerun
    except Exception:  # noqa: BLE001 — fail safe: keep original reply, never crash the turn
        logger.exception("recruit-on-reach re-invoke failed; keeping original reply")
        return None


def run_tool_loop(
    messages: list[ChatMessage],
    *,
    provider: LLMProvider,
    tools: list[dict] | None,
    store: MemoryStore,
    hebbian: HebbianMatrix,
    persona_dir: Path,
    companion_name: str,
    recruited_allowed: list[str] | None = None,
    max_iterations: int = MAX_TOOL_ITERATIONS,
    signal=None,
    chat_options: dict | None = None,
    session_id: str | None = None,
) -> tuple[ChatResponse, list[dict]]:
    """Loop: provider.chat() → if tool_calls, dispatch each → retry.

    Up to max_iterations. On final iteration if still requesting tool_calls,
    force one more pass with tools=None to obligate a content response.

    Parameters
    ----------
    messages:
        Current conversation history including the system message and
        the user's latest turn. Modified in-place as tool calls are appended.
    provider:
        LLMProvider instance — encapsulates model and API surface.
    tools:
        Tool schemas list (from build_tools_list()) or None to disable tools.
    store, hebbian, persona_dir:
        Injected into each tool dispatch call.
    max_iterations:
        Maximum tool-call cycles before forcing a content-only response.

    Returns
    -------
    (final_response, invocations)
      - final_response: ChatResponse with content set (tool_calls may be empty)
      - invocations: list of dicts. Two shapes land in this list; both now
        carry `outcome` (#96/#102):
        - in-process dispatch (the `for tc in last_response.tool_calls` loop
          below — the OllamaProvider path):
          {name, arguments, result_summary, outcome, error?}
          outcome is one of "ok" (dispatched and returned normally), "refused"
          (returned an {"error": ...} result — e.g. a write_guard denial —
          rather than raising), or "error" (dispatch raised; record["error"]
          is set).
        - provider-dispatched invocations (`last_response.dispatched_invocations`
          — the ClaudeCliProvider path, where tools already ran inside the CLI
          subprocess): written by brain/mcp_server/tools.py::_call_tool via
          brain/mcp_server/audit.py::log_invocation (same "ok"/"refused"/"error"
          classification as the in-process path) and read back by
          brain/bridge/provider.py::_read_audit_lines_since as
          {name, arguments, result_summary, error?, outcome?}. A legacy log
          line written before this fix simply omits the `outcome` key rather
          than carrying it as null — a consumer should check for the key's
          presence, not assume every record has one.
    """
    invocations: list[dict[str, Any]] = []
    last_response = ChatResponse(content="", tool_calls=(), raw=None)

    # #80: this function's own `session_id` parameter is always populated by
    # engine.py, unlike chat_options's optional "session_id" key (only set
    # there on the volatile-suffix path) — merge it into chat_options ONCE so
    # every downstream use below (call_options, the final forced pass, and the
    # _maybe_recruit_and_rerun call) reliably carries it into provider.chat()/
    # chat_stream()'s options, where a _PROVIDER_TOOLS MCP tool (compact_history)
    # needs it to resolve its session. No-op when chat_options already carried
    # the same value (today's common case).
    if session_id is not None:
        chat_options = {**(chat_options or {}), "session_id": session_id}

    # Per-call provider options. chat_options carries the Option A+ volatile
    # suffix (+ include_block_clock / session_id) when the caller supplied it;
    # merged with persona_dir so every provider.chat() in the loop sends the
    # same volatile tail the system message used to carry pre-change. (The final
    # forced pass below deliberately omits persona_dir to preserve its
    # pre-change no-usage-log behaviour — see there.)
    call_options: dict[str, Any] = {"persona_dir": str(persona_dir), **(chat_options or {})}

    # Recruit-on-reach double-stream guard (bug #4): only a slim (recruitable)
    # toolset can trigger a recruit re-invoke, and in the live WS path BOTH the
    # first pass and the rerun stream their text to the client → the user sees
    # pass-1 preamble + rerun answer concatenated. On recruitable turns we
    # SUPPRESS the first pass's streaming (buffer it) so exactly one reply
    # reaches the WS: if a reach re-invoke happens the rerun streams the real
    # answer; if not, we flush the buffered reply once via emit_text. Full-
    # toolset turns are unchanged (no rerun is ever possible → stream live).
    recruitable = recruited_allowed is not None and set(recruited_allowed) < set(NELL_TOOL_NAMES)
    loop_options = {**call_options, "suppress_stream": True} if recruitable else call_options

    for _iteration in range(max_iterations):
        last_response = provider.chat(
            messages,
            tools=tools,
            options=loop_options,
        )
        # Provider-dispatched invocations (claude-cli MCP path): tools
        # already ran inside the subprocess. Surface them for telemetry
        # without re-dispatching.
        if last_response.dispatched_invocations:
            invocations.extend(last_response.dispatched_invocations)
        if not last_response.tool_calls:
            # ONE-SHOT recruit-on-reach: if the model called reach_for_capability
            # while running on a slim tool set, re-invoke once with the full suite
            # so it can complete the action this turn.  Bounded to one expansion;
            # fails safe (error → keep original reply, never crash the turn).
            recruited = _maybe_recruit_and_rerun(
                last_response,
                invocations,
                messages=messages,
                provider=provider,
                persona_dir=persona_dir,
                companion_name=companion_name,
                recruited_allowed=recruited_allowed,
                chat_options=chat_options,
            )
            if recruited is not None:
                last_response = recruited
            elif recruitable:
                # No reach happened, so the buffered (stream-suppressed) first
                # pass is the final reply — flush it to the WS exactly once.
                # emit_text is the _StreamingProxy word-chunk push; on the
                # non-WS/real-provider path it's absent and this is a no-op.
                emit_text = getattr(provider, "emit_text", None)
                if callable(emit_text):
                    emit_text(last_response.content or "")
            # Pass-2 spawns fire against the FINAL response (after any recruit re-invoke).
            monologue_text = _find_monologue_text(invocations)
            if monologue_text:
                _spawn_pass2(
                    provider=provider,
                    monologue_text=monologue_text,
                    visible_reply=last_response.content or "",
                    recent_user_msgs=tuple(
                        m.content_text() for m in messages if m.role == "user"
                    )[-2:],
                    persona_dir=persona_dir,
                )
            if signal is None or should_reflect(signal, persona_dir, kind="attunement"):
                _spawn_pass2_attunement(
                    persona_dir,
                    turn_id=f"turn-{len(messages)}",
                    user_message=next(
                        (m.content_text() for m in reversed(messages) if m.role == "user"), ""
                    ),
                    reply_text=last_response.content or "",
                    buffer_slice=_buffer_slice_from_messages(messages),
                )
            return last_response, invocations

        # Append the assistant turn that contained the tool_calls so the
        # model can see its own request on the next iteration.
        assistant_turn = ChatMessage(
            role="assistant",
            content=last_response.content or "",
            tool_calls=last_response.tool_calls,
        )
        messages.append(assistant_turn)

        for tc in last_response.tool_calls:
            record: dict[str, Any] = {
                "name": tc.name,
                "arguments": tc.arguments,
            }
            try:
                result = fill_tool_result(
                    dispatch(
                        tc.name,
                        tc.arguments,
                        store=store,
                        hebbian=hebbian,
                        persona_dir=persona_dir,
                        provider=provider,
                        session_id=session_id,
                    ),
                    tool_prefix_of(provider),
                )
                record["result_summary"] = _summarize_result(result)
                # #96: a tool that RETURNS {"error": ...} is a refusal, not a
                # success — write_guard denials come back this way rather than
                # raising, so a refused propose_write was indistinguishable
                # from a committed one in the invocation record.
                record["outcome"] = (
                    "refused" if isinstance(result, dict) and result.get("error") else "ok"
                )
                # record_monologue returns {"ok": True, "monologue_text": ...} on
                # success so _find_monologue_text can locate it and spawn pass 2.
                if isinstance(result, dict) and result.get("monologue_text"):
                    record["monologue_text"] = result["monologue_text"]
                # In-process-path parity with the cli path's audit surfacing: a
                # viewable-image read returns a stored_image block; carry its
                # content-addressed rel_path on the invocation record (never
                # base64) so the engine persists it into the durable buffer.
                if isinstance(result, dict) and isinstance(result.get("stored_image"), dict):
                    rel_path = result["stored_image"].get("rel_path")
                    if rel_path:
                        record["stored_image_path"] = rel_path
                tool_content = json.dumps(result, default=str, ensure_ascii=False)
            except Exception as exc:  # noqa: BLE001
                logger.warning("tool dispatch error: %s — %s", tc.name, exc)
                error = fill_tool_prefix(str(exc), tool_prefix_of(provider))
                record["error"] = error
                record["result_summary"] = f"error: {error}"
                record["outcome"] = "error"
                tool_content = json.dumps({"error": error})

            invocations.append(record)
            messages.append(
                ChatMessage(
                    role="tool",
                    content=tool_content,
                    tool_call_id=tc.id,
                )
            )

    # Hit iteration cap — force a final pass with no tools so the model
    # is obligated to produce a content response (per OG pattern).
    # Pass chat_options (volatile suffix) but NOT persona_dir, preserving the
    # pre-change behaviour where this forced pass did not log usage; the
    # volatile tail still rides along so the model keeps the same context the
    # system message used to carry.
    logger.warning("tool loop hit max_iterations=%d", max_iterations)
    last_response = provider.chat(messages, tools=None, options=(chat_options or None))
    monologue_text = _find_monologue_text(invocations)
    if monologue_text:
        _spawn_pass2(
            provider=provider,
            monologue_text=monologue_text,
            visible_reply=last_response.content or "",
            recent_user_msgs=tuple(
                m.content_text() for m in messages if m.role == "user"
            )[-2:],
            persona_dir=persona_dir,
        )
    if signal is None or should_reflect(signal, persona_dir, kind="attunement"):
        _spawn_pass2_attunement(
            persona_dir,
            turn_id=f"turn-{len(messages)}-cap",
            user_message=next(
                (m.content_text() for m in reversed(messages) if m.role == "user"), ""
            ),
            reply_text=last_response.content or "",
            buffer_slice=_buffer_slice_from_messages(messages),
        )
    return last_response, invocations


def _summarize_result(result: Any, max_chars: int = 140) -> str:
    """Compact single-line preview for invocation metadata."""
    try:
        s = json.dumps(result, default=str, ensure_ascii=False)
    except (TypeError, ValueError):
        s = str(result)
    s = s.replace("\n", " ").strip()
    return s if len(s) <= max_chars else s[:max_chars] + "…"
