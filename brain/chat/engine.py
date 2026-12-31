"""SP-6 chat engine — the keystone.

respond() is the single public entry point. It wires together:
  - voice.md (persona identity)
  - daemon state (residue from dream/heartbeat/reflex/research)
  - soul store (permanent crystallizations)
  - memory store (emotion state, memory search)
  - tool loop (provider.chat() + SP-3 dispatch)
  - ingest buffer (SP-4 persistence so chats become memories)

OG reference:
  - nell_bridge.py:run_tool_loop + _build_system_message + _persist_turn
  - nell_bridge_session.py:SessionState

Every error in the persistence path is caught and logged; it must never
break the response delivered to the user.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path

from brain.body.session_hours import _SESSION_GAP_MINUTES
from brain.bridge.chat import ChatMessage
from brain.bridge.provider import LLMProvider
from brain.chat import reply_leaks, say_vs_do
from brain.chat.budget import apply_budget
from brain.chat.prompt import (
    _load_user_name,
    build_static_system_message,
    build_volatile_context,
)
from brain.chat.salience import assess_salience
from brain.chat.session import (
    SessionState,
    create_session,
    persist_turns_following_successor,
)
from brain.chat.tool_loop import build_tools_list, monologue_texts, run_tool_loop
from brain.chat.tool_recruit import select_tools
from brain.chat.voice import load_voice
from brain.engines.daemon_state import load_daemon_state
from brain.ingest.buffer import _now_iso as buffer_now_iso
from brain.ingest.buffer import extract_lock_path, read_cursor, read_session
from brain.initiate import presence_state
from brain.memory.hebbian import HebbianMatrix
from brain.memory.store import MemoryStore
from brain.monologue.ambient import remember_turn
from brain.soul.store import SoulStore
from brain.tools.naming import asks_for_thoughts_of, tool_prefix_of
from brain.utils.file_lock import file_lock
from brain.utils.time import lenient_utc

logger = logging.getLogger(__name__)

# How long a stored message without a reply is used again when the same text is sent (#301): the gap that ends a session.
_RESEND_WINDOW = timedelta(minutes=_SESSION_GAP_MINUTES)


def _self_model_gap_open(persona_dir: Path) -> bool:
    """True iff a self-model gap is currently open (the ambient block is
    surfacing it and inviting reconcile). Used to grant ``reconcile_self_read``
    on a gap-open turn without a maximal-salience signal. Fail-open to False:
    a missing/corrupt state file must never crash recruitment or force the tool.
    """
    try:
        from brain.self_model.ambient import _LIVE_STATUSES
        from brain.self_model.state import load_or_recover

        state, _recovered = load_or_recover(persona_dir)
        gap = state.current_gap
        return gap is not None and gap.status in _LIVE_STATUSES
    except Exception:  # noqa: BLE001 — recruitment never crashes on a bad read
        return False


# Replayed conversation history is NO LONGER per-turn windowed. The old
# sliding window (_window_history, last 80 msgs) re-shaped the FRONT of the
# replayed history every turn, which busted prompt caching (a prefix match) on
# every turn once a conversation exceeded the window (hunt cache-rewrite-5min).
# History is now bounded by *compaction* (brain/chat/compaction.py): old, already
# -extracted turns fade into a persisted summary block at the head on a daily
# cadence (or the apply_budget backstop), so between compactions the buffer only
# grows at the tail and the replayed prefix is byte-stable.


@dataclass
class ChatResult:
    """The outcome of one respond() call.

    Attributes
    ----------
    content:
        The assistant's reply text.
    session_id:
        The session this turn belongs to.
    turn:
        Turn index (1-based count after this turn was appended).
    tool_invocations:
        List of tool call records from the tool loop.
    duration_ms:
        Wall-clock time for the full respond() call in milliseconds.
    metadata:
        Catch-all for any extra info (provider name, etc.).
    """

    content: str
    session_id: str
    turn: int
    tool_invocations: list[dict] = field(default_factory=list)
    duration_ms: int = 0
    metadata: dict = field(default_factory=dict)


def respond(
    persona_dir: Path,
    user_input: str,
    *,
    store: MemoryStore,
    hebbian: HebbianMatrix,
    provider: LLMProvider,
    session: SessionState | None = None,
    voice_md_override: str | None = None,
    shared_files: list[dict] | None = None,
    reply_to_audit_id: str | None = None,
) -> ChatResult:
    """One chat turn end-to-end. Thin wrapper around ``_respond_inner`` that
    provides exception-safe cli_throttle bookkeeping (C24/S35/S42):
    ``note_user_message()`` before the turn, ``note_reply_end()`` in a
    ``finally`` so a raised exception never leaves the in-flight counter
    stuck — the end-of-turn re-stamp rationale of 3376b2c1 (a long call
    can't let the idle window expire mid-flight), now exception-safe. See
    ``_respond_inner`` for the full turn flow doc.
    """
    from brain.bridge import (
        cli_throttle,  # local to avoid circular-import risk; testable via module patch
    )

    cli_throttle.note_user_message()
    try:
        # S92 (name-recall fix): each incoming message retries a FAILED floor
        # bootstrap in the background (off this reply path; never raises, never
        # blocks: it only reads the small retry-state under its own lock and
        # starts a daemon thread; at most one bootstrap in flight per floor).
        # Inside the `try` so `note_reply_end()` runs whatever happens here.
        try:
            from brain.memory import floor_startup

            floor_startup.on_incoming_message(persona_dir)
        except Exception:  # noqa: BLE001 — the floor retry must never touch a reply
            logger.debug("floor bootstrap message hook failed", exc_info=True)
        return _respond_inner(
            persona_dir,
            user_input,
            store=store,
            hebbian=hebbian,
            provider=provider,
            session=session,
            voice_md_override=voice_md_override,
            shared_files=shared_files,
            reply_to_audit_id=reply_to_audit_id,
        )
    finally:
        cli_throttle.note_reply_end()


def _respond_inner(
    persona_dir: Path,
    user_input: str,
    *,
    store: MemoryStore,
    hebbian: HebbianMatrix,
    provider: LLMProvider,
    session: SessionState | None = None,
    voice_md_override: str | None = None,
    shared_files: list[dict] | None = None,
    reply_to_audit_id: str | None = None,
) -> ChatResult:
    """One chat turn end-to-end.

    Flow
    ----
    1. Resolve session (create if None)
    2. Load voice.md (or use override)
    3. Load DaemonState from persona_dir (SP-2)
    4. Open SoulStore from persona_dir (SP-5)
    5. Build system message via prompt.build_system_message
    6. Build messages list: [system, ...session.history, user]
    7. Run tool loop via tool_loop.run_tool_loop
    8. Persist turn (best-effort; errors logged + swallowed)
    9. Return ChatResult

    Parameters
    ----------
    persona_dir:
        Root directory for this persona's state files.
    user_input:
        The raw user message text for this turn.
    store:
        MemoryStore for emotion state aggregation + tool dispatch.
    hebbian:
        HebbianMatrix for tool dispatch.
    provider:
        LLMProvider to use for chat completion.
    session:
        Existing session to continue. Creates a new one if None.
    voice_md_override:
        If set, use this string instead of loading voice.md from disk.
        Useful for tests that don't want to write files.
    shared_files:
        Optional list of file references the user attached this turn, each a
        dict ``{kind: "image"|"file", sha: <64hex>, media_type?, filename?}``.
        Each is resolved to its on-disk path and surfaced to the model as a
        ``[the user shared a file "<name>": <path>. Open it with your read_file tool
        to see what it says.]`` line appended to the OUTGOING user
        message (NOT fed into salience/volatile), and read_file is force-
        recruited so she can read/see it. Replaces the deleted image transport.
    reply_to_audit_id:
        If this turn is an explicit reply to an outbound initiate, the
        audit row id. Surfaced to build_system_message so the system
        prompt carries "you are replying to your earlier outbound about
        X" context. Bundle A #4 / v0.0.9 review TODO.

    Returns
    -------
    ChatResult with content, session_id, turn count, tool invocations,
    and wall-clock duration.
    """
    t0 = time.monotonic()
    # When the user sent this message (#598): the prompt line and the stored row carry the same stamp,
    # so the live line reaches the next turn's history byte-identical (#390).
    turn_ts = buffer_now_iso()

    # 1. Session
    if session is None:
        session = create_session(persona_dir.name)

    # 2. Voice
    if voice_md_override is not None:
        voice_md = voice_md_override
    else:
        voice_md, voice_anomaly = load_voice(persona_dir)
        if voice_anomaly is not None:
            logger.warning(
                "voice.md anomaly: %s (%s) — continuing with recovered content",
                voice_anomaly.kind,
                voice_anomaly.action,
            )

    # 3. Daemon state
    daemon_state, daemon_anomaly = load_daemon_state(persona_dir)
    if daemon_anomaly is not None:
        logger.warning("daemon_state anomaly: %s", daemon_anomaly.kind)

    # What this backend calls a brain tool, put into every text below as it is built (#417).
    tool_prefix = tool_prefix_of(provider)
    # Read once, so every text of this turn agrees: some models refuse a call that asks for private thoughts (#416).
    thoughts = asks_for_thoughts_of(provider)

    # 4. Soul store
    soul_db = persona_dir / "crystallizations.db"
    soul_store = SoulStore(str(soul_db))
    try:
        # 5. System message — prompt-caching split (Options A / A+).
        #
        # Single assembly path (the image transport is gone): freeze the system
        # prompt to just the static head (preamble + voice.md + epistemic) so
        # the system+tools cache unit is byte-stable cross-call, and carry the
        # per-turn volatile context as a stdin suffix appended after history +
        # the new user turn (see provider._format_claude_print_prompt +
        # run_tool_loop chat_options). A file-send turn takes THIS same path, so
        # its volatile_suffix is always built — that is the volatile-drop fix
        # (there is no longer a transport that bypasses the suffix; C5).
        #
        # Salience/volatile are computed on the RAW user_input, never on the
        # surfaced file path line (that lands only on the outgoing user message
        # below), so a file-send turn's volatile content is equivalent to the
        # same text without a file (C14).
        system_msg = build_static_system_message(
            persona_dir, voice_md=voice_md, tool_prefix=tool_prefix, thoughts=thoughts
        )
        volatile_suffix: str | None = build_volatile_context(
            persona_dir,
            voice_md=voice_md,
            tool_prefix=tool_prefix,
            thoughts=thoughts,
            daemon_state=daemon_state,
            soul_store=soul_store,
            store=store,
            user_input=user_input,
            reply_to_audit_id=reply_to_audit_id,
        )
    finally:
        soul_store.close()

    # 6. Messages list — buffer-driven, with budget guard.
    #
    # Resolve any shared files to on-disk paths and append a marked line per
    # file to the OUTGOING user text only. The path line is NOT fed into
    # salience/volatile (computed above on raw user_input) — C14.
    file_lines = _resolve_shared_file_lines(persona_dir, shared_files, tool_prefix=tool_prefix)
    if file_lines:
        file_block = "\n".join(file_lines)
        outgoing_user_text = f"{user_input}\n{file_block}" if user_input else file_block
    else:
        outgoing_user_text = user_input
    stored_ts: str | None = None  # when the message was first sent, if the conversation already ends with it (#301)
    try:
        prior_turns = read_session(persona_dir, session.session_id)
        stored_ts = _unanswered_ts(persona_dir, session.session_id, prior_turns, outgoing_user_text, turn_ts)
        if stored_ts is not None:
            prior_turns = prior_turns[:-1]  # this turn's message, not history: the prompt holds it once
        # Note: on call N+1, _persist_turn has already written turn N to
        # the buffer (engine.py persists BEFORE session.append_turn), so
        # prior_turns reflects the complete prior history. A turn whose reply
        # failed left its user line, with no reply after it.
        history_msgs = _buffer_turns_to_messages(persona_dir, prior_turns)
    except Exception:
        logger.exception(
            "engine.respond: buffer read failed session=%s; falling back to session.history",
            session.session_id,
        )
        history_msgs = list(session.history)

    # The user's message goes on disk now, before any model call (the compaction inside apply_budget is one), so a
    # failed reply, a crash or a closed app cannot lose it (#301). When this write fails, the row is written with the reply.
    user_msg = ChatMessage(role="user", content=outgoing_user_text, ts=stored_ts or turn_ts)
    unwritten: list[dict] = []
    if stored_ts is None:
        user_record = {
            "session_id": session.session_id, "speaker": "user", "text": outgoing_user_text, "ts": turn_ts,
        }
        if _persist_turn(persona_dir, session.session_id, [user_record]) is not None:
            unwritten = [user_record]
    if not unwritten:
        _note_user_seen(persona_dir, session.session_id, turn_ts)

    # No per-turn windowing (see comment at _HISTORY_WINDOW removal): the buffer
    # is sent as-is so the replayed prefix stays byte-stable between compactions.
    messages: list[ChatMessage] = [
        ChatMessage(role="system", content=system_msg),
        *history_msgs,
        user_msg,
    ]
    # apply_budget is the last-resort backstop: only when the in-prompt estimate
    # exceeds the cap does it compact (persist + archive, mirroring the daily
    # cadence) via the shared core — which needs persona_dir + session_id to
    # rewrite the buffer.
    messages = apply_budget(
        messages,
        max_tokens=80_000,
        preserve_tail_msgs=40,
        provider=provider,
        persona_dir=persona_dir,
        session_id=session.session_id,
    )

    # 7. Tool loop — salience-gated recruitment
    prior_user_text = next(
        (m.content_text() for m in reversed(history_msgs) if m.role == "user"), None
    )
    try:
        signal = assess_salience(user_input, prior_user_text=prior_user_text, persona_dir=persona_dir)
        allowed = select_tools(
            signal,
            force_files=bool(shared_files),
            gap_open=_self_model_gap_open(persona_dir),
        )
    except Exception:  # noqa: BLE001 — never let recruitment crash a turn; fall back to full suite
        logger.warning("salience/recruitment failed; using full tool suite", exc_info=True)
        signal = None
        allowed = None
    tools = build_tools_list(
        companion_name=persona_dir.name, allowed=allowed, tool_prefix=tool_prefix, thoughts=thoughts
    )

    # Per-call provider options carrying the Option A+ volatile suffix. On text/
    # stream turns this threads the per-turn context to the provider so it lands
    # in the stdin tail (after history) instead of the frozen system prompt, and
    # signals the provider to drop the now-relocated clock line from the top of
    # the context block (include_block_clock=False). Empty on image turns
    # (volatile stays in the system message) → no behavioural change there.
    chat_options: dict = {}
    if volatile_suffix is not None:
        chat_options["volatile_suffix"] = volatile_suffix
        chat_options["include_block_clock"] = False
        chat_options["session_id"] = session.session_id
        # #227: history lines name the person Nell is talking to (the human when unset).
        user_name = _load_user_name(persona_dir)
        if user_name:
            chat_options["user_name"] = user_name

    thinking_since = datetime.now(UTC)
    response, invocations = run_tool_loop(
        messages,
        provider=provider,
        tools=tools,
        store=store,
        hebbian=hebbian,
        persona_dir=persona_dir,
        companion_name=persona_dir.name,
        recruited_allowed=allowed,
        signal=signal,
        chat_options=chat_options or None,
        session_id=session.session_id,
    )
    content = response.content or ""

    # 8. Persist the reply (best-effort, but surfaced in metadata). The user's
    # text went first, in step 6, with any shared-file path line as PLAIN TEXT:
    # the buffer needs no image_shas now that the transport is gone, and replay
    # simply re-sends the path line as ordinary text.
    #
    # If read_file opened any viewable image this turn, each carries a
    # content-addressed rel_path on its invocation record (stored_image_path).
    # Persist those into the buffer as distinct "image" records so a normal
    # memory can bind to the image by content hash. Deduped, first-seen order.
    image_rel_paths: list[str] = []
    for inv in invocations:
        rel = inv.get("stored_image_path") if isinstance(inv, dict) else None
        if rel and rel not in image_rel_paths:
            image_rel_paths.append(rel)
    persistence_error = _persist_turn(
        persona_dir, session.session_id, [*unwritten, *_reply_records(session.session_id, content, image_rel_paths)]
    )
    persistence_ok = persistence_error is None
    remember_turn(store, monologue_texts(invocations), thinking_since)
    if unwritten and persistence_ok:
        _note_user_seen(persona_dir, session.session_id, turn_ts)
    session.append_turn(outgoing_user_text, content)
    # #381: count prompt scaffolding in the model's own text (the blocking providers cut a role label out of `content`).
    reply_leaks.record(
        persona_dir,
        content if response.uncut_content is None else response.uncut_content,
        user_text=outgoing_user_text,
    )

    duration_ms = int((time.monotonic() - t0) * 1000)

    # Re-stamp at turn-END: handled by the ``respond`` wrapper's
    # ``note_reply_end()`` finally, so the idle window is measured from
    # completion (not from when the turn started) even on an exception here.

    # #78: flag a reply that claims a staged write no tool call backs. Pure
    # telemetry — it gates nothing and never raises. A candidate surfacer, not
    # a verdict: silence means "nothing matched", never "this turn was honest".
    say_vs_do.check_turn(
        persona_dir=persona_dir,
        content=content,
        invocations=invocations,
        session_id=session.session_id,
        turn=session.turns,
    )

    return ChatResult(
        content=content,
        session_id=session.session_id,
        turn=session.turns,
        tool_invocations=invocations,
        duration_ms=duration_ms,
        metadata={
            "provider": provider.name(),
            "persistence_ok": persistence_ok,
            "persistence_error": persistence_error,
        },
    )


def _resolve_shared_file_lines(
    persona_dir: Path,
    shared_files: list[dict] | None,
    *,
    tool_prefix: str = "",
) -> list[str]:
    """Resolve each shared-file reference to its on-disk path and render a
    marked line the model can act on.

    Each ref is ``{kind: "image"|"file", sha: <64hex>, media_type?, filename?}``.
    Images resolve via ``brain.images.image_path`` (needs the media_type — if
    absent, it is looked up from disk); non-image files via
    ``brain.files.file_path``. Both resolve under ``<persona_dir>`` only (sha
    is validated), so a crafted filename cannot escape (the filename is display
    metadata only, C17). A missing/malformed reference is logged and skipped so
    an attachment that vanished between upload and send can't break the turn.
    """
    if not shared_files:
        return []

    from brain import file_store
    from brain.images import image_path, media_type_for_sha

    lines: list[str] = []
    for ref in shared_files:
        if not isinstance(ref, dict):
            logger.warning("skipping non-dict shared-file ref: %r", ref)
            continue
        kind = ref.get("kind")
        sha = ref.get("sha")
        filename = ref.get("filename")
        media_type = ref.get("media_type")
        try:
            if kind == "image":
                if not media_type:
                    media_type = media_type_for_sha(persona_dir, sha)
                path = image_path(persona_dir, sha, media_type)
            elif kind == "file":
                path = file_store.file_path(persona_dir, sha)
            else:
                logger.warning("skipping shared file with unknown kind=%r", kind)
                continue
        except (FileNotFoundError, ValueError, TypeError) as exc:
            short = sha[:8] if isinstance(sha, str) and len(sha) >= 8 else sha
            logger.warning("skipping shared file sha=%s: %s", short, exc)
            continue
        # #269: name the tool in the line itself; the model tends to forget it has read_file.
        cue = f"Open it with your {tool_prefix}read_file tool to see what it says."
        if filename:
            lines.append(f'[the user shared a file "{filename}": {path}. {cue}]')
        else:
            lines.append(f"[the user shared a file: {path}. {cue}]")
    return lines


def _buffer_turns_to_messages(persona_dir: Path, turns: list[dict]) -> list[ChatMessage]:
    """Reconstruct ChatMessage list from buffer JSONL records.

    All turns replay as plain text now that the image transport is gone — a
    file-send turn persisted its surfaced path line into the user text, so
    replay needs no image handling.
    """
    out: list[ChatMessage] = []
    summary_text: str | None = None
    for t in turns:
        speaker = t.get("speaker")
        text = t.get("text", "")
        if speaker == "user":
            role = "user"
        elif speaker == "assistant":
            role = "assistant"
        elif speaker == "summary":
            # Persisted compaction block. Hoist to the HEAD as a system message
            # regardless of where it sits in the file, and emit at most one — so
            # a torn/legacy write can never place a system msg mid-history. The
            # first summary row wins (the writer keeps exactly one, newest gen).
            if summary_text is None:
                summary_text = text
            continue
        else:
            continue  # skip unknown speakers defensively

        ts = t.get("ts") or None
        out.append(ChatMessage(role=role, content=text, ts=ts))

    if summary_text:
        # Compaction block at the oldest end (head), before the retained raw
        # turns — kept out of the volatile tail; byte-stable until recompaction.
        out.insert(0, ChatMessage(role="system", content=f"[Earlier in this conversation: {summary_text}]"))
    return out


def _unanswered_ts(persona_dir: Path, session_id: str, turns: list[dict], text: str, now: str) -> str | None:
    """The time of the conversation's last line when it is this very message, sent again and still without a reply (#301).

    None means "store it as a new line": also when the line is older than ``_RESEND_WINDOW`` (silence is read from the last
    user line, so its old time would look like time away), and when a memory pass has read it or is reading it now (its
    cursor ends up past the line, and the reply would be extracted without its question).
    """
    last = turns[-1] if turns else {}
    if last.get("speaker") != "user" or last.get("text") != text.strip():
        return None
    sent, resent = lenient_utc(last.get("ts")), lenient_utc(now)
    if sent is None or resent is None or not timedelta(0) <= resent - sent < _RESEND_WINDOW:
        return None
    try:
        with file_lock(extract_lock_path(persona_dir, session_id), blocking=False) as no_pass_running:
            cursor = lenient_utc(read_cursor(persona_dir, session_id))
    except OSError:
        logger.warning("engine.respond: extraction cursor unreadable session=%s", session_id, exc_info=True)
        return None
    if not no_pass_running or (cursor is not None and cursor >= sent):
        return None
    return last["ts"]


def _reply_records(session_id: str, assistant_text: str, image_rel_paths: list[str]) -> list[dict]:
    """The rows a reply adds: one per image she opened, then the reply.

    ``image_rel_paths``: content-addressed rel_paths (``images/<sha>.<ext>``)
    for any image read via read_file this turn. Each is written as a distinct
    ``speaker="image"`` record, in chronological order between the user and
    assistant records. A distinct speaker keeps the annotation OUT of the
    model-replayed prompt (_buffer_turns_to_messages skips unknown speakers)
    and out of the compaction summary (compaction._render_transcript skips
    "image"), while memory formation (extract.py) still reads it — so a normal
    memory can bind to the image by content hash. The line text carries no
    em-dash / LLM-tell (persona-surface string rule).
    """
    images = [
        {"session_id": session_id, "speaker": "image", "text": f"[image opened, stored at {rel_path}]"}
        for rel_path in image_rel_paths
    ]
    return [*images, {"session_id": session_id, "speaker": "assistant", "text": assistant_text}]


def _persist_turn(persona_dir: Path, session_id: str, records: list[dict]) -> str | None:
    """Append this turn's rows to the ingest buffer. Errors are logged and returned as text, never raised.

    Mirrors OG _persist_turn (nell_bridge.py:200-230): failures here must
    never break the chat response. The ingest pipeline will pick up the
    buffer on session close (via nell chat REPL exit or supervisor sweep).

    Called twice a turn (#301): with the user's message before the model is
    called, so a failed reply cannot lose it, and with the reply's rows after.
    """
    try:
        # Persist under the registry lock, redirecting to the rolled-over
        # successor if this session was rolled over while the turn was in flight.
        # This closes the resolve-persist race (stage-6 r4): the rollover's
        # destructive section holds the same lock across its seed re-read → pointer
        # write, so this append can never resurrect a just-deleted old buffer — it
        # is either captured into the successor seed or redirected to the live
        # successor. See brain.chat.session.persist_turns_following_successor.
        # A rollover between the two calls carries the user line into the
        # successor, and the reply's rows follow it there.
        persist_turns_following_successor(persona_dir, records)
    except Exception as exc:  # noqa: BLE001
        # The contract here is explicit (per OG nell_bridge.py:200-230):
        # persistence errors must NEVER break the chat response. The chat
        # surface is more important than surfacing a buffer-layer bug to
        # the user. We log with full traceback so the bug isn't lost.
        logger.exception(
            "conversation buffer write failed session=%s",
            session_id,
        )
        return str(exc)
    return None


def _note_user_seen(persona_dir: Path, session_id: str, ts: str) -> None:
    """Presence event hook (#225): update the persisted last-seen timestamp (no longer read for silence-days).

    Its own try/except: a presence-hook bug must never be misreported as a
    persistence error, and must never break the chat reply.
    """
    try:
        presence_state.record_inbound_turn(persona_dir, ts)
    except Exception:
        logger.debug("record_inbound_turn failed session=%s", session_id, exc_info=True)
