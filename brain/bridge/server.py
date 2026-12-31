"""SP-7 FastAPI app — bridge daemon HTTP+WS server.

Exposes (Task 4):
  POST /session/new        — create a new session
  GET  /state/{session_id} — return session state
  GET  /health             — liveness + walk_persona + alarms

Chat endpoints added in Task 5:
  POST /chat               — JSON one-shot fallback
  WS   /stream/{sid}       — simulated word-by-word streaming
  WS   /events             — server-push broadcast
  POST /sessions/close     — explicit ingest trigger

Singletons are constructed once at lifespan startup and held on app.state.bridge:
  - MemoryStore, HebbianMatrix, LLMProvider
  - EventBus
  - in_flight_locks: dict[session_id, asyncio.Lock]
"""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import io
import json
import logging
import math
import os
import re
import sqlite3
import threading
import time
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from fastapi import (
    BackgroundTasks,
    Depends,
    FastAPI,
    HTTPException,
    Request,
    Response,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.routing import APIRoute
from pydantic import BaseModel, Field, StrictBool

from brain import __version__ as _brain_version
from brain import build_identity, tunables
from brain.bridge import (
    call_counter,
    cli_throttle,
    events,
    model_error,
    provider_auth,
    refusal,
    shutdown_progress,
)
from brain.bridge.chat import (
    ChatMessage,
    ChatResponse,
    StreamDone,
    StreamError,
    TextDelta,
)
from brain.bridge.events import EventBus
from brain.bridge.model_tier import (
    TIER_BACKGROUND_HOUSEKEEPING,
    TIER_INTERACTIVE_CHAT,
    build_tier_provider,
)
from brain.bridge.provider import ClaudeCliProvider, LLMProvider, ProviderError, _claude_work_dir
from brain.bridge.shutdown import POLL_S as _STOP_POLL_S
from brain.bridge.shutdown import (
    REASON_APP_RESTART,
    REASON_IDLE,
    REASON_MANUAL_RESTART,
    REASON_USER_STOP,
    BridgeShutdownController,
)
from brain.bridge.shutdown import REASON_UNKNOWN as _STOP_REASON_UNKNOWN
from brain.bridge.shutdown_progress import tracked_to_thread
from brain.chat import pass2_queue
from brain.chat.session import (
    all_sessions,
    create_session,
    get_or_hydrate_session,
)
from brain.chat.voice import read_sound_voice
from brain.emotion import engine as emotion_engine
from brain.emotion import vocabulary, vocabulary_access, vocabulary_file
from brain.emotion.engine_state_names import run_state_names_pass
from brain.health import question_notice
from brain.health.alarm import compute_pending_alarms
from brain.health.json_io import Recovery, iter_jsonl
from brain.health.parse_failures import count_recent as count_recent_parse_failures
from brain.health.walker import walk_persona
from brain.ingest.buffer import _SESSION_ID_RE as _BUFFER_SESSION_ID_RE
from brain.memory import cost_series
from brain.memory.hebbian import HebbianMatrix
from brain.memory.store import MemoryStore
from brain.paths import get_home, kindled_name
from brain.persona_config import PersonaConfig
from brain.tools.dispatch import dispatch
from brain.update.overlay import loaded_overlay
from brain.utils.atomic_write import save_with_backup_text
from brain.utils.log_throttle import counts_since_start, warn_throttled
from brain.utils.sqlite_open import check_search_index

logger = logging.getLogger(__name__)

# Browser/WebView origins that are allowed to call the localhost bridge.
# HTTP routes are still bearer-token protected; CORS is only the browser's
# same-origin waiver. Keep this exact-origin list narrow so a random web page
# cannot probe bridge responses even if it can hit 127.0.0.1.
DEFAULT_ALLOWED_ORIGINS = (
    "tauri://localhost",
    "http://tauri.localhost",
    "https://tauri.localhost",
    "null",
)
DEV_ALLOWED_ORIGINS = (
    # Tauri devUrl / Vite config for this app.
    "http://localhost:1420",
    "http://127.0.0.1:1420",
    # Vite's defaults and adjacent fallback ports used by browser-mode docs.
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:5174",
    "http://127.0.0.1:5174",
)

# Audit 2026-05-07 P4-1: ChatReq.image_shas item-level validator. The
# ingest path keys cache lookups on these values, so a renderer compromise
# that posted "../../etc/passwd" would otherwise traverse the cache root.
_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
_SESSION_ID_RE = re.compile(
    r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-"
    r"[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$"
)


def _validate_path_session_id(session_id: str) -> str:
    """Validate session IDs supplied in URL path segments."""
    if not _SESSION_ID_RE.fullmatch(session_id):
        raise HTTPException(status_code=422, detail="invalid session_id")
    return session_id


# ---------------------------------------------------------------------------
# Module-level helpers
# ---------------------------------------------------------------------------


def ensure_persona_vocabulary_loaded(persona_dir: Path, *, store: MemoryStore) -> bool:
    """Load the persona emotion vocabulary into the process-global registry at startup.

    Returns True when her vocabulary has loaded: the load returned, and it did not have to reset a corrupt file to the empty
    default without rebuilding it from memories (a missing file of a fresh persona counts as loaded). False when the load raised or
    ended in that reset. The check on `emotion_state.json` (#801 section 7) runs only after a True; the twin merge below does not
    change the answer.

    Idempotent — re-registering emotions is a no-op. Mirrors the supervisor tick
    load (brain/bridge/supervisor.py ~line 639), but called at bridge startup so
    the chat path never reads emotions with an empty vocab during the ~15-min window
    before the first supervisor tick fires.

    The load itself (the bridge is the owner here, `vocabulary.set_bridge_owner(True)` came first) removes any entry her file holds for
    a core feeling (#801 section 8; a second start finds none) and then merges two entries whose names tidy the same under the
    spelling that comes first in the file (#801 section 3), both through the shared writer (`vocabulary_file.clean_owner_file`, run by
    the loader on what it read, #803 step 15). A load that failed skips both.

    Missing file → silent no-op (fresh personas have no vocabulary file yet).
    Any exception → logged and swallowed so bridge startup is never blocked.
    """
    loaded = False
    try:
        from brain.emotion.persona_loader import load_persona_vocabulary_with_anomaly

        path = vocabulary_file.vocabulary_path(persona_dir)
        _count, anomaly = load_persona_vocabulary_with_anomaly(path, store=store, persona_dir=persona_dir)
        loaded = anomaly is None or anomaly.action != "reset_to_default"
    except Exception:
        logger.exception("startup persona-vocabulary load skipped")
    return loaded


async def _drain_emotion_engine(persona_dir: Path) -> None:
    """Run the emotion engine's drain and day close (`note_active`) off the event loop, after a reply was sent.

    `tracked_to_thread` counts the work for the shutdown and refuses it with `ShutdownDeferred` once the bridge has begun to
    stop. That refusal is not an error here: the reply is already sent, nothing is lost (the queue stays on disk and the next
    start or the supervisor's next pass drains it), and an unhandled one would reach the app's handler as a 503 for a reply the
    client already has. So it is logged at info, as `start_tracked_thread` does for the work it does not start, and nothing else is
    caught: `note_active` never raises.
    """
    try:
        await tracked_to_thread(
            "emotion drain", emotion_engine.engine_for(persona_dir).note_active, datetime.now(UTC)
        )
    except cli_throttle.ShutdownDeferred:
        logger.info("emotion drain not run: the bridge is stopping; the queue is left for the next drain")


def _start_pass2_drain(s: BridgeAppState) -> None:
    """Start pass 2's own short-lived thread when the saved queue has work (blocking: one file-locked read).

    Only a bridge with its background threads on starts it (`pass2_drain_enabled`: never the test-hook bridge or a bridge built
    with background threads off). A counted task through `start_tracked_thread`, which starts nothing once the stop has begun."""
    if not s.pass2_drain_enabled or pass2_queue.queue_length(s.persona_dir) == 0:
        return
    shutdown_progress.start_tracked_thread(
        "pass-2 drain",
        lambda: pass2_queue.drain_in_own_thread(s.persona_dir),
        name="pass2-drain",
        daemon=True,
    )


async def _start_pass2_drain_after_reply(s: BridgeAppState) -> None:
    """After a reply was sent: start pass 2's thread if that reply (or an earlier one) left work queued, off the event loop.

    Like `_drain_emotion_engine`, only the success path calls it (a turn that failed after queuing work waits for the next
    reply or the next start), and a refusal after the stop began is not an error (the queue stays saved)."""
    try:
        await tracked_to_thread("pass-2 start", _start_pass2_drain, s)
    except cli_throttle.ShutdownDeferred:
        logger.info("pass-2 thread not started: the bridge is stopping; the queue is left for the next start")


def _now() -> str:
    """Return current UTC time as ISO-8601 string."""
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _word_chunks(text: str) -> list[str]:
    """Split text into word-or-whitespace tokens preserving spacing.

    'hello world  from' -> ['hello', ' ', 'world', '  ', 'from']
    Each chunk sent verbatim so reassembly == original text.
    """
    return re.findall(r"\S+|\s+", text)


def _remember_protected(persona_dir: Path) -> None:
    """Bridge start (#704, S5): remember both file guards' protected folders once, so one seen here and moved before any
    guard check is still known. Runs in a worker thread (S20). Never raises."""
    try:
        from brain.files import protected_memory, read_guard, write_guard

        protected_memory.remember([*write_guard.protected_folders(persona_dir), *read_guard.protected_folders(persona_dir)])
    except Exception:  # noqa: BLE001 - a start step must not stop the bridge
        logger.warning("bridge start: could not remember the protected folders", exc_info=True)


async def _idle_watcher(state: BridgeAppState, idle_shutdown_seconds: float) -> None:
    """Background task that triggers graceful shutdown after idle threshold.

    Production-only path. Tests should NOT start this watcher (default
    idle_shutdown_seconds=None means no watcher). Uses the shutdown controller
    to request graceful shutdown via uvicorn server.should_exit — no self-signal.
    """
    while True:
        await asyncio.sleep(min(idle_shutdown_seconds, 60))
        if _check_idle(state, idle_shutdown_seconds):
            logger.info("idle shutdown firing — no traffic for >%ss", idle_shutdown_seconds)
            # Off the event loop: the request writes the bridge.json "stopping" mark (review O-6).
            if state.shutdown_controller is None or not await asyncio.to_thread(
                state.shutdown_controller.request, REASON_IDLE
            ):
                logger.error("idle shutdown could not request controller shutdown")
            return


def _check_idle(state: Any, idle_shutdown_seconds: float) -> bool:
    """True if bridge should auto-shutdown.

    Pure predicate — no side effects. Conditions:
      - last activity (chat OR bridge startup) older than threshold
      - no active session has its in_flight lock held

    Bridge startup counts as activity so a freshly launched app has the
    full idle window before the watcher fires. Without that fallback,
    ``last_chat_at is None`` collapsed to "idle" and the bridge stopped
    itself ~60s after every launch, so every relaunch was followed by an
    idle stop.
    """
    now = datetime.now(UTC)
    last_activity = state.last_chat_at or state.started_at
    if (now - last_activity).total_seconds() < idle_shutdown_seconds:
        return False
    for lock in state.in_flight_locks.values():
        if lock.locked():
            return False
    return True


def _read_jsonl_lines(path: Path, *, persona_dir: Path | None = None):
    """Yield parsed JSON objects from a JSONL file, skipping corrupt lines."""
    if not path.is_file():
        return
    yield from iter_jsonl(path, recover=Recovery.RAISE, persona_dir=persona_dir)


def _resolve_image_ext(images_dir: Path, sha: str) -> str | None:
    """Look up the on-disk extension for an image sha.

    Returns the extension (without dot) or None if no file found.
    """
    for ext in ("png", "jpg", "webp", "gif"):
        if (images_dir / f"{sha}.{ext}").exists():
            return ext
    return None


async def _read_upload_capped(file: UploadFile, max_bytes: int) -> bytes:
    """Read an upload, at most ``max_bytes + 1`` bytes: one over the cap, so the caller can tell the body overran it.

    Never asks the file for more than it holds. A read of a spooled file converts its size argument to a C ``Py_ssize_t``
    (an ``OverflowError`` above ``sys.maxsize``) and, for a body that rolled to a disk file, allocates that many bytes up
    front (a ``MemoryError`` for a large one), so reading ``max_bytes + 1`` straight away would make a large
    ``files.upload_max_bytes`` fail every upload however small the body. ``UploadFile.size`` is the bytes written to the file
    (starlette's multipart parser creates it with ``size=0`` and ``write`` counts); when it is None the file is read in pieces
    of at most ``io.DEFAULT_BUFFER_SIZE`` until ``max_bytes + 1`` bytes were read or the file ends.
    """
    limit = max_bytes + 1
    if file.size is not None:
        return await file.read(min(limit, file.size))
    pieces: list[bytes] = []
    remaining = limit
    while remaining > 0:
        piece = await file.read(min(remaining, io.DEFAULT_BUFFER_SIZE))
        if not piece:
            break
        pieces.append(piece)
        remaining -= len(piece)
    return b"".join(pieces)


def _respond_blocking(
    persona_dir: Path,
    sess: Any,
    message: str,
    provider: LLMProvider,
    shared_files: list[dict] | None = None,
    reply_to_audit_id: str | None = None,
) -> Any:
    """Wrap brain.chat.engine.respond — blocks; called via asyncio.to_thread.

    Opens fresh per-call MemoryStore + HebbianMatrix INSIDE the worker thread,
    so SQLite connections never cross thread boundaries. Closing on exit means
    no leaked fds. Provider is passed in (stateless / thread-safe).
    """
    from contextlib import ExitStack

    from brain.chat.engine import respond

    with ExitStack() as stack:
        store = MemoryStore(persona_dir / "memories.db", integrity_check=False)
        stack.callback(store.close)
        hebbian = HebbianMatrix(persona_dir / "hebbian.db")
        stack.callback(hebbian.close)
        return respond(
            persona_dir,
            message,
            store=store,
            hebbian=hebbian,
            provider=provider,
            session=sess,
            shared_files=shared_files,
            reply_to_audit_id=reply_to_audit_id,
        )


def _search_memories_blocking(persona_dir: Path, req: SearchMemoriesReq) -> dict:
    """Wrap brain.tools.dispatch.dispatch("search_memories", ...) — blocks;
    called via asyncio.to_thread.

    Opens fresh per-call MemoryStore + HebbianMatrix INSIDE the worker thread
    (H-A thread-ownership rule), same as _respond_blocking. Uses the SAME
    dispatch() entry-point the in-process chat-engine tool loop uses, so the
    returned dict (incl. `mode`) is byte-identical to an in-process call for
    the same args (C1b) — this endpoint is a transport, not a second
    implementation. The bridge's own embedder/reranker/vector-matrix
    singletons (built once at bridge startup, S11) are what `search_memories`
    reaches for internally; nothing model-related is built here.
    """
    from contextlib import ExitStack

    with ExitStack() as stack:
        store = MemoryStore(persona_dir / "memories.db", integrity_check=False)
        stack.callback(store.close)
        hebbian = HebbianMatrix(persona_dir / "hebbian.db")
        stack.callback(hebbian.close)
        return dispatch(
            "search_memories",
            req.model_dump(),
            store=store,
            hebbian=hebbian,
            persona_dir=persona_dir,
        )


def _end_chunk_stream(loop: asyncio.AbstractEventLoop, chunk_q: asyncio.Queue) -> None:
    """Queue the end-of-reply sentinel BEHIND every chunk the worker thread pushed.

    `_StreamingProxy` pushes chunks with `loop.call_soon_threadsafe(put_nowait, ...)`.
    When the worker finishes before the loop thread resumes its `await asyncio.to_thread(...)`
    (a short reply), the await returns without yielding, so those callbacks are still
    pending in the loop's ready queue. A direct `chunk_q.put_nowait(None)` would overtake
    them: the forwarder would stop before the last chunk(s), and the client, which builds
    the reply only from reply_chunk frames, would show a truncated reply. `call_soon`
    appends behind them (FIFO), whatever the timing.
    """
    loop.call_soon(chunk_q.put_nowait, None)


class _StreamingProxy:
    """Thin provider wrapper that intercepts chat() to forward TextDelta chunks.

    When _respond_blocking runs in a worker thread with this proxy, each
    TextDelta emitted by the underlying provider's chat_stream() is forwarded
    to an asyncio.Queue via loop.call_soon_threadsafe so the WS handler can
    send reply_chunk frames in real time — while memory recall, tool dispatch,
    and buffer persistence still go through the full engine pipeline.

    If the real provider has no chat_stream() (e.g. FakeProvider), or has one
    that does not speak the TextDelta/StreamDone event protocol — marked by
    ``chat_stream_speaks_events = False``, as OllamaProvider is, whose
    chat_stream() yields plain str chunks and takes no tools (#810) — chat()
    calls the real provider's blocking chat() with the turn's tools and
    forwards the reply as word chunks via _word_chunks. Tool calls come back
    on that ChatResponse unchanged.
    """

    def __init__(
        self,
        real: LLMProvider,
        chunk_q: asyncio.Queue,
        loop: asyncio.AbstractEventLoop,
    ) -> None:
        self._real = real
        self._q = chunk_q
        self._loop = loop

    @property
    def tool_name_prefix(self) -> str:
        return self._real.tool_name_prefix

    @property
    def asks_for_thoughts(self) -> bool:
        return self._real.asks_for_thoughts

    def name(self) -> str:
        return self._real.name()

    def healthy(self) -> bool:
        return self._real.healthy()

    def generate(self, prompt: str, *, system: str | None = None) -> str:
        return self._real.generate(prompt, system=system)

    def complete(self, prompt: str) -> str:
        return self._real.complete(prompt)

    def chat(
        self,
        messages: list[ChatMessage],
        *,
        tools: list[dict[str, Any]] | None = None,
        options: dict[str, Any] | None = None,
    ) -> ChatResponse:
        # The image transport is gone — no message carries image pixels now, so
        # every turn streams through the normal chat_stream() path below. Shared
        # images are surfaced as a file path in the user text and read back via
        # the read_file MCP tool.

        # suppress_stream (bug #4): run_tool_loop sets this on a recruitable
        # first pass so its text is NOT pushed to the WS (only the recruit rerun
        # — or a single emit_text flush — streams). Pop it so the real provider
        # never sees an unknown option.
        suppress = False
        if options is not None and "suppress_stream" in options:
            options = {k: v for k, v in options.items() if k != "suppress_stream"}
            suppress = True

        # Capture the MCP audit-log offset BEFORE the stream so we can read
        # dispatched_invocations after — without this the streaming path
        # drops all tool-call audit entries on the floor and run_tool_loop's
        # pass-2 monologue spawn never fires (v0.0.26 bug).
        persona_dir_str = (options or {}).get("persona_dir")
        audit_log_path: Path | None = None
        audit_offset_before = 0
        if persona_dir_str:
            audit_log_path = Path(persona_dir_str) / "tool_invocations.log.jsonl"
            try:
                audit_offset_before = audit_log_path.stat().st_size
            except OSError:
                audit_offset_before = 0

        chat_stream = getattr(self._real, "chat_stream", None)
        if chat_stream is None or not getattr(self._real, "chat_stream_speaks_events", True):
            # Provider has no chat_stream, or one that yields plain text and
            # takes no tools (OllamaProvider, #810); call chat() — the only
            # path that carries tools out and tool calls back — and forward the
            # full content as word tokens so the WS still emits reply_chunk frames.
            resp = self._real.chat(messages, tools=tools, options=options)
            if not suppress:
                for word in _word_chunks(resp.content):
                    self._loop.call_soon_threadsafe(self._q.put_nowait, word)
            return resp

        chunks: list[str] = []
        for ev in chat_stream(messages, tools=tools, options=options):
            if isinstance(ev, TextDelta):
                chunks.append(ev.text)
                if not suppress:
                    self._loop.call_soon_threadsafe(self._q.put_nowait, ev.text)
            elif isinstance(ev, StreamDone):
                if ev.content and not "".join(chunks).strip():
                    # No per-token deltas with text arrived (result-frame-only
                    # path or EOF assistant-snapshot fallback). Queue the
                    # content so the WS still emits at least one
                    # reply_chunk frame — otherwise the chat bubble
                    # renders empty until reopen. Bug surfaced in
                    # v0.0.15-alpha.2; fix landed v0.0.16.1.
                    chunks.append(ev.content)
                    if not suppress:
                        self._loop.call_soon_threadsafe(self._q.put_nowait, ev.content)
            elif isinstance(ev, StreamError):
                raise ProviderError(ev.stage, ev.detail)

        # Read MCP audit lines appended during the stream so dispatched
        # invocations (including record_monologue captures) reach run_tool_loop.
        dispatched: tuple[dict[str, Any], ...] = ()
        if audit_log_path is not None:
            from brain.bridge.provider import _read_audit_lines_since
            dispatched = tuple(
                _read_audit_lines_since(audit_log_path, audit_offset_before)
            )

        return ChatResponse(
            content="".join(chunks),
            tool_calls=(),
            raw=None,
            dispatched_invocations=dispatched,
        )

    def emit_text(self, text: str) -> None:
        """Push `text` to the WS as word chunks. Used by run_tool_loop to flush
        a buffered (stream-suppressed) reply on a recruitable turn that did NOT
        reach — so exactly one reply reaches the client (bug #4)."""
        for word in _word_chunks(text):
            self._loop.call_soon_threadsafe(self._q.put_nowait, word)


def _apply_replied_explicit_transition(
    persona_dir: Path,
    audit_id: str,
) -> None:
    """Record a ``replied_explicit`` audit transition + re-render its memory.

    Bundle A #4 — pulls the rendezvous logic out of the renderer's POST
    /initiate/state path so the WS /stream handler can fire it atomically
    with ingesting the chat turn. Mirrors the body of the /initiate/state
    endpoint (transition + iter_initiate_audit_full lookup + memory update),
    but scoped to ``replied_explicit`` only.

    Per the fail-soft contract: any exception is propagated so the caller
    can log it; the WS handler catches and logs without breaking the chat.
    """
    from brain.initiate.audit import (
        iter_initiate_audit_full,
        update_audit_state,
    )
    from brain.initiate.memory import update_initiate_memory_for_state
    from brain.persona_config import PersonaConfig
    from brain.pronouns import resolve

    _pronouns = None
    try:
        cfg = PersonaConfig.load(persona_dir / "persona_config.json", persona_dir=persona_dir)
        user_name = cfg.user_name or "my user"
        _pronouns = resolve(cfg.user_pronouns)
    except Exception:
        user_name = "my user"

    now = datetime.now(UTC).isoformat()
    update_audit_state(
        persona_dir,
        audit_id=audit_id,
        new_state="replied_explicit",
        at=now,
    )
    matched = next(
        (r for r in iter_initiate_audit_full(persona_dir) if r.audit_id == audit_id),
        None,
    )
    if matched is None:
        return
    store = MemoryStore(persona_dir / "memories.db", integrity_check=False)
    try:
        update_initiate_memory_for_state(
            store,
            audit_id=audit_id,
            subject=matched.subject,
            message=matched.tone_rendered,
            new_state="replied_explicit",
            ts=now,
            user_name=user_name,
            pronouns=_pronouns,
        )
    finally:
        store.close()


def _close_session_blocking(
    persona_dir: Path,
    session_id: str,
    provider: LLMProvider,
) -> Any:
    """Wrap brain.ingest.pipeline.close_session — blocks; called via asyncio.to_thread.

    Same per-call store pattern as _respond_blocking.
    """
    from contextlib import ExitStack

    from brain.ingest.pipeline import close_session
    from brain.ingest.types import IngestReport

    with ExitStack() as stack:
        store = MemoryStore(persona_dir / "memories.db", integrity_check=False)
        stack.callback(store.close)
        hebbian = HebbianMatrix(persona_dir / "hebbian.db")
        stack.callback(hebbian.close)
        try:
            return close_session(
                persona_dir,
                session_id,
                store=store,
                hebbian=hebbian,
                provider=provider,
            )
        except cli_throttle.ShutdownDeferred:
            # #456 x #473: the bridge began stopping after this close was admitted; its extraction call was refused
            # (raised so the background sweeps end). "Not now": the buffer and the session stay, like any deferral.
            return IngestReport(session_id=session_id, deferred=True)


def _snapshot_session_blocking(
    persona_dir: Path,
    session_id: str,
    provider: LLMProvider,
) -> Any:
    """Wrap brain.ingest.pipeline.extract_session_snapshot — blocks; called via asyncio.to_thread.

    Non-destructive: the replay buffer is NOT deleted after extraction.
    Uses a cursor sidecar to extract only turns added since the last snapshot.
    One chunk per call (#523, ``max_chunks=1``): this request holds the session's in-flight lock and uses the chat-tier
    provider, so it makes no more model calls than before chunking; the snapshot sweep takes the rest at the next lull.
    Same per-call store pattern as _close_session_blocking.
    """
    from contextlib import ExitStack

    from brain.ingest.pipeline import extract_session_snapshot
    from brain.ingest.types import IngestReport

    with ExitStack() as stack:
        store = MemoryStore(persona_dir / "memories.db", integrity_check=False)
        stack.callback(store.close)
        hebbian = HebbianMatrix(persona_dir / "hebbian.db")
        stack.callback(hebbian.close)
        try:
            return extract_session_snapshot(
                persona_dir,
                session_id,
                store=store,
                hebbian=hebbian,
                provider=provider,
                max_chunks=1,
            )
        except cli_throttle.ShutdownDeferred:
            return IngestReport(session_id=session_id, deferred=True)  # #456 x #473: see _close_session_blocking


# Stream keepalive: while a chat turn is in flight, the provider can go silent
# for long stretches — first-token latency on a large persona prompt, or a
# tool-use round-trip (record_monologue etc.) where no TextDelta is produced.
# The client (app/src/streamChat.ts) kills the WS after 60s with no frame, so
# the forward loop emits a `keepalive` frame on each silent interval to reset
# that idle timer. 15s gives a 4x margin under the client's 60s budget.
_STREAM_KEEPALIVE_SECONDS = tunables.register(
    "bridge.stream_keepalive_seconds", 15.0,
    description="Seconds of silence in a chat reply before the app is sent a keep-alive signal.",
)


# The smallest keepalive interval an override may set: a frame or a space more often than once a second only keeps the event
# loop busy, and the idle cuts it guards against are about a minute (the client's 60 s WS budget, WKWebView's ~60 s idle cut).
_STREAM_KEEPALIVE_FLOOR_SECONDS = 1.0


def _stream_keepalive_seconds() -> float:
    """The keepalive interval: a ``tunables.toml`` override when usable, else the default. Zero, a negative or a non-finite override would make
    the streams send frames or spaces in a tight loop: it is ignored (one warning) for the default; a positive value below
    ``_STREAM_KEEPALIVE_FLOOR_SECONDS`` is raised to it. A bool is rejected by ``get_tunable`` (wrong type)."""
    default = _STREAM_KEEPALIVE_SECONDS
    value = float(tunables.get_tunable("bridge.stream_keepalive_seconds", default))
    if value == default:
        return default  # the code's own value (tests may set it smaller to run fast); the checks below are for overrides
    if not math.isfinite(value) or value <= 0:
        warn_throttled(
            logger,
            "bridge.stream_keepalive_seconds",
            "tunables: override 'bridge.stream_keepalive_seconds'=%r is not a positive number; using %s",
            value,
            default,
            exc_info=False,
        )
        return default
    return max(value, _STREAM_KEEPALIVE_FLOOR_SECONDS)


# GET /sessions/active: a session whose last turn is younger than this is attach-eligible. 24 hours mirrors the supervisor's
# ``finalize_after_hours`` default (deliberately hardcoded rather than wired through a config knob): an older buffer is rolled
# over instead of attached. One that cannot be rewritten now (#838 B19) is attached as it is; the finalize tick may act on it
# then, which only extracts from it and never deletes the buffer, and a new turn makes it young again.
_ATTACH_MAX_AGE_HOURS = 24.0


def _sessions_active_blocking(persona_dir: Path, persona: str, provider: LLMProvider) -> dict[str, str | None]:
    """The whole launch decision of ``GET /sessions/active`` (#523): blocks; run in a worker thread.

    Returns ``{"session_id": <the most-recent-turn session that is still attach-eligible>}``. When there is none but a stale
    buffer exists (its last turn is older than ``_ATTACH_MAX_AGE_HOURS``), the most-recently-active stale buffer (tie-break:
    the lexicographically-largest sid, so the choice is deterministic) is rolled over (1c-A): its extraction runs to the end,
    chunk by chunk (a launch after a long never-extracted evening is slower, so that the new session still opens with the
    summary of the old one), then everything is folded and archived, the old buffer is
    deleted, and the NEW session id (seeded with the summary alone) is returned. When that rollover stops because the old
    conversation cannot be rewritten now (``NotNow``, #838 B19) and it can still be opened, its own id is returned.
    Otherwise ``{"session_id": None}``.

    Everything that reads a file or opens SQLite happens here, off the event loop; the memory store and Hebbian matrix are
    opened and closed in this thread (no SQLite object crosses threads). Any exception, ``ShutdownDeferred`` and
    ``ThrottleDeferred`` included, is answered ``{"session_id": None}``: the app then starts a fresh session.
    """
    from contextlib import ExitStack

    from brain.chat.rollover import perform_rollover
    from brain.chat.session import resolve_successor
    from brain.ingest.buffer import list_active_sessions, read_session

    stale_sid: str | None = None
    try:
        now = datetime.now(UTC)
        best_sid: str | None = None
        best_ts: datetime | None = None
        stale_ts: datetime | None = None
        for sid in list_active_sessions(persona_dir):
            try:
                turns = read_session(persona_dir, sid)
            except (ValueError, OSError):
                # Defensive: a malformed session_id on disk or unreadable
                # file shouldn't take the endpoint down. Skip and move on.
                continue
            if not turns:
                continue
            raw_ts = turns[-1].get("ts")
            if not raw_ts:
                # Defensive — ingest_turn always writes a ts, so this
                # should not happen in practice. Skip.
                continue
            try:
                last = datetime.fromisoformat(str(raw_ts).replace("Z", "+00:00"))
                if last.tzinfo is None:
                    last = last.replace(tzinfo=UTC)
            except (ValueError, TypeError):
                continue
            age_hours = (now - last).total_seconds() / 3600.0
            if age_hours >= _ATTACH_MAX_AGE_HOURS:
                if stale_ts is None or last > stale_ts or (last == stale_ts and sid > (stale_sid or "")):
                    stale_ts = last
                    stale_sid = sid
                continue
            if best_ts is None or last > best_ts:
                best_ts = last
                best_sid = sid

        if best_sid is not None:
            return {"session_id": best_sid}
        if stale_sid is None:
            return {"session_id": None}
        with ExitStack() as stack:
            store = MemoryStore(persona_dir / "memories.db", integrity_check=False)
            stack.callback(store.close)
            hebbian = HebbianMatrix(persona_dir / "hebbian.db")
            stack.callback(hebbian.close)
            not_now: list = []
            new_sid = perform_rollover(
                persona_dir, stale_sid, persona,
                seed_mode="summary_only", now=now, provider=provider,
                store=store, hebbian=hebbian, not_now=not_now,
            )
        # Only when a send could read it: the buffer a send resolves to. One that cannot be read raises, answered below.
        if new_sid is None and not_now and read_session(persona_dir, resolve_successor(persona_dir, stale_sid) or stale_sid):
            return {"session_id": stale_sid}
        return {"session_id": new_sid}
    except Exception:
        logger.exception("sessions_active: launch decision failed stale_sid=%s", stale_sid)
        return {"session_id": None}


def _sessions_active_task_done(state: BridgeAppState, task: asyncio.Future) -> None:
    """Done-callback of the shared launch-decision task: frees the slot (only if it still holds this task) and always
    retrieves the task's exception, so a task whose every client went away never logs "exception was never retrieved"."""
    if state.sessions_active_task is task:
        state.sessions_active_task = None
    if not task.cancelled():
        task.exception()


def _shared_sessions_active_task(state: BridgeAppState) -> asyncio.Future:
    """The ONE in-flight launch decision for this persona: the running task, or a new one (#523).

    A second ``GET /sessions/active`` while a rollover runs (the app's one replay after a cut connection, the panel's
    send-time call, a second panel) awaits the same task and gets the same answer instead of finding the extraction lock
    held and answering null. The task is not any request's own, so a client that goes away does not cancel the work;
    ``tracked_to_thread`` counts it for the shutdown (#456/#458). Runs on the event loop with no ``await`` between the lookup
    and the create, so two requests cannot both create one. A done task counts as absent (its done-callback is scheduled with
    ``call_soon``, so it may not have cleared the slot yet); the slot is cleared only by that callback.
    """
    task = state.sessions_active_task
    if task is not None and not task.done():
        return task
    task = asyncio.ensure_future(
        tracked_to_thread(
            "sessions active", _sessions_active_blocking, state.persona_dir, state.persona, state.provider
        )
    )
    state.sessions_active_task = task
    task.add_done_callback(lambda t: _sessions_active_task_done(state, t))
    return task


async def _sessions_active_body(task: asyncio.Future) -> AsyncIterator[bytes]:
    """The streamed body of ``GET /sessions/active``: one space every ``bridge.stream_keepalive_seconds`` while the launch
    decision runs, then its JSON (leading whitespace is valid JSON, so ``r.json()`` parses it unchanged). The spaces keep a
    long launch rollover from being cut as idle (WKWebView cuts an idle request at about 60 s; see ``_MODEL_CHECK_TIMEOUT_S``).
    A fast decision's JSON is the first and only body message. The status (200) is sent before the first byte, so a failure
    after that, including a refused ``tracked_to_thread`` registration landing on the task, is answered with
    ``{"session_id": null}`` here, never a cut body."""
    interval = _stream_keepalive_seconds()
    while True:
        try:
            result = await asyncio.wait_for(asyncio.shield(task), timeout=interval)
            break
        except TimeoutError:
            yield b" "
        except Exception:
            logger.warning("sessions_active: the launch decision raised; answering null", exc_info=True)
            result = {"session_id": None}
            break
    yield json.dumps(result).encode()


def _chat_error_code(exc: BaseException) -> str:
    """Stable client code for a failed chat turn (#246): ``auth_expired`` when the
    failing call's own text is an auth failure, ``model_unavailable`` (#440) when the
    CLI rejected the model, ``reply_declined`` (#416) when Claude's safety check stopped the reply, else the generic
    ``provider_failed``. Auth wins."""
    text = str(exc)
    if provider_auth.is_auth_failure(text):
        return "auth_expired"
    if model_error.is_model_rejection(text):
        return "model_unavailable"
    if refusal.category(text) is not None:
        return "reply_declined"
    return "provider_failed"


def _chat_error_model(exc: BaseException, provider: Any = None) -> str | None:
    """The model to name in a ``reply_declined`` error (the one that ran) or in a ``model_unavailable`` error: the one the CLI said it rejected, else the one the
    subprocess was run with (the ``model=`` token the provider added). Never a fresh lookup of the configured
    model: a settings change can land while a call runs, and the user must not be told the model they just chose
    is unavailable (#448).
    None for any other error. Always valid model grammar. ``provider`` is accepted for the existing callers."""
    text = str(exc)
    if provider_auth.is_auth_failure(text):
        return None
    if not model_error.is_model_rejection(text):
        return refusal.model(text)
    return model_error.rejected_model_name(text, None)


def _chat_error_detail(exc: BaseException, provider: Any) -> str:
    """HTTP ``detail`` for a failed /chat: the code, plus ``:<model>`` when the error names one."""
    code = _chat_error_code(exc)
    model = _chat_error_model(exc, provider)
    return f"{code}:{model}" if model else code


# Modules the bridge loads lazily that register settings (see the boot pass in the lifespan).
_SETTING_MODULES: tuple[str, ...] = (
    "brain.file_store",
    "brain.memory.embedding_backfill",
    "brain.memory.judge_eval",
    "brain.memory.judge_full_ft",
    "brain.memory.judge_lora",
    "brain.memory.judge_selftune",
    "brain.memory.relevance_judge",
)


def _import_setting_modules() -> list[str]:
    """Import every module of ``_SETTING_MODULES`` one at a time and return the names that failed.

    Each import is its own ``try``: one module that cannot be imported (a missing optional dependency, a broken file) must
    not stop the others from registering their settings, nor the boot pass from running. The failure is logged here.
    """
    import importlib

    failed: list[str] = []
    for name in _SETTING_MODULES:
        try:
            importlib.import_module(name)
        except Exception as exc:  # noqa: BLE001 - any failure of one import; the rest still load
            failed.append(name)
            logger.warning(
                "tunables boot pass: could not import %s (%s); its settings are not in the file until a process that imports it syncs",
                name, exc,
            )
    return failed

# Save-time check of a newly chosen model id (#440): one tiny real call, so a typo is refused with a specific
# message instead of failing later inside the jobs that use it. The budget is for the whole save. The app's request has no timeout of its own (bridge.ts
# `bridgeFetch` sets no AbortSignal), so the limit that applies is the webview's network stack: WKWebView
# (macOS) cuts an idle request at about 60 s; WebView2 and WebKitGTK are not known to cut earlier. A custom id
# is also not replayed, so a cut request would show an error while the bridge still saves. 30 s keeps the
# worst case (a hanging CLI) at half of that; a rejected id answers in seconds.
_MODEL_CHECK_TIMEOUT_S = tunables.register(
    "provider.model_check_timeout_seconds", 30.0,
    description="Seconds to wait when checking that a newly chosen model works.",
)
_MODEL_CHECK_PROMPT = "Reply with the single word OK."
_MIN_PROBE_S = 1  # a probe given less than this is not started


def _check_budget_s() -> float:
    return float(tunables.get_tunable("provider.model_check_timeout_seconds", _MODEL_CHECK_TIMEOUT_S))


def _check_model_blocking(model_id: str, timeout_s: float | None = None) -> tuple[str, str]:
    """Run ONE ``probe()`` with ``model_id``. Returns ``("ok", "")``, ``("rejected", "")`` or
    ``("inconclusive", <reason>)``. Never raises. The probe uses the stream-json output chat uses, so a rejection
    is classified from the CLI's ``model_not_found`` code and not only from its sentence (#448, owner decision
    on D8a). No ``persona_dir`` is passed, so no usage row is written, and the call is suppressed in
    ``model_error`` so a refused id leaves no record or WARNING.
    ``timeout_s`` is the time this probe may use (default: the whole Apply budget)."""
    timeout = max(_MIN_PROBE_S, int(_check_budget_s() if timeout_s is None else timeout_s))
    try:
        with model_error.suppressed():
            ClaudeCliProvider(probe_model=model_id, timeout_seconds=timeout).probe(_MODEL_CHECK_PROMPT)
        return "ok", ""
    except provider_auth.ProviderAuthDeferred:
        return "inconclusive", "auth_deferred"
    except cli_throttle.ShutdownDeferred:
        return "inconclusive", "stopping"
    except TimeoutError:
        return "inconclusive", "timeout"
    except Exception as exc:  # noqa: BLE001 - any other failure only means "could not check"
        if getattr(exc, "stage", None) == "claude_cli_timeout":
            return "inconclusive", "timeout"
        if provider_auth.is_auth_failure(str(exc)):  # auth wins over a model signal, as in _chat_error_code
            return "inconclusive", "auth_failed"
        if model_error.is_model_rejection(str(exc)):
            return "rejected", ""
        return "inconclusive", "failed"


# Time source for the save-time check's budget arithmetic (a seam so tests can move time without touching
# the global ``time.monotonic`` that asyncio's own scheduler uses).
_clock = time.monotonic


async def _apply_chat_model(model: str, *, check: bool, lock: asyncio.Lock) -> tuple[int, dict[str, Any]]:
    """Set the chat model: validate, check it, write the install's settings file. Returns ``(status, body)``.

    The ONE implementation behind the picker's ``POST /persona/config/model`` and ``nell model set``. The chat model
    is the install-wide ``model.interactive_chat`` entry of ``tunables.toml`` (every bridge reads it on every call, so
    there is no live provider to switch). ``model`` is what the user chose, a word (sonnet / opus / haiku) or a
    full id, applied with the one write rule of ``brain.bridge.model_tier.set_job_models``: the pick WRITES its id as
    the entry's value (``sonnet`` the chat job's shipped default id, ``opus`` the Opus id, ``haiku`` the alias, a full
    id exactly as typed). The words ``sonnet`` and ``haiku`` are not probed (the shipped ids were verified); ``opus``
    and any full id, including one equal to the default, are first checked with one real stream-json call (#440, #448)
    when ``check`` is true: if Claude rejects it nothing is written; any other check failure (timeout, expired login,
    rate limit) saves it unchecked. ``lock`` is the single-flight lock all checks share.

    Returns (200, {ok: true, model: <the id the chat job runs after the write>, checked?}),
            (400, {ok: false, error: "unknown_model", valid: [...]}),
            (400, {ok: false, error: "model_unavailable", model: <id>}) or
            (500, {ok: false, error: "tunables_unwritable", detail}).
    """
    from brain.bridge.model_tier import (
        KNOWN_MODELS,
        configured_job_models,
        is_valid_model,
        model_for_tier,
        needs_probe,
        resolve_choice,
        set_job_models,
    )
    from brain.tunables import TunablesWriteError

    if not is_valid_model(model):
        return 400, {"ok": False, "error": "unknown_model", "valid": sorted(KNOWN_MODELS)}
    to_write = resolve_choice(model)
    checked: bool | None = None
    if check and to_write is not None and needs_probe(model):
        budget = _check_budget_s()
        contended = lock.locked()  # another check is running
        waiting_since = _clock()  # a wait for the lock counts against the budget, so a save stays inside it
        async with lock:
            waited = (_clock() - waiting_since) if contended else 0.0
            remaining = budget - waited
            if remaining >= _MIN_PROBE_S:
                outcome, reason = await tracked_to_thread("model check", _check_model_blocking, to_write, remaining)
            else:  # the wait behind another check used the budget: save unchecked, as for any inconclusive check
                outcome, reason = "inconclusive", "budget"
        if outcome == "rejected":
            return 400, {"ok": False, "error": "model_unavailable", "model": to_write}
        checked = outcome == "ok"
        if not checked:
            logger.info("model check for %s was inconclusive, saved unchecked: reason=%s", to_write, reason)
        if checked:
            # An id the probe just proved usable is no longer rejected: drop any earlier runtime record.
            model_error.note_success(to_write)
    old_chat = configured_job_models()[TIER_INTERACTIVE_CHAT]
    try:
        await asyncio.to_thread(set_job_models, {TIER_INTERACTIVE_CHAT: model})
    except TunablesWriteError as exc:
        return 500, {"ok": False, "error": "tunables_unwritable", "detail": str(exc)}
    after = configured_job_models()
    new_chat = after[TIER_INTERACTIVE_CHAT]
    model_error.switch(old_chat, new_chat, keep=after.values())
    if checked is False:
        model_error.note_unconfirmed(new_chat)  # shown in /persona/state until a clean reply
    else:
        model_error.clear_unconfirmed(new_chat)
    body: dict[str, Any] = {"ok": True, "model": model_for_tier(TIER_INTERACTIVE_CHAT)}
    if checked is not None:
        body["checked"] = checked
    return 200, body


async def _flush_cost_series_at_stop(persona_dir: Path) -> None:
    """The bridge's clean stop saves the cost-series samples still buffered in
    memory (name-recall fix S146, S164: only a crash may lose them; a normal
    stop must not, or a restart would not continue from the saved timings).
    Opens its own short-lived store in a worker thread; never raises."""

    def _flush() -> None:
        store = MemoryStore(persona_dir / "memories.db", integrity_check=False)
        try:
            cost_series.flush(store)
        finally:
            store.close()

    try:
        await asyncio.to_thread(_flush)
    except Exception:
        logger.exception("cost-series flush failed during shutdown")
    # Name-recall fix S189: the recall diagnostics records buffered while the log's
    # lock was held are written at a clean stop too (never waits, never raises).
    try:
        from brain.memory import recall_diagnostics

        await asyncio.to_thread(
            recall_diagnostics.flush_pending, recall_diagnostics.diagnostics_path(persona_dir)
        )
    except Exception:
        logger.exception("recall diagnostics flush failed during shutdown")


# ---------------------------------------------------------------------------
# Request/response models
# ---------------------------------------------------------------------------


class ModelConfigReq(BaseModel):
    model: str


class PronounConfigReq(BaseModel):
    preset: str | None = None
    set: dict | None = None


class NotesConfigReq(BaseModel):
    enabled: bool


class KindledLinkConfigReq(BaseModel):
    enabled: StrictBool
    relay_url: str | None = None
    relay_url: str | None = None


class NewSessionReq(BaseModel):
    client: Literal["cli", "tauri", "tests"] = "cli"


class NewSessionResp(BaseModel):
    session_id: str
    persona: str
    created_at: str


class SharedFileRef(BaseModel):
    """A file the user attached this turn, as returned by /upload.

    ``kind`` discriminates the on-disk store: an ``image`` resolves under
    ``<persona_dir>/images/<sha>.<ext>`` (media_type gives the ext), a
    ``file`` under ``<persona_dir>/files/<sha>``. The sha is the sole path
    component; ``filename`` is display-only metadata (never a path part) so a
    crafted filename cannot traverse (C17).
    """

    kind: Literal["image", "file"]
    sha: str = Field(..., min_length=64, max_length=64, pattern=r"^[0-9a-f]{64}$")
    media_type: str | None = Field(default=None, max_length=128)
    filename: str | None = Field(default=None, max_length=255)


class ChatReq(BaseModel):
    session_id: str = Field(..., min_length=36, max_length=36, pattern=r"^[0-9a-fA-F-]{36}$")
    message: str = Field(..., min_length=1, max_length=20_000)
    # Optional file attachments (images + non-image files) — references as
    # returned by /upload. Replaces the pre-P0 image-only image_shas transport
    # payload; each ref is resolved to an on-disk path the engine surfaces to
    # the model, which reads it back via the read_file MCP tool.
    shared_files: list[SharedFileRef] = Field(
        default_factory=list,
        max_length=8,
    )


class CloseReq(BaseModel):
    session_id: str = Field(..., min_length=36, max_length=36, pattern=r"^[0-9a-fA-F-]{36}$")


class SearchMemoriesReq(BaseModel):
    """Wire body for POST /tools/search_memories (INC-4, S9/S10).

    Mirrors brain.tools.impls.search_memories's own LLM-facing args
    (build_schemas) exactly — the MCP child forwards the tool call's
    arguments dict straight into this model, unchanged.
    """

    query: str
    emotion: str | None = None
    limit: int = 5
    exclude_ids: list[str] | None = None
    mode: Literal["semantic", "lexical"] = "semantic"
    order: Literal["relevance", "age"] = "relevance"


class VocabularyAddItem(BaseModel):
    """One name for POST /vocabulary/add, with the entry fields its caller wants (any other key is ignored)."""

    name: str
    fields: dict[str, Any] | None = None


class VocabularyAddReq(BaseModel):
    """Wire body for POST /vocabulary/add (#801 section 5): the names of one memory or batch."""

    items: list[VocabularyAddItem]


class VocabularyLookupReq(BaseModel):
    """Wire body for POST /vocabulary/lookup (#801 section 5): a list of names, or "all"."""

    names: list[str] | Literal["all"]


def _vocabulary_add_blocking(persona_dir: Path, req: VocabularyAddReq) -> dict:
    """Run the batch through the shared writer (the bridge is the owner); blocks on the vocabulary file's lock."""
    results = vocabulary_access.add_local(persona_dir, [(item.name, item.fields) for item in req.items])
    return {"results": [vocabulary_access.result_to_wire(r) for r in results]}


class ChatHistoryEntry(BaseModel):
    """One turn surfaced to the renderer.

    Renames the on-disk schema (``speaker``/``text``/``ts``) to the
    renderer-friendly ``role``/``content``/``ts``. ``turn`` is a 1-based
    line index synthesised by the endpoint — the buffer JSONL doesn't
    store turn numbers, but the client needs a stable cursor for
    pagination via ``before_turn``.
    """

    role: str
    content: str
    ts: str | None = None
    turn: int


class ChatHistoryResponse(BaseModel):
    """Wire response for GET /chat/history.

    ``messages`` is the tail of the surviving (post-corrupt-skip) turns,
    most recent ``limit`` items, ascending by ``turn``. ``next_before_turn``
    is the cursor for fetching the older page — ``None`` when there's no
    older page to fetch.
    """

    messages: list[ChatHistoryEntry]
    next_before_turn: int | None
    # The sid actually served — differs from the request sid after a rollover
    # redirect (#199), mirroring /chat's echo of the resolved sid.
    session_id: str


# Buffer session_id grammar — THE buffer grammar, imported rather than copied
# (#201), so /chat/history can serve any legitimately written session file
# (UUIDs from the bridge plus the ``sess_<8hex>`` fallback). Stricter than
# ChatReq (which requires UUIDs) but still rejects path traversal.


# ---------------------------------------------------------------------------
# App state container — held on app.state.bridge
# ---------------------------------------------------------------------------


@dataclass
class BridgeAppState:
    """Bridge runtime state held on app.state.bridge.

    Note: SQLite-backed stores (MemoryStore, HebbianMatrix) are NOT held
    here. Each worker thread / handler that needs them opens
    its own per-call instances against `persona_dir`. The `provider` is
    safe to share — it's stateless (Claude CLI invokes a subprocess per
    call; no long-lived resource).

    `auth_token` (H-C): None disables auth (test/dev). When set, all HTTP
    routes require Authorization: Bearer <token>; WS endpoints prefer
    Sec-WebSocket-Protocol: bearer, <token>, plus Origin allowlist.
    """

    persona_dir: Path
    persona: str
    client_origin: str
    started_at: datetime
    provider: LLMProvider
    event_bus: EventBus
    in_flight_locks: dict[str, asyncio.Lock]
    last_chat_at: datetime | None = None
    supervisor_thread: Any | None = None
    # #456 (Q6): the supervisor's state ("running" / "restarted" / "failed" ...), shown on /health and /persona/state.
    supervisor_status: Any | None = None
    migration_thread: Any | None = None  # compaction-backlog-migration (None when background threads are off)
    # True only on a bridge with background threads on (not the test-hook bridge): replies may start pass 2's own thread.
    pass2_drain_enabled: bool = False
    auth_token: str | None = None
    shutdown_controller: BridgeShutdownController | None = None
    # #523: the one in-flight launch decision of GET /sessions/active (``_shared_sessions_active_task``); None when idle.
    sessions_active_task: asyncio.Future | None = None


# ---------------------------------------------------------------------------
# Lifespan + app factory
# ---------------------------------------------------------------------------


# Test-only inhibit for the lifespan's background threads (the supervisor and the
# compaction-backlog-migration thread). The root ``tests/conftest.py`` sets it
# True so endpoint tests do not race a live supervisor over the session they just
# seeded (hunts/bridge-order-pollution-flakes).
# NOT an ops/user knob — no env var, no config; production never sets it. An
# explicit ``build_app(background_threads=...)`` always wins over this flag.
_background_threads_inhibited: bool = False


# #456 test seam for the real-process stop tests (spec section 8: test-only hooks). Set ONLY in-process, by the test
# launcher ``tests/bridge/_hooked_bridge.py`` before the runner starts; never from an environment variable, so nothing
# outside a test can start a bridge with a stub supervisor (pre-merge review O-5). None in production. When set:
# ``supervisor(stop_event)`` runs in place of the supervisor loop, ``start_tasks(persona_dir)`` starts the test's
# counted tasks, and no other background thread starts.
_lifespan_test_hooks: dict[str, Any] | None = None


class _TrackedSyncRoute(APIRoute):
    """Every synchronous endpoint but ``GET /health`` is a counted stop task while its worker thread runs (review of
    #458).

    The count is taken inside the thread, so uvicorn cancelling the request task after its 30 s graceful window does
    not uncount work that is still running (the same rule as ``tracked_to_thread``). A GET is not always a read:
    ``GET /sessions/active`` rolls a stale buffer over (a final extraction, memory writes, the buffer's deletion) and
    ``GET /kindled-link/my-code`` writes its identity files. Only ``/health``, which a stop must keep answering, is
    left uncounted."""

    def __init__(self, path: str, endpoint: Callable[..., Any], **kwargs: Any) -> None:
        is_health = path == "/health" and set(kwargs.get("methods") or ()) == {"GET"}
        if not inspect.iscoroutinefunction(endpoint) and not is_health:
            endpoint = _tracked_sync(f"request {path}", endpoint)
        super().__init__(path, endpoint, **kwargs)


def _tracked_sync(label: str, fn: Callable[..., Any]) -> Callable[..., Any]:
    import functools

    @functools.wraps(fn)  # FastAPI reads the endpoint's signature through __wrapped__
    def _run(*args: Any, **kwargs: Any) -> Any:
        # Sealed: ShutdownDeferred, which the app's handler answers with the admission middleware's 503 body.
        handle = shutdown_progress.registry.register(label)
        try:
            return fn(*args, **kwargs)
        finally:
            shutdown_progress.registry.unregister(handle)

    return _run


def build_app(
    persona_dir: Path,
    client_origin: str = "cli",
    tick_interval_s: float | None = None,
    idle_shutdown_seconds: float | None = None,
    auth_token: str | None = None,
    shutdown_controller: BridgeShutdownController | None = None,
    allowed_origins: tuple[str, ...] = DEFAULT_ALLOWED_ORIGINS,
    background_threads: bool | None = None,
) -> FastAPI:
    """Build a FastAPI app for the given persona. Public for tests + daemon.

    auth_token: when set, HTTP routes require Authorization: Bearer <token>
    and WS endpoints require Sec-WebSocket-Protocol: bearer, <token>.
    None (default) disables auth — used by tests and offline dev. Production
    runner.py always passes a fresh ephemeral token.

    allowed_origins: WebSocket Origin header allowlist (extra defense
    against browser-based attacks if someone proxies localhost). "null"
    matches CLI/non-browser clients; "tauri://localhost" matches SP-8.

    tick_interval_s: the supervisor's tick in seconds. None (default) leaves it to
    ``run_folded``, which reads the ``embedding_backfill.tick_interval_seconds`` setting.

    background_threads: start the supervisor + compaction-backlog-migration
    threads in the lifespan. None (default) → ``not _background_threads_inhibited``,
    resolved at lifespan-enter so a test may flip the flag after constructing the
    app. Production (runner.py) passes nothing and the flag is False → threads on.
    """

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        bg = (
            background_threads
            if background_threads is not None
            else not _background_threads_inhibited
        )
        hooks = _lifespan_test_hooks
        if hooks is not None:
            logger.warning("bridge lifespan: TEST HOOKS ON (stub supervisor and stub tasks)")
        if not bg:
            logger.warning(
                "bridge lifespan: background threads OFF (supervisor + backlog migration "
                "not started) — test/dev inhibit; production never sets this"
            )
        # Per HA hardening: NO persistent SQLite stores held on app.state.
        # Each worker thread / handler opens its own per-call stores against
        # persona_dir. The lifespan only constructs the provider (stateless),
        # the EventBus, the supervisor thread, and the idle watcher.
        #
        # The chat job (#154) is built like every other job: the persona's provider kind, and the model its
        # install-wide `model.interactive_chat` setting names, looked up on every call (nothing is
        # held on this provider, so a settings change reaches the next turn without a restart).
        provider = build_tier_provider(persona_dir, TIER_INTERACTIVE_CHAT)

        bus = EventBus()
        bus.bind_loop(asyncio.get_running_loop())
        events.set_publisher(bus.publish)

        # #456: one stop per bridge app. A new app in this process (tests) starts unstopped; the controller is the
        # bridge's single stop entry point (a local one when none is passed). A stop that already began (a signal
        # before the lifespan, review S1) keeps the process-wide flag set. The task registry is the process's own (a
        # bridge process runs one app); tests that build several apps reset it themselves.
        controller = (
            shutdown_controller
            if isinstance(shutdown_controller, BridgeShutdownController)
            else BridgeShutdownController()
        )
        if not controller.stopping:
            cli_throttle.clear_shutdown()
        if controller.persona_dir is None:
            controller.configure(persona_dir)

        app.state.bridge = BridgeAppState(
            persona_dir=persona_dir,
            persona=persona_dir.name,
            client_origin=client_origin,
            started_at=datetime.now(UTC),
            provider=provider,
            event_bus=bus,
            in_flight_locks={},
            auth_token=auth_token,
            shutdown_controller=shutdown_controller,
        )
        logger.info("bridge started persona=%s pid=%d", persona_dir.name, os.getpid())
        # #122: resolve the claude spawn cwd once at start so a missing memory-free
        # directory is WARNED here (the helper logs it), not at the first spawn.
        _work_dir = _claude_work_dir()
        if _work_dir is not None:
            logger.info("claude working directory: %s", _work_dir)
        # #302: running from a brain overlay → mark its folder in use so a later
        # `nell update` prune leaves it alone while this process lives. Fail-soft.
        try:
            from brain.update.overlay import mark_in_use

            mark_in_use()
        except Exception:
            logger.warning("could not mark the brain overlay in use", exc_info=True)

        # The settings file boot pass (spec 2026-07-04, reshaped in #529): create tunables.toml with every registered
        # setting, add the ones a new version registered, move a value that still equals its old default onto the new
        # default. Fail-soft: sync_file swallows its own errors; belt-and-braces here so an import problem can't block
        # startup either. An unreadable file is left alone and reported with its line.
        _registry_complete = False
        try:
            from brain.tunables import sync_file

            # Importing a module is what registers its settings, and the pass writes only what is registered in THIS
            # process. These modules are otherwise loaded lazily (by the supervisor, an upload, a weekly tick), so import
            # them first: the file then lists every setting from the first boot (a test compares it with a scan of every
            # register call, so a module missing here fails it). Each import is isolated, so one that fails is logged and
            # the pass still runs; the old-file fold below then treats the registry as incomplete.
            _registry_complete = not _import_setting_modules()
            sync_file(startup_copy=True)
            # A settings file that is a link whose target is gone was left as it is: this kindled's window says so (B75).
            question_notice.link_gone(get_home() / tunables.FILE_NAME, persona_dir)
        except Exception as _exc:  # noqa: BLE001
            _registry_complete = False
            logger.warning("tunables boot pass skipped: %s", _exc)

        # Backward compatibility, permanent: an old JSON settings file at KINDLED_HOME (NOT under this persona's directory:
        # an earlier version of this call passed persona_dir and silently migrated nothing) is folded into tunables.toml and
        # renamed. After the boot pass, before the persona-model fold below, and before the supervisor thread starts, so
        # no code can read a stale key. The bridge imports every module, so it folds the whole file; when a module could not
        # be imported above, the registry is incomplete and the fold waits (all-or-nothing), so no setting is discarded for it.
        try:
            from brain import paths as _home_paths
            from brain.tunables_migration import migrate_legacy_json

            migrate_legacy_json(_home_paths.get_home(), complete_registry=_registry_complete)
        except Exception as _exc:  # noqa: BLE001 - startup must not break on the fold
            logger.warning("old settings file fold skipped: %s", _exc)

        # Fold a saved per-persona model into the install-wide setting (once per install; this persona's own legacy
        # keys are cleared every start until gone). After the boot pass and the JSON fold above and BEFORE the touch
        # below, so the decision sees every persona's PREVIOUS open time.
        # Fail-soft: model_migration never raises, and a failure leaves the saved model in place for the next start.
        try:
            from brain import paths as _paths
            from brain.model_migration import migrate_persona_models

            migrate_persona_models(_paths.get_home(), persona_dir)
        except Exception as _exc:  # noqa: BLE001
            logger.warning("model migration skipped: %s", _exc)

        # Touch last_opened_at so PersonaPicker can sort by recency (v0.0.18+)
        try:
            cfg_path = persona_dir / "persona_config.json"
            _cfg = PersonaConfig.load(cfg_path, persona_dir=persona_dir)
            _cfg.touch_last_opened()
            # not over a link whose target is gone: the load gave the defaults and nothing is written there (B75)
            if not question_notice.link_gone(cfg_path, persona_dir):
                _cfg.save(cfg_path, persona_dir=persona_dir)
                logger.debug("last_opened_at touched persona=%s", persona_dir.name)
        except Exception as _exc:  # noqa: BLE001
            logger.warning("could not touch last_opened_at: %s", _exc)

        try:
            from brain.bridge.pronoun_nudge import maybe_write_pronoun_nudge
            maybe_write_pronoun_nudge(persona_dir, companion_name=persona_dir.name)
        except Exception as _exc:  # noqa: BLE001 — startup must not break on the nudge
            logger.warning("pronoun nudge check failed: %s", _exc)

        # Load the persona emotion vocabulary before any chat request can arrive.
        # Without this, every reader silently drops all persona-extension
        # emotions for ~15 min after launch (until the supervisor heartbeat tick
        # fires for the first time). Uses a short-lived store — no persistent
        # handle held on app.state per HA hardening rule.
        # This process owns her vocabulary from here on (#801 section 5): lookups run on the registry, and the add route and
        # every change run the shared writer here. Cleared when the bridge stops.
        vocabulary.set_bridge_owner(True)
        # The search index of her memories is checked at the bridge's start, and by no other process's sound open (#838 B90).
        # What is left: a fault the integrity check calls sound (an index behind or emptied, a changed trigger or index
        # statement, a bad averages record) lasts until the next hourly copy run or bridge start, or until a save fails;
        # chat that never goes idle puts the copy run off. Until then a search can miss memories or fail, a new memory can be
        # indexed wrongly, while the memory itself is saved, and edits, fades and deletes are not mended at their failure.
        check_search_index(persona_dir / "memories.db", finder="bridge start")
        _vocab_store = MemoryStore(persona_dir / "memories.db", integrity_check=False)
        try:
            _vocabulary_loaded = ensure_persona_vocabulary_loaded(persona_dir, store=_vocab_store)
        finally:
            _vocab_store.close()

        # The check on the feeling names in emotion_state.json (#801 section 7): once per start, only after her vocabulary has
        # loaded (a failed load drops nothing), before the start-up drain below. It never raises.
        if _vocabulary_loaded:
            run_state_names_pass(persona_dir)

        # No emotion-engine switch-over here (S107): the starter runs the rebuild as its own process before this bridge starts, so a
        # bridge started around the supervisor (python -m brain.bridge.runner) starts on the saved state.

        # The emotion engine's drain at start-up (spec 3.1 S4): alone, before the backlog migration; it catches and logs its
        # own failures and never raises.
        emotion_engine.engine_for(persona_dir).note_active(datetime.now(UTC))

        # Backwards-compat backlog migration — one-time, before the supervisor's
        # first daily compaction tick can fold a never-compacted backlog cold.
        # Runs in a daemon thread (best-effort, must not hold up startup or
        # shutdown); fully fault-isolated, so a migration failure can never break
        # the bridge coming up. The run-once marker (archived_conversations/
        # .compat_migrated) makes restarts cheap no-ops once drained.
        def _run_backlog_migration() -> None:
            try:
                from brain.chat.compaction import build_compaction_provider
                from brain.chat.compaction_migration import (
                    run_backlog_migration,
                    run_sections_migration,
                )

                # Sections-migration FIRST (round-9 N1): a cheap in-place shape
                # rewrite of the existing legacy summary row into the sectioned
                # form (tier 3, old-floor). Running it before the legacy backlog
                # drain means any row that drain touches is already sectioned, and
                # the tolerant reader + next cascade tick self-heal either way.
                run_sections_migration(persona_dir)

                # Migration folds with the compaction job's model, not the chat model.
                run_backlog_migration(
                    persona_dir, provider=build_compaction_provider(persona_dir)
                )
            except Exception:  # noqa: BLE001 — startup must not break on the migration
                logger.exception("compaction backlog migration thread crashed")

        if bg and hooks is None:
            # #456 (C9): a counted task while it runs; not started once the stop has begun.
            mig_thread = shutdown_progress.start_tracked_thread(
                "backlog migration",
                _run_backlog_migration,
                name="compaction-backlog-migration",
                daemon=True,
            )
            app.state.bridge.migration_thread = mig_thread

        # S82: seed is_chat_idle's anchor from the newest message timestamp
        # already saved in THIS persona's active_conversations/ buffers —
        # BEFORE the supervisor thread starts (same ordering rationale as the
        # tunables fold above: no reader of the anchor may run first).
        # No new persisted file; the function itself fails closed internally
        # on a malformed saved timestamp (S63), so this try/except is
        # belt-and-suspenders matching every other non-essential startup step.
        try:
            from brain.bridge.cli_throttle import seed_last_message_from_active_conversations

            seed_last_message_from_active_conversations(persona_dir)
        except Exception as _exc:  # noqa: BLE001 — startup must not break; already fails closed internally
            logger.warning("is-chat-idle seed from active_conversations failed: %s", _exc)

        # Floor bootstraps (name-recall fix S85, revised; spec §2): the cosine
        # (S91: only the COSINE one) bootstrap floor is computed ONCE per
        # process, here at process start, on a daemon thread off every reply
        # path (recall only peeks the caches). That thread also builds the
        # embedding model (its 2.2 GB download) whenever it is not built, floor
        # or no floor (#833): `enable_background_embedding_build` below makes
        # every other caller in this process take its keyword fallback until it
        # is built instead of waiting. Until the floor exists, the no-rerank
        # path renders keyword results only. The RERANK floor bootstraps on
        # first need in the background; a failed bootstrap is retried in the
        # background on each incoming message (`respond()`, S92) and at the
        # next lull by the central cadence jobs. Off with the other
        # background threads in tests. Fault-isolated: never breaks startup.
        # Started AFTER the is-chat-idle seed above (the retry rule reads the
        # same anchor through `chat_activity_marker`, so nothing may read it
        # before the seed) and before the supervisor thread.
        if bg and hooks is None:
            try:
                from brain.bridge import cli_throttle as _cli_throttle
                from brain.memory import floor_startup as _floor_startup

                _floor_startup.enable_background_embedding_build(persona_dir)
                app.state.bridge.floor_bootstrap_thread = _floor_startup.start_background(
                    persona_dir,
                    activity_marker=_cli_throttle.chat_activity_marker,
                    name="floor-bootstrap",
                )
            except Exception:  # noqa: BLE001 — startup must not break on the bootstrap thread
                logger.exception("floor bootstrap startup thread could not be started")

        # #854: the first open of the pattern store moves an old pattern file in, here and not on a chat turn. Off the
        # event loop: it can wait for the file's lock.
        try:
            from brain.attunement.store import read_learned_patterns

            await asyncio.to_thread(read_learned_patterns, persona_dir)
        except Exception as _exc:  # noqa: BLE001 - startup must not break on the pattern store
            logger.warning("attunement pattern store not opened at start: %s", _exc)

        # S84: "bridge start" for the empty-session prune (no message seen yet
        # in this process). Captured here, on this thread, BEFORE the supervisor
        # thread starts and before `yield` lets any /session/new in, so every
        # session this bridge creates is provably after it.
        bridge_started_at = datetime.now(UTC)

        # Spawn supervisor thread (non-daemon — joins on shutdown)
        from brain.bridge import supervisor as _supervisor_mod

        def _is_session_busy(sid: str) -> bool:
            """Best-effort cross-thread check: is a request in-flight for ``sid``?
            The supervisor's idle-gate (compaction + weekly rollover) defers a busy
            session so it never mutates/deletes a buffer mid-request (owner ruling
            2026-08-13). Reads the async ``in_flight_locks`` from the supervisor
            thread — ``asyncio.Lock.locked()`` is a plain bool read, safe enough for
            a best-effort belt; the worst case is deferring one idle tick.

            Only ``POST /chat`` (and the snapshot/WS turn paths) populate the
            locks; GET readers (``/chat/history``, ``/images``, ``/sessions/active``)
            are deliberately invisible here (#198 decision, 2026-09-13): the belt
            is a UX guard against swapping under an active *turn*, not the
            race-safety mechanism (that is ``registry_lock`` + the compaction lock
            + the ``rolled_to`` pointer + atomic ``os.replace``). A GET holding
            this lock would queue chat turns behind history hydration; a separate
            read counter would defer rollovers for millisecond reads that on POSIX
            keep the old inode anyway. The one Windows consequence — ``os.replace``
            refused under an open reader — is retried in ``rewrite_session_atomic``."""
            lk = app.state.bridge.in_flight_locks.get(sid)
            return lk is not None and lk.locked()

        stop_event = threading.Event()
        controller.add_stop_event(stop_event)
        sup_thread: threading.Thread | None = None
        if bg:
            # #456 (D1): the supervisor is a counted task from before its thread starts until its loop returns.
            sup_handle = shutdown_progress.registry.register("supervisor")

            sup_status = _supervisor_mod.SupervisorStatus()
            app.state.bridge.supervisor_status = sup_status
            from brain.bridge import state_file as _state_file_mod

            sup_status.on_change = lambda d: _state_file_mod.update(
                persona_dir, lambda st: setattr(st, "supervisor", d)
            )

            def _run_supervisor() -> None:
                try:
                    if hooks is not None:
                        hooks["supervisor"](stop_event)
                        return
                    # #456 (D9): a loop death restarts the loop; a startup death re-runs the startup once.
                    _supervisor_mod.run_supervised(
                        stop_event,
                        status=sup_status,
                        persona_dir=persona_dir,
                        provider=provider,
                        event_bus=bus,
                        tick_interval_s=tick_interval_s,
                        is_session_busy=_is_session_busy,
                        bridge_started_at=bridge_started_at,
                        activity=lambda job: shutdown_progress.registry.set_activity(
                            sup_handle, f"background job: {job}" if job else "supervisor"
                        ),
                    )
                finally:
                    shutdown_progress.registry.unregister(sup_handle)

            sup_thread = threading.Thread(target=_run_supervisor, name="sp7-supervisor", daemon=False)
            try:
                sup_thread.start()
            except BaseException:
                shutdown_progress.registry.unregister(sup_handle)
                raise
            app.state.bridge.supervisor_thread = sup_thread
            if hooks is not None:
                hooks["start_tasks"](persona_dir)
            else:
                # Pass 2 runs on its own short-lived thread per reply; replies may start it from here on. One start now
                # takes a leftover of an earlier run (or of `nell chat --no-bridge`), which would otherwise wait for the
                # next reply.
                app.state.bridge.pass2_drain_enabled = True
                try:
                    _start_pass2_drain(app.state.bridge)
                except Exception:  # noqa: BLE001 - an optional leftover drain must never keep the bridge from starting
                    logger.exception("pass-2 leftover drain not started; the queue stays saved")

        # #704: remember the protected folders once at start, off the event loop (the lock wait must not block it)
        await asyncio.to_thread(_remember_protected, persona_dir)

        # Idle-shutdown watcher (only if requested)
        idle_task = None
        if idle_shutdown_seconds is not None and idle_shutdown_seconds > 0:
            idle_task = asyncio.create_task(_idle_watcher(app.state.bridge, idle_shutdown_seconds))

        try:
            yield
        finally:
            # #456 stop sequence (spec 2.1, Q-B: no session drain, no close heartbeat):
            #   0. begin_stop belt (never overwrites the reason a path recorded first)
            #   1. cancel the idle watcher and the derived-model re-check
            #   2. wait, with no time limit, until the supervisor thread has ended and the task registry is empty,
            #      then seal it in the same step (nothing registers after)
            #   3. flush the cost series and recall diagnostics
            #   4. publish the shutdown event
            #   5. clear the publisher
            # A signal the monitor has not applied yet keeps its reason (review R2-S3, C13). "unknown" means no stop was
            # asked for (uvicorn ended for its own reasons); the runner's after-run decision records that as a crash.
            # Off the event loop: a first stop writes the bridge.json mark (review O-6).
            await asyncio.to_thread(controller.begin_stop, controller.signal_reason or _STOP_REASON_UNKNOWN)

            # 1. Cancel idle watcher
            if idle_task is not None:
                idle_task.cancel()
                try:
                    await idle_task
                except asyncio.CancelledError:
                    pass
                except Exception:
                    logger.exception("idle watcher raised during teardown")

            # 2. Wait for everything that is running. No internal time limit (C10): the user decides when to give up
            #    (the watcher's hard-exit offer); this process never writes "stopped" while work runs.
            while (sup_thread is not None and sup_thread.is_alive()) or not shutdown_progress.registry.seal():
                await asyncio.sleep(_STOP_POLL_S)

            # 3. Save the buffered cost-series samples (S146, S164) now that the supervisor, the only other flusher,
            #    has stopped.
            await _flush_cost_series_at_stop(persona_dir)

            # 4. Publish shutdown event
            try:
                bus.publish({"type": "shutdown", "clean": True, "reason": controller.reason, "at": _now()})
            except Exception:
                logger.exception("shutdown event publish failed")

            # 5. Clear publisher
            events.set_publisher(None)
            vocabulary.set_bridge_owner(False)
            logger.info("bridge stopped persona=%s", persona_dir.name)

    app = FastAPI(title="companion-emergence bridge", version="0.1.0", lifespan=lifespan)
    app.router.route_class = _TrackedSyncRoute

    # CORS — narrowly scoped to the same allowed_origins used for WS auth,
    # plus localhost dev origins (Tauri devUrl + Vite default ports). Bearer
    # auth still gates every route — CORS is not a security boundary, just a
    # same-origin policy waiver for the trusted local app surface.
    # #456 (C40, D21): once the stop has begun, every request except GET /health is refused with 503
    # {"code": "bridge_stopping"} and runs no engine code. A request admitted before the stop runs to its end.
    @app.middleware("http")
    async def _admission(request: Request, call_next):  # noqa: ANN202 - Starlette middleware signature
        if (
            cli_throttle.shutdown_requested()
            and request.method != "OPTIONS"
            and not (request.method == "GET" and request.url.path == "/health")
        ):
            return JSONResponse(
                status_code=503, content={"code": "bridge_stopping", "message": "the bridge is stopping"}
            )
        return await call_next(request)

    # A request admitted just before the stop whose worker registers after the seal (tracked_to_thread) is refused the
    # same way as one that arrives after it, not with a 500 (review of #458).
    @app.exception_handler(cli_throttle.ShutdownDeferred)
    async def _stopping(_request: Request, _exc: cli_throttle.ShutdownDeferred) -> JSONResponse:
        return JSONResponse(status_code=503, content={"code": "bridge_stopping", "message": "the bridge is stopping"})

    from fastapi.middleware.cors import CORSMiddleware

    cors_origins = list(allowed_origins) + list(DEV_ALLOWED_ORIGINS)
    # Extend the WS Origin allowlist with the same dev origins so
    # browser-mode WebSocket connections to /stream pass the Origin
    # check. Bearer subprotocol auth still gates every connection.
    allowed_origins = tuple(list(allowed_origins) + list(DEV_ALLOWED_ORIGINS))
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type"],
        # Windows WebView2/Chromium can preflight loopback calls from the
        # Tauri renderer with Access-Control-Request-Private-Network. Without
        # this, the browser turns an otherwise healthy local bridge into a
        # generic `Failed to fetch` / "Bridge unreachable" UI error.
        allow_private_network=True,
    )

    # ── H-C: auth + Origin check helpers ──────────────────────────────────
    # HTTP: require `Authorization: Bearer <token>` when auth_token is set.
    # WS: require `Sec-WebSocket-Protocol: bearer, <token>` + Origin allowlist.
    # Both no-op when auth_token is None (test/dev mode).

    import secrets as _secrets

    from fastapi import Header

    def _consteq(a: str, b: str) -> bool:
        """Constant-time string compare. secrets.compare_digest handles
        tokens of different lengths safely."""
        return _secrets.compare_digest(a.encode(), b.encode())

    # auth_token captured by closure; tests pass None to disable.
    async def require_http_auth(
        authorization: str | None = Header(default=None),
    ) -> None:
        if auth_token is None:
            return  # auth disabled (tests / offline dev)
        if not authorization or not authorization.startswith("Bearer "):
            raise HTTPException(status_code=401, detail="missing bearer token")
        token = authorization[len("Bearer ") :]
        if not _consteq(token, auth_token):
            raise HTTPException(status_code=401, detail="invalid token")

    def _ws_subprotocol_parts(ws: WebSocket) -> list[str]:
        raw = ws.headers.get("sec-websocket-protocol", "")
        return [part.strip() for part in raw.split(",") if part.strip()]

    def _ws_subprotocol_token(ws: WebSocket) -> str:
        """Extract a browser-friendly WS bearer token from subprotocols.

        Supported form: Sec-WebSocket-Protocol: bearer, <token>.
        """
        parts = _ws_subprotocol_parts(ws)
        for i, part in enumerate(parts[:-1]):
            if part.lower() == "bearer":
                return parts[i + 1]
        return ""

    def _ws_accept_subprotocol(ws: WebSocket) -> str | None:
        parts = _ws_subprotocol_parts(ws)
        return "bearer" if any(part.lower() == "bearer" for part in parts) else None

    def _check_ws_auth(ws: WebSocket) -> tuple[bool, str]:
        """Return (ok, reason). Caller closes the WS with reason on False."""
        # Origin check first — cheap, defends against browsers.
        origin = ws.headers.get("origin") or "null"
        if origin not in allowed_origins:
            logger.warning("WS rejected: origin=%r not in allowlist", origin)
            return False, "origin not allowed"
        # Token check second (closure-captured auth_token).
        if auth_token is None:
            return True, ""  # auth disabled
        token = _ws_subprotocol_token(ws)
        if not token:
            return False, "missing token"
        if not _consteq(token, auth_token):
            return False, "invalid token"
        return True, ""

    @app.get("/health", dependencies=[Depends(require_http_auth)])
    def health() -> dict[str, Any]:
        s: BridgeAppState = app.state.bridge
        uptime = (datetime.now(UTC) - s.started_at).total_seconds()

        # Walk + alarms — lightweight; defensive against fresh persona dirs.
        # Narrow tuple so programming bugs (KeyError, AttributeError) inside
        # walk_persona / compute_pending_alarms surface as 500 rather than
        # leaving /health silently green forever.
        health_scan = "ok"
        health_error: str | None = None
        try:
            anomalies = walk_persona(s.persona_dir)
            alarms = compute_pending_alarms(s.persona_dir)
        except (OSError, sqlite3.Error, ValueError) as exc:
            logger.warning("health walk failed", exc_info=True)
            anomalies = []
            alarms = []
            health_scan = "failed"
            health_error = f"{type(exc).__name__}: {exc}"

        sup_thread = s.supervisor_thread
        if sup_thread is None:
            sup_status = "not-started"
        elif sup_thread.is_alive():
            sup_status = "alive"
        else:
            sup_status = "dead"

        # #286: which brain-main overlay THIS process runs (None = the release
        # brain). The app's version handshake accepts a newer overlay brain.
        try:
            running = loaded_overlay()
        except Exception:  # the restart health-poll path: must never 500
            logger.warning("overlay probe failed", exc_info=True)
            running = None

        # #364: replies that failed to parse, per site, so a quiet fallback shows.
        try:
            parse_failures = count_recent_parse_failures(s.persona_dir)
        except OSError:  # the restart health-poll path: must never 500
            logger.warning("parse-failure count failed", exc_info=True)
            parse_failures = {}

        return {
            "liveness": "ok",
            "version": _brain_version,
            "build": str(build_identity.current()),  # #594; `version` stays bare: the app's handshake parses it
            "persona": s.persona,
            "uptime_s": int(uptime),
            "pid": os.getpid(),
            "sessions_active": len(all_sessions()),
            "last_chat_at": s.last_chat_at.isoformat() if s.last_chat_at else None,
            "supervisor_thread": sup_status,
            # #456 (Q6): "running" / "restarted" (with the error) / "failed" / "stopped", or None (not started).
            "supervisor": s.supervisor_status.as_dict() if s.supervisor_status is not None else None,
            "health_scan": health_scan,
            "health_error": health_error,
            "pending_alarms": len(alarms),
            "anomalies": len(anomalies),
            "parse_failures_24h": parse_failures,
            # #501: how often each `count_throttled` site fired: mostly work a cap or gate dropped, but also lock waits, files
            # that could not be read and faults of the call counter, so a count is not always lost work. In memory only: it
            # covers this process's uptime_s, not a day.
            "cap_counts_since_start": counts_since_start(),
            # #246: the brain's CLI login state — "expired" means background LLM
            # calls are backed off and the app should offer re-authorisation.
            "provider_auth": provider_auth.state(),
            # #799: today's home-wide count of background model calls (0 with no file or a bad one; never raises).
            "background_calls_today": call_counter.today_total(),
            "overlay": None if running is None else {
                "commit": running["commit"], "brain_version": running["brain_version"],
                "bundle_match": running["bundle_match"]},
            # #335: the user's escape hatch is on, so any overlay is ignored on purpose;
            # the app must not restart this bridge to "finish" an update every launch.
            "overlay_disabled": bool(os.environ.get("KINDLED_NO_OVERLAY")),
        }

    @app.post(
        "/session/new", response_model=NewSessionResp, dependencies=[Depends(require_http_auth)]
    )
    def session_new(req: NewSessionReq) -> NewSessionResp:
        s: BridgeAppState = app.state.bridge
        sess = create_session(s.persona)
        return NewSessionResp(
            session_id=sess.session_id,
            persona=s.persona,
            created_at=sess.created_at.isoformat(),
        )

    @app.get("/sessions/active", dependencies=[Depends(require_http_auth)])
    async def sessions_active_endpoint() -> StreamingResponse:
        """Return the session the app should attach to on launch: ``{"session_id": "<uuid>"}`` or ``{"session_id": null}``.

        The decision (``_sessions_active_blocking``: the attach-eligible session, or the rollover of a stale buffer, whose
        extraction runs to the end, #523) runs in a worker thread as ONE shared task per persona
        (``_shared_sessions_active_task``): a request that arrives while it runs waits for the same answer. On the event loop
        this route only looks the task up and streams: one space every ``bridge.stream_keepalive_seconds`` until the task is
        done, then the JSON (``_sessions_active_body``), so a launch rollover that takes minutes is not cut as idle. Always
        200 ``application/json``; the fast paths answer in milliseconds with the JSON as the only body message.
        """
        s: BridgeAppState = app.state.bridge
        return StreamingResponse(_sessions_active_body(_shared_sessions_active_task(s)), media_type="application/json")

    @app.get("/state/{session_id}", dependencies=[Depends(require_http_auth)])
    def state_endpoint(session_id: str) -> dict[str, Any]:
        session_id = _validate_path_session_id(session_id)
        s: BridgeAppState = app.state.bridge
        # F-201 Phase B: hydrate from disk if the in-memory registry was
        # cleared by a bridge restart but the buffer file still exists.
        sess = get_or_hydrate_session(s.persona_dir, s.persona, session_id)
        if sess is None:
            raise HTTPException(status_code=404, detail="session not found")
        # Redirect: rebind to the RESOLVED sid so a post-rollover old sid reports
        # the successor's in-flight state, not the gone old id (C20/C21).
        session_id = sess.session_id
        in_flight = session_id in s.in_flight_locks and s.in_flight_locks[session_id].locked()
        return {
            "session_id": sess.session_id,
            "persona": sess.persona_name,
            "turns": sess.turns,
            "last_turn_at": sess.last_turn_at.isoformat() if sess.last_turn_at else None,
            "history_len": len(sess.history),
            "in_flight": in_flight,
        }

    # ── /persona/state — NellFace app panels' aggregated read ──────────────
    @app.get("/persona/state", dependencies=[Depends(require_http_auth)])
    def get_persona_state() -> dict[str, Any]:
        """Aggregated persona state for the NellFace UI panels.

        Composes emotions / body / interior / soul_highlight / mode in a
        single round-trip. Fail-soft per subsystem — fresh personas or
        partial data still return 200 with the available pieces.
        """
        from brain.bridge.persona_state import build_persona_state

        state = build_persona_state(persona_dir)
        sup_state = app.state.bridge.supervisor_status
        if isinstance(state, dict):
            state["supervisor"] = sup_state.as_dict() if sup_state is not None else None  # #456 (Q6)
        return state

    # ── /persona/feed — visible inner life journal ──────────────────────────
    @app.get("/persona/feed", dependencies=[Depends(require_http_auth)])
    def get_persona_feed() -> dict[str, Any]:
        """Visible inner life journal for the NellFace feed panel.

        Returns up to 50 entries (newest first) from all five inner-life
        streams: dreams, research, soul crystallizations, outreach, and
        voice-edit proposals. Fail-soft per source — partial data still
        returns 200 with the available entries.
        """
        from brain.bridge.feed import build_feed

        entries = build_feed(persona_dir, limit=50)
        return {"entries": [e.to_dict() for e in entries]}

    # ── /persona/attunement — attunement state inspection ───────────────────
    @app.get("/persona/attunement", dependencies=[Depends(require_http_auth)])
    def get_attunement() -> dict[str, Any]:
        """Return current attunement state for the inspection panel (spec §10)."""
        from dataclasses import asdict

        from brain.attunement.backfill import read_state_file
        from brain.attunement.store import read_current_read, read_learned_patterns
        current = read_current_read(persona_dir)
        patterns = read_learned_patterns(persona_dir)
        _maturity_order = {"known": 0, "forming": 1, "immature": 2, "falsified": 3}
        patterns_sorted = sorted(patterns, key=lambda p: _maturity_order.get(p.maturity, 99))
        try:
            backfill = read_state_file(persona_dir) or None  # missing or corrupt: None
        except OSError:  # json-io: ok -- 2.3: the read reported it
            backfill = None
        return {
            "current_read": asdict(current) if current else None,
            "learned_patterns": [asdict(p) for p in patterns_sorted],
            "backfill": backfill,
        }

    # ── /kindled-link/{peers,transcript,holds} — read endpoints ────────────
    @app.get("/kindled-link/peers", dependencies=[Depends(require_http_auth)])
    def kindled_peers() -> dict[str, Any]:
        from brain.kindled_link.store import KindledLinkStore, kindled_db_path
        from brain.kindled_link.views import list_peers
        db = kindled_db_path(persona_dir)
        if not db.exists():
            return {"peers": []}
        store = KindledLinkStore(db, integrity_check=False)
        try:
            return {"peers": list_peers(store)}
        finally:
            store.close()

    @app.get("/kindled-link/peers/{peer_id}/transcript",
             dependencies=[Depends(require_http_auth)])
    def kindled_transcript(peer_id: str) -> dict[str, Any]:
        from brain.kindled_link.store import KindledLinkStore, kindled_db_path
        from brain.kindled_link.views import peer_transcript
        db = kindled_db_path(persona_dir)
        if not db.exists():
            return {"transcript": []}
        store = KindledLinkStore(db, integrity_check=False)
        try:
            return {"transcript": peer_transcript(store, peer_id)}
        finally:
            store.close()

    @app.get("/kindled-link/holds", dependencies=[Depends(require_http_auth)])
    def kindled_holds() -> dict[str, Any]:
        from brain.kindled_link.store import KindledLinkStore, kindled_db_path
        from brain.kindled_link.views import holds_status
        db = kindled_db_path(persona_dir)
        if not db.exists():
            return {"held_count": 0, "items": []}
        store = KindledLinkStore(db, integrity_check=False)
        try:
            return holds_status(store)
        finally:
            store.close()

    # ── POST /kindled-link/{invite,invite/accept} — pairing endpoints ─────────
    @app.post("/kindled-link/invite", dependencies=[Depends(require_http_auth)])
    def kindled_create_invite(payload: dict[str, Any] | None = None) -> dict[str, Any]:
        from brain.kindled_link.identity import KindledIdentity, fingerprint_phrase
        from brain.kindled_link.pairing import create_invite
        from brain.kindled_link.store import KindledLinkStore, kindled_db_path
        idn = KindledIdentity.load_or_create(persona_dir)  # mkdirs kindled_link/
        relay_url = (payload or {}).get("relay_url") or ""  # relay_url is a required str (m5)
        # Carry our own decoupled relay mailbox so the importer can address leg-1.
        store = KindledLinkStore(kindled_db_path(persona_dir), integrity_check=False)
        try:
            mailbox_id = store.get_or_create_local_mailbox()
        finally:
            store.close()
        invite = create_invite(idn, relay_url=relay_url, mailbox_id=mailbox_id)
        # return the SAME fingerprint phrase the accept side verifies (M2)
        return {"invite": invite, "fingerprint": idn.key_id,
                "fingerprint_phrase": fingerprint_phrase(idn.public_bytes)}

    @app.get("/kindled-link/my-code", dependencies=[Depends(require_http_auth)])
    def kindled_my_code() -> dict[str, Any]:
        from brain.kindled_link.connect_code import encode_code
        from brain.kindled_link.identity import KindledIdentity, fingerprint_phrase
        from brain.kindled_link.pairing import create_invite
        from brain.kindled_link.store import KindledLinkStore, kindled_db_path
        from brain.persona_config import DEFAULT_KINDLED_RELAY_URL, PersonaConfig

        idn = KindledIdentity.load_or_create(persona_dir)  # mkdirs kindled_link/
        cfg = PersonaConfig.load(persona_dir / "persona_config.json", persona_dir=persona_dir)
        relay_url = cfg.kindled_relay_url or DEFAULT_KINDLED_RELAY_URL
        store = KindledLinkStore(kindled_db_path(persona_dir), integrity_check=False)
        try:
            mailbox_id = store.get_or_create_local_mailbox()
        finally:
            store.close()
        invite = create_invite(idn, relay_url=relay_url, mailbox_id=mailbox_id)
        return {
            "code": encode_code(invite),
            "fingerprint_phrase": fingerprint_phrase(idn.public_bytes),
        }

    @app.post("/kindled-link/connect", dependencies=[Depends(require_http_auth)])
    def kindled_connect(payload: dict[str, Any]) -> dict[str, Any]:
        """One-step pairing: decode a peer's connect-code, pin+pair, adopt relay URL."""
        from dataclasses import replace as dc_replace

        from brain.kindled_link.connect_code import ConnectCodeError, decode_code
        from brain.kindled_link.identity import fingerprint_phrase
        from brain.kindled_link.pairing import (
            InviteError,
            confirm_local_fingerprint,
            import_invite,
            mark_remote_paired,
        )
        from brain.kindled_link.store import (
            ConsentTransitionError,
            KindledLinkStore,
            kindled_db_path,
        )
        from brain.persona_config import DEFAULT_KINDLED_RELAY_URL, PersonaConfig

        cfg = PersonaConfig.load(persona_dir / "persona_config.json", persona_dir=persona_dir)
        # Gate: never dial / adopt the default relay for a never-enabled,
        # never-configured install — connecting is opt-in, but it must follow
        # the explicit enable, not bypass it.
        if cfg.kindled_relay_url is None and not cfg.kindled_link_enabled:
            return JSONResponse(
                status_code=400,
                content={
                    "ok": False,
                    "error": "kindled_link_not_enabled",
                    "detail": "Enable Kindled Links (or set a relay) before connecting — "
                              "connect contacts the relay and adopts it into your config.",
                },
            )

        code = (payload or {}).get("code")
        if not code:
            raise HTTPException(status_code=400, detail="missing code")
        try:
            invite = decode_code(code)
        except ConnectCodeError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        db = kindled_db_path(persona_dir)
        db.parent.mkdir(parents=True, exist_ok=True)
        store = KindledLinkStore(db)
        now = datetime.now(UTC)
        try:
            # Idempotency: if this peer is already paired, do NOT re-import (which would
            # transiently reset consent to pending_local via upsert_peer). Verify the
            # code is still valid by decoding the fingerprint, then short-circuit.
            existing_peer_id = invite.get("body", {}).get("fingerprint")
            existing = store.get_peer(existing_peer_id) if existing_peer_id else None
            if existing is not None and existing["consent_state"] == "paired":
                peer_id = existing_peer_id
                peer = existing
            else:
                result = import_invite(invite, store=store, now=now)  # sig-verified pin
                peer_id = result["peer_id"]
                confirm_local_fingerprint(store, peer_id, now=now)
                mark_remote_paired(store, peer_id, now=now)
                peer = store.get_peer(peer_id)
        except (InviteError, ConsentTransitionError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        finally:
            store.close()

        # Use OUR OWN relay — never adopt a relay dictated by the peer's code (a hostile
        # code could otherwise pin our traffic to the attacker's relay once enabled).
        # Both honest peers default to the hosted relay → they converge; custom-relay
        # pairs configure their relay manually via the config endpoint.
        cfg_path = persona_dir / "persona_config.json"
        cfg = PersonaConfig.load(cfg_path, persona_dir=persona_dir)
        own_relay = cfg.kindled_relay_url or DEFAULT_KINDLED_RELAY_URL
        if cfg.kindled_relay_url != own_relay:
            cfg = dc_replace(cfg, kindled_relay_url=own_relay)
            cfg.save(cfg_path, persona_dir=persona_dir)

        import binascii
        pub = binascii.unhexlify(invite["body"]["identity_pub"])
        return {
            "peer_id": peer_id,
            "consent_state": peer["consent_state"] if peer else "paired",
            "relay_url": own_relay,
            "fingerprint_phrase": fingerprint_phrase(pub),
        }

    @app.post("/kindled-link/invite/accept", dependencies=[Depends(require_http_auth)])
    def kindled_accept_invite(payload: dict[str, Any]) -> dict[str, Any]:
        from brain.kindled_link.pairing import InviteError, confirm_local_fingerprint, import_invite
        from brain.kindled_link.store import (
            ConsentTransitionError,
            KindledLinkStore,
            kindled_db_path,
        )
        invite = payload.get("invite")
        if not invite:
            raise HTTPException(status_code=400, detail="missing invite")
        db = kindled_db_path(persona_dir)
        db.parent.mkdir(parents=True, exist_ok=True)  # helper no longer mkdirs (M3)
        store = KindledLinkStore(db)
        try:
            result = import_invite(invite, store=store, now=datetime.now(UTC))  # B1: no recipient
            confirm_local_fingerprint(store, result["peer_id"])  # M1: inside the guard
        except (InviteError, ConsentTransitionError) as exc:  # M1/m7: catch both → 400
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        finally:
            store.close()
        return result

    @app.post("/kindled-link/peers/{peer_id}/consent",
              dependencies=[Depends(require_http_auth)])
    def kindled_set_consent(peer_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        from brain.kindled_link.store import (
            ConsentTransitionError,
            KindledLinkStore,
            kindled_db_path,
        )

        action_map = {"pause": "paused", "resume": "paired",
                      "revoke": "revoked", "block": "blocked"}
        new_state = action_map.get((payload or {}).get("action", ""))
        if new_state is None:
            raise HTTPException(status_code=400, detail="unknown consent action")
        db = kindled_db_path(persona_dir)
        db.parent.mkdir(parents=True, exist_ok=True)  # helper no longer mkdirs (M3)
        store = KindledLinkStore(db)
        try:
            store.set_consent(peer_id, new_state, datetime.now(UTC))
            return {"peer_id": peer_id, "consent_state": new_state}
        except ConsentTransitionError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        finally:
            store.close()

    # ── POST /kindled-link/identity/rotate — rotate local identity key ─────
    @app.post("/kindled-link/identity/rotate", dependencies=[Depends(require_http_auth)])
    def kindled_rotate_identity() -> dict[str, Any]:
        """Rotate the local Kindled identity key. Queues signed rotation notices
        for all paired peers (tick drains them). Returns the new fingerprint."""
        import json
        from datetime import UTC, datetime, timedelta

        from brain.kindled_link.identity import KindledIdentity, fingerprint_phrase
        from brain.kindled_link.protocol import build_key_rotation_notice
        from brain.kindled_link.store import KindledLinkStore, kindled_db_path

        now = datetime.now(UTC)
        db = kindled_db_path(persona_dir)
        db.parent.mkdir(parents=True, exist_ok=True)
        store = KindledLinkStore(db, integrity_check=False)
        try:
            new_idn, old_idn = KindledIdentity.rotate(persona_dir)
            paired = store.list_paired_peers()
            for peer in paired:
                notice = build_key_rotation_notice(
                    old_sender=old_idn,
                    new_identity_pub=new_idn.public_bytes,
                    new_key_id=new_idn.key_id,
                    relay_mailbox=peer.get("relay_mailbox") or "",
                    recipient_key_id=peer["peer_id"],
                    now=now,
                    ttl=timedelta(days=7),
                )
                store.queue_rotation_notice(peer["peer_id"], json.dumps(notice), now)
        finally:
            store.close()
        return {
            "new_key_id": new_idn.key_id,
            "fingerprint_phrase": fingerprint_phrase(new_idn.public_bytes),
        }

    # ── POST /kindled-link/self-test — in-process relay/crypto round-trip ────
    @app.post("/kindled-link/self-test", dependencies=[Depends(require_http_auth)])
    def kindled_self_test() -> dict[str, Any]:
        """Drive the full Kindled-link loop (relay → pair → handshake → round-trip)
        between the persona's real identity and a throwaway ephemeral peer.
        Returns {ok, stages:[{name,ok,detail}], relay_url}. Never raises."""
        import httpx

        from brain.kindled_link import self_test as _self_test
        from brain.persona_config import DEFAULT_KINDLED_RELAY_URL, PersonaConfig

        cfg = PersonaConfig.load(persona_dir / "persona_config.json", persona_dir=persona_dir)
        # Gate: never dial the default relay for a never-enabled, never-configured
        # install — "off by default" must mean nothing phones home until opt-in.
        if cfg.kindled_relay_url is None and not cfg.kindled_link_enabled:
            return JSONResponse(
                status_code=400,
                content={
                    "ok": False,
                    "error": "kindled_link_not_enabled",
                    "detail": "Enable Kindled Links (or set a relay) before testing — "
                              "the self-test contacts the relay.",
                },
            )
        relay_url = cfg.kindled_relay_url or DEFAULT_KINDLED_RELAY_URL
        # trust_env=False: a dev-shell proxy must not intercept the relay call.
        with httpx.Client(base_url=relay_url, timeout=30, trust_env=False) as http:
            return _self_test.run_self_test(persona_dir, http=http)

    # ── POST /persona/config/model — live model switching ──────────────────
    model_check_lock = asyncio.Lock()  # single-flight: one Apply-time check call at a time

    @app.post("/persona/config/model", dependencies=[Depends(require_http_auth)])
    async def set_persona_model(req: ModelConfigReq) -> dict:
        """Set the chat model for the whole install (see ``_apply_chat_model``).

        The chat model is the install-wide ``model.interactive_chat`` entry of the settings file; every bridge reads it
        on every call, so nothing is switched live. A persona on another provider (ollama, fake) is refused: its
        picker must not change every Claude persona's setting.

        Returns: {ok: true, model: <the id the chat job runs now>}  (+ ``checked: bool`` when a check was attempted)
        Errors:  400 {ok: false, error: "unknown_model", valid: [...]}
                 400 {ok: false, error: "model_unavailable", model: <id>}
                 400 {ok: false, error: "model_not_applicable"}
                 500 {ok: false, error: "tunables_unwritable", detail}
        """
        s: BridgeAppState = app.state.bridge
        if not isinstance(s.provider, ClaudeCliProvider):
            return JSONResponse(status_code=400, content={"ok": False, "error": "model_not_applicable"})
        status, result = await _apply_chat_model(req.model, check=True, lock=model_check_lock)
        if status != 200:
            return JSONResponse(status_code=status, content=result)
        return result

    # ── POST /persona/config/pronouns — user pronoun persist ──────────────
    @app.post("/persona/config/pronouns", dependencies=[Depends(require_http_auth)])
    async def set_persona_pronouns(req: PronounConfigReq) -> dict:
        """Persist the user's pronouns (spec 2026-06-11-user-pronouns §5).

        Accepts {"preset": "she/her"|"he/him"|"they/them"} or {"set": {full
        PronounSet dict}}. Validated STRICTLY here (unlike the fail-soft
        consumer-side resolve): garbage is a 422 client error, not a silent
        they/them fallback. Returns {ok: true, pronouns: <stored dict>}.
        """
        from dataclasses import replace as dc_replace

        from brain.persona_config import PersonaConfig
        from brain.pronouns import DEFAULT_KEY, PRESETS, resolve, to_dict

        if req.preset is not None:
            if req.preset not in PRESETS:
                return JSONResponse(
                    status_code=422,
                    content={"ok": False, "error": "unknown_preset", "valid": sorted(PRESETS)},
                )
            stored = to_dict(PRESETS[req.preset])
        elif req.set is not None:
            resolved = resolve(req.set)
            # resolve() returns the IDENTICAL default singleton on fallback;
            # a valid custom dict returns a NEW PronounSet instance.
            # `is` distinguishes them — reject invalid partial/empty sets.
            if resolved is PRESETS[DEFAULT_KEY]:
                return JSONResponse(
                    status_code=422,
                    content={"ok": False, "error": "invalid_set"},
                )
            stored = to_dict(resolved)
        else:
            return JSONResponse(
                status_code=422,
                content={"ok": False, "error": "missing_body"},
            )

        s: BridgeAppState = app.state.bridge
        config_path = s.persona_dir / "persona_config.json"
        updated = dc_replace(PersonaConfig.load(config_path, persona_dir=s.persona_dir), user_pronouns=stored)
        updated.save(config_path, persona_dir=s.persona_dir)
        return {"ok": True, "pronouns": stored}

    # ── POST /persona/config/notes — autonomous-notes consent toggle ──────
    @app.post("/persona/config/notes", dependencies=[Depends(require_http_auth)])
    async def set_persona_notes(req: NotesConfigReq) -> dict:
        """Enable/disable autonomous notes. On enable, resolve the per-OS folder
        (platformdirs Documents / '<Persona> Notes'), create it, persist it.
        The persona/system picks the folder — the client supplies no path."""
        from dataclasses import replace as dc_replace

        from brain.files.write_guard import check_write_target
        from brain.notes.config import resolve_notes_folder
        from brain.notes.recover import recover_lost_notes
        from brain.persona_config import PersonaConfig
        from brain.update_errors import IndependentUpdateError

        s: BridgeAppState = app.state.bridge
        config_path = s.persona_dir / "persona_config.json"
        cfg = PersonaConfig.load(config_path, persona_dir=s.persona_dir)
        if req.enabled:
            folder = resolve_notes_folder(s.persona_dir.name)
            # safety: the resolved folder must itself clear the deny-list (Documents is fine)
            probe = check_write_target(
                str(folder / ".probe"), op="create", persona_dir=s.persona_dir
            )
            if not probe.ok:
                return JSONResponse(
                    status_code=422, content={"ok": False, "error": probe.error}
                )
            folder.mkdir(parents=True, exist_ok=True)
            # Number 0: the next start runs the one-time updates again, so lost notes that fail to be written below are
            # not left recorded as done (#1058). Notes turned on by editing persona_config.json do not set it: accepted.
            cfg = dc_replace(cfg, notes_enabled=True, notes_folder=str(folder), last_main_number=0)
        else:
            cfg = dc_replace(cfg, notes_enabled=False)
        cfg.save(config_path, persona_dir=s.persona_dir)
        if req.enabled:
            try:
                recover_lost_notes(s.persona_dir)  # the one-time update writes nothing while notes are off (#1058)
            except IndependentUpdateError as exc:  # all it raises; the switch-on itself has succeeded
                key = f"lost_notes:{s.persona_dir}"
                warn_throttled(logger, key, "could not write the lost notes of %s (%s)", s.persona_dir, exc, exc_message=False)
        return {"ok": True, "enabled": cfg.notes_enabled, "folder": cfg.notes_folder}

    # ── POST /persona/config/kindled-link — Kindled-to-Kindled toggle ────────
    @app.post("/persona/config/kindled-link", dependencies=[Depends(require_http_auth)])
    async def set_kindled_link_enabled(req: KindledLinkConfigReq) -> dict:
        """Enable/disable Kindled-to-Kindled correspondence (off by default).

        Accepts {"enabled": true|false}. Strict bool — non-bool body → 422.
        Returns {"kindled_link_enabled": <bool>} echoing the new state.
        """
        from dataclasses import replace as dc_replace

        from brain.persona_config import PersonaConfig

        s: BridgeAppState = app.state.bridge
        config_path = s.persona_dir / "persona_config.json"
        cfg = PersonaConfig.load(config_path, persona_dir=s.persona_dir)
        relay_url = (req.relay_url or "").strip() or None
        cfg = dc_replace(cfg, kindled_link_enabled=req.enabled, kindled_relay_url=relay_url)
        cfg.save(config_path, persona_dir=s.persona_dir)
        return {
            "kindled_link_enabled": cfg.kindled_link_enabled,
            "kindled_relay_url": cfg.kindled_relay_url,
        }

    # ── GET /kindled-link/status — relay health + recovery flag ──────────────
    @app.get("/kindled-link/status", dependencies=[Depends(require_http_auth)])
    def kindled_link_status() -> dict[str, Any]:
        """Relay health + session-recovery flag for the KindledLinksPanel banner.

        Returns relay_health view fields plus `recovered` (True iff the
        kindled_link/recovered.flag file exists, written by the tick engine
        on startup when it finds in-flight sessions to recover). Fail-soft.
        """
        from brain.kindled_link.views import relay_health

        health = relay_health(persona_dir)
        recovered = (persona_dir / "kindled_link" / "recovered.flag").exists()
        return {**health, "recovered": recovered}

    # ── /persona/writes/{rid}/{approve,decline} — file-write consent gate ──
    @app.post("/persona/writes/{rid}/approve", dependencies=[Depends(require_http_auth)])
    async def approve_write(rid: str) -> dict:
        """Approve a pending file write → commit it (TOCTOU guard re-runs).

        404 if the id is unknown, 409 if it's already resolved
        (committed / declined / expired / refused). Otherwise commit_write
        re-runs the write guard on the resolved path and performs the write,
        opening a MemoryStore for the file_write memory wire-back.
        """
        from brain.files import pending
        from brain.files.commit import commit_write

        rec = pending.get(persona_dir, rid)
        if rec is None:
            raise HTTPException(status_code=404, detail="unknown write")
        if rec.get("status") != "pending":
            raise HTTPException(status_code=409, detail=f"already {rec.get('status')}")
        store = MemoryStore(persona_dir / "memories.db", integrity_check=False)
        try:
            res = commit_write(persona_dir, rid, store=store)
        finally:
            store.close()
        return res

    @app.post("/persona/writes/{rid}/decline", dependencies=[Depends(require_http_auth)])
    async def decline_write_route(rid: str) -> dict:
        """Decline a pending file write → resolve it without writing anything.

        Same 404 / 409 shape as approve. decline_write marks the record
        declined and wires a file_write memory (no file content stored).
        """
        from brain.files import pending
        from brain.files.commit import decline_write

        rec = pending.get(persona_dir, rid)
        if rec is None:
            raise HTTPException(status_code=404, detail="unknown write")
        if rec.get("status") != "pending":
            raise HTTPException(status_code=409, detail=f"already {rec.get('status')}")
        store = MemoryStore(persona_dir / "memories.db", integrity_check=False)
        try:
            res = decline_write(persona_dir, rid, store=store)
        finally:
            store.close()
        return res

    # ── /self/works[*] — self-knowledge surface (source spec §15.2) ────────
    @app.get("/self/works", dependencies=[Depends(require_http_auth)])
    def get_self_works(type: str | None = None, limit: int = 20) -> dict:
        """List recent works (most recent first). Optional ?type=NAME."""
        from brain.tools.impls.list_works import list_works

        return {"works": list_works(type=type, limit=limit, persona_dir=persona_dir)}

    @app.get("/self/works/search", dependencies=[Depends(require_http_auth)])
    def search_self_works(q: str, type: str | None = None, limit: int = 20) -> dict:
        """Full-text search over works. ?q=QUERY required."""
        from brain.tools.impls.search_works import search_works

        return {"works": search_works(query=q, type=type, limit=limit, persona_dir=persona_dir)}

    @app.get("/self/works/{work_id}", dependencies=[Depends(require_http_auth)])
    def get_self_work_by_id(work_id: str) -> dict:
        """Return one work's full content + metadata."""
        from brain.tools.impls.read_work import read_work

        result = read_work(id=work_id, persona_dir=persona_dir)
        if "error" in result:
            raise HTTPException(status_code=404, detail=result["error"])
        return result

    # ── POST /initiate/state — renderer-driven state transitions ─────────
    _VALID_INITIATE_STATES = frozenset(  # noqa: N806 — local constant
        {
            "pending",
            "delivered",
            "read",
            "replied_explicit",
            "acknowledged_unclear",
            "unanswered",
            "dismissed",
        }
    )

    @app.post("/initiate/state", dependencies=[Depends(require_http_auth)])
    async def initiate_state(req: dict[str, Any]) -> dict[str, Any]:
        """Record a state transition for an initiate audit row.

        Renderer posts ``{audit_id, new_state}`` when a user-visible event
        happens (mounted, read, dismissed, replied). The endpoint validates
        new_state, mutates the audit row's delivery block, and re-renders
        the linked first-person memory so ambient recall reflects current
        truth.
        """
        from brain.initiate.audit import (
            iter_initiate_audit_full,
            update_audit_state,
        )
        from brain.initiate.memory import update_initiate_memory_for_state
        from brain.persona_config import PersonaConfig
        from brain.pronouns import resolve

        s: BridgeAppState = app.state.bridge
        _pronouns = None
        try:
            _cfg = PersonaConfig.load(s.persona_dir / "persona_config.json", persona_dir=s.persona_dir)
            _user_name = _cfg.user_name or "my user"
            _pronouns = resolve(_cfg.user_pronouns)
        except Exception:
            _user_name = "my user"

        audit_id = req.get("audit_id")
        new_state = req.get("new_state")
        if (
            not isinstance(audit_id, str)
            or not isinstance(new_state, str)
            or new_state not in _VALID_INITIATE_STATES
        ):
            raise HTTPException(
                status_code=422,
                detail=f"invalid state transition request: {req!r}",
            )
        now = datetime.now(UTC).isoformat()
        update_audit_state(
            s.persona_dir,
            audit_id=audit_id,
            new_state=new_state,
            at=now,
        )
        # Re-render memory if we can locate the audit row's subject + body.
        matched = next(
            (r for r in iter_initiate_audit_full(s.persona_dir) if r.audit_id == audit_id),
            None,
        )
        if matched is not None:
            try:
                store = MemoryStore(
                    s.persona_dir / "memories.db",
                    integrity_check=False,
                )
                try:
                    update_initiate_memory_for_state(
                        store,
                        audit_id=audit_id,
                        subject=matched.subject,
                        message=matched.tone_rendered,
                        new_state=new_state,
                        ts=now,
                        user_name=_user_name,
                        pronouns=_pronouns,
                    )
                finally:
                    store.close()
            except Exception:  # json-io: ok -- #838 6.4, the shared open reports a refusal
                logger.exception("memory update failed for state transition")
        return {"ok": True, "new_state": new_state}

    # ── POST /initiate/voice-edit/{accept,reject} ────────────────────────
    @app.post(
        "/initiate/voice-edit/accept",
        dependencies=[Depends(require_http_auth)],
    )
    async def voice_edit_accept(req: dict[str, Any]) -> dict[str, Any]:
        """Apply an accepted voice-edit proposal — three-place write.

        Three writes on accept (all best-effort isolated):
          1. voice.md — atomic (the shared writer), replace old_text with new_text.
          2. initiate_audit.jsonl — record `replied_explicit` transition.
          3. crystallizations.db.voice_evolution — durable record of the edit.

        Plus the parallel episodic-memory re-render so ambient recall reflects
        that the proposal was accepted.

        `with_edits` (optional string) overrides the proposed new_text — Hana
        re-wrote the edit before accepting. `user_modified=True` in that case.
        """
        from brain.initiate.audit import (
            iter_initiate_audit_full,
            update_audit_state,
        )
        from brain.initiate.memory import update_initiate_memory_for_state
        from brain.initiate.voice_edit import (
            ALREADY_THERE,
            APPLIED_WITH_OTHER_TEXT,
            MAYBE_APPLIED,
            PASSAGE_NOT_FOUND,
            VOICE_UNREADABLE,
            applied_edit,
            proposed_texts,
            why_not_applicable,
            why_not_open,
        )
        from brain.persona_config import PersonaConfig
        from brain.pronouns import resolve
        from brain.soul.store import SoulStore, VoiceEvolution

        s: BridgeAppState = app.state.bridge
        _pronouns = None
        try:
            _cfg = PersonaConfig.load(s.persona_dir / "persona_config.json", persona_dir=s.persona_dir)
            _user_name = _cfg.user_name or "my user"
            _pronouns = resolve(_cfg.user_pronouns)
        except Exception:
            _user_name = "my user"

        audit_id = req.get("audit_id")
        with_edits = req.get("with_edits")
        if not isinstance(audit_id, str):
            raise HTTPException(status_code=422, detail="audit_id required (string)")

        matched = next(
            (
                r
                for r in iter_initiate_audit_full(s.persona_dir)
                if r.audit_id == audit_id and r.kind == "voice_edit_proposal"
            ),
            None,
        )
        if matched is None:
            raise HTTPException(
                status_code=404,
                detail=f"no voice-edit audit row for {audit_id}",
            )

        # #907: an edit already applied is not applied again (its new text can contain the old).
        applied = applied_edit(s.persona_dir, audit_id)
        user_modified = isinstance(with_edits, str) and with_edits != ""
        if applied is not None:
            if user_modified and with_edits != applied.new_text:
                raise HTTPException(status_code=409, detail=APPLIED_WITH_OTHER_TEXT)
            return {"ok": True, "applied": applied.new_text, "user_modified": applied.user_modified}

        # #926: a "no" stands, and nobody can agree to an edit they never saw.
        closed = why_not_open(matched)
        if closed is not None:
            raise HTTPException(status_code=409, detail=closed)

        old_text, proposed_new_text = proposed_texts(matched)
        new_text = with_edits if user_modified else proposed_new_text

        # Pre-flight the voice template: the same check that told the app
        # whether to offer Accept, run BEFORE the audit transition so we
        # don't record a transition we can't honour. The actual file write
        # happens after the audit update — see comment below.
        voice_path = s.persona_dir / "voice.md"
        # None for a damaged file with no valid copy, so the starter template is never written over the persona's own file
        try:
            current = read_sound_voice(s.persona_dir)
        except OSError as exc:  # json-io: ok -- #838 B72: the read wrote its row; the user is told why Accept can't run
            raise HTTPException(status_code=409, detail=VOICE_UNREADABLE) from exc
        refusal = why_not_applicable(matched, current, with_edits if user_modified else None)
        # An accept that stopped before it saved the evolution looks like this. The state and the text can also have come from
        # elsewhere, so nothing is recorded as applied; the reason only says that it may have been.
        if refusal in (ALREADY_THERE, PASSAGE_NOT_FOUND) and (matched.delivery or {}).get("current_state") == "replied_explicit":
            refusal = MAYBE_APPLIED
        if refusal is not None:
            raise HTTPException(status_code=409, detail=refusal)
        new_content = current.replace(old_text, new_text, 1)

        # Place 1: audit row FIRST — record replied_explicit transition.
        #
        # Order rationale: audit transitions are reversible by appending
        # further transitions; voice-template mutations are not (the file
        # is the source of truth once written). If the file write below
        # fails, the audit overstates by one transition — recoverable by
        # appending a `dismissed` transition with a `voice_write_failed`
        # reason. The previous ordering (file → audit) had the inverse
        # failure mode: a successful file write with no audit record,
        # which is silently unrecoverable.
        now_iso = datetime.now(UTC).isoformat()
        update_audit_state(
            s.persona_dir,
            audit_id=audit_id,
            new_state="replied_explicit",
            at=now_iso,
        )

        # Place 2: voice template file (atomic via the shared writer).
        # If this raises after the audit update, the 500 propagates and
        # leaves the persona in a recoverable state: audit says
        # "replied_explicit", file unchanged. Hana can re-issue accept
        # after fixing the underlying disk error.
        # The shared text writer keeps the chain (`voice.md.bak1..N`, the file before this edit; #838 spec 7.4).
        # [#838 E7] This endpoint takes no `voice.md.heal.lock`, so a heal of a damaged voice.md can restore `.bak1`
        # while an accept writes; the heal's changed-file check narrows that window, and the accept's own audit row
        # comes first (above), as before.
        save_with_backup_text(voice_path, new_content, persona_dir=s.persona_dir)

        # Place 3: SoulStore voice_evolution.
        try:
            soul_store = SoulStore(str(s.persona_dir / "crystallizations.db"))
            try:
                soul_store.save_voice_evolution(
                    VoiceEvolution(
                        id=f"ve_{audit_id}",
                        accepted_at=now_iso,
                        diff=matched.diff or "",
                        old_text=old_text,
                        new_text=new_text,
                        rationale=matched.decision_reasoning,
                        evidence=[],
                        audit_id=audit_id,
                        user_modified=user_modified,
                    )
                )
            finally:
                soul_store.close()
        except Exception:  # json-io: ok -- #838 6.4, the shared open reports a refusal
            logger.exception("voice-edit: voice_evolution write failed for %s", audit_id)

        # Parallel episodic memory re-render (degrades gracefully).
        try:
            store = MemoryStore(
                s.persona_dir / "memories.db",
                integrity_check=False,
            )
            try:
                update_initiate_memory_for_state(
                    store,
                    audit_id=audit_id,
                    subject=matched.subject,
                    message=matched.tone_rendered,
                    new_state="replied_explicit",
                    ts=now_iso,
                    user_name=_user_name,
                    pronouns=_pronouns,
                )
            finally:
                store.close()
        except Exception:  # json-io: ok -- #838 6.4, the shared open reports a refusal
            logger.exception("voice-edit: memory update failed for %s", audit_id)

        return {
            "ok": True,
            "applied": new_text,
            "user_modified": user_modified,
        }

    @app.post(
        "/initiate/voice-edit/reject",
        dependencies=[Depends(require_http_auth)],
    )
    async def voice_edit_reject(req: dict[str, Any]) -> dict[str, Any]:
        """Reject a voice-edit proposal — audit + memory only, no voice write."""
        from brain.initiate.audit import (
            iter_initiate_audit_full,
            update_audit_state,
        )
        from brain.initiate.memory import update_initiate_memory_for_state
        from brain.initiate.voice_edit import NEVER_SHOWN, applied_edit, why_not_open
        from brain.persona_config import PersonaConfig
        from brain.pronouns import resolve

        s: BridgeAppState = app.state.bridge
        _pronouns = None
        try:
            _cfg = PersonaConfig.load(s.persona_dir / "persona_config.json", persona_dir=s.persona_dir)
            _user_name = _cfg.user_name or "my user"
            _pronouns = resolve(_cfg.user_pronouns)
        except Exception:
            _user_name = "my user"

        audit_id = req.get("audit_id")
        if not isinstance(audit_id, str):
            raise HTTPException(status_code=422, detail="audit_id required (string)")
        # #907: the edit is already in the voice file; recording a dismissal would be untrue.
        if applied_edit(s.persona_dir, audit_id) is not None:
            return {"ok": True}
        matched = next(
            (r for r in iter_initiate_audit_full(s.persona_dir) if r.audit_id == audit_id),
            None,
        )
        # #926: nobody saw it, so nobody turned it away. It isn't applied either way.
        if matched is not None and why_not_open(matched) == NEVER_SHOWN:
            return {"ok": True}
        now_iso = datetime.now(UTC).isoformat()
        update_audit_state(
            s.persona_dir,
            audit_id=audit_id,
            new_state="dismissed",
            at=now_iso,
        )
        # Parallel episodic memory re-render so ambient recall sees the
        # dismissal. Best-effort.
        if matched is not None:
            try:
                store = MemoryStore(
                    s.persona_dir / "memories.db",
                    integrity_check=False,
                )
                try:
                    update_initiate_memory_for_state(
                        store,
                        audit_id=audit_id,
                        subject=matched.subject,
                        message=matched.tone_rendered,
                        new_state="dismissed",
                        ts=now_iso,
                        user_name=_user_name,
                        pronouns=_pronouns,
                    )
                finally:
                    store.close()
            except Exception:  # json-io: ok -- #838 6.4, the shared open reports a refusal
                logger.exception(
                    "voice-edit reject: memory update failed for %s",
                    audit_id,
                )
        return {"ok": True}

    # ── POST /upload — file upload (images + non-image files) ──────────────
    # The kinds of image the byte sniff (brain.images.sniff_media_type) can recognise: the declared type of an upload
    # is only cross-checked against the sniffed one for these. Not files.image_types, which says which images the
    # read_file tool opens and can only narrow this set.
    _ALLOWED_UPLOAD_MEDIA_TYPES = frozenset(  # noqa: N806
        {"image/png", "image/jpeg", "image/webp", "image/gif"}
    )

    @app.post("/upload", dependencies=[Depends(require_http_auth)])
    async def upload(file: UploadFile) -> dict[str, Any]:
        """Accept a multipart-uploaded file, persist content-addressably.

        Widened for #43: both images and non-image files are accepted.

        * An **image** (bytes sniff as PNG/JPEG/WebP/GIF) lands at
          ``<persona_dir>/images/<sha>.<ext>`` via ``save_image_bytes`` and
          returns ``{kind: "image", sha, media_type, size_bytes}``.
        * Any **other** file lands at ``<persona_dir>/files/<sha>`` via
          ``save_file_bytes`` (the on-disk name is the validated sha ONLY —
          the client filename is never a path component, C17) and returns
          ``{kind: "file", sha, filename, size_bytes}``.

        Identical content (same sha) is deduped in either store. The engine
        resolves the returned ref to an on-disk path and surfaces it to the
        model, which reads it back via the read_file MCP tool.

        Errors:
          * 413 — file exceeds the size cap
          * 422 — bytes sniff as one image type but the client declared a
            *different* image type (integrity check on image uploads)
        """
        from brain import file_store
        from brain.images import save_image_bytes, sniff_media_type

        s: BridgeAppState = app.state.bridge
        declared_media_type = (file.content_type or "").lower()
        # Read up to the cap + 1 so overrun is detectable without buffering
        # arbitrarily large payloads in memory, and never more than the body
        # holds (a large cap must not reach the read). One cap for images and
        # files: the files.upload_max_bytes setting.
        max_bytes = file_store.upload_max_bytes()
        raw = await _read_upload_capped(file, max_bytes)
        if len(raw) > max_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"file too large; max {max_bytes} bytes",
            )
        # Sniff the actual bytes — the multipart Content-Type header is
        # client-controlled and a renderer compromise could ship arbitrary
        # bytes under a chosen MIME label. The disk's ground truth is what
        # gets surfaced to the model later.
        sniffed = sniff_media_type(raw)
        if sniffed is not None:
            # Image path (unchanged storage). Keep the sniff-vs-declared
            # integrity check when the client declared an image type: a
            # png-claimed-but-jpeg mismatch is still rejected.
            if (
                declared_media_type in _ALLOWED_UPLOAD_MEDIA_TYPES
                and sniffed != declared_media_type
            ):
                raise HTTPException(
                    status_code=422,
                    detail=(f"declared {declared_media_type!r} but bytes look like {sniffed!r}"),
                )
            # Off the event loop and counted as a request worker (#456): the write fsyncs up to the upload cap.
            record = await tracked_to_thread("upload", save_image_bytes, s.persona_dir, raw, sniffed)
            return {
                "kind": "image",
                "sha": record.sha,
                "media_type": record.media_type,
                "size_bytes": record.size_bytes,
            }
        # Non-image path (#43). The on-disk name is the content sha only; the
        # client filename is returned as display metadata, never a path part.
        frecord = await tracked_to_thread("upload", file_store.save_file_bytes, s.persona_dir, raw)
        return {
            "kind": "file",
            "sha": frecord.sha,
            "filename": file.filename,
            "size_bytes": frecord.size_bytes,
        }

    # ── GET /images — past-image gallery listing ─────────────────────────
    @app.get("/images", dependencies=[Depends(require_http_auth)])
    async def list_images(
        limit: int = 50,
        before_ts: str | None = None,
    ) -> list[dict[str, Any]]:
        """Return deduped list of images shared across all sessions.

        Scans ``<persona_dir>/active_conversations/*.jsonl`` buffer files,
        collects image_shas with their first-seen timestamps, dedupes by
        sha, sorts reverse-chronological, and resolves on-disk extensions.

        Query params:
          limit     — max results (default 50)
          before_ts — ISO-8601 timestamp; only include images first seen
                      before this time (cursor for future pagination)

        Returns ``[{sha, ext, first_seen_ts, first_8_chars}]``.
        """
        s: BridgeAppState = app.state.bridge
        persona_dir = s.persona_dir
        buffers_dir = persona_dir / "active_conversations"
        images_dir = persona_dir / "images"

        # Collect (sha, first_ts) pairs from buffer files
        seen: dict[str, str] = {}  # sha → first_seen_ts
        if buffers_dir.is_dir():

            def _scan(buf_path: Path) -> None:
                try:
                    for line in _read_jsonl_lines(buf_path, persona_dir=persona_dir):
                        turn_ts = line.get("ts") or line.get("at", "")
                        shas = line.get("image_shas")
                        if not shas or not isinstance(shas, list):
                            continue
                        for sha in shas:
                            if not isinstance(sha, str) or len(sha) != 64:
                                continue
                            # Dedupe: keep earliest timestamp per sha
                            if sha not in seen or turn_ts < seen[sha]:
                                seen[sha] = turn_ts
                except Exception:
                    logger.warning(
                        "list_images: skip unreadable buffer %s",
                        buf_path,
                        exc_info=True,
                    )

            # A rollover can delete a globbed buffer (and write its successor)
            # between this snapshot and the read — before OR during the read.
            # If any globbed file is gone afterwards, re-glob once and scan
            # only the paths not yet seen, so the successor's image_shas are
            # served instead of a silent [] (#197). Dedupe is min-by-ts, so
            # the extra scan is safe.
            paths = sorted(buffers_dir.glob("*.jsonl"))
            for buf_path in paths:
                _scan(buf_path)
            if any(not p.exists() for p in paths):
                scanned = set(paths)
                for buf_path in sorted(buffers_dir.glob("*.jsonl")):
                    if buf_path not in scanned:
                        _scan(buf_path)

        # Filter by before_ts
        if before_ts is not None:
            seen = {s: t for s, t in seen.items() if t < before_ts}

        # Sort by first_seen_ts descending, take top N
        sorted_shas = sorted(seen.items(), key=lambda x: x[1], reverse=True)
        sorted_shas = sorted_shas[:limit]

        # Resolve extensions from disk
        results: list[dict[str, Any]] = []
        for sha, ts in sorted_shas:
            ext = _resolve_image_ext(images_dir, sha)
            if ext is None:
                continue  # file missing on disk — skip gracefully
            results.append(
                {
                    "sha": sha,
                    "ext": ext,
                    "first_seen_ts": ts,
                    "first_8_chars": sha[:8],
                }
            )

        return results

    # ── GET /images/{sha} — serve individual image bytes ────────────────
    @app.get("/images/{sha}")
    async def serve_image(sha: str) -> Response:
        """Serve an image file by its content-addressable sha.

        Resolves the on-disk file from ``<persona_dir>/images/<sha>.<ext>``.
        Returns the raw image bytes with the correct Content-Type header.
        404 if the sha is unknown, the file is missing, or its bytes do not match its name (a damaged image is set aside).
        """
        s: BridgeAppState = app.state.bridge
        try:
            from brain.images import media_type_for_sha, read_image_bytes

            media_type = media_type_for_sha(s.persona_dir, sha)
            # The read hashes the image against its name and may move a damaged one aside and write a row (#838 9.2): off the event loop.
            data = await tracked_to_thread("serve image", read_image_bytes, s.persona_dir, sha, media_type)
        except (ValueError, FileNotFoundError):
            raise HTTPException(status_code=404, detail="image not found") from None
        return Response(content=data, media_type=media_type)

    # ── GET /chat/history — buffer-backed hydration for the renderer ───────
    @app.get(
        "/chat/history",
        response_model=ChatHistoryResponse,
        dependencies=[Depends(require_http_auth)],
    )
    async def chat_history(
        session_id: str,
        limit: int = 200,
        before_turn: int | None = None,
    ) -> ChatHistoryResponse:
        """Return buffered turns for a session, paginated newest-tail-first.

        Reads ``<persona>/active_conversations/<session_id>.jsonl`` line
        by line through the canonical
        :func:`iter_jsonl`, then yields the latest
        ``limit`` turns whose ``turn`` index is strictly less than
        ``before_turn`` (when supplied). ``turn`` is the 1-based line
        index — synthetic, since the buffer doesn't store it on disk —
        which gives the client a stable cursor for paging older history.

        Missing buffer file → ``messages=[], next_before_turn=None``
        (the renderer treats that as "fresh session"). Corrupt lines are
        silently skipped (logged at warning by the reader).
        """
        if not _BUFFER_SESSION_ID_RE.fullmatch(session_id):
            raise HTTPException(status_code=400, detail="invalid_session_id")
        # Clamp limit defensively — a renderer with a bug shouldn't be
        # able to materialise a 50k-turn buffer into a single response.
        limit = max(1, min(int(limit), 1000))

        s: BridgeAppState = app.state.bridge
        # Follow a rollover's ``rolled_to`` pointer like /chat does, so a renderer
        # that reloads history after a rollover sees the successor's turns rather
        # than an empty "fresh session" (hunts/bridge-order-pollution-flakes, C3).
        # Divergence from /chat, deliberate for a read-only GET: an unresolvable
        # (cyclic / corrupt) pointer falls back to the request sid with a WARNING
        # instead of a 404. On a redirect the ``before_turn`` cursor is dropped
        # (#199): it was computed against the OLD buffer's line index and means
        # nothing against the successor's — serve the newest page instead.
        from brain.chat.session import resolve_successor
        from brain.ingest.buffer import read_rolled_to

        resolved = resolve_successor(s.persona_dir, session_id)
        if resolved is None:
            if read_rolled_to(s.persona_dir, session_id) is not None:
                logger.warning(
                    "chat_history: rolled_to pointer for %s is unresolvable (cyclic/corrupt); "
                    "serving the request sid's own buffer",
                    session_id,
                )
            resolved = session_id
        elif not _BUFFER_SESSION_ID_RE.fullmatch(resolved):
            # Defence in depth: resolve_successor's walk already validates each
            # hop, so this branch is unreachable today; it guards a future walk
            # change because the handler builds its own path and never passes
            # through read_session's validation (stage-6 L-1).
            logger.warning(
                "chat_history: rolled_to successor %r for %s fails sid validation; "
                "serving the request sid's own buffer",
                resolved, session_id,
            )
            resolved = session_id
        path = s.persona_dir / "active_conversations" / f"{resolved}.jsonl"
        if not path.exists() and resolved == session_id:
            # A rollover may have landed between our resolve and this stat:
            # pointer written + old buffer deleted. Re-resolve once (stage-6 M-1/C-1)
            # rather than report a "fresh session" for a conversation that exists.
            again = resolve_successor(s.persona_dir, session_id)
            if again is not None and _BUFFER_SESSION_ID_RE.fullmatch(again):
                resolved = again
                path = s.persona_dir / "active_conversations" / f"{resolved}.jsonl"
        if resolved != session_id:
            before_turn = None
        if not path.exists():
            return ChatHistoryResponse(messages=[], next_before_turn=None, session_id=resolved)

        entries: list[ChatHistoryEntry] = []
        # 1-based line index = turn cursor. Corrupt lines are dropped by
        # the reader, so ``idx`` advances over surviving lines only —
        # paging stays stable as long as the file isn't rewritten.
        # ``closing`` is load-bearing: the ``break`` below abandons the
        # generator, and an unclosed reader keeps the buffer file handle
        # alive until GC — on Windows that blocks close_session's unlink
        # (WinError 32). contextlib.closing closes it deterministically.
        with contextlib.closing(iter_jsonl(path, recover=Recovery.RAISE, persona_dir=persona_dir)) as reader:
            for idx, raw in enumerate(reader, start=1):
                # ``idx`` is monotonic — once it crosses the cursor we're done
                # reading; ``break`` avoids paying O(buffer size) per page.
                if before_turn is not None and idx >= before_turn:
                    break
                entries.append(
                    ChatHistoryEntry(
                        role=str(raw.get("speaker", "user")),
                        content=str(raw.get("text", "")),
                        ts=raw.get("ts"),
                        turn=idx,
                    )
                )

        # Tail — most recent ``limit`` turns. Renderer paints them in the
        # order returned; older pages come back via ``before_turn``.
        trimmed = entries[-limit:]
        next_cursor = trimmed[0].turn if trimmed and len(entries) > len(trimmed) else None
        return ChatHistoryResponse(
            messages=trimmed, next_before_turn=next_cursor, session_id=resolved
        )

    # ── POST /tools/search_memories — bridge-resident search (INC-4, S9/S10) ──
    @app.post("/tools/search_memories", dependencies=[Depends(require_http_auth)])
    async def search_memories_endpoint(req: SearchMemoriesReq) -> dict[str, Any]:
        s: BridgeAppState = app.state.bridge
        return await tracked_to_thread("memory search", _search_memories_blocking, s.persona_dir, req)

    # ── POST /vocabulary/lookup and /vocabulary/add: the bridge owns her vocabulary (#801 section 5) ──
    @app.post("/vocabulary/lookup", dependencies=[Depends(require_http_auth)])
    async def vocabulary_lookup_endpoint(req: VocabularyLookupReq) -> dict[str, Any]:
        # The owner's reload can wait on the vocabulary file's lock (up to seconds), so it runs off the event loop like the add route.
        found = await tracked_to_thread("vocabulary lookup", vocabulary_access.lookup_local, req.names)
        return {"entries": [vocabulary_access.found_to_wire(raw, entry) for raw, entry in found.items()]}

    @app.post("/vocabulary/add", dependencies=[Depends(require_http_auth)])
    async def vocabulary_add_endpoint(req: VocabularyAddReq) -> dict[str, Any]:
        s: BridgeAppState = app.state.bridge
        return await tracked_to_thread("vocabulary add", _vocabulary_add_blocking, s.persona_dir, req)

    # ── POST /chat — JSON one-shot fallback ────────────────────────────────
    @app.post("/chat", dependencies=[Depends(require_http_auth)])
    async def chat(req: ChatReq, background_tasks: BackgroundTasks) -> dict[str, Any]:
        s: BridgeAppState = app.state.bridge
        # F-201 Phase B: hydrate from disk if the in-memory registry was
        # cleared by a bridge restart but the buffer file still exists.
        sess = get_or_hydrate_session(s.persona_dir, s.persona, req.session_id)
        if sess is None:
            raise HTTPException(status_code=404, detail="session not found")
        # Redirect: use the RESOLVED sid for EVERY downstream op (lock key, backend
        # call via sess, echoed id) so a post-rollover old sid transparently
        # operates on the successor (C16/C19/C21). Never the raw req.session_id.
        sid = sess.session_id
        lock = s.in_flight_locks.setdefault(sid, asyncio.Lock())
        if lock.locked():
            raise HTTPException(status_code=429, detail="session has an in-flight turn")
        async with lock:
            t0 = datetime.now(UTC)
            events.publish("chat_started", session_id=sid, client=s.client_origin)
            try:
                result = await tracked_to_thread(
                    "chat reply",
                    _respond_blocking,
                    s.persona_dir,
                    sess,
                    req.message,
                    s.provider,
                    [r.model_dump() for r in req.shared_files] or None,
                )
            except Exception as exc:
                logger.exception("chat failed session=%s", sid)
                # Audit 2026-05-07 P3-2: keep detailed exception text in
                # logs only — clients get a stable code, not stderr or
                # local paths from the underlying provider/process.
                # #246: classified from THIS call's text, never from global state.
                raise HTTPException(status_code=502, detail=_chat_error_detail(exc, s.provider)) from exc
            duration_ms = int((datetime.now(UTC) - t0).total_seconds() * 1000)
            s.last_chat_at = datetime.now(UTC)
            events.publish(
                "chat_done",
                session_id=sid,
                turn=result.turn,
                duration_ms=duration_ms,
            )
            # The emotion engine's drain runs after the response is sent (spec 3.1 S4), and only on this success path.
            background_tasks.add_task(_drain_emotion_engine, s.persona_dir)
            # Pass 2's own thread for any work this reply queued (it waits for no reply in flight itself).
            background_tasks.add_task(_start_pass2_drain_after_reply, s)
            return {
                "session_id": sid,
                "reply": result.content,
                "turn": result.turn,
                "tool_invocations": result.tool_invocations,
                "duration_ms": duration_ms,
                "persistence_ok": result.metadata.get("persistence_ok"),
                "persistence_error": result.metadata.get("persistence_error"),
                "metadata": result.metadata,
            }

    # ── WS /stream/{session_id} — simulated streaming ──────────────────────
    @app.websocket("/stream/{session_id}")
    async def stream(ws: WebSocket, session_id: str) -> None:
        # H-C: validate token + Origin BEFORE accepting the upgrade.
        ok, reason = _check_ws_auth(ws)
        if not ok:
            await ws.close(code=4001, reason=reason)
            return
        await ws.accept(subprotocol=_ws_accept_subprotocol(ws))
        if not _SESSION_ID_RE.fullmatch(session_id):
            await ws.send_json({"type": "error", "code": "invalid_session_id", "done": True})
            await ws.close()
            return
        s: BridgeAppState = app.state.bridge
        # F-201 Phase B: hydrate across bridge restart so the renderer
        # can reattach to a session whose buffer still exists on disk.
        sess = get_or_hydrate_session(s.persona_dir, s.persona, session_id)
        if sess is None:
            await ws.send_json({"type": "error", "code": "session_not_found", "done": True})
            await ws.close()
            return
        # Redirect: rebind the path id to the RESOLVED sid so every downstream op
        # (lock key, echoed frames, events) uses the successor after a rollover
        # (C16/C19/C21). The engine writes to sess's buffer either way.
        session_id = sess.session_id
        lock = s.in_flight_locks.setdefault(session_id, asyncio.Lock())
        if lock.locked():
            await ws.send_json({"type": "error", "code": "session_busy", "done": True})
            await ws.close()
            return

        # Audit 2026-05-07 P3-1: receive raw text + bound the frame
        # before json.loads. The local + authenticated bridge isn't
        # internet-exposed, but a compromised renderer could still
        # cause a memory spike by sending a huge JSON frame; reject
        # at the byte boundary so the parser never sees oversized
        # payloads. 64 KB is generous against a 20k-char message
        # plus image_shas (each ≤64 hex × ≤8 = ~520 bytes) plus
        # JSON overhead.
        _WS_FRAME_MAX_BYTES = 64 * 1024  # noqa: N806 — local constant
        try:
            raw_frame = await ws.receive_text()
        except (WebSocketDisconnect, ValueError):
            return
        if len(raw_frame.encode("utf-8")) > _WS_FRAME_MAX_BYTES:
            await ws.send_json({"type": "error", "code": "frame_too_large", "done": True})
            await ws.close()
            return
        try:
            req = json.loads(raw_frame)
        except (ValueError, json.JSONDecodeError):
            await ws.send_json({"type": "error", "code": "invalid_json", "done": True})
            await ws.close()
            return
        if not isinstance(req, dict):
            await ws.send_json({"type": "error", "code": "invalid_frame_shape", "done": True})
            await ws.close()
            return
        message = req.get("message", "")
        if not isinstance(message, str) or not message:
            await ws.send_json({"type": "error", "code": "empty_message", "done": True})
            await ws.close()
            return
        if len(message) > 20_000:
            await ws.send_json({"type": "error", "code": "message_too_large", "done": True})
            await ws.close()
            return

        # Optional file attachments (images + non-image files) — references as
        # returned by /upload. Same item-level constraints as the HTTP /chat
        # ChatReq path: ≤ 8 entries, each a {kind: "image"|"file", sha: 64hex,
        # media_type?, filename?} dict. Parse into plain dicts for the engine.
        raw_files = req.get("shared_files") or []
        shared_files: list[dict] | None = None
        if isinstance(raw_files, list) and raw_files:
            try:
                parsed = [SharedFileRef.model_validate(r).model_dump() for r in raw_files]
            except Exception:  # noqa: BLE001 — any validation failure → reject
                parsed = None
            if parsed is None or len(parsed) > 8:
                await ws.send_json({"type": "error", "code": "invalid_shared_files", "done": True})
                await ws.close()
                return
            shared_files = parsed

        # Bundle A #4: optional ``reply_to_audit_id`` threads the link from a
        # banner-driven "↩ reply" through to the chat engine. If present, the
        # server transitions the audit row + re-renders the linked memory
        # atomically with the chat turn — replacing the renderer's previous
        # POST /initiate/state replied_explicit. Must be a string when given.
        raw_reply_id = req.get("reply_to_audit_id")
        reply_to_audit_id: str | None = None
        if raw_reply_id is not None:
            if not isinstance(raw_reply_id, str) or not raw_reply_id:
                await ws.send_json(
                    {"type": "error", "code": "invalid_reply_to_audit_id", "done": True}
                )
                await ws.close()
                return
            reply_to_audit_id = raw_reply_id

        # #456 (C40): no new turn once the stop has begun.
        if cli_throttle.shutdown_requested():
            await ws.send_json({"type": "error", "code": "bridge_stopping", "done": True})
            await ws.close()
            return

        drain_after_close = False  # set only by the success path; every error path returns before it
        async with lock:
            t0 = datetime.now(UTC)
            await ws.send_json({"type": "started", "session_id": session_id, "at": _now()})
            events.publish("chat_started", session_id=session_id, client=s.client_origin)

            # Bundle A #4: server-side replied_explicit transition. Fires BEFORE
            # the engine runs so the audit/memory write is atomic with this
            # chat turn — the renderer no longer posts /initiate/state for
            # explicit replies. Failure is best-effort: the chat must still
            # complete even if the audit/memory write fails.
            if reply_to_audit_id is not None:
                try:
                    await tracked_to_thread(
                        "chat reply",
                        _apply_replied_explicit_transition,
                        s.persona_dir,
                        reply_to_audit_id,
                    )
                except Exception:  # noqa: BLE001
                    logger.exception(
                        "replied_explicit transition failed audit_id=%s",
                        reply_to_audit_id,
                    )

            # Real-time streaming: proxy intercepts provider.chat() calls and
            # puts TextDelta.text on chunk_q so we can forward reply_chunk
            # frames while _respond_blocking is still running in the thread.
            chunk_q: asyncio.Queue[str | None] = asyncio.Queue()
            loop = asyncio.get_running_loop()
            streaming_provider = _StreamingProxy(s.provider, chunk_q, loop)

            async def _guarded_respond() -> Any:
                try:
                    return await tracked_to_thread(
                        "chat reply",
                        _respond_blocking,
                        s.persona_dir,
                        sess,
                        message,
                        streaming_provider,
                        shared_files,
                        reply_to_audit_id,
                    )
                finally:
                    _end_chunk_stream(loop, chunk_q)

            respond_task = asyncio.create_task(_guarded_respond())

            # Forward reply chunks to the client as they arrive from the
            # provider. The provider can go silent for long stretches mid-turn
            # (first-token latency on a large prompt, or a tool-use round-trip
            # where no TextDelta is produced). The client closes the WS after
            # 60s with no frame, so on each silent interval we emit a keepalive
            # frame to reset its idle timer. `respond_task` always puts the
            # None sentinel in its finally, so the loop still terminates.
            try:
                while True:
                    try:
                        chunk = await asyncio.wait_for(
                            chunk_q.get(), timeout=_stream_keepalive_seconds()
                        )
                    except TimeoutError:
                        if respond_task.done():
                            # Turn finished; drain the pending sentinel next pass.
                            continue
                        await ws.send_json({"type": "keepalive", "at": _now()})
                        continue
                    if chunk is None:
                        break
                    await ws.send_json({"type": "reply_chunk", "text": chunk})
            except Exception:
                # The client left (Stop, or a closed window), but the reply cannot be cancelled and is still written. Its
                # message is on disk already (#301), so the turn keeps the lock until it ends: a new message, a snapshot
                # or a close would otherwise come between the two. A stopping bridge cancels this wait after its grace time.
                await asyncio.wait({respond_task})
                if not respond_task.cancelled() and (failed := respond_task.exception()) is not None:
                    logger.error("stream failed after the client left session=%s", session_id, exc_info=failed)
                raise

            try:
                result = await respond_task
            except Exception as exc:
                logger.exception("stream failed session=%s", session_id)
                # Audit 2026-05-07 P3-2: stable code for clients;
                # full exception text stays in the log only.
                error_frame: dict[str, Any] = {"type": "error", "code": _chat_error_code(exc), "done": True}
                rejected_model = _chat_error_model(exc, s.provider)
                if rejected_model:
                    error_frame = {**error_frame, "model": rejected_model}
                if error_frame["code"] == "reply_declined":
                    # The app shows ``detail`` as it is, also an app that is older than this brain.
                    error_frame["detail"] = refusal.window_text(str(exc), kindled_name(s.persona_dir))
                await ws.send_json(error_frame)
                await ws.close()
                return

            # Tool events fire BEFORE reply chunks in the old word-by-word path;
            # here they follow because the real chunks already arrived inline.
            # tool_invocations shape per brain/chat/tool_loop.py:79 —
            # {name, arguments, result_summary, error?}. Pinned to canonical keys.
            for inv in result.tool_invocations:
                tool_name = inv.get("name", "?")
                summary = inv.get("result_summary", "")
                await ws.send_json(
                    {"type": "tool_call", "tool": tool_name, "session_id": session_id, "at": _now()}
                )
                await ws.send_json(
                    {
                        "type": "tool_result",
                        "tool": tool_name,
                        "summary": summary,
                        "session_id": session_id,
                        "at": _now(),
                    }
                )

            duration_ms = int((datetime.now(UTC) - t0).total_seconds() * 1000)
            s.last_chat_at = datetime.now(UTC)
            await ws.send_json(
                {
                    "type": "done",
                    "session_id": session_id,
                    "turn": result.turn,
                    "duration_ms": duration_ms,
                    "persistence_ok": result.metadata.get("persistence_ok"),
                    "persistence_error": result.metadata.get("persistence_error"),
                    "metadata": result.metadata,
                    "at": _now(),
                }
            )
            events.publish(
                "chat_done",
                session_id=session_id,
                turn=result.turn,
                duration_ms=duration_ms,
            )
            # Explicit clean close — without this, FastAPI/Starlette
            # tears down the WS when the handler returns and the
            # browser sees an abnormal closure (1006). Sending
            # code=1000 completes the WS close handshake so the
            # client gets the clean shutdown it expects after the
            # `done` frame.
            await ws.close(code=1000)
            drain_after_close = True
        # The emotion engine's drain, after the clean close so the client never waits for it, after the session's turn
        # lock is released so the next turn does not wait behind a catch-up, and only on the success path.
        if drain_after_close:
            await _drain_emotion_engine(s.persona_dir)
            await _start_pass2_drain_after_reply(s)

    # ── WS /events — server-push only broadcast ────────────────────────────
    @app.websocket("/events")
    async def events_ws(ws: WebSocket) -> None:
        # H-C: validate token + Origin BEFORE accepting the upgrade.
        ok, reason = _check_ws_auth(ws)
        if not ok:
            await ws.close(code=4001, reason=reason)
            return
        await ws.accept(subprotocol=_ws_accept_subprotocol(ws))
        s: BridgeAppState = app.state.bridge
        q = s.event_bus.subscribe()
        await ws.send_json(
            {"type": "connected", "subscribers": s.event_bus.subscriber_count(), "at": _now()}
        )
        try:
            while True:
                event = await q.get()
                await ws.send_json(event)
        except WebSocketDisconnect:
            pass
        finally:
            s.event_bus.unsubscribe(q)

    # ── POST /supervisor/shutdown — manual restart trigger ──────────────────
    @app.post(
        "/supervisor/shutdown",
        status_code=202,
        dependencies=[Depends(require_http_auth)],
    )
    async def supervisor_shutdown(request: Request) -> dict[str, Any]:
        """Trigger graceful shutdown via the shutdown controller.

        Returns 202 immediately. The stop itself (#456) runs in the FastAPI
        lifespan teardown, triggered through the controller: it waits, with no
        time limit, for every registered task to end, then seals the registry.

        Requires a shutdown controller (set by runner.py via build_app). If the
        bridge was started without one (e.g. tests that do not pass a controller),
        returns 503 shutdown_controller_unavailable.

        Manual recovery path for the Connection-panel restart button.
        Audit-logged at INFO so user-triggered restarts are correlatable
        in bug reports.
        """
        logger.info("manual restart via /supervisor/shutdown")
        s: BridgeAppState = app.state.bridge
        if s.shutdown_controller is None:
            raise HTTPException(
                status_code=503,
                detail={
                    "code": "shutdown_controller_unavailable",
                    "message": "bridge was started without a shutdown controller",
                },
            )

        # #456 (C13): an optional body names why: {"reason": "user_stop" | "app_restart"}; none = "manual_restart".
        reason = REASON_MANUAL_RESTART
        try:
            body = await request.json()
        except Exception:  # noqa: BLE001 - no body, or not JSON: the default reason
            body = None
        if isinstance(body, dict) and body.get("reason") in (REASON_USER_STOP, REASON_APP_RESTART):
            reason = body["reason"]
        # Off the event loop (review O-6): the request writes the bridge.json "stopping" mark, which can fsync; it is
        # still on disk before the 202 (C6).
        ok = await asyncio.to_thread(s.shutdown_controller.request, reason)
        if not ok:
            logger.error("manual restart could not request controller shutdown")
        return {"status": "shutting_down"}

    # ── POST /sessions/snapshot — non-destructive ingest (preserves buffer) ──
    @app.post("/sessions/snapshot", dependencies=[Depends(require_http_auth)])
    async def sessions_snapshot(req: CloseReq) -> dict[str, Any]:
        s: BridgeAppState = app.state.bridge
        sess = get_or_hydrate_session(s.persona_dir, s.persona, req.session_id)
        if sess is None:
            raise HTTPException(status_code=404, detail="session not found")
        # Redirect: operate on the RESOLVED successor sid, not the deleted old
        # buffer — else close/snapshot silently no-op and falsely report success
        # (F1). Never the raw req.session_id (C16/C19/C21).
        sid = sess.session_id
        lock = s.in_flight_locks.setdefault(sid, asyncio.Lock())
        async with lock:
            try:
                report = await tracked_to_thread(
                    "session snapshot",
                    _snapshot_session_blocking,
                    s.persona_dir,
                    sid,
                    s.provider,
                )
            except Exception as exc:
                logger.exception("snapshot_session failed session=%s", sid)
                raise HTTPException(
                    status_code=502,
                    detail={
                        "code": "snapshot_failed",
                        "session_id": sid,
                        "closed": False,
                        "errors": 1,
                    },
                ) from exc
        events.publish(
            "session_snapshot",
            session_id=sid,
            deferred=report.deferred,
            busy=report.busy,
            committed=report.committed,
            enqueued=report.enqueued,
            deduped=report.deduped,
            soul_candidates=report.soul_candidates,
            soul_queue_errors=report.soul_queue_errors,
            errors=report.errors,
            chunks=report.chunks,
        )
        return {
            "session_id": sid,
            "closed": False,
            "deferred": report.deferred,
            "busy": report.busy,
            "chunks": report.chunks,
            "committed": report.committed,
            "enqueued": report.enqueued,
            "deduped": report.deduped,
            "soul_candidates": report.soul_candidates,
            "soul_queue_errors": report.soul_queue_errors,
            "errors": report.errors,
        }

    # ── POST /sessions/close — explicit ingest trigger ─────────────────────
    @app.post("/sessions/close", dependencies=[Depends(require_http_auth)])
    async def sessions_close(req: CloseReq) -> dict[str, Any]:
        s: BridgeAppState = app.state.bridge
        from brain.chat.session import remove_session

        # H2/D2: differentiate cases.
        # Unknown session id (never registered, or already removed AND no
        # buffer on disk) → 404.
        # Known session → run ingest, remove from registry, drop in_flight lock.
        #
        # F-201 Phase B: a renderer may close a session whose in-memory
        # entry was lost across a bridge restart but whose buffer file
        # still exists. Hydrate from disk so close becomes the natural
        # path to drain that buffer.
        sess = get_or_hydrate_session(s.persona_dir, s.persona, req.session_id)
        if sess is None:
            raise HTTPException(status_code=404, detail="session not found")
        # Redirect: close/cleanup act on the RESOLVED successor sid, not the deleted
        # old buffer — else the close no-ops on the old empty-guard and the
        # successor's registry entry + lock leak forever (F1/G1). Never the raw
        # req.session_id downstream (C16/C20/C21).
        sid = sess.session_id

        # Audit 2026-05-07 P2-4: serialise close behind the same per-
        # session lock /chat and /stream use. Without this, a renderer
        # close (e.g. Cmd-Q during a streaming reply) could close the
        # session mid-turn — ingesting a partial buffer, removing the
        # in-memory session, and dropping the lock while the chat
        # worker still thought the session was active. Acquiring the
        # lock here means close waits for any in-flight turn to
        # finish before running ingest.
        lock = s.in_flight_locks.setdefault(sid, asyncio.Lock())
        async with lock:
            # H-A: per-call stores inside the worker thread, not shared singletons.
            # Wrap the pipeline call so internal exceptions don't crash the handler.
            try:
                report = await tracked_to_thread(
                    "session close",
                    _close_session_blocking,
                    s.persona_dir,
                    sid,
                    build_tier_provider(s.persona_dir, TIER_BACKGROUND_HOUSEKEEPING),
                )
            except Exception as exc:
                logger.exception("close_session failed session=%s", sid)
                events.publish(
                    "session_close_failed",
                    session_id=sid,
                    committed=0,
                    enqueued=0,
                    deduped=0,
                    soul_candidates=0,
                    soul_queue_errors=0,
                    errors=1,
                )
                # Keep the in-memory session and lock entry registered. The
                # buffer is still on disk when close_session raises, and a
                # caller or supervisor retry should be able to close the same
                # session id instead of seeing a false "closed" success.
                raise HTTPException(
                    status_code=502,
                    detail={
                        "code": "ingest_failed",
                        "session_id": sid,
                        "closed": False,
                        "committed": 0,
                        "enqueued": 0,
                        "deduped": 0,
                        "soul_candidates": 0,
                        "soul_queue_errors": 0,
                        "errors": 1,
                    },
                ) from exc

            if report.errors > 0:
                events.publish(
                    "session_close_failed",
                    session_id=sid,
                    committed=report.committed,
                    enqueued=report.enqueued,
                    deduped=report.deduped,
                    soul_candidates=report.soul_candidates,
                    soul_queue_errors=report.soul_queue_errors,
                    errors=report.errors,
                )
                # Extraction failures AND commit failures deliberately retain
                # the JSONL buffer for retry (close_session deletes it only when
                # report.reached_end: every chunk committed and no row arrived
                # during the pass, #523). Do not remove the in-memory
                # session or drop its lock entry, otherwise the retry path
                # turns into 404 while the client was told nothing actionable.
                raise HTTPException(
                    status_code=502,
                    detail={
                        "code": "ingest_failed",
                        "session_id": sid,
                        "closed": False,
                        "committed": report.committed,
                        "enqueued": report.enqueued,
                        "deduped": report.deduped,
                        "soul_candidates": report.soul_candidates,
                        "soul_queue_errors": report.soul_queue_errors,
                        "errors": report.errors,
                    },
                )

            if report.deferred or report.busy or not report.reached_end:
                # #473, #477: "not now", not a failure. The pass left the buffer on disk (a deferral or a busy pass; or,
                # #523, rows arrived while the close ran, so the buffer was kept with them after the cursor), so the
                # session stays registered (a retry or the sweep will take it) and the response says so instead of
                # claiming the close happened.
                events.publish(
                    "session_close_deferred",
                    session_id=sid,
                    deferred=report.deferred,
                    busy=report.busy,
                )
                return {
                    "session_id": sid,
                    "closed": False,
                    "deferred": report.deferred,
                    "busy": report.busy,
                    "committed": report.committed,
                    "enqueued": report.enqueued,
                    "deduped": report.deduped,
                    "soul_candidates": report.soul_candidates,
                    "soul_queue_errors": report.soul_queue_errors,
                    "errors": report.errors,
                }

            # H2: clean up registry + lock so sessions_active stays accurate.
            remove_session(sid)
        s.in_flight_locks.pop(sid, None)

        events.publish(
            "session_closed",
            session_id=sid,
            committed=report.committed,
            enqueued=report.enqueued,
            deduped=report.deduped,
            soul_candidates=report.soul_candidates,
            soul_queue_errors=report.soul_queue_errors,
            errors=report.errors,
        )
        return {
            "session_id": sid,
            "closed": True,
            "deferred": False,
            "busy": False,
            "committed": report.committed,
            "enqueued": report.enqueued,
            "deduped": report.deduped,
            "soul_candidates": report.soul_candidates,
            "soul_queue_errors": report.soul_queue_errors,
            "errors": report.errors,
        }

    return app
