"""Tier 2 read path #1 — ambient continuity.

Surfaces recent monologue_trace memories into the chat system prompt so her own
prior interior colours later turns. Because fade() rewrites content→summary,
rendering `m.content` shows the trace as stored while active (the verbatim
thought with the switch off, its feed digest once the emotion engine is live)
and the tombstone summary once fading.

Once the emotion engine is live each stored trace is a short note, so the block becomes a trail of whole notes under
its own header: newest first, each note kept whole or dropped, never cut mid-note (only the newest, when it alone
passes the cap, is cut). With the switch off, or when the switch cannot be read, the block is today's.

That trail is for a process that has made no reply yet. After its first one the live block is, uncapped, the last
turn's whole thoughts, then the turn before's notes, held in memory only.
"""
from __future__ import annotations

import logging
import re
import threading
from collections.abc import Iterable
from datetime import datetime
from pathlib import Path

from brain import prompt_strings
from brain.memory.pending import PendingQueue
from brain.memory.store import MemoryStore
from brain.monologue.trace import MONOLOGUE_TRACE_TYPE
from brain.utils.log_throttle import warn_throttled

logger = logging.getLogger(__name__)

_AMBIENT_LIMIT = 5
_CHAR_CAP = 1200

# Text externalized to prompt_strings.toml [monologue.ambient] (issue #129 stage 2c).
_HEADER = prompt_strings.register("monologue.ambient.header")
_HEADER_LIVE = prompt_strings.register("monologue.ambient.header_live")
_FOOTER_TEMPLATE = prompt_strings.register("monologue.ambient.footer_template")

# Per persona folder, the last two replies' (whole thoughts, short notes), newest first.
_windows: dict[Path, list[tuple[list[str], list[str]]]] = {}
_windows_lock = threading.Lock()

# Stray tool-call markup, cut from the prompt copy only. The capture side's pattern for a leaked summary is not reused:
# it splits the summary out and misses the nested invoke shape. Accepted: a text that itself quotes such a pair of tags,
# or ends on one of these four closing tags, loses that part here.
_STRAY = re.compile(
    r'(?:</(?:\w+:)?\w+>|<(?:\w+:)?invoke name="[^"<>]*">)(?=\s*<(?:\w+:)?(?:parameter|invoke|surface|feed_digest)\b)'
    r"|(?:</(?:\w+:)?(?:monologue|parameter|invoke|function_calls)>\s*+)++\Z"
)


def _shown(texts: Iterable[str]) -> list[str]:
    """Each text on one line, stray markup cut; one left empty is dropped."""
    return [line for t in texts if (line := " ".join(_STRAY.split(t, maxsplit=1)[0].split()))]


def remember_turn(store: MemoryStore, thoughts: list[str], since: datetime) -> None:
    """Move the persona's window by one reply. Never raises."""
    # A `nell chat` reply moves its own process's window, not the bridge's.
    # Accepted: a failed tool-log write loses the whole thought on the command line paths, and the app's streaming path
    # reads that log without a request id, so a reply running in another session can supply one.
    try:
        engine = store.emotion_engine()
        if engine is None:  # an in-memory store: no persona folder
            return
        key = store.persona_dir.resolve()
        if not engine.is_live():  # a stored row is then the whole thought: today's block again
            with _windows_lock:
                _windows.pop(key, None)
            return
        notes: list[str] = []
        try:
            # Accepted: a reply running elsewhere can put its row among the newest; a row settled or never written is
            # missing.
            rows = PendingQueue(store.persona_dir).read_recent(MONOLOGUE_TRACE_TYPE, limit=len(thoughts))
            notes = [m.content for m in rows if m.created_at >= since]
        except Exception:  # noqa: BLE001 - the turn still counts
            warn_throttled(
                logger, "monologue.ambient.notes", "interior block: could not read the notes", exc_message=False
            )
        with _windows_lock:
            _windows[key] = [(thoughts, notes), *_windows.get(key, [])[:1]]
    except Exception:  # noqa: BLE001 - never costs the reply
        warn_throttled(
            logger, "monologue.ambient.hold", "interior block: could not hold the turn", exc_message=False
        )


def build_interior_continuity_block(
    store: MemoryStore,
    *,
    limit: int = _AMBIENT_LIMIT,
    char_cap: int = _CHAR_CAP,
    user_name: str = "the user",
) -> str:
    """The held window when there is one (module docstring). Otherwise up to
    `limit` most-recent monologue_trace memories, newest first. Fenced
    header+footer. The char cap applies to the header+body of the latter only —
    the privacy footer is appended after capping so it can never be truncated
    (v0.0.33 Track 2a). Returns "" when there is nothing or on any error."""
    try:
        eng = store.emotion_engine()
        live = eng is not None and eng.is_live()
    except Exception:  # noqa: BLE001
        warn_throttled(
            logger,
            "monologue.ambient.switch_read",
            "interior block: could not read the emotion switch; using today's block",
        )
        live = False
    if live:
        key = store.persona_dir.resolve()
        with _windows_lock:
            window = _windows.get(key)
        if window is not None:
            # Calls come oldest first; the queue's notes are already newest first.
            held = [*reversed(window[0][0]), *(window[1][1] if len(window) > 1 else [])]
            lines = [f"· {t}" for t in _shown(held)]
            footer = _FOOTER_TEMPLATE.format(user_name=user_name)
            return "\n".join([_HEADER_LIVE, *lines, footer]) if lines else ""
    try:
        # monologue_trace is now GATED — traces live in the pending-candidate
        # queue (not memories.db), so interior-continuity reads them there. The
        # limit (_AMBIENT_LIMIT=5) and rendering semantics are unchanged; only
        # the read source moves.
        traces = PendingQueue(store.persona_dir).read_recent(
            MONOLOGUE_TRACE_TYPE, limit=limit
        )
    except Exception:  # noqa: BLE001
        return ""
    traces = sorted(traces, key=lambda m: m.created_at, reverse=True)[:limit]
    texts = _shown(m.content for m in traces)
    if not texts:
        return ""
    if live:
        lines = [f"· {t}" for t in texts]  # newest first
        body = (_HEADER_LIVE + "\n" + lines[0])[:char_cap]
        for line in lines[1:]:
            candidate = body + "\n" + line
            if len(candidate) > char_cap:
                break
            body = candidate
    else:
        body = "\n".join([_HEADER] + [f"· {t}" for t in texts])[:char_cap]
    return body + "\n" + _FOOTER_TEMPLATE.format(user_name=user_name)
