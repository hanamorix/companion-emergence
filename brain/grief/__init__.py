"""brain.grief — affective layer over forgetting + narrative-memory loss.

Public surface — three entry points wired into the brain at fault-isolated
call sites:

    handle_drop(memory=, persona_dir=, store=)
        Called inline by forgetting.__init__.run_pass after hard_delete.

    handle_arc_close(arc=, persona_dir=, store=)
        Called inline by narrative_memory.__init__ when an open arc transitions
        to closed.

    handle_recall_touch(touched_ids=, graveyard_entries=, persona_dir=, store=,
                        lived_age_hours_now=, triggering_arc_id=None)
        Called by chat.prompt._build_recall_block, tools.dispatch (after
        recall_forgotten resolves), and narrative_memory membership refresh.

Spec: the 2026-05-19 grief design, never committed and lost (#797).
"""

from __future__ import annotations

import logging
import sqlite3
from pathlib import Path
from typing import Any

from brain.dev_constants import MONOLOGUE_UNRETRIEVED_TYPES
from brain.emotion import engine
from brain.grief import breadcrumb, policy
from brain.grief.prompt import render_grief_block
from brain.grief.recall import handle_recall_touch
from brain.memory.store import Memory, MemoryStore
from brain.utils.sqlite_open import may_heal

log = logging.getLogger(__name__)

__all__ = [
    "handle_drop",
    "handle_arc_close",
    "handle_recall_touch",
    "render_grief_block",
]


def _dominant_non_grief_emotion(emotions: dict[str, float]) -> tuple[str, float] | None:
    candidates = [
        (name, float(val))
        for name, val in emotions.items()
        if name != "memory_grief" and isinstance(val, (int, float)) and float(val) > 0.0
    ]
    if not candidates:
        return None
    return max(candidates, key=lambda kv: kv[1])


def handle_drop(
    *,
    memory: Memory,
    persona_dir: Path,
    store: MemoryStore,
) -> None:
    """Write a drop-time grief breadcrumb if intensity >= THRESHOLD.

    Called after the graveyard write + hard_delete in forgetting.__init__.run_pass.
    Internally fault-isolated — never raises. The outer try/except in run_pass
    guards only against import-time failures, not runtime errors in this function.
    """
    if memory.memory_type in MONOLOGUE_UNRETRIEVED_TYPES:
        return
    try:
        # The memory's feelings through the engine's one read: faded values once the persona is live, the stored values held
        # to 0-10 otherwise (the row is already deleted; the read needs no store).
        feelings = engine.engine_for(persona_dir).memory_feelings(memory).feelings
        emotion_max = max(feelings.values()) / 10.0 if feelings else 0.0
        emotion_max = max(0.0, min(1.0, emotion_max))
        intensity = breadcrumb.compute_drop_intensity(emotion_at_ingest_max=emotion_max)
        if intensity < policy.THRESHOLD:
            return
        residue = _dominant_non_grief_emotion(dict(feelings))
        breadcrumb.write_breadcrumb(
            store=store,
            intensity=intensity,
            subtype="drop",
            referent_type="memory",
            referent_id=memory.id,
            content=breadcrumb.drop_phrase(memory.content or ""),
            residue_emotion=residue,
        )
    except Exception:
        log.exception("grief.handle_drop failed for memory_id=%s", getattr(memory, "id", "?"))


def handle_arc_close(
    *,
    arc: Any,
    persona_dir: Path,
    store: MemoryStore,
) -> bool:
    """Write an arc-close grief breadcrumb if intensity >= THRESHOLD.

    False when it could not be saved now and may be later (the database is locked, the disk is full): the caller keeps the
    arc open and tries again (#953). True otherwise, also when there is nothing to write or it can never be written.

    Expects the arc to carry two fields populated at close time by
    narrative_memory:
      - max_member_emotion_normalised: float in [0, 1]
      - dominant_non_grief_emotion: tuple[str, float] | None (intensity 0-10)

    See Phase 7 — narrative_memory wiring populates these on the closed
    arc before calling. Older arcs missing these fields degrade safely
    (no breadcrumb written).
    """
    try:
        max_member = float(getattr(arc, "max_member_emotion_normalised", None) or 0.0)
        intensity = breadcrumb.compute_arc_close_intensity(arc_max_member_emotion=max_member)
        if intensity < policy.THRESHOLD or store.arc_close_grief_exists(getattr(arc, "id", "?")):
            return True
        residue = getattr(arc, "dominant_non_grief_emotion", None)
        breadcrumb.write_breadcrumb(
            store=store,
            intensity=intensity,
            subtype="arc_close",
            referent_type="arc",
            referent_id=getattr(arc, "id", "?"),
            content=breadcrumb.arc_close_phrase(getattr(arc, "title", "")),
            residue_emotion=residue,
        )
    except (sqlite3.OperationalError, OSError):
        log.exception("grief.handle_arc_close could not save the grief for arc_id=%s", getattr(arc, "id", "?"))
        return False
    except Exception as exc:
        log.exception("grief.handle_arc_close failed for arc_id=%s", getattr(arc, "id", "?"))
        return not may_heal(exc)
    return True
