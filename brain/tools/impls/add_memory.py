"""add_memory tool implementation — gated write with Hebbian auto-linking."""

from __future__ import annotations

import logging
from pathlib import Path

from brain.dev_constants import MONOLOGUE_UNRETRIEVED_TYPES
from brain.emotion.engine_utils import memory_feelings
from brain.memory.hebbian import HebbianMatrix
from brain.memory.store import Memory, MemoryStore
from brain.tools.impls._common import _write_gate_check

logger = logging.getLogger(__name__)


def add_memory(
    content: str,
    memory_type: str,
    domain: str,
    emotions: dict[str, int],
    tags: list[str] | None = None,
    importance: int | None = None,
    emotion_half_lives: dict[str, float | None] | None = None,
    *,
    store: MemoryStore,
    hebbian: HebbianMatrix,
    persona_dir: Path,
) -> dict:
    """Write a gated memory.

    The emotions are checked against her vocabulary first (`MemoryStore.checked_emotions_report`); the gate scores and the row
    stores the checked feelings, not the names the persona sent. `emotion_half_lives` maps a feeling name to the half-life in days
    (None = never fades) that a name this call adds is given; a name she already has, or a core name, keeps its own (#784 A4 item 1).
    Both results carry `refused_emotions` (the gate refused the name, or its half-life is not valid) and `discarded_emotions` (not
    in her vocabulary, and no bridge could add it), each only when it holds a name.

    Write gate (ported from OG nell_tools.py:add_memory):
      - emotion_score = sum of the checked emotions' values
      - effective_importance = importance if provided else auto-calculated
      - PASSES iff emotion_score >= 15 OR effective_importance >= 7
      - Else returns {"created": False, "reason": "..."} with below-threshold detail

    On gate pass:
      - Creates a Memory via Memory.create_new
      - Persists via store.create
      - Auto-Hebbian: finds top-3 related memories by text search, strengthens
        edges with delta=0.5 each
      - Returns {"created": True, "id": ..., "importance": ..., "auto_linked_to": [...]}

    Returns
    -------
    dict — either a rejection dict (created=False) or a success dict (created=True).
    """
    tags = list(tags or [])

    # The feelings are checked against her vocabulary once, here, so the gate scores what the store will keep (a name the
    # check discards counts for nothing, two spellings of one feeling count as their mean). A half-life she gives applies to a
    # name this call adds (#784 A4 item 1).
    check = store.checked_emotions_report(emotions, half_lives=emotion_half_lives)
    emotions = check.kept
    # The names she sent that were dropped, each list only when it has one (#784 A4 item 1, decision D2): on a refusal too, since a
    # dropped name lowered the score.
    dropped: dict[str, list[str]] = {}
    if check.refused:
        dropped["refused_emotions"] = check.refused
    if check.discarded:
        dropped["discarded_emotions"] = check.discarded

    passes, effective_importance, emotion_score, rejection_reason = _write_gate_check(
        emotions, importance
    )

    if not passes:
        return {
            "created": False,
            "reason": rejection_reason,
            **dropped,
        }

    # Build the memory with importance as a float (Memory.create_new normalises
    # importance to score/10 if None, but we've already calculated it — pass
    # explicitly so the stored value reflects the gate-validated importance).
    float_emotions = {k: float(v) for k, v in emotions.items()}
    memory = Memory.create_new(
        content=content,
        memory_type=memory_type,
        domain=domain,
        emotions=float_emotions,
        tags=tags,
        importance=float(effective_importance),
        metadata={"tags": tags, "importance": effective_importance},
    )
    # She reaches this memory at the moment she makes it (emotion rework, Hana half, Task 6).
    memory.last_accessed_at = memory.created_at
    # The names were checked above (one check, one bridge call per memory), so the store keeps them as given.
    store.create(memory, check_names=False)

    # Body event hook: when an LLM-tagged memory commits with climax at or above
    # CLIMAX_THRESHOLD, auto-write a private journal_entry referencing this
    # originating memory. Fail-soft inside record_climax_event — never affects the
    # add_memory return value. Per spec docs/source-spec/2026-04-29-body-state-design.md §5.1.
    from brain.body.events import CLIMAX_THRESHOLD, record_climax_event

    # A memory created this instant has no age to fade: the pure read (no engine call, which could raise after the row is committed).
    if memory_feelings(memory, None, None, None).feelings.get("climax", 0.0) >= CLIMAX_THRESHOLD:
        record_climax_event(
            originating_memory=memory,
            store=store,
            persona_dir=persona_dir,
        )

    # Auto-Hebbian: find the 3 most text-related existing memories and
    # strengthen edges. We search on individual keywords from the content
    # (not the full phrase) so partial-match memories surface correctly.
    # Exclude the new memory itself.
    related_ids: list[str] = []
    named_ids: list[str] = []  # those of them the caller is told about
    auto_link_error: str | None = None
    try:
        # Extract up to 3 significant keywords from the content (skip short words)
        words = [w.strip(".,!?;:\"'") for w in content.lower().split()]
        keywords = [w for w in words if len(w) >= 4][:3]
        if not keywords:
            keywords = words[:3]

        seen_ids: set[str] = {memory.id}
        for kw in keywords:
            if len(related_ids) >= 3:
                break
            # bump=False: finding memories to link is not recalling them, this new one included.
            hits = store.search_text(kw, active_only=True, limit=4, bump=False)
            for rel in hits:
                if rel.id in seen_ids:
                    continue
                if len(related_ids) >= 3:
                    break
                hebbian.strengthen(memory.id, rel.id, delta=0.5)
                related_ids.append(rel.id)
                seen_ids.add(rel.id)
                if rel.memory_type not in MONOLOGUE_UNRETRIEVED_TYPES:
                    named_ids.append(rel.id)
    except Exception as exc:
        # Hebbian strengthening is best-effort — don't fail the write, but do
        # surface the partial failure so callers and logs are not misled.
        auto_link_error = f"{type(exc).__name__}: {exc}"
        logger.warning(
            "add_memory auto-link failed memory_id=%s err=%s", memory.id, auto_link_error
        )

    result = {
        "created": True,
        "id": memory.id,
        "importance": effective_importance,
        "auto_linked_to": named_ids,
        **dropped,
    }
    if auto_link_error is not None:
        result["auto_link_error"] = auto_link_error
    return result
