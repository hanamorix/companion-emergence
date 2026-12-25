"""What the arcs pass opens arcs from: felt time's dream, growth and soul moments, with their seeds and labels (#676)."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from brain.felt_time import _strip_dream_prefix
from brain.felt_time.anchors import _parse_ts, extract_moments_with_rows
from brain.narrative_memory.policy import seed_ids_for

if TYPE_CHECKING:
    from brain.felt_time.state import Anchor
    from brain.memory.store import MemoryStore

_LOG = logging.getLogger(__name__)


@dataclass(frozen=True)
class Moment:
    type: str
    ref: str
    label: str  # raw; the pass cuts it to a title
    ts_iso: str
    seed_memory_ids: tuple[str, ...]


def sweep_moments(
    persona_dir: Path, cursor_iso: str | None, *, store: MemoryStore | None, felt_dream: Anchor | None
) -> list[Moment]:
    """Every moment after the cursor, oldest first. An unreadable log raises, so the pass fails before it saves and no
    moment is skipped.

    A dream's row holds no text: its label is its memory's (D18) or, while that memory is not in the store, felt time's
    label for the very same row (D21). With neither the label is empty, and the pass opens no arc from it.
    """
    cursor = _parse_ts(cursor_iso)
    moments: list[Moment] = []
    from_felt_time = 0
    for anchor, row in extract_moments_with_rows(persona_dir):
        at = _parse_ts(anchor.ts)
        # The pass filters by the cursor itself; this only spares a lookup for every dream she ever had.
        if cursor is not None and at is not None and at <= cursor:
            continue
        label = anchor.label
        if anchor.type == "dream":
            label = _stored_dream(store, row.get("dream_id"))
            same_row = felt_dream is not None and (felt_dream.source_ref, felt_dream.ts) == (anchor.source_ref, anchor.ts)
            if not label and same_row and felt_dream.label:
                label = felt_dream.label
                from_felt_time += 1
            label = _strip_dream_prefix(label)
        moments.append(
            Moment(anchor.type, anchor.source_ref, label, anchor.ts, seed_ids_for(anchor.type, row))
        )
    if from_felt_time:
        _LOG.info("narrative_memory: felt-time titles=%d (dreams not in the store)", from_felt_time)
    return moments


def _stored_dream(store: MemoryStore | None, dream_id: object) -> str:
    if store is None or not isinstance(dream_id, str) or not dream_id:
        return ""
    try:
        memory = store.get(dream_id, bump=False)  # naming an arc is not a recall (#587)
    except Exception:  # noqa: BLE001 - felt time may still know the dream
        _LOG.warning("narrative_memory: a dream's memory could not be read for its title", exc_info=True)
        return ""
    return (memory.content or "") if memory is not None else ""
