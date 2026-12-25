"""Arc open/close gates, and what a felt-time moment gives an arc: its title and its seed memories.

Spec §2 §4 §5. The lifecycle thresholds (ARC_STALE_LIVED_HOURS, MAX_ARC_MEMBERS), the
title length and the membership thresholds live in `brain.dev_constants`.
"""

from __future__ import annotations

from typing import Any

from brain import dev_constants
from brain.narrative_memory.arc import Arc

# Moment type -> the row fields that name its seed memories, in the order they become members (#676 D6). A field in
# `_SEED_LIST_FIELDS` holds a list of ids, any other one id.
_SEED_FIELDS: dict[str, tuple[str, ...]] = {
    "dream": ("seed_id", "neighbour_ids", "dream_id"),
    "growth": ("evidence_memory_ids",),
    "soul": ("related_memory_ids",),  # not `related_memories`: that field holds excerpts, not ids (D24)
}
_SEED_LIST_FIELDS = frozenset({"neighbour_ids", "evidence_memory_ids", "related_memory_ids"})


def seed_ids_for(moment_type: str, row: dict[str, Any]) -> tuple[str, ...]:
    """The memories a moment's log row names, in order, each once (#676 D6). An id that is not a non-empty string, or a
    field of the wrong shape, is dropped, never coerced."""
    ids: list[Any] = []
    for name in _SEED_FIELDS.get(moment_type, ()):
        value = row.get(name)
        if name in _SEED_LIST_FIELDS:
            ids.extend(value if isinstance(value, list) else ())
        else:
            ids.append(value)
    return tuple(dict.fromkeys(i for i in ids if isinstance(i, str) and i))


def arc_title(label: str) -> str:
    """The title of an arc opened from a moment with this label (#676 D10): at most ARC_TITLE_MAX_CHARS characters.

    Each line break becomes one space; other whitespace is kept. A longer label keeps its last whole word and ends in an
    ellipsis; one with no word boundary (a leading space is not one) is cut mid-word. A label of only whitespace gives
    "", and an empty title opens no arc (D11).
    """
    if not label.strip():
        return ""
    text = label.replace("\r\n", " ").replace("\r", " ").replace("\n", " ")
    if len(text) <= dev_constants.ARC_TITLE_MAX_CHARS:
        return text
    room = dev_constants.ARC_TITLE_MAX_CHARS - 1  # one character is the ellipsis
    if not text[:room].strip():  # only space before the cut: start at the first word, or the title is a bare ellipsis
        return arc_title(text.lstrip())
    kept = text[:room]
    if text[room] != " ":
        whole_words = kept.rpartition(" ")[0]
        if whole_words.strip():
            kept = whole_words
    return kept.rstrip(" ") + "…"


def should_close(
    arc: Arc,
    *,
    lived_age_now: float | None,
    last_extended_lived_age: float,
) -> bool:
    """True iff arc's last extension was >=ARC_STALE_LIVED_HOURS lived-hours ago.

    `lived_age_now` is `FeltTimeState.lived_age_hours` at pass time.
    `last_extended_lived_age` is the lived-age snapshot recorded on the most
    recent member_added event for this arc.

    If `lived_age_now` is None (FeltTimeState absent during cold start), the
    pass logs a warning and skips closure for this tick — wall-clock-only
    closure is intentionally NOT implemented to keep all arc lifecycle math
    bound to experiential time (spec §1 cross-cluster invariant).
    """
    if lived_age_now is None:
        return False
    return (lived_age_now - last_extended_lived_age) >= dev_constants.ARC_STALE_LIVED_HOURS


def arc_to_extend(seed_memory_ids: tuple[str, ...], title: str, *, open_arcs: dict[str, Arc]) -> str | None:
    """The open arc a moment with these seeds and this cut title extends, or None when it opens its own (#676 D7).

    The first arc that already holds one of the seeds; else the arc with the same title, so no two open arcs share one.
    An empty title matches nothing.
    """
    seeds = set(seed_memory_ids)
    for arc_id, arc in open_arcs.items():
        if any(m.memory_id in seeds for m in arc.members):
            return arc_id
    return next((arc_id for arc_id, arc in open_arcs.items() if title and arc.title == title), None)
