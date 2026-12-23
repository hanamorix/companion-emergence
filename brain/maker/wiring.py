"""brain.maker.wiring — the three wire-backs of a completed making."""
from __future__ import annotations

import logging

from brain.maker.maker import Making

logger = logging.getLogger(__name__)

# base + per-source accent (mirrors the W8 reach_emotion map shape)
# The x10 fix's test for a waiting making (`brain.memory.pending`) rests on these two tables: it picks one whose largest
# feeling is below the smallest value here, times the fix's factor (`smallest_making_value`).
_BASE = {"satisfaction": 0.12, "tenderness": 0.08}
_SOURCE_ACCENT = {
    "grief": {"tenderness": 0.10},
    "joy": {"satisfaction": 0.10},
    "dream": {"wonder": 0.10},
    "soul": {"pride": 0.10},
}


# satisfaction and wonder are words a persona grows, not baseline emotions. One that hasn't grown them feels the
# closest baseline name instead (#720); one that has keeps her own word.
_BASELINE_FALLBACK = {"satisfaction": "pride", "wonder": "awe"}


def smallest_making_value() -> float:
    """The smallest feeling value a making is given, on the old small scale."""
    return min(value for table in (_BASE, *_SOURCE_ACCENT.values()) for value in table.values())


def making_emotion_delta(making: Making, *, dominant_source: str | None, engine_scale: bool = False) -> dict[str, float]:
    """Small emotion delta for having made. Decay-subordinate. No source means the base nudge only.

    ``engine_scale`` gives the same nudge on the engine's 0-10 scale, ten times the old small values (B1 PR 3). The
    caller chooses it with `brain.emotion.write_scale.writes_engine_scale` (B1 PR 7).
    """
    from brain.emotion.vocabulary import get as vocab_get

    raw = dict(_BASE)
    for name, v in _SOURCE_ACCENT.get(dominant_source, {}).items():
        raw[name] = raw.get(name, 0.0) + v
    resolved: dict[str, float] = {}
    for name, v in raw.items():
        fallback = _BASELINE_FALLBACK.get(name)
        if fallback is not None and vocab_get(name) is None:
            name = fallback
        resolved[name] = resolved.get(name, 0.0) + v
    if engine_scale:
        resolved = {name: v * 10.0 for name, v in resolved.items()}
    return resolved


def flip_ready_shares(persona_dir, *, now, delay_hours: float) -> int:
    """eventual_share makings older than delay → mark shared_at (surfaces to feed). Returns count flipped."""
    from datetime import datetime

    from brain.works.location import works_db_path
    from brain.works.store import WorksStore
    db = works_db_path(persona_dir)
    if not db.exists():
        return 0
    store = WorksStore(db)
    flipped = 0
    try:
        conn = store._conn
        rows = conn.execute(
            "SELECT id, created_at FROM works WHERE disposition='eventual_share' AND shared_at IS NULL"
        ).fetchall()
        for r in rows:
            try:
                age_h = (now - datetime.fromisoformat(r["created_at"])).total_seconds() / 3600.0
            except ValueError:
                continue
            if age_h >= delay_hours:
                conn.execute("UPDATE works SET shared_at=? WHERE id=?", (now.isoformat(), r["id"]))
                flipped += 1
        conn.commit()
    except Exception:
        logger.exception("maker: flip_ready_shares failed")
    finally:
        store.close()
    return flipped


def write_making_memory(store, making: Making, *, emotions: dict[str, float]) -> None:
    """Episodic memory of the ACT of making (distinct from the artifact)."""
    from brain.memory.store import Memory
    content = f"I made something — \"{making.title}\" ({making.type}). It came from what's been moving in me."
    mem = Memory.create_new(
        content=content, memory_type="making", domain="interior",
        tags=["making", making.disposition], emotions=emotions or None,
        # P3 retention rework, Change 1: a creative act, not the <=0.03 the
        # /10.0 default produced on a small or absent emotion vector.
        importance=5.0,
    )
    try:
        # Automatic generated write → route through the consolidation gate (gated by memory_type).
        from brain.memory.pending import route_write

        route_write(store, mem, source="maker")
    except Exception:
        logger.exception("maker: act-memory write failed")
