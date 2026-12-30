"""brain.maker.making_runner — the discharge closure fired by run_maker_tick.

Holds the background throttle slot, runs the making act, persists it, and (Phase
3) wires the three feeds. Budget is already consumed by the tick before this
fires (Task 4)."""
from __future__ import annotations

import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from brain.bridge import cli_throttle as _cli_throttle
from brain.maker import maker as _maker
from brain.maker.charge import load_charge
from brain.maker.persist import persist_making
from brain.works.location import works_db_path
from brain.works.store import WorksStore

logger = logging.getLogger(__name__)


def _emotion_summary(store: Any) -> str:
    from brain.maker.sources import current_emotional_intensity
    peak = current_emotional_intensity(store)
    return f"peak intensity {peak:.1f}"


def make_and_wire(*, persona_dir: Path, store: Any, provider: Any,
                  now: datetime | None = None) -> None:
    now = now or datetime.now(UTC)
    charge = load_charge(persona_dir)
    sources = []  # provenance; refined in Phase 3 to name the actual contributors
    if charge.prior_soul_count:
        sources.append("a soul-thread that's been forming")
    sources.append("the weight of recent feeling")

    with _cli_throttle.background_slot() as slot:
        if not slot:
            logger.info("maker: throttle slot unavailable — deferring making")
            # Distinct signal so run_maker_tick treats it as a quiet retry, NOT a
            # failure (no cooldown, no charge penalty, no error log).
            raise _cli_throttle.ThrottleDeferred("throttle deferred")
        making = _maker.make(provider, charge_sources=sources,
                             emotion_summary=_emotion_summary(store), persona_dir=persona_dir)

    works = WorksStore(works_db_path(persona_dir))
    try:
        wid = persist_making(persona_dir, works, making, charge_sources=sources, now=now)
    finally:
        works.close()
    logger.info("maker: made %r (%s) → %s", making.title, making.disposition, wid)

    # The three wire-backs of a completed making. For a non-discard making the
    # emotion delta is applied exactly as W8 applies reach_emotions: it is
    # built by making_emotion_delta() and seeded onto the act-memory
    # via Memory.create_new(emotions=...), so the engine folds it in (the store checks the names against her vocabulary). A
    # discarded making moves nothing — empty-emotion act-memory only. The feed
    # wire-back (eventual_share → shared) is driven by flip_ready_shares from
    # run_maker_tick, not here.
    from brain.dev_constants import NUDGE_SCALE_FIX_PROGRESS_QUEUE_STARTED
    from brain.emotion.write_scale import writes_engine_scale
    from brain.maker import wiring
    from brain.maker.sources import making_source
    if making.disposition != "discard":
        # The accent comes from what built the charge (#721); `sources` above is prompt provenance, not a source key.
        delta = wiring.making_emotion_delta(
            making,
            dominant_source=making_source(charge, store),
            # A making goes to the pending queue: the x10 fix multiplies it there, in its queue step or at the claim (cut 2).
            engine_scale=writes_engine_scale(persona_dir, store, cut=NUDGE_SCALE_FIX_PROGRESS_QUEUE_STARTED),
        )
        wiring.write_making_memory(store, making, emotions=delta)
    else:
        wiring.write_making_memory(store, making, emotions={})
