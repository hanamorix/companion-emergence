# brain/forgetting/policy.py
"""policy.py — state machine + exemption gates per spec §4.

Pure functions. The orchestrator (ForgettingPass.run_pass) drives these.

The thresholds (FADE_THRESHOLD, LOST_THRESHOLD, LOST_PASS_COUNT, RECENT_LIVED_HOURS,
FADE_IMPORTANCE_GAIN, RECENT_KEEP_FROM_IMPORTANCE) live in `brain.dev_constants`, with
what each one means; they are read as `dev_constants.NAME` at call time.
"""

from __future__ import annotations

from collections.abc import Iterable
from datetime import UTC, datetime
from enum import StrEnum

from brain import dev_constants
from brain.memory import memory_utils
from brain.memory.store import Memory

IMPORT_GRACE_LIVED_HOURS = 168.0  # 7 lived-days — settling window for migrated memories


class Transition(StrEnum):
    NONE = "none"  # no change
    FADE = "fade"  # active → fading
    UNFADE = "unfade"  # fading → active
    LOSE = "lose"  # fading → lost (graveyard then hard_delete)


def next_state(
    memory: Memory,
    *,
    salience: float,
    consecutive_low_passes: int,
    narrative_weight: float = 0.0,
) -> Transition:
    """Compute the transition for one memory in one forgetting pass.

    consecutive_low_passes: the count from the persisted forgetting_state.json
    tracking how many recent passes saw salience < LOST_THRESHOLD for this
    memory. The orchestrator increments/resets this counter; this function
    just reads it.

    narrative_weight: open-arc pressure in [0, 1] from IntensityDrivers.
    A heavy open arc lowers the effective fade threshold so memories resist
    fading during intense narrative periods. LOST_THRESHOLD is unchanged —
    arc pressure only delays the fade gate, not the final deletion gate.

    importance (P3 retention rework, Change 2): reused as a second, additive
    divisor term alongside narrative_weight — the same idiom, another source
    of pressure on the same gate. importance=0 contributes nothing (exact
    no-op); rising importance lowers the effective fade gate further, same
    direction as narrative_weight, never lowering LOST_THRESHOLD.
    """
    # Arc pressure + importance both lower the effective threshold, additively,
    # reusing the same divisor idiom. narrative_weight=0 and memory.importance=0
    # → baseline (unchanged); either pressure source lowers the gate further.
    r = memory_utils.importance_ratio(memory.importance)
    effective_fade = dev_constants.FADE_THRESHOLD / (1.0 + narrative_weight + dev_constants.FADE_IMPORTANCE_GAIN * r)
    if memory.state == "active":
        if salience < effective_fade:
            return Transition.FADE
        return Transition.NONE
    if memory.state == "fading":
        if salience >= effective_fade:
            return Transition.UNFADE
        if salience < dev_constants.LOST_THRESHOLD and consecutive_low_passes >= dev_constants.LOST_PASS_COUNT:
            return Transition.LOSE
        return Transition.NONE
    # state == "lost" is impossible — lost memories have rows deleted.
    return Transition.NONE


def is_within_import_grace(
    memory: Memory,
    *,
    migrated_at_utc: datetime | None,
    lived_age_hours_at_migration: float,
    current_lived_age_hours: float,
) -> bool:
    """True if `memory` was imported by a migration and is still inside its
    settling window.

    A migrated memory carries an old created_at and zero recall history, so it
    looks maximally stale on arrival. We exempt memories created before the
    migration until the install has accrued IMPORT_GRACE_LIVED_HOURS of
    *engaged* (lived) time since import, giving real recalls a chance to accrue.
    """
    if migrated_at_utc is None or memory.created_at is None:
        return False
    if memory.created_at >= migrated_at_utc:
        return False  # native to this install — normal recent-buffer rule applies
    elapsed = max(0.0, current_lived_age_hours - lived_age_hours_at_migration)
    return elapsed < IMPORT_GRACE_LIVED_HOURS


def is_exempt(
    memory: Memory,
    *,
    soul_crystallised_ids: Iterable[str],
    under_review_ids: Iterable[str],
    now_lived_age_hours: float,
) -> bool:
    """True if the memory is exempt from any state change.

    Three exemption classes per spec §4 (ordered cheapest first):
      1. Soul-crystallised
      2. Under soul-candidate review
      3. Recent buffer — created within RECENT_LIVED_HOURS hours, measured by
         WALL-CLOCK age (despite the constant's historical name); longer for an
         active memory, by its importance. During cold-start
         (now_lived_age_hours <= 0) all memories are exempt.
    """
    if memory.id in soul_crystallised_ids:
        return True
    if memory.id in under_review_ids:
        return True
    # Recent-buffer check.
    if memory.created_at is None:
        return False
    wall_age_s = (datetime.now(UTC) - memory.created_at).total_seconds()
    # Approximation: lived_hours since creation ≈ wall_age_s * (lived/wall ratio)
    # but at cold-start (no rate established) treat as fully recent.
    if now_lived_age_hours <= 0.0:
        return True
    # Recent-buffer grace is wall-clock, regardless of lived-rate. A fading memory
    # keeps the plain time: an exempt memory is not looked at, so it could not be restored.
    safe_hours = dev_constants.RECENT_LIVED_HOURS
    if memory.state == "active":
        safe_hours *= memory_utils.importance_keep_stretch(memory.importance)
    return wall_age_s / 3600.0 <= safe_hours
