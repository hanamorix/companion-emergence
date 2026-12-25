"""Real implementation of the get_body_state tool.

Reads the emotion engine's short averages and the saved energy level, gathers
session inputs, projects BodyState from them, returns its serialized form.

Stub previously returned loaded:False with placeholder fields; the real
impl returns loaded:True so the brain can distinguish "module is real"
from "module is pending". Spec §3.3, §7.3 (no silent failures via
deceptive stub-shape).
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from brain.body.session_hours import _SESSION_GAP_MINUTES, compute_active_session_hours
from brain.body.state import body_state_from_short
from brain.emotion import engine
from brain.felt_time.state import read_energy_level
from brain.memory.hebbian import HebbianMatrix
from brain.memory.store import MemoryStore
from brain.utils.memory import days_since_human


def get_body_state(
    *,
    store: MemoryStore,  # noqa: ARG001 — kept for dispatcher signature symmetry
    hebbian: HebbianMatrix,  # noqa: ARG001 — kept for dispatcher signature symmetry
    persona_dir: Path,
    session_hours: float | None = None,
) -> dict[str, Any]:
    """Return the brain's current body state.

    `session_hours` left out is worked out here from the conversation file, so every caller gets it (#959: `boot` calls
    this past the dispatcher). A pause ends the session after 30 minutes here, in the app's body panel after 5. A value
    the caller gives wins, 0.0 included. The energy is the level felt time saved (`read_energy_level`), rounded to one
    decimal in the result.
    """
    now = datetime.now(UTC)
    if session_hours is None:
        session_hours = compute_active_session_hours(persona_dir, now=now, idle_minutes=_SESSION_GAP_MINUTES)

    live_engine = engine.engine_for(persona_dir)
    # Readers show absent while a recovery rebuild is pending. Accepted edge: while a recovery rebuild is pending
    # or retrying, read() returns nothing and the body emotions are absent.
    short = engine.short_values(live_engine.read())

    days_since = days_since_human(now=now, persona_dir=persona_dir)

    body = body_state_from_short(
        short,
        feels_high=live_engine.feels_high,
        session_hours=session_hours,
        energy=read_energy_level(persona_dir),
        days_since_contact=days_since,
        now=now,
    )
    return body.to_dict()
