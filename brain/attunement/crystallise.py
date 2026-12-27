"""First-cross detection for learned-pattern crystallisation.

A pattern crystallises the first time it reaches `known` maturity.
That crossing emits a feed event. Subsequent confirmations are silent.
Stored state: LearnedPattern.crystallised_at (None until first cross).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from brain import dev_constants
from brain.attunement.store import patterns_db


@dataclass(frozen=True)
class CrystallisationEvent:
    pattern_id: str
    category: str
    description: str
    ts: str


def check_crystallisations(
    persona_dir: Path, *, now_iso: str
) -> list[CrystallisationEvent]:
    """Find patterns that crossed `known` for the first time; mark + emit events."""
    with patterns_db(persona_dir, write=True) as conn:
        rows = conn.execute(
            "UPDATE patterns SET crystallised_at = ?, schema_version = ? "
            "WHERE active AND maturity = 'known' AND crystallised_at IS NULL "
            "RETURNING id, category, description",
            (now_iso, dev_constants.ATTUNEMENT_SCHEMA_VERSION),
        ).fetchall()
    return [
        CrystallisationEvent(pattern_id=r["id"], category=r["category"], description=r["description"], ts=now_iso)
        for r in rows
    ]
