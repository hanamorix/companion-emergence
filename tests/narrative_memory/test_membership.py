"""Which memories belong to an arc: a strong connection to any member, and nothing else (#952)."""

from __future__ import annotations

from dataclasses import dataclass

import pytest

from brain import dev_constants
from brain.narrative_memory.arc import Arc, ArcMember
from brain.narrative_memory.membership import is_candidate


@dataclass
class FakeHebbian:
    """HebbianView fake — pairwise weight lookup."""

    weights: dict[tuple[str, str], float]

    def weight(self, a: str, b: str) -> float:
        if (a, b) in self.weights:
            return self.weights[(a, b)]
        if (b, a) in self.weights:
            return self.weights[(b, a)]
        return 0.0


def _arc_with_members(member_ids: tuple[str, ...]) -> Arc:
    members = tuple(
        ArcMember(
            memory_id=mid,
            joined_at_iso="2026-05-19T10:00:00+00:00",
            lived_age_at_join=412.0,
            salience_at_join=0.7,
        )
        for mid in member_ids
    )
    return Arc(
        id="arc_test",
        state="open",
        seed_anchor_type="dream",
        seed_anchor_ref="dream_evt_1",
        seed_memory_ids=(member_ids[0],),
        title="test arc",
        opened_at_iso="2026-05-19T10:00:00+00:00",
        lived_age_at_open=412.0,
        last_extended_at_iso="2026-05-19T10:00:00+00:00",
        closed_at_iso=None,
        lived_age_at_close=None,
        members=members,
    )


@dataclass
class FakeMemory:
    id: str


@pytest.mark.parametrize(
    ("weights", "belongs"),
    [
        ({("mem_c", "mem_b"): dev_constants.MEMBER_HEBBIAN_THRESHOLD}, True),
        ({("mem_c", "mem_b"): dev_constants.MEMBER_HEBBIAN_THRESHOLD - 0.01}, False),
        ({("mem_c", "elsewhere"): 10.0}, False),
        ({}, False),
    ],
)
def test_a_memory_belongs_when_it_is_strongly_connected_to_any_member(
    weights: dict[tuple[str, str], float], belongs: bool
) -> None:
    arc = _arc_with_members(("mem_a", "mem_b"))
    assert is_candidate(FakeMemory(id="mem_c"), arc, hebbian=FakeHebbian(weights=weights)) is belongs
