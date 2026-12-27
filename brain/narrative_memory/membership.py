"""Which memories belong to an arc: those with a strong stored connection to one of its members.

Similar meaning does not count (#952): the embedding model gives any two memories of one persona much the same score, so
no fixed limit on it tells a related memory from an unrelated one.

The duck-typed `HebbianView` keeps this module testable without the real HebbianMatrix.
"""

from __future__ import annotations

from typing import Protocol

from brain import dev_constants
from brain.narrative_memory.arc import Arc


class HebbianView(Protocol):
    def weight(self, a: str, b: str) -> float: ...


class _MemoryLike(Protocol):
    id: str


def is_candidate(memory: _MemoryLike, arc: Arc, *, hebbian: HebbianView) -> bool:
    """Whether `memory` has a connection of at least `MEMBER_HEBBIAN_THRESHOLD` to a member of `arc`."""
    return any(hebbian.weight(memory.id, m.memory_id) >= dev_constants.MEMBER_HEBBIAN_THRESHOLD for m in arc.members)
