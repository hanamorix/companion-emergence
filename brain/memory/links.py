"""Links by meaning (#960): the memories most like one memory, and the links to them.

The consolidation gate links each new memory; a dream about a memory without links finds some here. The vectors already
exist (embed-on-write, idle backfill), so nothing is embedded: a memory without a vector has nothing alike yet.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np

from brain.dev_constants import ALIKE_LINK_COUNT, ALIKE_LINK_MAX_PER_MEMORY, ALIKE_LINK_WEIGHT
from brain.memory.embedding_matrix import build_embedding_matrix
from brain.memory.hebbian import HebbianMatrix
from brain.memory.store import Memory, MemoryStore


def _linkable(memory: Memory | None) -> bool:
    """Active and not fading. A loss is left alone: a dream about it must not weave in other memories."""
    return memory is not None and memory.active and memory.state == "active" and memory.memory_type != "grief_event"


def most_alike(store: MemoryStore, hebbian: HebbianMatrix, memory_id: str) -> list[Memory]:
    """The few memories closest in meaning to `memory_id`, closest first; a memory that has its fill of links is passed over.

    No similarity floor: a cosine value means something else under each embedding model, so only the order is used.
    """
    if not _linkable(store.get(memory_id, bump=False)):
        return []
    ids, unit = build_embedding_matrix(store.db_path).stacked()
    if memory_id not in ids:
        return []
    found: list[Memory] = []
    for i in np.argsort(-(unit @ unit[ids.index(memory_id)])):
        if ids[i] == memory_id or len(hebbian.neighbors(ids[i])) >= ALIKE_LINK_MAX_PER_MEMORY:
            continue
        memory = store.get(ids[i], bump=False)
        if memory is not None and _linkable(memory):
            found.append(memory)
            if len(found) == ALIKE_LINK_COUNT:
                break
    return found


def link(hebbian: HebbianMatrix, memory_id: str, others: Iterable[Memory]) -> int:
    """Link `memory_id` to each of `others`; a link that exists keeps its weight. Returns how many are new."""
    return sum(hebbian.ensure_edge(memory_id, other.id, ALIKE_LINK_WEIGHT) for other in others)
