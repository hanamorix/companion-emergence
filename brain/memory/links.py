"""Links by meaning (#960): the memories most like one memory, and the links to them.

The consolidation gate links each new memory; a dream about a memory without links finds some here. The vectors already
exist (embed-on-write, idle backfill), so nothing is embedded: a memory without a vector has nothing alike yet.
"""

from __future__ import annotations

from collections.abc import Collection, Iterable

import numpy as np

from brain.dev_constants import ALIKE_LINK_COUNT, ALIKE_LINK_MAX_PER_MEMORY, ALIKE_LINK_WEIGHT
from brain.memory.embedding_matrix import build_embedding_matrix
from brain.memory.hebbian import HebbianMatrix
from brain.memory.store import Memory, MemoryStore

# A dream about a loss must not weave in other memories, and what a peer said must not turn up in a dream as her own.
_LEFT_ALONE = frozenset({"grief_event", "kindled_peer"})


def _linkable(memory: Memory | None) -> bool:
    """Active, not fading, and not of a type that is left alone."""
    return memory is not None and memory.active and memory.state == "active" and memory.memory_type not in _LEFT_ALONE


def most_alike(
    store: MemoryStore, hebbian: HebbianMatrix, memory_id: str, *, exclude_types: Collection[str] = ()
) -> list[Memory]:
    """The few memories closest in meaning to `memory_id`, closest first; a memory that has its fill of links is passed over.

    No similarity floor: a cosine value means something else under each embedding model, so only the order is used.
    """
    if not _linkable(store.get(memory_id, bump=False)):
        return []
    # Others of its batch may have linked to it already.
    wanted = min(ALIKE_LINK_COUNT, ALIKE_LINK_MAX_PER_MEMORY - len(hebbian.neighbors(memory_id)))
    ids, unit = build_embedding_matrix(store.db_path).stacked()
    if memory_id not in ids or wanted <= 0:
        return []
    found: list[Memory] = []
    # One read of all types: thousands of near rows may be left out, too many to read one by one.
    types = store.active_state_memory_types(0)[0] if exclude_types else {}
    for i in np.argsort(-(unit @ unit[ids.index(memory_id)])):
        if ids[i] == memory_id or types.get(ids[i]) in exclude_types:
            continue
        if len(hebbian.neighbors(ids[i])) >= ALIKE_LINK_MAX_PER_MEMORY:
            continue
        memory = store.get(ids[i], bump=False)
        if memory is not None and _linkable(memory):
            found.append(memory)
            if len(found) == wanted:
                break
    return found


def link(store: MemoryStore, hebbian: HebbianMatrix, memory_id: str, others: Iterable[Memory]) -> int:
    """Link `memory_id` to each of `others` still there; a link that exists keeps its weight. Returns how many are new.

    Read again here: a dream chose them before its model call, and a memory can fade or go while that runs."""
    if not _linkable(store.get(memory_id, bump=False)):
        return 0
    present = [other.id for other in others if _linkable(store.get(other.id, bump=False))]
    return sum(hebbian.ensure_edge(memory_id, other_id, ALIKE_LINK_WEIGHT) for other_id in present)
