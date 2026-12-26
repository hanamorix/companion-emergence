"""#952: a memory with a strong stored connection to an arc's member joins it right away, however new it is. Similar
meaning alone does not count. Soul memories and memories under review stay out.

Through the supervisor's real pass, the real store and the real co-activation weights. Temp persona dirs only.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import brain.forgetting as forgetting
from brain.bridge import model_tier
from brain.memory.hebbian import HebbianMatrix
from brain.memory.store import MemoryStore
from tests.bridge.test_narrative_pass_moments_676 import (  # noqa: F401
    _arcs_pass,
    _dream,
    _members,
    _memory,
    _open,
    ready,
)


def _related(persona_dir: Path, a: str, b: str) -> None:
    hebbian = HebbianMatrix(persona_dir / "hebbian.db")
    try:
        hebbian.strengthen(a, b, delta=10.0)
    finally:
        hebbian.close()


@pytest.fixture
def arc_member(ready: Path) -> str:  # noqa: F811
    """A memory held by the one open arc."""
    seed = _memory(ready, "the harbour at dusk")
    _dream(ready, seed_id=seed, dream_id=_memory(ready, "DREAM: the river ran uphill"))
    _arcs_pass(ready)
    return seed


def test_a_memory_made_a_moment_ago_joins_the_arc_it_belongs_to(ready: Path, arc_member: str) -> None:  # noqa: F811
    fresh, unrelated = _memory(ready, "we went back to the harbour"), _memory(ready, "a tax form")
    _related(ready, fresh, arc_member)
    _arcs_pass(ready)
    (arc,) = _open(ready)
    assert fresh in _members(arc) and unrelated not in _members(arc)


@pytest.mark.no_base_failure(reason="before #952 the 30-day rule kept every new memory out, so this route never showed")
def test_similar_meaning_alone_does_not_make_a_memory_part_of_an_arc(ready: Path, arc_member: str) -> None:  # noqa: F811
    """The embedding model scores any two of her memories as alike, so meaning would put every memory in every arc."""
    fresh = _memory(ready, "we went back to the harbour")
    model_id = model_tier.model_for_tier(model_tier.TIER_EMBEDDING)
    store = MemoryStore(ready / "memories.db")
    try:
        for memory_id in (fresh, arc_member):
            store.write_embedding(memory_id, np.full(8, 0.25, dtype=np.float32), model_id)
    finally:
        store.close()
    _arcs_pass(ready)
    (arc,) = _open(ready)
    assert fresh not in _members(arc)


@pytest.mark.no_base_failure(reason="holds that soul memories and memories under review still stay out")
@pytest.mark.parametrize("kind", ["soul", "under review"])
def test_a_soul_memory_and_one_under_review_still_stay_out(
    ready: Path, arc_member: str, monkeypatch: pytest.MonkeyPatch, kind: str  # noqa: F811
) -> None:
    fresh = _memory(ready, "we went back to the harbour")
    _related(ready, fresh, arc_member)
    held = ({fresh}, set()) if kind == "soul" else (set(), {fresh})
    monkeypatch.setattr(forgetting, "_load_soul_linked_ids", lambda *_a, **_k: held)
    _arcs_pass(ready)
    (arc,) = _open(ready)
    assert fresh not in _members(arc)
