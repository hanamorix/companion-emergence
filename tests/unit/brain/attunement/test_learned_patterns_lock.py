"""Two writers of the patterns at once lose nothing (#650, #854): pass 2 runs on its own thread, beside the start-up
backfill, and each read-then-write is one transaction. Synthetic tmp persona dirs, no model call.
"""

from __future__ import annotations

import threading
from pathlib import Path

from brain.attunement.schemas import Evidence, PatternCandidate
from brain.attunement.store import BufferTurn, merge_into_learned, read_learned_patterns


def test_two_writers_racing_do_not_lose_an_update(tmp_path: Path) -> None:
    """Many threads each add one evidence to the same pattern: the final count is every one of them."""
    turns = [BufferTurn(id="t1", content="Bob comes back to this")]
    cand = PatternCandidate("tone", "coming-back", "returns to a topic", [Evidence("Bob", "t1")])
    threads = [threading.Thread(target=merge_into_learned, args=(tmp_path, [cand], turns)) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    (pattern,) = read_learned_patterns(tmp_path)
    assert pattern.evidence_count == 8
