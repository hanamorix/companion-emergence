"""Forward-compat of the learned patterns across versions."""
from pathlib import Path

from brain.attunement.schemas import Evidence, PatternCandidate, pattern_id
from brain.attunement.store import (
    BufferTurn,
    merge_into_learned,
    patterns_db,
    read_learned_patterns,
)


def test_unknown_category_row_skipped_and_not_overwritten(tmp_path: Path):
    """A row with a category this reader doesn't know is skipped, and a sighting of its id leaves its counts."""
    pid = pattern_id("tone", "warm")
    turns = [BufferTurn(id="t1", content="hi")]
    cand = PatternCandidate("tone", "warm", "warm", [Evidence("hi", "t1")])
    merge_into_learned(tmp_path, [cand], turns)
    with patterns_db(tmp_path, write=True) as conn:
        conn.execute("UPDATE patterns SET category = 'future_category', evidence_count = 7 WHERE id = ?", (pid,))

    assert read_learned_patterns(tmp_path) == []
    merge_into_learned(tmp_path, [cand], turns)
    with patterns_db(tmp_path) as conn:
        assert [tuple(r) for r in conn.execute("SELECT category, evidence_count FROM patterns")] == [
            ("future_category", 7)
        ]
