"""Merging learned patterns that mean the same, and the three store fixes (#854). Made-up data, no model call."""
from __future__ import annotations

from pathlib import Path

import pytest

from brain.attunement.schemas import Evidence, PatternCandidate, pattern_id
from brain.attunement.store import (
    BufferTurn,
    mark_addressed,
    merge_into_learned,
    merge_patterns,
    read_learned_patterns,
)

TURNS = [BufferTurn(id="t1", content="Bob says hello"), BufferTurn(id="t2", content="Bob says bye")]


def _cand(key: str, quotes: int = 1) -> PatternCandidate:
    return PatternCandidate("tone", key, f"desc {key}", [Evidence("Bob", "t1")] * quotes)


def _id(key: str) -> str:
    return pattern_id("tone", key)


def _store(persona_dir: Path, *keys: str, day: int = 1, **kwargs) -> None:
    merge_into_learned(persona_dir, [_cand(k) for k in keys], TURNS, now_iso=f"2026-01-0{day}T00:00:00Z", **kwargs)


def _stored(persona_dir: Path) -> dict[str, tuple[int, str]]:
    return {p.canonical_key: (p.evidence_count, p.description) for p in read_learned_patterns(persona_dir)}


def test_merged_pattern_is_one_and_takes_later_sightings(tmp_path: Path) -> None:
    _store(tmp_path, "a")
    _store(tmp_path, "b", day=2)
    _store(tmp_path, "b", day=3)
    mark_addressed(tmp_path, [_id("b")], now_iso="2026-01-04T00:00:00Z")
    assert merge_patterns(tmp_path, _id("b"), _id("a"))  # the earlier one survives, whichever is named first

    (merged,) = read_learned_patterns(tmp_path)
    assert (merged.id, merged.description, merged.evidence_count, merged.maturity) == (_id("a"), "desc a", 3, "forming")
    assert (merged.first_seen_at[:10], merged.last_confirmed_at[:10]) == ("2026-01-01", "2026-01-03")
    assert (merged.last_addressed_at[:10], merged.examples) == ("2026-01-04", ["Bob"] * 3)

    _store(tmp_path, "b", day=5)
    mark_addressed(tmp_path, [_id("b")], now_iso="2026-01-06T00:00:00Z")
    (merged,) = read_learned_patterns(tmp_path)
    assert (merged.evidence_count, merged.description, merged.last_addressed_at[:10]) == (4, "desc a", "2026-01-06")


def test_same_as_and_chains_land_on_the_survivor(tmp_path: Path) -> None:
    _store(tmp_path, "c", "b", "a", "d")
    ungrounded = PatternCandidate("tone", "x", "desc x", [Evidence("never said", "t1")])
    merge_into_learned(tmp_path, [ungrounded], TURNS, same_as={_id("x"): _id("d")})
    _store(tmp_path, "x", same_as={_id("x"): _id("d")})
    assert _stored(tmp_path)["d"] == (2, "desc d")
    assert "x" not in _stored(tmp_path)

    assert merge_patterns(tmp_path, _id("a"), _id("b"))
    assert merge_patterns(tmp_path, _id("b"), _id("c"))
    assert merge_patterns(tmp_path, _id("a"), _id("d"))  # "a" was absorbed: followed to "c"
    _store(tmp_path, "y", same_as={_id("y"): _id("a")})  # judged against "a" before it was absorbed
    _store(tmp_path, "a")
    assert _stored(tmp_path) == {"c": (7, "desc c")}
    assert not merge_patterns(tmp_path, _id("a"), _id("d"))  # one pattern by now
    assert not merge_patterns(tmp_path, _id("c"), "missing")


@pytest.mark.parametrize(
    ("category", "key", "description", "turn_ids"),
    [
        ("tone", " ", "d", ["t1"]),
        ("tone", "k", "", ["t1"]),
        ("relational", "k", "d", ["t1", "t1"]),
    ],
)
def test_candidate_is_rejected(category: str, key: str, description: str, turn_ids: list[str]) -> None:
    with pytest.raises(ValueError):
        PatternCandidate(category, key, description, [Evidence("Bob", t) for t in turn_ids])


def test_a_new_pattern_keeps_at_most_five_examples(tmp_path: Path) -> None:
    merge_into_learned(tmp_path, [_cand("a", quotes=7)], TURNS)
    assert len(read_learned_patterns(tmp_path)[0].examples) == 5
