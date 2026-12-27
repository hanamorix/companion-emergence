"""The patterns database: repeats, merges, folded entries, a damaged file (#854). Made-up data, no model call."""
from __future__ import annotations

from pathlib import Path

import pytest

from brain.attunement.crystallise import check_crystallisations
from brain.attunement.schemas import Evidence, PatternCandidate, pattern_id
from brain.attunement.store import (
    BufferTurn,
    mark_addressed,
    merge_into_learned,
    merge_patterns,
    patterns_db,
    patterns_db_path,
    read_learned_patterns,
)
from brain.health.walker import walk_persona

TURNS = [BufferTurn(id="t1", content="Bob says hello"), BufferTurn(id="t2", content="Bob says bye")]


def _cand(key: str, *quotes: str, description: str = "") -> PatternCandidate:
    evidence = [Evidence(q, "t1") for q in quotes or ("Bob",)]
    return PatternCandidate("tone", key, description or f"desc {key}", evidence)


def _id(key: str) -> str:
    return pattern_id("tone", key)


def _store(persona_dir: Path, *keys: str, day: int = 1) -> None:
    merge_into_learned(persona_dir, [_cand(k) for k in keys], TURNS, now_iso=f"2026-01-0{day}T00:00:00Z")


def _stored(persona_dir: Path) -> dict[str, tuple[int, str]]:
    return {p.canonical_key: (p.evidence_count, p.description) for p in read_learned_patterns(persona_dir)}


def _rows(persona_dir: Path, columns: str) -> list[tuple]:
    with patterns_db(persona_dir) as conn:
        return [tuple(r) for r in conn.execute(f"SELECT {columns} FROM patterns ORDER BY rowid")]


def test_a_repeat_writes_no_copy_and_no_quote_twice(tmp_path: Path) -> None:
    merge_into_learned(tmp_path, [_cand("a", "Bob", "Bob", "says")], TURNS)
    more = ["hello", "Bob says", "says hello", "Bob says hello", "ob say", "ys hel"]
    merge_into_learned(tmp_path, [_cand("a", "says", *more, description="newer")], TURNS)

    (pattern,) = read_learned_patterns(tmp_path)
    assert (pattern.evidence_count, pattern.description) == (2, "desc a")  # the entry's own stays
    assert pattern.examples == ["Bob", "says", *more]  # each once, no cap
    assert _rows(tmp_path, "first_description") == [("desc a",)]


def test_merged_pattern_is_one_and_takes_later_sightings(tmp_path: Path) -> None:
    _store(tmp_path, "a")
    _store(tmp_path, "b", day=2)
    _store(tmp_path, "b", day=3)
    mark_addressed(tmp_path, [_id("b")], now_iso="2026-01-04T00:00:00Z")
    assert merge_patterns(tmp_path, _id("b"), _id("a"))  # the earlier one survives, whichever is named first

    (merged,) = read_learned_patterns(tmp_path)
    assert (merged.id, merged.description, merged.evidence_count, merged.maturity) == (_id("a"), "desc a", 3, "forming")
    assert (merged.first_seen_at[:10], merged.last_confirmed_at[:10]) == ("2026-01-01", "2026-01-03")
    assert (merged.last_addressed_at[:10], merged.examples) == ("2026-01-04", ["Bob"])

    _store(tmp_path, "b", day=5)
    mark_addressed(tmp_path, [_id("b")], now_iso="2026-01-06T00:00:00Z")
    (merged,) = read_learned_patterns(tmp_path)
    assert (merged.evidence_count, merged.description, merged.last_addressed_at[:10]) == (4, "desc a", "2026-01-06")
    assert _rows(tmp_path, "merged_into, description") == [(None, "desc a"), (_id("a"), "desc b")]


def test_chains_land_on_the_survivor_and_folded_rows_are_left_alone(tmp_path: Path) -> None:
    _store(tmp_path, "c", "b", "a", "d")
    assert merge_patterns(tmp_path, _id("a"), _id("b"))
    assert merge_patterns(tmp_path, _id("b"), _id("c"))
    assert merge_patterns(tmp_path, _id("a"), _id("d"))  # "a" was absorbed: followed to "c"
    _store(tmp_path, "a")
    assert _stored(tmp_path) == {"c": (5, "desc c")}
    assert not merge_patterns(tmp_path, _id("a"), _id("d"))  # one pattern by now
    assert not merge_patterns(tmp_path, _id("c"), "missing")

    with patterns_db(tmp_path, write=True) as conn:  # every row looks "known" and new to the feed
        conn.execute("UPDATE patterns SET maturity = 'known'")
    (event,) = check_crystallisations(tmp_path, now_iso="2026-02-01T00:00:00Z")
    assert (event.pattern_id, event.description) == (_id("c"), "desc c")
    assert check_crystallisations(tmp_path, now_iso="2026-02-02T00:00:00Z") == []


@pytest.mark.parametrize(
    "call",
    [
        pytest.param(read_learned_patterns, id="read"),
        pytest.param(lambda d: _store(d, "a"), id="store"),
        pytest.param(lambda d: mark_addressed(d, ["x"]), id="addressed"),
        pytest.param(lambda d: check_crystallisations(d, now_iso="2026-01-01T00:00:00Z"), id="crystallise"),
    ],
)
def test_a_damaged_database_is_an_os_error_and_a_health_finding(tmp_path: Path, call) -> None:
    _store(tmp_path, "a")
    patterns_db_path(tmp_path).write_bytes(b"not a database, " * 64)

    with pytest.raises(OSError):
        call(tmp_path)
    assert [a.file for a in walk_persona(tmp_path)] == ["attunement/patterns.db"]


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
