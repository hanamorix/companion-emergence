"""Titles and seeds of an arc opened from a felt-time moment (#676: C9, C11)."""

from __future__ import annotations

import pytest

from brain.dev_constants import ARC_TITLE_MAX_CHARS
from brain.narrative_memory.policy import arc_title, seed_ids_for

_WORDS = "the quiet harbour lamp " * 14  # 322 characters


def test_a_long_label_is_cut_at_a_word_and_ends_in_an_ellipsis() -> None:
    title = arc_title(_WORDS)
    assert len(title) <= ARC_TITLE_MAX_CHARS
    assert title.endswith("…") and not title[:-1].endswith(" ")
    kept = title[:-1]
    assert _WORDS.startswith(kept + " "), "the cut falls between two words"
    assert len(kept) + len(" harbour") >= ARC_TITLE_MAX_CHARS - 1, "and no earlier than it must"


@pytest.mark.parametrize(
    ("label", "title"),
    [
        ("w" * 70, "w" * 59 + "…"),
        ("w" * 60, "w" * 60),
        ("a tea\r\nin the\ngarden\rnow", "a tea in the garden now"),
        ("", ""),
        ("   ", ""),
        (" \n ", ""),
        # the 60th character is a space, so the first 59 already end on a word
        ("ab " * 19 + "cd ef gh", ("ab " * 19 + "cd") + "…"),
        ("x" * 59 + " tail", "x" * 59 + "…"),
        # a leading space is not a word boundary: never a bare ellipsis
        (" " + "w" * 70, " " + "w" * 58 + "…"),
        ("  kept  inner  spaces", "  kept  inner  spaces"),
        # nothing but space before the cut: the first words, never a bare ellipsis
        (" " * 60 + "hello", "hello"),
        ("\n" * 61 + "tea and " + "w" * 60, "tea and…"),
        # a tab or a run of spaces inside the kept part stays, and only a space is a place to cut
        ("two  spaces\tand a tab " + "w" * 60, "two  spaces\tand a tab…"),
    ],
)
def test_title_edges(label: str, title: str) -> None:
    assert arc_title(label) == title


@pytest.mark.parametrize(
    ("moment_type", "row", "seeds"),
    [
        ("dream", {"seed_id": "a", "neighbour_ids": ["b", "c"], "dream_id": "d"}, ("a", "b", "c", "d")),
        ("dream", {"seed_id": "a", "neighbour_ids": ["a", "b", "b"], "dream_id": "a"}, ("a", "b")),
        ("dream", {"seed_id": 7, "neighbour_ids": ["b", None, 3, ""], "dream_id": None}, ("b",)),
        ("dream", {"seed_id": "a", "neighbour_ids": "bc", "dream_id": "d"}, ("a", "d")),
        ("growth", {"evidence_memory_ids": ["g1", "g2"], "memory_id": "other"}, ("g1", "g2")),
        ("growth", {}, ()),
        ("soul", {"related_memory_ids": ["s0", "s1"], "related_memories": ["we sat in the garden"]}, ("s0", "s1")),
        ("soul", {"related_memories": ["we sat in the garden"], "candidate_id": "c"}, ()),
        ("arc", {"seed_memory_ids": ["x"]}, ()),
    ],
)
def test_the_seeds_of_each_moment_type(moment_type: str, row: dict, seeds: tuple[str, ...]) -> None:
    assert seed_ids_for(moment_type, row) == seeds
