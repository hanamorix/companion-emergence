"""Tests for brain.utils.llm_output."""

from __future__ import annotations

import pytest

from brain.utils.llm_output import extract_json_object


def test_extract_json_object_pure_json():
    raw = '{"score": 0.7}'
    assert extract_json_object(raw) == '{"score": 0.7}'


def test_extract_json_object_with_prose():
    raw = 'Here you go:\n{"score": 0.7}\nThanks.'
    assert extract_json_object(raw) == '{"score": 0.7}'


def test_extract_json_object_with_fence():
    raw = 'Result:\n```json\n{"score": 0.7}\n```\nDone.'
    assert extract_json_object(raw) == '{"score": 0.7}'


def test_extract_json_object_with_fence_no_lang():
    raw = '```\n{"score": 0.7}\n```'
    assert extract_json_object(raw) == '{"score": 0.7}'


def test_extract_json_object_raises_when_no_json():
    with pytest.raises(ValueError):
        extract_json_object("no JSON here at all")


def test_loads_json_object_prefers_the_whole_reply_over_a_fenced_fragment():
    """#364 review: a valid reply whose string value holds a fenced {} is the reply itself."""
    from brain.utils.llm_output import loads_json_object

    raw = '{"decision": "send_quiet", "reasoning": "```\\n{}\\n```"}'
    assert loads_json_object(raw)["decision"] == "send_quiet"


def test_loads_json_object_falls_back_to_the_tolerant_extract():
    from brain.utils.llm_output import loads_json_object

    assert loads_json_object('Sure:\n```json\n{"a": 1}\n```') == {"a": 1}


def test_loads_json_object_rejects_a_non_object():
    import pytest

    from brain.utils.llm_output import loads_json_object

    with pytest.raises(ValueError):
        loads_json_object("[1, 2]")


def test_two_halves_of_an_emoji_side_by_side_are_one_emoji():
    from brain.utils.llm_output import whole_text

    assert whole_text("a \ud83c" + "\udf0a \udf0a\ud83c") == "a \U0001f30a ??"


def test_loads_json_object_reads_half_an_emoji_as_a_question_mark_at_any_depth():
    """#1001. Everything else, a whole emoji and a number too, stays as the model wrote it."""
    from brain.utils.llm_output import loads_json_object

    raw = r'{"a \ud83d": [{"b": "x \ud83d"}, "\ud83d\ude00 \u00e9"], "n": 1.5, "t": true, "z": null}'
    assert loads_json_object(raw) == {"a ?": [{"b": "x ?"}, "\U0001f600 é"], "n": 1.5, "t": True, "z": None}


@pytest.mark.parametrize("depth", [3_000, 100_000])
def test_loads_json_object_refuses_an_answer_nested_too_deep_as_a_bad_answer(depth: int):
    """Callers catch ValueError; a RecursionError would end their whole tick (#1001).

    Which step gives up differs: at 3,000 our own walk on a Mac, but json.loads on Windows; at 100,000 json.loads everywhere.
    """
    from brain.utils.llm_output import loads_json_object

    with pytest.raises(ValueError):
        loads_json_object('{"a": ' + "[" * depth + "]" * depth + "}")
