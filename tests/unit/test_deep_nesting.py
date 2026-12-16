"""The shared deep-nesting fixture (#838 step 19, ``tests/deep_nesting.py``): what it raises for, what it leaves alone."""

from __future__ import annotations

import json

import pytest

from tests import deep_nesting
from tests.deep_nesting import DEEP_MARKER

deep_is_unloadable = deep_nesting.deep_is_unloadable  # the fixture under test, taken by name

_APPARATUS = pytest.mark.no_base_failure(reason="test apparatus for the fold-in of the deep-nesting tests; no product code is involved")


@_APPARATUS
def test_the_marker_is_a_short_valid_line_the_real_parser_loads():
    assert json.loads(DEEP_MARKER) == [["deep-marker"]]


@_APPARATUS
@pytest.mark.usefixtures("deep_is_unloadable")
@pytest.mark.parametrize(
    "text",
    [DEEP_MARKER, "  " + DEEP_MARKER + "\n", '{"x": ' + DEEP_MARKER + "}", '{"verdict": "new", "x": ' + DEEP_MARKER + ', "y": 1}', "[1, " + DEEP_MARKER + "]"],
    ids=["line", "padded", "in-an-object", "in-an-object-among-keys", "in-a-list"],
)
def test_a_value_that_contains_the_marker_raises_recursion_error(text):
    with pytest.raises(RecursionError):
        json.loads(text)
    with pytest.raises(RecursionError):
        json.loads(text.encode("utf-8"))
    with pytest.raises(RecursionError):
        json.JSONDecoder().raw_decode(text.lstrip())


@_APPARATUS
@pytest.mark.usefixtures("deep_is_unloadable")
def test_a_marker_after_a_complete_first_value_is_not_part_of_it():
    # the real parser stops after the first value: "Extra data", a ValueError, exactly as with a real deep line that comes second
    with pytest.raises(json.JSONDecodeError):
        json.loads('{"a": 1}\n' + DEEP_MARKER)
    assert json.JSONDecoder().raw_decode('{"a": 1} ' + DEEP_MARKER) == ({"a": 1}, 8)


@_APPARATUS
@pytest.mark.usefixtures("deep_is_unloadable")
def test_every_other_text_goes_to_the_real_parser():
    assert json.loads('{"a": [1, 2, {"b": null}]}') == {"a": [1, 2, {"b": None}]}
    with pytest.raises(json.JSONDecodeError):
        json.loads('{"a": ')
    with pytest.raises(json.JSONDecodeError):
        json.loads("[" * 50)  # an unclosed run is the real parser's error, not the marker's
    assert json.loads(json.dumps({"raw": DEEP_MARKER})) == {"raw": DEEP_MARKER}  # a record that embeds the line (escaped) still parses
    assert json.loads(json.dumps([DEEP_MARKER])) == [DEEP_MARKER]


@_APPARATUS
@pytest.mark.usefixtures("deep_is_unloadable")
def test_the_block_finder_meets_the_marker_through_raw_decode():
    from brain.utils.llm_output import find_json_object_block

    text = '{"verdict": "new", "x": ' + DEEP_MARKER + "}"
    assert find_json_object_block(text, prefer_key="verdict") == text  # the parser raised: the balanced fallback


@_APPARATUS
def test_the_patch_is_undone_with_its_monkeypatch():
    real = json.JSONDecoder.raw_decode
    with pytest.MonkeyPatch.context() as mp:
        deep_nesting.install(mp)
        assert json.JSONDecoder.raw_decode is not real
        with pytest.raises(RecursionError):
            json.loads(DEEP_MARKER)
    assert json.JSONDecoder.raw_decode is real
    assert json.loads(DEEP_MARKER) == [["deep-marker"]]
