"""Schema tests for the record_monologue tool added in v0.0.26."""
from __future__ import annotations


def test_record_monologue_in_nell_tool_names():
    from brain.tools import NELL_TOOL_NAMES
    assert "record_monologue" in NELL_TOOL_NAMES


def test_record_monologue_schema_built():
    from brain.chat.monologue_capture import MAX_FEED_DIGEST_LEN, MAX_MONOLOGUE_LEN
    from brain.tools.schemas import build_schemas
    schemas = build_schemas("Nell")
    assert "record_monologue" in schemas
    s = schemas["record_monologue"]
    assert s["name"] == "record_monologue"
    params = s["parameters"]
    assert params["type"] == "object"
    # `feed_digest` is not required and has no minimum, so a call whose summary arrived inside the thought is not
    # refused by the MCP library before our handler takes the two apart (#1067)
    assert params["required"] == ["monologue"]
    assert "minLength" not in params["properties"]["feed_digest"]
    assert params["properties"]["monologue"]["type"] == "string"
    assert params["properties"]["monologue"]["maxLength"] == MAX_MONOLOGUE_LEN + 2 * MAX_FEED_DIGEST_LEN
    assert params["properties"]["feed_digest"]["maxLength"] == MAX_FEED_DIGEST_LEN == 400
    # `surface` is an optional boolean (it defaults to true at the handler): a property, not in `required`
    assert params["properties"]["surface"]["type"] == "boolean"
    assert "surface" not in params["required"]


def test_record_monologue_description_includes_persona_name():
    from brain.tools.schemas import build_schemas
    s = build_schemas("Iris")["record_monologue"]
    assert "Iris" in s["description"]
