"""#135: every companion reads the tool descriptions, so their examples must not come from one companion's own life."""

from __future__ import annotations

import json
import re

from brain.chat.tool_loop import build_tools_list
from brain.tools.schemas import build_schemas


def test_no_tool_description_names_people_from_one_companions_life() -> None:
    as_json = json.dumps(build_tools_list(companion_name="Canary"), ensure_ascii=False)
    read_by_her = re.sub(r"\\[nrt]", " ", as_json)  # an escaped line break would hide the name right after it
    assert re.findall(r"(?i)\b(?:hana|jordan|loopy|henryk|nell|lo_personal)\b", read_by_her) == []


def test_the_approved_examples() -> None:
    schemas = build_schemas("Canary")

    def described(tool: str, field: str) -> str:
        return schemas[tool]["parameters"]["properties"][field]["description"]

    assert described("crystallize_soul", "who_or_what") == (
        "Optional: who or what this is about (e.g. a person's name, 'writing', 'the garden')."
    )
    assert described("add_memory", "domain") == (
        "Domain: 'relationship', 'creative_writing', 'self', 'personal', 'intimacy', 'coding', etc."
    )
    assert "(e.g. 'I searched for the old garden and felt fond when nothing surfaced')" in described(
        "record_monologue", "feed_digest"
    )
