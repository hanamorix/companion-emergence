"""The derived tool inventory — what she has, straight from the registry.

Spec: docs/source-spec/2026-07-14-generated-tool-inventory-design.md

The toolset used to be hand-written prose in each persona's voice.md, so it
rotted: the packaged template lost 14 of 27 tools across ~28 versions, and a
template fix reaches no existing persona (voice.md is copied once at creation).
Deriving it from NELL_TOOL_NAMES makes the drift structurally impossible and
fixes every persona at once, with no migration and no edit to anyone's file.

This block is FROZEN-PREFIX text: a pure function of the registry + the
companion name, both constant within a session. Never fold per-turn state in —
see test_inventory_is_byte_stable.
"""

from __future__ import annotations

import re

from brain import prompt_strings
from brain.tools import MONOLOGUE_TOOLS, NELL_TOOL_NAMES
from brain.tools.naming import fill_tool_prefix
from brain.tools.schemas import build_schemas

# Text externalized to prompt_strings.toml [chat.tool_inventory] (issue #129 stage 2a).
_HEADER = prompt_strings.register("chat.tool_inventory.header")

_REACH_VALVE = prompt_strings.register("chat.tool_inventory.reach_valve")


# A sentence is only short by convention, and some of these aren't: felt_time_now
# opens with 398 chars of colon-and-parenthesis before it ever reaches a `. `, so
# "first sentence" bought no economy at all for the one tool that needed it most.
# 120 leaves the median (76) untouched and truncates 4 of 27.
_MAX_GLOSS_CHARS = 120


def _gloss(description: str) -> str:
    """First sentence of a schema description, bounded to one line.

    Not the whole thing: recruited tools already carry their full schema, so the
    inventory's unique job is the tools NOT recruited this turn — name plus
    enough to know it is worth reaching for.
    """
    first = re.split(r"(?<=\.)\s+(?=[A-Z])", description.strip())[0].strip()
    first = first.rstrip(".")
    if len(first) > _MAX_GLOSS_CHARS:
        # Cut on a word: mid-word reads as a typo, and an unmarked cut reads as
        # a complete thought that isn't one. The ellipsis says "there is more".
        first = first[:_MAX_GLOSS_CHARS].rsplit(" ", 1)[0].rstrip(" ,;:—-") + "…"
    return first


def build_tool_inventory(companion_name: str, *, tool_prefix: str = "", thoughts: bool = True) -> str:
    """Render every registered tool as `name` — gloss, plus the reach valve, each tool called by
    ``tool_prefix`` + its name (brain.tools.naming). ``thoughts=False`` leaves out the monologue tools, which that
    model does not get (#416)."""
    schemas = build_schemas(companion_name, tool_prefix=tool_prefix)
    lines: list[str] = []
    for name in NELL_TOOL_NAMES:
        if not thoughts and name in MONOLOGUE_TOOLS:
            continue
        schema = schemas.get(name)
        if schema is None:
            # Fail soft: an unregistered-but-named tool is a bug, but the prompt
            # is not the place to raise it.
            lines.append(f"- `{tool_prefix}{name}`")
            continue
        lines.append(f"- `{tool_prefix}{name}` — {_gloss(schema.get('description', ''))}")
    return "\n\n".join([_HEADER, "\n".join(lines), fill_tool_prefix(_REACH_VALVE, tool_prefix)])
