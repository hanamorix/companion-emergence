"""brain.tools — brain-query tools for the chat engine (SP-3).

Public surface:
    SCHEMAS           — JSON schemas keyed by tool name
    LOVE_TYPES        — enum of crystallization love-types
    NELL_TOOL_NAMES   — canonical ordered tuple of registered tools
    dispatch          — dispatch(name, arguments, *, store, hebbian, persona_dir) -> dict
    ToolDispatchError — raised on dispatch failures

OG reference: NellBrain/nell_tools.py (841 lines, 9 impls + SCHEMAS).
Master ref §6 SP-3.
"""

from brain.tools.dispatch import ToolDispatchError, dispatch
from brain.tools.schemas import ADD_NAME_TOOL_NAME, LOVE_TYPES, REMOVE_NAME_TOOL_NAME, SCHEMAS

# Canonical tool list, in the order the LLM should see them.
# Ported verbatim from OG NELL_TOOLS (nell_bridge.py:172-185).
NELL_TOOL_NAMES: tuple[str, ...] = (
    "get_emotional_state",
    "get_soul",
    "get_personality",
    "get_body_state",
    "boot",
    "search_memories",
    "read_full_memory",
    "add_journal",
    "add_memory",
    ADD_NAME_TOOL_NAME,
    REMOVE_NAME_TOOL_NAME,
    "crystallize_soul",
    "save_work",
    "list_works",
    "search_works",
    "read_work",
    "felt_time_now",
    "pressure_since",
    "recall_forgotten",
    "list_open_arcs",
    "recall_arc",
    "record_monologue",
    "recall_monologue",
    "read_file",
    "list_directory",
    "reach_for_capability",
    "reconcile_self_read",
    "propose_write",
    "surface_makings",
    "compact_history",
)

#: The tools of her private thoughts. A model that declines to write out its thinking gets neither (#416).
MONOLOGUE_TOOLS: tuple[str, ...] = ("record_monologue", "recall_monologue")

__all__ = [
    "SCHEMAS",
    "LOVE_TYPES",
    "MONOLOGUE_TOOLS",
    "NELL_TOOL_NAMES",
    "dispatch",
    "ToolDispatchError",
]
