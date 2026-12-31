"""Recognising a reply that Claude's safety check stopped (#416).

The CLI says so in structured fields (claude 2.1.358): the result frame has ``stop_reason: "refusal"``, and the assistant
frame before it has ``message.stop_details`` with the category, for example ``reasoning_extraction`` when a model declines to
write out its thinking. The provider puts both facts and the model in front of the failure text it raises with
(``refusal=<category>; model=<id>; ``), as it does for a rejected model (``brain.bridge.model_error``); this module reads them
back. The wording of the error is never used: it differs per model and version.
"""

from __future__ import annotations

import re

#: The model declined to write out its thinking.
THINKING = "reasoning_extraction"
_UNNAMED = "unnamed"

_CATEGORY_SHAPE = re.compile(r"[a-z0-9_]{1,40}")
# At the start of the detail, after the stage ("[claude_cli_error] ") and the exit code when there are any: words further on
# can be the model's or the user's.
_TOKEN = re.compile(r"(?:\[\w+\] )?(?:exit -?\d+: )?refusal=([a-z0-9_]{1,40}); (?:model=([^;\s]{1,80}); )?")


def category_in_frame(frame: dict) -> str | None:
    """The refusal category an assistant frame carries, else None. Total: any other shape is None."""
    message = frame.get("message")
    details = message.get("stop_details") if isinstance(message, dict) else None
    found = details.get("category") if isinstance(details, dict) and details.get("type") == "refusal" else None
    return found if isinstance(found, str) and _CATEGORY_SHAPE.fullmatch(found) else None


def token(result: dict, category: str | None, model: str | None) -> str:
    """The prefix for the failure text of a result frame; "" when it is not a refusal."""
    if result.get("stop_reason") != "refusal":
        return ""
    return f"refusal={category or _UNNAMED}; " + (f"model={model}; " if model else "")


def category(detail: str) -> str | None:
    """The refusal category in an exception's text (``unnamed`` when the CLI gave none), None when it is no refusal."""
    found = _TOKEN.match(detail)
    return found[1] if found else None


def model(detail: str) -> str | None:
    """The model that refused, as the CLI was started with it; None when it is no refusal."""
    found = _TOKEN.match(detail)
    return found[2] if found else None


def window_text(detail: str, name: str) -> str | None:
    """What the user reads when a reply was refused; None when ``detail`` is no refusal. ``name`` is the kindled's."""
    from brain.bridge.model_tier import (
        TIER_INTERACTIVE_CHAT,
        choice_for,
        resolve_choice,
        shipped_default,
    )

    why, refused_by = category(detail), model(detail)
    if why is None:
        return None
    where = "in the Connection panel, under Model"
    if why != THINKING or refused_by is None:
        return f"Claude's safety check stopped this reply. Try other words, or choose another model {where}."
    default = shipped_default(TIER_INTERACTIVE_CHAT)
    word = choice_for(refused_by)  # the word the picker shows for it
    shown = word.capitalize() if word else refused_by
    other = "another model" if resolve_choice(refused_by) == default else "Sonnet"
    return (
        f"Claude's safety check stopped this reply. It's not your message: the model {shown} declines the way {name} is "
        f"asked to think. Choose {other} {where}, and send your message again."
    )
