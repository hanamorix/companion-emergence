"""Count replies that carry a piece of the prompt's own scaffolding (#381).

A reply is stored exactly as the model returned it (#227), but the only copy of the raw text is the chat buffer, which goes when
the session ends, so how often a leak happens could never be worked out later. ``respond()`` calls ``record`` when it stores a
turn: one row per kind of leak found, in the parse-failure log, with the reply's length and none of its text. Reader: ``/health``'s
``parse_failures_24h``, under ``reply_leak:<kind>``. Nothing here changes a reply: the filter that did was reverted (#227).

The kinds:

* ``eos_tail``: the reply ends in the model's stop token, ``</s>``.
* ``json_wrapper_tail``: it ends in ``", "ts": "<time>"}``, the end of the JSON object history lines once were.
* ``role_label_line``: a line starts with ``User:``, ``Human:`` or ``Assistant:`` (the provider's own pattern).
* ``history_echo``: a line has the shape of a history line, ``<time> <who>: <text>``, with a name such a line can carry.

Precision comes before recall: a code block, and anything the person's own message contains, is not looked at. A line that starts
with any other name (``Mara: hello``) is dialogue and not counted. Two harmless replies are counted all the same: dialogue whose
speaker is called ``User``, ``Human`` or ``Assistant``, and a reply that means to end in ``</s>`` (an answer about stop tokens).
"""

from __future__ import annotations

import logging
import re
from pathlib import Path

from brain.bridge.provider import _ROLE_LEAK_PATTERN, _narrative_name
from brain.health.parse_failures import record_parse_failure
from brain.utils.log_throttle import warn_throttled

logger = logging.getLogger(__name__)

_EOS = "</s>"
_FENCES = ("```", "~~~")
_TAIL_CHARS = 200  # the tail checks look at this much, so their cost does not grow with the reply
_TS_TAIL = re.compile(r'"ts"\s*:\s*"\d{4}-\d{2}-\d{2}T[0-9:.+Z-]*"?\s*\}?')
# The time and name of a history line (`provider._claude_context_lines`); a name is at most 40 characters there.
_HISTORY_HEAD = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2} ([^:]{1,40}): ")


def _outside_code_blocks(text: str) -> list[str]:
    """The lines of ``text``, each fenced block replaced by its fence mark (an unclosed one runs to the end)."""
    lines: list[str] = []
    fence = ""
    for line in text.split("\n"):
        start = line.lstrip()
        mark = start[:3]
        if fence:
            if mark == fence:
                fence = ""
        elif mark in _FENCES and mark not in start[3:]:
            fence = mark
            lines.append(mark)
        else:
            lines.append(line)
    return lines


def _tail_kinds(text: str, user_text: str) -> list[str]:
    kinds = []
    end = text[-_TAIL_CHARS:].rstrip()
    # `<s>old</s>` is struck-out HTML: the stop token closes nothing.
    if end.endswith(_EOS) and _EOS not in user_text and text.count(_EOS) > text.count("<s>"):
        kinds.append("eos_tail")
    while end.endswith(_EOS):
        end = end[: -len(_EOS)].rstrip()
    at = end.rfind('"ts"')
    if at > 0 and _TS_TAIL.fullmatch(end, at) and end[at:] not in user_text:
        before = end[:at].rstrip()
        # A whole JSON object in the reply opens the brace it closes; the leaked tail does not.
        unopened = text.count("}") - text.count("{")
        if before.endswith(",") and before[:-1].rstrip().endswith('"') and unopened >= end.endswith("}"):
            kinds.append("json_wrapper_tail")
    return kinds


def leak_kinds(persona_dir: Path, reply: str, *, user_text: str) -> list[str]:
    """The kinds of leak ``reply`` shows, each at most once.

    Linear in the reply's length, except that each label or history line is looked for in ``user_text``: a reply that quotes
    many of the person's own such lines costs those lines times the length of the message."""
    lines = _outside_code_blocks(reply)
    text = "\n".join(lines)
    kinds = _tail_kinds(text, user_text)

    prose = f"\n{text}\n"  # the pattern wants the line break before a label
    for label in _ROLE_LEAK_PATTERN.finditer(prose):
        if prose[label.start() + 1 : prose.find("\n", label.end() - 1)].strip() not in user_text:
            kinds.append("role_label_line")
            break

    heads = [(m[1], line.strip()) for line in lines if (m := _HISTORY_HEAD.match(line))]
    if heads:
        from brain.chat.prompt import _load_user_name

        speakers = {
            name.casefold() for name in ("you", "User", _narrative_name(_load_user_name(persona_dir)), persona_dir.name) if name
        }
        if any(who.casefold() in speakers and line not in user_text for who, line in heads):
            kinds.append("history_echo")
    return kinds


def record(persona_dir: Path, reply: str, *, user_text: str) -> None:
    """Record one row per kind of leak in ``reply``. Never raises: a count must not cost the turn."""
    try:
        for kind in leak_kinds(persona_dir, reply, user_text=user_text):
            record_parse_failure(
                persona_dir,
                site=f"reply_leak:{kind}",
                raw=reply,
                error="scaffold in reply",
                keep_raw=False,
                what="reply carries prompt scaffolding",
            )
    except Exception as exc:  # noqa: BLE001 -- see the docstring
        warn_throttled(logger, "reply_leaks", "could not check a reply for leaked scaffolding", exc_message=False)
        # Counted too (#956): without a row, a check that is broken looks in ``/health`` like one that finds nothing.
        record_parse_failure(
            persona_dir,
            site="reply_leak:check_failed",
            raw=reply,
            error=type(exc).__name__,
            keep_raw=False,
            what="reply could not be checked for prompt scaffolding",
        )
