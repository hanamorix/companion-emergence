"""What a voice-edit proposal would replace, and with what (#907).

The one place that answers it: the event that shows the proposal in the app and the accept route both ask here, so what
is shown is what is applied.
"""

from __future__ import annotations

import re
from contextlib import suppress
from pathlib import Path

from brain.chat.voice import read_sound_voice
from brain.health.json_io import iter_jsonl_reversed
from brain.initiate.schemas import AuditRow
from brain.soul.store import SoulStore, VoiceEvolution

# Why an edit can't be applied. The accept route answers with these and the app shows them, so they are plain sentences.
NAMES_NO_PASSAGE = "It doesn't say which existing text it would replace."
NAMES_NO_REPLACEMENT = "It doesn't say what the new text would be."
PASSAGE_NOT_FOUND = "The text it would replace isn't in the voice file."
PASSAGE_REPEATED = "The text it would replace appears more than once in the voice file."
ALREADY_THERE = "The new text is already in the voice file."
APPLIED_WITH_OTHER_TEXT = "It was already applied, with other text."
MAYBE_APPLIED = "An earlier Accept may have applied it already."
VOICE_DAMAGED = "[placeholder] The voice file is damaged."  # wording: owner, end of build
VOICE_UNREADABLE = "[placeholder] The voice file can't be read."  # wording: owner, end of build
NEVER_SHOWN = "It was never shown to you."
ALREADY_REJECTED = "You already rejected it."

# What reading a row with a missing field or one of the wrong type raises.
_BAD_ROW = (KeyError, TypeError, AttributeError)


def why_not_open(row: AuditRow) -> str | None:
    """The reason the proposal in `row` can't be accepted whatever the voice file holds, or None (#926).

    The decision, not the delivery record, says whether it was shown: the event goes out even when the delivery could not be
    written. A "no" counts wherever it stands in the history, because `read` or a chat reply can be recorded after it.
    """
    if row.decision not in ("send_notify", "send_quiet"):
        return NEVER_SHOWN
    return ALREADY_REJECTED if "dismissed" in _states(row) else None


def waiting_proposals(persona_dir: Path) -> list[dict[str, str | None]]:
    """The proposals that were shown and not answered, oldest first, with the event's fields, for an app that has just
    started (#925). Changes no proposal or memory; the voice file is read as the accept route reads it, so both give the same
    reason for a damaged one. An answer can be recorded only in the active audit log, so the yearly archives are left out.

    An edit with a saved evolution was accepted, even when writing that down failed. A row with a field of the wrong type is
    left out by itself."""
    rows = []
    # Backwards: this reader skips a damaged line with one throttled warning that doesn't quote it, and the app asks often.
    for raw in iter_jsonl_reversed(persona_dir / "initiate_audit.jsonl", persona_dir=persona_dir):
        if raw.get("kind") != "voice_edit_proposal":
            continue
        with suppress(*_BAD_ROW):
            row = AuditRow.from_dict(raw)
            if why_not_open(row) is None and "replied_explicit" not in _states(row):
                rows.append(row)
    if not rows:
        return []
    voice = read_sound_voice(persona_dir)
    applied = _evolutions_by_id(persona_dir)
    waiting = []
    for row in reversed(rows):
        if f"ve_{row.audit_id}" in applied:
            continue
        with suppress(*_BAD_ROW):
            old_text, new_text = proposed_texts(row)
            shown = {
                "audit_id": row.audit_id,
                "body": row.tone_rendered,
                "diff": row.diff,
                "old_text": old_text,
                "new_text": new_text,
                "cannot_apply": why_not_applicable(row, voice),
            }
            if isinstance(row.audit_id, str) and all(v is None or isinstance(v, str) for v in shown.values()):
                waiting.append(shown)
    return waiting


def _states(row: AuditRow) -> set[str | None]:
    """Every state recorded for `row`."""
    delivery = row.delivery or {}
    return {delivery.get("current_state"), *(t.get("to") for t in delivery.get("state_transitions") or [])}


def without_blank_edges(text: str) -> str:
    """`text` without the blank lines at its start and end. A line break on only one side of an edit would join two lines."""
    return re.sub(r"\A(?:[ \t]*\n)+|(?:\n[ \t]*)+\Z", "", text.replace("\r\n", "\n"))


def why_not_applicable(row: AuditRow, voice: str | None, with_edits: str | None = None) -> str | None:
    """The reason the edit in `row` can't be made in `voice`, or None when it can. `with_edits` is the user's own new text.
    `voice` None: the voice file is damaged."""
    if voice is None:
        return VOICE_DAMAGED
    old_text, new_text = proposed_texts(row)
    return _refusal(old_text, with_edits or new_text, row.diff, voice)


def _refusal(old_text: str, new_text: str | None, diff: str | None, voice: str, part_of_line: bool = False) -> str | None:
    if not old_text.strip():
        return NAMES_NO_PASSAGE
    # An empty new text removes the passage, unless the model's diff puts text there: then the answer contradicts itself.
    if new_text is None or (not new_text.strip() and (new_text or _adds_text(diff or ""))):
        return NAMES_NO_REPLACEMENT
    at = voice.find(old_text)
    if at == -1:
        return PASSAGE_NOT_FOUND
    if voice.find(old_text, at + 1) != -1:  # not count(): it misses overlapping matches
        return PASSAGE_REPEATED
    # New text around the old that is there already: a second accept after a crash before the evolution was saved, or a
    # proposal for something the file has. Applying it would put the added part in twice.
    if old_text in new_text and new_text in voice:
        return ALREADY_THERE
    # The app shows whole lines. Matching part of one would change a line that has grown since, or that a misread diff names.
    if not part_of_line and f"\n{old_text}\n" not in f"\n{voice}\n":
        return PASSAGE_NOT_FOUND
    return None


def whole_lines(old_text: str, new_text: str | None, diff: str | None, voice: str) -> tuple[str, str | None]:
    """An applicable edit's two texts with the rest of their lines round them; any other edit's as they are. The app shows
    an edit line by line, so part of a line would be shown as something other than what gets applied."""
    if new_text is None or _refusal(old_text, new_text, diff, voice, part_of_line=True) is not None:
        return old_text, new_text
    at = voice.index(old_text)
    before = voice[voice.rfind("\n", 0, at) + 1 : at]
    after = voice[at + len(old_text) :].split("\n", 1)[0]
    new_text = before + new_text + after
    return before + old_text + after, new_text if new_text.strip() else ""  # only spaces left: the edit removes the line


def proposed_texts(row: AuditRow) -> tuple[str, str | None]:
    """The passage the proposal in `row` replaces ("" when it names none), and its replacement (None when it gives none)."""
    if row.old_text is not None:
        return row.old_text, row.new_text
    return _texts_from_diff(row.diff or "")  # a row written before #907, or rewritten by an older brain


def applied_edit(persona_dir: Path, audit_id: str) -> VoiceEvolution | None:
    """The voice evolution saved when this proposal was applied, or None. A store that can't be read raises: then nobody
    knows, and neither accept nor reject may go on.

    The audit state can't answer this: accept writes it before the file, and a retry after a failed file write must go
    through.
    """
    return _evolutions_by_id(persona_dir).get(f"ve_{audit_id}")


def _evolutions_by_id(persona_dir: Path) -> dict[str, VoiceEvolution]:
    store = SoulStore(str(persona_dir / "crystallizations.db"))
    try:
        return {v.id: v for v in store.list_voice_evolution()}
    finally:
        store.close()


def _adds_text(diff: str) -> bool:
    return any(line.startswith("+") and not line.startswith("+++") and line[1:].strip() for line in diff.split("\n"))


def _texts_from_diff(diff: str) -> tuple[str, str]:
    """Read old and new text out of a diff that changes one place; two empty texts when it changes none or several.

    Unchanged lines between the first and the last change belong to both texts. The spaces after a sign can be misread;
    `why_not_applicable` therefore takes these texts only when the old one is whole lines of the voice file.
    """
    lines = diff.replace("\r\n", "\n").split("\n")
    first = next((i for i, line in enumerate(lines) if line.startswith(("-", "+", "@@"))), len(lines))
    # Only a `---` line with a `+++` line right below it, before any change, is the file header: a removed line that itself
    # starts with dashes looks like the first half of one.
    if len(lines) > first + 1 and lines[first].startswith("---") and lines[first + 1].startswith("+++"):
        first += 2

    hunks: list[list[str]] = [[]]
    for line in lines[first:]:
        if line.startswith("@@"):
            hunks.append([])
        elif not line.startswith("\\ "):  # "\ No newline at end of file"
            hunks[-1].append(line)
    changed = [h for h in hunks if any(line.startswith(("-", "+")) for line in h)]
    if len(changed) != 1:
        return "", ""

    marked = [i for i, line in enumerate(changed[0]) if line.startswith(("-", "+"))]
    block = changed[0][marked[0] : marked[-1] + 1]
    # `- text` or the standard `-text`: the space belongs to the sign only when every changed line has it.
    spaced = all(changed[0][i][1:2] in ("", " ") for i in marked)
    old: list[str] = []
    new: list[str] = []
    for line in block:
        if line.startswith(("-", "+")):
            (old if line[0] == "-" else new).append(line[2:] if spaced else line[1:])
        else:
            text = line[2:] if spaced and line.startswith("  ") else line.removeprefix(" ")
            old.append(text)
            new.append(text)
    return "\n".join(old), "\n".join(new)
