"""What a voice-edit proposal would replace, and with what (#907).

The one place that answers it: the event that shows the proposal in the app and the accept route both ask here, so what
is shown is what is applied.
"""

from __future__ import annotations

import re

from brain.initiate.schemas import AuditRow

# Why an edit can't be applied. The accept route answers with these and the app shows them, so they are plain sentences.
NAMES_NO_PASSAGE = "It doesn't say which existing text it would replace."
NAMES_NO_REPLACEMENT = "It doesn't say what the new text would be."
PASSAGE_NOT_FOUND = "The text it would replace isn't in the voice file."
PASSAGE_REPEATED = "The text it would replace appears more than once in the voice file."
ALREADY_THERE = "The new text is already in the voice file."


def without_blank_edges(text: str) -> str:
    """`text` without the blank lines at its start and end. A line break on only one side of an edit would join two lines."""
    return re.sub(r"\A(?:[ \t]*\n)+|(?:\n[ \t]*)+\Z", "", text.replace("\r\n", "\n"))


def why_not_applicable(row: AuditRow, voice: str, with_edits: str | None = None) -> str | None:
    """The reason the edit in `row` can't be made in `voice`, or None when it can. `with_edits` is the user's own new text."""
    old_text, new_text = proposed_texts(row)
    new_text = with_edits or new_text
    if not old_text.strip():
        return NAMES_NO_PASSAGE
    # An empty new text removes the passage, unless the model's diff puts text there: then the answer contradicts itself.
    if new_text is None or (not new_text.strip() and (new_text or _adds_text(row.diff or ""))):
        return NAMES_NO_REPLACEMENT
    at = voice.find(old_text)
    # A diff is about whole lines. Part of one can match by accident when its signs or spaces were misread.
    if at == -1 or (row.old_text is None and f"\n{old_text}\n" not in f"\n{voice}\n"):
        return PASSAGE_NOT_FOUND
    if voice.find(old_text, at + 1) != -1:  # not count(): it misses overlapping matches
        return PASSAGE_REPEATED
    # New text around the old that is there already: a second accept after a crash before the evolution was saved, or a
    # proposal for something the file has. Applying it would put the added part in twice.
    if old_text in new_text and new_text in voice:
        return ALREADY_THERE
    return None


def proposed_texts(row: AuditRow) -> tuple[str, str | None]:
    """The passage the proposal in `row` replaces ("" when it names none), and its replacement (None when it gives none)."""
    if row.old_text is not None:
        return row.old_text, row.new_text
    return _texts_from_diff(row.diff or "")  # a row written before #907, or rewritten by an older brain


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
