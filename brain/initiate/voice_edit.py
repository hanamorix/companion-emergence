"""What a voice-edit proposal would replace, and with what (#907).

The one place that answers it: the event that shows the proposal in the app and the accept route both ask here, so what
is shown is what is applied.
"""

from __future__ import annotations

from brain.initiate.schemas import AuditRow

# Why an edit can't be applied. The accept route answers with these and the app shows them, so they are plain sentences.
NAMES_NO_PASSAGE = "It doesn't say which existing text it would replace."
PASSAGE_NOT_FOUND = "The text it would replace isn't in the voice file."


def why_not_applicable(old_text: str, voice: str) -> str | None:
    """The reason accept would refuse an edit of `old_text` in `voice`, or None when it can be applied."""
    if not old_text.strip():
        return NAMES_NO_PASSAGE
    return None if old_text in voice else PASSAGE_NOT_FOUND


def proposed_texts(row: AuditRow) -> tuple[str, str]:
    """The passage the proposal in `row` replaces, and its replacement. An empty first text: it names no passage."""
    if row.old_text is not None and row.new_text is not None:
        return row.old_text, row.new_text
    return _texts_from_diff(row.diff or "")  # a row written before #907, or rewritten by an older brain


def _texts_from_diff(diff: str) -> tuple[str, str]:
    """Read old and new text out of a diff that changes one place; two empty texts when it changes none or several.

    Unchanged lines between the first and the last change belong to both texts. A misread old text is not in the voice
    file, so the edit is refused rather than applied wrongly.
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
