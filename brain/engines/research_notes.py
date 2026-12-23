"""Per-interest research notes store — free-form markdown, session-appended.

Spec: docs/source-spec/2026-07-13-research-engine-redesign-design.md §4.2.
"""
from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path

from brain.health import entries
from brain.health.json_io import read_text_result
from brain.utils.atomic_write import save_with_backup_text
from brain.utils.file_lock import file_lock

NOTES_DIR = "research"
_SAFE = re.compile(r"[^A-Za-z0-9._-]")
#: The blocks of a notes file, for its repair (#838 3.10): one per ``## Session <date>`` heading.
_BLOCKS = entries.Blocks(
    (
        entries.Start(
            re.compile(
                entries.loose("## Session ")
                + entries.LOOSE_DIGIT * 4
                + entries.loose("-")
                + entries.LOOSE_DIGIT * 2
                + entries.loose("-")
                + entries.LOOSE_DIGIT * 2
                + rf"[ \t]*(?=\n|{entries.DAMAGE}|$)"
            ),
            sign="##",
            witness=r"\d",
            whole=r"\d{4}-\d{2}-\d{2}",
        ),
    )
)


def read_notes(path: Path, persona_dir: Path) -> str:
    """The text of the notes file at ``path``, a damaged one repaired block by block first. The caller checks that it exists: a
    missing file gets no default written."""
    return read_text_result(path, default=str, persona_dir=persona_dir, entries=_BLOCKS).data


def notes_path(persona_dir: Path, interest_id: str) -> Path:
    safe = _SAFE.sub("_", interest_id) or "_"
    return persona_dir / NOTES_DIR / f"{safe}.md"


def append_session_notes(persona_dir: Path, interest_id: str, notes: str, *, now: datetime) -> None:
    path = notes_path(persona_dir, interest_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    block = f"## Session {now:%Y-%m-%d}\n\n{notes.strip()}\n\n"
    # Read, add one block, replace: under the file's lock so two sessions finishing together
    # cannot drop a block, and through the shared atomic text writer (unique temp, retried
    # replace, fsync) (#477). The writer keeps the chain (`<id>.md.bak1..N`, the notes before this block; #838 spec 7.4).
    # [#838 E4] A restore from it returns the notes as they were before the last block, so one session's block can be lost.
    with file_lock(path):
        existing = read_notes(path, persona_dir) if path.exists() else ""
        save_with_backup_text(path, existing + block, newline="\n", persona_dir=persona_dir)


def read_notes_tail(persona_dir: Path, interest_id: str, *, max_chars: int = 4000) -> str:
    path = notes_path(persona_dir, interest_id)
    if not path.exists():
        return ""
    tail = read_notes(path, persona_dir)[-max_chars:]
    idx = tail.find("## Session")
    if idx > 0:
        tail = tail[idx:]
    return tail.strip()
