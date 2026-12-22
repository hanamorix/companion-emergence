"""Per-interest research notes store — free-form markdown, session-appended.

Spec: docs/source-spec/2026-07-13-research-engine-redesign-design.md §4.2.
"""
from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path

from brain.health.report import reporting_io_fault
from brain.utils.atomic_write import save_with_backup_text
from brain.utils.file_lock import file_lock

NOTES_DIR = "research"
_SAFE = re.compile(r"[^A-Za-z0-9._-]")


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
        with reporting_io_fault(persona_dir, path):
            existing = path.read_text(encoding="utf-8") if path.exists() else ""
        save_with_backup_text(path, existing + block, newline="\n", persona_dir=persona_dir)


def read_notes_tail(persona_dir: Path, interest_id: str, *, max_chars: int = 4000) -> str:
    path = notes_path(persona_dir, interest_id)
    if not path.exists():
        return ""
    with reporting_io_fault(persona_dir, path):
        text = path.read_text(encoding="utf-8")
    tail = text[-max_chars:]
    idx = tail.find("## Session")
    if idx > 0:
        tail = tail[idx:]
    return tail.strip()
