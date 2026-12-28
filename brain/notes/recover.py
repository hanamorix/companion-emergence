"""brain.notes.recover — write the notes that were lost to a real line break, once (#1058)."""
from __future__ import annotations

import re
from pathlib import Path

from brain.health.json_io import Recovery, iter_jsonl
from brain.health.log_rotation import archive_path
from brain.health.parse_failures import ARCHIVE_KEEP, PARSE_FAILURE_LOG
from brain.notes.compose import parse_note
from brain.notes.write import commit_note, note_file
from brain.persona_config import PersonaConfig
from brain.utils.file_lock import file_lock
from brain.utils.file_ops import list_dir, make_dirs, read_bytes_stat, stat_path
from brain.utils.time import lenient_utc


def recover_lost_notes(persona_dir: Path) -> None:
    """Write each kept "notes" reply that reads now, dated the day it was lost. Nothing while notes are off.

    Raises when a note could not be written, so that it is tried again."""
    config = PersonaConfig.load(persona_dir / "persona_config.json")
    if not (config.notes_enabled and config.notes_folder):
        return
    folder = Path(config.notes_folder)
    log = persona_dir / PARSE_FAILURE_LOG
    with file_lock(log):  # no rotation between the reads
        rows = [row for n in range(ARCHIVE_KEEP, 0, -1) for row in iter_jsonl(archive_path(log, n))]
        rows += iter_jsonl(log, recover=Recovery.RAISE)
    audit = iter_jsonl(persona_dir / "notes_audit.jsonl", recover=Recovery.RAISE)
    written = [Path(str(row.get("path"))).name for row in audit if row.get("ok")]
    for row in rows:
        lost = lenient_utc(row.get("ts"))
        if row.get("site") != "notes" or lost is None:
            continue
        try:
            note = parse_note(str(row.get("raw")))
        except ValueError:
            continue  # cut at the log's length limit, or no note: never part of one
        base, text = note_file(note, lost)
        name = re.compile(re.escape(base) + r"(-\d+)?\.md")
        # Accepted (#1058): a file written without its audit row (killed in between, or the row could not be written) that
        # the user then removes or edits is written once more.
        if any(map(name.fullmatch, written)) or any(
            name.fullmatch(entry)
            and (found := stat_path(folder / entry)) is not None
            and found.is_file
            and read_bytes_stat(folder / entry)[0].replace(b"\r", b"") == text.encode().replace(b"\r", b"")
            for entry in list_dir(folder)
        ):
            continue
        make_dirs(folder)
        path = commit_note(persona_dir, folder, note, now=lost)
        if path is None:
            raise RuntimeError(f"a recovered note could not be written into {folder}")
        written.append(Path(path).name)
