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
from brain.update_errors import IndependentUpdateError
from brain.utils.file_lock import file_lock
from brain.utils.file_ops import list_dir, read_bytes_stat, stat_path
from brain.utils.time import lenient_utc


def recover_lost_notes(persona_dir: Path) -> None:
    """Every failure is an ``IndependentUpdateError`` whose words hold no title and no error text."""
    folder = failed = None
    try:
        config = PersonaConfig.load(persona_dir / "persona_config.json", persona_dir=persona_dir)
        if not (config.notes_enabled and config.notes_folder):
            return
        folder = Path(config.notes_folder)
        log = persona_dir / PARSE_FAILURE_LOG
        rows: list[dict] = []
        with file_lock(log):  # no rotation between the reads
            for part in [*(archive_path(log, n) for n in range(ARCHIVE_KEEP, 0, -1)), log]:
                try:
                    rows.extend(iter_jsonl(part, recover=Recovery.RAISE, persona_dir=persona_dir))
                except OSError as exc:  # json-io: ok -- #838 2.3, what was read is still written and the recovery then fails
                    failed = exc
        audit = iter_jsonl(persona_dir / "notes_audit.jsonl", recover=Recovery.RAISE, persona_dir=persona_dir)
        written = [Path(str(row.get("path"))).name for row in audit if row.get("ok")]
        for row in rows:
            try:
                lost = lenient_utc(row.get("ts"))
                if row.get("site") != "notes" or lost is None:
                    continue
                raw = str(row.get("raw"))
                # A cut reply can hold a draft that reads, and the final note cannot be told from it. So a finished note
                # followed by cut chatter is lost too.
                if (row.get("raw_len") or 0) > len(raw):
                    continue
                try:
                    note = parse_note(raw)
                except ValueError:
                    continue
                base, text = note_file(note, lost)
                name = re.compile(re.escape(base) + r"(-\d+)?\.md")
                # Accepted (#1058): two lost notes with one date and title count as one. A file written without its audit
                # row that the user then removes or edits is written once more.
                if any(map(name.fullmatch, written)) or any(
                    name.fullmatch(entry)
                    and (found := stat_path(folder / entry)) is not None
                    and found.is_file
                    and read_bytes_stat(folder / entry)[0].replace(b"\r", b"") == text.encode().replace(b"\r", b"")
                    for entry in list_dir(folder)
                ):
                    continue
                # A folder that is missing is refused here, not made. Each run then adds one refused row per lost note
                # to notes_audit.jsonl (accepted).
                path = commit_note(persona_dir, folder, note, now=lost)
                if path is None:
                    raise IndependentUpdateError("a note could not be written and notes_audit.jsonl says why")
                written.append(Path(path).name)
            except Exception as exc:  # noqa: BLE001 - one note that fails does not stop the ones after it
                failed = exc
        if failed:
            if (there := stat_path(folder)) is None or not there.is_dir:
                raise IndependentUpdateError("the notes folder is not there") from failed
            raise failed
    except Exception as exc:  # noqa: BLE001 - this update converts no file, so no later one depends on it
        ours = isinstance(exc, IndependentUpdateError)
        why = str(exc) if ours else f"{type(exc).__name__}, errno {getattr(exc.__cause__ or exc, 'errno', None)}"
        raise IndependentUpdateError(why) from exc
