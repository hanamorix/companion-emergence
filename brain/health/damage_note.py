"""The damage note of a persona folder, and which databases it is about (#838 spec 8.5).

The note names the damaged database or databases, the time and the finder. While it exists no database of the folder opens
through the shared open (``brain.utils.sqlite_open``). The finder writes it once (``brain.bridge.stop_everything``); only the
repair process changes or removes it after that.
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

from brain import dev_constants
from brain.health.json_io import Recovery, read_json, write_json
from brain.utils.file_lock import file_lock
from brain.utils.file_ops import stat_path
from brain.utils.sqlite_open import PAIR_DATABASES
from brain.utils.time import iso_utc
from brain.works.location import WORKS_DB_RELATIVE_PATHS

# Damage found in one of these, by its path relative to the persona folder, stops the whole app (spec 8.5, S79).
STOPPING_DATABASES = frozenset(
    {
        *PAIR_DATABASES,
        "crystallizations.db",
        *WORKS_DB_RELATIVE_PATHS,
        "kindled_link/kindled_link.db",
        dev_constants.KNOWN_NAMES_DB_FILENAME,
    }
)
# The databases that can be rebuilt: damage in one refuses its opens and stops nothing (spec 2.3, 8.5, S79).
REBUILDABLE_DATABASES = frozenset({"memory_activation_baseline.db"})
# The databases of the six that sit one folder below the persona folder, as (folder, file).
_SUBFOLDER_DATABASES = frozenset(tuple(name.split("/")) for name in STOPPING_DATABASES if "/" in name)


def persona_dir_of(db_path: Path) -> Path:
    """The persona folder a database path belongs to: its folder, or one above for the two that sit in a subfolder. Taken from
    the layout, not from what is there, so that it holds while ``memories.db`` is the missing file (a persona that is itself
    named like a subfolder has its ``memories.db`` beside the database)."""
    parent = db_path.parent
    if (parent.name, db_path.name) in _SUBFOLDER_DATABASES and not _there(parent / "memories.db"):
        return parent.parent
    return parent


def _there(path: Path) -> bool:
    try:
        return stat_path(path) is not None
    except OSError:
        return False


def databases_to_note(relative: str) -> list[str]:
    """The databases a note names for damage in ``relative``: the two of the pair are restored together (S14)."""
    return list(PAIR_DATABASES) if relative in PAIR_DATABASES else [relative]


def relative_name(persona_dir: Path, db_path: Path) -> str:
    """The persona-relative name of a database (build answer B5 Q4), by its path as it is written: a subfolder that is a link
    keeps its name in the persona folder."""
    return db_path.relative_to(persona_dir).as_posix()


def note_path(persona_dir: Path) -> Path:
    return persona_dir / dev_constants.DAMAGE_NOTE_FILENAME


def note_exists(persona_dir: Path) -> bool:
    """True when there is a note, or when it cannot be told whether there is one (spec 8.5: it counts as present)."""
    try:
        return stat_path(note_path(persona_dir)) is not None
    except OSError:
        return True


def noted_databases(persona_dir: Path) -> list[str]:
    """The databases the note names; empty when the note cannot be read (it still counts as present)."""
    try:
        data = read_json(note_path(persona_dir), default=dict, recover=Recovery.RAISE, expect=dict)  # json-io: ok -- #838 spec 8.5
        return [str(name) for name in data.get("databases", [])]
    except (OSError, ValueError, TypeError):  # json-io: ok -- #838 spec 8.5: an unreadable note refuses every open
        return []


def write_note_once(persona_dir: Path, databases: list[str], finder: str) -> bool:
    """Write the note unless there is one; True for the caller that wrote it. Two finders at once take turns. An ``OSError``
    (a full or read-only disk) propagates."""
    path = note_path(persona_dir)
    with file_lock(path):
        if note_exists(persona_dir):
            return False
        write_json(path, {"databases": databases, "found_at": iso_utc(datetime.now(UTC)), "finder": finder, "state": "waiting"})
    return True
