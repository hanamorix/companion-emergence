"""The damage note of a persona folder, and which databases it is about (#838 spec 8.5).

The note names the damaged database or databases, the time and the finder. While it exists no database of the folder opens
through the shared open (``brain.utils.sqlite_open``). The finder writes it once (``brain.bridge.stop_everything``); only the
repair process changes or removes it after that.
"""

from __future__ import annotations

import errno
import logging
import os
import sqlite3
from datetime import UTC, datetime
from pathlib import Path

from brain import dev_constants
from brain.health.json_io import Recovery, read_json, system_error, write_json
from brain.health.report import report_io_fault
from brain.paths import get_home
from brain.utils.file_lock import file_lock
from brain.utils.file_ops import delete_file, stat_path
from brain.utils.sqlite_open import PAIR_DATABASES
from brain.utils.time import iso_utc
from brain.works.location import WORKS_DB_RELATIVE_PATHS

logger = logging.getLogger(__name__)

# The note's state for a database that no retry by the timer can help: it is tried again at each start and first open.
_CANNOT_FIX = "cannot_be_read_or_fixed"
# The note's state while the window asks whether to salvage (spec 8.11 step 5).
_SALVAGE_QUESTION = "salvage_question"
# The note's state after a failed attempt, which the repair process tries again by itself (spec 8.7 (d)).
_FAILED = "failed"
# Damage found in one of these, by its path relative to the persona folder, stops the whole app (spec 8.5, S79).
STOPPING_DATABASES = frozenset(
    {
        *PAIR_DATABASES,
        "crystallizations.db",
        *WORKS_DB_RELATIVE_PATHS,
        "kindled_link/kindled_link.db",
        "attunement/patterns.db",
        dev_constants.KNOWN_NAMES_DB_FILENAME,
    }
)
# The databases that can be rebuilt: damage in one refuses its opens and stops nothing (spec 2.3, 8.5, S79).
REBUILDABLE_DATABASES = frozenset({"memory_activation_baseline.db"})
# The databases of these that sit one folder below the persona folder, as (folder, file).
_SUBFOLDER_DATABASES = frozenset(tuple(name.split("/")) for name in STOPPING_DATABASES if "/" in name)


def persona_dir_of(db_path: Path) -> Path:
    """The persona folder a database path belongs to: its folder, or one above for those that sit in a subfolder. Taken from
    the layout, not from what is there, so that it holds while ``memories.db`` is the missing file. A folder that lies directly
    in the folder of all kindled is always the kindled's own (build answer B27: a kindled may be named ``data``); elsewhere a
    folder that holds ``memories.db`` is one too."""
    parent = db_path.parent
    if (parent.name, db_path.name) not in _SUBFOLDER_DATABASES or parent.parent == get_home() / "personas":
        return parent
    return parent if _there(parent / "memories.db") else parent.parent


def _there(path: Path) -> bool:
    try:
        return stat_path(path) is not None
    except OSError:
        return False


def databases_to_note(relative: str) -> list[str]:
    """The databases a note names for damage in ``relative``: the two of the pair are restored together (S14). The other member
    is noted whether or not it is a link: the repair treats a linked database file as any other (build answer B35)."""
    return list(PAIR_DATABASES) if relative in PAIR_DATABASES else [relative]


def relative_name(persona_dir: Path, db_path: Path) -> str:
    """The persona-relative name of a database (build answer B5 Q4), by its path as it is written: a subfolder that is a link
    keeps its name in the persona folder."""
    return db_path.relative_to(persona_dir).as_posix()


def note_path(persona_dir: Path) -> Path:
    return persona_dir / dev_constants.DAMAGE_NOTE_FILENAME


class NoteUnseenError(sqlite3.OperationalError):
    """A refused open whose reason is that it cannot be told whether there is a note: a disk fault, not damage (spec 2.3, 8.5)."""

    sqlite_errorcode = sqlite3.SQLITE_IOERR


def note_exists(persona_dir: Path) -> bool:
    """True when there is a note. An ``OSError`` says that it cannot be told whether there is one (spec 8.5): every caller
    decides what that means for it."""
    return stat_path(note_path(persona_dir)) is not None


def unseen_words(persona_dir: Path, exc: OSError) -> str:
    """What is said when it cannot be told whether there is a note (spec 8.5): the file, the system's error, and that the app can
    go on once it can be read. No damage and no repair is claimed, and no start by itself is promised."""
    return (
        f"refused: the app cannot check a file it needs: {note_path(persona_dir)}: {system_error(exc)}. It cannot go on until "
        "this file can be read. Check the disk and the file's permissions, then try again."
    )


def report_unseen(persona_dir: Path, exc: OSError) -> str:
    """:func:`unseen_words`, after the disk fault's row."""
    report_io_fault(
        persona_dir,
        note_path(persona_dir),
        system_error(exc),
        note="the app can go on once this file can be read again",
    )
    return unseen_words(persona_dir, exc)


def noted_databases(persona_dir: Path) -> list[str]:
    """The databases the note names; empty when the note cannot be read (it still counts as present)."""
    try:
        data = read_note(persona_dir)
        return [str(name) for name in data.get("databases", [])]
    except (OSError, ValueError, TypeError):  # json-io: ok -- #838 spec 8.5: an unreadable note refuses every open
        return []


def read_note(persona_dir: Path) -> dict:
    """The note's content, for the repair process. ``OSError`` when the file cannot be read, ``ValueError`` when what it holds
    is not the note."""
    return read_json(note_path(persona_dir), default=dict, recover=Recovery.RAISE, expect=dict, persona_dir=persona_dir)  # json-io: ok -- #838 spec 8.5


def write_note(
    persona_dir: Path,
    databases: list[str],
    finder: str,
    state: str = "waiting",
    *,
    older: str | None = None,
    begun: list[str] | None = None,
) -> None:
    """Write the note. After the first writing (:func:`write_note_once`) only the repair process calls this. ``older`` names the
    database that was older than the app's own records of it (spec 8.6), for the row of its repair and the window's notice.
    ``begun``: see :func:`set_begun`."""
    note = {"databases": databases, "found_at": iso_utc(datetime.now(UTC)), "finder": finder, "state": state}
    if older is not None:
        note["older"] = older
    if begun:
        note["begun"] = begun
    write_json(note_path(persona_dir), note)


def set_begun(persona_dir: Path, names: list[str]) -> None:
    """Record that the repair is about to move the files of ``names`` (spec 8.5): from then on what lies in place is not to be
    trusted, and a repair that finds this makes no look for them and starts over. No record of how far a restore came. For the
    repair process only. ``OSError`` or ``ValueError`` when it cannot be written, or there is no note: then nothing is moved."""
    with file_lock(note_path(persona_dir)):
        note = read_note(persona_dir)
        if not note:
            raise OSError(errno.ENOENT, "the app's record of the damage is gone", str(note_path(persona_dir)))
        write_json(note_path(persona_dir), {**note, "begun": sorted(begun_of(note) | set(names))})


def begun_of(note: dict) -> set[str]:
    """The databases of which the note says that a repair has begun to move their files; a field that is not a list of names
    counts as begun for every database."""
    begun = note.get("begun", [])
    if isinstance(begun, list) and all(isinstance(name, str) for name in begun):
        return set(begun)
    return set(STOPPING_DATABASES)


def set_older(persona_dir: Path, older: str | None) -> None:
    """Make the note's ``older`` what the repair's look found (spec 8.5), None for none; for the repair process only."""
    if noted_field(persona_dir, "older") != older:
        _change(persona_dir, {"older": older})


def noted_field(persona_dir: Path, key: str) -> object:
    """One field of the note; None when it has none or cannot be read."""
    try:
        return read_note(persona_dir).get(key)
    except (OSError, ValueError):  # json-io: ok -- #838 spec 8.6: the repair's row then says less
        return None


def set_older_kept(persona_dir: Path, path: str) -> None:
    """Record where the older database (spec 8.6) was kept aside, unless the note says so already: a repair that runs again
    would otherwise name what it keeps aside then, which can be the file it restored itself. For the repair process only."""
    if noted_field(persona_dir, "older_kept") is None:
        _change(persona_dir, {"older_kept": path})


def _change(persona_dir: Path, fields: dict) -> None:
    """Set fields of the note that is there, under its lock, so that a removed note is never written back (a second repair
    process marks the note while the first may be removing it). A note that cannot be read or written is logged and left:
    no repair fails over it."""
    try:
        with file_lock(note_path(persona_dir)):
            note = read_note(persona_dir) if note_exists(persona_dir) else {}
            if note:
                write_json(note_path(persona_dir), {**note, **fields})
    except (OSError, ValueError) as exc:  # json-io: ok -- #838 spec 8.5, 8.7: the state and the mark are advisory
        logger.warning("could not record the repair's %s in %s (%s)", ", ".join(fields), note_path(persona_dir), exc)


def set_state(persona_dir: Path, state: str) -> None:
    """Record the repair's state in the note (spec 8.7), for the window; for the repair process only."""
    _change(persona_dir, {"state": state})


def set_failed(persona_dir: Path, exc: Exception) -> None:
    """Record a failed attempt (spec 8.7 (d)): what the system said and the file it names, if it names one, in fields of their
    own that the next failure replaces (build answer B54); for the repair process only.

    Accepted edge (P4): on a disk too full to take the note, the note keeps the state it had."""
    named = getattr(exc, "filename2", None) or getattr(exc, "filename", None)  # of a rename's two, the file it was to be
    fields = {"state": _FAILED, "failure_error": str(system_error(exc)) or type(exc).__name__}
    _change(persona_dir, {**fields, "failure_file": None if named is None else str(named)})


def folder_words(persona_dir: Path, folders: list[str]) -> str:
    """Which folders are in the way and that they have to be put back (spec 8.7); ``folders`` persona-relative."""
    # The databases the folders hold; a linked change log folder holds the pair's logs.
    behind = [
        name
        for name in noted_databases(persona_dir)
        if Path(name).parent.as_posix() in folders or (name in PAIR_DATABASES and dev_constants.CHANGE_LOG_DIRNAME in folders)
    ]
    return (
        f"A link to a folder somewhere else is in the way: {', '.join(str(persona_dir / folder) for folder in folders)}. Put "
        "the real folder back in place of the link, so that these lie inside this kindled's folder again: "
        f"{', '.join(behind)}. The app tries again the next time it starts."
    )


def unreadable_words(names: list[str]) -> str:
    return (
        f"{', '.join(names)} cannot be read or repaired. The app stays stopped. The damaged files stay where they are. The app "
        "tries again the next time it starts."
    )


def help_words(folders: bool) -> str:
    """What to try when a database cannot be repaired; ``folders``: a linked folder is in the way."""
    if folders:
        return (
            "If that does not help, reinstall the app. If it still does not, report it on the project's GitHub page, and Hana "
            "or Roy will help if they can."
        )
    return (
        "Reinstall the app, in case the app itself is at fault. If that does not help, report it on the project's GitHub page, "
        "and Hana or Roy will help if they can."
    )


def set_cannot_fix(persona_dir: Path, folders: list[str], unreadable: list[str], said_of_them: list[str]) -> None:
    """Record that a database cannot be read or fixed, with the words the window and a refused open say (spec 8.11 step 7):
    first the folders that are links leading outside the persona folder, then the databases nothing can be read of, with
    ``said_of_them`` (that SQLite's program did not finish), then what to try. For the repair process only.

    Accepted edge (P4): on a disk too full to take the note, the note keeps the state it had, and the window shows that state
    although the repair has ended, until the next start or command."""
    said = [folder_words(persona_dir, folders)] if folders else []
    if unreadable:
        said.append(unreadable_words(unreadable))
    said.append(help_words(bool(folders)))
    said += said_of_them
    _change(persona_dir, {"state": _CANNOT_FIX, "words": " ".join(said)})


def ask_salvage(persona_dir: Path, words: str) -> None:
    """Put the salvage question into the note, for the window (spec 8.11 step 5); for the repair process only. ``OSError``
    when the note did not take it: a question the user cannot see must not be waited on."""
    _change(persona_dir, {"state": _SALVAGE_QUESTION, "words": words})
    if noted_field(persona_dir, "words") != words:
        raise OSError(errno.EIO, "the app could not save its question about the damaged database", str(note_path(persona_dir)))


def drop_databases(persona_dir: Path, names: list[str]) -> None:
    """Take databases that have been put back or salvaged out of the note that stays for another one, so that they are not
    restored or asked about again; for the repair process only. A note whose names cannot be read is left as it is."""
    if noted := noted_databases(persona_dir):
        _change(persona_dir, {"databases": [name for name in noted if name not in names]})


def remove_note(persona_dir: Path) -> None:
    """Remove the note, the repair's last act on a restored persona. An ``OSError`` propagates."""
    with file_lock(note_path(persona_dir)):
        delete_file(note_path(persona_dir))


def refusal_words(persona_dir: Path) -> str:
    """What a refused open and a start that finds the note say (spec 8.5): that a repair is pending, and of which database; that
    it failed, with what the system said (:func:`set_failed`); or that a question waits. A database that cannot be read or
    fixed says the note's words instead (:func:`set_cannot_fix`)."""
    names = ", ".join(noted_databases(persona_dir))
    stopped = "refused: a database is damaged, cannot be read, is missing or is out of date, so the app has stopped"
    start = f"{stopped}: {names}."
    try:
        note = read_note(persona_dir)
        if note["state"] == _CANNOT_FIX:
            return f"refused: {note['words']}"
        if names and note["state"] == _FAILED:
            on = f" on {note['failure_file']}" if note["failure_file"] else ""
            return (
                f"{start} The repair did not work{on}: {note['failure_error']}. The app stays stopped and tries again by "
                "itself. If the error says the disk is full or access is denied, fix that. Then run this again."
            )
        if names and note["state"] == _SALVAGE_QUESTION:
            return (
                f"{start} A question is waiting for your answer in the app's window. Answer it there, then run this again."
            )
    except (OSError, ValueError, KeyError, TypeError):  # json-io: ok -- #838 spec 8.5: then the plain refusal
        pass
    if not names:
        return (
            f"{stopped}. The app cannot tell which database it is. Open the app and wait for the repair, then run this again."
        )
    return f"{start} Open the app. If it asks you about this, answer there. Otherwise wait for the repair, then run this again."


def repair_mark(persona_dir: Path) -> object:
    """The mark the last repair process to start left in the note; None with no readable note."""
    try:
        return read_note(persona_dir).get("repair")
    except (OSError, ValueError):  # json-io: ok -- #838 spec 8.5: no mark can be told
        return None


def mark_repair_started(persona_dir: Path) -> None:
    """The repair process's first act: a mark in the note that says it runs, which the finder that spawned it waits for. A
    launcher that ends well does not prove that the repair started (build answer B27)."""
    _change(persona_dir, {"repair": f"{os.getpid()} {iso_utc(datetime.now(UTC))}"})


def write_note_once(persona_dir: Path, databases: list[str], finder: str, *, older: str | None = None) -> bool:
    """Write the note unless there is one; True for the caller that wrote it. Two finders at once take turns. An ``OSError``
    (a full or read-only disk, or no way to tell whether there is a note) propagates.

    Accepted edge (P4): a note another finder has written carries no ``older`` of this one (the other member of the pair put
    back too, say), so the repair's row for it is the plain one."""
    path = note_path(persona_dir)
    with file_lock(path):
        if note_exists(persona_dir):
            return False
        write_note(persona_dir, databases, finder, older=older)
    return True
