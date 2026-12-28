"""Where a repair keeps a damaged file aside, and which folders of a persona folder the file walks skip (#838, spec 5.1, 5.4).

One function builds the path of a kept-aside file: ``<persona>/damaged_files/<stamp>/<the file's path relative to the
persona folder>`` (a queue file or a record that cannot be read gets no stamp folder: ``damaged_files/<name>.<stamp>``; a
queue file's name is read back by ``queue_file_of``, and a record's copy is never deleted); ``move_aside`` is the one mover into it (a corrupt backup, a damaged blob, a damaged database set, a
queue file) and ``link_aside`` the one that keeps a file aside WITHOUT moving it (a hard link, a copy where links are unsupported: the live path is
never absent). The names of the folders that hold copies that look live (a kept-aside database set, a plain ``.jsonl``
copy, a backup) are constants in ``brain.dev_constants`` (``DAMAGED_FILES_DIRNAME``, ``RECOVER_BACKUP_PREFIX``,
``BACKUPS_DIRNAME``), and ``is_skipped_dir_name`` is the one list the JSONL pass and the database walk read. Beside it,
``is_fail_closed_jsonl`` is the one list of the JSONL files in which the pass leaves a line the parser cannot load where it is
(#646).

Accepted edge (#838 5.1, P4): ``is_skipped_dir_name`` compares names folded to lower case on every filesystem, not only on
case-insensitive ones, so a folder named ``Backups`` is skipped on a case-sensitive filesystem too. The persona folder holds
no folder of that name that the walks should read.
"""

from __future__ import annotations

import enum
import errno
import io
import os
import re
import shutil
from datetime import UTC, datetime, timedelta
from pathlib import Path

from brain import dev_constants
from brain.files.path_identity import is_within_authorized
from brain.paths import get_home
from brain.utils.file_ops import list_dir, make_private, replace_file, stat_path
from brain.utils.time import parse_filename_safe_timestamp, to_local


class KeepAside(enum.Enum):
    """What a repair does with a damaged file's bytes (spec 5.1's root-decision order)."""

    PERSONA = "persona"  # keep it aside under the persona folder passed
    NONE = "none"  # keep nothing aside; the repair still restores or resets the file
    NOT_REPAIRED = "not_repaired"  # the file is under no known root: report only, leave the live file as it is


def relative_to_persona(persona_dir: Path, path: Path) -> Path:
    """``path`` relative to ``persona_dir`` (both resolved, the file's own last component not followed); ``ValueError`` if it is not inside.

    The one definition of "the file's path relative to the persona folder": the kept-aside path is built from it and the report rows
    that name a file by it (spec 6.2, B5 Q4) use it too."""
    if path.name in ("", ".", ".."):
        raise ValueError(f"{path} is not a file inside {persona_dir}")
    try:
        relative = (path.parent.resolve() / path.name).relative_to(persona_dir.resolve())
    except ValueError:
        raise ValueError(f"{path} is not inside {persona_dir}") from None
    if relative == Path("."):
        raise ValueError(f"{path} is the persona folder {persona_dir}, not a file inside it")
    return relative


def keep_aside_decision(path: Path, persona_dir: Path | None) -> KeepAside:
    """Spec 5.1's order, the one check every caller of :func:`kept_aside_path` runs first: ``PERSONA`` when the persona folder the
    caller passes holds the file; else ``NONE`` when the file is under ``get_home()`` (it belongs to no persona, so no keep-aside);
    else ``NOT_REPAIRED``. A persona folder that does not hold the file counts as no persona for it. Ask ``kept_aside_path``
    for a path only on ``PERSONA``. Containment under the home is by file identity with both sides resolved
    (``path_identity.is_within_authorized``).

    Accepted edges (#838 5.1, P4): the persona test is by the spelled path with its parent folder resolved, so a symlink FILE
    inside the persona folder is ``PERSONA`` whatever it points at, and its kept copy is a second name for the target's bytes
    unless the caller passes :func:`link_aside` the bytes;
    the persona test is ``Path.relative_to``, case-sensitive, so on a case-insensitive volume a persona folder and a file spelled
    in different case fail it and fall to the home test, which is by file identity (``NONE`` there: nothing is kept aside, the
    repair still runs). Callers derive both from one persona folder, so they agree.
    """
    if persona_dir is not None:
        try:
            relative_to_persona(persona_dir, path)
            return KeepAside.PERSONA
        except ValueError:
            pass
    return KeepAside.NONE if is_within_authorized(path, get_home()) else KeepAside.NOT_REPAIRED


def stamp_folders(persona_dir: Path) -> list[tuple[datetime, Path]]:
    """``(its date, the folder)`` of every entry of ``damaged_files/`` that is named by a stamp alone; a queue file or a record's copy is not."""
    folder = persona_dir / dev_constants.DAMAGED_FILES_DIRNAME
    found = []
    for name in list_dir(folder):
        try:
            found.append((parse_filename_safe_timestamp(name), folder / name))
        except ValueError:
            continue
    return found


def folder_date(stamp: str, folder: Path) -> datetime:
    """The date of the stamp folder ``folder``: that of its name, or the folder's own where that is later, which a repair moves
    forward by the time that it kept the app off (#838 8.7, build answer B66). ``ValueError`` when ``stamp`` is not one.

    The folder's own date moves too when an entry is made or removed in it: a reading of a kept database, and a clean-up that
    fails half way, which is then tried again the full time later. Both only lengthen the time (accepted, P4)."""
    made = parse_filename_safe_timestamp(stamp)
    try:
        own = stat_path(folder)
        return made if own is None else max(made, datetime.fromtimestamp(own.mtime_ns / 1e9, UTC))
    except (OSError, OverflowError, ValueError):  # then the name alone
        return made


def kept_until(stamp: str, max_age_days: float | None = None, *, folder: Path | None = None) -> datetime:
    """The moment after which a set-aside entry dated ``stamp`` is deleted (``max_age_days``: the usual shelf life unless
    given); with ``folder``, the stamp folder itself, by :func:`folder_date`. ``ValueError`` when ``stamp`` is not a stamp,
    or one so late that there is no such moment."""
    made = parse_filename_safe_timestamp(stamp) if folder is None else folder_date(stamp, folder)
    if max_age_days is None:
        max_age_days = dev_constants.DAMAGED_FILES_MAX_AGE_DAYS
    try:
        return made + timedelta(days=max_age_days)
    except OverflowError as exc:
        raise ValueError(f"no date {max_age_days} days after {stamp!r}") from exc


def until_words(kept: Path | str) -> str:
    """`` until <day>``, the local day on which what is kept at ``kept`` is deleted, for a text that says where it is (#838
    6.5); empty when ``kept`` is not in a stamp folder of ``damaged_files/``."""
    parts = Path(kept).parts
    folder = dev_constants.DAMAGED_FILES_DIRNAME
    for index in range(len(parts) - 2, -1, -1):
        if parts[index] == folder:
            try:
                return until_day(kept_until(parts[index + 1]))
            except ValueError:
                return ""
    return ""


def until_day(moment: datetime) -> str:
    """`` until <day>``, the local day of ``moment``."""
    return f" until {to_local(moment).date().isoformat()}"


#: The day in a stored text, to put another one in its place: what :func:`until_day` wrote, or that day after "deleted on".
UNTIL_DAY_PATTERN = re.compile(r"(?:(?<= until )|(?<= deleted on ))\d{4}-\d{2}-\d{2}")


#: The queue files that are set aside straight into ``damaged_files/`` (#838 2.3).
_QUEUE_FILENAMES = (
    dev_constants.PENDING_QUEUE_FILENAME,
    dev_constants.PENDING_PROCESSING_FILENAME,
    dev_constants.PENDING_SETTLED_FILENAME,
    dev_constants.OUTREACH_QUEUE_FILENAME,
    dev_constants.PASS2_QUEUE_FILENAME,
)


def queue_file_of(filename: str) -> tuple[str, str] | None:
    """``(the queue file's own name, its date)`` of a name in ``damaged_files/`` that a queue file was set aside under,
    ``<name>.<stamp>``; None for any other name. The date is returned as written, without the ``-<n>`` of a taken name; it may
    not be a stamp. The one reading of these names, for the mover's readers: the take-ins and the clean-up."""
    for name in _QUEUE_FILENAMES:
        if filename.startswith(f"{name}."):
            return name, re.sub(r"(?<=Z)-\d+$", "", filename[len(name) + 1 :])
    return None


def kept_aside_path(persona_dir: Path, path: Path, stamp: str, attempt: int = 0, *, flat: bool = False) -> Path:
    """The place ``path`` is kept aside at: ``persona_dir/damaged_files/<stamp>/<path relative to persona_dir>``, or with
    ``flat`` (a queue file or a record that cannot be read, #838 2.3, B110) ``persona_dir/damaged_files/<file name>.<stamp>``.

    Makes the folders down to the file's parent and nothing else; the file itself is the caller's to link, copy or move.
    ``attempt`` > 0 appends ``-<attempt>`` to the file name, for a caller that loops on ``FileExistsError`` because the name
    is taken (a path function cannot reserve a name). ``stamp`` must be a ``_filename_safe_timestamp`` stamp. Raises
    ``ValueError``, creating nothing, for a stamp that is not one, a negative ``attempt``, a ``path`` that is the persona
    folder or ends in ``.`` or ``..``, or a path that is not inside the persona folder once the folders are resolved
    (``Path.relative_to``, case-sensitive: a persona folder and a file spelled in different case on a case-insensitive
    volume are refused; callers derive both from one persona folder, so they agree).

    The persona folder is expected to exist. Whether to keep a file aside at all is :func:`keep_aside_decision`'s, run first by the caller.
    """
    parse_filename_safe_timestamp(stamp)
    if attempt < 0:
        raise ValueError(f"attempt must not be negative: {attempt}")
    relative = relative_to_persona(persona_dir, path)
    folder = persona_dir / dev_constants.DAMAGED_FILES_DIRNAME
    destination = folder / f"{relative.name}.{stamp}" if flat else folder / stamp / relative
    if attempt:
        destination = destination.with_name(f"{destination.name}-{attempt}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    return destination


def move_aside(path: Path, persona_dir: Path, stamp: str, *, source: Path | None = None, flat: bool = False) -> Path:
    """Move ``path`` to ``kept_aside_path(persona_dir, path, stamp, flat=flat)`` with one atomic rename; a taken name gets
    ``-<n>``.

    ``source`` is the file moved when it is not ``path`` itself (a save's copy of the current file, kept under ``path``'s name).

    The one mover for a file that is moved, not linked, into ``damaged_files/``: json_io's corrupt backups, the shared save's
    damaged current file (``atomic_write``), a queue file that cannot be read (``brain.health.unreadable.move_queue_aside``), a
    damaged blob (``brain.health.blob_repair``) and the files of a damaged database set (``sqlite_open.move_database_aside``). The caller has run :func:`keep_aside_decision` and got ``PERSONA``, and holds whatever lock
    its own repair needs: a name already taken is skipped, so a clash with another event's stamp folder is not possible and
    a clash inside one event only happens for two files of one name (with ``flat``, one file name under one stamp). Raises ``FileNotFoundError`` when ``path`` is
    gone (another process moved it first; the caller decides what that means) and ``OSError`` for any other failure.
    The rename keeps whatever file is at ``path`` when it runs. Two movers of one path that overlap CAN BOTH succeed on Windows (seen in
    CI as two rows for one move; the likely mechanism, reasoned and not confirmed there: the rename opens the source and renames the
    open file, so the second renames the file the first already moved and the first's kept path no longer holds it); on POSIX the second
    gets ``FileNotFoundError``. A caller whose readers can overlap serialises them with a lock (``blob_repair.move_damaged_blob_aside``
    does, ``dev_constants.DAMAGED_BLOB_MOVE_LOCK_NAME``).
    """
    for attempt in range(100):
        target = kept_aside_path(persona_dir, path, stamp, attempt, flat=flat)
        if os.path.lexists(target):
            continue
        replace_file(source or path, target)  # atomic-write: ok -- moves a damaged file (a corrupt backup, a damaged blob) aside into damaged_files/, a rename of a finished file (a repair), not a write
        return target
    raise OSError(errno.EEXIST, f"no free kept-aside name for {path}")


def link_aside(
    path: Path,
    persona_dir: Path,
    stamp: str,
    *,
    source: Path | None = None,
    data: bytes | None = None,
    link: bool = True,
    flat: bool = False,
) -> Path:
    """Keep ``path``'s bytes at ``kept_aside_path(persona_dir, path, stamp, flat=flat)`` WITHOUT moving the live file; a taken
    name gets ``-<n>``.

    A hard link (a copy, with its times and mode, where links are unsupported): the live path is never absent, so a reader that
    arrives mid-repair sees either the damaged file or its replacement, never "missing", and a failed install leaves the live file
    where the next read will repair it again. The caller has run :func:`keep_aside_decision` and got ``PERSONA``. Raises
    ``FileNotFoundError`` when ``path`` is gone and ``OSError`` for any other failure; a half-written copy is removed.

    ``source`` is the file kept when it is not ``path`` itself (as in :func:`move_aside`): the settings file lies in the home and
    is kept under a persona folder's name for it, and a linked one is kept as the file the link leads to.

    With ``data``, the bytes the caller read, they are what is kept, as a file of its own and no link: for a ``path`` that is a
    link, which a hard link would only repeat (#838 B73). With ``link=False`` the file is copied and never linked: for a
    ``source`` that lives on and is written to (#838 B94).

    A private key (``.key``) is made owner-only BEFORE it is linked or copied (a hard link shares the file's mode), and the
    copy fallback creates its copy owner-only, so no kept copy of a key is wider, even for an instant (#838 9.3).
    """
    source = source or path
    created_mode = 0o666  # what ``open`` uses by default, subject to the umask
    if path.suffix == ".key":
        created_mode = 0o600
        make_private(source)
    for attempt in range(100):
        # outside the try: a failure to make the folders is the caller's OSError, not "this name is taken"
        target = kept_aside_path(persona_dir, path, stamp, attempt, flat=flat)
        if data is None and link:
            try:
                os.link(source, target)
                return target
            except FileExistsError:
                continue
            except FileNotFoundError:
                raise
            except OSError:
                pass  # links unsupported or refused: fall back to a copy
        try:
            with (
                open(source, "rb") if data is None else io.BytesIO(data) as src,
                open(target, "xb", opener=lambda p, flags: os.open(p, flags, created_mode)) as dst,
            ):
                shutil.copyfileobj(src, dst)
            if data is None:
                shutil.copystat(source, target)
            return target
        except FileExistsError:
            continue
        except FileNotFoundError:
            target.unlink(missing_ok=True)
            raise
        except OSError:
            target.unlink(missing_ok=True)  # never leave a half-written kept-aside file behind
            raise
    raise OSError(errno.EEXIST, f"no free kept-aside name for {path}")


#: The persona-root JSONL files whose reader aborts on a line the parser cannot load and relies on that abort, because it rewrites,
#: deletes or takes a safety set from what it reads (#646, spec 4.4, S75): ``soul_candidates.jsonl`` (the forgetting pass's and the
#: dedup sweep's exemptions, the soul review's and ``soul_candidate_repair``'s rewrite), ``consolidation_archive.jsonl`` (the merge
#: targets that exempt a memory from forgetting), ``forgotten_memories.jsonl`` (the graveyard), ``removed_arcs.jsonl`` (the grace gate
#: against re-creating a removed arc), ``initiate_audit.jsonl`` and
#: ``initiate_candidates.jsonl`` (each rewritten whole from its read). The two folders are the ingest session buffers and archives
#: (compaction rewrites from ``read_session``, ingest advances its cursor on it, a buffer that reads empty is deleted).
_FAIL_CLOSED_ROOT_FILES = frozenset(
    {
        "soul_candidates.jsonl",
        "consolidation_archive.jsonl",
        "forgotten_memories.jsonl",
        "removed_arcs.jsonl",
        "initiate_audit.jsonl",
        dev_constants.OUTREACH_QUEUE_FILENAME,
    }
)
_FAIL_CLOSED_FOLDERS = frozenset({"active_conversations", "archived_conversations"})


def is_fail_closed_jsonl(parts: tuple[str, ...]) -> bool:
    """Whether the JSONL file at this path (the parts of its path relative to the persona folder) is in the fail-closed set of the
    JSONL pass (spec 4.4): in it the pass moves an ordinary damaged line aside like anywhere else, and leaves in place only a line
    that is valid JSON the parser cannot load, so the reader's abort stays that line's report until #646's audit lands.

    The set is one list, here beside the skip list. The builder's audit (#838 step 14) read the context of every
    ``recover=Recovery.RAISE`` JSONL read under ``brain/`` and found these callers; a reader added later that rewrites, deletes or
    takes a safety set from a JSONL file adds its name here.

    Accepted edge [#838 s14 E1] (spec 4.4, S75, #646): a valid-JSON line the parser cannot load (an integer of more than 4,300
    digits, nesting deeper than the parser accepts: a fixed C-level limit on CPython 3.12 and 3.13, the thread's C stack on 3.14) stays
    in these files; an app-written file should never hold one. The audit that built
    the list read the context of each such read, not every downstream use of what it returns.
    """
    if len(parts) == 1:
        return parts[0] in _FAIL_CLOSED_ROOT_FILES
    return len(parts) == 2 and parts[0] in _FAIL_CLOSED_FOLDERS and parts[1].endswith(".jsonl")


def is_skipped_dir_name(name: str) -> bool:
    """Whether a child of the persona folder with this name is one the JSONL pass and the database walk skip.

    ``damaged_files``, ``backups`` and ``change_log`` by exact name, ``recover-backup-<ts>`` by prefix, all compared folded to
    lower case. Names only: the caller applies it to the persona folder's own children.
    """
    folded = name.casefold()
    skipped = (dev_constants.DAMAGED_FILES_DIRNAME, dev_constants.BACKUPS_DIRNAME, dev_constants.CHANGE_LOG_DIRNAME)
    return folded in skipped or folded.startswith(dev_constants.RECOVER_BACKUP_PREFIX)
