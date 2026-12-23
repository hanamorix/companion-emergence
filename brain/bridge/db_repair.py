"""The repair process of a damaged database (#838 spec 8.5, 8.7): what ``nell supervisor repair`` runs. A rebuildable
database has no repair process: the bridge's maintenance pass calls :func:`put_back_rebuildable`, which uses the same swap.

In order: wait until nothing uses the databases (no command's run record, a free start lock), asking the bridge for its hard
exit and ending every command with a run record, the finder and its parents included, for as long as it waits; take the start
lock without waiting and hold it to the end; let this process open past the damage note; restore each database the note names
from its verified hourly copy, through temp files, keeping the damaged set in ``damaged_files/``; remove the note LAST; release
the lock and start the bridge. The memories and hebbian databases are restored together, whichever of the two is damaged. While the note
exists every other open is refused, so an app never starts on a half-restored pair; a killed repair leaves the note, and the
next open that finds no repair running spawns a new one, which starts over from the copies. A copy is only ever read.

Nothing is swapped before every temp file of a group has passed its checks. A failed attempt keeps the app stopped, sets the
note's state to "failed" and is tried again at ``dev_constants.DATABASE_REPAIR_RETRY_*_S``, with no cap. A database with no
verified copy is left as it is with the note (the salvage is a later step). Before anything of a database is changed, the repair
asks whether all that it will move aside can be moved; behind a folder that is a link leading outside the persona folder it
cannot, and then nothing of that database changes, the note says "cannot be read or fixed" with the folder, and the repair ends
(the next start or first open tries again).

This step restores the copy alone: :func:`_replay` is where the changes logged after the copy go in. Until then a restored
pair's change logs are kept aside with the damaged files, so that the next open makes new ones that agree with the restored
counters.

The temp files (``<name>.restore.tmp``) are made by the attempt and consumed by its renames. No failure removes them: a temp
that is left says that its group's swap is not known to be complete, which is how a note that can no longer be read is rebuilt.

Accepted edges (#838 step 24, P4):
- a repair killed after the note is removed and before the bridge is up leaves the app stopped until it is started again;
- a second repair process spawned while the first was still waiting keeps waiting until the note is gone;
- a note that names several groups restores the good ones again at each attempt made while another one stays (no verified
  copy, or a folder in the way), and keeps another set of files each time;
- a repair killed after both renames and before the logs are kept aside, together with a note that no longer parses, leaves the
  old logs, and the next open reports the database as behind its log once;
- a process whose run record could not be written is neither ended nor waited for (S39).

Accepted edges of ending the commands (build answer B35, P4):
- a chat in the terminal loses the reply under way, the message it answers and the figures it keeps only in memory (the turns
  before are saved), and a command can end before it has said why;
- a command or a bridge that cannot be ended, or that cannot be told for certain (no token, an unreadable record, a command this
  repair runs under), is waited for, the app off, and logged once;
- a bridge that a recorded command started and still runs under it (a terminal chat's) ends with that command's process tree,
  which can be before it takes its hard exit.

Accepted edges of a link (build answer B35, P4; the app makes none):
- a database in a folder that links outside the persona folder gets no hourly copy and no repair until the folder is back;
- when ``damaged_files/`` itself is a link to another disk, a repair that has side files or a change log to move fails and is
  tried again;
- a single database FILE that is a link is repaired: the damaged content is kept aside, the link becomes a plain file and the
  outside file is left as it was (the exception to S177: the app cannot run without the database);
- with a linked ``change_log/`` and a copy of the pair that then fails its check, the folder is named first; the missing
  verified copy shows once the folder is back.

Accepted edge of the restart (build answer B35, P4): a stop the user gives while no bridge runs is not seen by the retries, so
the app can still come up by itself.
"""

from __future__ import annotations

import logging
import shutil
import sqlite3
import time
from argparse import Namespace
from collections.abc import Callable
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path

from brain import dev_constants
from brain.bridge import daemon, shutdown, state_file, stop_everything
from brain.health import damage_note, integrity_retry
from brain.health.anomaly import AnomalyAction, BrainAnomaly, BrainIntegrityError
from brain.health.json_io import JsonFileError, Recovery, read_json
from brain.health.report import report_anomaly, report_io_fault
from brain.utils.atomic_write import fsync_dir
from brain.utils.damaged_files import KeepAside, keep_aside_decision, move_aside
from brain.utils.file_lock import file_lock
from brain.utils.file_ops import delete_file, replace_file, stat_path
from brain.utils.sqlite_open import (
    PAIR_DATABASES,
    DatabaseFile,
    _change_log_path,
    check_database_file,
    copy_database,
    database_copy_path,
    database_file_state,
    end_put_back_refusal,
    mark_repair_process,
    move_database_aside,
    open_copy_source,
    open_store_connection,
    remove_database_files,
    set_change_log_aside,
    stored_counter,
    strict_wal_profile,
)
from brain.utils.time import _filename_safe_timestamp, iso_utc

logger = logging.getLogger(__name__)

_TEMP_SUFFIX = ".restore.tmp"  # ends in neither .db nor .db.bak1, so the walk of the databases skips it


class _NoVerifiedCopyError(Exception):
    """A group has no copy that can be restored: nothing of it is swapped."""


def run_repair(persona_dir: Path, *, sleep: Callable[[float], None] = time.sleep) -> None:
    """Repair what the damage note of ``persona_dir`` names and start the app again. Returns at once when there is no note."""
    fd = _wait_for_the_databases(persona_dir, sleep)
    if fd is None:
        return
    try:
        mark_repair_process()  # before the note is read, so that no note keeps the repair's own opens out
        repaired = _repair(persona_dir, sleep)
    finally:
        daemon.release_lock(persona_dir, fd)
    if repaired:
        _start_the_app(persona_dir, sleep)


def _wait_for_the_databases(persona_dir: Path, sleep: Callable[[float], None]) -> int | None:
    """End what uses the databases until no command's run record is left and the start lock is free, then take it; None when the
    note is gone or the lock was taken by another meanwhile."""
    told: set[object] = set()  # what has been logged, so that a long wait says each thing once
    while damage_note.note_exists(persona_dir):
        if not stop_everything.end_for_repair(persona_dir, told):
            holder = daemon.lock_holder(persona_dir)
            if holder is None:
                try:
                    return daemon.acquire_lock(persona_dir)  # taken without waiting: a repair that cannot take it ends (8.7 (a))
                except OSError as exc:  # the lock file cannot be opened: as held, and looked at again
                    logger.warning("repair: could not take the start lock of %s (%s); waiting", persona_dir.name, exc)
            elif ("lock", holder) not in told:
                told.add(("lock", holder))
                logger.warning("repair: process %s holds the start lock of %s; waiting", holder, persona_dir.name)
        sleep(shutdown.POLL_S)
    logger.info("repair: %s has no damage note; nothing to do", persona_dir.name)
    return None


def _delays() -> tuple[float, ...]:
    return (
        dev_constants.DATABASE_REPAIR_RETRY_1_S,
        dev_constants.DATABASE_REPAIR_RETRY_2_S,
        dev_constants.DATABASE_REPAIR_RETRY_3_S,
        dev_constants.DATABASE_REPAIR_RETRY_4_S,
    )


def _delay(failures: int) -> float:
    delays = _delays()
    return delays[min(failures, len(delays) - 1)]


def _repair(persona_dir: Path, sleep: Callable[[float], None]) -> bool:
    """Restore and remove the note; True when the app is to be started. Failed attempts are retried here, the lock held."""
    failures = 0
    stamp = _filename_safe_timestamp(datetime.now(UTC))  # one kept-aside folder for this repair, however often it tries
    while damage_note.note_exists(persona_dir):
        try:
            return _attempt(persona_dir, stamp)
        except Exception as exc:  # noqa: BLE001 - whatever failed, the app stays stopped and the repair tries again
            logger.error("repair of %s failed: %s", persona_dir.name, exc, exc_info=True)
            damage_note.set_state(persona_dir, "failed")
            note = dev_constants.DAMAGE_NOTE_FILENAME
            detail = f"the repair failed: {exc}"  # wording: owner, end of build
            _report(persona_dir, note, "repair_retried", detail, failed=True)
            sleep(_delay(failures))
            failures += 1
    return False


def _attempt(persona_dir: Path, stamp: str) -> bool:
    """One repair from the copies. False leaves the note: no verified copy (a later step), or a folder in the way."""
    names = _noted(persona_dir)
    groups = []
    if any(name in PAIR_DATABASES for name in names):
        groups.append(list(PAIR_DATABASES))
    groups += [[name] for name in names if name not in PAIR_DATABASES]
    without_copy, in_the_way = [], set()
    for group in groups:
        folder = _folder_in_the_way(persona_dir, group)  # before anything of the group is changed
        if folder is not None:
            in_the_way.add(folder)
            logger.error("repair: %s of %s is left as it is: %s is a link", ", ".join(group), persona_dir.name, folder)
            for name in group:
                detail = f"the folder {folder} is a link to a place outside the kindled's folder"  # wording: owner, end of build
                _report(persona_dir, name, "alarmed_unrecoverable", detail, failed=True)
            continue
        damage_note.set_state(persona_dir, "restoring")
        try:
            _restore(persona_dir, group, stamp)
        except _NoVerifiedCopyError as exc:
            without_copy += group
            logger.error("repair: %s of %s is left as it is: %s", ", ".join(group), persona_dir.name, exc)
            for name in group:
                detail = f"there is no verified copy to restore it from: {exc}"  # wording: owner, end of build
                _report(persona_dir, name, "alarmed_unrecoverable", detail, failed=True)
    if in_the_way:  # the user has to act: this state says so, over a missing copy of another database
        damage_note.set_folders_in_the_way(persona_dir, sorted(in_the_way))
        return False
    if without_copy:
        damage_note.set_state(persona_dir, "no_verified_copy")
        return False
    for folder in {persona_dir, *((persona_dir / name).parent for name in names)}:
        fsync_dir(folder)  # the renames are on the disk before the note that guards them goes
    damage_note.remove_note(persona_dir)  # last: until here every other open is refused
    return True


def _noted(persona_dir: Path) -> list[str]:
    """The databases to repair. A note that reads but does not say which is rebuilt by testing the six (spec 8.5); an
    ``OSError`` on reading it is a failed attempt, the note left."""
    try:
        named = damage_note.read_note(persona_dir).get("databases", [])
        names = [name for name in named if name in damage_note.STOPPING_DATABASES]
    except JsonFileError as exc:  # json-io: ok -- #838 spec 8.5: an unparseable note is rebuilt below
        if exc.kind == "io":  # a disk fault says nothing about what the note names
            raise
        names = []
    except TypeError:  # "databases" is not a list
        names = []
    if names:
        return names
    failed = [name for name in sorted(damage_note.STOPPING_DATABASES) if _is_broken(persona_dir / name)]
    if any(name in PAIR_DATABASES for name in failed):
        failed = list(PAIR_DATABASES) + [name for name in failed if name not in PAIR_DATABASES]
    if failed:
        with file_lock(damage_note.note_path(persona_dir)):
            damage_note.write_note(persona_dir, failed, "repair", state="restoring")
    return failed


def _is_broken(db: Path) -> bool:
    """True when ``db`` is emptied, damaged, or was left half swapped (its temp file is there). A check that could not be made
    raises: the note is then kept and the attempt tried again."""
    if stat_path(_temp(db)) is not None:
        return True
    state = database_file_state(db)
    if state is not DatabaseFile.PRESENT:
        return state is DatabaseFile.EMPTIED
    try:
        check_database_file(db, caller="repair", read_only=True)
    except BrainIntegrityError as exc:
        if not integrity_retry.is_damage(exc):
            raise
        return True
    return False


def _temp(db: Path) -> Path:
    return db.with_name(db.name + _TEMP_SUFFIX)


def _folder_in_the_way(persona_dir: Path, names: list[str]) -> str | None:
    """The folder (persona-relative) that keeps something this repair will move aside from being kept aside, or None (spec 8.7,
    5.1). Asked of each database (its side files share its folder) and, when a copy of both of the pair is there to restore, of
    each change log there is: with no copy no log is moved."""
    databases = [persona_dir / name for name in names]
    paths = list(databases)
    if names == list(PAIR_DATABASES) and all(stat_path(database_copy_path(db)) is not None for db in databases):
        paths += [
            log
            for log in map(_change_log_path, databases)
            if any(stat_path(log.with_name(log.name + s)) is not None for s in ("", *dev_constants.DATABASE_SIDECAR_SUFFIXES))
        ]
    for path in paths:
        if keep_aside_decision(path, persona_dir) is not KeepAside.PERSONA:
            return path.parent.relative_to(persona_dir).as_posix()
    return None


def _restore(persona_dir: Path, names: list[str], stamp: str, action: AnomalyAction | None = None) -> None:
    """Restore one group (the pair, or one database) from its verified copy: temps, checks, then the swap. ``action``
    replaces the action of the rows.

    Accepted edge (P4): the put-back of a rebuildable database does not ask :func:`_folder_in_the_way` first; behind a folder
    that links out of the persona folder it fails and is tried again at the next maintenance pass, the app on."""
    databases = [persona_dir / name for name in names]
    temps, record = _verified_temps(persona_dir, databases)
    replayed = _replay(persona_dir, temps)
    for db in databases:  # every damaged file is kept aside before the first rename, so a failure here swaps nothing
        present = stat_path(db) is not None
        if move_database_aside(db, persona_dir, replacement_follows=True, stamp=stamp) is None and present:
            raise OSError(f"the damaged {db.name} could not be kept aside")
        for suffix in dev_constants.DATABASE_SIDECAR_SUFFIXES:
            # a sidecar of the damaged file must not meet the restored one
            if stat_path(db.with_name(db.name + suffix)) is not None:
                raise OSError(f"{db.name}{suffix} could not be moved aside")
    for db, temp in zip(databases, temps, strict=True):  # memories first, then hebbian
        replace_file(temp, db)  # atomic-write: ok -- publishes a checked copy over the damaged database by rename
    if not replayed and names == list(PAIR_DATABASES):
        for db in databases:
            set_change_log_aside(db, persona_dir, stamp)
    for name, db in zip(names, databases, strict=True):
        # The pair's copy time is the record's (spec 8.3); another database has no record, only its copy's own time.
        copied = record.get(name, {}).get("copied_at") or iso_utc(
            datetime.fromtimestamp(stat_path(database_copy_path(db)).mtime_ns / 1e9, UTC)
        )
        usual: AnomalyAction = "restored_without_replay" if names == list(PAIR_DATABASES) else "database_restored"
        _report(persona_dir, name, action or usual, f"restored from the copy of {copied}")  # wording: owner, end of build


def _verified_temps(persona_dir: Path, databases: list[Path]) -> tuple[list[Path], dict]:
    """Each database's copy as a temp file beside it, checked, and the pair record used (empty for a database outside the
    pair). ``_NoVerifiedCopyError`` when there is none that can be used (a
    missing copy, a pair record that does not match both, a copy that is damaged); any other fault is an ``OSError`` or
    ``sqlite3.Error`` of a failed attempt."""
    copies = [database_copy_path(db) for db in databases]
    found = [stat_path(copy) for copy in copies]
    if any(one is None for one in found):
        raise _NoVerifiedCopyError("a copy is missing")
    record: dict = {}
    if [db.name for db in databases] == list(PAIR_DATABASES):
        path = persona_dir / dev_constants.DB_PAIR_RECORD_FILENAME
        record = read_json(path, default=dict, recover=Recovery.HEAL, expect=dict, persona_dir=persona_dir)
        for db, one in zip(databases, found, strict=True):
            entry = record.get(db.name)
            if not isinstance(entry, dict) or entry.get("size") != one.size:
                raise _NoVerifiedCopyError("the record of the pair does not match the copies")
    temps = [_temp(db) for db in databases]
    reusable = sum(left.size for temp in temps if (left := stat_path(temp)) is not None)
    if shutil.disk_usage(persona_dir).free + reusable < sum(one.size for one in found):
        raise OSError("not enough free space for the restore")
    for db, copy, temp in zip(databases, copies, temps, strict=True):
        for suffix in dev_constants.DATABASE_SIDECAR_SUFFIXES:  # left by a killed check: never applied to the new temp
            delete_file(temp.with_name(temp.name + suffix))
        fresh = temp.with_name(temp.name + ".new")
        remove_database_files(fresh)
        try:
            with closing(open_copy_source(copy)) as source:  # the shared copy, which leaves its file written to the disk
                copy_database(source, fresh)
            replace_file(fresh, temp)  # atomic-write: ok -- over a temp that is there, so that it is never absent in between
            if record and stored_counter(temp) != record[db.name].get("counter"):
                raise _NoVerifiedCopyError("the record of the pair does not match the copies")
            check_database_file(temp, caller="repair")
        except BrainIntegrityError as exc:
            if not integrity_retry.is_damage(exc):
                raise
            raise _NoVerifiedCopyError(f"the copy of {db.name} is damaged") from exc
        except sqlite3.DatabaseError as exc:  # from the copy or from reading the counter
            code = getattr(exc, "sqlite_errorcode", None)
            if code is None or code & 0xFF not in (sqlite3.SQLITE_CORRUPT, sqlite3.SQLITE_NOTADB):
                raise
            raise _NoVerifiedCopyError(f"the copy of {db.name} cannot be read as a database") from exc
    return temps, record


def _replay(persona_dir: Path, temps: list[Path]) -> bool:
    """Where the changes logged after the copy are replayed onto the temp files (spec 8.7 step 3 (b)); True when they were.
    This step replays nothing."""
    return False


def _report(persona_dir: Path, name: str, action: AnomalyAction, detail: str, *, failed: bool = False) -> None:
    """One row of the repair (spec 6.1); a failure (``failed``) is one row per file per throttle interval."""
    report_anomaly(
        persona_dir,
        BrainAnomaly(
            timestamp=datetime.now(UTC),
            file=name,
            kind="sqlite_integrity_fail",
            action=action,
            quarantine_path=None,
            likely_cause="unknown",
            detail=detail[:500],
        ),
        failure_of=persona_dir / name if failed else None,
    )


def put_back_rebuildable(persona_dir: Path) -> None:
    """The maintenance pass's part for a rebuildable database (spec 8.5, the baseline; S79): no note, stop or repair process.

    The ordinary open is the finding (a process's first open runs the integrity check, and every connect the test for an empty
    or missing file), so a restart between a finding and the pass loses nothing. A database whose open is refused gets one more
    look, and only if it is still broken is its set kept aside and the verified copy put in its place. With no verified copy
    the path is left empty for the next open to fill, and a copy that failed its check is kept aside with the set. A failure
    is one ``io_fault`` row, the refusal stays and the next pass tries again.

    Accepted edges (#838 step 37, P4):
    - a process that still has the old file open keeps writing to the moved one (S79);
    - damage that appears after the bridge's first open of the file is found at its next start;
    - a copy cut to zero bytes by the disk passes its check and is put back as an empty database.
    """
    for name in sorted(damage_note.REBUILDABLE_DATABASES):
        db = persona_dir / name
        try:
            if database_file_state(db) is DatabaseFile.NEW:
                end_put_back_refusal(db)  # a rebuild that failed after the move leaves nothing to refuse
                continue
            try:
                open_store_connection(
                    db, caller="put-back", integrity_check=False, profile=strict_wal_profile()
                ).close()
                continue
            except BrainIntegrityError:  # json-io: ok -- #838 spec 8.5: the refused open is the finding; looked at again below
                pass
            delete_file(_temp(db))  # a left temp would make `_is_broken` read a half-swapped pair
            if _is_broken(db):
                _put_back(persona_dir, name)
            end_put_back_refusal(db)
        except (OSError, sqlite3.Error, BrainIntegrityError) as exc:
            logger.warning("could not put back %s of %s (%s)", name, persona_dir.name, exc)
            report_io_fault(persona_dir, db, exc, file=name)


def _put_back(persona_dir: Path, name: str) -> None:
    """Put the verified copy of a rebuildable database in its place, or clear the way for an empty one."""
    db = persona_dir / name
    stamp = _filename_safe_timestamp(datetime.now(UTC))
    try:
        _restore(persona_dir, [name], stamp, action="rebuildable_put_back")
    except _NoVerifiedCopyError as exc:
        move_database_aside(db, persona_dir, replacement_follows=False, stamp=stamp)
        for suffix in ("", *dev_constants.DATABASE_SIDECAR_SUFFIXES):
            if stat_path(db.with_name(db.name + suffix)) is not None:
                raise OSError(f"{db.name}{suffix} could not be moved aside") from exc
        copy = database_copy_path(db)
        if stat_path(copy) is not None:  # beside the database, so the mover's decision above holds for it too
            move_aside(copy, persona_dir, stamp)  # left in place, it would make the empty path read as damage
        remove_database_files(_temp(db))
        detail = f"there is no verified copy ({exc}); an empty database is made at the next open"  # wording: owner, end of build
        _report(persona_dir, name, "rebuildable_rebuilt", detail)


def _start_the_app(persona_dir: Path, sleep: Callable[[float], None]) -> None:
    """Start the bridge by the usual start (spec 8.7 (c)), again at the retry delays until one is running."""
    args = Namespace(persona=persona_dir.name, idle_shutdown=30, client_origin="cli", attach=False)
    failures = 0
    while True:
        code, running = None, False
        try:
            if failures and daemon._ended_on_a_plain_stop(state_file.read(persona_dir)):  # noqa: SLF001
                return  # the user's plain stop is the last on record (a start of their own, or one from before the damage)
            code = daemon.cmd_start(args)
            if code == 0:
                return
        except Exception as exc:  # noqa: BLE001 - a start that raises is retried like one that fails
            report_io_fault(persona_dir, persona_dir / daemon.LOCKFILE, exc)
            logger.error("repair: the start of %s raised %s", persona_dir.name, exc, exc_info=True)
        try:
            running = state_file.is_running(persona_dir)
        except Exception as exc:  # noqa: BLE001 - a record that cannot be read ends no retry: taken as no bridge
            logger.warning("repair: could not tell whether a bridge of %s is running (%s)", persona_dir.name, exc)
        if running or damage_note.note_exists(persona_dir):
            return  # someone else started it, or damage was found again and another repair has it
        if code is not None:  # a row of the start, not of a database
            failed = RuntimeError(f"the start of the app after the repair ended with {code}")
            report_io_fault(persona_dir, persona_dir / daemon.LOCKFILE, failed)
        sleep(_delay(failures))
        failures += 1
