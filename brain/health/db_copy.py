"""The hourly copy of a persona's databases (#838 spec 8.2, 8.3; build answer B14).

The set is every ``*.db`` file of the persona folder and its subfolders, found by name (a database whose file is gone but whose
copy is there counts too), so a new database needs no list. Each gets ``<name>.bak1``, a full copy made with
``Connection.backup`` (``sqlite_open.copy_database``) that replaces the old copy only after it is accepted (:func:`_accept_copy`).
``memories.db`` and ``hebbian.db`` are copied as one pair: ``PRAGMA data_version`` of two dedicated connections that write nothing
is read before and after the two copies, and a commit by anyone else in between discards both new copies. The pair is recorded as
one unit in ``dev_constants.DB_PAIR_RECORD_FILENAME``.

Each database also has an older copy, ``<name>.bak2`` (build answer B92; :func:`_take_older`): before the new copy, and when
the older one is missing or a day old by its own file time (``dev_constants.DB_OLDER_COPY_AGE_HOURS``), the current
``<name>.bak1`` is copied, checked and renamed over it. The pair's are taken together, only when both have a current copy and the
pair record names them. None is taken that would leave the disk too little room for the next current copy. No step of the app
reads the older copy: it is put back by hand (``docs/troubleshooting.md``). It is removed, the pair's two together, when the
disk has no room for the new current copy and removing it makes that room (build answer B99; :func:`_make_room`).

Before any connection each database is looked at (``sqlite_open.database_file_state``). One that is missing or zero bytes is never
connected to: with a copy it is damaged, reported (``sqlite_integrity_fail``), and its copy is left as it is, and for the pair
neither copy is replaced; with no copy it is a database not filled yet. Damage in a database that stops the app then runs the stop
(``brain.bridge.stop_everything``); a rebuildable one is refused, and put back by the maintenance pass
(``brain.bridge.db_repair.put_back_rebuildable``, spec 8.5). A copy that fails its check is a report and no finding of damage.

Once the pair and its record are published, each of the two change logs is cleared up to the counter stored in that database's
new copy (``sqlite_open.clear_change_log``); a clearing that fails is reported there and the copy stands.

Before it copies either database of the pair, together or alone, the job makes the comparison every open makes, counter against
change log and pair record (``sqlite_open.lost_changes``; spec 8.3, build answer B81): a database that lost changes, an older or
a new file put in its place, is damage as at an open, and neither copy is replaced. Neither is replaced when the comparison
cannot be made.

Before it copies ``memories.db``, and after that comparison, the job checks its search index and makes it anew when it is
damaged (``sqlite_open.check_search_index``, #838 B90); a mend that is not kept hands the file to the repair's check (B99).

The job writes copies, removes an older one for want of room, clears those logs, mends that index and starts that stop, and nothing else; the repair of a damaged database (``brain.bridge.db_repair``)
restores from the copies and replays the logs onto them. A failure (a backup, a check, a
publish, a file that cannot be looked at) or a discarded pair is one throttled ``io_fault`` row naming the database by its
persona-relative path, so it counts toward the alarm's recurring threshold and does not alarm on one row (spec 8.4, build answer
B5 Q4). A failed backup or check, and a discarded pair, keep the old copy and record; a publish or record write that fails part way
can leave the empty record and one new copy.

A reply must not wait for the copy (B91): each database is copied in flushed steps, between two of which the caller's stop is
asked (``sqlite_open.copy_database``). A stopped copy publishes nothing. The clearing of a change log asks too, between two of
its slices. A message does not stop the check of a finished copy, the publishing, or the slice that is running.

Accepted edges (#838 step 20, P4):
- [B91] the stop is asked before a database is looked at, so a yes before one that would not have been copied (emptied, gone
  since the walk) still counts as a copy not started: one extra run.
- [s20 E2] a read-only open cannot roll back a hot journal (``known_names.db``, journal mode DELETE): the copy fails and is
  reported, and the next run after a writer opened the file copies it.
- [s20 E3] the empty record written before the first publish keeps a half-published pair unnamed: the repair restores from it
  only where the change logs can be replayed in full (#838 B93).
- [s20 E4] a read-only open of a cleanly closed WAL database, or change log, leaves empty ``-wal`` and ``-shm`` files until its
  next writer closes.
- [s20 E5] the edges of the empty-or-missing test (``sqlite_open.database_file_state``).
- [B92] the integrity check of the older copy, like that of a new one, is not stopped by a message; nor is that of the current
  copies before an older one is removed.
- [B92] the two renames of the pair's older copies are not one step: where one ``.bak2`` had been removed by hand and the
  process is killed between them, the older pair is of two moments until it is next due.
- [B99] the room a copy needs counts the ``-wal``, so the older copy can go when the copy would just have fitted, and it is
  gone even when the copy then fails.
- [B101] what a copy needs beside database and ``-wal`` (:func:`_copy_need`) is derived from measures on a small memory disk
  and was not itself measured: a file system that takes more than these pages could still end with the older copy removed and
  the new one failed. The current copy and the database are not touched, the failure is reported, and the next run with room
  renews.
- [B101] the look follows the first read of the live databases: where no connection holds them and the disk has no room for
  their ``-shm``, that read fails first, so nothing is removed or renewed; the failure is reported.
- [B101] the row of a removal is written after the copy was tried: a process killed during the copy leaves none.
- [B101] an older copy can be taken and removed in one run where the first read then makes a ``-shm`` that was not on the disk
  when it was taken; the next run sees it.
"""

from __future__ import annotations

import errno
import logging
import os
import shutil
import sqlite3
import time
from collections.abc import Callable, Iterable
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path

from brain import dev_constants
from brain.bridge import stop_everything
from brain.health import damage_note
from brain.health.anomaly import BrainAnomaly, BrainIntegrityError
from brain.health.integrity_retry import DATABASE_FAULTS
from brain.health.json_io import write_json
from brain.health.report import report_anomaly, report_io_fault
from brain.health.unreadable import _database_copies_ok, database_is_held
from brain.memory.embedding_backfill import LEGACY_EMBEDDINGS_DB_FILENAME
from brain.utils.damaged_files import is_skipped_dir_name, relative_to_persona
from brain.utils.file_ops import delete_file, replace_file, stat_path
from brain.utils.sqlite_open import (
    PAIR_DATABASES,
    CopyStoppedError,
    DatabaseFile,
    check_database_file,
    check_search_index,
    clear_change_log,
    copy_database,
    database_copy_path,
    database_file_state,
    database_older_copy_path,
    hand_over_a_refused_copy,
    hand_over_lost_changes,
    lost_changes,
    newest_copy_counter,
    open_copy_source,
    refuse_until_put_back,
    remove_database_files,
    stored_counter,
)
from brain.utils.time import iso_utc
from brain.works.location import retire_guard

logger = logging.getLogger(__name__)

# Content-addressed uploads: no database lives there, and the walk would be long on a large persona (spec 8.2).
_BLOB_DIRS = frozenset({"images", "files"})
_FAILURES = (*DATABASE_FAULTS, OSError, BrainIntegrityError)


def database_files(persona_dir: Path) -> list[Path]:
    """Every database of the persona folder, sorted: the files named ``*.db`` in it and its subfolders, and the ``*.db`` paths
    whose copy (``*.db.bak1``) is there though the file is not, without the skipped folders (``is_skipped_dir_name``, ``images``,
    ``files``) at the root and without the legacy ``embeddings.db``. Symlinked folders are not followed; a folder that cannot be
    listed is logged."""

    def unlistable(exc: OSError) -> None:
        logger.warning("database walk: cannot list %s: %s", exc.filename, exc)

    found: set[Path] = set()
    for root, dirs, files in os.walk(persona_dir, onerror=unlistable):
        if Path(root) == persona_dir:
            dirs[:] = [d for d in dirs if d.casefold() not in _BLOB_DIRS and not is_skipped_dir_name(d)]
        for name in files:
            if name.casefold().endswith(".db.bak1"):
                name = name[: -len(".bak1")]
            folded = name.casefold()
            if folded.endswith(".db") and folded != LEGACY_EMBEDDINGS_DB_FILENAME:
                found.add(Path(root) / name)
    return sorted(found)


def copy_databases(
    persona_dir: Path, should_stop: Callable[[], bool] | None = None, stop_clearing: Callable[[], bool] = lambda: False
) -> bool:
    """Copy every database of the persona folder to its ``.bak1``; False if the pair was discarded because one of the two was
    written while they were being copied (every other database is still copied). After ``should_stop`` turns true no further
    copy starts, and one under way with steps left ends at its next step, with nothing of it published. ``stop_clearing`` is the same question for
    the clearing of the change logs, asked apart because a clearing cut short is no copy cut short. The pair is copied as one when both are there; a lone member is copied like any other and no record is written,
    and when one member is emptied, cannot be looked at or may not replace its copy (:func:`_may_not_copy`), neither is
    copied."""
    stopping = should_stop if should_stop is not None else (lambda: False)
    databases = database_files(persona_dir)
    pair = [persona_dir / name for name in PAIR_DATABASES]
    pair_kept = True
    handled: list[Path] = []
    for db in databases:  # what a killed run left is not room that is taken (:func:`_make_room`)
        for copy in (database_copy_path(db), database_older_copy_path(db)):
            remove_database_files(_temp(copy))
    if any(db in databases for db in pair) and not stopping():
        handled = pair
        states = [_look(persona_dir, db) for db in pair]
        # one that is not there, with no copy, is not compared: it has nothing to replace, and it can be one being made
        present = [db for db, state in zip(pair, states, strict=True) if state is DatabaseFile.PRESENT]
        if not any(state in (DatabaseFile.EMPTIED, None) for state in states) and not _may_not_copy(persona_dir, present):
            if pair[0] in present:
                _check_memories_index(pair[0])
            if present == pair:
                if _take_older(persona_dir, pair, stopping, databases):
                    pair_kept = _copy_pair(persona_dir, pair, stopping, stop_clearing)
            else:
                for db in present:
                    _copy_one(persona_dir, db, stopping)
    for db in databases:
        if db in handled:
            continue
        if stopping():
            break
        try:
            with retire_guard(persona_dir, db):
                if _look(persona_dir, db) is DatabaseFile.PRESENT and _take_older(persona_dir, [db], stopping, databases):
                    _copy_one(persona_dir, db, stopping)
        except OSError as exc:  # the guard's lock file
            _report(persona_dir, db, exc)
    return pair_kept


def _look(persona_dir: Path, db: Path) -> DatabaseFile | None:
    """``database_file_state`` with its findings reported: an emptied database as damage, a file that cannot be looked at as an
    I/O fault (None).

    Accepted edge (#838 B42 case 7, S197): the copy of an old ``data/works.db`` that an older version of the app retired
    without its copy reads as emptied here and brings one stop, with nothing lost."""
    try:
        state = database_file_state(db)
    except OSError as exc:
        _report(persona_dir, db, exc)
        return None
    if state is DatabaseFile.EMPTIED:
        relative = relative_to_persona(persona_dir, db).as_posix()
        logger.warning("database %s is missing or empty while a copy of it exists; the copy is left as it is", db)
        report_anomaly(
            persona_dir,
            BrainAnomaly(
                timestamp=datetime.now(UTC),
                file=relative,
                kind="sqlite_integrity_fail",
                action="alarmed_unrecoverable",
                quarantine_path=None,
                likely_cause="unknown",
                detail="the database file is missing or empty while a copy of it exists; the copy is left as it is",  # wording: owner, end of build
            ),
            failure_of=db,
        )
        _act_on_emptied(persona_dir, db, relative)
    return state


def _act_on_emptied(persona_dir: Path, db: Path, relative: str) -> None:
    """The job's finding goes where any detector's goes (spec 8.3, 8.5): the stop for a database that stops the app, the refusal
    of its opens for a rebuildable one."""
    if relative in damage_note.REBUILDABLE_DATABASES:
        refuse_until_put_back(db)
    elif relative in damage_note.STOPPING_DATABASES:
        stop_everything.stop_for_damage(persona_dir, damage_note.databases_to_note(relative), "hourly copy")


def _may_not_copy(persona_dir: Path, present: list[Path]) -> bool:
    """Whether the comparison of ``present`` with their change logs and the pair record says that no copy of the pair may be
    replaced: one lost changes, which is damage as at an open, or one could not be compared (reported; a pair record that
    cannot be read under its own name, as at the open)."""
    for db in present:
        try:
            finding = lost_changes(db, database_is_held, beside_writers=True)
        except _FAILURES as exc:
            _report(persona_dir, persona_dir / dev_constants.DB_PAIR_RECORD_FILENAME if isinstance(exc, OSError) else db, exc)
            return True
        if finding is not None:
            hand_over_lost_changes(db, finding, finder="hourly copy")
            return True
    return False


def _check_memories_index(db: Path) -> None:
    """The check of the memories' search index, made each time before ``memories.db`` is copied (#838 B90). A failure does not
    stop the copy."""
    try:
        check_search_index(db, once=False, finder="hourly copy")
    except (sqlite3.Error, BrainIntegrityError) as exc:  # held or refused: the copy meets and reports what is wrong
        logger.warning("the search index of %s was not checked (%s)", db, exc)


def _temp(copy: Path) -> Path:
    """Where a copy is made before it replaces ``copy`` (``<name>.bak1`` or ``<name>.bak2``). A fixed name: only the persona's one
    bridge runs the job, and the next run that makes that copy removes what a killed one left. It does not end in ``.db``, so the
    walk does not take it for a database."""
    return copy.with_name(copy.name + ".tmp")


def _accept_copy(copy: Path, db: Path) -> None:
    """The one place a finished copy of ``db`` is accepted as its next ``.bak1`` or ``.bak2``: it raises when the copy must not
    replace the old one. That is the integrity check, which reads the whole copy (spec 8.3), and a copy with no table: ``db`` had bytes when
    the job looked at it, so it was emptied since. A database still being created waits for the next run.

    No side file that takes room appears beside the copy (#838 B101): the check runs on the job's own file, whose list of
    tables it edits and rolls back (#838 B100), and the look for a table reads it read-only and immutable."""
    check_database_file(copy, caller=f"database copy of {db.name}", own_copy=True)
    with closing(open_copy_source(copy, "&immutable=1")) as conn:
        if conn.execute("SELECT 1 FROM sqlite_master LIMIT 1").fetchone() is None:
            raise BrainIntegrityError(str(db), "the copy holds no tables; the database was emptied while it was copied")


def _publish(temp: Path, copy: Path) -> None:
    replace_file(temp, copy)  # atomic-write: ok -- publishes a finished, accepted database copy by rename


def _report(persona_dir: Path, db: Path, exc: BaseException, *, note: str | None = None, look_again: bool = True) -> None:
    logger.warning("database copy failed or was discarded for %s (%s)", db, exc)
    file = relative_to_persona(persona_dir, db).as_posix()
    report_io_fault(persona_dir, db, exc, file=file, note=note, look_again=look_again)


def _older_is_due(db: Path) -> bool:
    """Whether the older copy of ``db`` is missing or a day old, by the wall clock against the file's own time. A time more than
    a day ahead counts too: a clock set far back."""
    there = stat_path(database_older_copy_path(db))
    return there is None or abs(time.time() - there.mtime_ns / 1e9) >= dev_constants.DB_OLDER_COPY_AGE_HOURS * 3600


def _bytes(paths: Iterable[Path]) -> int:
    """The size of those of ``paths`` that are there, together."""
    return sum(there.size for path in paths if (there := stat_path(path)) is not None)


def _page_size(db: Path) -> int:
    """The page size of ``db``, read from its current copy, which has the same one, with no side file; 0 with no copy that can
    be read (no older copy is removed beside such a one)."""
    try:
        with closing(open_copy_source(database_copy_path(db), "&immutable=1")) as conn:
            return conn.execute("PRAGMA page_size").fetchone()[0]
    except sqlite3.Error:
        return 0


def _copy_need(databases: list[Path]) -> int:
    """The room a new copy of ``databases`` (one database, or the pair) needs: each database and its ``-wal`` (build answer
    B99), and what the copy writes besides (B101): one page of each, for the temporary copy's journal, and for the pair the pair
    record."""
    record = [databases[0].parent / dev_constants.DB_PAIR_RECORD_FILENAME] if len(databases) > 1 else []
    live = [p for db in databases for p in (db, db.with_name(db.name + "-wal"))]
    return _bytes(live + record) + sum(map(_page_size, databases))


def _make_room(persona_dir: Path, databases: list[Path]) -> bool:
    """Before the current copy of ``databases`` (one database, or the pair), whose live files are open and have been read, so
    that their ``-shm`` is counted as used: remove their older copies when the disk has no room for the new one, removing them
    makes it, and every current copy of them is one a restore could go back to (build answers B99, B101). The look decides,
    whatever the copy then does. True when they were removed: the caller then calls :func:`_report_removed` once the copy was
    tried, so that the row takes none of the freed room."""
    olders = [database_older_copy_path(db) for db in databases]
    try:
        need, free = _copy_need(databases), shutil.disk_usage(persona_dir).free
        if free < need <= free + _bytes(olders):
            if _database_copies_ok(persona_dir, [relative_to_persona(persona_dir, db).as_posix() for db in databases]):
                for older in olders:
                    delete_file(older)  # if the pair's second cannot be removed, the row is that failure's alone
                return True
    except OSError as exc:
        _report(persona_dir, databases[0], exc)
    return False


def _report_removed(persona_dir: Path, databases: list[Path]) -> None:
    names = " and ".join(relative_to_persona(persona_dir, db).as_posix() for db in databases)
    no_room = OSError(errno.ENOSPC, "not enough free space for the current copy", str(persona_dir))
    note = f"the older copy of {names} was removed to make room for the new current copy"  # wording: owner, end of build
    _report(persona_dir, databases[0], no_room, note=note, look_again=False)


def _take_older(persona_dir: Path, databases: list[Path], stopping: Callable[[], bool], every: list[Path]) -> bool:
    """When an older copy of ``databases`` (one database, or the pair) is due, copy each current copy over its older one (build
    answer B92), all or none. False only when ``stopping`` cut it: no further copy starts. A failure is reported and leaves the
    older copy, and the current copy is still to be made. No room is such a failure: after it the disk must still hold the
    largest current copy that any of ``every`` database, or the pair, needs next."""
    temps = [_temp(database_older_copy_path(db)) for db in databases]
    at = databases[0]  # the database a failure is reported for
    try:
        if not any(_older_is_due(db) for db in databases) or any(stat_path(database_copy_path(db)) is None for db in databases):
            return True
        # an empty record may mean two current copies of two moments: the older ones stay
        if len(databases) > 1 and any(newest_copy_counter(db) is None for db in databases):
            return True
        # What a current copy will hold is its database and the -wal; a long -wal overstates it, which leaves out the older
        # copy rather than the current one.
        pair = [persona_dir / name for name in PAIR_DATABASES]
        largest = max(map(_copy_need, [pair, *([db] for db in every)]))
        # the older copy is written from the current one, and its rename frees the one it replaces
        left = shutil.disk_usage(persona_dir).free - _bytes(map(database_copy_path, databases))
        if left + _bytes(map(database_older_copy_path, databases)) < largest:
            raise OSError(errno.ENOSPC, "not enough free space for it and the next current copy", str(persona_dir))
        for at, temp in zip(databases, temps, strict=True):
            remove_database_files(temp)
            # immutable: nothing appears beside the current copy
            with closing(open_copy_source(database_copy_path(at), "&immutable=1")) as source:
                copy_database(source, temp, stopping)
        for at, temp in zip(databases, temps, strict=True):
            _accept_copy(temp, at)
        for at, temp in zip(databases, temps, strict=True):
            _publish(temp, database_older_copy_path(at))
    except CopyStoppedError:
        return False
    except _FAILURES as exc:
        _report(persona_dir, at, exc, note="the older copy was not taken")  # wording: owner, end of build
    finally:
        for temp in temps:
            remove_database_files(temp)
    return True


def _copy_one(persona_dir: Path, db: Path, stopping: Callable[[], bool]) -> None:
    temp = _temp(database_copy_path(db))
    removed = False
    refused: BaseException | None = None
    try:
        remove_database_files(temp)
        with closing(open_copy_source(db)) as source:
            source.execute("SELECT 1 FROM sqlite_master LIMIT 1").fetchall()  # makes the ``-shm`` the look counts
            removed = _make_room(persona_dir, [db])
            copy_database(source, temp, stopping)
        _accept_copy(temp, db)
        _publish(temp, database_copy_path(db))
    except CopyStoppedError:
        pass  # no failure: the old copy stays
    except _FAILURES as exc:
        _report(persona_dir, db, exc)
        refused = exc
    finally:
        remove_database_files(temp)
        if removed:
            _report_removed(persona_dir, [db])
    if refused is not None:  # last: in the bridge it may not return, and the repair needs the temp's room
        hand_over_a_refused_copy(db, refused)


def record_entry(database: Path, copied_at: str, uri_options: str = "") -> dict:
    """One file's entry in the pair record (spec 8.3): when it was taken, its size and its change counter. ``uri_options``: as
    `open_copy_source`'s."""
    return {"copied_at": copied_at, "size": stat_path(database).size, "counter": stored_counter(database, uri_options)}


def _data_version(conn: sqlite3.Connection) -> int:
    return conn.execute("PRAGMA data_version").fetchone()[0]


def _copy_pair(
    persona_dir: Path, pair: list[Path], stopping: Callable[[], bool], stop_clearing: Callable[[], bool]
) -> bool:
    """Copy the pair as one unit; False if it was discarded because a commit landed while it was being copied."""
    temps = [_temp(database_copy_path(db)) for db in pair]
    at = pair[0]  # the database a failure is reported for
    removed = False
    refused: BaseException | None = None
    try:
        for temp in temps:
            remove_database_files(temp)
        copied_at: list[str] = []
        with closing(open_copy_source(pair[0])) as first:
            at = pair[1]
            with closing(open_copy_source(pair[1])) as second:
                sources = (first, second)
                for db, source in zip(pair, sources, strict=True):
                    at = db
                    source.execute("SELECT 1 FROM sqlite_master LIMIT 1").fetchall()  # makes the ``-shm`` the look counts
                removed = _make_room(persona_dir, pair)  # ahead of the window that a commit throws away
                before, after = [], []
                for db, source in zip(pair, sources, strict=True):
                    at = db
                    before.append(_data_version(source))
                for db, source, temp in zip(pair, sources, temps, strict=True):
                    at = db
                    copied_at.append(iso_utc(datetime.now(UTC)))
                    copy_database(source, temp, stopping)
                for db, source in zip(pair, sources, strict=True):
                    at = db
                    after.append(_data_version(source))
        if before != after:
            for db in pair:
                why = RuntimeError("copy discarded: the database was written while it was being copied")
                _report(persona_dir, db, why, look_again=False)  # it was read
            return False
        for at, temp in zip(pair, temps, strict=True):
            _accept_copy(temp, at)
        record_path = persona_dir / dev_constants.DB_PAIR_RECORD_FILENAME
        record = {db.name: record_entry(temp, when, "&immutable=1") for db, temp, when in zip(pair, temps, copied_at, strict=True)}
        at = pair[0]
        write_json(record_path, {})  # no pair while the two publishes are under way: an empty record reads as none (8.3)
        for at, temp in zip(pair, temps, strict=True):
            _publish(temp, database_copy_path(at))
        at = pair[0]
        write_json(record_path, record)  # last
    except CopyStoppedError:
        pass  # raised before anything was published: the old pair and record stay
    except _FAILURES as exc:
        _report(persona_dir, at, exc)
        refused = exc
    else:  # only when the whole pair is published: up to each copy's own counter, never the live one
        for db in pair:
            clear_change_log(db, record[db.name]["counter"], stop_clearing)
    finally:
        for temp in temps:
            remove_database_files(temp)
        if removed:
            _report_removed(persona_dir, pair)
    if refused is not None:  # last, as in `_copy_one`
        hand_over_a_refused_copy(at, refused)
    return True
