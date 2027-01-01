"""One way to open a store's SQLite connection (consolidation C9 of #465).

MemoryStore, SoulStore, HebbianMatrix, KindledLinkStore and WorksStore each used
to carry their own copy of the same open sequence. It lives here once, in the
order the stores have always run it:

    connect -> integrity check (optional) -> journal mode -> busy_timeout -> change recording (by profile) -> store setup
    -> change recording again if the setup changed the schema

The order is semantic. The pragmas come after the integrity check so that a
corrupt file raises `BrainIntegrityError`, not a pragma error, and the integrity
rows are read before any `row_factory` exists, so they are plain tuples.

Each process's first open of a database of the persona's set runs the integrity check whatever the caller passes, and beside
it the check with the virtual tables out of the list (`full_check_rows`, #838 B100; so do the repair's looks, restored, salvaged
and new copies, dry runs, a mend, and the check again after a failed save). The search
index of ``memories.db`` is checked at an open only when that check names only indexes, and by the bridge at its start (#838
B90). Wherever a check is run (those opens, the health walker, the repair), findings that name only indexes are
mended when no index holds an entry its table lacks, and checked again; what is left is damage (#838 spec 8.5, 8.7). In the
live pair a short ordinary index is damage too while the pair has a verified copy (`_mend_indexes`). A search index that no
mend helps is damage when the file cannot be checked, or cannot be saved into (#838 B89, `_index_beyond_mend`).

A named `OpenProfile` holds what differs between callers: the busy timeout, the
journal mode and its failure policy, autocommit, read-only and change recording. The connections
that are not a store's own schema open (known_names, the memory activation
baseline, the works merge, the FTS health check) come through here too, each with
its own profile. Whether to run the integrity check is NOT part of a profile: it
is a required keyword on every call, so this module decides no check cadence
(each caller passes its own).

Each store keeps its schema, migrations and `row_factory`; it hands them over as
the `setup` callable, which runs inside the close guard. If anything after the
connect raises, the connection is closed and the same exception propagates.

Damage (spec 8.5): every open first looks for the persona folder's damage note and refuses while there is one; a failed
integrity check at an open is what writes it, by way of the stop (`brain.bridge.stop_everything`); and the open writes this
process's run record so that the stop can end it. An open in a `--dry-run` command writes no note and stops nothing: it only
records the database for that command's offer (spec 3.6). Before every connect to a database of the persona's set
`look_before_connect` tests for an empty or missing file, without a connection: one whose copy is there is damage in the same
way, and a `-wal` beside an empty or missing database is kept aside first (spec 8.1).

The other operations on a database that every store shares are written here once too (#838 spec 8.1): `check_integrity`,
`reindex`, `copy_database` (the copy of a live database, with `sqlite3.Connection.backup`) and `move_database_aside` (the mover that
keeps a damaged database set under `damaged_files/`). Each store passes its own path or connection; no store copies one.

The hourly copy job (`brain.health.db_copy`, spec 8.3) looks at each database with `database_file_state` before it connects,
compares the pair with `lost_changes` before it replaces their copies, opens its sources with `open_copy_source` and checks each
copy with `check_database_file`.

Change recording (spec 8.4) and the compare at open (spec 8.6), as build answers B17 and B21 set them. A profile with
`record_changes` (memories.db, hebbian.db) attaches `<folder>/change_log/<name>_changes.db` and installs TEMP triggers on every
ordinary table, before the store's setup and again after it. A layout change whose filling is worked out from the rows themselves
runs with no trigger and no log (`unrecorded_transaction`). Each row change raises the database's one-row `change_counter` and is one row of `<name>_changes` under that
number: the operation, a layout id (`<name>_layouts`: table, key columns, columns), the key `k0..` (the OLD key of an update or
delete, the new key of an insert) and the new row `v0..`; a delete holds the key and the time. The links' decay is the one
change of many rows that is one log row, kind `decay` with its amount in `k0`, and raises the counter by 2 (`decay_links`, build
answer B64). The log columns have no declared type, so SQLite keeps each value's storage class and value and nothing is
encoded. A connection that cannot record installs triggers that only raise the counter, by 2, which leaves a break in the
log's numbers. The open never fails because of the log.
The compare at open (spec 8.6) acts before this connection writes anything: a database behind its log or behind its newest copy
is damage, so the open hands it to the repair (`_hand_over`) and is refused; a database ahead of both by more than one is intact
and makes one copy due. A log that is no database any more is moved aside and a new one made (`_attach_log`). The clustering is
left out (see `_UNRECORDED_TABLES`). A database with no counter gets it at the open, which waits for a lock as any write does; if
it cannot be made, or the layout cannot be read for the triggers, the open fails with the database's error (build answer B28),
and a log held by another process is taken off so that it cannot stop the making (`_install_change_recording`). After the hourly
job publishes a copy of the pair, each log is cleared up to the counter stored in that database's copy, in slices that let go of
the log's lock between them (`clear_change_log`, spec 8.3). The repair applies the logged changes to the copies with
`replay_change_log` (spec 8.7).

Accepted edges of change recording (#838 step 21, P4):
- [B21] on a disk with room to add the peak column (`MemoryStore._finish_open`) but not to fill it, or with a lock taken between
  the two, the store does not open until both can be done.
- [B28] a database with no counter yet that cannot take it (held past the usual wait, a full disk, a disk error, a read-only file
  or folder) does not open, reading included, and everything that needs it fails meanwhile, the start of the app too.
- [S42, S43, B17] changes made without a log row cannot be replayed: until the next good copy a damaged database can be restored
  only from its last copy. A database and its log that both lose their newest changes, and the one change a crash between the two
  commits leaves unlogged, are not seen. A decay of the links is a change like any other here (the links then keep that span's
  weakening too much), but one that lands without its row by such a crash is seen: it counts two.
- [B18 Q2, S42, S137] a database that lost saved changes, whose log cannot be read at the opens that follow: see `_finding`.
- A connection that began without recording stays so until it closes.
- A cleared log keeps its size on disk; SQLite reuses the freed pages.
- [B41, S191] moving a damaged log aside does not move the handle of a process that already has it attached: that process's
  later changes are logged in the moved file, and a replay does not have them; what the replaced file still shows of them is
  found before the restore and offered (`_attach_log`, B65).
- A log that another process locks after the open, or that is damaged past the pages an open reads, fails the data write that
  meets it (spec 8.4: a connection that records never changes a row without its log row).

Accepted edges of `copy_database`: in its one-step form `Connection.backup` retries a locked source without a bound (a stuck holder
stalls the thread that called it; the form that may be stopped fails after the busy timeout, at the read that takes its snapshot); a
rollback-journal source holds its writers off for the whole copy; the copy of a WAL database is itself flagged WAL, so while it is
open it makes `-wal` and `-shm` files beside it, which the last close removes; a crash between the backup and the caller's publish
leaves the temp file (and those sidecars) where the caller put it, so the caller removes them before its next copy.

Accepted edges of `move_database_aside` (#838 s19 E1, P4): in rename mode (`replacement_follows=False`) the sidecars move before the main
file, so a stale journal never meets a fresh database; if the main file's move then fails the sidecars are already in the stamp folder
and the main file is still live. Nothing is deleted and the caller's next try keeps the main file aside in another stamp folder. A
rollback would be a second rename path with its own failure (a failed rollback leaves the same state), so it would narrow the edge and
not remove it. This is safe for the caller that moves a main file this way (`set_change_log_aside`, which raises while any of the set
remains); a caller whose main file must stay readable with no replacement must not rely on it. In link mode the main file is linked first, so a
failed link moves nothing; a sidecar move that fails AFTER the link leaves the extra link and the sidecars already moved in the stamp
folder, the live set as it was, and the function still returns None with the `io_fault` row (the caller starts over; nothing is lost). A
stamp collision (two events in one microsecond) can give the main file and a sidecar different `-<n>` suffixes. The row the mover writes
(kind `sqlite_integrity_fail`, action `kept_aside`) raises the database's alarm on its first row (build answer B5 Q4); an
acknowledgement of that file silences the alarm for the rest of its 7-day window, a later corruption included (the alarm's existing
rule, `alarm.py`).

[#838 s19 E4] A move that fails leaves the empty `damaged_files/<stamp>/` folders the path function made; the 14-day reaper deletes them
with the stamp folder. [#838 s19 E6] `file_ops.replace_file` retries a `PermissionError` (8 attempts, about 1.4 s in all, on every
platform) before the mover gives up, so a caller that holds a lock waits that long on a file another process keeps open
(Windows).
"""

from __future__ import annotations

import enum
import errno
import json
import logging
import math
import os
import re
import shutil
import signal
import sqlite3
import subprocess
import tempfile
import threading
import time
from collections.abc import Callable, Iterable, Iterator
from contextlib import closing, contextmanager, nullcontext, suppress
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple, NoReturn

from brain import dev_constants
from brain.health import integrity_retry
from brain.utils.atomic_write import copy_synced, flushing_handle
from brain.utils.damaged_files import (
    KeepAside,
    keep_aside_decision,
    link_aside,
    move_aside,
    relative_to_persona,
)
from brain.utils.file_lock import file_lock
from brain.utils.file_ops import (
    delete_file,
    is_writable,
    make_dirs,
    make_writable,
    read_bytes_at,
    stat_path,
    write_bytes_at,
)
from brain.utils.log_throttle import warn_throttled, without_messages
from brain.utils.sqlite_program import bundled_sqlite3
from brain.utils.time import _filename_safe_timestamp

if TYPE_CHECKING:
    from brain.health.anomaly import BrainIntegrityError
    from brain.health.json_io import DryRunReads

logger = logging.getLogger(__name__)


class PrivateTextConnection(sqlite3.Connection):
    """The ``factory=`` of every ``sqlite3.connect`` in the brain (#930, #939).

    For a text that is not valid UTF-8, the driver raises an error that quotes it. That text is a memory, and the error is
    written to logs, `/health`, tool results and records. Here it is the same error type without the text.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.text_factory = _decode_text


def _decode_text(raw: bytes) -> str:
    try:
        return str(raw, "utf-8")
    except UnicodeDecodeError:
        pass  # raised outside the handler: Python's own error holds the text too, and would be kept as the context
    del raw  # a traceback that shows local variables would show it
    raise DamagedTextError("Could not decode to UTF-8 (text left out)")


def may_heal(exc: Exception) -> bool:
    """True when the same read or write can work later: an operational error, or damage, which the app repairs (#838 8).
    Not a text that is not UTF-8, which no later read can heal."""
    if isinstance(exc, DamagedTextError):
        return False
    return isinstance(exc, sqlite3.OperationalError) or (
        isinstance(exc, integrity_retry.DATABASE_FAULTS) and integrity_retry.is_damage(exc)
    )


class DamagedTextError(sqlite3.OperationalError):
    """A stored text is not valid UTF-8. The driver's own error type, told apart because no later read can heal it (#992)."""


# The only journal-mode statements this module runs: the profile picks one by name, so no other text reaches the PRAGMA.
_JOURNAL_STATEMENTS = {"WAL": "PRAGMA journal_mode = WAL", "DELETE": "PRAGMA journal_mode = DELETE"}
# (journal_mode, wal_fallback) pairs a profile may hold. Only a failing WAL statement may be ignored; None leaves the file's
# journal mode as it is.
_JOURNAL_POLICIES = frozenset({("WAL", True), ("WAL", False), ("DELETE", False), (None, False)})

# The two databases that are recorded, compared at open and copied and restored together (spec 8.3, 8.4, S14).
PAIR_DATABASES = ("memories.db", "hebbian.db")
_LOG_SCHEMA = "chg_log"  # the name the log file is attached as
_COUNTER_TABLE = "change_counter"
_TRIGGER_PREFIX = "chg_"
_RECORDING_MARK = "chg_recording"  # a TEMP table: this connection asked for its changes to be recorded
# The first statement of every trigger: what one row change adds to the counter. The links' decay adds by two, once.
_COUNT_RECORDED = f"UPDATE {_COUNTER_TABLE} SET seq = seq + 1"
_COUNT_BY_TWO = f"UPDATE {_COUNTER_TABLE} SET seq = seq + 2"
# The links' decay (spec 8.4, B64): the one statement that the write and the replay both run.
_LINKS_TABLE = "hebbian_edges"
_DECAY = f"UPDATE main.{_LINKS_TABLE} SET weight = MAX(weight - ?, 0.0)"  # noqa: S608 (own names)
# What a refused open of a rebuildable database found damaged says.
_PUT_BACK_PENDING = "refused: this database is damaged. The app replaces it while it is running."
# [#838 B18 Q1] Left out of the change log, recorded and counted by nobody: the clustering, which the six-hourly job computes
# afresh from the embeddings and which nothing reads today. After a restore the memories keep the copy's clustering (replayed
# memories have none until that job), and memories added back from a damaged file (S68) can carry a newer pass's group number.
# If something starts to read the clustering, look at all of this again. Every other column, one added later too, is recorded.
_UNRECORDED_TABLES = frozenset({"cluster_centroids"})
_UNRECORDED_COLUMNS = {"memories": frozenset({"cluster_id", "cluster_model_id"})}
# The pair record's counters, per record path, with the stat key of the bytes they came from (read once per process, and again when
# the file changes).
_pair_counters: dict[str, tuple[object, dict[str, int]]] = {}
# The findings of the compare that say the database lost committed changes (spec 8.6), with what the refused open and the row say.
_LOST_CHANGES = {
    "log_ahead": "the database is older than the app's own records of it. Changes that were recorded are missing from it.",
    "behind_copy": "the database is older than the app's own records of it. Its newest backup is newer than it.",
}
# Errors that say nothing about what a file holds: a mend or a replay that meets one fails and is made again (spec 8.7 (d)).
# Any other error of applying a log row says the log cannot be replayed; any other error of a mend leaves the damage standing.
# One that never goes away (a full or read-only disk, PERM, NOLFS) is tried again without end.
_NOT_THE_FILES_FAULT = frozenset(
    {sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED, sqlite3.SQLITE_FULL, sqlite3.SQLITE_NOMEM, sqlite3.SQLITE_CANTOPEN,
     sqlite3.SQLITE_IOERR, sqlite3.SQLITE_READONLY, sqlite3.SQLITE_PROTOCOL, sqlite3.SQLITE_PERM, sqlite3.SQLITE_NOLFS,
     sqlite3.SQLITE_INTERRUPT}
)


@dataclass(frozen=True)
class OpenProfile:
    """What differs between callers of the shared open."""

    # None: no timeout argument and no busy_timeout pragma, so `sqlite3.connect`'s own default wait (5 s) applies.
    busy_timeout_s: float | None
    # True: a failing `PRAGMA journal_mode = WAL` is ignored (in-memory databases
    # reject WAL). False: the failure propagates.
    wal_fallback: bool = True
    journal_mode: str | None = "WAL"
    # True: `isolation_level=None`, so the caller starts its own transactions.
    autocommit: bool = False
    # True: a `mode=ro` URI, which never creates the file. It sets no journal mode.
    read_only: bool = False
    # True: every row change is written to the database's change log and the compare of spec 8.6 runs at open.
    record_changes: bool = False

    def __post_init__(self) -> None:
        if (self.journal_mode, self.wal_fallback) not in _JOURNAL_POLICIES:
            raise ValueError(f"no such journal policy: {(self.journal_mode, self.wal_fallback)!r}")
        if self.read_only and self.journal_mode is not None:
            raise ValueError("a read-only open sets no journal mode")
        if self.read_only and self.record_changes:
            raise ValueError("a read-only open records no changes")


# Built when a store opens, not at import, so the dev constant is read on every open (#528), as
# `memories_profile()` already does for MemoryStore.
def default_profile() -> OpenProfile:
    return OpenProfile(dev_constants.SQLITE_STORE_BUSY_TIMEOUT_S)


def strict_wal_profile() -> OpenProfile:
    return OpenProfile(dev_constants.SQLITE_STORE_BUSY_TIMEOUT_S, wal_fallback=False)


@contextmanager
def close_on_error(conn: sqlite3.Connection) -> Iterator[sqlite3.Connection]:
    """Close `conn` and re-raise the same exception if the body raises anything.

    `BaseException`, so a KeyboardInterrupt during an open releases the handle too.
    A second `close()` on a closed sqlite3 connection does nothing, so this is safe
    after a path that already closed it. A `sqlite3.Error` from the close itself is
    swallowed (and logged at debug, so a leaked handle can be found) so it cannot
    replace the exception being propagated.
    """
    try:
        yield conn
    except BaseException:
        try:
            conn.close()
        except sqlite3.Error:
            logger.debug("closing the connection after a failed open also failed", exc_info=True)
        raise


def check_integrity(conn: sqlite3.Connection, db_path: str | Path, *, caller: str, full: bool = False) -> None:
    """Run `PRAGMA integrity_check` (with the transient-error retry) and raise
    `BrainIntegrityError` if the result is not ok.

    ``full`` (#838 B100): `full_check_rows` runs beside it, whatever it said, and the rows of both count together: the file is
    sound, or has nothing wrong but indexes, only when both say so. A full check that cannot be made is no damage and not
    "sound"; damage the plain check reported stands when the full one could not be made. A plain check that raised SQLite's error beside full rows that
    show damage raises those rows, so that no search index is mended over it; else its own error stands, marked
    ``full_check_made`` when the full check ran.

    Does not close `conn`; the caller's close guard does. Exported so that a
    scheduler can run the same check without copying this block.
    """
    from brain.health.anomaly import BrainIntegrityError

    try:
        result = integrity_retry.run_integrity_check_with_retry(conn, db_path, caller=caller, beside_full=full)
    except BrainIntegrityError as first:
        if full and not is_lock_error(first.__cause__) and not integrity_retry.is_damage(first):
            try:
                beside = _full_check(conn, db_path)
            except BrainIntegrityError as second:
                if integrity_retry.is_damage(second):
                    raise second from None
            else:
                if _shows_damage(db_path, beside):
                    raise BrainIntegrityError(str(db_path), "; ".join(beside)) from None
                first.full_check_made = True
        raise
    rows = [str(row[0]) for row in result]
    if full:
        try:
            rows += _full_check(conn, db_path)
        except BrainIntegrityError as exc:
            if integrity_retry.is_damage(exc) or not _shows_damage(db_path, rows):
                exc.plain_passed = True  # the open would have got past the check: it fails as at a later step
                raise
    wrong = [row for row in dict.fromkeys(rows) if row != "ok"]
    if wrong or "ok" not in rows:
        raise BrainIntegrityError(str(db_path), "; ".join(wrong))


def _shows_damage(db_path: str | Path, rows: list[str]) -> bool:
    """True when a check's rows say damage that no mend of an index is for."""
    from brain.health.anomaly import BrainIntegrityError

    wrong = [row for row in rows if row != "ok"]
    found = BrainIntegrityError(str(db_path), "; ".join(wrong))
    return not all(_INDEX_ONLY_ROW.match(row) for row in wrong) and integrity_retry.is_damage(found)


def _full_check(conn: sqlite3.Connection, db_path: str | Path) -> list[str]:
    """`full_check_rows`, its errors as `run_integrity_check_with_retry` raises the plain check's."""
    from brain.health.anomaly import BrainIntegrityError

    try:
        return full_check_rows(conn)
    except UnicodeDecodeError as exc:  # SQLite's own error text quotes bytes of a damaged file: damage
        raise BrainIntegrityError(str(db_path), f"SQLite's error text is not valid UTF-8: {exc}") from None
    except (sqlite3.Error, MemoryError) as exc:  # no memory for a private copy: a check that could not be made
        raise BrainIntegrityError(str(db_path), str(exc) or "out of memory") from exc


def full_check_rows(conn: sqlite3.Connection) -> list[str]:
    """What the integrity check finds wrong with the virtual tables out of the list of tables ([] for nothing, and for a file
    that has none, which needs no second check) (#838 B100).

    With a virtual table first in SQLite's order of tables, its own check leaves out the list of free pages and the pages in
    no table (issue 1021): a list that names a page in use then answers "ok", and the next write goes over that page. The
    entries are taken out inside a transaction, or a savepoint in the caller's, that is always rolled back; the search indexes
    themselves are not looked at. A connection that may not write checks a private copy, and its file stays unwritten.

    What stays (issue 1021): this is a check made at moments. A list damaged after one is written onto until the next."""
    listed = "SELECT 1 FROM main.sqlite_schema WHERE type = 'table' AND rootpage = 0"
    if conn.execute(listed).fetchone() is None:
        return []
    try:
        return _check_without_virtual_tables(conn)
    except sqlite3.OperationalError as exc:  # read-only: the edit of the list is refused
        if not _is_read_only_refusal(exc):
            raise
    with closing(sqlite3.connect("", factory=PrivateTextConnection)) as copy:  # SQLite's own temporary database
        # Its cache stays at SQLite's small default and the rest goes to its temporary file: memory does not grow with the
        # database. That takes the database's size of room for as long as the check runs; with none it cannot be made.
        with _read_snapshot(conn):  # a held file fails after the wait; the backup alone would try for ever
            conn.backup(copy)
        try:
            return _check_without_virtual_tables(copy)
        except sqlite3.OperationalError as exc:
            if not _is_read_only_refusal(exc):
                raise
    # A header's "write version" from a newer SQLite, or a damaged byte of it, forbids every write, to a copy too, and SQLite's
    # own temporary database cannot have it set back: a copy in a file of a folder of our own, gone after the check.
    with tempfile.TemporaryDirectory() as folder:
        other = Path(folder) / "full_check"  # no saved file of the app's: it takes no database's name
        with _read_snapshot(conn):
            copy_database(conn, other)
        write_bytes_at(other, 18, b"\x01\x01")
        with closing(sqlite3.connect(other, factory=PrivateTextConnection)) as copy:
            return _check_without_virtual_tables(copy)


def _is_read_only_refusal(exc: sqlite3.OperationalError) -> bool:
    return getattr(exc, "sqlite_errorcode", 0) & 0xFF == sqlite3.SQLITE_READONLY


def _check_without_virtual_tables(conn: sqlite3.Connection, pragma: str = integrity_retry.EVERY_ROW) -> list[str]:
    own = not conn.in_transaction
    defensive = conn.getconfig(sqlite3.SQLITE_DBCONFIG_DEFENSIVE)  # it refuses the edit; some builds have it on
    spill = conn.execute("PRAGMA cache_spill").fetchone()[0]

    def undo() -> None:
        if not conn.in_transaction:
            return  # a full disk or a disk fault has rolled the whole transaction back
        if own:
            conn.execute("ROLLBACK")  # never a RELEASE, which commits and rewrites the file's first page
        else:
            conn.execute("ROLLBACK TO full_check")  # first: a RELEASE alone would keep the edit
            conn.execute("RELEASE full_check")

    conn.setconfig(sqlite3.SQLITE_DBCONFIG_DEFENSIVE, False)
    try:
        conn.execute("PRAGMA cache_spill=OFF")  # no page reaches the file, and readers go on
        conn.execute("BEGIN IMMEDIATE" if own else "SAVEPOINT full_check")
        try:
            conn.execute("PRAGMA writable_schema=ON")
            conn.execute("DELETE FROM main.sqlite_schema WHERE type = 'table' AND rootpage = 0")
            conn.execute("PRAGMA writable_schema=RESET")  # only this makes SQLite read the list again
            rows = [str(row[0]) for row in conn.execute(pragma).fetchall()]
            undo()
        except BaseException:  # an undo that failed too is made once more
            with suppress(*integrity_retry.DATABASE_FAULTS):  # the first error stays
                undo()
            raise
        finally:
            conn.execute("PRAGMA writable_schema=RESET")
    finally:
        conn.execute(f"PRAGMA cache_spill={int(spill)}")
        conn.setconfig(sqlite3.SQLITE_DBCONFIG_DEFENSIVE, defensive)
    return [row for row in rows if row != "ok"]


@contextmanager
def _read_snapshot(conn: sqlite3.Connection) -> Iterator[None]:
    """One read snapshot for the body: without it a commit by another process starts a backup over."""
    conn.execute("BEGIN")
    try:
        conn.execute("SELECT 1 FROM sqlite_master LIMIT 1").fetchall()  # the read that takes it
        yield
    finally:
        conn.rollback()


class DatabaseFile(enum.Enum):
    """What :func:`database_file_state` found at a database's path."""

    PRESENT = "present"  # a file with bytes in it: open it and check it
    NEW = "new"  # missing or zero bytes, and no copy: a database not filled yet
    EMPTIED = "emptied"  # missing or zero bytes while a copy of it exists: damaged


def database_copy_path(db_path: str | Path) -> Path:
    """Where the copy of a database is kept: ``<name>.bak1``, by the one builder of backup names (``json_io._backups``)."""
    from brain.health.json_io import _backups

    return _backups(Path(db_path))[0]


def database_older_copy_path(db_path: str | Path) -> Path:
    """Where the older copy of a database is kept: ``<name>.bak2``, taken once a day from the copy (build answer B92)."""
    from brain.health.json_io import _backups

    return _backups(Path(db_path))[1]


def database_file_state(db_path: str | Path) -> DatabaseFile:
    """Look at a database file by existence and size, with no connection (#838 build answer B14). Run it BEFORE anything connects:
    SQLite takes a zero-byte or missing file for an empty database, passes it in ``integrity_check``, and deletes a ``-wal`` beside
    it. An ``OSError`` from the look is an I/O fault, not damage, and propagates.

    [#838 s20 E5] Accepted edges (P4): a person who deletes one database file by hand to start it afresh is told it is damaged
    unless they delete its copy too, and for ``memories.db`` or ``hebbian.db`` its change log as well, which would otherwise be
    ahead of the new file; before the first copy exists an emptied file reads as new.

    Accepted edge (#838 B42 case 6, S197): a hand-made link of a database to a disk that is not there counts as missing, so the
    copy takes its place; the file on the other disk stays as it is and the app does not go back to it. The app makes no such
    link."""
    main = stat_path(db_path)
    if main is not None and main.size > 0:
        return DatabaseFile.PRESENT
    return DatabaseFile.NEW if stat_path(database_copy_path(db_path)) is None else DatabaseFile.EMPTIED


def look_before_connect(db_path: str | Path, caller: str, dry_refuse: Callable[..., NoReturn] | None = None) -> bool:
    """Run before every connect to a database of the persona's own set (spec 8.1, 8.5; build answers B14, B27); True when there
    is a file with bytes in it, False for a database not filled yet.

    A ``-wal`` beside an empty or missing main file is kept aside (with its ``-shm``) first, by the mover: it can hold committed
    changes and a connect would delete it; a ``-journal`` is left. The ``-wal`` is looked for BEFORE the main file, because a
    database being created writes its main file before it has a ``-wal``. A database that is empty or missing while its copy is
    there is damage (``check_failed``) and raises ``BrainIntegrityError``. A look that fails, or a ``-wal`` that cannot be kept
    aside, is an I/O fault: one row, and ``sqlite3.OperationalError``. Two first opens at once do not move the log the other
    has made: see :func:`_keep_log_aside` (build answer B36).

    ``dry_refuse`` is a ``--dry-run`` command's (spec 3.6): nothing is moved, reported or connected to; an empty or missing
    database that has a ``-wal``, or whose copy is there, is handed to it."""
    from brain.health import damage_note
    from brain.health.anomaly import BrainIntegrityError

    db_path = Path(db_path)
    persona_dir = damage_note.persona_dir_of(db_path)
    wal = db_path.with_name(db_path.name + "-wal")
    try:
        had_wal = stat_path(wal) is not None
        state = database_file_state(db_path)
        if had_wal and state is not DatabaseFile.PRESENT:
            if dry_refuse is not None:
                dry_refuse("the database file is missing or empty, but its unsaved-changes file is still there")
            state = _keep_log_aside(db_path, persona_dir, wal)
    except OSError as exc:
        if dry_refuse is None:
            from brain.health.report import report_io_fault

            report_io_fault(persona_dir, db_path, exc, file=damage_note.relative_name(persona_dir, db_path))
        else:
            from brain.health import question_notice

            question_notice.note(db_path, persona_dir)  # a dry run: named in its report, nothing written
        raise sqlite3.OperationalError(f"unable to open database file: {exc}") from exc
    if state is DatabaseFile.EMPTIED:
        exc = BrainIntegrityError(
            str(db_path), "the database file is missing or empty, although a backup copy of it exists"
        )
        if dry_refuse is not None:
            dry_refuse(exc.detail)
        check_failed(db_path, exc, finder=caller)
        raise exc
    return state is DatabaseFile.PRESENT


def _keep_log_aside(db_path: Path, persona_dir: Path, wal: Path) -> DatabaseFile:
    """Keep the ``-wal`` (and ``-shm``) beside an empty or missing database aside, and return the state the database is then in.

    Only a process about to do this takes the lock, on the ``-wal``'s own path: some callers already hold the database's lock.
    Under it both are looked at again, so the log another opener has made meanwhile stays. The ``-shm`` goes first. A move that
    fails raises ``OSError`` only when a fresh look still finds no database."""
    with file_lock(wal):
        had_wal = stat_path(wal) is not None
        state = database_file_state(db_path)
        if not had_wal or state is DatabaseFile.PRESENT:
            return state
        move_database_aside(db_path, persona_dir, replacement_follows=False, sidecars=("-shm", "-wal"))
        if stat_path(wal) is None:
            return state
        state = database_file_state(db_path)
        if state is not DatabaseFile.PRESENT:
            raise OSError(
                errno.EIO, "the unsaved-changes file beside a missing or empty database could not be set aside", str(wal)
            )
        return state


def is_lock_error(exc: BaseException) -> bool:
    """True when `exc` says a database was held by someone else (SQLITE_BUSY or SQLITE_LOCKED, extended codes included)."""
    code = getattr(exc, "sqlite_errorcode", None)
    if isinstance(code, int):
        return (code & 0xFF) in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED)
    message = str(exc).lower()
    return "locked" in message or "busy" in message


# ---- The damage note: refusal, detection and the run record (#838 spec 8.5) -------------------------------------------------

# Set by `nell supervisor repair` alone, after it has the start lock: its own opens pass the note.
_repair_process = False
# Rebuildable databases found damaged without a check at the open: their opens are refused in this process.
_put_back_pending: set[str] = set()
# (persona folder, pid) for which this process has written its run record.
_run_recorded: set[tuple[str, int]] = set()


def mark_repair_process() -> None:
    """Let this process open databases while the damage note exists. For the repair process only."""
    global _repair_process
    _repair_process = True


# Set by the tool server alone: every reply waits for it, so its first opens keep the plain check (#838 B100).
_tool_server = False


def mark_tool_server() -> None:
    global _tool_server
    _tool_server = True


def _never_set_up(connect: Callable[[], sqlite3.Connection], db_path: str | Path) -> bool:
    """The one first open of the tool server that runs the full check: a ``memories.db`` with no change counter, which no store
    of ours has set up (the shipped app's file). A look that fails cannot tell, so the full check runs."""
    if Path(db_path).name != PAIR_DATABASES[0]:
        return False
    try:
        with closing(connect()) as conn:
            return not _has_counter(conn)
    except integrity_retry.DATABASE_FAULTS:
        return True


def first_open_is_due(db_path: str | Path) -> bool:
    """Whether this process has not checked ``db_path`` yet (the health walker's full check of ``works.db``)."""
    return str(Path(db_path).absolute()) not in _checked


def refuse_until_put_back(db_path: str | Path) -> None:
    """Refuse this process's later opens of a rebuildable database found damaged (spec 8.5, the baseline)."""
    _put_back_pending.add(str(db_path))


def end_put_back_refusal(db_path: str | Path) -> None:
    """Let this process open ``db_path`` again: the maintenance pass has put it back, or found nothing wrong with it."""
    _put_back_pending.discard(str(db_path))


def _refuse_or_record(db_path: Path, *, dry_refuse: Callable[..., NoReturn] | None = None) -> None:
    """Before anything connects: refuse every open while the persona folder holds a damage note, spawning the repair if none is
    running, and write this process's run record for the databases whose damage stops the app, so that the stop can end it
    (S39, S80). Neither for the repair process. In a ``--dry-run`` command (``dry_refuse``, spec 3.6) a note spawns nothing: the
    databases it names are handed to ``dry_refuse``."""
    from brain.health import damage_note

    if _repair_process:
        return
    persona_dir = damage_note.persona_dir_of(db_path)
    try:
        there = damage_note.note_exists(persona_dir)
    except OSError as exc:  # no damage is claimed and no repair is started (spec 8.5); a dry run writes no row
        words = damage_note.unseen_words if dry_refuse is not None else damage_note.report_unseen
        raise damage_note.NoteUnseenError(words(persona_dir, exc)) from exc
    if there:
        if dry_refuse is not None:
            noted = [persona_dir / name for name in damage_note.noted_databases(persona_dir)]
            dry_refuse(damage_note.refusal_words(persona_dir), noted or [db_path])
        from brain.bridge import stop_everything

        stop_everything.spawn_repair_if_needed(persona_dir)
        raise _refusal(db_path, damage_note.refusal_words(persona_dir))
    if str(db_path) in _put_back_pending:
        raise _refusal(db_path, _PUT_BACK_PENDING, report=dry_refuse is None)
    if db_path.name not in {Path(name).name for name in damage_note.STOPPING_DATABASES}:
        return
    key = (str(persona_dir), os.getpid())
    if key not in _run_recorded and _is_there(persona_dir):
        from brain.emotion import engine_files

        _run_recorded.add(key)
        engine_files.register_command_run(persona_dir)


def _refusal(db_path: Path, detail: str, *, report: bool = True) -> Exception:
    """The error of a refused open, after its one report (spec 6.4): a throttled row, made here and nowhere else. A dry run
    writes none."""
    from brain.health import damage_note
    from brain.health.anomaly import BrainAnomaly, BrainIntegrityError
    from brain.health.report import report_anomaly

    if not report:
        return BrainIntegrityError(str(db_path), detail)
    persona_dir = damage_note.persona_dir_of(db_path)
    report_anomaly(
        persona_dir,
        BrainAnomaly(
            timestamp=datetime.now(UTC),
            file=damage_note.relative_name(persona_dir, db_path),
            kind="sqlite_integrity_fail",
            action="alarmed_unrecoverable",
            quarantine_path=None,
            likely_cause="unknown",
            detail=detail,
        ),
        failure_of=db_path,
    )
    return BrainIntegrityError(str(db_path), detail)


def _is_there(path: Path) -> bool:
    """True when ``path`` is there, or when that cannot be told (a disk fault is to be reported, not passed over)."""
    try:
        return stat_path(path) is not None
    except OSError:
        return True


def check_failed(db_path: str | Path, exc: BaseException, *, finder: str, older: bool = False) -> None:
    """What a failed integrity check of a persona database leads to; the caller has closed its connection and raises ``exc``
    afterwards. Damage in a database that stops the app: the stop (this does not return in the bridge). Damage in a rebuildable
    one: the put-back refusal is raised in place of ``exc``. A check that could not be made is no damage: a disk fault is one
    ``io_fault`` row, a held database nothing. ``older`` says that the database was older than the app's own records of it
    (spec 8.6), which the note carries to the repair's row."""
    from brain.health import damage_note

    db_path = Path(db_path)
    persona_dir = damage_note.persona_dir_of(db_path)
    relative = damage_note.relative_name(persona_dir, db_path)
    if not integrity_retry.is_damage(exc):
        if exc.__cause__ is None or not is_lock_error(exc.__cause__):
            from brain.health.report import report_io_fault

            report_io_fault(persona_dir, db_path, exc, file=relative)
    elif relative in damage_note.STOPPING_DATABASES:
        from brain.bridge import stop_everything

        noted = damage_note.databases_to_note(relative)
        stop_everything.stop_for_damage(persona_dir, noted, finder, older=relative if older else None)
    elif relative in damage_note.REBUILDABLE_DATABASES:
        refuse_until_put_back(db_path)  # a later open that asks for no check must not reach the damaged file
        raise _refusal(db_path, _PUT_BACK_PENDING) from exc


# ---- The first-open check (#838 spec 8.1, 8.5, 8.7; build answer B14) --------------------------------------------------------

# Paths whose first-open check is done, and those it is running for on the thread that holds the lock (the FTS check opens the
# same file). Another thread opening one of them waits for the lock, so it never opens past a check that is still running.
_checked: set[str] = set()
_checking: set[str] = set()
_first_open_lock = threading.RLock()
# The rows of a failed integrity check that name only an index or a search index (newer SQLite words the second "fts5: ...").
# Anything else (a page, a raised error) is left alone: REINDEX over a damaged tree can lose rows that could still be read.
# `_mend_indexes` says when such rows are mended.
_ORDINARY_INDEX_ROW = re.compile(r"(row \d+ missing from index|wrong # of entries in index|non-unique entry in index) ")
_MALFORMED_SEARCH_ROW = re.compile(r"malformed inverted index for FTS5 table ")
_INDEX_ONLY_ROW = re.compile(rf"{_ORDINARY_INDEX_ROW.pattern}|{_MALFORMED_SEARCH_ROW.pattern}|fts5: ")


def _is_covered(db_path: Path) -> bool:
    """True for a database of the persona folder that gets the first-open check: those whose damage stops the app and the rebuildable ones."""
    from brain.health import damage_note

    names = damage_note.STOPPING_DATABASES | damage_note.REBUILDABLE_DATABASES
    return db_path.name in {Path(name).name for name in names}


def check_search_index(
    db_path: Path, conn: sqlite3.Connection | None = None, *, once: bool = True, finder: str | None = None
) -> bool | None:
    """The check of a search index: of ``memories.db`` (#838 B90: at the bridge's start; in any other process when a first
    open's integrity check names only indexes; and in the hourly copy job), and of ``works.db`` (#838 B76: after its integrity check
    has passed), and of either when the integrity check of the live file ends in SQLite's plain error (B89). On ``conn`` when
    one is given, the database told by its name; else on an open of its own of ``memories.db``, where ``once`` makes the check
    at most once per process. A fault of the check itself does not fail the open; a refusal of its own open (the damage note,
    or a database that lost changes) does, and so does a database held past the whole wait. It returns what the check
    returns, None when a fault from outside kept it from its end.

    ``finder``: given by a caller that would not otherwise end in damage. When what the check found is left unmended, the file
    goes to the repair's check (`hand_over_a_search_index`), which stops the app for damage; a held database or a disk fault
    there fails nothing (#838 B99)."""
    from brain.health.anomaly import BrainIntegrityError

    try:
        if conn is None:
            from brain.memory import db_health

            mended = (db_health.run_fts_health_check_once if once else db_health.run_fts_health_check)(db_path)
        elif db_path.name == "memories.db":
            from brain.memory import db_health

            mended = db_health.check_and_mend_search_index(conn, db_path)
        else:
            from brain.works import store as works_store

            mended = works_store.check_and_mend_search_index(conn, db_path)
        if mended is False and finder is not None:
            try:
                hand_over_a_search_index(db_path, finder)
            except (BrainIntegrityError, sqlite3.Error) as exc:
                if integrity_retry.is_damage(exc):
                    raise
                logger.warning("%s was not checked after a mend of its search index that was not kept (%s)", db_path, exc)
        return mended
    except BrainIntegrityError:
        raise
    except Exception as exc:  # noqa: BLE001 - a bug in the check must not lock the user out (spec 8.7)
        logger.warning("FTS health check of %s skipped: %s", db_path, exc)
        if is_lock_error(exc):
            if isinstance(exc, sqlite3.Error):
                raise  # the check's open sat out the whole wait: the store's own open would wait again (build answer B28)
            return  # a held database is nothing to report
        from brain.health import damage_note
        from brain.health.report import report_io_fault

        report_io_fault(damage_note.persona_dir_of(db_path), db_path, exc)


def _index_holds_more(conn: sqlite3.Connection) -> bool:
    """True when an index of the database holds an entry its table lacks, or cannot be compared. One side is read from the index
    alone and the other from the table alone, key values and rowid: counts would not show a changed value. No text is fetched.
    No store has a partial index (the query raises) or one on an expression (True here); either would count as damage."""
    indexes = conn.execute("SELECT name, tbl_name FROM main.sqlite_master WHERE type = 'index'").fetchall()
    for index, table in indexes:
        keys = [row[2] for row in conn.execute(f"PRAGMA main.index_xinfo({_quoted(index)})").fetchall() if row[5]]
        if None in keys:
            return True
        picked = ", ".join(["_rowid_", *(f"{_quoted(key)} COLLATE BINARY" for key in keys)])
        source = f"SELECT {picked} FROM main.{_quoted(table)}"
        query = f"SELECT EXISTS ({source} INDEXED BY {_quoted(index)} EXCEPT {source} NOT INDEXED)"
        if conn.execute(query).fetchone()[0]:
            return True
    return False


def _names_only_indexes(found: BrainIntegrityError) -> bool:
    """True when the failed check came back as rows, each naming an index or a search index. A page, or a raised error, is not."""
    return found.__cause__ is None and all(_INDEX_ONLY_ROW.match(row) for row in found.detail.split("; "))


def _mend_indexes(db_path: Path, found: BrainIntegrityError, timeout: float, live: Path) -> bool:
    """Rebuild the indexes of ``db_path`` when the failed check ``found`` names only indexes and no index holds an entry its
    table lacks; the comparison and the rebuild run under one write lock. True: check again. False: what was found is damage.
    A lock, or a full or read-only disk, raises its ``sqlite3.Error`` (not damage), a fault of the disk reported under ``live``.

    An index that holds such an entry is damage: either the table lost a write, and a rebuild would hide the lost row, or the
    index did, and the file does not show which. In the live ``memories.db`` and ``hebbian.db`` an index that is only short is
    damage too while the pair has a verified copy (build answer B43): a lost table page can hold a delete and a newer change of
    another row, and the copy with the replay brings both back. The search indexes are always mended when nothing else is wrong.

    Accepted edges (build answers B42, B43, P4):
    - when it was the index, the pair loses nothing (the replay), but the databases without a change log lose what was
      written since their last hourly copy (it stays 14 days in the kept file);
    - where an index is mended (those databases, the pair without a verified copy), a deleted row can be back, and other
      rows of the same lost page can be back at older values;
    - where the pair is repaired, a stale row that the app saved again before the damage was found keeps its old values,
      because the log holds them as the newest; and when the replay cannot run in full, the copy alone goes back with the
      offer to add the newer memories, although the index may have been the only fault;
    - anywhere, a lost page that held no insert, no delete and no change of an indexed column shows nothing to any check, and
      the next hourly copy takes its old values;
    - a copy the hourly job is publishing at that moment (or left half published by a killed job) does not read as verified,
      so the pair's index is mended;
    - the search index of ``works.db`` keeps its own copy of the text: if a lost write took a work out of that copy, the mend
      leaves the work listed but not found by search; no text of the work is lost."""
    rows = found.detail.split("; ")
    if not _names_only_indexes(found):
        return False
    if db_path == live and live.name in PAIR_DATABASES and any(_ORDINARY_INDEX_ROW.match(row) for row in rows):
        # imported here: `unreadable` imports this module
        from brain.health import damage_note
        from brain.health.unreadable import _database_copies_ok

        if _database_copies_ok(damage_note.persona_dir_of(live), list(PAIR_DATABASES)):
            return False
    try:
        with closing(
            sqlite3.connect(
                _file_uri(db_path, "rw"), uri=True, timeout=timeout, isolation_level=None, factory=PrivateTextConnection
            )
        ) as conn:
            with mend_transaction(conn):
                if _index_holds_more(conn):
                    return False
                logger.warning("rebuilding the indexes of %s: %s", db_path, "; ".join(rows[:100]))  # every row is in `rows`
                reindex(conn)
    except integrity_retry.DATABASE_FAULTS as exc:
        if not is_not_the_files_fault(exc):
            logger.warning("could not rebuild the indexes of %s (%s)", db_path, exc)
            return False
        if not is_lock_error(exc):
            from brain.health import damage_note
            from brain.health.report import report_io_fault

            persona_dir = damage_note.persona_dir_of(live)
            # a temp beside the database is gone a moment later and takes its name; a change log keeps its own
            faulty = live if db_path.parent == live.parent else db_path
            report_io_fault(persona_dir, faulty, exc, file=_reported_name(persona_dir, faulty))
        raise
    return True


def _report_reindexed(db_path: Path) -> None:
    """The row of a database whose indexes were rebuilt and then passed the check (spec 6.1: one row per repair)."""
    from brain.health import damage_note
    from brain.health.anomaly import BrainAnomaly
    from brain.health.report import report_anomaly

    persona_dir = damage_note.persona_dir_of(db_path)
    report_anomaly(
        persona_dir,
        BrainAnomaly(
            timestamp=datetime.now(UTC),
            file=damage_note.relative_name(persona_dir, db_path),
            kind="sqlite_integrity_fail",
            action="indexes_rebuilt",
            quarantine_path=None,
            likely_cause="unknown",
            detail="the database's indexes were damaged and were rebuilt from its tables",
        ),
    )


def _unmade(found: BrainIntegrityError, full: bool) -> bool:
    """True when a full check that was due was not made and nothing says damage (#838 B100)."""
    return full and not integrity_retry.is_damage(found) and not getattr(found, "full_check_made", False)


def _check_and_mend(
    connect: Callable[[], sqlite3.Connection],
    db_path: str | Path,
    caller: str,
    *,
    timeout: float,
    mends: Path | None,
    full: bool,
) -> sqlite3.Connection:
    """A new connection that has passed the integrity check. The one order (spec 8.7): check; mend what `_mend_indexes` mends,
    else a live file's search index where `_mend_a_search_index` takes the case; check again; what
    is left raises ``BrainIntegrityError``. ``mends``: the live database this check is for (``db_path`` itself, or the one a temp file or a
    change log belongs to), None to mend nothing. The row of a mend is the live file's only.

    A check that still ends in SQLite's plain error beside a search index that is not the app's is damage (#838 B89): the file
    cannot be checked, so it gets no new hourly copy. ``full``: see `check_integrity`; where that check was not made, nothing
    is mended (#838 B100: no write before the file has passed)."""
    from brain.health.anomaly import BrainIntegrityError

    conn = connect()
    live = Path(db_path) == mends
    outside = False  # a fault from outside kept the search index's mend from its end: handled as before B89
    try:
        try:
            with close_on_error(conn):
                check_integrity(conn, db_path, caller=caller, full=full)
            return conn
        except BrainIntegrityError as exc:
            outside = _unmade(exc, full)
            if mends is None or outside:
                raise
            reindexed = _mend_indexes(Path(db_path), exc, timeout, mends)
            if not reindexed:
                tried = _mend_a_search_index(mends, exc, timeout) if live else None
                if not tried:
                    outside = tried is False
                    raise
        conn = connect()
        with close_on_error(conn):
            check_integrity(conn, db_path, caller=caller, full=full)
    except BrainIntegrityError as exc:
        if not outside and not _unmade(exc, full) and _is_plain_error(exc) and _differing_search_index(connect) is not None:
            raise _index_beyond_mend(db_path) from None
        raise
    if reindexed and live:
        _report_reindexed(mends)
    return conn


def _is_plain_error(found: BrainIntegrityError) -> bool:
    """True when the check ended in SQLite's plain error (result code 1), which a held database, a disk fault and a full disk
    do not."""
    return getattr(found.__cause__, "sqlite_errorcode", None) == sqlite3.SQLITE_ERROR


def _mend_a_search_index(db_path: Path, found: BrainIntegrityError, timeout: float) -> bool | None:
    """The mend of the search index of the live ``memories.db`` or ``works.db`` whose integrity check ends in SQLite's plain
    error (#838 B89), or, for ``works.db`` where `_mend_indexes` could not rebuild it, comes back as rows that all say that a
    search index is malformed (how newer SQLite words a dropped table of the index, #838 B76; its "fts5:" rows, damaged
    blocks, stay damage as older SQLite's error over them does), whoever asked. Not ``memories.db``: SQLite's plain check of
    it can leave out the list of free pages (issue 1021), so such rows do not show that nothing else is wrong. No other case: a file
    that is damaged otherwise goes to the repair as it is (`mend_transaction` keeps no mend of it). On a plain connection, so that
    no open of the store runs a check inside this one. True when it was tried to its end, False when a fault from outside (a
    held database, a full disk) stopped it, None when this is no case for it."""
    from brain.works.location import WORKS_DB_FILENAME

    malformed = (
        db_path.name == WORKS_DB_FILENAME
        and found.__cause__ is None
        and all(_MALFORMED_SEARCH_ROW.match(row) for row in found.detail.split("; "))
    )
    if db_path.name not in ("memories.db", WORKS_DB_FILENAME) or not (malformed or _is_plain_error(found)):
        return None
    with suppress(sqlite3.Error), closing(sqlite3.connect(db_path, timeout=timeout, factory=PrivateTextConnection)) as conn:
        return check_search_index(db_path, conn) is not None
    return False


def _differing_search_index(
    connect: Callable[[], sqlite3.Connection],
) -> tuple[Callable[[sqlite3.Connection], None], str] | None:
    """The drop, and the write a save makes, of a search index of the database that is not as the app makes it; told by what
    the database lists, not by its name (a copy, a temp file). None when each is the app's, or that cannot be read."""
    from brain.memory.store import MemoryStore
    from brain.works import store as works_store

    with suppress(*integrity_retry.DATABASE_FAULTS), closing(connect()) as conn:
        if not MemoryStore.fts_is_the_app_s(conn):
            return MemoryStore.fts_drop, MemoryStore.FTS_TRIAL_WRITE
        if not works_store.fts_is_the_app_s(conn):
            return works_store.fts_drop, works_store.FTS_TRIAL_WRITE
    return None


def _index_beyond_mend(db_path: str | Path) -> BrainIntegrityError:
    """The damage of a search index that no mend helps (#838 B89). No cause and no quoted error: `is_damage` then reads it as
    damage.

    What stays (#838 B89, issue 973): ``memories.db`` with its hourly copy loses nothing, the change log is replayed.
    ``works.db`` has no change log, so works saved after the copy are not in the restored file, also in a file that was stopped
    while a save still worked; with no copy the salvage asks first, and texts, or everything, can still be lost there. A name
    whose letter changed case stays reported, and nothing fails from it."""
    from brain.health.anomaly import BrainIntegrityError

    return BrainIntegrityError(str(db_path), "the search index of this database is damaged and cannot be mended")


def check_search_index_takes_a_write(
    db_path: str | Path, connect: Callable[[], sqlite3.Connection] | None = None
) -> None:
    """Raises damage for a database that passes its integrity check while a search index of it that is not the app's can
    neither be dropped nor written to (#838 B89): a save into it fails and no mend helps. Tried, and rolled back, on a copy in
    SQLite's private temporary database, so that nothing is written to ``db_path``. An index that takes the write is left to
    the report of its mend. A fault from outside raises ``BrainIntegrityError`` that is no damage. ``connect``: how to open
    ``db_path``; else it is read leaving the files beside it as they are."""
    from brain.health.anomaly import BrainIntegrityError

    connect = connect or partial(open_copy_source, db_path, untouched_uri_options(Path(db_path)))
    differing = _differing_search_index(connect)
    if differing is None:
        return
    drop, write = differing
    try:
        with closing(connect()) as source, closing(sqlite3.connect("", factory=PrivateTextConnection)) as copy:
            source.backup(copy)
            if not (_fails_for_the_file(copy, drop) and _fails_for_the_file(copy, lambda conn: conn.execute(write))):
                return
    except integrity_retry.DATABASE_FAULTS as exc:
        raise BrainIntegrityError(str(db_path), str(exc)) from exc
    raise _index_beyond_mend(db_path)


class _TrialUndoneError(Exception):
    """Raised to roll a trial write back."""


def _fails_for_the_file(conn: sqlite3.Connection, attempt: Callable[[sqlite3.Connection], object]) -> bool:
    """Whether ``attempt``, always rolled back, fails over what the file holds; a fault from outside raises."""
    try:
        with write_transaction(conn):
            attempt(conn)
            raise _TrialUndoneError
    except _TrialUndoneError:
        return False
    except integrity_retry.DATABASE_FAULTS as exc:
        if is_not_the_files_fault(exc):
            raise
        return True


def hand_over_a_search_index(db_path: Path, finder: str) -> None:
    """Whether the file behind a search index that a mend left unmended is sound (#838 B89): damage goes to the repair
    (`check_failed`). Raises what the check raised."""
    from brain.health.anomaly import BrainIntegrityError

    try:
        check_database_file(db_path, caller=finder, read_only=True, mends=db_path)
    except BrainIntegrityError as exc:
        check_failed(db_path, exc, finder=finder)
        raise


def _connect_checked(
    connect: Callable[[], sqlite3.Connection],
    db_path: str | Path,
    caller: str,
    asked: bool,
    first: bool,
    *,
    timeout: float,
    mends: Path | None,
    full: bool | None = None,
) -> tuple[sqlite3.Connection, bool]:
    """A new connection that has passed the integrity check when one is due, and whether the database was checked.

    ``full`` (#838 B100), None for an open: a first open runs `full_check_rows` beside the check, but in the tool server only
    for a file no store of ours has set up (`_never_set_up`). Where that check was due for ``memories.db`` or ``works.db`` and
    could not be made, the open fails as for a held file, also when it did not ask: no table is changed before the file has
    passed, and the next open tries again.

    ``asked``: the store passed ``integrity_check=True``. ``first``: this process's first open of the database, which checks
    whatever the store passed; damage that `_check_and_mend` leaves goes to ``check_failed``. A check that could not be made
    (a held or unreadable database) is no damage: it fails only an open that asked for it. A mend that met a lock or a full or
    read-only disk fails the open either way. A check of ``works.db`` that ends in SQLite's plain error and leaves the file as
    it is writes the report row that ``memories.db`` writes, though its store did not ask (#838 B89).

    When a first open's check of ``memories.db`` does not pass and names only indexes, its search index is checked and the
    integrity check made once more, before anything is stopped or the open fails (#838 B90). Any other failure gets no mend
    here. A dropped table of the index reads as "SQL logic error", which `_check_and_mend` mends itself (B89). No mend of an
    index is committed over other damage (`mend_transaction`, B99); one that is not kept leaves the second check's rows, which
    end this open as damage."""
    from brain.health.anomaly import BrainIntegrityError
    from brain.works.location import WORKS_DB_FILENAME

    if not (asked or first):
        return connect(), False
    if full is None:
        full = first and (not _tool_server or _never_set_up(connect, db_path))
    check = partial(_check_and_mend, connect, db_path, caller, timeout=timeout, mends=mends, full=full)
    try:
        try:
            return check(), True
        except BrainIntegrityError as exc:
            if not (first and Path(db_path).name == "memories.db" and _names_only_indexes(exc)):
                raise
            # a search-index check that meets a held database is left out: what the integrity check found still counts
            with suppress(sqlite3.Error):
                check_search_index(Path(db_path), once=False)
            return check(), True
    except BrainIntegrityError as exc:
        damaged = integrity_retry.is_damage(exc)
        told = damaged or asked or (Path(db_path).name == WORKS_DB_FILENAME and _is_plain_error(exc))
        if str(db_path) != ":memory:" and told:
            check_failed(db_path, exc, finder=caller)
        unmade = _unmade(exc, full) and Path(db_path).name in ("memories.db", WORKS_DB_FILENAME)
        if damaged or (asked and not (unmade and getattr(exc, "plain_passed", False))):
            raise
        if unmade:  # the database's own error, as for a file held at the store's setup
            cause = exc.__cause__
            raise (cause if isinstance(cause, sqlite3.Error) else sqlite3.OperationalError(exc.detail)) from None
        return connect(), False


def check_as_at_a_first_open(db_path: Path, caller: str) -> bool:
    """What a first open of ``db_path`` does before its search-index check, again, for a database into which a save has just
    failed (#838 B76): the damage note, the look before a connect, then the integrity check with its mend of the ordinary
    indexes, and on damage ``check_failed`` (the stop) and the raise. True when the check passed."""
    _refuse_or_record(db_path)
    if not look_before_connect(db_path, caller):
        return False
    wait_s = strict_wal_profile().busy_timeout_s
    connect = partial(sqlite3.connect, db_path, timeout=wait_s, factory=PrivateTextConnection)
    conn, checked = _connect_checked(connect, db_path, caller, False, True, timeout=wait_s, mends=db_path, full=True)
    conn.close()
    return checked


def untouched_uri_options(db_path: Path) -> str:
    """What to add to a ``mode=ro`` URI so that reading the database leaves the files beside it as they are:
    - no ``-wal``: ``immutable=1``. A plain read-only open of a closed WAL database creates its ``-wal`` and ``-shm``.
    - a ``-wal`` and ``-shm``: ``readonly_shm=1``. A plain read-only open rewrites a left ``-shm``.
    - a ``-wal`` alone: nothing. The open makes the ``-shm``, an index of the ``-wal`` that holds no data (accepted, P4).

    ``immutable`` takes no lock and reads no ``-journal``."""
    if stat_path(db_path.with_name(db_path.name + "-wal")) is None:
        return "&immutable=1"
    if stat_path(db_path.with_name(db_path.name + "-shm")) is not None:
        return "&readonly_shm=1"
    return ""


def _dry_run_check(db_path: Path, caller: str, asked: bool, dry_refuse: Callable[..., NoReturn]) -> None:
    """The integrity check of an open in a ``--dry-run`` command (spec 3.6; build answer B41): on a connection of its own that
    writes nothing, before the store connects. Damage, an index alone included, goes to ``dry_refuse``. A check that could not
    be made is no damage: it fails only an open that asked for it, with no row.

    Accepted edge (#838 step 24d, P4): ``immutable`` (`untouched_uri_options`) takes no lock and reads no ``-journal``, so beside
    a left rollback journal, or a writer that starts during the check, it can name a healthy database as damaged. A yes then
    checks again with an ordinary open, which stops nothing for a healthy database."""
    from brain.health.anomaly import BrainIntegrityError

    try:
        check_database_file(db_path, caller=caller, read_only=True, uri_options=untouched_uri_options(db_path))
    except BrainIntegrityError as exc:
        if integrity_retry.is_damage(exc):
            dry_refuse(exc.detail)
        if asked:
            raise


def _dry_run_refusal(
    dry_reads: DryRunReads, db_path: Path, reopen: Callable[[], sqlite3.Connection]
) -> Callable[..., NoReturn]:
    """What an open in a ``--dry-run`` command does with a damaged database (spec 3.6, build answer B41): it records it in the
    command's collector, whose offer names it, and raises ``BrainIntegrityError``. Nothing is written or stopped. A yes runs
    ``reopen``, the same open as outside a dry run, so it does what any other open does: the note, the stop and the repair, or an
    index rebuilt with no stop. It returns False when the open was refused for damage (the repair has been started).

    The cost, accepted (B41): after a no, or with no terminal, a running app goes on writing to the damaged database until its
    own next checked open, as if nobody had made the dry run: for the memories pair mostly the heartbeat's (every 15 minutes),
    for ``crystallizations.db`` it can be hours."""
    from brain.health.anomaly import BrainIntegrityError

    def mend() -> bool:
        try:
            reopen().close()
            hand_over_a_search_index(db_path, "dry run")  # what no open looks for (#838 B89)
        except BrainIntegrityError as exc:
            if not integrity_retry.is_damage(exc):  # held, or a disk fault: nothing was started
                raise OSError(errno.EIO, exc.detail) from exc
            return False
        except integrity_retry.DATABASE_FAULTS as exc:
            raise OSError(errno.EIO, str(exc)) from exc
        return True

    def refuse(detail: str, damaged: list[Path] | None = None) -> NoReturn:
        for path in damaged or [db_path]:
            dry_reads.record(path, "damaged_database", None, mend)
        raise BrainIntegrityError(str(db_path), detail)

    return refuse


def _file_id(db_path: Path) -> int | None:
    """The file a path names now (its inode), None when there is none or it cannot be told."""
    try:
        found = stat_path(db_path)
    except OSError:
        return None
    return None if found is None else found.inode


def _report_disk_fault(db_path: Path, exc: sqlite3.Error) -> None:
    """One ``io_fault`` row for an open that failed on the disk (spec 2.3): a read or write fault, or a file that is there and
    cannot be opened. Anything else is left to the caller."""
    from brain.health import damage_note

    code = getattr(exc, "sqlite_errorcode", None)
    if not isinstance(code, int) or code & 0xFF not in (sqlite3.SQLITE_IOERR, sqlite3.SQLITE_CANTOPEN):
        return
    if code & 0xFF == sqlite3.SQLITE_CANTOPEN and not _is_there(db_path):
        return  # a read-only open of a database that is not there
    from brain.health.report import report_io_fault

    persona_dir = damage_note.persona_dir_of(db_path)
    report_io_fault(persona_dir, db_path, exc, file=damage_note.relative_name(persona_dir, db_path))


def open_store_connection(
    db_path: str | Path,
    *,
    caller: str,
    integrity_check: bool,
    profile: OpenProfile | None = None,
    setup: Callable[[sqlite3.Connection], None] | None = None,
    dry_reads: DryRunReads | None = None,
) -> sqlite3.Connection:
    """Open `db_path` and return the connection; on any failure close it and re-raise.

    `dry_reads`: the open of a `--dry-run` command, with that command's collector. A refusal then writes no report row, and the
    error the command prints names the damage (spec 6.4); a damaged database (the note, an empty or missing file, a failed
    check, `_dry_run_refusal`) and one that lost changes (spec 8.6) are recorded in the collector, which offers the repair, and
    nothing is written to them, moved or stopped (spec 3.6); no search-index check and no log moved aside. The check runs at
    every such open, on a connection that writes nothing (`_dry_run_check`).

    While the persona folder holds a damage note every open is refused with `BrainIntegrityError`; a failed integrity check here
    is a detector of damage (`check_failed`), and so is `look_before_connect`, run for a database of the persona's set before
    every connect (a database not filled yet is opened with no first-open check, so that the next open checks). This process's first open of a database of the persona's set runs the integrity
    check whatever `integrity_check` says (spec 8.5, 8.7). On POSIX an open whose file was replaced while it opened (a repair's
    rename) is done once more.

    `caller` names the store in the integrity-retry log line. `integrity_check` has
    no default on purpose (see the module docstring). `setup(conn)` is the store's own
    tail (row factory, schema, migrations, commits) and runs inside the guard, after the recording triggers are installed.
    No `profile` means `default_profile()`, built now.
    """
    if profile is None:
        profile = default_profile()
    target = str(db_path)
    options: dict[str, object] = {}
    if profile.busy_timeout_s is not None:
        options["timeout"] = profile.busy_timeout_s
    if profile.autocommit:
        options["isolation_level"] = None
    if profile.read_only:
        target = _file_uri(db_path, "ro")
        options["uri"] = True
    on_disk = str(db_path) != ":memory:"
    recording = profile.record_changes and on_disk

    def connect() -> sqlite3.Connection:
        return sqlite3.connect(target, factory=PrivateTextConnection, **options)

    path = Path(db_path)
    mends = path if on_disk else None
    wait_s = 5.0 if profile.busy_timeout_s is None else profile.busy_timeout_s  # 5 s: `sqlite3.connect`'s own default

    def open_once(first: bool) -> tuple[sqlite3.Connection, bool]:
        asked = integrity_check and dry_reads is None  # a dry run has its own check, which mends nothing (`_dry_run_check`)
        conn, checked = _connect_checked(connect, db_path, caller, asked, first, timeout=wait_s, mends=mends)
        _set_up(conn, db_path, profile, recording, setup, caller, dry_reads)
        return conn, checked

    covered = on_disk and _is_covered(path)
    key = str(path.absolute())
    dry_refuse = None
    if dry_reads is not None:
        reopen = partial(open_store_connection, db_path, caller=caller, integrity_check=True, profile=profile, setup=setup)
        dry_refuse = _dry_run_refusal(dry_reads, path, reopen)
    for _ in range(2):
        if on_disk:
            _refuse_or_record(path, dry_refuse=dry_refuse)
        try:
            present = covered and look_before_connect(path, caller, dry_refuse)
            if dry_reads is not None and covered and not present:
                # A dry run writes nothing (spec 3.6): it makes no database. The store reads an empty one in memory.
                return open_store_connection(":memory:", caller=caller, integrity_check=False, profile=profile, setup=setup)
            before = _file_id(path) if covered and os.name != "nt" else None
            if present and dry_refuse is not None:
                _dry_run_check(path, caller, integrity_check, dry_refuse)
                conn, _checked_now = open_once(False)
            elif not present or key in _checked:
                conn, _checked_now = open_once(False)
            else:
                with _first_open_lock:
                    if key in _checked or key in _checking:  # done meanwhile, or this thread's own nested open
                        conn, _checked_now = open_once(False)
                    else:
                        _checking.add(key)
                        try:
                            conn, checked = open_once(True)
                            if checked:
                                _checked.add(key)  # else the next open tries again
                                from brain.works.location import WORKS_DB_FILENAME

                                if path.name == WORKS_DB_FILENAME:
                                    with close_on_error(conn):
                                        check_search_index(path, conn, finder=caller)
                        finally:
                            _checking.discard(key)
        except sqlite3.Error as exc:
            if on_disk:
                from brain.health.json_io import quiet_reads

                with quiet_reads(dry_reads):  # a dry run writes no row (spec 6.4), it names the file
                    _report_disk_fault(path, exc)
            raise
        if before is None or _file_id(path) == before:
            return conn
        conn.close()
    raise sqlite3.OperationalError(f"the database file was replaced while it was being opened: {db_path}")


def _set_up(
    conn: sqlite3.Connection,
    db_path: str | Path,
    profile: OpenProfile,
    recording: bool,
    setup: Callable[[sqlite3.Connection], None] | None,
    caller: str,
    dry_reads: DryRunReads | None,
) -> None:
    """The open sequence after the connect and the check; closes `conn` on any failure."""
    with close_on_error(conn):
        if profile.journal_mode is not None:
            statement = _JOURNAL_STATEMENTS[profile.journal_mode]
            if profile.wal_fallback:
                try:
                    conn.execute(statement)
                except sqlite3.OperationalError:
                    pass
            else:
                conn.execute(statement)
        if profile.busy_timeout_s is not None:
            conn.execute(f"PRAGMA busy_timeout = {int(profile.busy_timeout_s * 1000)}")
        if recording:
            recording = _start_change_recording(conn, Path(db_path), caller=caller, dry_reads=dry_reads)
            installed_for = _schema_version(conn)
        if setup is not None:
            setup(conn)
        # Again after the store's own schema step, for the tables and columns it added; an unchanged schema with its triggers
        # in place needs no second pass.
        if recording:
            version = _schema_version(conn)
            if version is None or version != installed_for or not _has_recording_triggers(conn):
                _install_change_recording(conn, Path(db_path), dry_reads=dry_reads)


def _schema_version(conn: sqlite3.Connection) -> int | None:
    """The database's schema version, None when it cannot be read (the second look then reads the layout itself)."""
    try:
        return conn.execute("PRAGMA main.schema_version").fetchone()[0]
    except integrity_retry.DATABASE_FAULTS:
        return None


def _quoted(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


@contextmanager
def write_transaction(conn: sqlite3.Connection) -> Iterator[None]:
    """A write transaction over the database and its log, taken up front so that two processes creating the same thing take turns.
    Inside a transaction that is already open nothing is begun or ended here."""
    if conn.in_transaction:
        yield
        return
    conn.execute("BEGIN IMMEDIATE")
    try:
        yield
        conn.commit()
    except BaseException:
        conn.rollback()
        raise


@contextmanager
def mend_transaction(conn: sqlite3.Connection) -> Iterator[None]:
    """The write transaction of every mend of an index (#838 B99): committed only when the file, checked whole inside it, is
    sound or has nothing wrong but indexes. In a file whose list of free pages names pages in use, a mend writes over them; the
    check sees that before the commit. Else a ``sqlite3.DatabaseError`` with the check's rows, and nothing is written. SQLite's
    check can leave out the list of free pages (issue 1021), so `full_check_rows` runs beside it (#838 B100).

    ``cache_spill`` is off, so that no page reaches the file before the check: a rollback journal does not hold what a free page
    held."""
    spill = conn.execute("PRAGMA cache_spill").fetchone()[0]
    conn.execute("PRAGMA cache_spill=OFF")
    try:
        with write_transaction(conn):
            yield
            conn.execute("SAVEPOINT mend")  # without the pair a newer SQLite's check does not see the new search index
            conn.execute("RELEASE mend")
            rows = [str(row[0]) for row in conn.execute(integrity_retry.EVERY_ROW).fetchall()] + full_check_rows(conn)
            rows = [row for row in rows if row != "ok"]
            if not all(_INDEX_ONLY_ROW.match(row) for row in rows):
                raise sqlite3.DatabaseError(f"the mend was not kept: {'; '.join(rows)}")
    finally:
        conn.execute(f"PRAGMA cache_spill={int(spill)}")


@contextmanager
def _no_wait(conn: sqlite3.Connection) -> Iterator[None]:
    """No busy wait for the body; the connection's own wait is put back after it."""
    wait_ms = conn.execute("PRAGMA busy_timeout").fetchone()[0]
    conn.execute("PRAGMA busy_timeout = 0")
    try:
        yield
    finally:
        conn.execute(f"PRAGMA busy_timeout = {int(wait_ms)}")


def _attached_log(conn: sqlite3.Connection) -> Path | None:
    for row in conn.execute("PRAGMA database_list").fetchall():
        if row[1] == _LOG_SCHEMA:
            return Path(row[2])
    return None


def _reported_name(folder: Path, path: Path) -> str:
    """The persona-relative name of an alarm-log row; the plain name for a path that leads out of the folder (a linked
    ``change_log``), because a report never fails an open."""
    try:
        return relative_to_persona(folder, path).as_posix()
    except ValueError:
        return path.name


def _report_unrecorded(db_path: Path, faulty: Path, exc: BaseException) -> None:
    """Changes made by this connection get no log row: one throttled warning and one throttled alarm-log row (spec 6.1)."""
    from brain.health.report import report_io_fault

    warn_throttled(
        logger,
        f"change-log:{faulty}",
        "changes to %s are not recorded: the change log %s cannot be used (%s)",
        db_path,
        faulty,
        exc,
        exc_info=False,
    )
    report_io_fault(db_path.parent, faulty, exc, file=_reported_name(db_path.parent, faulty))


def _report_database(db_path: Path, exc: Exception, effect: str) -> None:
    """The DATABASE could not be used at the open: one throttled warning, and an alarm-log row unless it was only held (build
    answer B28)."""
    from brain.health.report import report_io_fault

    warn_throttled(
        logger,
        f"change-log:{db_path}",
        "the database %s could not be used (%s): %s",
        db_path,
        exc,
        effect,
        exc_info=False,
    )
    if not is_lock_error(exc):
        report_io_fault(db_path.parent, db_path, exc, file=_reported_name(db_path.parent, db_path))


def _detach_log(conn: sqlite3.Connection) -> None:
    """Take an unusable log off the connection, so that no later write transaction locks it. Its triggers go first."""
    _drop_recording_triggers(conn)
    if _attached_log(conn) is not None and not conn.in_transaction:
        try:
            conn.execute(f"DETACH DATABASE {_LOG_SCHEMA}")
        except integrity_retry.DATABASE_FAULTS:
            logger.debug("could not detach the unusable change log", exc_info=True)


def _change_log_path(db_path: Path) -> Path:
    """Where the change log of a database is kept."""
    return db_path.parent / dev_constants.CHANGE_LOG_DIRNAME / f"{db_path.stem}_changes.db"


def _attach_log(conn: sqlite3.Connection, db_path: Path, *, move_unusable: bool = True) -> None:
    """Attach the database's change log, making its folder and file; a log that cannot be used is reported and left off.

    A log that is damaged (not one that is held, on a full disk or not writable) is first moved aside and a new one made (spec
    8.4), unless ``move_unusable`` is False (a dry run). What is read to tell is what the next open and write read: the schema and
    the last row of each table."""
    log_path = _change_log_path(db_path)
    for may_move in (move_unusable, False):
        try:
            make_dirs(log_path.parent)
            for path in (log_path.parent, log_path, Path(f"{log_path}-wal"), Path(f"{log_path}-shm")):
                if not is_writable(path):
                    raise PermissionError(errno.EACCES, "not writable", str(path))
            if _attached_log(conn) is None:
                conn.execute(f"ATTACH DATABASE ? AS {_LOG_SCHEMA}", (str(log_path),))
                # each commit is written through to the log before it returns, whatever SQLite was built with (B64)
                conn.execute(f"PRAGMA {_LOG_SCHEMA}.synchronous = FULL")
            tables = conn.execute(f"SELECT name FROM {_LOG_SCHEMA}.sqlite_master WHERE type = 'table'").fetchall()
            for row in tables:
                conn.execute(f"SELECT rowid FROM {_LOG_SCHEMA}.{_quoted(row[0])} ORDER BY rowid DESC LIMIT 1").fetchone()
            try:
                conn.execute(f"PRAGMA {_LOG_SCHEMA}.journal_mode = WAL")
            except sqlite3.OperationalError:
                pass  # another connection holds it; the mode is a property of the file and a later open sets it
            return
        except (*integrity_retry.DATABASE_FAULTS, OSError) as exc:
            _detach_log(conn)
            if may_move and isinstance(exc, integrity_retry.DATABASE_FAULTS) and integrity_retry.is_damage(exc):
                # Accepted edge (spec 8.4, build answer B41): another process that still holds the old log goes on writing into
                # the moved file and cannot notice. It takes damage to the log at a place that that other process's writes do
                # not touch, and then damage to the database before a good copy that holds those writes is made; the gap comes
                # again after every copy for as long as the old connection writes. The replay does not see that process's
                # changes when, counting from the copy, it never made two in a row before or between the app's and made at most
                # one at the end (a decay of the links counts as two), or, however many it made at the end, when the damaged
                # database's counter cannot be read (a decay of the links is then left out like any other change, and the links
                # keep that span's weakening too much); otherwise it says that changes are missing (8.7). The comparison before a
                # restore finds the memories and links among them that the replaced file still holds, and the add-back offers them
                # (B65); a change of a memory that both files hold, a deletion and a change of weight stay lost. One failing disk
                # can damage both files. Nothing more is built for it.
                logger.warning("the change log %s is damaged (%s); setting it aside", log_path, exc)
                try:
                    set_change_log_aside(db_path, db_path.parent, _filename_safe_timestamp(datetime.now(UTC)))
                    continue
                except OSError:
                    pass  # it could not be moved: reported below, and the connection counts
            _report_unrecorded(db_path, log_path, exc)
            return


def _log_lock_fault(conn: sqlite3.Connection) -> Exception | None:
    """Take the attached log's write lock ALONE, with the usual wait, and give it back; the error when it cannot be had. A
    ``BEGIN IMMEDIATE`` would lock the database too, so its error would not say which of the two is held."""
    try:
        conn.execute("BEGIN")
        try:
            conn.execute(f"PRAGMA {_LOG_SCHEMA}.user_version = 0")
        finally:
            conn.rollback()
    except integrity_retry.DATABASE_FAULTS as exc:
        return exc
    return None


def _start_change_recording(
    conn: sqlite3.Connection, db_path: Path, *, caller: str, dry_reads: DryRunReads | None
) -> bool:
    """Attach the database's change log, compare the two (before this connection writes anything) and install the triggers;
    False when none were installed, which is a ``--dry-run`` command's open of a database with no log or no counter: it writes
    nothing (spec 3.6, 8.6), so it makes neither, and still compares.

    A database that lost committed changes is handed to the repair and the open refused, before anything is written to it (spec
    8.6). One that is ahead by more than one, on a connection that records, makes the hourly copy due.

    The open never fails because of the log (#838 build answer B17): after the usual lock wait it goes on without recording,
    whatever the fault. While changes are made without a log row, a damaged database can be restored only from its last good
    copy, with no replay in full, so everything since that copy is at risk; and if the unrecorded changes are the last ones made
    and the damaged file's counter cannot be read, the replay leaves them out (two failures lining up, S42, accepted); what the
    replaced file still holds of them the comparison before a restore finds (8.7, B65). A decay of the links made so is left
    out like any other change: the links keep that span's weakening too much."""
    try:
        # reads the schema, so a file that is no database, or one held against readers, fails here
        conn.execute(f"CREATE TEMP TABLE IF NOT EXISTS {_RECORDING_MARK} (x)")
    except integrity_retry.DATABASE_FAULTS as exc:
        _report_database(db_path, exc, "the open fails")
        raise
    # the database is written through like its log (B74): one that lags its log after a power cut reads as damaged (8.6)
    conn.execute("PRAGMA main.synchronous = FULL")
    log_path = _change_log_path(db_path)
    try:
        log_there = dry_reads is None or stat_path(log_path) is not None
    except OSError:  # it cannot be told: a dry run then attaches nothing, so nothing can be made
        log_there = False
    if log_there:
        _attach_log(conn, db_path, move_unusable=dry_reads is None)
    finding = _compare_change_counter(conn, db_path, log_path, dry_reads=dry_reads)
    if finding in _LOST_CHANGES:
        _hand_over(conn, db_path, finding, finder=caller, dry_reads=dry_reads)
    if dry_reads is not None and not (log_there and _has_counter(conn)):
        return False
    short = finding == "log_behind" and dry_reads is None  # a dry run writes no row and makes no copy due
    if short:
        _report_log_behind(db_path, log_path)
    _install_change_recording(conn, db_path, dry_reads=dry_reads)
    if short and _attached_log(conn) is not None:
        _make_copy_due(db_path.parent)
    return True


def _hand_over(
    conn: sqlite3.Connection, db_path: Path, finding: str, *, finder: str, dry_reads: DryRunReads | None = None
) -> NoReturn:
    """A database that lost committed changes is damaged (spec 8.6): close the connection, write the note and run the stop
    through ``check_failed``, and raise ``BrainIntegrityError``. Nothing is written to the database: a raised counter or a
    counting trigger would move the counter past the log, the sign would go and the next copy would clear the rows that hold the
    lost changes. A dry run writes no row and no note; its collector offers the repair."""
    from brain.health.anomaly import BrainIntegrityError

    refusal = BrainIntegrityError(str(db_path), _LOST_CHANGES[finding])
    if dry_reads is None:
        conn.close()  # before the stop, which may end this process
        hand_over_lost_changes(db_path, finding, finder=finder)
    else:
        from brain.bridge import stop_everything
        from brain.health import damage_note

        conn.close()
        persona_dir = damage_note.persona_dir_of(db_path)
        older = damage_note.relative_name(persona_dir, db_path)
        dry_reads.record(
            db_path,
            "lost_changes",
            None,
            lambda: stop_everything.stop_for_damage(persona_dir, list(PAIR_DATABASES), "dry run", older=older),
        )
    raise refusal


def hand_over_lost_changes(db_path: str | Path, finding: str, *, finder: str) -> None:
    """What an open and the hourly copy do with a finding of `_finding` that says changes were lost: the alarm row, then the note
    and the stop through ``check_failed``. The caller has closed its connection to the database."""
    from brain.health.anomaly import BrainIntegrityError

    _report_lost_changes(Path(db_path), finding)
    check_failed(db_path, BrainIntegrityError(str(db_path), _LOST_CHANGES[finding]), finder=finder, older=True)


def _make_copy_due(persona_dir: Path) -> None:
    """Have the hourly copy job run at its next quiet moment, whatever its cadence (spec 8.6): its own cadence file says now.

    Accepted edge (#838 step 24b, P4): while a copy of the pair keeps failing, the gap stays and each recording open makes the
    job due again, so it is tried at each quiet moment rather than once an interval."""
    from brain.bridge import persisted_cadence

    now = persisted_cadence.CadenceState(next_at=datetime.now(UTC))
    persisted_cadence.save_cadence(persona_dir, dev_constants.DB_COPY_CADENCE_FILE, now)


@contextmanager
def unrecorded_transaction(conn: sqlite3.Connection, db_path: str | Path) -> Iterator[None]:
    """One write transaction with none of the recording triggers in place and the change log off the connection, for a layout
    change whose filling is worked out from each row itself (spec 8.4, "The peak column"): it writes no log row, does not move
    the counter, and neither can stop it. The log and the triggers are put back afterwards. On a connection that records nothing
    it is a plain write transaction."""
    # asked for recording: the mark its open made
    recording = conn.execute("SELECT 1 FROM temp.sqlite_master WHERE name = ?", (_RECORDING_MARK,)).fetchone() is not None
    logged = False
    if recording:
        logged = _attached_log(conn) is not None
        _detach_log(conn)
    try:
        with write_transaction(conn):
            yield
    finally:
        if recording:
            if logged:
                _attach_log(conn, Path(db_path))
            _install_change_recording(conn, Path(db_path))


def _install_change_recording(conn: sqlite3.Connection, db_path: Path, *, dry_reads: DryRunReads | None = None) -> None:
    """(Re)create this connection's one full set of triggers from the database's own table and column lists (spec 8.4, build
    answers B17, B28): recording ones, or, when the log cannot be used, ones that only move the counter. Nothing is written to
    either file when all it needs already exists.

    A counter that cannot be made and a layout that cannot be read raise, after the report: the open fails. Where triggers are
    already in place they stay. The log is taken off while the counter is made, and given up only if its own write lock then
    cannot be had, so a held log never stops the counter and a held database never costs the log. The triggers name the
    columns, so a later ``DROP COLUMN`` on a recorded table would have to drop them first.

    A log that reads ahead of the counter here hands the database to the repair, like the compare (`_hand_over`).
    """
    detached = False
    ahead = False
    try:
        # With recursive triggers an INSERT OR REPLACE fires the delete trigger of the row it replaces too.
        conn.execute("PRAGMA recursive_triggers = ON")
        tables = _recorded_tables(conn)
        if not _counter_ready(conn):
            # BEGIN IMMEDIATE locks every attached file, so the log comes off while the counter is made
            detached = not conn.in_transaction and _attached_log(conn) is not None
            if detached:
                _detach_log(conn)
            # Another program holding memories.db at the first open without a counter: about 31 s of waiting, then this open
            # and with it the start fail; the next start tries again (#838 build answer B36, P4).
            _create_counter(conn)
            if detached:
                _attach_log(conn, db_path)
    except integrity_retry.DATABASE_FAULTS as exc:
        if _has_recording_triggers(conn):
            _report_database(db_path, exc, "the triggers already there stay")
            return
        _report_database(db_path, exc, "the open fails")
        raise
    if detached and _attached_log(conn) is not None and (fault := _log_lock_fault(conn)) is not None:
        _report_unrecorded(db_path, _change_log_path(db_path), fault)
        _detach_log(conn)
    log_path = _attached_log(conn)
    layout_ids: dict[str, int] | None = None
    if log_path is not None:
        try:
            layout_ids = _prepare_log(conn, log_path.stem, f"{db_path.stem}_layouts", tables)
            # Read the log first: a write that lands between the two reads can then only raise the counter.
            ahead = _log_high_water(conn, log_path.stem) > database_counter(conn)
        except (*integrity_retry.DATABASE_FAULTS, OSError) as exc:
            layout_ids = None
            # preparing the log locks the database too: a lock with the log free is the database's. The usual wait has just
            # been spent, so this only asks whether the log is held now
            with _no_wait(conn):
                database_held = is_lock_error(exc) and _log_lock_fault(conn) is None
            if database_held:
                _report_database(db_path, exc, "its changes on this connection are counted, not recorded")
            else:
                _report_unrecorded(db_path, log_path, exc)
            _detach_log(conn)
    if ahead:  # outside the try above: no handler of a log fault may swallow the hand-over
        _hand_over(conn, db_path, "log_ahead", finder="change recording", dry_reads=dry_reads)
    _drop_recording_triggers(conn)
    for table in tables:
        if layout_ids is None:
            _create_counting_triggers(conn, table)
        else:
            _create_recording_triggers(conn, log_path.stem, table, layout_ids[table.name])


class _Table(NamedTuple):
    """A recorded table: its name, its key columns, the columns recorded and the event that fires its update trigger."""

    name: str
    keys: list[str]
    columns: list[str]
    update_event: str


def _recorded_tables(conn: sqlite3.Connection) -> list[_Table]:
    """Every ordinary table: not virtual, not an FTS shadow table, not SQLite's own, not the counter and not left out
    (``_UNRECORDED_TABLES``). A table without a primary key is keyed by ``rowid``. Where columns are left out the update trigger
    names the others, so that a write of only those left out fires nothing; a column added later needs the triggers made anew."""
    tables = []
    for row in conn.execute("PRAGMA main.table_list").fetchall():
        name, kind = row[1], row[2]
        if kind != "table" or name.startswith("sqlite_") or name == _COUNTER_TABLE or name in _UNRECORDED_TABLES:
            continue
        info = conn.execute(f"PRAGMA main.table_info({_quoted(name)})").fetchall()
        keys = [column[1] for column in sorted(info, key=lambda column: column[5]) if column[5]]
        columns = [column[1] for column in info if column[1] not in _UNRECORDED_COLUMNS.get(name, ())]
        update_event = "UPDATE" if len(columns) == len(info) else "UPDATE OF " + ", ".join(map(_quoted, columns))
        tables.append(_Table(name, keys or ["rowid"], columns, update_event))
    return tables


def _prepare_log(conn: sqlite3.Connection, log: str, layouts: str, tables: list[_Table]) -> dict[str, int]:
    """Make the log hold every table's row (columns are only ever added) and return each table's layout id. Writes only when
    something is missing, so an ordinary open takes no write lock."""
    keys_wanted = max((len(table.keys) for table in tables), default=0)
    values_wanted = max((len(table.columns) for table in tables), default=0)
    wanted = [f"k{i}" for i in range(keys_wanted)] + [f"v{i}" for i in range(values_wanted)]
    wanted_layouts = {
        table.name: (table.name, json.dumps(table.keys), json.dumps(table.columns))  # two text columns of the log's layout table
        for table in tables
    }

    def present() -> tuple[set[str], dict[tuple[str, str, str], int]]:
        columns = {row[1] for row in conn.execute(f"PRAGMA {_LOG_SCHEMA}.table_info({_quoted(log)})").fetchall()}
        ids: dict[tuple[str, str, str], int] = {}
        if conn.execute(f"PRAGMA {_LOG_SCHEMA}.table_info({_quoted(layouts)})").fetchone() is not None:
            for row in conn.execute(f"SELECT id, tbl, keys, cols FROM {_LOG_SCHEMA}.{_quoted(layouts)}").fetchall():
                ids[(row[1], row[2], row[3])] = row[0]
        return columns, ids

    columns, ids = present()
    if not columns or not set(wanted) <= columns or not set(wanted_layouts.values()) <= ids.keys():
        with write_transaction(conn):
            conn.execute(
                f"CREATE TABLE IF NOT EXISTS {_LOG_SCHEMA}.{_quoted(log)} "
                "(seq INTEGER PRIMARY KEY AUTOINCREMENT, op TEXT NOT NULL, layout INTEGER, at TEXT)"
            )
            conn.execute(
                f"CREATE TABLE IF NOT EXISTS {_LOG_SCHEMA}.{_quoted(layouts)} "
                "(id INTEGER PRIMARY KEY, tbl TEXT NOT NULL, keys TEXT NOT NULL, cols TEXT NOT NULL, UNIQUE (tbl, keys, cols))"
            )
            columns, _ = present()
            for column in wanted:
                if column not in columns:
                    conn.execute(f"ALTER TABLE {_LOG_SCHEMA}.{_quoted(log)} ADD COLUMN {column}")  # no type: values are kept as they are
            for layout in wanted_layouts.values():
                conn.execute(f"INSERT OR IGNORE INTO {_LOG_SCHEMA}.{_quoted(layouts)} (tbl, keys, cols) VALUES (?, ?, ?)", layout)
        _, ids = present()
    return {table: ids[layout] for table, layout in wanted_layouts.items()}


_EVENTS = (("insert", "INSERT", "NEW"), ("update", "UPDATE", "OLD"), ("delete", "DELETE", "OLD"))


def _create_trigger(conn: sqlite3.Connection, op: str, event: str, table: _Table, body: str) -> None:
    if op == "update":
        event = table.update_event
    conn.execute(
        f"CREATE TEMP TRIGGER {_quoted(f'{_TRIGGER_PREFIX}{op}_{table.name}')} AFTER {event} ON main.{_quoted(table.name)} "
        f"BEGIN {body} END"
    )


def _create_counting_triggers(conn: sqlite3.Connection, table: _Table) -> None:
    for op, event, _ in _EVENTS:
        _create_trigger(conn, op, event, table, f"{_COUNT_BY_TWO};")


def _create_recording_triggers(conn: sqlite3.Connection, log: str, table: _Table, layout: int) -> None:
    # The log and the counter are written unqualified (SQLite allows no schema name in a TEMP trigger's body); the log's name is
    # unique across the attached files. The counter moves first and the log row takes its new value as the row's number.
    for op, event, key_row in _EVENTS:
        names = ["seq", "op", "layout"] + [f"k{i}" for i in range(len(table.keys))]
        values = [f"(SELECT seq FROM {_COUNTER_TABLE})", f"'{op}'", str(int(layout))]
        values += [f"{key_row}.{_quoted(key)}" for key in table.keys]
        if op == "delete":
            names.append("at")
            values.append("strftime('%Y-%m-%dT%H:%M:%fZ', 'now')")
        else:
            names += [f"v{i}" for i in range(len(table.columns))]
            values += [f"NEW.{_quoted(column)}" for column in table.columns]
        insert = f"INSERT INTO {_quoted(log)} ({', '.join(names)}) VALUES ({', '.join(values)});"  # noqa: S608 (own schema)
        _create_trigger(conn, op, event, table, f"{_COUNT_RECORDED}; {insert}")


def _has_recording_triggers(conn: sqlite3.Connection) -> bool:
    found = conn.execute("SELECT name FROM temp.sqlite_master WHERE type = 'trigger'").fetchall()
    return any(row[0].startswith(_TRIGGER_PREFIX) for row in found)


def _drop_recording_triggers(conn: sqlite3.Connection) -> None:
    found = conn.execute("SELECT name FROM temp.sqlite_master WHERE type = 'trigger'").fetchall()
    for row in found:
        if row[0].startswith(_TRIGGER_PREFIX):
            conn.execute(f"DROP TRIGGER temp.{_quoted(row[0])}")


# ---- The links' decay (#838 spec 8.4, build answer B64) -----------------------------------------------------------------------


def _is_decay_amount(amount: object) -> bool:
    """True for an amount a decay can have: a finite number of 0 or more."""
    return isinstance(amount, (int, float)) and 0 <= amount < math.inf


def decay_links(conn: sqlite3.Connection, amount: float) -> None:
    """Take ``amount`` from the weight of every link, never below 0, inside the write transaction the caller has open.

    One statement, and one row in the change log for all of it: kind ``decay``, the amount in ``k0``, no row per link. The
    counter moves by two, once, and the row takes the second number, so a lost row leaves a break the replay does not go over.
    The trigger on a changed link is taken off for the statement, on this connection alone, and made again from its own text.
    A connection that only counts does the same and writes no row. A savepoint is set before the trigger is taken off, and a
    failure goes back to it, so that weights, counter, trigger and row are as before also in a transaction that the caller goes
    on to commit; what the caller did in it stays (B74)."""
    if not _is_decay_amount(amount):
        raise ValueError(f"decay rate must be a finite non-negative number, got {amount!r}")
    if amount == 0 or conn.execute(f"SELECT 1 FROM main.{_LINKS_TABLE} LIMIT 1").fetchone() is None:
        return
    name = f"{_TRIGGER_PREFIX}update_{_LINKS_TABLE}"
    found = conn.execute("SELECT sql FROM temp.sqlite_master WHERE type = 'trigger' AND name = ?", (name,)).fetchone()
    if found is None:  # a connection that records and counts nothing
        conn.execute(_DECAY, (amount,))
        return
    trigger = found[0]
    conn.execute("SAVEPOINT links_decay")
    try:
        conn.execute(f"DROP TRIGGER temp.{_quoted(name)}")
        conn.execute(_DECAY, (amount,))
        conn.execute(trigger.replace("CREATE TRIGGER", "CREATE TEMP TRIGGER", 1))  # SQLite keeps the text without TEMP
        conn.execute(_COUNT_BY_TWO)
        if _COUNT_BY_TWO not in trigger:  # it records: one that only counts writes no row
            log = _attached_log(conn).stem
            layouts = f"{log.removesuffix('_changes')}_layouts"
            conn.execute(
                f"INSERT INTO {_LOG_SCHEMA}.{_quoted(log)} (seq, op, layout, k0) VALUES ((SELECT seq FROM {_COUNTER_TABLE}), "  # noqa: S608
                f"'decay', (SELECT max(id) FROM {_LOG_SCHEMA}.{_quoted(layouts)} WHERE tbl = ?), ?)",
                (_LINKS_TABLE, amount),
            )
        conn.execute("RELEASE links_decay")
    except BaseException:
        if conn.in_transaction:  # SQLite may have ended it, and the savepoint with it
            # Should the going back itself fail (a failing disk), the first error is raised and nothing more is done: a caller
            # that then commits keeps what the decay had done, and may be left without the trigger.
            with suppress(sqlite3.Error):
                conn.execute("ROLLBACK TO links_decay")
                conn.execute("RELEASE links_decay")
        raise


# ---- The numbering (#838 build answer B17): the database gives the numbers, inside each write --------------------------------
# A recorded change of a row raises the counter by 1 and takes the new value as its log row's number; an unrecorded one raises
# it by 2 and leaves a break in the log's numbers. The links' decay raises it by 2 once, however many links there are, and its
# one row takes the second number (B64). So a row's number is the counter at its change, whichever connections are open, and
# nothing ever restarts the numbering. The log column is AUTOINCREMENT only so that its stored highest number
# (``sqlite_sequence``) outlives a clearing.


def _counter_ready(conn: sqlite3.Connection) -> bool:
    return _has_counter(conn) and conn.execute(f"SELECT 1 FROM main.{_COUNTER_TABLE}").fetchone() is not None


def _create_counter(conn: sqlite3.Connection) -> None:
    with write_transaction(conn):
        conn.execute(
            f"CREATE TABLE IF NOT EXISTS main.{_COUNTER_TABLE} (id INTEGER PRIMARY KEY CHECK (id = 1), seq INTEGER NOT NULL)"
        )
        conn.execute(f"INSERT OR IGNORE INTO main.{_COUNTER_TABLE} (id, seq) VALUES (1, 0)")


def _has_counter(conn: sqlite3.Connection) -> bool:
    found = conn.execute("SELECT 1 FROM main.sqlite_master WHERE type = 'table' AND name = ?", (_COUNTER_TABLE,))
    return found.fetchone() is not None


def database_counter(conn: sqlite3.Connection) -> int:
    """The number the database's counter holds; 0 for a database that was never recorded, and for one whose counter holds no
    whole number: compared as it stands, such a value would fail every open (#838 B61, an old file that is put back)."""
    if not _has_counter(conn):
        return 0
    row = conn.execute(f"SELECT seq FROM main.{_COUNTER_TABLE}").fetchone()
    return row[0] if row is not None and type(row[0]) is int else 0


def stored_counter(path: str | Path, uri_options: str = "") -> int:
    """The counter held in a database file, read with no write (the copy job records it for each copy of the pair).
    ``uri_options``: as `open_copy_source`'s."""
    with closing(open_copy_source(path, uri_options)) as conn:
        return database_counter(conn)


def _log_high_water(conn: sqlite3.Connection, log: str) -> int:
    """The highest number the log ever gave out (``sqlite_sequence``, which outlives a clearing); 0 with no log."""
    if _attached_log(conn) is None:
        return 0
    if conn.execute(f"SELECT 1 FROM {_LOG_SCHEMA}.sqlite_master WHERE name = 'sqlite_sequence'").fetchone() is None:
        return 0
    row = conn.execute(f"SELECT seq FROM {_LOG_SCHEMA}.sqlite_sequence WHERE name = ?", (log,)).fetchone()
    return 0 if row is None else row[0]


def newest_copy_counter(db_path: Path, dry_reads: DryRunReads | None = None) -> int | None:
    """The counter the newest good copy of this database holds, from the pair record; None when there is no usable record (a
    database outside the pair, a missing, empty or damaged record, or one without both counters)."""
    if db_path.name not in PAIR_DATABASES:
        return None
    record = db_path.parent / dev_constants.DB_PAIR_RECORD_FILENAME
    found = stat_path(record)
    if found is None:
        return None
    cached = _pair_counters.get(str(record))
    if cached is None or cached[0] != found[:3]:
        from brain.health.json_io import Recovery, dry_kwargs, read_json

        data = read_json(
            record, default=dict, recover=Recovery.HEAL, expect=dict, persona_dir=db_path.parent, **dry_kwargs(dry_reads)
        )
        counters = {
            name: entry["counter"]
            for name, entry in data.items()
            if isinstance(entry, dict) and type(entry.get("counter")) is int
        }
        cached = _pair_counters[str(record)] = (found[:3], counters)
    counters = cached[1]
    return counters.get(db_path.name) if all(name in counters for name in PAIR_DATABASES) else None


def _finding(database: int, log: int | None, copy: int | None) -> str | None:
    """Spec 8.6 and build answer B17, by direction; ``log`` is None for a connection that cannot record. A database ahead by
    exactly one is a crash between the two commits (two, when the commit was a decay of the links: reported as short). How far
    it is ahead is measured from the larger of the log's stored highest number and the newest copy's counter: a break the copy
    already covers is none.

    Accepted edge (#838 B18 Q2, S42, S137), where the two numbers are compared: a database that lost saved changes while its log
    cannot be read. The unrecorded changes made meanwhile raise the counter past the log's highest number, so when the log can be
    read again it looks behind, not ahead, and the changes it held are cleared after the next copy, unseen. It takes both faults
    at once, and one event can cause both: a failing disk, or an older database file copied in by hand with permissions that
    leave the log unreadable. Nothing is built for it.

    Accepted edge (#838 B42 case 4, S196): after a step back to a version of the app without the change log, what that
    version wrote moves neither the counter nor the log, so nothing is seen here and no copy is made due. When real damage comes
    after the upgrade and before the first copy, the comparison before the restore finds the memories and links that the older
    version made and the damaged file still shows, and offers them (B65). Lost stay, with the damaged file kept 14 days: its
    changes of memories both files hold, its deletions, its changes of link weights, the links when ``hebbian.db`` itself is
    damaged, the tuning results in other tables of ``memories.db`` and what stood in a part that cannot be read."""
    if log is not None and log > database:
        return "log_ahead"
    if copy is not None and database < copy:
        return "behind_copy"
    if log is not None and database - max(log, copy or 0) > 1:
        return "log_behind"
    return None


def _compare_change_counter(
    conn: sqlite3.Connection, db_path: Path, log_path: Path, *, dry_reads: DryRunReads | None = None
) -> str | None:
    """Compare the database's counter with its log and with its newest copy and return what is wrong (`_finding`), None when
    nothing is or when it cannot be told. A database that cannot be read here is left to the connection's own statements and the
    integrity check.

    A database that lost changes is told from the first reading, whoever holds the database: the log is read before the counter
    and a database commits before its log, so it is never a matter of timing. A log that looks short is looked at again while
    nobody can write either file."""

    def look() -> str | None:
        copy = newest_copy_counter(db_path, dry_reads)  # first: a copy published meanwhile cannot then be newer than the counter
        log = None
        if _attached_log(conn) is not None:
            try:
                log = _log_high_water(conn, log_path.stem)  # before the counter: a write in between cannot look like "ahead"
            except integrity_retry.DATABASE_FAULTS as exc:
                _report_unrecorded(db_path, log_path, exc)
                _detach_log(conn)
        return _finding(database_counter(conn), log, copy)

    try:
        finding = look()
        if finding != "log_behind":
            return finding
        # A write can land between the two files' commits or reads: look again while nobody can write either. No wait: with a
        # writer there, a later open compares.
        try:
            with _no_wait(conn):
                conn.execute("BEGIN IMMEDIATE")
        except sqlite3.OperationalError:
            return None
        try:
            return look()
        finally:
            if conn.in_transaction:
                conn.rollback()
    except integrity_retry.DATABASE_FAULTS:
        logger.debug("could not compare %s with its change log", db_path, exc_info=True)
        return None
    except OSError as exc:  # the pair record cannot be looked at or read: no compare, and the open goes on
        from brain.health.report import report_io_fault

        report_io_fault(db_path.parent, db_path.parent / dev_constants.DB_PAIR_RECORD_FILENAME, exc)
        return None


def lost_changes(
    db_path: str | Path, held: Callable[[Path, BaseException], bool], *, beside_writers: bool = False
) -> str | None:
    """What the open's comparison says ``db_path`` has lost (`_finding`: "behind_copy" or "log_ahead"), None when nothing, told
    with none of the open's effects, for the repair's look before it changes anything (spec 8.5) and the hourly copy's before
    it replaces a copy (8.3): nothing is stopped, reported or moved, and no database or log is made (with ``beside_writers``
    their empty ``-wal`` and ``-shm`` can be). A missing database counts as 0 and is not made; a
    log that is not there is not made; a log that cannot be read counts as none, as at the open, which detaches it. An error at
    the log for which ``held`` answers yes raises: another program holds it, or, for the repair, the fault may pass. A pair record that cannot be read raises its ``OSError``: the database could then
    not be compared with its copy, which is not a pass.

    ``beside_writers`` (the hourly copy): both files are opened plain read-only. `untouched_uri_options` reads a file with no
    ``-wal`` as unchanging, so a writer that starts meanwhile would show in the log and not in the database: a false finding,
    which would stop a healthy app.

    As at the open, a replaced file whose counter is not below the log and the record passes."""
    db_path = Path(db_path)
    if db_path.name not in PAIR_DATABASES:
        return None
    log_path = _change_log_path(db_path)
    copy = newest_copy_counter(db_path)
    there = database_file_state(db_path) is DatabaseFile.PRESENT
    options = (lambda path: "") if beside_writers else untouched_uri_options
    source = (
        open_copy_source(db_path, options(db_path))
        if there
        else sqlite3.connect(":memory:", uri=True, factory=PrivateTextConnection)
    )
    with closing(source) as conn:
        log = None
        try:
            log_there = stat_path(log_path) is not None
        except OSError as exc:  # a file where the folder belongs, say: a log that cannot be read
            if held(log_path, exc):
                raise
            log_there = False
        if log_there:
            try:  # for the repair not a byte of the log's side files changes either: it can lie behind a linked folder
                uri = _file_uri(log_path, "ro") + options(log_path)
                conn.execute(f"ATTACH DATABASE ? AS {_LOG_SCHEMA}", (uri,))
                log = _log_high_water(conn, log_path.stem)
            except integrity_retry.DATABASE_FAULTS as exc:
                if held(log_path, exc):
                    raise
        finding = _finding(database_counter(conn) if there else 0, log, copy)
    return finding if finding in _LOST_CHANGES else None


def _warn_finding(db_path: Path, finding: str) -> None:
    warn_throttled(
        logger,
        f"change-counter:{db_path}:{finding}",
        "change counter of %s against its log and copy: %s",
        db_path,
        finding,
        exc_info=False,
    )


def _report_log_behind(db_path: Path, log_path: Path) -> None:
    """The database is intact: changes are missing from its log."""
    from brain.health.report import report_io_fault

    folder = db_path.parent
    _warn_finding(db_path, "log_behind")
    report_io_fault(
        folder,
        log_path,
        RuntimeError("the change log holds fewer changes than the database"),
        file=_reported_name(folder, log_path),
    )


def _report_lost_changes(db_path: Path, finding: str) -> None:
    from brain.health.anomaly import BrainAnomaly
    from brain.health.report import report_anomaly

    folder = db_path.parent
    _warn_finding(db_path, finding)
    report_anomaly(
        folder,
        BrainAnomaly(
            timestamp=datetime.now(UTC),
            file=_reported_name(folder, db_path),
            kind="sqlite_integrity_fail",
            action="alarmed_unrecoverable",
            quarantine_path=None,
            likely_cause="unknown",
            detail=_LOST_CHANGES[finding],
        ),
        failure_of=db_path,
    )


def _file_uri(db_path: str | Path, mode: str) -> str:
    """The URI of a database file in ``mode``: ``ro`` or ``rw``, neither of which creates the file."""
    return f"{Path(db_path).absolute().as_uri()}?mode={mode}"


def _clear_in_slices(conn: sqlite3.Connection, log: str, up_to: int, should_stop: Callable[[], bool]) -> None:
    """Delete the rows numbered ``up_to`` or below, lowest first, one transaction a slice. The next slice's row count comes from
    how long the last one held the write lock, its commit included (a commit costs with the bytes it frees). The shortest hold
    since the last one-row slice is what a commit costs on this disk whatever its size; a slice aims to hold the lock no more
    than ``CHANGE_LOG_CLEAR_SLICE_S`` past that, so a slow disk never keeps the slices at one row. The count at most doubles,
    from one row. The checkpoint runs after the commit, with the lock free."""
    table = _quoted(log)
    delete = f"DELETE FROM {table} WHERE seq IN (SELECT seq FROM {table} WHERE seq <= ? ORDER BY seq LIMIT ?)"  # noqa: S608
    conn.execute("PRAGMA wal_autocheckpoint = 0")
    rows, shortest = 1, float("inf")
    while True:
        with write_transaction(conn):
            started = time.monotonic()
            deleted = conn.execute(delete, (up_to, rows)).rowcount
        held = time.monotonic() - started
        conn.execute("PRAGMA wal_checkpoint(PASSIVE)")
        if deleted < rows or should_stop():
            return
        # measured again at every one-row slice: a disk that turns slower would else hold the slices at one row for good
        shortest = held if rows == 1 else min(shortest, held)
        grown = held - shortest
        fits = rows * dev_constants.CHANGE_LOG_CLEAR_SLICE_S / grown if grown else 2 * rows
        rows = max(1, int(min(2 * rows, fits)))
        time.sleep(dev_constants.CHANGE_LOG_CLEAR_SLICE_S)


def clear_change_log(db_path: str | Path, up_to: int, should_stop: Callable[[], bool] = lambda: False) -> None:
    """Delete the rows numbered ``up_to`` or below from the change log of ``db_path`` (spec 8.3).

    ``up_to`` is the counter stored in the database's newly published copy, never the live one: every row's number is the counter at
    its change (build answer B17), so a change made after the copy has a higher number and stays. Only the log file is opened, so the database is not locked. A store's write needs the log's write lock, so
    the rows go in slices, lowest numbers first, each its own transaction, with a pause between them that a waiting writer's
    retries fall into; between two slices ``should_stop`` is asked (#838 B91). A clearing cut short leaves the higher rows, and
    the next one takes them. The log's highest number
    (``sqlite_sequence``) stays. A log that is not there, or was never prepared, has nothing to clear. A failure is reported and
    never raised: the copy stands, and a later clearing takes the rows."""
    db_path = Path(db_path)
    log_path = _change_log_path(db_path)
    log = log_path.stem
    try:
        if stat_path(log_path) is None:
            return
        with closing(
            sqlite3.connect(
                _file_uri(log_path, "rw"), uri=True, timeout=default_profile().busy_timeout_s, factory=PrivateTextConnection
            )
        ) as conn:
            if conn.execute("SELECT 1 FROM sqlite_master WHERE name = ?", (log,)).fetchone() is None:
                return
            _clear_in_slices(conn, log, up_to, should_stop)
            try:
                # only an emptied log: rewriting one with rows holds its lock for long, and a store's write waits for it
                if not should_stop() and conn.execute(f"SELECT 1 FROM {_quoted(log)} LIMIT 1").fetchone() is None:  # noqa: S608
                    conn.execute("VACUUM")
                    conn.execute("PRAGMA wal_checkpoint(PASSIVE)")  # in WAL mode the file itself shrinks at a checkpoint
            except sqlite3.Error as exc:
                if not is_not_the_files_fault(exc):
                    raise
                logger.warning("the change log %s was cleared but its file could not be made smaller (%s)", log_path, exc)
    except (*integrity_retry.DATABASE_FAULTS, OSError) as exc:
        from brain.health.report import report_io_fault

        folder = db_path.parent
        logger.warning("could not clear the change log %s after its database was copied (%s)", log_path, exc)
        fault = RuntimeError(f"the change log could not be cleared after the database was copied: {exc}")
        report_io_fault(folder, log_path, fault, file=_reported_name(folder, log_path))


# ---- The replay (#838 spec 8.7 step 3 (b)) -----------------------------------------------------------------------------------


class ReplayImpossibleError(Exception):
    """The change log of a database cannot be replayed in full (spec 8.7 step 3): its copy goes back as it is."""


def readable_counter(db_path: str | Path) -> int | None:
    """The counter of a damaged database file, None when the file is empty or missing or the counter cannot be read."""
    try:
        if database_file_state(db_path) is not DatabaseFile.PRESENT:
            return None
        return stored_counter(db_path)
    except (OSError, *integrity_retry.DATABASE_FAULTS):
        return None


def is_not_the_files_fault(exc: sqlite3.Error) -> bool:
    """True when ``exc`` says nothing about what the file holds (a held file, a full or read-only disk, a disk error): the
    attempt is made again."""
    code = getattr(exc, "sqlite_errorcode", None)
    return isinstance(code, int) and code & 0xFF in _NOT_THE_FILES_FAULT


def may_pass(path: Path, exc: BaseException) -> bool:
    """True when ``exc``, met while ``path`` (a database or its change log) was looked at, is a fault from outside that a later
    look may not meet: `is_not_the_files_fault` of the error or of an integrity check's cause, too little memory for the
    check, or a failed look at the file (``OSError``). A disk error, "cannot open" and a failed look can also come from a file
    that stays unreadable, so for those the file is read once more (`brain.health.unreadable.read_fault`): one that does not
    read then, and a folder, is not a passing fault (#838 spec 8.5, B55)."""
    from brain.health.anomaly import BrainIntegrityError
    from brain.health.unreadable import read_fault

    cause = exc.__cause__ if isinstance(exc, BrainIntegrityError) else exc
    if isinstance(cause, MemoryError):
        return True
    if not isinstance(cause, OSError):
        if not is_not_the_files_fault(cause):
            return False
        if cause.sqlite_errorcode & 0xFF not in (sqlite3.SQLITE_IOERR, sqlite3.SQLITE_CANTOPEN):
            return True
    if read_fault(path) is not None:
        return False
    found = stat_path(path)
    return found is None or not found.is_dir  # `read_fault` answers None for a folder too, where nothing was read


def replay_change_log(conn: sqlite3.Connection, db_path: str | Path, damaged: int | None) -> None:
    """Apply to ``conn``, a copy of ``db_path`` opened without recording, every change the database's log holds after the copy, in
    one transaction LEFT OPEN for the caller to commit (the pair is committed together or not at all).

    Plain SQL, never a store method, each row as the operation it was, by its key, in the order of the numbers; the values go
    from the log to the table inside SQLite, so each keeps its storage class and value. A ``decay`` row runs the decay's own
    statement with its amount at its place. The counter is set to the last number.

    ``ReplayImpossibleError`` when the replay would not be in full: the log is missing, damaged or cannot be read; two or more
    numbers are missing in a row (one is the crash between the two commits, S43), or three or more in front of a ``decay`` row,
    which stands for two numbers; ``damaged``, the damaged file's counter, is more than one above the last number the log gave
    out; ``damaged`` is unknown and that last number is below the copy's counter; a decay's amount is none a decay can have; or
    a layout is not what the copy or the triggers have. A statement that
    fails raises its ``sqlite3.Error``, which `is_not_the_files_fault` tells apart.

    Accepted edges (#838 step 24b, P4):
    - an ``INSERT OR REPLACE`` replays as a delete and an insert, and the new row can get another ``rowid`` than it had (only
      ``cost_series_verdicts`` is written so, and nothing reads its rowid);
    - one lost change is not seen: a memory removed by it comes back (S43). A lost ``decay`` row is seen, unless it was the
      last one and the damaged file's counter cannot be read: the links then keep that span's weakening too much."""
    from brain.health.unreadable import database_is_held

    log_path = _change_log_path(Path(db_path))
    log = log_path.stem
    try:
        _check_log(log_path, Path(db_path))
    except OSError as exc:  # it cannot even be looked at: a file at the folder's place, or no permission
        if database_is_held(log_path, exc) or may_pass(log_path, exc):
            raise
        raise ReplayImpossibleError(f"the record of changes cannot be read: {exc}") from exc
    try:
        conn.execute(f"ATTACH DATABASE ? AS {_LOG_SCHEMA}", (str(log_path),))
        conn.execute("BEGIN")
        source = f"{_LOG_SCHEMA}.{_quoted(log)}"
        if conn.execute(f"SELECT 1 FROM {_LOG_SCHEMA}.sqlite_master WHERE name = ?", (log,)).fetchone() is None:
            raise ReplayImpossibleError("the record of changes is empty")
        copy = database_counter(conn)
        rows = conn.execute(f"SELECT seq, op, layout FROM {source} WHERE seq > ? ORDER BY seq", (copy,)).fetchall()
        last = copy
        for seq, op, _ in rows:
            if seq - last > (3 if op == "decay" else 2):  # a decay's row stands for its two numbers (B64)
                raise ReplayImpossibleError("some changes are missing from the record")
            last = seq
        high = _log_high_water(conn, log)
        # A log that never gave out the copy's number was made anew since, and a damaged file that says nothing cannot show
        # what it lacks. Accepted edge (B99, P4): after a new log (also after a salvage, or a restore without replay), a
        # crash or changes made unrecorded, with nothing recorded before the next hourly copy, this refuses although that
        # database lost nothing. The pair is refused together, so what the other one's log holds is not made again either:
        # with the pair record there, only the newer memories and links are offered back.
        if damaged is None and high < copy:
            raise ReplayImpossibleError("the record of changes does not go back as far as the backup")
        if max(high, damaged or 0) - last > 1:
            raise ReplayImpossibleError("the newest changes are missing from the record")
        layouts = f"{_LOG_SCHEMA}.{_quoted(f'{Path(db_path).stem}_layouts')}"
        used = {layout for _, _, layout in rows}  # the table keeps layouts no row uses any more
        statements = {
            row[0]: _replay_statements(conn, source, row[1], json.loads(row[2]), json.loads(row[3]))
            for row in conn.execute(f"SELECT id, tbl, keys, cols FROM {layouts}").fetchall()
            if row[0] in used
        }
        for seq, op, layout in rows:
            _apply(conn, statements[layout], op, seq)
        if max(last, high) > copy:
            _create_counter(conn)
            conn.execute(f"UPDATE main.{_COUNTER_TABLE} SET seq = ?", (max(last, high),))
    except (KeyError, TypeError, ValueError) as exc:  # a layout or a row that is not what the triggers write
        # not `!r`: a `UnicodeDecodeError` (SQLite's own error text, `DATABASE_FAULTS`) shows the bytes it could not decode there
        raise ReplayImpossibleError(f"the record of changes cannot be applied: {type(exc).__name__}: {exc}") from exc


def look_again_at_unread[T](look: Callable[[], T]) -> T:
    """``look()``, made once more at once when an integrity check could not read a page: it says so in its rows, with no SQLite
    error as its cause (#838 B105)."""
    from brain.health.anomaly import BrainIntegrityError

    try:
        return look()
    except BrainIntegrityError as exc:
        if exc.__cause__ is not None or integrity_retry.is_damage(exc):
            raise
        return look()


def _check_log(log_path: Path, db_path: Path) -> None:
    """``ReplayImpossibleError`` unless the change log of ``db_path`` is there and passes the integrity check (a short index in it
    is always mended). A held log and a fault that may pass (`may_pass`: a mend's full or read-only disk among them, and
    "cannot open" for a log that reads right after) propagate; any other fault is a log that cannot be read (spec 8.7 (b))."""
    from brain.health.anomaly import BrainIntegrityError
    from brain.health.unreadable import database_is_held

    found = stat_path(log_path)
    if found is None or found.size == 0:  # an empty file is no log, and a connect would delete the ``-wal`` beside it
        raise ReplayImpossibleError("the record of changes is missing")
    try:
        look_again_at_unread(partial(check_database_file, log_path, caller="replay", mends=db_path))
    except (BrainIntegrityError, *integrity_retry.DATABASE_FAULTS) as exc:
        fault = exc.__cause__ if isinstance(exc, BrainIntegrityError) else exc  # the check raises SQLite's error as its cause
        # Accepted edge (B105, P4): a "cannot open" met every time while the read right after succeeds is tried without end.
        if database_is_held(log_path, exc) or may_pass(log_path, exc):
            raise fault from None
        why = exc.detail if isinstance(exc, BrainIntegrityError) else exc
        raise ReplayImpossibleError(f"the record of changes cannot be read: {why}") from exc


def _replay_statements(
    conn: sqlite3.Connection, source: str, table: str, keys: list[str], columns: list[str]
) -> dict[str, str]:
    """The statements that apply a log row of one layout, each taking the row's number as ``:seq``. ``ReplayImpossibleError`` when the
    copy does not have the table or a column of it: SQLite reads a quoted name it does not know as a string."""
    there = {row[1] for row in conn.execute(f"PRAGMA main.table_info({_quoted(table)})").fetchall()}
    if not there or not set(columns) <= there or not set(keys) <= there | {"rowid"}:
        raise ReplayImpossibleError(f"the backup does not match the layout of {table}")
    target = f"main.{_quoted(table)}"
    where = " AND ".join(f"{_quoted(key)} IS (SELECT k{i} FROM {source} WHERE seq = :seq)" for i, key in enumerate(keys))
    names = [_quoted(column) for column in columns]
    values = [f"v{i}" for i in range(len(columns))]
    # A table without a primary key is keyed by ``rowid``, which is not among its columns.
    by_rowid = ["rowid"] if keys == ["rowid"] and "rowid" not in columns else []
    insert_names = ", ".join(names + by_rowid)
    insert_values = ", ".join(values + ["k0"] * len(by_rowid))
    return {
        "insert": f"INSERT INTO {target} ({insert_names}) SELECT {insert_values} FROM {source} WHERE seq = :seq",  # noqa: S608
        "update": f"UPDATE {target} SET ({', '.join(names)}) = "  # noqa: S608 (the database's own names)
        f"(SELECT {', '.join(values)} FROM {source} WHERE seq = :seq) WHERE {where}",
        "delete": f"DELETE FROM {target} WHERE {where}",  # noqa: S608
        "present": f"SELECT 1 FROM {target} WHERE {where}",  # noqa: S608
        "amount": f"SELECT k0 FROM {source} WHERE seq = :seq",  # noqa: S608 (a decay's row)
    }


def _apply(conn: sqlite3.Connection, statements: dict[str, str], op: str, seq: int) -> None:
    """One log row. A logged row, inserted or updated, is put in place whether or not its key is there: the insert of a row that
    is updated here can be the one change a crash left out of the log, and the update holds the whole row."""
    at = {"seq": seq}
    if op == "delete":
        conn.execute(statements["delete"], at)
        return
    if op == "decay":
        amount = conn.execute(statements["amount"], at).fetchone()[0]
        if not _is_decay_amount(amount):
            raise ReplayImpossibleError(
                f"the record of changes holds a step that weakens links by a value the app cannot use: {amount!r}"
            )
        conn.execute(_DECAY, (amount,))
        return
    if op not in ("insert", "update"):
        raise ReplayImpossibleError(f"the record of changes holds a step the app does not know: {op!r}")
    # an update is by the OLD key; an insert's key is the new row's
    present = conn.execute(statements["present"], at).fetchone() is not None
    conn.execute(statements["update" if present else "insert"], at)


def reindex(conn: sqlite3.Connection) -> None:
    """Rebuild every index of the database itself: SQLite's own ``REINDEX``, table by table, and each search index. Under
    ``main.``, so that an attached change log is left alone (build answer B18). The caller runs the integrity check again
    afterwards (spec 8.7)."""
    tables = conn.execute("SELECT name, sql FROM main.sqlite_master WHERE type = 'table'").fetchall()
    for name, sql in tables:
        if not sql.startswith("CREATE VIRTUAL"):
            conn.execute(f"REINDEX main.{_quoted(name)}")
        elif "USING FTS5(" in sql.upper():
            rebuild_search_index(conn, name)


def rebuild_search_index(conn: sqlite3.Connection, table: str) -> None:
    """Rebuild one FTS5 search index from what it indexes (``memories``, or the copy of the text that ``works.db``'s keeps).
    The caller ends the transaction."""
    name = _quoted(table)
    conn.execute(f"INSERT INTO main.{name}({name}) VALUES('rebuild')")


# A search index and what goes with it: `names` is the index and then the tables that read it, `table` the table whose triggers
# keep it (none for an index the app writes itself). The index's own tables are named `<index>_...`.


def _index_entries(conn: sqlite3.Connection, names: tuple[str, ...], table: str | None) -> dict[tuple[str, str], bytes]:
    """What the database's own list holds of the search index: (type, name) to the bytes of the statement, names lower-cased."""
    rows = conn.execute("SELECT type, lower(name), lower(tbl_name), CAST(sql AS BLOB) FROM main.sqlite_master").fetchall()
    return {
        (kind, name): sql
        for kind, name, on, sql in rows
        if (kind == "table" and (name in names or name.startswith(f"{names[0]}_"))) or (kind == "trigger" and on == table)
    }


def search_index_is_the_app_s(
    conn: sqlite3.Connection, script: str, names: tuple[str, ...], table: str | None = None
) -> bool:
    """False when the database lists a statement of the search index (a table's, or a trigger on `table`) that is not the one
    `script` makes, or some of the index's own tables and not all of them; the integrity check does not load a search index's
    module, so such damage passes it. What `script` makes is read from a new database, since SQLite's versions may differ. A
    trigger or a reading table that is only absent, and an index that is not there at all, are not damage."""
    with closing(sqlite3.connect(":memory:", factory=PrivateTextConnection)) as new:
        new.executescript(script)
        made = _index_entries(new, names, table)
    listed = _index_entries(conn, names, table)
    own = {key for key in made if key[0] == "table" and key[1] not in names[1:]}
    there = own & listed.keys()
    return all(made.get(key) == sql for key, sql in listed.items()) and there in (set(), own)


def search_index_lost_its_words(conn: sqlite3.Connection, index: str) -> bool:
    """True when texts are indexed and the index's table of where its words are is empty, which every check of FTS5 passes and
    every search then comes back empty. Texts without a single word read so too."""
    lost = f"SELECT EXISTS (SELECT 1 FROM {_quoted(index + '_docsize')}) AND NOT EXISTS (SELECT 1 FROM {_quoted(index + '_idx')})"  # noqa: S608
    return bool(conn.execute(lost).fetchone()[0])


def drop_search_index(conn: sqlite3.Connection, names: tuple[str, ...], table: str | None = None) -> None:
    """Drop the triggers on `table`, the tables that read the search index, the index and any table of its own that damage left
    behind. A statement or table of it that damage made unloadable raises, and so does a name of it whose letter case changed
    inside its statement: ``DROP TABLE`` then leaves the old entry listed, and an index made beside it would leave a database
    that nothing can open."""
    triggers = conn.execute("SELECT name FROM main.sqlite_master WHERE type = 'trigger' AND lower(tbl_name) = ?", (table,))
    for (name,) in triggers.fetchall():
        conn.execute(f"DROP TRIGGER main.{_quoted(name)}")
    for name in reversed(names):
        conn.execute(f"DROP TABLE IF EXISTS main.{_quoted(name)}")
    left = conn.execute("SELECT name FROM main.sqlite_master WHERE type = 'table'").fetchall()
    for (name,) in left:
        if name.lower() in names or name.lower().startswith(f"{names[0]}_"):
            conn.execute(f"DROP TABLE main.{_quoted(name)}")


def mend_search_index(
    log: logging.Logger,
    conn: sqlite3.Connection,
    db_path: Path,
    index: str,
    found: str,
    error: str | None,
    remake: Callable[[sqlite3.Connection], None],
    report: Callable[[], None],
) -> bool | None:
    """Make a search index anew with ``remake``, which commits only an index that passes, after its check found ``found``; the
    warnings go to the caller's ``log``, the row is ``report``'s. True when nothing found is left unmended, None when a fault
    from outside kept the mend from its end.

    Texts without a single word read as an index that has lost its words (``no_index_words``): nothing is said until the mend
    shows which it was."""
    quiet = found == "no_index_words"
    if not quiet:
        log.warning(f"{index} check of %s: %s (%s)", db_path, found, error)
    try:
        remake(conn)
    except integrity_retry.DATABASE_FAULTS as exc:
        log.warning(f"{index} check of %s: %s (%s)", db_path, "rebuild_failed", exc)
        if not is_lock_error(exc):  # a held database is a lock and no damage
            from brain.health import damage_note
            from brain.health.report import report_io_fault

            persona_dir = damage_note.persona_dir_of(db_path)
            fault = RuntimeError(f"the search index could not be rebuilt: {exc}")
            report_io_fault(persona_dir, db_path, fault, file=damage_note.relative_name(persona_dir, db_path))
        return None if is_not_the_files_fault(exc) else False
    if quiet:
        if search_index_lost_its_words(conn, index):
            return True
        log.warning(f"{index} check of %s: %s (%s)", db_path, found, error)
    report()
    return True


def may_come_from_a_damaged_index(exc: BaseException) -> bool:
    """True for the errors a write raises over a damaged search index: SQLite's bare constraint error, its plain SQL error, a
    corruption error, or its error text quoting damaged bytes (``UnicodeDecodeError``)."""
    if isinstance(exc, UnicodeDecodeError):
        return True
    code = getattr(exc, "sqlite_errorcode", None)
    return code is not None and (code in (sqlite3.SQLITE_CONSTRAINT, sqlite3.SQLITE_ERROR) or code & 0xFF == sqlite3.SQLITE_CORRUPT)


def save_past_a_damaged_index[T](conn: sqlite3.Connection, save: Callable[[], T], mend: Callable[[], bool]) -> T:
    """``save()``, which writes something new in a transaction of its own. When it fails as over a damaged search index, any open
    transaction is rolled back (one a failed update or delete left open too) and ``mend()`` checks and mends the index on
    ``conn``. True from it says that the check ran to its end and left no damage it found unmended; the save is then made once
    more, whether or not anything was mended here, since another process may have mended it a moment before (#838 B86). False,
    or a mend that raises: the save's first error is raised. The caller holds no transaction of its own: it would be rolled back
    here and the second save would not bring its writes back."""
    try:
        return save()
    except integrity_retry.DATABASE_FAULTS as exc:
        if not may_come_from_a_damaged_index(exc):
            raise
        try:
            if conn.in_transaction:
                conn.rollback()
            checked = mend()
        except Exception:  # noqa: BLE001 - whatever stops the mend, the save fails as it did
            logger.warning("the search index could not be checked after a failed save", exc_info=without_messages())
            checked = False
        if not checked:
            raise
        logger.warning("a save failed (%s); the search index was checked and the save is made once more", exc)
    return save()


def set_change_log_aside(db_path: str | Path, persona_dir: str | Path, stamp: str) -> None:
    """Keep the change log of ``db_path`` aside in the stamp folder, so that the next open makes a new one. For a restore that
    replayed nothing (the old log's highest number would be ahead of the restored counter) and for a damaged log at an open.
    ``OSError`` when any of it remains."""
    log = _change_log_path(Path(db_path))
    move_database_aside(log, persona_dir, replacement_follows=False, stamp=stamp)
    for suffix in ("", *dev_constants.DATABASE_SIDECAR_SUFFIXES):
        if stat_path(log.with_name(log.name + suffix)) is not None:
            raise OSError(errno.EIO, "the change log could not be set aside", str(log))


def remove_database_files(path: Path) -> None:
    """Delete ``path`` and its sidecars, each failure logged, none raised (cleanup of a copy that is not wanted)."""
    for suffix in ("", *dev_constants.DATABASE_SIDECAR_SUFFIXES):
        leftover = path.with_name(path.name + suffix)
        try:
            delete_file(leftover)
        except OSError:
            logger.warning("could not remove the database copy file %s", leftover, exc_info=without_messages())


def open_copy_source(db_path: str | Path, uri_options: str = "") -> sqlite3.Connection:
    """A connection to copy ``db_path`` from: read-only and in autocommit, so it writes nothing, never creates a missing file, and
    its ``PRAGMA data_version`` is read with no transaction open. No pragma is set (the store's journal mode stays as it is).
    ``uri_options``: more URI parameters (``&name=value``), for a dry run's check, which must leave the side files alone."""
    return sqlite3.connect(
        _file_uri(db_path, "ro") + uri_options,
        uri=True,
        isolation_level=None,
        timeout=default_profile().busy_timeout_s,
        factory=PrivateTextConnection,
    )


def _open_own_copy(path: str | Path) -> sqlite3.Connection:
    """A connection to the hourly job's temporary copy, which nothing else opens: writable, so that the full check runs on the
    file itself and takes no second copy (memory or room of the database's size, #838 B100), with no side file that takes room
    (#838 B101). In exclusive mode there is no ``-shm`` and the ``-wal`` stays empty; a rollback copy keeps its journal in
    memory. A file too damaged for that is left to the check."""
    conn = sqlite3.connect(_file_uri(path, "rw"), uri=True, isolation_level=None, factory=PrivateTextConnection)
    with close_on_error(conn), suppress(*integrity_retry.DATABASE_FAULTS):
        conn.execute("PRAGMA locking_mode = EXCLUSIVE")
        if conn.execute("PRAGMA journal_mode").fetchone()[0] != "wal":
            conn.execute("PRAGMA journal_mode = MEMORY")
    return conn


def check_database_file(
    path: str | Path,
    *,
    caller: str,
    read_only: bool = False,
    uri_options: str = "",
    mends: Path | None = None,
    full: bool = True,
    own_copy: bool = False,
) -> None:
    """Run the integrity check on a database file, on a connection of its own that is closed: a file nothing else has open (a
    finished copy), or with ``read_only`` a live one that the check itself must not write (``uri_options``: see
    `open_copy_source`). ``mends``: see `_check_and_mend`; ``full``: see `check_integrity`. A file that passes is also asked
    whether its search index takes a write (`check_search_index_takes_a_write`). ``own_copy``: see `_open_own_copy`."""

    def connect() -> sqlite3.Connection:
        if own_copy:
            return _open_own_copy(path)
        if read_only:
            return open_copy_source(path, uri_options)
        return sqlite3.connect(str(path), factory=PrivateTextConnection)

    _check_and_mend(connect, path, caller, timeout=default_profile().busy_timeout_s, mends=mends, full=full).close()
    check_search_index_takes_a_write(path, connect)


def hand_over_a_refused_copy(db_path: Path, found: BaseException) -> None:
    """#838 B100: the check of a new hourly copy of ``db_path`` ran and named something besides indexes, so the live file goes
    to the repair's check (`hand_over_a_search_index`). A live file that passes, or cannot be checked, is left as it is."""
    from brain.health.anomaly import BrainIntegrityError

    if not (isinstance(found, BrainIntegrityError) and integrity_retry.is_damage(found)) or _names_only_indexes(found):
        return
    try:
        hand_over_a_search_index(db_path, "hourly copy")
    except (BrainIntegrityError, OSError, *integrity_retry.DATABASE_FAULTS) as exc:
        logger.warning("%s was checked after its copy was refused (%s)", db_path, exc)


class CopyStoppedError(Exception):
    """`copy_database` was asked to stop: no failure, and nothing of the copy is left."""


def copy_database(source: sqlite3.Connection, dest: str | Path, should_stop: Callable[[], bool] | None = None) -> None:
    """Copy the database ``source`` has open into a NEW file ``dest`` with ``sqlite3.Connection.backup`` (every page, one step;
    with ``should_stop``, in steps that raise `CopyStoppedError` when it answers yes, `_backup_in_steps`).

    The standard-library copy sees the WAL's committed pages, which a byte copy of the main file does not. It is the copy and
    nothing else (spec 8.3, 8.10): no integrity check, no publishing over an older copy; the caller makes the check when its own
    window allows and replaces the old copy only after it. ``dest`` must not exist (``FileExistsError``). If the backup fails, ``dest``
    and its sidecars are removed and the same exception propagates (a failure of that cleanup is logged and never replaces it);
    ``source`` is left open and unchanged. The edges its callers must know are in the module docstring.
    The destination is opened with a plain ``sqlite3.connect`` and not through ``open_store_connection``: a copy is a file nothing else
    opens, and it must not get the store's WAL pragma or integrity check.
    """
    dest = Path(dest)
    if stat_path(dest) is not None:
        raise FileExistsError(errno.EEXIST, "database copy destination exists", str(dest))
    target = sqlite3.connect(str(dest), factory=PrivateTextConnection)
    try:
        if should_stop is None:
            source.backup(target)
            target.close()
        else:
            _backup_in_steps(source, target, dest, should_stop)
    except BaseException:
        try:
            target.close()
        except sqlite3.Error:
            logger.debug("closing the copy of %s after a failed backup also failed", dest, exc_info=True)
        remove_database_files(dest)
        raise


def _backup_in_steps(
    source: sqlite3.Connection, target: sqlite3.Connection, dest: Path, should_stop: Callable[[], bool]
) -> None:
    """The copy a reply must not wait for (#838 B91): each step's pages are flushed before the next, so no large amount is left
    to be written out at the end, and between two steps ``should_stop`` is asked. ``target`` is closed here."""
    with flushing_handle(dest) as flush:

        def after_step(status: int, remaining: int, _total: int) -> None:
            flush()
            if status == sqlite3.SQLITE_OK and remaining and should_stop():  # a failed step stays the failure it is
                raise CopyStoppedError

        with _read_snapshot(source):
            try:
                source.backup(target, pages=dev_constants.DB_COPY_STEP_PAGES, progress=after_step)
            finally:
                target.close()  # before the flushing handle: closing that one drops this process's locks on the file


def move_database_aside(
    db_path: str | Path,
    persona_dir: str | Path,
    *,
    replacement_follows: bool,
    stamp: str | None = None,
    sidecars: tuple[str, ...] | None = None,
    on_kept: Callable[[Path], None] | None = None,
) -> Path | None:
    """Keep a damaged database SET (the file and its ``-journal``, ``-wal`` and ``-shm``) under ``persona_dir/damaged_files/<stamp>/``,
    each file under its own relative path, and return where the main file is kept; None when the set was not completely kept aside,
    whatever the reason (the reason is in the app's log and, for a failure, in the alarm log). A failure part way can leave some
    files already in the stamp folder (the edge in the module docstring); the live main file is never moved by a failing call.

    Order (build answer B3 Q3): ``keep_aside_decision`` first; a persona folder that does not hold the file keeps nothing aside
    (one throttled WARNING, None). With the main file gone its sidecars are still moved (build answer B14), and the result is None,
    which is then no failure: there was no main file to keep. ``replacement_follows=True`` (the caller will
    rename a replacement over the live path: restore, salvage, put-back) HARD-LINKS the main file aside first, so the live path is
    never absent, then moves the sidecars; ``False`` (the caller lets SQLite make a fresh file at the absent path) moves the sidecars
    first and the main file last, so a stale hot journal never meets the fresh database. ``stamp`` is a ``_filename_safe_timestamp``
    stamp: a caller that keeps a pair (``memories.db`` and ``hebbian.db``, spec 8.7) passes one for both calls so they share one
    folder; none makes a new one. ``sidecars`` moves only those files and leaves the main file where it is (the ``-wal`` and
    ``-shm`` beside an empty or missing database, ``look_before_connect``); the result is then None. ``on_kept`` is called with
    where the main file was linked, before the sidecars are moved, which can still fail (#838 B83).

    One row on success (kind ``sqlite_integrity_fail``, action ``kept_aside``): ``file`` is the live main file's path relative to the
    persona folder (``known_names.db``, ``kindled_link/kindled_link.db``), never a sidecar's name (B5 Q4). An ``OSError`` writes one
    throttled ``io_fault`` row naming the same path and returns None, leaving the live main file where it was. Never raises for I/O.
    The accepted edges are in the module docstring.
    """
    db_path, persona_dir = Path(db_path), Path(persona_dir)
    if keep_aside_decision(db_path, persona_dir) is not KeepAside.PERSONA:
        warn_throttled(
            logger,
            f"database-aside:{db_path}",
            "database %s is not inside the persona folder %s; left where it is",
            db_path,
            persona_dir,
            exc_info=False,
        )
        return None
    from brain.health.anomaly import BrainAnomaly
    from brain.health.report import report_anomaly, report_io_fault

    relative = relative_to_persona(persona_dir, db_path).as_posix()
    stamp = stamp or _filename_safe_timestamp(datetime.now(UTC))
    moved = 0
    kept: Path | None = None
    last: Path | None = None
    try:
        present = sidecars is None and stat_path(db_path) is not None
        if present and replacement_follows:
            kept = link_aside(db_path, persona_dir, stamp)
            if on_kept is not None:
                on_kept(kept)
        for suffix in sidecars or dev_constants.DATABASE_SIDECAR_SUFFIXES:
            sidecar = db_path.with_name(db_path.name + suffix)
            if stat_path(sidecar) is None:
                continue
            try:
                last = move_aside(sidecar, persona_dir, stamp)
                moved += 1
            except FileNotFoundError:
                continue  # SQLite removed it between the check and the move
        if present and not replacement_follows:
            kept = move_aside(db_path, persona_dir, stamp)
        moved += present
        if moved == 0:
            return None  # nothing to keep
    except FileNotFoundError:
        logger.warning("database %s went away while it was being kept aside; nothing more to move", db_path)
        return None  # the main file went away under us (another process moved it)
    except OSError as exc:
        logger.warning("could not keep database %s aside (%s); left where it is", db_path, exc)
        report_io_fault(persona_dir, db_path, exc, file=relative)
        return None
    at = kept or last
    logger.warning("database %s kept aside at %s (%d file(s))", db_path, at, moved)
    report_anomaly(
        persona_dir,
        BrainAnomaly(
            timestamp=datetime.now(UTC),
            file=relative,
            kind="sqlite_integrity_fail",
            action="kept_aside",
            quarantine_path=at.relative_to(persona_dir).as_posix(),
            likely_cause="unknown",
            detail=(
                "1 file of this database was kept aside" if moved == 1 else f"files of this database were kept aside ({moved} files)"
            ),
        ),
    )
    return kept


# --- The salvage of a damaged database with no verified copy (#838 spec 8.11, 8.12) ------------------------------------
#
# Everything here works on copies in a folder of the caller's and writes only new files there. No name of a file there ends in
# ``.db``, so the walk of the databases finds none.
#
# Accepted edges (P4):
# - SQLite's program ends a text at its first NUL byte (seen with 3.46.1); Python's reading keeps it whole;
# - a lost page of ``sqlite_master`` can leave a table's rows in ``lost_and_found`` only; they stay in the new database (where
#   the change recording takes it for a table like any other) and are counted for the user with the rest;
# - SQLite's program reads freed pages too, so rows that were deleted can come back, into their table or ``lost_and_found``:
#   the line the user is asked with says so;
# - of the rows the program could not place, those a key index of their table lists go back (`_place_listed`, #838 B87), and
#   the user is asked about the others that look like memories or links (B87Q; not when preparing that question meets an error
#   of the content, which gets a report row). The rest stay in ``lost_and_found``: rows of
#   tables with no key index, rows no index confirms in the other databases and in tables that hold no memory or link, of two
#   differing rows for one memory or link those that the list of free pages does not decide between (`choose_unconfirmed`),
#   and every case where Python's reading is the one used, which finds no such rows (issue 973).
#
# Accepted edges of a damaged list of tables (#838 B71, P4; the owner: "I'd leave as built"; issue #973). The list is not
# mended (the memories' search index aside, which is made anew): entries can be left out or lost, mostly said. Without a
# sentence a table can get the rows of another (the ignore list those of the known names, the sources of crystallizations
# those of crystallizations), two tables can get each other's rows, a column's default can change (``private`` read as
# ``privatd``), and after a damaged CHECK names can be reported as added that are not. A trigger listed under a capital
# letter stays in a copied file: none is made twice and nothing is doubled.

_SALVAGE_COPY = "damaged"
_SALVAGE_RECOVERED = "recovered"
_SALVAGE_OUT = "salvaged"
_LOST_AND_FOUND = "lost_and_found"  # the table ``.recover`` makes for rows it cannot place
_SALVAGE_ERRORS = "errors.txt"  # what SQLite's program says while it loads
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)  # no console window flashes on Windows
# The codes Windows ends a program with that could not be started (a library or an entry point is missing, a bad image):
# such a program counts as not there (#838 B58).
_WINDOWS_NOT_STARTED = frozenset({0xC0000135, 0xC0000139, 0xC0000142, 0xC000007B})
# What a reading of the file raises for what it holds (#838 S234): SQLite's errors, and those of decoding or converting what was
# read from it. `_about_the_data` tells the faults from outside, and the app's own, among SQLite's.
_CONTENT_FAULTS: tuple[type[Exception], ...] = (*integrity_retry.DATABASE_FAULTS, OverflowError)
# SQLite's codes that say nothing about what the salvaged file holds: a held or locked file, one that cannot be opened or
# written, a full disk or a disk fault, too little memory, a call that was broken off, and the app's own misuse.
_NOT_THE_CONTENT = _NOT_THE_FILES_FAULT | {sqlite3.SQLITE_MISUSE, sqlite3.SQLITE_RANGE, sqlite3.SQLITE_INTERNAL}
_ENTRY_TYPES = frozenset({"table", "index", "trigger", "view"})  # what an entry of ``sqlite_master`` can be


def _list_holds_together(conn: sqlite3.Connection) -> bool:
    """False when a later step could not read the list of tables, or would read it wrongly: an entry of no known type, a name
    or statement that is no text, or a table listed under another name than its statement's."""
    entries = conn.execute("SELECT type, name, sql FROM sqlite_master").fetchall()
    if not all(
        kind in _ENTRY_TYPES and isinstance(name, str) and isinstance(sql, str | None) for kind, name, sql in entries
    ):
        return False
    listed = {row[1] for row in conn.execute("PRAGMA table_list").fetchall() if row[0] == "main"} - {"sqlite_schema"}
    return listed == {name for kind, name, _ in entries if kind in ("table", "view")}


# --- The comparison of a salvaged database's tables and columns with the app's (#838 S235) -----------------------------------
#
# All of it is here, to be changed in one place: `_is_salvage` asks `_as_the_app_makes_it` with what `_expected_layout` gave, and
# the add-back asks `table_as_made`. The columns a store adds to an older file it lists itself.

# Tables no comparison looks at: SQLite's own, what a salvage could not place, and the memories' search indexes, which are
# built anew from the memories.
_NOT_COMPARED = re.compile(r"(sqlite_|memories_fts|memories_vocab).*|lost_and_found(_\d+)?")

# Each table of a database: its columns, and what each is declared as.
_Layout = dict[str, dict[str, str]]


def _columns(conn: sqlite3.Connection, table: str) -> dict[str, str]:
    return {row[1]: row[2] for row in conn.execute(f"PRAGMA table_info({_quoted(table)})").fetchall()}


def _layout(conn: sqlite3.Connection) -> _Layout:
    """The tables of a database and their columns, without `_NOT_COMPARED`, by the names SQLite read from the statements."""
    listed = [row[1] for row in conn.execute("PRAGMA table_list").fetchall() if row[0] == "main"]
    return {name: _columns(conn, name) for name in listed if not _NOT_COMPARED.fullmatch(name)}


def _app_layouts(name: str) -> tuple[_Layout, _Layout] | None:
    """The tables of the database ``name`` as this version's own code makes them: (those the database is for, without the
    columns its store adds to an older file; all that the app knows in the file). None for a file that is none of the app's."""
    from brain.attunement import store as patterns
    from brain.kindled_link.store import ADDED_PEER_COLUMNS, KindledLinkStore
    from brain.memory import known_names
    from brain.memory.hebbian import HebbianMatrix
    from brain.memory.store import ADDED_COLUMNS, FORMER_COLUMNS, MemoryStore
    from brain.soul.store import SoulStore
    from brain.works import store as works
    from brain.works.location import WORKS_DB_FILENAME

    memories, hebbian = PAIR_DATABASES
    memory = ":memory:"
    tables: tuple[str, ...] | None = None  # None: every table made
    added: dict[str, Iterable[str]] = {}
    former: dict[str, dict[str, str]] = {}
    if name == memories:
        setups = (MemoryStore.layout_setup(memory), _create_counter)
        tables, added, former = ("memories",), {"memories": ADDED_COLUMNS}, FORMER_COLUMNS
    elif name == hebbian:
        setups, tables = (HebbianMatrix.layout_setup(memory), _create_counter), ("hebbian_edges",)
    elif name == "crystallizations.db":
        setups, tables = (SoulStore.layout_setup(memory),), ("crystallizations",)
    elif name == WORKS_DB_FILENAME:
        setups = (lambda conn: conn.executescript(works._SCHEMA_SQL),)
        tables, added = ("works", "works_fts"), {"works": works.ADDED_COLUMNS}
    elif name == dev_constants.KNOWN_NAMES_DB_FILENAME:
        setups, tables = (known_names._ensure_tables,), ("known_names",)
    elif name == "kindled_link.db":
        setups, added = (KindledLinkStore.layout_setup(memory),), {"peers": ADDED_PEER_COLUMNS}
    elif name == "patterns.db":
        setups, tables = (patterns._setup_patterns_db,), ("patterns",)
    else:
        return None
    with closing(sqlite3.connect(memory, factory=PrivateTextConnection)) as conn:
        for setup in setups:
            setup(conn)
        known = _layout(conn)
    wanted = {
        table: {column: declared for column, declared in known[table].items() if column not in added.get(table, ())}
        for table in tables or known
    }
    for table, columns in former.items():
        known[table] |= columns
    return wanted, known


def _expected_layout(source: Path) -> tuple[_Layout, _Layout] | None:
    """What a salvage of ``source`` is compared with (#838 S235): the tables and columns it has to hold, those of the hourly
    copy when that reads, passes its check and is itself as the app makes it, and all the app knows in it. None for a file that
    is none of the app's.

    Accepted edges (#838 S235, P17; put to the owner): a database that differs counts as giving nothing, although its rows may
    be whole. With a copy, what was written since it is then lost, and the question says so; without one nothing of the file is
    brought back, and the notice says that it cannot be read or fixed."""
    from brain.health.anomaly import BrainIntegrityError

    layouts = _app_layouts(source.stem if source.suffix == ".bak1" else source.name)  # a copy is that database
    if layouts is None:
        return None
    wanted, known = layouts
    copy = database_copy_path(source)
    if stat_path(copy) is not None:
        try:
            check_database_file(copy, caller="salvage", read_only=True, uri_options="&immutable=1")
            with closing(open_copy_source(copy, "&immutable=1")) as conn:
                held = _layout(conn)
            if _as_the_app_makes_it(held, wanted, known):  # a copy whose own list is damaged asks nothing of the file
                wanted = held
        except (BrainIntegrityError, *_CONTENT_FAULTS) as exc:
            if not _about_the_data(exc):
                raise
    return wanted, known


def _known_columns(columns: dict[str, str], known: dict[str, str] | None) -> bool:
    """True when the app knows the table and each of ``columns``, and none is declared as more than one word: damage that takes
    a comma leaves the next column's name inside the type before it."""
    return known is not None and columns.keys() <= known.keys() and all(len(said.split()) < 2 for said in columns.values())


def _as_the_app_makes_it(held: _Layout, wanted: _Layout, known: _Layout) -> bool:
    return all(table in held and columns.keys() <= held[table].keys() for table, columns in wanted.items()) and all(
        _known_columns(columns, known.get(table)) for table, columns in held.items()
    )


def table_as_made(conn: sqlite3.Connection, database: str, table: str) -> bool:
    """True when ``table`` of ``conn`` has the columns that the app's ``database`` is made with, those its store adds to an
    older file aside, and none that the app does not know (#838 S235: the add-back's rule, which looks at no copy)."""
    wanted, known = _app_layouts(database)
    columns = _columns(conn, table)
    return wanted[table].keys() <= columns.keys() and _known_columns(columns, known[table])



class Unconfirmed(NamedTuple):
    """A row of the program's ``lost_and_found`` that looks like a memory or a link and that no index has put back (#838 B87Q):
    the program's table and the row's own number there, its table, its values by column with ``rowid``, and whether it stands
    on a page that the list of free pages names."""

    lost: str
    number: int
    table: str
    row: dict
    freed: bool


# The tables whose unconfirmed rows are offered, and the database each is the app's in.
_OFFERED = {"memories": PAIR_DATABASES[0], "hebbian_edges": PAIR_DATABASES[1]}


def salvage_database(
    source: Path,
    workdir: Path,
    *,
    needs: str | None = None,
    in_part: list[str] | None = None,
    stopped: list[str] | None = None,
    tally: RowTally | None = None,
    beside: Path | None = None,
    offer: list[Unconfirmed] | None = None,
) -> Path | None:
    """A new database in ``workdir`` with what can be read of ``source``, which passes the integrity check; None when nothing
    can be read of it (no table at all, or every reading fails). ``needs`` names a table without which it is not the database
    at all, and which a damaged file has to give a row of (``memories`` of ``memories.db``, or a yes would start the kindled
    empty; a file that passes its check and holds none had none, build answer B53). ``in_part`` gets the source's name when a
    damaged file that was read could not be read to the end, or has lost a table or the text of a work without a failed read
    (`_lacks`). ``stopped`` gets why SQLite's program did not finish, when it was there and did not (spec 8.11): the file may
    then hold more than was read.

    A source that passes its check is copied as it is, the memories' search index made anew (`_copy_if_sound`). Otherwise
    SQLite's own program reads it (``.recover``), and Python's reading does when the program is not there, fails, or gives no
    table or a file that fails the check. Each reading gets a fresh copy. A held file, a full disk or a disk error raises: it
    says nothing about the data.

    A damaged value of a row is replaced from the hourly copy beside ``source``, or filled in, or the row is left out
    (`mend_row`); ``tally`` gets the rows of the reading that is returned, and ``offer`` its unconfirmed rows (#838 B87Q),
    with which the table ``needs`` names may be empty.

    A reading of one of the app's databases counts only when its tables and columns are the app's (`_expected_layout`), before
    any store opens it: a store adds what it misses and would start it empty. Its stored triggers are left out
    (`_drop_triggers`). An error of the content ends a reading, and the next one is tried; any other error raises.

    Accepted edges (P4; build answer B58): a program that is there and does not finish (its time limit, a kill) with Python's
    reading giving nothing counts as nothing readable, and it is not run a second time; a loss that no read of the damaged
    file's tables runs into is not told, those that `_lacks` looks for aside."""
    out = workdir / _SALVAGE_OUT
    tally = RowTally.new() if tally is None else tally
    hourly = CopyRows(database_copy_path(source))
    expected = _expected_layout(source)  # outside every reading: a fault of the app's own code here is no damage
    try:
        for reading in (
            _copy_if_sound,
            partial(_recover_with_program, stopped=stopped, hourly=hourly, tally=tally, expected=expected, offer=offer),
            partial(_read_with_python, hourly=hourly, tally=tally),
        ):
            copy = _fresh_copy(source, workdir, beside)
            remove_database_files(out)
            tally.clear()
            if offer is not None:
                offer.clear()
            sound = reading is _copy_if_sound
            if reading(copy, out) and _is_salvage(out, needs, expected, sound=sound or bool(offer)):
                _drop_triggers(out)
                if in_part is not None and not sound:
                    if not _reads_to_the_end(_fresh_copy(source, workdir, beside)) or _lacks(out, expected):
                        in_part.append(source.name)
                return out
            if shutil.disk_usage(workdir).free < stat_path(source).size:  # the program and SQLite do not say "disk full" apart
                raise OSError(errno.ENOSPC, "not enough free space for the salvage", str(workdir))
        return None
    finally:  # the next database's reading needs the room
        hourly.close()
        for name in (_SALVAGE_COPY, _SALVAGE_RECOVERED, _SALVAGE_ERRORS):
            remove_database_files(workdir / name)


def database_holds_no_table(source: Path, workdir: Path, beside: Path | None = None) -> bool:
    """True when ``source`` opens cleanly and holds no table, which is what a refused open leaves behind (build answer B53).
    A held file, a full disk or a disk error raises."""
    from brain.health.anomaly import BrainIntegrityError

    copy = _fresh_copy(source, workdir, beside)
    try:
        check_database_file(copy, caller="salvage")
        with closing(sqlite3.connect(copy, factory=PrivateTextConnection)) as conn:
            return conn.execute("SELECT 1 FROM sqlite_master WHERE type = 'table'").fetchone() is None
    except (BrainIntegrityError, *_CONTENT_FAULTS) as exc:
        if not _about_the_data(exc):
            raise
        return False
    finally:
        remove_database_files(copy)


# The tables a store makes when it first writes one, and not at every open.
_MADE_ON_FIRST_USE = frozenset({"crystallization_sources", "voice_evolution"})


def _lacks(out: Path, expected: tuple[_Layout, _Layout] | None) -> bool:
    """True when the new database ``out`` shows a loss that no read of the damaged file runs into (#838 S274): a table that the
    app makes in that file at every open is not there, or a work has no text in the search index.

    Accepted edge (P4): a file of an older version that never had the table, or a work that never had a text there, says so
    too; the sentence only says "may"."""
    if expected is None:
        return False
    known = expected[1]
    with closing(sqlite3.connect(out, factory=PrivateTextConnection)) as conn:
        if known.keys() - _MADE_ON_FIRST_USE - _layout(conn).keys():
            return True
        if "works_fts" not in known:
            return False
        untold = "SELECT id FROM works EXCEPT SELECT id FROM works_fts WHERE content != ''"
        return conn.execute(f"SELECT 1 FROM ({untold})").fetchone() is not None  # noqa: S608


def _size_by_the_file(copy: Path) -> None:
    """Set the header's count of pages (bytes 28 to 31) of a working copy to 0 before Python reads rows from it, so that SQLite
    goes by the file's size: one changed bit there hides every row behind the count (#838 B76). Only ever a working copy; the
    reading by the copy and SQLite's program keep the header."""
    write_bytes_at(copy, 28, bytes(4))


def _reads_to_the_end(copy: Path) -> bool:
    """True when every row of every table of ``copy`` can be read; the search indexes, which are built anew, are left out."""
    _size_by_the_file(copy)
    faults: list[Exception] = []

    def index_fault(exc: Exception) -> None:  # an index that does not list is by itself no row lost
        if not _about_the_data(exc):
            raise exc

    def fault(exc: Exception) -> None:
        index_fault(exc)
        faults.append(exc)

    try:
        with closing(sqlite3.connect(copy, factory=PrivateTextConnection)) as conn:
            conn.text_factory = decoded_text
            schema = conn.execute("SELECT name, sql FROM sqlite_master WHERE type = 'table'").fetchall()
            if not all(isinstance(value, str) for entry in schema for value in entry):
                return False  # an entry that damage made no text: its table's rows are not reached
            virtual = {name: sql for name, sql in schema if sql.upper().startswith("CREATE VIRTUAL")}
            for name, sql in schema:
                if name not in virtual and (not _shadows(name, virtual) or name.endswith("_content")):
                    if "WITHOUT ROWID" in sql.upper():
                        rows = conn.execute(f"SELECT * FROM {_quoted(name)}")  # noqa: S608
                    else:  # the reader that the salvage reads by: it also finds the row that is listed and not there
                        rows = readable_rows(conn, name, fault, on_listing_fault=index_fault)
                    for _row in rows:
                        if faults:
                            break
                    if faults:
                        return False
    except _CONTENT_FAULTS as exc:
        if not _about_the_data(exc):
            raise
        return False
    return True


def _fresh_copy(source: Path, workdir: Path, beside: Path | None = None) -> Path:
    """``source`` with its side files, copied into ``workdir``. ``beside`` is a kept copy of it: a side file that is not
    beside ``source``, or holds nothing there, is taken from beside that."""
    copy = workdir / _SALVAGE_COPY
    remove_database_files(copy)
    for suffix in ("", *dev_constants.DATABASE_SIDECAR_SUFFIXES):
        part = source.with_name(source.name + suffix)
        if beside is not None and suffix and ((there := stat_path(part)) is None or not there.size):
            part = beside.with_name(beside.name + suffix)
        if stat_path(part) is not None:
            copy_synced(part, target := copy.with_name(copy.name + suffix))
            make_writable(target)  # it keeps the mode of a file that may not be written; Windows then refuses its delete
    return copy


def _about_the_data(exc: BaseException) -> bool:
    """True when ``exc``, met on a copy that is read for a salvage, says something of what the file holds, and not of a fault
    from outside or of the app's own (#838 S234)."""
    from brain.health.anomaly import BrainIntegrityError

    if isinstance(exc, BrainIntegrityError):
        if not isinstance(exc.__cause__, integrity_retry.DATABASE_FAULTS):
            return integrity_retry.is_damage(exc)  # what the check reported in its result rows
        exc = exc.__cause__
    if isinstance(exc, sqlite3.ProgrammingError | sqlite3.InterfaceError):
        return False
    code = getattr(exc, "sqlite_errorcode", None)
    return not (isinstance(code, int) and code & 0xFF in _NOT_THE_CONTENT)


def _is_salvage(
    out: Path,
    needs: str | None,
    expected: tuple[_Layout, _Layout] | None,
    *,
    sound: bool,
    uri_options: str = "",
    full: bool = True,
) -> bool:
    """True when ``out`` passes the integrity check, its list of tables holds together and is what ``expected`` asks
    (`_expected_layout`), and it holds a table, the one ``needs`` names among them, with a row in it unless ``out`` is the copy
    of a ``sound`` file (or has unconfirmed rows to offer, #838 B87Q)."""
    from brain.health.anomaly import BrainIntegrityError

    try:
        check_database_file(out, caller="salvage", read_only=bool(uri_options), uri_options=uri_options, full=full)
        connect = partial(open_copy_source, out, uri_options) if uri_options else partial(
            sqlite3.connect, out, factory=PrivateTextConnection
        )
        with closing(connect()) as conn:
            if not _list_holds_together(conn):
                return False
            if expected is not None and not _as_the_app_makes_it(_layout(conn), *expected):
                return False
            names = [row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")]
            if needs is None:
                return any(name != _LOST_AND_FOUND and not name.startswith("sqlite_") for name in names)
            if needs not in names:
                return False
            return sound or conn.execute(f"SELECT 1 FROM {_quoted(needs)}").fetchone() is not None  # noqa: S608
    except (BrainIntegrityError, *_CONTENT_FAULTS) as exc:
        if not _about_the_data(exc):
            raise
        return False


def copy_holds_its_table(path: Path, name: str, uri_options: str = "", *, full: bool = True) -> bool:
    """Whether ``path``, a copy of the database ``name``, passes its check and holds its table (``memories.db`` and
    ``hebbian.db`` their own, another one some table), by the salvage's own test: a file of zero bytes passes SQLite's check
    and is no copy (#838 B93). The salvage's reading of ``hebbian.db`` asks for no table of its own: it takes what can be
    read. ``uri_options`` (as `open_copy_source`'s): when given, ``path`` is opened read-only. ``full``: see
    `check_integrity`; False only for the look at a copy that was already accepted."""
    needs = dict(zip(PAIR_DATABASES, ("memories", _LINKS_TABLE), strict=True)).get(name)
    return _is_salvage(path, needs, None, sound=True, uri_options=uri_options, full=full)


def _drop_triggers(path: Path) -> None:
    """Leave the stored triggers out of a salvaged database: the only ones are the memories store's, which its next open makes
    again (``CREATE TRIGGER IF NOT EXISTS`` would leave a damaged one in place)."""
    with closing(sqlite3.connect(path, factory=PrivateTextConnection)) as conn, conn:
        for (name,) in conn.execute("SELECT name FROM sqlite_master WHERE type = 'trigger'").fetchall():
            conn.execute(f"DROP TRIGGER {_quoted(name)}")


def _copy_if_sound(copy: Path, out: Path) -> bool:
    """Copy a source that passes its check into ``out``; False, so that it is read, when it cannot be copied. The search index
    is made anew, of ``memories.db`` and of ``works.db``: damage to its statements or records passes the check, and every later
    memory or work would then fail to be written (#838 S272, B89)."""
    from brain.health.anomaly import BrainIntegrityError
    from brain.memory.store import MemoryStore
    from brain.works import store as works_store

    try:
        check_database_file(copy, caller="salvage")
        with copy.open("rb") as fh:
            header = fh.read(19)
        if header[18:] > b"\x02":  # the header's write version: SQLite reads such a file and writes nothing to it
            return False
        with closing(open_copy_source(copy)) as conn:
            copy_database(conn, out)
        with closing(sqlite3.connect(out, factory=PrivateTextConnection)) as conn, conn:
            if conn.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'memories'").fetchone():
                MemoryStore.fts_drop(conn)
                MemoryStore.fts_make_and_rebuild(conn)
            if conn.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND lower(name) = 'works_fts'").fetchone():
                works_store.remake_search_index(conn)
    except (BrainIntegrityError, *_CONTENT_FAULTS) as exc:
        if not _about_the_data(exc):
            raise
        return False
    return True


def _why_unfinished(codes: list[int], errors: Path) -> str | None:
    """Why the two runs of SQLite's program, which ended with ``codes``, did not finish; None for an ordinary error. Its own
    cap on what it may write ends it like one, so it is told by what SQLite wrote to ``errors``.

    SQLite says the same of a disk that was full for the moment, so the words hold for both.

    Accepted edges (#838 B58, P4): on Windows a program that another one ended looks like an ordinary error; ``errors`` gets a
    line for each further refused statement, which the room looked at before the salvage does not count."""
    with errors.open("rb") as said:  # one line per refused statement: read line by line, it can be long
        if any(b"database or disk is full" in line for line in said):
            return "it produced too much data"
    for code in codes:
        # SIGPIPE: the other side had ended, and its own code says why
        if code < 0 and -code != getattr(signal, "SIGPIPE", None):
            return "it was stopped"
        if code >= 0xC0000000 and code not in _WINDOWS_NOT_STARTED:
            return "it crashed"
    return None


def _recover_with_program(
    copy: Path,
    out: Path,
    *,
    hourly: CopyRows,
    tally: RowTally,
    stopped: list[str] | None = None,
    expected: tuple[_Layout, _Layout] | None = None,
    offer: list[Unconfirmed] | None = None,
) -> bool:
    """SQLite's program: ``.recover`` of ``copy`` into a new file by the same program, which is then read into ``out`` as
    Python reads (that builds the search indexes anew). The program leaves out, without a word, every row that its table
    refuses, so Python's reading of ``copy`` itself goes in first. The program gets bare file names and runs in their folder, so no path
    of the user's is an argument; it runs for a limited time and can write a limited number of pages. ``stopped``: see
    `salvage_database`."""
    program = bundled_sqlite3()
    if program is None:
        return False
    recovered = copy.with_name(_SALVAGE_RECOVERED)
    remove_database_files(recovered)
    cap = max(
        dev_constants.SALVAGE_PROGRAM_CAP_MULTIPLE * stat_path(copy).size, dev_constants.SALVAGE_PROGRAM_CAP_FLOOR_BYTES
    )
    common = [str(program), "-safe", "-init", os.devnull]  # -init: no ~/.sqliterc changes what it prints
    # "defensive off": without it some builds refuse to put the virtual tables back
    into = ["-cmd", ".dbconfig defensive off", "-cmd", f"PRAGMA max_page_count={cap // 4096};", recovered.name]
    run = partial(subprocess.Popen, cwd=copy.parent, creationflags=_NO_WINDOW)
    deadline = time.monotonic() + dev_constants.SALVAGE_PROGRAM_TIMEOUT_S
    errors = copy.with_name(_SALVAGE_ERRORS)
    try:
        with (
            errors.open("wb") as said,
            run(
                [*common, copy.name, ".recover"],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
            ) as read,
        ):
            try:
                with run([*common, *into], stdin=read.stdout, stdout=subprocess.DEVNULL, stderr=said) as load:
                    read.stdout.close()  # so that the reader ends when the loader does
                    try:
                        load.wait(deadline - time.monotonic())
                        read.wait(deadline - time.monotonic())
                    finally:
                        load.kill()  # nothing for a process that has ended
            finally:
                read.kill()
    except subprocess.TimeoutExpired:
        logger.warning("salvage: SQLite's program passed its time limit; using Python's reading")
        if stopped is not None:
            stopped.append(f"it took longer than {dev_constants.SALVAGE_PROGRAM_TIMEOUT_S / 60:.0f} minutes")
        return False
    except OSError as exc:
        logger.warning("salvage: SQLite's program could not be run (%s); using Python's reading", exc)
        return False
    if read.returncode or load.returncode:
        logger.warning(
            "salvage: SQLite's program failed (%s, %s; it may write %d bytes); using Python's reading",
            read.returncode,
            load.returncode,
            cap,
        )
        why = _why_unfinished([read.returncode, load.returncode], errors)
        if why is not None and stopped is not None:
            stopped.append(why)
        return False
    return _read_with_python(recovered, out, hourly=hourly, tally=tally, damaged=copy, expected=expected, offer=offer)


def _read_with_python(
    source: Path,
    out: Path,
    *,
    hourly: CopyRows,
    tally: RowTally,
    damaged: Path | None = None,
    expected: tuple[_Layout, _Layout] | None = None,
    offer: list[Unconfirmed] | None = None,
) -> bool:
    """Read ``source`` table by table into the new file ``out``, past what cannot be read (`readable_rows`). Text that is not
    UTF-8 gets replacement characters: as it was, every read of its row would raise. ``damaged`` is the file SQLite's program
    made ``source`` from: its rows go in first (`_read_into`). Both are working copies."""
    _size_by_the_file(damaged or source)  # with ``damaged``, ``source`` is the program's own new file
    try:
        with (
            closing(sqlite3.connect(source, factory=PrivateTextConnection)) as src,
            closing(sqlite3.connect(out, factory=PrivateTextConnection)) as dst,
        ):
            src.text_factory = decoded_text
            with (
                closing(sqlite3.connect(damaged, factory=PrivateTextConnection)) if damaged is not None else nullcontext()
            ) as first:
                if first is not None:
                    first.text_factory = decoded_text
                _read_into(src, dst, hourly=hourly, tally=tally, first=first, expected=expected, offer=offer)
            dst.commit()
    except _CONTENT_FAULTS as exc:
        if not _about_the_data(exc):
            raise
        logger.warning("salvage: %s cannot be read (%s)", source.name, exc)
        return False
    return True


def _raise_disk_faults(exc: Exception) -> None:
    if not _about_the_data(exc):
        raise exc


def _as_number(value: object) -> float:
    return value if isinstance(value, (int, float)) else float("-inf")


# --- A damaged value in a row (#838 spec 8.11 step 2) -----------------------------------------------------------------------

# The columns of the databases that hold JSON and what each holds, from the code that writes them (their names do not say it).
_JSON_COLUMNS: dict[tuple[str, str], type] = {
    ("memories", "emotions_json"): dict,
    ("memories", "tags_json"): list,
    ("memories", "metadata_json"): dict,
    **{
        ("calibration_log", column): list
        for column in (
            "candidate_ids",
            "reranker_scores",
            "local_judge_label",
            "haiku_label",
            "local_judge_raw_score",
            "candidate_docs",
        )
    },
    ("works", "charge_sources"): list,
    ("voice_evolution", "evidence_json"): list,
    ("outbound_drafts", "payload_json"): dict,
    **{
        ("relationship_state", column): list
        for column in ("affinity_tags_json", "boundaries_json", "repair_history_json", "evidence_json")
    },
    ("pending_rotation_notices", "envelope_json"): dict,
}
_MEMORY_STATES = ("active", "fading")
_KINDS = {"TEXT": str, "INTEGER": int, "INT": int, "REAL": (int, float), "BLOB": bytes}
# A memory's row that the store reads; one column at a time is put into it to find the one the store's reading fails on.
_GOOD_MEMORY = {
    "id": "x",
    "content": "x",
    "memory_type": "x",
    "domain": "x",
    "emotions_json": "{}",
    "tags_json": "[]",
    "importance": 0.0,
    "score": 0.0,
    "created_at": "2000-01-01T00:00:00+00:00",
    "last_accessed_at": None,
    "active": 1,
    "metadata_json": "{}",
}


class _NotUtf8(str):
    """Text of a file that is not UTF-8, with replacement characters in the place of what is not."""


def decoded_text(raw: bytes) -> str:
    """How the salvage and the add-back read the text of a damaged file and of its copy: what is no UTF-8 gets replacement
    characters, and `_damaged` knows the value by its type."""
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return _NotUtf8(raw.decode("utf-8", "replace"))


class RowTally(NamedTuple):
    """The rows of one reading that had a damaged value, as (table, key): the one place the counts that are said come from."""

    replaced: list
    left_out: list

    @classmethod
    def new(cls) -> RowTally:
        return cls([], [])

    def clear(self) -> None:
        self.replaced.clear()
        self.left_out.clear()


def mended_words(name: str, tally: RowTally) -> str | None:
    """What the salvage's question says of ``tally`` for the database ``name``; None when there is nothing to say."""
    said = []
    if tally.replaced:
        noun = "entry" if len(tally.replaced) == 1 else "entries"
        said.append(f"In {name}, a damaged value was replaced in {len(tally.replaced)} {noun}.")
    if tally.left_out:
        noun = "entry" if len(tally.left_out) == 1 else "entries"
        said.append(f"{len(tally.left_out)} {noun} could be read but not kept.")
    return " ".join(said) or None


class CopyRows:
    """The rows of the hourly copy ``path``, by their key, for the damaged values of another file. It is opened at the first
    row asked for, and left as it is; a copy that is not there, or cannot be read there, has no row."""

    def __init__(self, path: Path) -> None:
        self._path = path
        self._conn: sqlite3.Connection | None = None

    def row(self, table: str, key: dict) -> dict | None:
        where = " AND ".join(f"{_quoted(column)} = ?" for column in key)
        try:
            if self._conn is None:
                if stat_path(self._path) is None:
                    return None
                self._conn = open_copy_source(self._path, "&immutable=1")
                self._conn.text_factory = decoded_text
                self._conn.row_factory = sqlite3.Row
            query = f"SELECT * FROM {_quoted(table)} WHERE {where}"  # noqa: S608
            found = self._conn.execute(query, tuple(key.values())).fetchone()
        except _CONTENT_FAULTS as exc:
            if not _about_the_data(exc):
                raise
            return None
        return None if found is None else dict(found)

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None


def column_info(conn: sqlite3.Connection, table: str) -> dict[str, tuple[str, bool, int]]:
    """Each column of ``table``: its declared type, whether it refuses NULL, and its place in the key (0: none)."""
    rows = conn.execute(f"PRAGMA table_info({_quoted(table)})").fetchall()
    return {row[1]: (row[2].upper(), bool(row[3]), row[5]) for row in rows}


def _key_columns(info: dict[str, tuple[str, bool, int]]) -> list[str]:
    """The columns of the key of a table (`column_info`), in the key's order."""
    return sorted((column for column in info if info[column][2]), key=lambda column: info[column][2])


def _damaged(table: str, column: str, info: tuple[str, bool, int], value: object) -> bool:
    from brain.memory.store import _metadata_or_none, _row_to_memory

    kind, required, key = info
    # The one column of fixed words that goes by the list (#838 S273): a memory with another word there would leave recall and
    # never fade. The two places that fail on a word they do not know (a peer's consent, a relationship's stage) are #971.
    if (table, column) == ("memories", "state"):
        return value not in _MEMORY_STATES
    if value is None:
        return required or bool(key)
    # SQLite keeps a fraction in a column declared INTEGER, and the app puts them there: ``recall_count`` is declared so in a
    # memories.db first made before v0.0.42. Accepted edge (P4): a damaged fraction in any such column is not seen either.
    if kind in ("INTEGER", "INT") and isinstance(value, float) and math.isfinite(value):
        kind = "REAL"
    if kind in _KINDS and not isinstance(value, _KINDS[kind]):
        return True
    if isinstance(value, _NotUtf8) or (key and value == ""):
        return True
    shape = _JSON_COLUMNS.get((table, column))
    if shape is not None:
        if column == "metadata_json":
            return _metadata_or_none(value) is None
        try:
            if not isinstance(json.loads(value), shape):
                return True
        except (ValueError, RecursionError):
            return True
    if table != "memories":
        return False
    if column == "embedding" and isinstance(value, bytes):
        import numpy as np  # here: the tool server imports this module and must not load numpy at its start

        if len(value) % 4:
            return True
        # One NaN or infinity under the right model's name is never made anew, and it breaks every clustering pass.
        with np.errstate(over="ignore", invalid="ignore"):
            return not np.isfinite(np.linalg.norm(np.frombuffer(value, "<f4")))
    try:
        _row_to_memory({**_GOOD_MEMORY, column: value})
    except (ValueError, TypeError, OverflowError, RecursionError):
        return True
    return False


def mend_row(
    table: str,
    info: dict[str, tuple[str, bool, int]],
    row: dict,
    copy_row: Callable[[str, dict], dict | None],
    refused: set[str] | frozenset[str] = frozenset(),
) -> tuple[dict | None, list[str], object]:
    """``row`` of ``table`` with each damaged value replaced, for the salvage and the add-back alike (#838 8.11 step 2): the
    row (None when it has to be left out), the damaged columns, and its key (its row number where the table has none).

    A value comes from the row with the same key in the hourly copy (``copy_row``), never the one with the same row number.
    A memory's ``state`` alone asks no copy: it goes by the row's own snapshot (`state_without_word`).
    Without a value from the copy, text that is no UTF-8 stays, with its replacement characters, when it passes the other
    tests (#838 S233). Else a memory's column gets what the add-back's reader gives a memory that lacks it; a memory with no
    usable id, text or time, and a row of any other table, is left out. ``refused``: columns a CHECK of the new table refused.

    Accepted edge (P4): the name of a vector's model, taken from the copy alone, can be older than the vector.
    """
    damaged = [
        column
        for column, value in row.items()
        if column in refused or (column in info and _damaged(table, column, info[column], value))
    ]
    keys = _key_columns(info)
    if table == "works_fts":
        keys = ["id"]  # its content table has no key: a work's words are matched by the work
    key = tuple(row.get(column) for column in keys)
    key = row.get("rowid") if not keys else key[0] if len(key) == 1 else key
    if not damaged:
        return row, damaged, key
    if set(keys) & set(damaged):
        return None, damaged, key
    other = copy_row(table, {column: row[column] for column in keys}) if keys else None
    mended, lacking = dict(row), []
    state = table == "memories" and "state" in damaged
    for column in damaged:
        if state and column == "state":
            continue
        value = row[column]
        stays = column not in refused and isinstance(value, _NotUtf8) and not _damaged(table, column, info[column], str(value))
        # A text that can stay is not given up for a copy that holds nothing there (an older one, before a fade).
        if (
            other is not None
            and column in other
            and not (stays and other[column] is None)
            and not _damaged(table, column, info[column], other[column])
        ):
            mended[column] = other[column]
        elif not stays:
            lacking.append(column)
    if lacking:
        if table != "memories" or {"content", "created_at"} & set(lacking):
            return None, damaged, key
        filled = _filled({column: value for column, value in mended.items() if column not in lacking})
        if filled is None:
            return None, damaged, key
        mended.update({column: filled.get(column) for column in lacking})
        # A vector without the name of its model is never read and never made again: both go, and it is made anew.
        if "embedding_model_id" in lacking and "embedding" in mended:
            mended["embedding"] = None
    # A vector goes with the name of its own model: the copy's two, or neither.
    if "embedding" in damaged and "embedding_model_id" in mended.keys() & info.keys():
        name = None if other is None or mended["embedding"] is None else other.get("embedding_model_id")
        if name is None or _damaged(table, "embedding_model_id", info["embedding_model_id"], name):
            mended["embedding"] = name = None
        mended["embedding_model_id"] = name
    if state:  # last: a ``content_snapshot`` that was itself mended counts
        mended["state"] = state_without_word(mended.get("content_snapshot"))
    return mended, damaged, key


def state_without_word(snapshot: object) -> str:
    """The ``state`` of a memory whose own is neither word: 'fading' when there is a ``content_snapshot``, else 'active'
    (#838 S273: a faded memory keeps its full text there, and made active it would fade again and lose it)."""
    return "active" if snapshot is None else "fading"


def _filled(row: dict) -> dict | None:
    """The columns of the memory that the add-back's reader makes of ``row``, which lacks some; None when it makes none of
    it (damage can rename a column in the schema, and the reader goes by the names)."""
    from brain.memory.store import _memory_columns
    from brain.recovery.source_reader import _memory_of

    # the reader takes no memory with an empty text, which a row may have
    memory = _memory_of({**row, "content": row.get("content") or "-"})
    if memory is None:
        return None
    try:
        columns = _memory_columns(memory)
    except (TypeError, ValueError, OverflowError):  # a feeling that is no number: not what is being filled in
        columns = _memory_columns(_memory_of({**row, "content": "-", "emotions_json": None}))
    return columns | {"protected": 0}


def _shadows(name: str, virtual: dict[str, str]) -> bool:
    """True for a table that holds a virtual table's own data. SQLite takes names in either case, and so does this: a listed
    name that damage gave a capital is still the virtual table's."""
    return any(name.lower().startswith(f"{table.lower()}_") for table in virtual)


def _read_into(
    src: sqlite3.Connection,
    dst: sqlite3.Connection,
    *,
    hourly: CopyRows,
    tally: RowTally,
    first: sqlite3.Connection | None = None,
    expected: tuple[_Layout, _Layout] | None = None,
    offer: list[Unconfirmed] | None = None,
) -> None:
    """Make ``dst`` from ``src``. ``first`` is the damaged file that ``src``, the output of SQLite's program, was made from
    (#838 8.11 step 2): each table's rows are taken from it first, and then those of ``src`` under a row number it gave no row
    under. When it cannot be read, ``src``'s rows stand. Last come the rows the program could not place that ``first``'s key
    indexes list (`_place_listed`, for which ``expected`` is the app's layout of the file).

    Accepted edge (P4): two faults in one table, the app's reader reading one row under a number and not reaching the row the
    program has under it, lose the second without a count."""
    from brain.memory.store import MemoryStore
    from brain.works import store as works_store

    dst.execute(f"PRAGMA user_version = {int(src.execute('PRAGMA user_version').fetchone()[0])}")
    # an entry whose name or statement damage made no text is not one (one flipped bit can do that)
    listing = "SELECT type, name, sql FROM sqlite_master WHERE typeof(name) = 'text' AND typeof(sql) = 'text'"
    schema = src.execute(listing).fetchall()
    if first is not None:
        try:
            known = {name for _, name, _ in schema}
            schema += [entry for entry in first.execute(listing) if entry[1] not in known]
        except _CONTENT_FAULTS as exc:
            if not _about_the_data(exc):
                raise
            logger.warning("salvage: the damaged file cannot be read a second time (%s)", exc)
            first = None
    sources = [source for source in (first, src) if source is not None]
    # No statement or table of a search index is taken from the file: each is made by the app's own statement, so that damage to
    # it cannot reach the new database. The memories' is filled from the memories below, that of ``works.db`` (which keeps the
    # only copy of its texts) from the rows of the file's ``works_fts_content``, whatever case its name has.
    works_index = any(entry[1].lower().startswith("works_fts") for entry in schema)
    schema = [entry for entry in schema if not entry[1].lower().startswith(("memories_fts", "memories_vocab", "works_fts"))]
    virtual = {name: sql for _, name, sql in schema if sql.upper().startswith("CREATE VIRTUAL")}
    if works_index:
        virtual["works_fts"] = works_store.SEARCH_TABLE
    tables = {
        name: sql
        for kind, name, sql in schema
        if kind == "table" and name not in virtual and not name.startswith("sqlite_") and not _shadows(name, virtual)
    }
    for sql in [*tables.values(), *virtual.values()]:
        _create(dst, sql)
    into = partial(_copy_rows, sources, dst, hourly=hourly, tally=tally)
    for name, sql in tables.items():
        if "WITHOUT ROWID" in sql.upper():
            into(name, name, by_rowid=False)
        else:  # the rowid goes along: the search index and the emotion state go by it
            # a generated column (patterns.db, #854) takes no value; `column_info` leaves it out
            generated = any(row[6] in (2, 3) for row in dst.execute(f"PRAGMA table_xinfo({_quoted(name)})").fetchall())
            into(name, name, columns=", ".join(["rowid", *map(_quoted, column_info(dst, name))]) if generated else "rowid, *")
    for name, sql in virtual.items():
        lowered = sql.lower()
        if "fts5vocab" in lowered or "content=" in lowered:  # a view of another index or table, with no rows of its own
            continue
        # An index with its own copy of the text (works.db): read from the table that holds the text, never the index.
        columns = [row[1] for row in dst.execute(f"PRAGMA table_info({_quoted(name)})").fetchall()]
        stored = ", ".join(["id", *(f"c{i}" for i in range(len(columns)))])
        into(f"{name}_content", name, columns=stored, names=["rowid", *columns])
    if first is not None and expected is not None:
        listed = tables.keys() & expected[1].keys()
        _place_listed(src, dst, first, listed, expected, hourly=hourly, tally=tally, offer=offer)
    if any(name == "sqlite_sequence" for _, name, _ in schema):  # ids that were given out are not given out again
        highest: dict = {}
        for source in sources:
            for name, number in readable_rows(source, "sqlite_sequence", _raise_disk_faults, "name, seq"):
                highest[name] = number if name not in highest else max(highest[name], number, key=_as_number)
        dst.execute("DELETE FROM sqlite_sequence")
        dst.executemany("INSERT INTO sqlite_sequence (name, seq) VALUES (?, ?)", highest.items())
    for kind, _, sql in schema:
        if kind in ("index", "trigger", "view"):
            _create(dst, sql)
    if "memories" in tables:
        try:
            MemoryStore.fts_make_and_rebuild(dst)
        except _CONTENT_FAULTS as exc:  # the table was not made as the index needs it: the store makes the index anew
            if not _about_the_data(exc):
                raise


def _free_pages(path: Path) -> set[int] | None:
    """The pages that the list of free pages of the working copy ``path`` names, with its ``-wal`` taken in; None when the list
    cannot be followed to its end."""
    with closing(sqlite3.connect(path, factory=PrivateTextConnection)) as conn:
        _, logged, taken = conn.execute("PRAGMA wal_checkpoint").fetchone()
    header = read_bytes_at(path, 0, 40)
    size = int.from_bytes(header[16:18])
    size = 65536 if size == 1 else size
    if logged != taken or size < 512:
        return None
    pages = stat_path(path).size // size
    trunk, free = int.from_bytes(header[32:36]), set()
    while trunk:
        if not 1 < trunk <= pages or trunk in free:
            return None
        page = read_bytes_at(path, (trunk - 1) * size, size)
        free.add(trunk)
        count = int.from_bytes(page[4:8])
        if count > size // 4 - 2:
            return None
        for at in range(8, 8 + 4 * count, 4):
            leaf = int.from_bytes(page[at : at + 4])
            if not 1 < leaf <= pages or leaf in free:
                return None
            free.add(leaf)
        trunk = int.from_bytes(page[:4])
    return free if len(free) == int.from_bytes(header[36:40]) else None


def _place_listed(
    src: sqlite3.Connection,
    dst: sqlite3.Connection,
    first: sqlite3.Connection,
    tables: Iterable[str],
    expected: tuple[_Layout, _Layout],
    *,
    hourly: CopyRows,
    tally: RowTally,
    offer: list[Unconfirmed] | None = None,
) -> None:
    """Put the rows that SQLite's program left in ``lost_and_found`` of ``src`` back into their table of ``dst``, where the
    key index of exactly one of ``tables`` in the damaged file ``first`` lists the row under its number and key (#838 build
    answer B87). When in doubt a row stays where it is: on a free page, a number or key the table already holds, two rows that
    differ under one number, more values than the table has columns. Nothing is placed when the list of free pages or the
    file's list of tables is in doubt. An error of the content ends the placing, and the reading stands.

    ``offer`` gets the rows that look like memories or links (`_collect_unconfirmed`, B87Q): none with a list of tables in
    doubt, and all, those on free pages too, with a list of free pages in doubt."""
    try:
        own = {name for (name,) in first.execute("SELECT name FROM sqlite_master")}
        # the program's table: one the file holds itself is an earlier salvage's, and is left as it is
        made = [
            name
            for (name,) in src.execute("SELECT name FROM sqlite_master WHERE type = 'table'")
            if re.fullmatch(rf"{_LOST_AND_FOUND}(_\d+)?", name) and name not in own
        ]
        roots = [page for (page,) in first.execute("SELECT rootpage FROM sqlite_master WHERE rootpage > 0")]
        if not made or len(set(roots)) != len(roots) or not _list_holds_together(first):
            return
        if not _as_the_app_makes_it(_layout(first), *expected):
            return
        free = _free_pages(Path(first.execute("PRAGMA database_list").fetchone()[2]))
    except _CONTENT_FAULTS as exc:
        _raise_disk_faults(exc)
        logger.warning("salvage: the rows the program could not place cannot be looked at (%s)", exc)
        return
    if free is not None:
        _place_by_index(src, dst, first, made[0], tables, free, hourly=hourly, tally=tally)
    if offer is not None:
        try:
            _collect_unconfirmed(src, dst, first, made[0], tables, free or set(), offer)
        except _CONTENT_FAULTS as exc:
            _raise_disk_faults(exc)
            logger.warning("salvage: the unconfirmed rows cannot all be looked at (%s)", exc)


def _place_by_index(
    src: sqlite3.Connection,
    dst: sqlite3.Connection,
    first: sqlite3.Connection,
    made: str,
    tables: Iterable[str],
    free: set[int],
    *,
    hourly: CopyRows,
    tally: RowTally,
) -> None:
    """The placing of `_place_listed`, from the program's table ``made``."""
    try:
        keyed = {}  # table: its columns, its key index, and the places of that index's columns among them
        for table in tables:
            for _, index, _, origin, _ in first.execute(f"PRAGMA index_list({_quoted(table)})").fetchall():
                if origin == "pk":
                    places = [row[1] for row in first.execute(f"PRAGMA index_info({_quoted(index)})").fetchall()]
                    keyed[table] = list(_columns(first, table)), index, places
        lost = _quoted(made)
        listed: dict[tuple[str, int], list[tuple]] = {}  # (table, row number): the lost rows' own numbers and values
        for own_number, _, page, count, number, *values in src.execute(f"SELECT rowid, * FROM {lost}"):  # noqa: S608
            if number is None or page in free:
                continue
            found = []
            try:
                for table, (columns, index, places) in keyed.items():
                    if count <= len(columns) and max(places) < count:
                        where = " AND ".join(f"{_quoted(columns[at])} = ?" for at in places)
                        query = f"SELECT 1 FROM {_quoted(table)} INDEXED BY {_quoted(index)} WHERE {where} AND rowid = ?"  # noqa: S608
                        if first.execute(query, (*(values[at] for at in places), number)).fetchone():
                            found.append(table)
            except _CONTENT_FAULTS as exc:  # this row's key cannot be looked up
                _raise_disk_faults(exc)
                continue
            if len(found) == 1:
                listed.setdefault((found[0], number), []).append((own_number, tuple(values[:count])))
        # (table, value count): each row once, as the numbers of its copies among the lost rows, and its number and key. Both
        # are asked for afterwards: a damaged index can list one key under two numbers.
        batches: dict[tuple[str, int], list[tuple[list[int], dict]]] = {}
        for (table, number), rows in listed.items():
            columns, _, places = keyed[table]
            values = rows[0][1]
            key = {columns[at]: values[at] for at in places}
            if len({row for _, row in rows}) == 1 and not (
                _holds(dst, table, {"rowid": number}) or _holds(dst, table, key)
            ):
                copies = [own_number for own_number, _ in rows]
                batches.setdefault((table, len(values)), []).append((copies, {"rowid": number, **key}))
        for (table, count), rows in batches.items():
            numbers = [copies[0] for copies, _ in rows]
            _put_lost(src, dst, made, table, keyed[table][0][:count], numbers, hourly=hourly, tally=tally)
            # what `_copy_rows` did not take stays where it is
            gone = [own_number for copies, place in rows if _holds(dst, table, place) for own_number in copies]
            _take_from_lost(dst, made, gone)
    except _CONTENT_FAULTS as exc:
        _raise_disk_faults(exc)
        logger.warning("salvage: the rows the program could not place cannot all be looked at (%s)", exc)


def _put_lost(
    src: sqlite3.Connection,
    dst: sqlite3.Connection,
    lost: str,
    table: str,
    columns: list[str],
    numbers: list[int],
    *,
    hourly: CopyRows,
    tally: RowTally,
) -> None:
    """Put the rows of ``src``'s table ``lost`` that have these own numbers into ``table`` of ``dst`` through `_copy_rows`, under
    their row numbers. ``columns`` are only those the rows have, so that a row of an older layout gets the app's defaults for
    the others."""
    names = ", ".join(map(_quoted, columns))
    picked = ", ".join(f"c{at}" for at in range(len(columns)))
    src.execute(f"CREATE TEMP TABLE placing ({names})")
    src.executemany(
        f"INSERT INTO temp.placing (rowid, {names}) SELECT id, {picked} FROM {_quoted(lost)} WHERE rowid = ?",  # noqa: S608
        [(number,) for number in numbers],
    )
    _copy_rows([src], dst, "placing", table, hourly=hourly, tally=tally, columns="rowid, *")
    src.execute("DROP TABLE temp.placing")


def _take_from_lost(dst: sqlite3.Connection, lost: str, numbers: list[int]) -> None:
    """Delete these rows of the table ``lost``, and the table when none is left."""
    dst.executemany(f"DELETE FROM {_quoted(lost)} WHERE rowid = ?", [(number,) for number in numbers])  # noqa: S608
    if dst.execute(f"SELECT 1 FROM {_quoted(lost)}").fetchone() is None:  # noqa: S608
        dst.execute(f"DROP TABLE {_quoted(lost)}")


def _collect_unconfirmed(
    src: sqlite3.Connection,
    dst: sqlite3.Connection,
    first: sqlite3.Connection,
    made: str,
    tables: Iterable[str],
    free: set[int],
    offer: list[Unconfirmed],
) -> None:
    """Add to ``offer`` each row of the program's table ``made`` that looks like a memory or a link (#838 B87Q): as many values
    as the table has columns, or an older layout of it, and none of them damaged. Only rows that still stand in ``dst``'s own
    copy of the table: a placed row was taken from it (and the table with its last row), whatever becomes of the row later.
    The values are ``src``'s, where a text that is not UTF-8 still shows as damaged."""
    if dst.execute("SELECT 1 FROM sqlite_master WHERE name = ?", (made,)).fetchone() is None:
        return
    unplaced = {number for (number,) in dst.execute(f"SELECT rowid FROM {_quoted(made)}")}  # noqa: S608
    for table, database in _OFFERED.items():
        if table not in tables:
            continue
        columns = list(_columns(first, table))
        least = len(_app_layouts(database)[0][table])  # as first made: without the columns that the store adds
        info = column_info(dst, table)
        for own_number, _, page, count, number, *values in src.execute(f"SELECT rowid, * FROM {_quoted(made)}"):  # noqa: S608
            if own_number not in unplaced or number is None or not least <= count <= len(columns):
                continue
            row = dict(zip(columns[:count], values[:count], strict=True))
            # A vector's bytes keep no row back: `mend_row` mends them as the row is put, and the text is not to be lost.
            if not any(
                _damaged(table, column, info[column], value)
                for column, value in row.items()
                if column != "embedding" or not isinstance(value, bytes)
            ):
                offer.append(Unconfirmed(made, own_number, table, row | {"rowid": number}, page in free))


def choose_unconfirmed(offer: list[Unconfirmed], base: Path, table: str) -> list[list[Unconfirmed]]:
    """The rows of ``table`` in ``offer`` that can be put into the database ``base``, each as its copies (#838 B87Q): none
    whose id, or whose two ends, ``base`` holds. Of rows that differ for one, those on a page named free give way; when that
    does not decide, none is put (issue 973)."""
    with closing(sqlite3.connect(base, factory=PrivateTextConnection)) as conn:
        keys = _key_columns(column_info(conn, table))
        same: dict[tuple, list[Unconfirmed]] = {}
        for found in offer:
            if found.table == table:
                same.setdefault(tuple(found.row[column] for column in keys), []).append(found)
        chosen = []
        for key, rows in same.items():
            if _holds(conn, table, dict(zip(keys, key, strict=True))):
                continue
            kept = [found for found in rows if not found.freed] or rows
            values = [{column: value for column, value in found.row.items() if column != "rowid"} for found in kept]
            if all(value == values[0] for value in values):
                chosen.append(kept)
    return chosen


def put_unconfirmed(source: Path, chosen: list[list[Unconfirmed]], into: Path, table: str, *, made_from: bool) -> None:
    """Put the ``chosen`` rows (`choose_unconfirmed`) from the program's table in ``source`` into ``table`` of ``into``, on the
    user's yes (#838 B87Q). ``made_from``: ``into`` is a copy of ``source``, so they are taken out of its ``lost_and_found``.
    The search index of the memories is made anew."""
    if not chosen:
        return
    from brain.memory.store import MemoryStore

    with (
        closing(sqlite3.connect(source, factory=PrivateTextConnection)) as src,
        closing(sqlite3.connect(into, factory=PrivateTextConnection)) as dst,
        dst,
    ):
        src.text_factory = decoded_text
        # by value count, and each row number once to a batch: a deleted row and a later one can share a number
        batches: dict[tuple[int, int], list[Unconfirmed]] = {}
        times: dict[int, int] = {}
        for found, *_ in chosen:
            number = found.row["rowid"]
            times[number] = times.get(number, 0) + 1
            batches.setdefault((len(found.row), times[number]), []).append(found)
        lost, hourly = chosen[0][0].lost, CopyRows(database_copy_path(into))
        for batch in batches.values():
            columns = [name for name in batch[0].row if name != "rowid"]
            numbers = [found.number for found in batch]
            _put_lost(src, dst, lost, table, columns, numbers, hourly=hourly, tally=RowTally.new())
        hourly.close()
        if made_from:
            keys = _key_columns(column_info(dst, table))
            taken = [
                found.number
                for rows in chosen
                if _holds(dst, table, {column: rows[0].row[column] for column in keys})
                for found in rows
            ]
            _take_from_lost(dst, lost, taken)
        if table == "memories":
            try:
                MemoryStore.fts_drop(dst)
                MemoryStore.fts_make_and_rebuild(dst)
            except _CONTENT_FAULTS as exc:  # as in `_read_into`: the store makes the index anew
                _raise_disk_faults(exc)


def _create(dst: sqlite3.Connection, sql: str) -> None:
    try:
        dst.execute(sql)
    except (*_CONTENT_FAULTS, ValueError) as exc:  # a garbled or doubled schema entry: its store remakes it at the next open
        # the statement is the file's, so what the module will not run at all (two statements, a NUL byte) is its content too
        if not isinstance(exc, sqlite3.ProgrammingError | ValueError) and not _about_the_data(exc):
            raise
        logger.warning("salvage: a part of the schema is left out (%s)", exc)


def readable_rows(
    conn: sqlite3.Connection,
    table: str,
    on_fault: Callable[[Exception], None],
    columns: str = "*",
    *,
    on_listing_fault: Callable[[Exception], None] | None = None,
) -> Iterator:
    """Each row of a table (one with rowids) that can be read, once: a damaged page or value loses only its own rows. The one
    reading past damage, for the salvage (8.11) and the add-back (6.5). ``on_fault`` is given the faults met, and raises the
    ones that must end the reading; ``on_listing_fault``, else ``on_fault``, those of listing the row numbers, which by
    itself costs no row.

    The rows the table's own scan reads are given as it reads them (`_table_rows`): a damaged key above them can send a fetch
    by number to the wrong page, which finds nothing and raises nothing. Then every number an index lists is fetched as well,
    for a row the scan does not get to; a number under which no row was read or is found is told. Rows with the same number
    and values are one row.
    Only numbers and hashes are held, never rows.

    Accepted edges (P4). With a fault told, rows that another way of reading would reach can be passed over, in a table with no
    index that reads: behind a stretch of row numbers wider than a page's bytes that cannot be read (several bad pages or long
    values in a row), behind a bad page whose last number before it reads very high, and behind a bad page when the keys above
    it are damaged too (a reading from the end could get some). Only the one index SQLite picks is listed, so where it is
    damaged as well as the table's keys, rows can go missing unsaid. A changed number, in the table or in an index, is told as
    a row not read although every row came."""
    name = _quoted(table)
    make = conn.row_factory
    cursor = conn.cursor()
    # each row as (its values with the row number first, the row as ``columns`` or the connection's own row type)
    cursor.row_factory = lambda cur, values: (values, values[1:] if make is None else make(cur, values))
    select = f"SELECT rowid, {columns} FROM {name}"  # noqa: S608
    try:  # a schema that does not read, or no such table or column: one fault, and nothing to seek in
        cursor.execute(f"{select} LIMIT 0")
    except integrity_retry.DATABASE_FAULTS as exc:
        on_fault(exc)
        return
    numbers: set[int] = set()
    try:  # whatever index SQLite picks: it can name rows whose own page is read only by a seek
        for row in conn.execute(f"SELECT rowid FROM {name}"):  # noqa: S608
            numbers.add(row[0])
    except integrity_retry.DATABASE_FAULTS as exc:
        (on_listing_fault or on_fault)(exc)
    given: set[int] = set()
    had: set[int] = set()  # the numbers of the rows that were given

    def once(found: Iterable[tuple]) -> Iterator:
        for values, row in found:
            if (mark := hash(values)) not in given:
                given.add(mark)
                had.add(values[0])
                yield row

    yield from once(_table_rows(cursor, select, on_fault, given, numbers))
    for number in sorted(numbers):
        try:
            found = cursor.execute(f"{select} WHERE rowid = ?", (number,)).fetchall()
        except integrity_retry.DATABASE_FAULTS as exc:
            on_fault(exc)
            continue
        if not found and number not in had:  # else the row was read: only this way to it is damaged
            on_fault(sqlite3.DatabaseError(f"no row is found under row number {number}"))
        yield from once(found)


_LAST_ROWID = 2**63 - 1  # the top of SQLite's range of row numbers
_PAGE_ROWS = 4096  # more than the rows one page can hold: a page's bytes, at SQLite's default page size


def _table_rows(
    cursor: sqlite3.Cursor,
    select: str,
    on_fault: Callable[[Exception], None],
    given: set[int],
    numbers: set[int],
) -> Iterator[tuple]:
    """The rows the table itself gives, as `readable_rows`' cursor makes them: a plain scan, and after a page that cannot be
    read a scan from the next row that can. ``given`` holds the hashes of the rows handed out, which the caller keeps.

    It ends for every file: every seek takes a row numbered above the one before (one that reads below what was sought counts
    as not found), every new scan comes after a row that was not given before, and a file holds only so many rows and
    numbers."""
    plain = f"{select} NOT INDEXED"
    onward = f"{plain} WHERE rowid >= ? ORDER BY rowid"
    statement, args = plain, ()
    floor = 0  # no store numbers a row below that, and steps from the bottom of the range would pass over the whole table
    while True:
        count, last = 0, floor - 1
        try:
            for item in cursor.execute(statement, args):
                yield item
                count, last = count + 1, item[0][0]
            return
        except integrity_retry.DATABASE_FAULTS as exc:
            on_fault(exc)
        # Python steps to the next row before it hands one out, so the fault swallows the row ahead of it: read that one
        # alone. Its number never lowers where the reading goes on: damage can make it read small.
        try:
            item = cursor.execute(f"{statement} LIMIT 1 OFFSET ?", (*args, count)).fetchone()
        except integrity_retry.DATABASE_FAULTS:
            item = None  # that row itself does not read
        if item is not None:
            yield item
            last = max(last, item[0][0])
        low = max(floor, last + 1)
        while True:  # seeks, not scans, as long as they hand back rows that were given
            if low > _LAST_ROWID:
                return
            found = _next_row(cursor, f"{onward} LIMIT 1", low, on_fault, numbers)
            if found is None:
                return
            low = found[0][0] + 1
            if hash(found[0]) not in given:
                break
        yield found
        if low > _LAST_ROWID:
            return
        floor = low
        statement, args = onward, (floor,)


def _next_row(
    cursor: sqlite3.Cursor, seek: str, low: int, on_fault: Callable[[Exception], None], numbers: set[int]
) -> tuple | None:
    """The first row numbered ``low`` or above that a seek reads; None when there is none. One number after the other over
    more numbers than a page can hold rows, so that no readable row behind one bad page is stepped over; then by doubling
    steps and bisection."""
    seen: set[str] = set()  # ``on_fault`` once for each kind of fault: a bad page fails a seek for each of its rows

    def read(key: int) -> tuple | bool:
        """The row found, () when there is none from ``key`` on; False when the seek fails or does not get past ``key``."""
        try:
            item = cursor.execute(seek, (key,)).fetchone()
        except integrity_retry.DATABASE_FAULTS as exc:
            if str(exc) not in seen:
                seen.add(str(exc))
                on_fault(exc)
            return False
        if item is None:
            return ()
        if item[0][0] < key:  # damage: SQLite does not check what it hands out against ``rowid >= ?``
            numbers.add(item[0][0])  # fetched by its number with the listed ones
            return False
        return item

    failed, key, step = low, low, 1
    while (row := read(key)) is False:
        if key == _LAST_ROWID:
            return None
        failed, key = key, min(key + step, _LAST_ROWID)
        if key - low > _PAGE_ROWS:
            step *= 2
    while key - failed > 1:
        middle = (failed + key) // 2
        if (at_middle := read(middle)) is False:
            failed = middle
        else:
            key, row = middle, at_middle
    return row or None


def _copy_rows(
    sources: list[sqlite3.Connection],
    dst: sqlite3.Connection,
    read: str,
    table: str,
    *,
    hourly: CopyRows,
    tally: RowTally,
    columns: str = "*",
    names: list[str] | None = None,
    by_rowid: bool = True,
) -> None:
    """Put every row that can be read of ``read`` into ``table`` of ``dst`` (`readable_rows`; a table without rowids, which no
    store has, only up to its first unreadable page and with no damaged value looked for). ``names`` are the columns the
    values go to, else the query's own. From a second of ``sources`` only rows are taken under a row number that those before
    it gave no row under, and whose key ``dst`` does not hold.

    A row with a damaged value is mended (`mend_row`) or left out, and ``tally`` is told.

    Damage can give two rows one number: the second gets a new one, after all the others, so that no later row is pushed off
    its own."""
    info = column_info(dst, table)
    keys = [column for column, (_, _, key) in info.items() if key]
    faults: list[Exception] = []
    doubled: list[tuple[str, dict]] = []  # rows whose number was taken: only damage makes one
    had: set[int] = set()  # the row numbers the sources before gave a row under, taken in or not

    def fault(exc: Exception) -> None:
        if not _about_the_data(exc):
            raise exc
        faults.append(exc)

    def put(insert: str, values: dict, *, again: bool) -> None:
        refused: set[str] = set()  # columns a CHECK of the table refused
        while True:
            row, damaged, key = values, [], values.get("rowid")
            if by_rowid and info:
                try:
                    row, damaged, key = mend_row(table, info, values, hourly.row, refused)
                except _CONTENT_FAULTS as exc:  # an error of the content in this row costs this row
                    fault(exc)
                    row = None
            if row is not None:
                try:
                    dst.execute(insert, tuple(row.values()))
                except _CONTENT_FAULTS as exc:
                    said = str(exc)
                    check = re.match(r"CHECK constraint failed: (\w+)", said)  # each begins with its column
                    if check and check[1] in info and check[1] not in refused:
                        refused.add(check[1])
                        continue
                    # a taken number or key; a search index says only "constraint failed"
                    if isinstance(exc, sqlite3.IntegrityError) and "rowid" in row:
                        if not again:
                            doubled.append((insert, values))
                            return
                        if _holds(dst, table, {name: value for name, value in row.items() if name != "rowid"}):
                            return  # an exact second copy of a row
                    fault(exc)
                    row = None
            if table != _COUNTER_TABLE and not table.startswith(_LOST_AND_FOUND) and (row is None or damaged):
                (tally.left_out if row is None else tally.replaced).append((table, key))
                logger.warning(
                    "salvage: %s, row %r, damaged value in %s: the row is %s",
                    table,
                    key,
                    ", ".join(damaged) or "no column (the new table does not take it)",
                    "left out" if row is None else "taken in with the value replaced",
                )
            return

    for position, src in enumerate(sources):
        given: set[int] = set()
        try:
            query = f"SELECT {columns} FROM {_quoted(read)}"  # noqa: S608
            into = names
            if into is None:
                into = [column[0] for column in src.execute(f"{query} LIMIT 0").description]
                if columns.startswith("rowid"):  # an INTEGER PRIMARY KEY gives the column its own name
                    into[0] = "rowid"
            marks = ", ".join("?" * len(into))
            insert = f"INSERT INTO {_quoted(table)} ({', '.join(map(_quoted, into))}) VALUES ({marks})"  # noqa: S608
            for found in readable_rows(src, read, fault, columns) if by_rowid else src.execute(query):
                values = dict(zip(into, found, strict=True))
                if by_rowid:
                    given.add(found[0])
                    if found[0] in had:
                        continue
                if position and keys and _holds(dst, table, {column: values.get(column) for column in keys}):
                    continue
                put(insert, values, again=False)
        except _CONTENT_FAULTS as exc:
            fault(exc)
        had |= given
    for insert, values in doubled:
        put(insert, {**values, "rowid": None}, again=True)
    if faults:
        logger.warning("salvage: not all of %s could be read (%s)", read, faults[0])


def _holds(conn: sqlite3.Connection, table: str, values: dict) -> bool:
    """True when ``table`` has a row with these values."""
    where = " AND ".join(f"{_quoted(column)} IS ?" for column in values)
    query = f"SELECT 1 FROM {_quoted(table)} WHERE {where}"  # noqa: S608
    return conn.execute(query, tuple(values.values())).fetchone() is not None


def keep_existing_links(memories: Path, hebbian: Path) -> None:
    """In the salvaged ``hebbian``, keep the links whose two memories are in the salvaged ``memories``, and hold each weight
    to the range ``HebbianMatrix`` keeps: damage can alter a row."""
    from brain.memory.hebbian import MAX_WEIGHT

    # Ids are compared as their bytes: a damaged one that is not UTF-8 must not stop the salvage.
    with closing(sqlite3.connect(memories, factory=PrivateTextConnection)) as conn:
        ids = {row[0] for row in conn.execute("SELECT CAST(id AS BLOB) FROM memories")}
    with closing(sqlite3.connect(hebbian, factory=PrivateTextConnection)) as conn, conn:
        if conn.execute("SELECT 1 FROM sqlite_master WHERE name = 'hebbian_edges'").fetchone() is None:
            return
        conn.create_function("is_memory", 1, ids.__contains__, deterministic=True)
        conn.execute(
            "DELETE FROM hebbian_edges "
            "WHERE NOT is_memory(CAST(memory_a AS BLOB)) OR NOT is_memory(CAST(memory_b AS BLOB))"
        )
        conn.execute(
            "UPDATE hebbian_edges SET weight = CASE WHEN typeof(weight) IN ('integer', 'real') "
            "THEN max(0, min(weight, :top)) ELSE 0 END "
            "WHERE typeof(weight) NOT IN ('integer', 'real') OR weight < 0 OR weight > :top",
            {"top": MAX_WEIGHT},
        )


def row_counts(path: Path) -> dict[str, int]:
    """The rows of each table of a database, without SQLite's, the search indexes' and the change counter; read so that nothing
    in the file or beside it is written."""
    with closing(open_copy_source(path, untouched_uri_options(path))) as conn:
        schema = conn.execute("SELECT name, sql FROM sqlite_master WHERE type = 'table' ORDER BY name").fetchall()
        virtual = {name: sql for name, sql in schema if sql.upper().startswith("CREATE VIRTUAL")}
        return {
            name: conn.execute(f"SELECT COUNT(*) FROM {_quoted(name)}").fetchone()[0]  # noqa: S608
            for name, _ in schema
            if name not in virtual
            and not _shadows(name, virtual)
            and not name.startswith("sqlite_")
            and name != _COUNTER_TABLE
        }
