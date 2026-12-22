"""One way to open a store's SQLite connection (consolidation C9 of #465).

MemoryStore, SoulStore, HebbianMatrix, KindledLinkStore and WorksStore each used
to carry their own copy of the same open sequence. It lives here once, in the
order the stores have always run it:

    connect -> integrity check (optional) -> journal mode -> busy_timeout -> store setup

The order is semantic. The pragmas come after the integrity check so that a
corrupt file raises `BrainIntegrityError`, not a pragma error, and the integrity
rows are read before any `row_factory` exists, so they are plain tuples.

A named `OpenProfile` holds what differs between callers: the busy timeout, the
journal mode and its failure policy, autocommit and read-only. The connections
that are not a store's own schema open (known_names, the memory activation
baseline, the works merge, the FTS health check) come through here too, each with
its own profile. Whether to run the integrity check is NOT part of a profile: it
is a required keyword on every call, so this module decides no check cadence
(each caller passes its own).

Each store keeps its schema, migrations and `row_factory`; it hands them over as
the `setup` callable, which runs inside the close guard. If anything after the
connect raises, the connection is closed and the same exception propagates.

The other operations on a database that every store shares are written here once too (#838 spec 8.1): `check_integrity`,
`reindex`, `copy_database` (the copy of a live database, with `sqlite3.Connection.backup`) and `move_database_aside` (the mover that
keeps a damaged database set under `damaged_files/`). Each store passes its own path or connection; no store copies one.

The hourly copy job (`brain.health.db_copy`, spec 8.3) looks at each database with `database_file_state` before it connects, opens
its sources with `open_copy_source` and checks each copy with `check_database_file`.

Accepted edges of `copy_database`: `Connection.backup` retries a locked source without a bound (a stuck holder stalls the thread that
called it); the copy of a WAL database is itself flagged WAL, so while it is open it makes `-wal` and `-shm` files beside it, which the
last close removes; a crash between the backup and the caller's publish leaves the temp file (and those sidecars) where the caller put
it, so the caller removes them before its next copy.

Accepted edges of `move_database_aside` (#838 s19 E1, P4): in rename mode (`replacement_follows=False`) the sidecars move before the main
file, so a stale journal never meets a fresh database; if the main file's move then fails the sidecars are already in the stamp folder
and the main file is still live. Nothing is deleted and the caller's next try keeps the main file aside in another stamp folder. A
rollback would be a second rename path with its own failure (a failed rollback leaves the same state), so it would narrow the edge and
not remove it. This is safe for the caller that exists (`known_names`, whose set is already judged damaged and replaced by a fresh file);
a caller whose main file must stay readable with no replacement must not rely on it. In link mode the main file is linked first, so a
failed link moves nothing; a sidecar move that fails AFTER the link leaves the extra link and the sidecars already moved in the stamp
folder, the live set as it was, and the function still returns None with the `io_fault` row (the caller starts over; nothing is lost). A
stamp collision (two events in one microsecond) can give the main file and a sidecar different `-<n>` suffixes. The row the mover writes
(kind `sqlite_integrity_fail`, action `kept_aside`) raises the database's alarm on its first row (build answer B5 Q4); an
acknowledgement of that file silences the alarm for the rest of its 7-day window, a later corruption included (the alarm's existing
rule, `alarm.py`).

[#838 s19 E4] A move that fails leaves the empty `damaged_files/<stamp>/` folders the path function made; the 14-day reaper deletes them
with the stamp folder. [#838 s19 E6] `file_ops.replace_file` retries a `PermissionError` (8 attempts, about 1.4 s in all, on every
platform) before the mover gives up, so a caller that holds a lock (`known_names` holds its file lock) waits that long on a main file
another process keeps open (Windows).
"""

from __future__ import annotations

import enum
import errno
import logging
import sqlite3
from collections.abc import Callable, Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from brain import dev_constants
from brain.health import integrity_retry
from brain.utils.damaged_files import (
    KeepAside,
    keep_aside_decision,
    link_aside,
    move_aside,
    relative_to_persona,
)
from brain.utils.file_ops import delete_file, stat_path
from brain.utils.log_throttle import warn_throttled
from brain.utils.time import _filename_safe_timestamp

logger = logging.getLogger(__name__)


# The only journal-mode statements this module runs: the profile picks one by name, so no other text reaches the PRAGMA.
_JOURNAL_STATEMENTS = {"WAL": "PRAGMA journal_mode = WAL", "DELETE": "PRAGMA journal_mode = DELETE"}
# (journal_mode, wal_fallback) pairs a profile may hold. Only a failing WAL statement may be ignored; None leaves the file's
# journal mode as it is.
_JOURNAL_POLICIES = frozenset({("WAL", True), ("WAL", False), ("DELETE", False), (None, False)})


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

    def __post_init__(self) -> None:
        if (self.journal_mode, self.wal_fallback) not in _JOURNAL_POLICIES:
            raise ValueError(f"no such journal policy: {(self.journal_mode, self.wal_fallback)!r}")
        if self.read_only and self.journal_mode is not None:
            raise ValueError("a read-only open sets no journal mode")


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


def check_integrity(conn: sqlite3.Connection, db_path: str | Path, *, caller: str) -> None:
    """Run `PRAGMA integrity_check` (with the transient-error retry) and raise
    `BrainIntegrityError` if the result is not `[("ok",)]`.

    Does not close `conn`; the caller's close guard does. Exported so that a
    scheduler can run the same check without copying this block.
    """
    result = integrity_retry.run_integrity_check_with_retry(conn, db_path, caller=caller)
    if result != [("ok",)]:
        detail = "; ".join(str(row[0]) for row in result)
        from brain.health.anomaly import BrainIntegrityError

        raise BrainIntegrityError(str(db_path), detail)


class DatabaseFile(enum.Enum):
    """What :func:`database_file_state` found at a database's path."""

    PRESENT = "present"  # a file with bytes in it: open it and check it
    NEW = "new"  # missing or zero bytes, and no copy: a database not filled yet
    EMPTIED = "emptied"  # missing or zero bytes while a copy of it exists: damaged


def database_copy_path(db_path: str | Path) -> Path:
    """Where the copy of a database is kept: ``<name>.bak1``, by the one builder of backup names (``json_io._backups``)."""
    from brain.health.json_io import _backups

    return _backups(Path(db_path))[0]


def database_file_state(db_path: str | Path) -> DatabaseFile:
    """Look at a database file by existence and size, with no connection (#838 build answer B14). Run it BEFORE anything connects:
    SQLite takes a zero-byte or missing file for an empty database, passes it in ``integrity_check``, and deletes a ``-wal`` beside
    it. An ``OSError`` from the look is an I/O fault, not damage, and propagates.

    [#838 s20 E5] Accepted edges (P4): a person who deletes one database file by hand to start it afresh is told it is damaged
    unless they delete its copy too; before the first copy exists an emptied file reads as new."""
    main = stat_path(db_path)
    if main is not None and main.size > 0:
        return DatabaseFile.PRESENT
    return DatabaseFile.NEW if stat_path(database_copy_path(db_path)) is None else DatabaseFile.EMPTIED


def open_store_connection(
    db_path: str | Path,
    *,
    caller: str,
    integrity_check: bool,
    profile: OpenProfile | None = None,
    setup: Callable[[sqlite3.Connection], None] | None = None,
) -> sqlite3.Connection:
    """Open `db_path` and return the connection; on any failure close it and re-raise.

    `caller` names the store in the integrity-retry log line. `integrity_check` has
    no default on purpose (see the module docstring). `setup(conn)` is the store's own
    tail (row factory, schema, migrations, commits) and runs last, inside the guard.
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
        target = _read_only_uri(db_path)
        options["uri"] = True
    conn = sqlite3.connect(target, **options)
    with close_on_error(conn):
        if integrity_check:
            check_integrity(conn, db_path, caller=caller)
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
        if setup is not None:
            setup(conn)
    return conn


def _read_only_uri(db_path: str | Path) -> str:
    return Path(db_path).absolute().as_uri() + "?mode=ro"


def reindex(conn: sqlite3.Connection) -> None:
    """Rebuild every index of the database (and of any file attached to ``conn``) with SQLite's own ``REINDEX``.

    Loses nothing: an index is derived from its table. The caller runs the integrity check again afterwards (spec 8.7).
    [#838 s19 E3] It has no production caller yet: the first-open check that uses it is step 24 (spec 8.7), built on this one.
    """
    conn.execute("REINDEX")


def remove_database_files(path: Path) -> None:
    """Delete ``path`` and its sidecars, each failure logged, none raised (cleanup of a copy that is not wanted)."""
    for suffix in ("", *dev_constants.DATABASE_SIDECAR_SUFFIXES):
        leftover = path.with_name(path.name + suffix)
        try:
            delete_file(leftover)
        except OSError:
            logger.warning("could not remove the database copy file %s", leftover, exc_info=True)


def open_copy_source(db_path: str | Path) -> sqlite3.Connection:
    """A connection to copy ``db_path`` from: read-only and in autocommit, so it writes nothing, never creates a missing file, and
    its ``PRAGMA data_version`` is read with no transaction open. No pragma is set (the store's journal mode stays as it is)."""
    return sqlite3.connect(
        _read_only_uri(db_path), uri=True, isolation_level=None, timeout=default_profile().busy_timeout_s
    )


def check_database_file(path: str | Path, *, caller: str) -> None:
    """Run :func:`check_integrity` on a database file nothing else has open (a finished copy); the connection is closed."""
    with closing(sqlite3.connect(str(path))) as conn:
        check_integrity(conn, path, caller=caller)


def copy_database(source: sqlite3.Connection, dest: str | Path) -> None:
    """Copy the database ``source`` has open into a NEW file ``dest`` with ``sqlite3.Connection.backup`` (every page, one step).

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
    target = sqlite3.connect(str(dest))
    try:
        source.backup(target)
        target.close()
    except BaseException:
        try:
            target.close()
        except sqlite3.Error:
            logger.debug("closing the copy of %s after a failed backup also failed", dest, exc_info=True)
        remove_database_files(dest)
        raise


def move_database_aside(
    db_path: str | Path, persona_dir: str | Path, *, replacement_follows: bool, stamp: str | None = None
) -> Path | None:
    """Keep a damaged database SET (the file and its ``-journal``, ``-wal`` and ``-shm``) under ``persona_dir/damaged_files/<stamp>/``,
    each file under its own relative path, and return where the main file is kept; None when the set was not completely kept aside,
    whatever the reason (the reason is in the app's log and, for a failure, in the alarm log). A failure part way can leave some
    files already in the stamp folder (the edge in the module docstring); the live main file is never moved by a failing call.

    Order (build answer B3 Q3): ``keep_aside_decision`` first; a persona folder that does not hold the file keeps nothing aside
    (one throttled WARNING, None). A main file that is gone is None with no row. ``replacement_follows=True`` (the caller will
    rename a replacement over the live path: restore, salvage, put-back) HARD-LINKS the main file aside first, so the live path is
    never absent, then moves the sidecars; ``False`` (the caller lets SQLite make a fresh file at the absent path) moves the sidecars
    first and the main file last, so a stale hot journal never meets the fresh database. ``stamp`` is a ``_filename_safe_timestamp``
    stamp: a caller that keeps a pair (``memories.db`` and ``hebbian.db``, spec 8.7) passes one for both calls so they share one
    folder; none makes a new one.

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
    moved = 1
    kept: Path
    try:
        if stat_path(db_path) is None:
            return None  # nothing to keep
        if replacement_follows:
            kept = link_aside(db_path, persona_dir, stamp)
        for suffix in dev_constants.DATABASE_SIDECAR_SUFFIXES:
            sidecar = db_path.with_name(db_path.name + suffix)
            if stat_path(sidecar) is None:
                continue
            try:
                move_aside(sidecar, persona_dir, stamp)
                moved += 1
            except FileNotFoundError:
                continue  # SQLite removed it between the check and the move
        if not replacement_follows:
            kept = move_aside(db_path, persona_dir, stamp)
    except FileNotFoundError:
        logger.warning("database %s went away while it was being kept aside; nothing more to move", db_path)
        return None  # the main file went away under us (another process moved it)
    except OSError as exc:
        logger.warning("could not keep database %s aside (%s); left where it is", db_path, exc)
        report_io_fault(persona_dir, db_path, exc, file=relative)
        return None
    logger.warning("database %s kept aside at %s (%d file(s))", db_path, kept, moved)
    report_anomaly(
        persona_dir,
        BrainAnomaly(
            timestamp=datetime.now(UTC),
            file=relative,
            kind="sqlite_integrity_fail",
            action="kept_aside",
            quarantine_path=kept.relative_to(persona_dir).as_posix(),
            likely_cause="unknown",
            detail=f"database set kept aside ({moved} file(s))",
        ),
    )
    return kept
