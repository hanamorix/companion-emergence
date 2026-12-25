"""brain.works.location — the one place that names the works database (#606).

Every opener of the works index resolves its path here. The live file is ``<persona>/works.db``. Before #606 the works
tools (``save_work``, ``list_works``, ``read_work``, ``search_works``) and the integrity walker opened
``<persona>/data/works.db`` instead, so a persona can still hold that older file with works in it (the migration import,
anything ``save_work`` stored). The first time the path is resolved, those rows are merged into the live file by id,
checked, and the old file is kept beside itself as ``data/works.db.migrated`` (``.migrated.1`` and on if a rolled-back
older brain wrote a fresh one later) rather than deleted.

The merge is best-effort: if the old file can't be read or the check fails, nothing is committed, the old file stays
where it is, a ``RuntimeWarning`` names it, and the live path is still returned. It is retried in the next process.
"""

from __future__ import annotations

import sqlite3
import warnings
from contextlib import AbstractContextManager, nullcontext
from pathlib import Path

from brain import dev_constants
from brain.health.anomaly import BrainIntegrityError
from brain.health.integrity_retry import DATABASE_FAULTS
from brain.utils.file_lock import file_lock
from brain.utils.file_ops import stat_path
from brain.utils.sqlite_open import (
    OpenProfile,
    database_copy_path,
    database_older_copy_path,
    look_before_connect,
    open_store_connection,
)

WORKS_DB_FILENAME = "works.db"
_LEGACY_SUBDIR = "data"
# Where a persona folder can hold the works database, the old place included (damage in either is damage to it, #838).
WORKS_DB_RELATIVE_PATHS = (WORKS_DB_FILENAME, f"{_LEGACY_SUBDIR}/{WORKS_DB_FILENAME}")
_RETIRED_SUFFIX = ".migrated"

# Old files whose merge failed in this process: warned about once, not retried on every resolve.
_FAILED: set[str] = set()


class WorksMergeCheckError(RuntimeError):
    """The merged file is missing a work (or its search row) that the old file holds."""


def works_db_path(persona_dir: Path) -> Path:
    """Return ``<persona>/works.db``, first merging in an older ``<persona>/data/works.db`` if one is there."""
    persona_dir = Path(persona_dir)
    live = persona_dir / WORKS_DB_FILENAME
    legacy = persona_dir / _LEGACY_SUBDIR / WORKS_DB_FILENAME
    if str(legacy) not in _FAILED:
        try:
            found = stat_path(legacy)
        except OSError:
            _merge_legacy(live, legacy)  # it cannot be looked at: the merge meets the same error and warns about it
        else:
            if found is not None and found.is_file:
                _merge_legacy(live, legacy)
    return live


def retire_guard(persona_dir: Path, db_path: Path) -> AbstractContextManager[object]:
    """What keeps ``db_path`` from being retired while the block runs: the merge's lock when it is the old ``data/works.db`` (the
    one database the app renames away while running), nothing for any other. The hourly copy holds it, so a copy cannot be
    published under a name whose file has just been retired (#838 build answer B14)."""
    persona_dir = Path(persona_dir)
    if Path(db_path) == persona_dir / _LEGACY_SUBDIR / WORKS_DB_FILENAME:
        return file_lock(persona_dir / WORKS_DB_FILENAME)
    return nullcontext()


def _open(path: Path) -> sqlite3.Connection:
    """The merge's and the retirement's connection: autocommit (they start their own transaction) and the file's journal mode
    left as it is (``_retire`` changes it itself, after its checkpoint)."""
    profile = OpenProfile(
        dev_constants.SQLITE_STORE_BUSY_TIMEOUT_S, wal_fallback=False, journal_mode=None, autocommit=True
    )
    return open_store_connection(path, caller="works merge", integrity_check=False, profile=profile)


def _merge_legacy(live: Path, legacy: Path) -> None:
    # The lock is inside the try: a folder that can't hold the lock sidecar (read-only) warns and skips the merge,
    # like any other failure here, instead of raising out of works_db_path into every caller.
    try:
        with file_lock(live):
            found = stat_path(legacy)  # raises for one that cannot be looked at, on every Python version
            if found is None or not found.is_file:  # another process merged it while this one waited
                return
            look_before_connect(legacy, "works merge")  # _copy_rows connects to it by ATTACH
            _copy_rows(live, legacy)
            _retire(legacy)
    except (*DATABASE_FAULTS, OSError, WorksMergeCheckError, BrainIntegrityError) as exc:
        _FAILED.add(str(legacy))
        warnings.warn(
            f"works_db_path: could not merge {legacy} into {live}; the old file is left in place ({exc})",
            RuntimeWarning,
            stacklevel=3,
        )


def _copy_rows(live: Path, legacy: Path) -> None:
    """Copy every work the live file lacks, with its search row, in one transaction, then check none is missing."""
    from brain.works.store import WorksStore

    WorksStore(live)  # the live schema (and its v1 → v2 columns) exists before anything is copied into it
    conn = _open(live)
    try:
        conn.execute("ATTACH DATABASE ? AS old", (str(legacy),))
        old_tables = {r[0] for r in conn.execute("SELECT name FROM old.sqlite_master WHERE type = 'table'")}
        if "works" not in old_tables:
            raise WorksMergeCheckError("it has no works table")
        live_cols = [r[1] for r in conn.execute("PRAGMA main.table_info(works)")]
        old_cols = {r[1] for r in conn.execute("PRAGMA old.table_info(works)")}
        # An old file from before the maker columns lacks them; the live defaults fill them in.
        cols = ", ".join(c for c in live_cols if c in old_cols)
        has_fts = "works_fts" in old_tables
        conn.execute("BEGIN IMMEDIATE")
        try:
            conn.execute(f"INSERT OR IGNORE INTO main.works ({cols}) SELECT {cols} FROM old.works")
            if has_fts:
                conn.execute(
                    "INSERT INTO main.works_fts (id, title, summary, content) "
                    "SELECT id, title, summary, content FROM old.works_fts "
                    "WHERE id NOT IN (SELECT id FROM main.works_fts)"
                )
            _check(conn, has_fts=has_fts)
        except BaseException:
            conn.execute("ROLLBACK")
            raise
        conn.execute("COMMIT")
        conn.execute("DETACH DATABASE old")
    finally:
        conn.close()


def _check(conn: sqlite3.Connection, *, has_fts: bool) -> None:
    missing = conn.execute("SELECT COUNT(*) FROM old.works WHERE id NOT IN (SELECT id FROM main.works)").fetchone()[0]
    if missing:
        raise WorksMergeCheckError(f"{missing} work(s) did not copy")
    if has_fts:
        unindexed = conn.execute(
            "SELECT COUNT(*) FROM old.works_fts WHERE id NOT IN (SELECT id FROM main.works_fts)"
        ).fetchone()[0]
        if unindexed:
            raise WorksMergeCheckError(f"{unindexed} search row(s) did not copy")


def _retire(legacy: Path) -> None:
    """Fold the old file's write-ahead log into it, then keep it as ``.migrated`` (or the next free ``.migrated.N``).

    Its two copies are renamed with it, and first, so that a retired file is not read as a missing database whose copy is there
    (#838 build answer B14)."""
    conn = _open(legacy)
    try:
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        try:
            conn.execute("PRAGMA journal_mode = DELETE")
        except sqlite3.OperationalError:
            pass  # another handle still has it open; its -wal and -shm then move with it below
    finally:
        conn.close()
    target = legacy.with_name(legacy.name + _RETIRED_SUFFIX)
    n = 0
    while target.exists():
        n += 1
        target = legacy.with_name(f"{legacy.name}{_RETIRED_SUFFIX}.{n}")
    # The copies, then the database, then any -journal / -wal / -shm left beside it (a -journal only while another handle is in a
    # transaction, and it belongs with the file).
    moves = [(copy_path(legacy), copy_path(target)) for copy_path in (database_copy_path, database_older_copy_path)]
    moves += [
        (legacy.with_name(legacy.name + suffix), target.with_name(target.name + suffix))
        for suffix in ("", *dev_constants.DATABASE_SIDECAR_SUFFIXES)
    ]
    for source, destination in moves:
        if source == legacy or source.exists():
            source.replace(destination)  # atomic-write: ok -- a one-time rename of a finished database file (its copy and sidecars), not a write
