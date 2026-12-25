"""Once-per-process memories.db FTS5 health check (INC-3, spec §6c, S60-S62, S74).

Before this fix, `MemoryStore.__init__` ran the FTS5 integrity-check +
conditional rebuild backstop on EVERY open (`_boot_fts_backstop`, retired) —
including the ~15 concurrent per-turn/CLI opens against a live bridge's
`memories.db`, each one taking an implicit write transaction for a check that
only ever needs to happen once per process. Two bugs followed from running it
unconditionally: (1) a lock timeout ("database is locked") was caught by the
same `except sqlite3.DatabaseError` as real corruption and treated as
"rebuild the index" (S60); (2) every open paid the write-lock cost, widening
the window in which a per-turn store construction could stall behind a
concurrent writer (O16).

This module runs the check explicitly, at most once per process per resolved
database path, classifies the result, makes the FTS index anew only on real
damage, logs what it finds wrong and writes a row for an index made anew
(#838 spec 6.1, B76). The shared open calls it at a process's first open of
`memories.db`, before the integrity check, in every process (#838 spec 8.7;
whether it stays in every process is settled by the pre-ship measurement
A-56). The one other time it runs is after a failed save of a new memory
(`MemoryStore._mend_search_index`, on the store's own connection).

The damage looked for: a statement of the index or of its triggers that is not
the app's, FTS5's own check at rank 1, a count of indexed texts that differs,
and an index that has lost where its words are.

This module decides what a result means (classify, once-per-process, log, end
the transaction). The SQL that opens the connection and writes (the
checks, the mend, the schema-and-backfill) lives in `MemoryStore`
(`connect_for_fts_health`, `fts_*`): the store is the only writer of
memories.db, and `tests/unit/test_memories_db_single_writer.py` keeps it so.
What any search index takes (the comparison of statements, the drop) is in
`sqlite_open`.
"""

from __future__ import annotations

import logging
import sqlite3
import threading
from datetime import UTC, datetime
from pathlib import Path

from brain.health.anomaly import BrainAnomaly
from brain.health.integrity_retry import DATABASE_FAULTS
from brain.health.report import report_anomaly, report_io_fault
from brain.memory.store import MemoryStore
from brain.utils.sqlite_open import is_lock_error, search_index_lost_its_words

logger = logging.getLogger(__name__)

# Module-level, lock-guarded set of resolved db paths already checked in this
# process (stage-3 round-2 red-team m2: keyed by `Path(db_path).resolve()` so
# two different on-disk paths are each checked once, and the same path opened
# twice is checked only the first time — C37(a)/(f)).
_lock = threading.Lock()
_checked_paths: set[Path] = set()

# Outcomes that have the index made anew (S60, B76): real damage or a stale
# index, never a lock timeout.
_REBUILD_ON = {"damaged", "malformed", "count_mismatch", "changed_statement", "no_index_words"}


def _classify_error_message(msg: str) -> str:
    """Map a `DatabaseError` message to a health-check outcome.

    Spec §6c / S60 (the spec, which outranks 2-plan.md's own looser "any
    other DatabaseError" wording — orchestrator ruling 2026-09-27): only a
    genuine corruption signal may trigger a rebuild — the FTS5
    integrity-check itself reporting damage/corruption, or a "database disk
    image is malformed" error. A lock timeout ("database is locked"/"busy")
    is `could_not_check` per S60. Anything ELSE — an environmental or
    unexpected error this check didn't anticipate (permissions, I/O, "unable
    to open database file", a future SQLite error string not seen here) —
    is ALSO `could_not_check`, never corruption: rebuilding the FTS index in
    response to an error that has nothing to do with the FTS index's own
    integrity is the exact over-broad-`except sqlite3.DatabaseError`
    conflation this increment exists to fix, just for a different error
    family than the lock-timeout one S60 names explicitly. `could_not_check`
    is always safe to fall back to: it changes nothing and is retried at the
    next process start (S60)."""
    low = msg.lower()
    if "malformed" in low:
        return "malformed"
    if "corrupt" in low:
        return "damaged"
    return "could_not_check"


def _classify_error(exc: Exception) -> str:
    """Classify by SQLite's error code first, then by message text (#318).

    The wording drifts across SQLite versions — the same FTS5 shadow-table
    damage reads "vtable constructor failed: memories_fts" on 3.42 and
    "database disk image is malformed" on 3.47 — but the code doesn't:
    SQLITE_CORRUPT_VTAB is the FTS index itself reporting damage (a rebuild
    from `memories` can repair it), and any other SQLITE_CORRUPT is the
    malformed case. `sqlite_errorcode` is absent on an exception built by
    hand rather than raised by SQLite; the message is the fallback there.

    A ``UnicodeDecodeError`` is SQLite's error text quoting damaged bytes: malformed.
    """
    if isinstance(exc, UnicodeDecodeError):
        return "malformed"
    code = getattr(exc, "sqlite_errorcode", None)
    if code == sqlite3.SQLITE_CORRUPT_VTAB:
        return "damaged"
    if code is not None and code & 0xFF == sqlite3.SQLITE_CORRUPT:
        return "malformed"
    return _classify_error_message(str(exc))


def _end_txn(conn: sqlite3.Connection) -> None:
    """Commit (or roll back) unconditionally so no boot leaves a lock held
    against the other concurrent `memories.db` connections — the same
    guarantee the retired `_boot_fts_backstop` made on every branch,
    including `could_not_check` (HIST 0d301ae0; C37(b))."""
    if not conn.in_transaction:
        return
    try:
        conn.commit()
    except DATABASE_FAULTS:
        try:
            conn.rollback()
        except DATABASE_FAULTS:
            pass


def _create_and_backfill_fts(conn: sqlite3.Connection) -> tuple[str, str | None]:
    """A legacy persona: `memories` already has rows but `memories_fts`
    doesn't exist yet (this check now runs BEFORE the first `MemoryStore`
    open, so it can observe this state — the retired `_boot_fts_backstop`
    never could, since it ran after schema creation). Build the FTS schema
    (the same idempotent statements `MemoryStore.__init__` runs, through
    `MemoryStore.fts_create_schema_and_rebuild`, so the two can never drift) and backfill
    every existing row via `rebuild`, so this persona's pre-existing
    memories don't silently sit outside the FTS index for this process's
    whole lifetime (code-red-team pass 1, M2)."""
    try:
        MemoryStore.fts_create_schema_and_rebuild(conn)
    except DATABASE_FAULTS as exc:
        _end_txn(conn)
        msg = str(exc)
        return _classify_error(exc), msg
    _end_txn(conn)
    return "fts_missing_backfilled", None


def _classify_and_run(conn: sqlite3.Connection) -> tuple[str, str | None]:
    """Compare the index's statements, run the FTS5 integrity-check in its own
    short transaction, and classify the outcome (S60). Ends the transaction on
    every branch."""
    # before the integrity-check, which raises a plain SQL error over a changed column name
    try:
        as_made = MemoryStore.fts_is_the_app_s(conn)
    except DATABASE_FAULTS as exc:
        return _classify_error(exc), str(exc)
    if not as_made:
        return "changed_statement", None
    try:
        MemoryStore.fts_integrity_check(conn)
    except DATABASE_FAULTS as exc:
        msg = str(exc)
        low = msg.lower()
        if "no such table" in low:
            # Two distinct cases share this error text (stage-6 red-team
            # finding, code-red-team pass 1 M2): a brand-new persona (NO
            # schema at all yet — `memories` doesn't exist either, the
            # first MemoryStore open right after this check creates
            # everything) vs. a legacy persona whose `memories` table
            # already has rows but predates the `memories_fts` table (this
            # check now runs BEFORE the first store open, so — unlike the
            # retired `_boot_fts_backstop`, which ran AFTER schema creation
            # and so never saw this state — it can observe `memories_fts`
            # missing while `memories` is already populated). Only the
            # first case is a true no-op; the second must build the FTS
            # schema and backfill it now, or the persona's pre-existing
            # memories silently never enter the FTS index for this entire
            # process lifetime (the once-per-process flag would prevent any
            # later retry).
            mem_exists = (
                conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' AND name='memories'"
                ).fetchone()
                is not None
            )
            if not mem_exists:
                result, error = "no_schema", None
            else:
                result, error = _create_and_backfill_fts(conn)
        else:
            # A lock timeout, or any other non-corruption error, is
            # `could_not_check` — never corruption (S60; see
            # `_classify_error_message`'s docstring for why the catch-all
            # case is could_not_check, not "damaged").
            result, error = _classify_error(exc), msg
        _end_txn(conn)
        return result, error

    # integrity-check passed; compare `memories` against the FTS shadow
    # table's own row count (`_docsize`, not the external-content FTS table
    # itself — see the retired `_boot_fts_backstop` docstring for why).
    try:
        mem_rows, fts_rows = MemoryStore.fts_row_counts(conn)
        no_words = search_index_lost_its_words(conn, "memories_fts")
    except DATABASE_FAULTS as exc:
        _end_txn(conn)
        msg = str(exc)
        return _classify_error(exc), msg

    _end_txn(conn)
    if mem_rows != fts_rows:
        return "count_mismatch", None
    return ("no_index_words" if no_words else "healthy"), None


def run_fts_health_check_once(db_path: str | Path) -> None:
    """Run the FTS5 health check against `db_path` at most once per process.

    A second (or 21st) call for the same resolved path in this process is a
    no-op. A `could_not_check` (lock timeout) is retried at the next process
    start, not later in this one (S60) — the once-per-process flag is set here
    regardless of outcome.
    """
    resolved = Path(db_path).resolve()
    with _lock:
        if resolved in _checked_paths:
            return
        _checked_paths.add(resolved)

    # the path as given, so that this open and the store's report under one key through a linked folder
    conn = MemoryStore.connect_for_fts_health(db_path)
    try:
        check_and_mend_search_index(conn, db_path)
    finally:
        conn.close()


def check_and_mend_search_index(conn: sqlite3.Connection, db_path: str | Path) -> bool:
    """Check the search index on `conn`, which holds no open transaction, and make it anew when it is damaged. True when the
    check ran to its end and left no damage it found unmended, so that a save which failed is worth making once more; False
    when it could not be made (a held database) or what it found could not be mended."""
    resolved = Path(db_path).resolve()
    result, error = _classify_and_run(conn)
    if result in ("healthy", "no_schema"):
        return True
    # Memories without a single word read as an index that has lost its words: nothing is said until the mend shows which.
    if result != "no_index_words":
        logger.warning("memories_fts check of %s: %s (%s)", resolved, result, error)
    if result not in _REBUILD_ON:
        return result == "fts_missing_backfilled"  # else a held database: the check could not be made
    try:
        MemoryStore.fts_remake(conn)
    except DATABASE_FAULTS as exc:
        logger.warning("memories_fts check of %s: %s (%s)", resolved, "rebuild_failed", exc)
        if not is_lock_error(exc):  # a held database is a lock and no damage
            report_io_fault(resolved.parent, resolved, RuntimeError(f"the search index could not be rebuilt: {exc}"))
        return False
    if result == "no_index_words":
        if search_index_lost_its_words(conn, "memories_fts"):
            return True  # memories without a single word: nothing is left unmended
        logger.warning("memories_fts check of %s: %s (%s)", resolved, result, error)
    _report_rebuilt(resolved, result)
    return True


def _report_rebuilt(db_path: Path, result: str) -> None:
    """The row of a search index rebuilt from the memories (#838 spec 6.1)."""
    report_anomaly(
        db_path.parent,
        BrainAnomaly(
            timestamp=datetime.now(UTC),
            file=db_path.name,
            kind="schema_mismatch",
            action="reconstructed_from_memories",
            quarantine_path=None,
            likely_cause="unknown",
            detail=f"the search index was rebuilt from the memories ({result})",  # wording: owner, end of build
        ),
    )


def _reset_for_tests() -> None:
    """Test-only: clear the once-per-process checked-paths set so a test can
    force the check to run again against the same resolved path."""
    with _lock:
        _checked_paths.clear()
