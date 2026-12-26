"""brain.works.store — SQLite index for the works portfolio.

FENCED (v0.0.30): a tool surface with no autonomous writer/reader/feed —
kept available but intentionally not wired into the emotional/memory loops
(pre-Maker). See docs/maturity-manifest.md.

Conventions:
- Open per-call (no long-lived connection that crosses threads), through the
  shared helper in brain/utils/sqlite_open.py with its strict-WAL profile and
  no integrity check.
- WAL mode for concurrent readers + single writer (a failing WAL pragma
  raises here, unlike the other stores).
- Schema versioning via PRAGMA user_version.

The store is the index; the canonical content lives in markdown files
under persona/<name>/data/works/<id>.md (see brain.works.storage).
The store transaction is atomic internally; callers that also write markdown
must roll back the index row if the file write fails.

FTS5 virtual table (works_fts) powers search by title + summary +
content. Memory store uses LIKE-based search; works establishes the
FTS5 pattern as the project's first FTS user. Future memory work may
backport.
"""

from __future__ import annotations

import logging
import sqlite3
from contextlib import closing
from datetime import UTC, datetime
from functools import partial
from pathlib import Path

from brain.health import damage_note
from brain.health.anomaly import BrainAnomaly
from brain.health.integrity_retry import DATABASE_FAULTS
from brain.health.report import report_anomaly
from brain.utils.sqlite_open import (
    check_as_at_a_first_open,
    drop_search_index,
    hand_over_a_search_index,
    is_not_the_files_fault,
    mend_search_index,
    mend_transaction,
    open_store_connection,
    save_past_a_damaged_index,
    search_index_is_the_app_s,
    search_index_lost_its_words,
    strict_wal_profile,
)
from brain.works import Work

logger = logging.getLogger(__name__)

_SCHEMA_VERSION = 2

SEARCH_TABLE = """CREATE VIRTUAL TABLE IF NOT EXISTS works_fts USING fts5(
    id UNINDEXED,
    title,
    summary,
    content,
    tokenize='porter unicode61'
);"""
SEARCH_NAMES = ("works_fts",)
# The write a save makes into the search index, for the trial that is rolled back (#838 B89).
FTS_TRIAL_WRITE = "INSERT INTO works_fts (id, title, summary, content) VALUES ('trial', 'trial', 'trial', 'trial')"

_SCHEMA_SQL = f"""
CREATE TABLE IF NOT EXISTS works (
    id             TEXT PRIMARY KEY,
    title          TEXT NOT NULL,
    type           TEXT NOT NULL,
    created_at     TEXT NOT NULL,
    session_id     TEXT,
    content_path   TEXT NOT NULL,
    word_count     INTEGER NOT NULL,
    summary        TEXT,
    disposition    TEXT NOT NULL DEFAULT 'private',
    private_reason TEXT,
    origin         TEXT NOT NULL DEFAULT 'tool',
    charge_sources TEXT,
    shared_at      TEXT
);

CREATE INDEX IF NOT EXISTS idx_works_created_at ON works(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_works_type       ON works(type);

{SEARCH_TABLE}

PRAGMA user_version = {_SCHEMA_VERSION};
"""


# v1 → v2: the Maker un-fences the store and adds disposition/provenance.
# The repo convention is CREATE IF NOT EXISTS + PRAGMA user_version with no
# ALTER migrations; this is the first ALTER migration. Each ADD COLUMN is
# guarded against re-application (PRAGMA table_info), so the migration is
# idempotent and safe to run on a fresh v2 db or an already-migrated one.
_MIGRATIONS_V2 = [
    "ALTER TABLE works ADD COLUMN disposition TEXT NOT NULL DEFAULT 'private'",
    "ALTER TABLE works ADD COLUMN private_reason TEXT",
    "ALTER TABLE works ADD COLUMN origin TEXT NOT NULL DEFAULT 'tool'",
    "ALTER TABLE works ADD COLUMN charge_sources TEXT",
    "ALTER TABLE works ADD COLUMN shared_at TEXT",
]
# The columns an older file lacks until the store opens it, each with the statement that adds it (the salvage reads them too,
# #838 S235).
ADDED_COLUMNS = {statement.split("ADD COLUMN ")[1].split()[0]: statement for statement in _MIGRATIONS_V2}


def _migrate(conn: sqlite3.Connection) -> None:
    """Bring an existing v1 db up to v2 by adding the new columns.

    Column-presence driven rather than user_version driven: the idempotent
    ``executescript(_SCHEMA_SQL)`` that precedes this call already bumps
    ``PRAGMA user_version`` to 2 (it runs unconditionally), so a v1 table would
    look "already v2" by version alone. Instead we read the actual columns: any
    of the five that is missing gets ADDed. A fresh v2 db (born with all five)
    no-ops; a v1 db gains exactly the absent columns. Idempotent.
    """
    existing = {r[1] for r in conn.execute("PRAGMA table_info(works)")}
    if not existing:
        return  # no works table yet (shouldn't happen post-executescript)
    for column, statement in ADDED_COLUMNS.items():
        if column not in existing:
            conn.execute(statement)
    conn.execute(f"PRAGMA user_version = {_SCHEMA_VERSION}")
    conn.commit()


def _works_setup(conn: sqlite3.Connection) -> None:
    """The works tail of an open: rows by name, foreign keys on."""
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")


def check_and_mend_search_index(conn: sqlite3.Connection, db_path: str | Path) -> bool | None:
    """The check of the search index of ``works.db`` on ``conn``, which holds no open transaction, and its mend, after the
    file's integrity check has passed (#838 B76) or ended in SQLite's plain error (B89). True when no damage it found is left
    unmended; False when the index could not be read or mended; None when a fault from outside stopped it."""
    db_path = Path(db_path)
    try:
        if not fts_is_the_app_s(conn):
            found = "changed_statement"
        elif search_index_lost_its_words(conn, "works_fts"):
            found = "no_index_words"
        else:
            return True
    except DATABASE_FAULTS as exc:
        logger.warning("works_fts check of %s: could_not_check (%s)", db_path, exc)
        return None if is_not_the_files_fault(exc) else False
    report = partial(_report_remade, db_path, found)
    return mend_search_index(logger, conn, db_path, "works_fts", found, None, remake_search_index, report)


def fts_is_the_app_s(conn: sqlite3.Connection) -> bool:
    """False when a statement of the search index is not the one the app makes."""
    return search_index_is_the_app_s(conn, _SCHEMA_SQL, SEARCH_NAMES)


def fts_drop(conn: sqlite3.Connection) -> None:
    """Drop the search index; a statement or table of it that damage made unloadable raises."""
    drop_search_index(conn, SEARCH_NAMES)


def remake_search_index(conn: sqlite3.Connection) -> None:
    """Make the search index of ``works.db`` anew around its own texts, the only copy of some of them: committed only when the
    new index passes and holds as many texts as were read. A text that cannot be read or written back raises, and what was
    there stays."""
    with mend_transaction(conn):
        # A plain read, which raises over a row it cannot read, inside the transaction, so that no work saved in between is
        # lost. Each row keeps its `rowid`; the column `id` of that table reads NULL when its statement lost its PRIMARY KEY.
        texts = conn.execute("SELECT rowid, c0, c1, c2, c3 FROM works_fts_content").fetchall()
        fts_drop(conn)
        conn.execute(SEARCH_TABLE)
        conn.executemany("INSERT INTO works_fts (rowid, id, title, summary, content) VALUES (?, ?, ?, ?, ?)", texts)
        conn.execute("INSERT INTO works_fts(works_fts) VALUES('integrity-check')")
        written = conn.execute("SELECT COUNT(*) FROM works_fts_content").fetchone()[0]
        if written != len(texts) or not fts_is_the_app_s(conn):
            raise sqlite3.DatabaseError("the search index is damaged, and the new one the app made does not pass its check")


def _report_remade(db_path: Path, found: str) -> None:
    """The row of a search index of ``works.db`` made anew (#838 spec 6.1, B76). It raises no alarm."""
    persona_dir = damage_note.persona_dir_of(db_path)
    report_anomaly(
        persona_dir,
        BrainAnomaly(
            timestamp=datetime.now(UTC),
            file=damage_note.relative_name(persona_dir, db_path),
            kind="schema_mismatch",
            action="indexes_rebuilt",
            quarantine_path=None,
            likely_cause="unknown",
            detail=f"the search index was rebuilt ({found})",
        ),
    )


class WorksStore:
    """SQLite index over works.

    Use as a transient object: construct, call methods, drop. Each method
    opens a fresh sqlite3 connection so handles never cross threads.

    M-3: schema init runs once per (process, db_path). Subsequent
    WorksStore(same_path) instances skip the CREATE IF NOT EXISTS dance,
    so the hot-path (per-tool-call) is just a connect + query.
    """

    _INITIALISED_PATHS: set[str] = set()

    def __init__(self, db_path: Path | str) -> None:
        self._path = Path(db_path)
        self._raw: list[sqlite3.Connection] = []  # handed out by `_conn`, closed by `close()`
        self._path.parent.mkdir(parents=True, exist_ok=True)
        key = str(self._path.resolve())
        if key not in self._INITIALISED_PATHS:
            conn = self._connect()
            # `with conn:` commits or rolls back but never closes, and a dropped
            # connection is only closed by the cycle collector, holding the file
            # until then; so close it on every path, failed first-init too (#496).
            with closing(conn), conn:
                conn.executescript(_SCHEMA_SQL)
                conn.commit()
                # First ALTER migration in the repo. Runs right after the
                # idempotent CREATE IF NOT EXISTS: a fresh db is already v2 and
                # this no-ops; an existing v1 db gets the five columns added.
                _migrate(conn)
            self._INITIALISED_PATHS.add(key)

    def _connect(self) -> sqlite3.Connection:
        return open_store_connection(
            self._path,
            caller="WorksStore",
            integrity_check=False,
            profile=strict_wal_profile(),
            setup=_works_setup,
        )

    @property
    def _conn(self) -> sqlite3.Connection:
        """A fresh connection for ad-hoc raw reads (e.g. PRAGMA table_info).

        The store opens per-call by design; this property hands back a new
        connection each access so callers needing a raw handle don't reach into
        the per-method connection lifecycle. The store keeps each one and
        ``close()`` closes them, so a caller that closes the store closes these.
        """
        conn = self._connect()
        self._raw.append(conn)
        return conn

    def close(self) -> None:
        """Close the raw connections ``_conn`` handed out.

        Each method opens and closes its own connection, so these are the only
        ones the store can still hold. Safe to call more than once.
        """
        while self._raw:
            self._raw.pop().close()

    def schema_version(self) -> int:
        with closing(self._connect()) as conn:
            row = conn.execute("PRAGMA user_version").fetchone()
            return int(row[0]) if row else 0

    # ----- writes -----

    def insert(self, work: Work, *, content: str) -> bool:
        """Insert a work + index its content for FTS. Idempotent on id.

        Returns True when a new row was inserted, False when the work id was
        already present. Duplicate ids must not rewrite the markdown sidecar
        with different metadata.

        Wrapped in BEGIN IMMEDIATE so:
          - The SELECT-then-INSERT compound op is serialized (writers can't
            both observe "row absent" and both insert).
          - If either INSERT raises mid-tx, the rollback is total — works
            and works_fts stay in sync (no orphan row in either table).

        A save that fails as over a damaged search index is tried once more after `_mend_search_index`.
        """
        content_path = f"data/works/{work.id}.md"
        conn = self._connect()

        def save() -> bool:
            conn.execute("BEGIN IMMEDIATE")
            try:
                cur = conn.execute("SELECT 1 FROM works WHERE id = ?", (work.id,))
                if cur.fetchone() is not None:
                    conn.execute("ROLLBACK")
                    return False  # idempotent duplicate
                conn.execute(
                    """
                    INSERT INTO works
                      (id, title, type, created_at, session_id,
                       content_path, word_count, summary,
                       disposition, private_reason, origin,
                       charge_sources, shared_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        work.id,
                        work.title,
                        work.type,
                        work.created_at.isoformat(),
                        work.session_id,
                        content_path,
                        work.word_count,
                        work.summary,
                        work.disposition,
                        work.private_reason,
                        work.origin,
                        work.charge_sources,
                        work.shared_at,
                    ),
                )
                conn.execute(
                    "INSERT INTO works_fts (id, title, summary, content) VALUES (?, ?, ?, ?)",
                    (work.id, work.title, work.summary or "", content),
                )
                conn.execute("COMMIT")
                return True
            except Exception:
                # Roll back the entire transaction so neither table has
                # the row. The default sqlite3 connection __exit__ does
                # roll back on exception, but explicit ROLLBACK before
                # close makes the contract obvious and works regardless
                # of how the connection is later disposed.
                try:
                    conn.execute("ROLLBACK")
                except sqlite3.Error:
                    pass
                raise

        try:
            return save_past_a_damaged_index(conn, save, partial(self._mend_search_index, conn))
        finally:
            conn.close()

    def _mend_search_index(self, conn: sqlite3.Connection) -> bool:
        """What the first open of ``works.db`` does, in the same order, when the save of a new work failed as it does over a
        damaged index (#838 B76, B86): the integrity check included, so damage to the file goes to the repair and stops the app
        here as at an open; then the search index, checked and mended on ``conn``. True when no damage found is left unmended.
        An index that is left unmended is asked about once more, and a file that cannot be saved into goes to the repair (B89).

        Accepted (P4):
        - only the save of a new work mends: a delete, a search and the merge of the old file (`brain/works/location.py`) do
          not, and a mend that met a held database is not made again in this process until a save fails;
        - an index whose name (or an own table's) changed letter case in its statement cannot be dropped: the mend fails and is
          reported, and nothing fails from it (B89, issue 973);
        - a repair that finishes between this save's connect and the check here would leave the second save in the file kept
          aside (a repair first ends every process it knows of, so this takes one it does not, such as a command whose run
          record could not be written)."""
        if not check_as_at_a_first_open(self._path, "WorksStore"):
            return False
        if check_and_mend_search_index(conn, self._path):
            return True
        hand_over_a_search_index(self._path, "WorksStore")
        return False

    def delete(self, work_id: str) -> None:
        """Delete a work index row and its FTS row.

        Used by save_work to roll back the SQLite index if the markdown sidecar
        write fails after a successful insert.
        """
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute("DELETE FROM works_fts WHERE id = ?", (work_id,))
            conn.execute("DELETE FROM works WHERE id = ?", (work_id,))
            conn.execute("COMMIT")
        except Exception:
            try:
                conn.execute("ROLLBACK")
            except sqlite3.Error:
                pass
            raise
        finally:
            conn.close()

    # ----- reads -----

    def get(self, work_id: str) -> Work | None:
        with closing(self._connect()) as conn:
            try:
                row = conn.execute("SELECT * FROM works WHERE id = ?", (work_id,)).fetchone()
            except sqlite3.OperationalError as exc:
                # Audit 2026-05-07 P3-5: corrupt DB / partial WAL /
                # schema mismatch is operationally distinct from
                # "no work with that id." Log loudly + still return
                # None so the chat path stays graceful, but operators
                # tailing the log + future health-anomaly readers can
                # spot a real data-integrity problem.
                logger.warning("WorksStore.get operational error for id=%s: %s", work_id, exc)
                return None
            return _row_to_work(row) if row else None

    def saved_page(self, work_id: str) -> tuple[Work, str] | None:
        """The row of one work and the full text saved for it, what its page is written from anew (#838 3.10). None when
        there is no row or no saved text. Unlike :meth:`get`, a database that cannot be asked raises."""
        with closing(self._connect()) as conn:
            row = conn.execute("SELECT * FROM works WHERE id = ?", (work_id,)).fetchone()
            text = conn.execute("SELECT content FROM works_fts WHERE id = ?", (work_id,)).fetchone()
        if row is None or text is None or not text[0]:
            return None
        return _row_to_work(row), text[0]

    def list_recent(self, *, limit: int = 20, type: str | None = None) -> list[Work]:
        sql = "SELECT * FROM works"
        params: list[object] = []
        if type is not None:
            sql += " WHERE type = ?"
            params.append(type)
        sql += " ORDER BY created_at DESC LIMIT ?"
        params.append(int(limit))
        with closing(self._connect()) as conn:
            try:
                rows = conn.execute(sql, params).fetchall()
            except sqlite3.OperationalError as exc:
                # Audit 2026-05-07 P3-5: log + return empty rather
                # than silent. Same posture as get() / search().
                logger.warning("WorksStore.list_recent operational error: %s", exc)
                return []
            return [_row_to_work(r) for r in rows]

    def search(self, query: str, *, limit: int = 20, type: str | None = None) -> list[Work]:
        if not query.strip():
            return []
        sql = """
        SELECT works.* FROM works
        JOIN works_fts ON works.id = works_fts.id
        WHERE works_fts MATCH ?
        """
        params: list[object] = [query]
        if type is not None:
            sql += " AND works.type = ?"
            params.append(type)
        sql += " ORDER BY works.created_at DESC LIMIT ?"
        params.append(int(limit))
        with closing(self._connect()) as conn:
            try:
                rows = conn.execute(sql, params).fetchall()
            except sqlite3.OperationalError as exc:
                # Audit 2026-05-07 P3-5: malformed FTS5 query is the
                # common case (user-typed query). Distinguish it from
                # a real DB problem in the log: the FTS5 messages
                # mention 'syntax' / 'fts5'. Both still return empty
                # to keep chat graceful.
                msg = str(exc).lower()
                if "fts5" in msg or "syntax" in msg or "malformed" in msg:
                    logger.debug("WorksStore.search FTS5 syntax: %s", exc)
                else:
                    logger.warning(
                        "WorksStore.search operational error (likely "
                        "data-integrity, not user input): %s",
                        exc,
                    )
                return []
            return [_row_to_work(r) for r in rows]


def _row_to_work(row: sqlite3.Row) -> Work:
    keys = row.keys()
    return Work(
        id=row["id"],
        title=row["title"],
        type=row["type"],
        created_at=datetime.fromisoformat(row["created_at"]),
        session_id=row["session_id"],
        word_count=int(row["word_count"]),
        summary=row["summary"],
        disposition=row["disposition"] if "disposition" in keys else "private",
        private_reason=row["private_reason"] if "private_reason" in keys else None,
        origin=row["origin"] if "origin" in keys else "tool",
        charge_sources=row["charge_sources"] if "charge_sources" in keys else None,
        shared_at=row["shared_at"] if "shared_at" in keys else None,
    )
