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
from datetime import datetime
from pathlib import Path

from brain.utils.sqlite_open import open_store_connection, strict_wal_profile
from brain.works import Work

logger = logging.getLogger(__name__)

_SCHEMA_VERSION = 2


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

CREATE VIRTUAL TABLE IF NOT EXISTS works_fts USING fts5(
    id UNINDEXED,
    title,
    summary,
    content,
    tokenize='porter unicode61'
);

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
        """
        content_path = f"data/works/{work.id}.md"
        conn = self._connect()
        try:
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
        finally:
            conn.close()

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
