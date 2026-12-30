"""SoulStore — SQLite-backed persistence for Crystallization records.

Opens through the shared helper in brain/utils/sqlite_open.py (PRAGMA
integrity_check, WAL, busy_timeout); `_finish_open` sets the Row factory and
creates the schema.
Soul crystallizations are permanent — the only mutation is marking revoked,
which sets revoked_at + revoked_reason but keeps the row in the DB (soft delete).
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING

from brain.soul.crystallization import Crystallization
from brain.utils.sqlite_open import open_store_connection

if TYPE_CHECKING:
    from brain.health.json_io import DryRunReads


@dataclass
class VoiceEvolution:
    """An accepted voice-template edit, recorded for posterity.

    `accepted_at` is an ISO-8601 timestamp string (UTC). `evidence` is a list
    of opaque source identifiers (dream ids, crystallization ids, tone-shift
    ids) that motivated the edit. `audit_id` links back to the initiate
    audit row. `user_modified` distinguishes edits the user re-wrote before
    accepting from edits accepted verbatim.
    """

    id: str
    accepted_at: str
    diff: str
    old_text: str
    new_text: str
    rationale: str
    evidence: list[str]
    audit_id: str
    user_modified: bool


_SCHEMA = """
CREATE TABLE IF NOT EXISTS crystallizations (
    id              TEXT PRIMARY KEY,
    moment          TEXT NOT NULL,
    love_type       TEXT NOT NULL,
    why_it_matters  TEXT NOT NULL,
    who_or_what     TEXT NOT NULL DEFAULT '',
    resonance       INTEGER NOT NULL DEFAULT 8,
    crystallized_at TEXT NOT NULL,
    permanent       INTEGER NOT NULL DEFAULT 1,
    revoked_at      TEXT,
    revoked_reason  TEXT NOT NULL DEFAULT ''
);

CREATE INDEX IF NOT EXISTS idx_crystal_revoked ON crystallizations(revoked_at);
CREATE INDEX IF NOT EXISTS idx_crystal_created ON crystallizations(crystallized_at);
"""


class SoulStore:
    """SQLite-backed store for Crystallization records.

    Pass `":memory:"` as db_path for in-memory databases (used in tests).
    Any filesystem path creates or opens a persistent database.

    Opens with PRAGMA integrity_check on init (always on, no opt-out), through
    the shared helper in brain/utils/sqlite_open.py: raises BrainIntegrityError
    if the database is corrupt.
    """

    @classmethod
    def layout_setup(cls, db_path: str | Path) -> Callable[[sqlite3.Connection], None]:
        """Every table of this store's database, the lazy ones too, made on a connection that is not a store's (#838 S235)."""
        store = cls.__new__(cls)

        def setup(conn: sqlite3.Connection) -> None:
            store._finish_open(conn)
            store._ensure_voice_evolution_table()
            store._ensure_sources_table()

        return setup

    def __init__(self, db_path: str | Path, *, dry_reads: DryRunReads | None = None) -> None:
        self._db_path = str(db_path)
        # The integrity check is always on (no opt-out). The open sequence
        # (check, WAL, busy_timeout) is shared: see brain.utils.sqlite_open.
        # Soul crystallizations are durable and accessed concurrently (review
        # path, autonomous soul acceptance, chat tools), hence WAL.
        self._conn: sqlite3.Connection = open_store_connection(
            self._db_path,
            caller="SoulStore",
            integrity_check=True,
            setup=self._finish_open,
            dry_reads=dry_reads,  # a `--dry-run` command's collector
        )

    def _finish_open(self, conn: sqlite3.Connection) -> None:
        self._conn = conn
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(_SCHEMA)
        self._conn.commit()

    def close(self) -> None:
        """Close the underlying connection. Safe to call multiple times."""
        self._conn.close()

    def create(self, c: Crystallization) -> None:
        """Insert a crystallization. Raises on duplicate id."""
        self._conn.execute(
            """
            INSERT INTO crystallizations (
                id, moment, love_type, why_it_matters, who_or_what,
                resonance, crystallized_at, permanent, revoked_at, revoked_reason
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                c.id,
                c.moment,
                c.love_type,
                c.why_it_matters,
                c.who_or_what,
                c.resonance,
                c.crystallized_at.isoformat(),
                1 if c.permanent else 0,
                c.revoked_at.isoformat() if c.revoked_at else None,
                c.revoked_reason,
            ),
        )
        self._conn.commit()

    def get(self, id: str) -> Crystallization | None:
        """Return the Crystallization with the given id, or None."""
        row = self._conn.execute("SELECT * FROM crystallizations WHERE id = ?", (id,)).fetchone()
        return _row_to_crystal(row) if row else None

    def list_active(self) -> list[Crystallization]:
        """Return active crystallizations (not revoked), oldest-first."""
        rows = self._conn.execute(
            "SELECT * FROM crystallizations WHERE revoked_at IS NULL ORDER BY crystallized_at ASC"
        ).fetchall()
        return [_row_to_crystal(row) for row in rows]

    def list_active_page(
        self, *, offset: int, limit: int, love_type: str | None = None, after: str | None = None
    ) -> list[Crystallization]:
        """One page of active crystallizations, newest first (#596).

        The order is total — ``crystallized_at`` then ``id``, both descending —
        so walking ``offset`` reaches every row exactly once even when many
        share a timestamp. ``list_active()`` keeps its own oldest-first order.
        ``love_type`` narrows the page to one type.

        ``after`` is a cursor (#734): the id of the last item of the previous
        page. The page starts strictly after that row in the order, compared on
        its stored values, so items added or revoked between calls can't shift
        it; the row may itself be revoked since. ``offset`` is ignored with it.
        """
        where, params = _after_where(*_active_where(love_type), after)
        rows = self._conn.execute(
            f"SELECT * FROM crystallizations WHERE {where} "
            "ORDER BY crystallized_at DESC, id DESC LIMIT ? OFFSET ?",
            (*params, limit, 0 if after is not None else offset),
        ).fetchall()
        return [_row_to_crystal(row) for row in rows]

    def active_love_type_counts(self) -> dict[str, int]:
        """Number of active crystallizations per love type."""
        rows = self._conn.execute(
            "SELECT love_type, COUNT(*) FROM crystallizations "
            "WHERE revoked_at IS NULL GROUP BY love_type ORDER BY love_type"
        ).fetchall()
        return {row[0]: int(row[1]) for row in rows}

    def list_revoked(self) -> list[Crystallization]:
        """Return revoked crystallizations, most-recently-revoked first."""
        rows = self._conn.execute(
            "SELECT * FROM crystallizations WHERE revoked_at IS NOT NULL ORDER BY revoked_at DESC"
        ).fetchall()
        return [_row_to_crystal(row) for row in rows]

    def mark_revoked(self, id: str, reason: str) -> Crystallization | None:
        """Move a crystallization to revoked state (soft delete).

        Sets revoked_at = now UTC, revoked_reason = reason.
        Returns the updated Crystallization, or None if id not found.
        """
        existing = self.get(id)
        if existing is None:
            return None

        now_iso = datetime.now(UTC).isoformat()
        self._conn.execute(
            "UPDATE crystallizations SET revoked_at = ?, revoked_reason = ? WHERE id = ?",
            (now_iso, reason, id),
        )
        self._conn.commit()
        return self.get(id)

    def count(self, love_type: str | None = None, *, after: str | None = None) -> int:
        """Return count of active (non-revoked) crystallizations, optionally of one type,
        and with ``after`` only those older than that row in the page order (#734)."""
        where, params = _after_where(*_active_where(love_type), after)
        return int(
            self._conn.execute(
                f"SELECT COUNT(*) FROM crystallizations WHERE {where}", params
            ).fetchone()[0]
        )

    def link_source_memory(self, crystallization_id: str, memory_id: str) -> None:
        """Record that a crystallization was made about an existing memory (#371).

        The side table is created here, lazily and only by this writer (mirrors
        ``_ensure_voice_evolution_table``), so no code that merely opens a SoulStore writes
        anything new. ``CREATE TABLE IF NOT EXISTS`` + ``INSERT OR IGNORE`` make two
        concurrent first-time linkers and a repeated link harmless.
        """
        self._ensure_sources_table()
        self._conn.execute(
            "INSERT OR IGNORE INTO crystallization_sources (crystallization_id, memory_id, linked_at) "
            "VALUES (?, ?, ?)",
            (crystallization_id, memory_id, datetime.now(UTC).isoformat()),
        )
        self._conn.commit()

    def _ensure_sources_table(self) -> None:
        """Create the crystallization_sources side table lazily on first use."""
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS crystallization_sources (
                crystallization_id TEXT NOT NULL,
                memory_id          TEXT NOT NULL,
                linked_at          TEXT NOT NULL,
                PRIMARY KEY (crystallization_id, memory_id)
            )
            """
        )

    def list_active_source_memory_ids(self) -> list[str]:
        """Memory ids linked to a non-revoked crystallization, sorted by id (#371).

        Read-only by design: a database that never had a link has no side table and this
        returns [] without creating one.
        """
        exists = self._conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'crystallization_sources'"
        ).fetchone()
        if exists is None:
            return []
        rows = self._conn.execute(
            "SELECT DISTINCT s.memory_id FROM crystallization_sources s "
            "JOIN crystallizations c ON c.id = s.crystallization_id "
            "WHERE c.revoked_at IS NULL ORDER BY s.memory_id"
        ).fetchall()
        return [str(r[0]) for r in rows]

    def _ensure_voice_evolution_table(self) -> None:
        """Create the voice_evolution table lazily on first use."""
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS voice_evolution (
                id              TEXT PRIMARY KEY,
                accepted_at     TEXT NOT NULL,
                diff            TEXT NOT NULL,
                old_text        TEXT NOT NULL,
                new_text        TEXT NOT NULL,
                rationale       TEXT NOT NULL,
                evidence_json   TEXT NOT NULL,
                audit_id        TEXT NOT NULL,
                user_modified   INTEGER NOT NULL
            )
            """
        )
        self._conn.commit()

    def save_voice_evolution(self, ev: VoiceEvolution) -> None:
        """Persist a voice_evolution record. Idempotent on id (INSERT OR REPLACE)."""
        self._ensure_voice_evolution_table()
        self._conn.execute(
            """
            INSERT OR REPLACE INTO voice_evolution
                (id, accepted_at, diff, old_text, new_text, rationale,
                 evidence_json, audit_id, user_modified)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                ev.id,
                ev.accepted_at,
                ev.diff,
                ev.old_text,
                ev.new_text,
                ev.rationale,
                json.dumps(ev.evidence),
                ev.audit_id,
                1 if ev.user_modified else 0,
            ),
        )
        self._conn.commit()

    def list_voice_evolution(self) -> list[VoiceEvolution]:
        """Return all voice_evolution records, oldest accepted_at first."""
        self._ensure_voice_evolution_table()
        rows = self._conn.execute(
            """
            SELECT id, accepted_at, diff, old_text, new_text,
                   rationale, evidence_json, audit_id, user_modified
            FROM voice_evolution
            ORDER BY accepted_at ASC
            """
        ).fetchall()
        return [
            VoiceEvolution(
                id=r[0],
                accepted_at=r[1],
                diff=r[2],
                old_text=r[3],
                new_text=r[4],
                rationale=r[5],
                evidence=json.loads(r[6]) if r[6] else [],
                audit_id=r[7],
                user_modified=bool(r[8]),
            )
            for r in rows
        ]

    def __enter__(self) -> SoulStore:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


def _active_where(love_type: str | None) -> tuple[str, tuple[str, ...]]:
    """WHERE clause + params for active rows, optionally of one love type."""
    if love_type is None:
        return "revoked_at IS NULL", ()
    return "revoked_at IS NULL AND love_type = ?", (love_type,)


def _after_where(where: str, params: tuple[str, ...], after: str | None) -> tuple[str, tuple[str, ...]]:
    """Narrow ``where`` to the rows strictly after the row ``after`` in the newest-first order (#734).

    Compared on the row's stored values in SQL, so how a timestamp was written never matters.
    """
    if after is None:
        return where, params
    return (
        f"{where} AND (crystallized_at, id) < (SELECT crystallized_at, id FROM crystallizations WHERE id = ?)",
        (*params, after),
    )


def _row_to_crystal(row: sqlite3.Row) -> Crystallization:
    """Materialise a sqlite row into a Crystallization dataclass."""
    from brain.soul.crystallization import _coerce_utc

    crystallized_at = _coerce_utc(row["crystallized_at"])
    revoked_at = _coerce_utc(row["revoked_at"]) if row["revoked_at"] else None

    return Crystallization(
        id=row["id"],
        moment=row["moment"],
        love_type=row["love_type"],
        why_it_matters=row["why_it_matters"],
        crystallized_at=crystallized_at,
        who_or_what=row["who_or_what"] or "",
        resonance=int(row["resonance"]),
        permanent=bool(row["permanent"]),
        revoked_at=revoked_at,
        revoked_reason=row["revoked_reason"] or "",
    )
