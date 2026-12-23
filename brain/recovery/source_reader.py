"""Read-only readers for a source persona dir — never mutate the source.

MemoryStore.__init__ ALTERs the table to add columns, so the pristine source
is read with a raw read-only sqlite connection instead.
"""
from __future__ import annotations

import json
import math
import sqlite3
from pathlib import Path

from brain.health.integrity_retry import DATABASE_FAULTS
from brain.memory.hebbian import MAX_WEIGHT
from brain.memory.store import Memory, _coerce_utc
from brain.utils.sqlite_open import DatabaseFile, database_file_state


def _ro_connect(db: Path) -> sqlite3.Connection:
    # memdb-single-writer reader exception: a mode=ro open of a SOURCE persona's memories.db,
    # which must not be altered. It stays outside MemoryStore for now (owner ruling); the
    # scanner is tests/unit/test_memories_db_single_writer.py.
    conn = sqlite3.connect(f"file:{db.as_posix()}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def _has_data(db: Path) -> bool:
    """True when the source database has bytes to read; False when it was never filled. One that is empty or missing while its
    copy is there is damaged: it raises, is not connected to and nothing in the source is moved (#838 spec 8.5)."""
    state = database_file_state(db)
    if state is DatabaseFile.EMPTIED:
        raise sqlite3.DatabaseError(f"{db} is missing or empty while a copy of it exists")
    return state is DatabaseFile.PRESENT


def read_source_memories(source_dir: Path, *, unread: list[str] | None = None) -> dict[str, Memory]:
    """Map id -> Memory for every row in the source memories.db.

    Tolerates older schemas missing state/content_snapshot/recall_count by
    defaulting those fields. Skips rows missing id/content/created_at.

    With ``unread`` (a damaged source: the add-back, #838 6.5) the rows are read one by one, what cannot be read or
    converted is left out, and ``unread`` gets one reason for each; a file of which no row can be read still raises.
    Without it any such fault raises.
    """
    db = source_dir / "memories.db"
    if not _has_data(db):
        return {}
    conn = _ro_connect(db)
    try:
        cols = {r[1] for r in conn.execute("PRAGMA table_info(memories)")}
        if unread is None:
            rows = conn.execute("SELECT * FROM memories").fetchall()
        else:
            rows = _readable_rows(conn, unread)
    finally:
        conn.close()

    out: dict[str, Memory] = {}
    for row in rows:
        if unread is not None and not (isinstance(row["id"], str) and isinstance(row["content"], str)):
            unread.append("a memory whose id or text is no text")  # damage that changed its type
            continue
        try:
            memory = _memory_of({k: row[k] for k in cols})
        except (ValueError, TypeError) as exc:
            if unread is None:
                raise
            unread.append(str(exc))
            continue
        if memory is not None:
            out[memory.id] = memory
        elif unread is not None:
            unread.append("a memory with no id, text or time that reads")
    return out


def _readable_rows(conn: sqlite3.Connection, unread: list[str]) -> list[sqlite3.Row]:
    """Each row of the memories table that can be read, so that one damaged page or value loses only its own rows."""
    before = len(unread)
    keys: dict[int, None] = {}
    # both the table itself and whatever index SQLite would pick: a damaged page of one does not lose the other's rows
    for query in ("SELECT rowid FROM memories NOT INDEXED", "SELECT rowid FROM memories"):
        try:
            for row in conn.execute(query):
                keys[row[0]] = None
        except DATABASE_FAULTS as exc:
            unread.append(str(exc))
    rows: list[sqlite3.Row] = []
    for key in keys:
        try:
            rows.extend(conn.execute("SELECT * FROM memories WHERE rowid = ?", (key,)).fetchall())
        except DATABASE_FAULTS as exc:
            unread.append(str(exc))
    if len(unread) > before and not rows:  # ``unread`` can already hold the link reader's faults
        raise sqlite3.DatabaseError(unread[before])  # nothing was read: not a yes that was carried out
    return rows


def _memory_of(d: dict) -> Memory | None:
    mid, content, created = d.get("id"), d.get("content"), d.get("created_at")
    if not mid or not content or not created:
        return None
    try:
        created_at = _coerce_utc(created)
    except (ValueError, TypeError):
        return None
    last_accessed = None
    la = d.get("last_accessed_at")
    if isinstance(la, str) and la:
        try:
            last_accessed = _coerce_utc(la)
        except ValueError:
            last_accessed = None
    return Memory.from_stored_row(
        id=mid,
        content=content,
        memory_type=d.get("memory_type") or "conversation",
        domain=d.get("domain") or "us",
        created_at=created_at,
        emotions=_loads_dict(d.get("emotions_json")),
        tags=_loads_list(d.get("tags_json")),
        importance=float(d.get("importance") or 0.0),
        score=float(d.get("score") or 0.0),
        last_accessed_at=last_accessed,
        active=bool(d.get("active", 1)),
        metadata=_loads_dict(d.get("metadata_json")),
        state=d.get("state") or "active",
        content_snapshot=d.get("content_snapshot"),
        recall_count=float(d.get("recall_count") or 0.0),
        peak_emotion_intensity=float(d.get("peak_emotion_intensity") or 0.0),
    )


def read_source_edges(source_dir: Path, *, unread: list[str] | None = None) -> list[tuple[str, str, float]]:
    """Return (a, b, weight) for every edge in the source hebbian.db.

    With ``unread`` (as :func:`read_source_memories`) the edges read up to a fault are kept, one with no usable weight is left
    out and the others are held to the link-weight range (#838 S27)."""
    db = source_dir / "hebbian.db"
    if unread is None:
        if not _has_data(db):
            return []
        conn = _ro_connect(db)
        try:
            rows = conn.execute(
                "SELECT memory_a, memory_b, weight FROM hebbian_edges"
            ).fetchall()
        finally:
            conn.close()
        return [(r["memory_a"], r["memory_b"], float(r["weight"])) for r in rows]

    edges: list[tuple[str, str, float]] = []
    try:
        if not _has_data(db):
            return []
        conn = _ro_connect(db)
        try:
            for row in conn.execute("SELECT memory_a, memory_b, weight FROM hebbian_edges"):
                try:
                    weight = float(row["weight"])
                except (ValueError, TypeError) as exc:
                    unread.append(str(exc))
                    continue
                if math.isfinite(weight):
                    edges.append((row["memory_a"], row["memory_b"], min(max(weight, 0.0), MAX_WEIGHT)))
                else:
                    unread.append("a link weight that is no number")
        finally:
            conn.close()
    except DATABASE_FAULTS as exc:
        unread.append(str(exc))
    return edges


def _loads_dict(raw: str | None) -> dict:
    if not raw:
        return {}
    try:
        v = json.loads(raw)
        return v if isinstance(v, dict) else {}
    except json.JSONDecodeError:
        return {}


def _loads_list(raw: str | None) -> list:
    if not raw:
        return []
    try:
        v = json.loads(raw)
        return v if isinstance(v, list) else []
    except json.JSONDecodeError:
        return []
