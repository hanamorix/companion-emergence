"""Read-only readers for a source persona dir — never mutate the source.

MemoryStore.__init__ ALTERs the table to add columns, so the pristine source
is read with a raw read-only sqlite connection instead.
"""
from __future__ import annotations

import json
import logging
import math
import sqlite3
from contextlib import closing
from pathlib import Path

from brain.health.integrity_retry import DATABASE_FAULTS
from brain.memory.hebbian import MAX_WEIGHT
from brain.memory.store import Memory, _coerce_utc
from brain.utils.sqlite_open import (
    CopyRows,
    DatabaseFile,
    RowTally,
    column_info,
    database_copy_path,
    database_file_state,
    decoded_text,
    mend_row,
    readable_rows,
    table_as_made,
)

logger = logging.getLogger(__name__)

# The columns of a source memory that the add-back takes over (the last access is set anew): what damage holds in any other is
# not looked at.
_ADDED = frozenset(
    {
        "id",
        "content",
        "memory_type",
        "domain",
        "emotions_json",
        "tags_json",
        "importance",
        "score",
        "created_at",
        "active",
        "metadata_json",
        "peak_emotion_intensity",
    }
)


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


def read_source_memories(
    source_dir: Path, *, unread: list[str] | None = None, tally: RowTally | None = None
) -> dict[str, Memory]:
    """Map id -> Memory for every row in the source memories.db.

    Tolerates older schemas missing state/content_snapshot/recall_count by
    defaulting those fields. Skips rows missing id/content/created_at.

    With ``unread`` (a damaged source: the add-back, #838 6.5) the rows are read one by one, what cannot be read or
    converted is left out, and ``unread`` gets one reason for each; a file of which no row can be read still raises.
    Without it any such fault raises. A damaged value in a row is treated as the salvage treats it (`sqlite_open.mend_row`),
    with the hourly copy beside the source; ``tally`` gets those rows. A table that is not as the app makes it gives
    nothing, and ``unread`` says so (`sqlite_open.table_as_made`, S235).
    """
    db = source_dir / "memories.db"
    if not _has_data(db):
        return {}
    conn = _ro_connect(db)
    try:
        if unread is not None:
            conn.text_factory = decoded_text
        info = column_info(conn, "memories")
        if unread is None:
            rows = conn.execute("SELECT * FROM memories").fetchall()
        elif info and not table_as_made(conn, "memories.db", "memories"):
            unread.append("the memories table is not as the app makes it")
            rows = []
        else:
            before = len(unread)
            rows = _readable_rows(conn, "memories", "*", unread)
            if unread[before:] and not rows:  # ``unread`` can already hold the link reader's faults
                raise sqlite3.DatabaseError(unread[before])  # nothing was read: not a yes that was carried out
    finally:
        conn.close()

    out: dict[str, Memory] = {}
    with closing(CopyRows(database_copy_path(db))) as hourly:
        for row in rows:
            values = {k: row[k] for k in info}
            if unread is not None:
                values = {k: value for k, value in values.items() if k in _ADDED}
                mended, damaged, key = mend_row("memories", info, values, hourly.row)
                if damaged:
                    logger.warning(
                        "add-back: memories, row %r, damaged value in %s: %s",
                        key,
                        ", ".join(damaged),
                        "left out" if mended is None else "replaced",
                    )
                    if tally is not None:
                        (tally.left_out if mended is None else tally.replaced).append(("memories", key))
                if mended is None:
                    continue
                values = mended
            try:
                memory = _memory_of(values)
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


def _readable_rows(conn: sqlite3.Connection, table: str, columns: str, unread: list[str]) -> list[sqlite3.Row]:
    """The rows of ``table`` that can be read (the salvage's reader, `sqlite_open.readable_rows`); every fault is noted in
    ``unread`` and none ends the reading."""
    return list(readable_rows(conn, table, lambda exc: unread.append(str(exc)), columns))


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

    With ``unread`` (as :func:`read_source_memories`) every edge that can be read is kept, past a fault; one with no usable
    weight is left out and the others are held to the link-weight range (#838 S27)."""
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
            rows = []
            if column_info(conn, "hebbian_edges") and not table_as_made(conn, "hebbian.db", "hebbian_edges"):
                unread.append("the links table is not as the app makes it")
            else:
                rows = _readable_rows(conn, "hebbian_edges", "memory_a, memory_b, weight", unread)
            for row in rows:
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
