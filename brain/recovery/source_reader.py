"""Read-only readers for a source persona dir — never mutate the source.

MemoryStore.__init__ ALTERs the table to add columns, so the pristine source
is read with a raw read-only sqlite connection instead.
"""
from __future__ import annotations

import json
import logging
import math
import sqlite3
from collections.abc import Callable
from contextlib import closing
from pathlib import Path

from brain.health.integrity_retry import DATABASE_FAULTS
from brain.memory.hebbian import MAX_WEIGHT
from brain.memory.store import Memory, _coerce_utc
from brain.utils.sqlite_open import (
    _MEMORY_STATES,
    CopyRows,
    DatabaseFile,
    PrivateTextConnection,
    RowTally,
    column_info,
    database_copy_path,
    database_file_state,
    decoded_text,
    is_not_the_files_fault,
    mend_row,
    open_copy_source,
    readable_rows,
    state_without_word,
    table_as_made,
    untouched_uri_options,
)

logger = logging.getLogger(__name__)

# The columns of a source memory that the add-back takes over (the last access is set anew): what damage holds in any other is
# not looked at. Not taken over: the search vector and the cluster, each with its model (their own jobs make them anew),
# ``protected`` (nothing reads it), the last access of a memory and of a link (set to the time of the add-back, so a returned
# one is judged as newer, never as weaker) and the other tables of ``memories.db`` (#838 S26, S247). Accepted edge (P4): a
# faded memory whose snapshot the file no longer has comes back without its full text.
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
        "state",
        "content_snapshot",
        "recall_count",
    }
)


def _ro_connect(db: Path) -> sqlite3.Connection:
    # memdb-single-writer reader exception: a mode=ro open of a SOURCE persona's memories.db,
    # which must not be altered. It stays outside MemoryStore for now (owner ruling); the
    # scanner is tests/unit/test_memories_db_single_writer.py.
    conn = sqlite3.connect(f"file:{db.as_posix()}?mode=ro", uri=True, factory=PrivateTextConnection)
    conn.row_factory = sqlite3.Row
    return conn


def _has_data(db: Path) -> bool:
    """True when the source database has bytes to read; False when it was never filled. One that is empty or missing while its
    copy is there is damaged: it raises, is not connected to and nothing in the source is moved (#838 spec 8.5)."""
    state = database_file_state(db)
    if state is DatabaseFile.EMPTIED:
        raise sqlite3.DatabaseError(
            f"{db.name} in the folder you chose is missing or empty, although a backup copy of it exists. Nothing was "
            "restored. Choose another folder."
        )
    return state is DatabaseFile.PRESENT


def read_source_memories(
    source_dir: Path,
    *,
    unread: list[str] | None = None,
    tally: RowTally | None = None,
    accessed: dict | None = None,
    comparing: bool = False,
    alone: bool = False,
    held: Callable[[BaseException], bool] | None = None,
) -> dict[str, Memory]:
    """Map id -> Memory for every row in the source memories.db.

    Tolerates older schemas missing state/content_snapshot/recall_count by
    defaulting those fields. Skips rows missing id/content/created_at.

    With ``unread`` (a damaged source: the add-back, #838 6.5) the rows are read one by one, what cannot be read or
    converted is left out, and ``unread`` gets one reason for each; a file of which no row can be read still raises.
    Without it any such fault raises. A damaged value in a row is treated as the salvage treats it (`sqlite_open.mend_row`),
    with the hourly copy beside the source; ``tally`` gets those rows. A table that is not as the app makes it gives
    nothing, and ``unread`` says so (`sqlite_open.table_as_made`, S235).

    ``accessed`` gets each row's ``last_accessed_at`` by its id, both as stored: of every row read, one that makes no memory
    included. ``comparing`` (the comparison before a restore, B65; always with ``unread``): the file is the damaged one in place,
    so it is opened as the files beside it allow (`untouched_uri_options`); a row that makes no memory is not told in
    ``unread`` (the caller sees it in ``accessed``); and the first fault that is not the file's (a disk error, a held file)
    ends the reading instead of being met again row by row.

    For an add-back (#838 8.7, build answer B66): ``alone`` reads the file without what a ``-wal`` beside it holds; a fault of
    which ``held`` says that another program holds the file ends the reading and is raised.
    """
    db = source_dir / "memories.db"
    if not _has_data(db):
        return {}
    conn = _open_source(db, comparing, alone)
    try:
        if unread is not None:
            conn.text_factory = decoded_text
        every = column_info(conn, "memories")
        # Only the columns taken and the last access are read: the embeddings would fill the memory for nothing.
        info = {k: v for k, v in every.items() if k in _ADDED or k == "last_accessed_at"}
        columns = ", ".join(info) or "*"  # ``*`` without a table: the fault then says "no such table"
        if unread is None:
            rows = conn.execute(f"SELECT {columns} FROM memories").fetchall()  # noqa: S608
        elif every and not table_as_made(conn, "memories.db", "memories"):
            unread.append("the list of memories in the file is damaged")
            rows = []
        else:
            before = len(unread)
            rows = _readable_rows(conn, "memories", columns, unread, comparing, held)
            if unread[before:] and not rows:  # ``unread`` can already hold the link reader's faults
                raise sqlite3.DatabaseError(unread[before])  # nothing was read: not a yes that was carried out
    finally:
        conn.close()

    out: dict[str, Memory] = {}
    with closing(CopyRows(database_copy_path(db))) as hourly:
        for row in rows:
            values = {k: row[k] for k in info}
            if accessed is not None:
                accessed[values.get("id")] = values.get("last_accessed_at")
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
            except (ValueError, TypeError):
                if unread is None:
                    raise
                if not comparing:
                    unread.append("a memory has no id, text or time that can be read")
                continue
            if memory is not None:
                out[memory.id] = memory
            elif unread is not None and not comparing:
                unread.append("a memory has no id, text or time that can be read")
    return out


def _open_source(db: Path, comparing: bool, alone: bool) -> sqlite3.Connection:
    """A source database to read; see ``comparing`` and ``alone`` in :func:`read_source_memories`."""
    if not (comparing or alone):
        return _ro_connect(db)
    conn = open_copy_source(db, "&immutable=1" if alone else untouched_uri_options(db))
    conn.row_factory = sqlite3.Row
    return conn


def _readable_rows(
    conn: sqlite3.Connection,
    table: str,
    columns: str,
    unread: list[str],
    comparing: bool,
    held: Callable[[BaseException], bool] | None,
) -> list[sqlite3.Row]:
    """The rows of ``table`` that can be read (the salvage's reader, `sqlite_open.readable_rows`); every fault is noted in
    ``unread`` and, unless ``comparing`` or ``held`` says so, none ends the reading."""

    def on_fault(exc: Exception) -> None:
        if (comparing and is_not_the_files_fault(exc)) or (held is not None and held(exc)):
            raise exc
        unread.append(str(exc))

    return list(readable_rows(conn, table, on_fault, columns))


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
    # Only what may be stored: the writer of the new row puts these three in as they are. A snapshot that is not text is
    # dropped, on ``--from`` without a message (the add-back has mended or counted it before).
    snapshot = d.get("content_snapshot")
    snapshot = snapshot if isinstance(snapshot, str) else None
    state = d.get("state")
    recalls = d.get("recall_count")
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
        state=state if state in _MEMORY_STATES else state_without_word(snapshot),
        content_snapshot=snapshot,
        recall_count=float(recalls) if isinstance(recalls, (int, float)) else 0.0,
        peak_emotion_intensity=float(d.get("peak_emotion_intensity") or 0.0),
    )


def read_source_edges(
    source_dir: Path,
    *,
    unread: list[str] | None = None,
    comparing: bool = False,
    alone: bool = False,
    held: Callable[[BaseException], bool] | None = None,
) -> list[tuple[str, str, float]]:
    """Return (a, b, weight) for every edge in the source hebbian.db.

    With ``unread`` (as :func:`read_source_memories`) every edge that can be read is kept, past a fault; one with no usable
    weight is left out and the others are held to the link-weight range (#838 S27). ``comparing``, ``alone``, ``held``: as
    there."""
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
        conn = _open_source(db, comparing, alone)
        try:
            rows = []
            if column_info(conn, "hebbian_edges") and not table_as_made(conn, "hebbian.db", "hebbian_edges"):
                unread.append("the list of links in the file is damaged")
            else:
                rows = _readable_rows(conn, "hebbian_edges", "memory_a, memory_b, weight", unread, comparing, held)
            for row in rows:
                try:
                    weight = float(row["weight"])
                except (ValueError, TypeError):
                    unread.append("the strength of a link is not a number")
                    continue
                if math.isfinite(weight):
                    edges.append((row["memory_a"], row["memory_b"], min(max(weight, 0.0), MAX_WEIGHT)))
                else:
                    unread.append("the strength of a link is not a number")
        finally:
            conn.close()
    except DATABASE_FAULTS as exc:
        if held is not None and held(exc):
            raise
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
