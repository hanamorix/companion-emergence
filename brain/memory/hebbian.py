"""Hebbian connection matrix with spreading activation.

Edges are undirected: edge (a, b) is stored canonically with the lower id
first to avoid duplicate rows. Weight accumulates over repeated strengthen()
calls; decay_all() reduces all weights (floored at 0); garbage_collect()
removes weak edges to keep the graph compact.

Spreading activation is a bounded BFS that propagates seed activation
through the graph, attenuating by (weight * decay_per_hop) at each hop.
Multi-path arrivals take the max (not sum) — prevents an activation
runaway on densely connected graphs.

Design per spec Section 4.1 (brain/memory/hebbian.py) and OG's F32/F33
Hebbian work.
"""

from __future__ import annotations

import logging
import sqlite3
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

from brain import dev_constants
from brain.utils.log_throttle import count_throttled, warn_throttled
from brain.utils.sqlite_open import (
    database_counter,
    decay_links,
    default_profile,
    open_store_connection,
)

if TYPE_CHECKING:
    from brain.health.json_io import DryRunReads

log = logging.getLogger(__name__)

# Ceiling on any single edge weight. strengthen() saturates at this value so
# no edge can grow unbounded, which would let a sustained reinforcement loop
# (e.g. emotion->seed->dream->reinforce->retrieval->emotion) calcify a cluster
# into a permanent attractor. Set well above typical bond strengths
# (co-activation reinforces at 0.5/event; strong bonds reach low single digits
# even before decay), so the cap only ever bites a pathological edge.
MAX_WEIGHT = 10.0


def _note_cap(lo: str, hi: str, raw: float, where: str) -> None:
    """#368: record that MAX_WEIGHT bound. It should only bite a pathological edge,
    so the first firing per interval warns and the rest log at DEBUG, with a count."""
    count_throttled(
        log, "hebbian:max_weight", logging.WARNING,
        "hebbian: edge %s-%s capped at MAX_WEIGHT %.1f (raw %.3f) in %s",
        lo, hi, MAX_WEIGHT, raw, where,
    )


class HebbianMatrix:
    """SQLite-backed sparse weighted graph between memory ids."""

    _SCHEMA = """
    CREATE TABLE IF NOT EXISTS hebbian_edges (
        memory_a TEXT NOT NULL,
        memory_b TEXT NOT NULL,
        weight REAL NOT NULL DEFAULT 0.0,
        last_strengthened_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
        PRIMARY KEY (memory_a, memory_b)
    );

    CREATE INDEX IF NOT EXISTS idx_hebbian_a ON hebbian_edges(memory_a);
    CREATE INDEX IF NOT EXISTS idx_hebbian_b ON hebbian_edges(memory_b);
    """

    @classmethod
    def layout_setup(cls, db_path: str | Path) -> Callable[[sqlite3.Connection], None]:
        """This store's own layout step, as the ``setup`` of an open that is not a store (the repair's replay, #838 spec 8.7)."""
        return cls.__new__(cls)._finish_open

    def __init__(self, db_path: str | Path, *, integrity_check: bool = True, dry_reads: DryRunReads | None = None) -> None:
        # Hot per-turn openers (the recall-path single open in
        # _build_recall_block) pass integrity_check=False to skip the full-DB
        # PRAGMA integrity_check and take a lightweight WAL open (the same
        # parameter MemoryStore has). The open sequence (integrity check, WAL,
        # busy_timeout) is shared: see brain.utils.sqlite_open.
        # A write here waits as long as one to memories.db (the two are written by the same callers), and so does its
        # change log, attached to this connection. Opening and reading do not wait for a writer, except a first open
        # that has to write (the counter, the log's layout, the mend of an index). Accepted (#838 B77W): a tool that
        # strengthens links in a reply (`add_memory`, `search_memories`) can wait up to 30 s. A search that is slow
        # already and then waits for a long decay can pass its 45 s, and two long waits after one another, one for
        # each database, can pass the 60 s after which the Claude program ends the turn. Nothing stored is lost.
        self._conn: sqlite3.Connection = open_store_connection(
            db_path,
            caller="HebbianMatrix",
            integrity_check=integrity_check,
            profile=replace(
                default_profile(),
                busy_timeout_s=dev_constants.MEMORIES_DB_BUSY_TIMEOUT_S,
                record_changes=True,  # every row change is logged (#838 spec 8.4)
            ),
            setup=self._finish_open,
            dry_reads=dry_reads,  # a `--dry-run` command's collector
        )

    def _finish_open(self, conn: sqlite3.Connection) -> None:
        self._conn = conn
        self._conn.executescript(self._SCHEMA)
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    @contextmanager
    def _write(self) -> Iterator[None]:
        """One write transaction: commit on success; on failure roll back and re-raise.

        Every write goes through here because, without the rollback, a raising
        write (found during #368: a trigger, a pre-read, or the COMMIT itself,
        where a full disk in WAL mode most likely surfaces) left its transaction
        open, holding the write lock, so every other writer got "database is
        locked" until this connection next committed or closed (callers such as
        search_memories swallow the error). The commit is inside the try for
        that reason. Guarded by test_a_failed_write_releases_the_write_lock and
        test_a_failed_commit_releases_the_write_lock.

        Only a transaction opened here is rolled back. If one was already open on
        this connection (nothing in this class leaves one open, so only a caller
        using ``_conn`` directly), nothing is rolled back here: a failed statement
        is undone by SQLite, and a COMMIT that fails leaves this write and the
        caller's earlier work to SQLite, which keeps them pending in the caller's
        transaction or ends it (as when the change log refuses its part). On
        success it is committed, as before.
        The rollback guard catches only ``Exception``: a KeyboardInterrupt during
        rollback is left to propagate rather than be swallowed.

        A commit can fail when the change of the links already stands and only its
        change-log row is missing: their file is written before the log (#838 spec
        8.4, build answer B64). So after a commit that SQLite refused, with no
        transaction open any more and the counter higher than when this write
        began, the write is done, with a line in the log. Raised instead, the
        heartbeat would not save its time and each tick would take the whole span
        off again for as long as the log cannot be written.

        Accepted edges [B64]: another writer that gets in between the refusal and
        the look at the counter can make one span of the decay, one strengthening
        or one clean-up be missed, no more. A decay left without its row is left
        out of a replay like any such change, when the replay runs at all: the
        links then keep that span's weakening too much.
        """
        opened = not self._conn.in_transaction
        if opened:
            self._conn.execute("BEGIN IMMEDIATE")
        committing = False
        try:
            began_at = database_counter(self._conn)  # read under the write lock
            yield
            committing = True
            self._conn.commit()
        except BaseException as exc:
            if opened:
                try:
                    self._conn.rollback()
                except Exception:  # noqa: BLE001 — never mask the original error
                    log.warning("hebbian: rollback after a failed write also failed", exc_info=True)
            if committing and isinstance(exc, sqlite3.Error) and self._landed(began_at):
                warn_throttled(
                    log, "hebbian:commit-refused",
                    "hebbian: the links' change is saved, but not its row in the change log (%s)",
                    exc, exc_info=False,
                )
                return
            raise

    def _landed(self, began_at: int) -> bool:
        """True when a refused commit left the change standing: no transaction is
        open (one would show its own unsaved number) and the counter has moved."""
        if self._conn.in_transaction:
            return False
        try:
            return database_counter(self._conn) > began_at
        except sqlite3.Error:
            return False

    def strengthen(self, a: str, b: str, delta: float = 0.1) -> None:
        """Add `delta` to the weight of edge (a, b), capped at MAX_WEIGHT.

        `delta` must be positive — the module contract is that weights are
        non-negative. Callers that want to weaken an edge use `decay_all`
        or `garbage_collect`. Negative delta raises ValueError. The resulting
        weight saturates at MAX_WEIGHT so no edge can grow unbounded; edges
        below the cap still receive the exact `delta`.
        """
        if a == b:
            return  # self-edges not tracked
        if delta <= 0.0:
            raise ValueError(f"delta must be positive, got {delta!r}")
        lo, hi = _canonical(a, b)
        # Read the pre-weight in the same write transaction as the UPSERT, so
        # "did the cap bind" is exact under concurrent writers. One primary-key
        # lookup: measured ~65 -> ~70 us per call on a WAL file db (the commit
        # dominates). The UPSERT took this write lock anyway, just later.
        with self._write():
            row = self._conn.execute(
                "SELECT weight FROM hebbian_edges WHERE memory_a = ? AND memory_b = ?",
                (lo, hi),
            ).fetchone()
            raw = (float(row[0]) if row else 0.0) + delta
            # Cap in both UPSERT branches. The INSERT stores min(delta, MAX_WEIGHT);
            # on conflict excluded.weight is that same capped value, and
            # MIN(weight + excluded.weight, MAX_WEIGHT) == MIN(weight + delta,
            # MAX_WEIGHT) for all delta >= 0.
            self._conn.execute(
                """
                INSERT INTO hebbian_edges (memory_a, memory_b, weight)
                VALUES (?, ?, MIN(?, ?))
                ON CONFLICT(memory_a, memory_b)
                    DO UPDATE SET weight = MIN(weight + excluded.weight, ?),
                                  last_strengthened_at = CURRENT_TIMESTAMP
                """,
                (lo, hi, delta, MAX_WEIGHT, MAX_WEIGHT),
            )
        if raw > MAX_WEIGHT:
            _note_cap(lo, hi, raw, "strengthen")

    def weight(self, a: str, b: str) -> float:
        """Return the weight of edge (a, b). Zero if no edge."""
        if a == b:
            return 0.0
        lo, hi = _canonical(a, b)
        row = self._conn.execute(
            "SELECT weight FROM hebbian_edges WHERE memory_a = ? AND memory_b = ?",
            (lo, hi),
        ).fetchone()
        return float(row[0]) if row else 0.0

    def neighbors(self, memory_id: str) -> list[tuple[str, float]]:
        """Return [(other_id, weight), ...] for every edge touching memory_id."""
        rows = self._conn.execute(
            """
            SELECT memory_b, weight FROM hebbian_edges WHERE memory_a = ?
            UNION ALL
            SELECT memory_a, weight FROM hebbian_edges WHERE memory_b = ?
            """,
            (memory_id, memory_id),
        ).fetchall()
        return [(other, float(weight)) for other, weight in rows]

    def decay_all(self, rate: float) -> None:
        """Subtract `rate` from every weight, floored at 0.

        `rate` must be a finite number of 0 or more. A negative rate would
        inflate every weight in one scheduled run — silent corruption for
        dream/heartbeat cycles. ValueError guards it.

        One statement in one transaction, and one row in the change log for all
        of it (``decay_links``; #838 spec 8.4, build answer B64).

        Accepted edge [B57]: a tick that ends after the decay and before its
        time is saved lets the next tick take that span off again, and so at
        each tick for as long as the time cannot be saved.
        """
        with self._write():
            decay_links(self._conn, rate)

    def garbage_collect(self, threshold: float = 0.01) -> int:
        """Remove edges with weight < threshold. Returns the count removed."""
        with self._write():
            cursor = self._conn.execute("DELETE FROM hebbian_edges WHERE weight < ?", (threshold,))
        return cursor.rowcount

    def remove_memory(self, memory_id: str) -> int:
        """Delete every edge incident on memory_id. Returns rows removed.

        Called by the forgetting pass after a memory is hard-deleted, so no
        dangling edge survives — edge endpoints must always resolve to a row
        in memories.db. Idempotent: a memory with no edges removes 0.
        """
        with self._write():
            cur = self._conn.execute(
                "DELETE FROM hebbian_edges WHERE memory_a = ? OR memory_b = ?",
                (memory_id, memory_id),
            )
        return cur.rowcount

    def remove_edge(self, a: str, b: str) -> None:
        """Delete edge (a, b), if it is there."""
        with self._write():
            self._conn.execute("DELETE FROM hebbian_edges WHERE memory_a = ? AND memory_b = ?", _canonical(a, b))

    def ensure_edge(self, a: str, b: str, weight: float) -> bool:
        """Create edge (a, b) at `weight` only if it does not already exist.

        Returns True if inserted, False if it already existed (or is a
        self-edge). Unlike strengthen(), never inflates an existing weight —
        safe for idempotent recovery re-runs.
        """
        if a == b:
            return False
        lo, hi = _canonical(a, b)
        with self._write():
            cur = self._conn.execute(
                """
                INSERT INTO hebbian_edges (memory_a, memory_b, weight)
                VALUES (?, ?, ?)
                ON CONFLICT(memory_a, memory_b) DO NOTHING
                """,
                (lo, hi, weight),
            )
        return cur.rowcount > 0

    def set_edge_weight(self, a: str, b: str, weight: float) -> None:
        """Set edge (a, b) to at least `weight` (capped at MAX_WEIGHT).

        UPSERT to MAX(existing, weight): a fresh pair is inserted at `weight`;
        an existing weaker edge is raised to `weight`; an existing stronger
        edge is left alone. Unlike ``ensure_edge`` (which no-ops on any
        existing edge) and ``strengthen`` (which *adds* a delta), this lands
        the edge at a specific floor regardless of prior state — used by the
        consolidation gate to seed correction/continuation links at weight 5
        even over a pre-existing ~0.5 co-activation edge. Self-edges are
        ignored. `weight` must be positive.
        """
        if a == b:
            return
        if weight <= 0.0:
            raise ValueError(f"weight must be positive, got {weight!r}")
        capped = min(weight, MAX_WEIGHT)
        lo, hi = _canonical(a, b)
        with self._write():
            self._conn.execute(
                """
                INSERT INTO hebbian_edges (memory_a, memory_b, weight)
                VALUES (?, ?, ?)
                ON CONFLICT(memory_a, memory_b)
                    DO UPDATE SET weight = MAX(weight, excluded.weight),
                                  last_strengthened_at = CURRENT_TIMESTAMP
                """,
                (lo, hi, capped),
            )
        if weight > MAX_WEIGHT:
            _note_cap(lo, hi, weight, "set_edge_weight")

    def activation_count(self, memory_id: str) -> int:
        """Return the count of edges incident on this memory id."""
        row = self._conn.execute(
            "SELECT COUNT(*) FROM hebbian_edges WHERE memory_a = ? OR memory_b = ?",
            (memory_id, memory_id),
        ).fetchone()
        return int(row[0]) if row else 0

    def spreading_activation(
        self,
        seed_ids: Iterable[str],
        depth: int = 2,
        decay_per_hop: float = 0.5,
    ) -> dict[str, float]:
        """BFS spreading activation from seed_ids, returning activation by id.

        Seed nodes have activation 1.0 and are protected: propagation
        cannot lower them. Each hop multiplies the source activation by
        (edge_weight * decay_per_hop) to produce the neighbour's
        activation. Multi-path arrivals take the max (not sum) — prevents
        activation runaway on densely connected graphs.

        Returns a dict {memory_id: activation}.
        """
        activation: dict[str, float] = {}
        for sid in seed_ids:
            activation[sid] = 1.0

        frontier = set(activation)
        for _ in range(depth):
            next_frontier: set[str] = set()
            for node in frontier:
                for neighbour, weight in self.neighbors(node):
                    propagated = activation[node] * weight * decay_per_hop
                    if propagated > activation.get(neighbour, 0.0):
                        activation[neighbour] = propagated
                        next_frontier.add(neighbour)
            frontier = next_frontier
            if not frontier:
                break
        return activation


def _canonical(a: str, b: str) -> tuple[str, str]:
    """Sort the pair so edge (a, b) and (b, a) hash to the same row."""
    return (a, b) if a <= b else (b, a)
