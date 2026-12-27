"""Warm in-process vector matrix over `memories.embedding` (F1, #259 step 2+).

A process-level `{memory_id -> np.ndarray(float32, N-dim)}` map, sourced
from the `embedding` column F1 added to the `memories` table (see
`brain/memory/store.py`'s `_SCHEMA`). `N` is whatever the REAL embedding
model currently produces (1024 for the current model,
`intfloat/multilingual-e5-large`; the dimension is derived at runtime from
the active provider, so a future model swap needs NO change here, per the
#259 inc7 red-team F1 finding that made this module genuinely dim-agnostic):
each row is decoded to its OWN
stored byte-length (see `_load_from_db` below), never validated against
`model_tier.MODEL_EMBEDDING_DIM` (that constant is a documented sanity value
checked elsewhere — see `FastEmbedProvider.embed()` in `embeddings.py` — not
a gate on what this module will load). `put()` still enforces ONE dim per
matrix instance, self-derived from whichever vector it sees first (real
provider dim or first-seen dim), so a genuinely wrong-dim vector can never
enter the warm matrix and later crash clustering's `np.stack`. This is the
read-side cache `semantic_recall.py`,
`search_memories.py`, and the narrative-memory adapter in
`brain/bridge/supervisor.py` query directly instead of the old content-hash
`embeddings.db` join (F1 increment 2). `build_embedding_matrix` below is the
process-wide singleton accessor every consumer should go through —
constructing `EmbeddingMatrix` directly is still valid (existing tests do
this for exact control) but bypasses the shared-instance guarantee
production callers need. Backfill (increment 3), dedupe (increment 5), and
clustering (increment 4) all read/write through this module now — none of
them touch `embeddings.db` anymore.

Build cost: the matrix is built LAZILY, on first access, never at import or
construction time — building at startup would pay a cost on every process
boot (including ones that never touch semantic recall) and would race an
empty/mid-migration DB. The build query is deliberately lean:

    SELECT id, embedding FROM memories
    WHERE active = 1 AND embedding IS NOT NULL AND embedding_model_id = ?

not `store.list_active()` / `_row_to_memory` — decoding every JSON field
(emotions, tags, metadata) on every row just to throw it away and keep the
vector would be pure waste at corpus scale. The `embedding_model_id = ?`
filter loads ONLY the current model's vectors: during a model swap a rebuild
must not pick up rows still stamped with the old model and re-serve them
under the new model's label.

Concurrency (mirrors the double-checked-locking pattern in
`brain/memory/embeddings.py`'s `_provider_cache_lock`): a single
`threading.RLock` guards the live `{id: vector}` dict reference itself, but
the lock is held only for the O(1)/O(batch-of-1) operations — a dict read, a
single-item put, a single-item evict, or the final reference swap after a
rebuild. The (possibly slow) SQLite scan that a lazy build or a full rebuild
performs runs OUTSIDE the lock, into a fresh local dict, which is then
swapped into `self._vectors` atomically under a brief lock acquisition. A
concurrent reader (e.g. a recall-path lookup on the request thread) can
therefore never be blocked behind a full-batch build/rebuild (a
backfill/fade/delete tick on the supervisor thread) for longer than a single
dict assignment.

Reconciling concurrent writes across a build (the lost-update / resurrection
hazard): because `_load_from_db()` runs OFF-lock, a `put`/`evict` can land
after the SELECT snapshotted the DB but before the swap. A wholesale
`self._vectors = loaded` would silently discard that write — a `put` would
be lost (recall degrades to lexical for a row whose vector is durably on
disk) and an `evict` would be undone (a deleted memory resurrected in the
matrix). To prevent that, a build records every mutation that lands while it
is in flight into a PENDING OVERLAY (`{id: vector-or-TOMBSTONE}`); at swap
time it applies the overlay ON TOP of the freshly-loaded dict — puts win,
tombstones delete — before publishing. `put`/`evict` update BOTH the live
matrix (so concurrent readers see the change immediately) AND the overlay
(so the swap cannot lose it). A depth counter lets a lazy build and a
rebuild overlap without corrupting the overlay: it is opened when the first
build starts recording and cleared only when the last in-flight build
finishes.

`model_id` tracks which embedding model produced the vectors currently held
(set at construction, updated by `rebuild(model_id=...)`). Nothing in this
module compares it against the live provider's model id yet — that
comparison, and the decision to trigger a rebuild on a model-id swap or
process restart, is a later increment's job. `rebuild()` is exposed now so
that wiring has something to call.
"""

from __future__ import annotations

import logging
import sqlite3
import threading
from collections.abc import Callable
from pathlib import Path

import numpy as np

from brain import dev_constants
from brain.utils.sqlite_open import PrivateTextConnection

logger = logging.getLogger(__name__)

# Retrieval embeddings are float32, of whatever dimension the ACTIVE model
# actually produces — NOT `model_tier.MODEL_EMBEDDING_DIM` (#259 inc7
# red-team F1: that constant is a documented sanity value checked elsewhere,
# never a gate here — see the module docstring above and
# `FastEmbedProvider.embed()` in `embeddings.py`). `_load_from_db` below
# decodes each row to ITS OWN stored byte-length, model-agnostic by
# construction: the current model is `intfloat/multilingual-e5-large` at
# 1024-dim, and any future model swap needs no code change here. A blob whose byte
# length isn't a multiple of 4 (float32) is corrupt/truncated and is skipped
# rather than allowed to crash the whole build; a blob that decodes cleanly
# but to a dimension no other currently-held row shares is NOT rejected at
# decode time (the `embedding_model_id` filter is what keeps current-model
# rows dimensionally consistent in practice) — `EmbeddingMatrix.put()` is
# where a genuinely wrong-dim vector gets caught and rejected (see that
# method), since that is the point a bad vector could otherwise reach
# clustering's `np.stack` over mixed-dim vectors.

# Sentinel recorded in the pending overlay to mean "this id was evicted while
# a build was in flight" — distinct from an absent key (no mutation) and from
# a vector (a put). At swap time a tombstone deletes the id from the freshly
# loaded dict so a concurrent evict is never undone by the rebuild.
_TOMBSTONE = object()

# Test-only seam (CONC-6): called inside `EmbeddingMatrix.stacked()` while a
# new stacked matrix is being built under the lock. Always `None` in production.
_stack_hook: Callable[[], None] | None = None


class EmbeddingMatrix:
    """Warm `{memory_id: np.ndarray}` cache over one persona's `memories.db`; with another `table`, over the
    `id`, `active`, `embedding` and `embedding_model_id` columns of that database's table (learned patterns, #854).

    Not thread-affine: `get`/`snapshot` (reads), `put`/`evict` (per-item
    writes), and `rebuild` (full reload) may all be called from different
    threads. See module docstring for the locking discipline.
    """

    def __init__(self, db_path: str | Path, *, model_id: str, table: str = "memories") -> None:
        self._db_path = Path(db_path)
        self._table = table  # a name from the code, never from data: it is put into the query
        self._lock = threading.RLock()
        self._vectors: dict[str, np.ndarray] = {}
        self._built = False
        # The model_id the CURRENTLY HELD vectors were built under. Set at
        # construction; updated by rebuild(model_id=...) on a model swap.
        self.model_id = model_id
        # Reconciliation state for the off-lock build window (see module
        # docstring). `_pending` records mutations that land while a build is
        # in flight; `_build_depth` counts overlapping builds so the overlay
        # survives until the LAST one swaps.
        self._pending: dict[str, object] = {}
        self._build_depth = 0
        # Self-derived expected dim (#259 inc7 red-team F1) — NOT
        # `model_tier.MODEL_EMBEDDING_DIM`. Set from whichever vector this
        # matrix sees first (a build/rebuild that actually loads rows, or a
        # `put()` before any load has happened), and re-derived on every
        # build/rebuild so a model swap that changes dimension is tracked
        # automatically. `put()` uses this to reject a genuinely wrong-dim
        # vector before it can reach `_vectors` and later crash clustering's
        # `np.stack`. None means "no dimension established yet" — an empty
        # matrix accepts any dim for its first vector.
        self._expected_dim: int | None = None
        # Name-recall fix R6 (plan P-23): the row-normalized stacked matrix the
        # per-paragraph cosine scan multiplies against, built lazily by
        # `stacked()` under `_lock` and dropped (set to None) under the same
        # lock by every mutation of `_vectors` (put, evict, a build's swap), so
        # a reader never gets a stale one after a mutation has returned.
        self._stacked: tuple[tuple[str, ...], np.ndarray] | None = None

    # -- lifecycle -----------------------------------------------------

    def ensure_built(self) -> None:
        """Build the matrix if it hasn't been built yet. Idempotent and
        safe to call from multiple threads — a race on the very first
        access may cause more than one thread to run the (read-only) scan
        redundantly, but each computes the same result off-lock, any
        mutation that lands during the scan is captured by the pending
        overlay and re-applied at swap time, and only the final swap is
        locked, so no torn or partial state is ever observable by a reader.
        """
        self._run_build(model_id=None, force=False)

    def rebuild(self, *, model_id: str | None = None) -> None:
        """Full rebuild: reload every active embedded row from disk into a
        NEW dict, then atomically swap it in. Used on a model-id swap
        (pass the new `model_id`) or a process restart (call with no
        argument to reload under the same model_id).

        The slow part (the DB scan) happens BEFORE the lock is acquired —
        readers keep being served the OLD matrix for the full duration of
        the scan and only block for the instant of the reference swap. Any
        `put`/`evict` that lands during the scan is recorded in the pending
        overlay and re-applied on top of the freshly-loaded dict at swap
        time, so a concurrent write is never lost and a concurrent evict is
        never resurrected.
        """
        self._run_build(model_id=model_id, force=True)

    def _run_build(self, *, model_id: str | None, force: bool) -> None:
        """Shared build/rebuild engine.

        `force=False` (lazy build) returns early if the matrix is already
        built. `force=True` (rebuild) always reloads. The DB scan runs
        off-lock; the pending overlay opened here captures every concurrent
        mutation and is applied at swap time. `_build_depth` lets a lazy
        build and a rebuild overlap safely — the overlay is cleared only
        when the last in-flight build completes.
        """
        with self._lock:
            if not force and self._built:
                return
            self._build_depth += 1
            target_model = model_id if model_id is not None else self.model_id

        try:
            loaded = self._load_from_db(target_model)
        except BaseException:
            with self._lock:
                self._build_depth -= 1
                if self._build_depth == 0:
                    self._pending = {}
            raise

        with self._lock:
            # Apply the overlay of writes that landed during the off-lock
            # scan ON TOP of the freshly loaded dict: puts win over the
            # stale DB snapshot, tombstones delete resurrected rows.
            for mem_id, entry in self._pending.items():
                if entry is _TOMBSTONE:
                    loaded.pop(mem_id, None)
                else:
                    loaded[mem_id] = entry  # type: ignore[assignment]
            self._vectors = loaded
            self._stacked = None
            self._built = True
            if model_id is not None:
                self.model_id = model_id
            # Re-derive the self-tracked expected dim from whatever this
            # build/rebuild (plus the reconciled overlay) actually holds
            # (#259 inc7 red-team F1) — NOT from `model_tier.MODEL_EMBEDDING_
            # DIM`. Always re-derived (not just set-if-None) so a rebuild onto
            # a NEW model_id with a different real dim (a genuine multilingual
            # swap) updates `put()`'s validation target instead of leaving it
            # pinned to the PRIOR model's dim, which would reject every
            # legitimate post-swap put. An empty matrix (fresh model, no rows
            # yet) leaves this unset — the first `put()` establishes it.
            if self._vectors:
                self._expected_dim = next(iter(self._vectors.values())).shape[0]
            self._build_depth -= 1
            if self._build_depth == 0:
                self._pending = {}

    def _load_from_db(self, model_id: str) -> dict[str, np.ndarray]:
        """The lean lazy-build query. Opens and closes its own short-lived
        connection rather than sharing a `MemoryStore`'s connection — this
        runs on whatever thread triggers a build/rebuild (request thread
        for the first lazy access, supervisor thread for a maintenance
        rebuild), and sqlite3 connections are not safe to share across
        threads without extra coordination the rest of this module doesn't
        need.

        Filters to the target `model_id` so a rebuild during a model swap
        loads only the current model's vectors. Decodes each row to ITS OWN
        stored byte-length (#259 inc7 red-team F1) — `len(blob) // 4` float32
        elements — rather than validating against any expected-dim constant:
        this is what makes a different-dim model swap work with NO code
        change here. A blob is only skipped-and-logged as corrupt/truncated
        when its byte length isn't even a clean multiple of 4 (an undecodable
        float32 array), never merely because it differs from some other
        row's dimension — the `embedding_model_id` filter is what keeps
        current-model rows dimensionally consistent in practice, and
        `EmbeddingMatrix.put()` is the backstop against a genuinely wrong-dim
        vector reaching `_vectors` (see that method).
        """
        # This connection opens memories.db (or patterns.db) in normal read-write mode, and the code below only
        # reads from it. SQLite read-only mode is deliberately not used, because it can behave
        # differently while another process is writing. So nothing here enforces read-only.
        # memdb-single-writer reader exception: this only SELECTs id and embedding from
        # memories.db (plus PRAGMA busy_timeout). It stays outside MemoryStore for now (owner
        # ruling); the scanner is tests/unit/test_memories_db_single_writer.py.
        conn = sqlite3.connect(
            str(self._db_path), timeout=dev_constants.MEMORIES_DB_BUSY_TIMEOUT_S, factory=PrivateTextConnection
        )
        try:
            # Mirror MemoryStore's busy_timeout (WAL is already on the DB)
            # so a concurrent writer does not surface "database is locked"
            # on the default busy_timeout=0.
            conn.execute(
                f"PRAGMA busy_timeout = {int(dev_constants.MEMORIES_DB_BUSY_TIMEOUT_S * 1000)}"
            )
            rows = conn.execute(
                f"SELECT id, embedding FROM {self._table}"
                " WHERE active = 1 AND embedding IS NOT NULL"
                " AND embedding_model_id = ?",
                (model_id,),
            ).fetchall()
        finally:
            conn.close()

        result: dict[str, np.ndarray] = {}
        for row in rows:
            mem_id, blob = row[0], row[1]
            if blob is None or len(blob) % 4 != 0:
                logger.warning(
                    "embedding_matrix: skipping row %s with corrupt/truncated"
                    " embedding blob (byte length %s is not a multiple of 4)",
                    mem_id,
                    "None" if blob is None else len(blob),
                )
                continue
            try:
                vec = np.frombuffer(blob, dtype=np.float32).copy()
            except (ValueError, TypeError) as exc:
                logger.warning(
                    "embedding_matrix: skipping row %s, undecodable embedding: %s",
                    mem_id,
                    exc,
                )
                continue
            result[mem_id] = vec
        return result

    # -- reads -----------------------------------------------------------

    def get(self, memory_id: str) -> np.ndarray | None:
        """The vector for one memory id, or None if absent/not embedded.
        Triggers a lazy build on first call. Returns a COPY — callers may
        mutate their own result freely without corrupting the matrix.
        """
        self.ensure_built()
        with self._lock:
            vec = self._vectors.get(memory_id)
        return None if vec is None else vec.copy()

    def snapshot(self) -> dict[str, np.ndarray]:
        """A shallow-copied `{id: vector}` mapping snapshot — safe for a
        caller to iterate over (e.g. to brute-force a cosine scan for
        candidate reads) without holding the matrix's lock and without the
        risk of the underlying dict changing size mid-iteration. Triggers a
        lazy build on first call.
        """
        self.ensure_built()
        with self._lock:
            return dict(self._vectors)

    def stacked(self) -> tuple[tuple[str, ...], np.ndarray]:
        """`(ids, unit)`: every held id, and a read-only float32 matrix whose
        row `i` is `ids[i]`'s vector scaled to unit length (a zero vector stays
        zero), so one matrix product with a unit query vector gives every
        row's cosine similarity (name-recall fix R6, plan P-23: one product per
        query instead of a per-row loop, and no restack per message).

        Built lazily under the matrix's lock and cached until the next `put`,
        `evict` or build swap drops it (under the same lock), so the next
        reader after a mutation always rebuilds from the mutated `_vectors`.
        A reader holding a previously returned pair keeps a consistent,
        immutable snapshot: the arrays are never modified in place (CONC-6).
        Building costs one copy of the held vectors (the cache doubles the
        matrix's memory). Raises `ValueError` if held vectors disagree in
        dimension (callers fail soft, as a per-row scan over them would).
        """
        self.ensure_built()
        with self._lock:
            if self._stacked is None:
                ids = tuple(self._vectors)
                if ids:
                    unit = np.stack([self._vectors[mid] for mid in ids]).astype(
                        np.float32, copy=False
                    )
                    norms = np.linalg.norm(unit, axis=1, keepdims=True)
                    np.divide(unit, norms, out=unit, where=norms > 0)
                else:
                    unit = np.zeros((0, 0), dtype=np.float32)
                if _stack_hook is not None:
                    _stack_hook()
                unit.setflags(write=False)
                self._stacked = (ids, unit)
            return self._stacked

    def __len__(self) -> int:
        self.ensure_built()
        with self._lock:
            return len(self._vectors)

    def __contains__(self, memory_id: str) -> bool:
        self.ensure_built()
        with self._lock:
            return memory_id in self._vectors

    # -- per-item writes ---------------------------------------------------

    def put(self, memory_id: str, vector: np.ndarray) -> None:
        """Insert/update ONE entry. Short, per-item lock hold — never call
        this in a loop while holding an outer lock of your own across many
        items; the whole point is that each call here is independently
        cheap for a concurrent reader to wait behind.

        If a build is in flight, the entry is ALSO recorded in the pending
        overlay so the build's swap re-applies it instead of discarding it
        (the lost-update fix).

        Deliberately does NOT mark the matrix as built: a `put` that lands
        before the first lazy build (e.g. an embed-on-write for the very
        first memory in a fresh process) must not make a later
        `ensure_built()` skip loading the rest of the corpus. The row is
        already durable in `memories` by the time a caller puts it here, so
        the eventual lazy/rebuild load picks it up regardless — this is
        purely a same-process warm-cache update, never the sole record.

        DIMENSION VALIDATION (#259 inc7 red-team F1): once this matrix has
        an established expected dim (self-derived from an earlier load or
        put — see `_expected_dim`, never `model_tier.MODEL_EMBEDDING_DIM`), a
        vector of a DIFFERENT length is rejected-and-logged instead of
        accepted. Letting a wrong-dim vector into `_vectors` would silently
        corrupt every later `get()`/`snapshot()` (inconsistent shapes) and
        crash clustering's `np.stack` over the resulting mixed-dim result —
        this is the backstop that makes that impossible regardless of what
        called `put()` or why. The memory's OWN `embedding` column is
        unaffected (callers, e.g. `MemoryStore.embed_row`, persist that
        BEFORE calling `put()`), so a reject here degrades that one memory
        to lexical-only recall in THIS process, never data loss or a crash.
        The first vector this matrix ever sees (empty `_vectors`, no prior
        load) establishes the expected dim rather than being rejected.
        """
        vec = np.asarray(vector, dtype=np.float32).copy()
        with self._lock:
            if self._expected_dim is not None and vec.shape[0] != self._expected_dim:
                logger.error(
                    "embedding_matrix: rejecting put() for memory %s — vector "
                    "dim=%d does not match this matrix's expected dim=%d "
                    "(established by an earlier load/put)",
                    memory_id,
                    vec.shape[0],
                    self._expected_dim,
                )
                return
            if self._expected_dim is None:
                self._expected_dim = vec.shape[0]
            self._vectors[memory_id] = vec
            self._stacked = None
            if self._build_depth > 0:
                self._pending[memory_id] = vec

    def evict(self, memory_id: str) -> None:
        """Remove ONE entry (e.g. on fade-without-reembed or hard_delete).
        A no-op on the live matrix if the id isn't present. Does not affect
        the built flag — see `put`'s docstring for why.

        If a build is in flight, a TOMBSTONE is recorded in the pending
        overlay so the build's swap re-applies the deletion instead of
        resurrecting the row from the stale DB snapshot (the resurrection
        fix)."""
        with self._lock:
            self._vectors.pop(memory_id, None)
            self._stacked = None
            if self._build_depth > 0:
                self._pending[memory_id] = _TOMBSTONE


# ---------------------------------------------------------------------------
# Process-wide singleton (F1 #259 step 3+) — mirrors embeddings.py's
# `build_embedding_provider` double-checked-locking cache exactly, but keyed
# by the memories.db PATH rather than by model_id.
#
# Keyed by `str(db_path)`, NOT persona_dir: several tests open
# `MemoryStore(":memory:")` while passing a DIFFERENT tmp_path as
# `persona_dir` (the two are independent args to plenty of call sites) — a
# matrix keyed by persona_dir could silently point at a directory whose
# memories.db is not the file the store is actually reading/writing. Keying
# by the store's own `db_path` guarantees the matrix always reads the exact
# file a caller's MemoryStore reads and writes.
_matrix_cache: dict[str, EmbeddingMatrix] = {}
_matrix_cache_lock = threading.Lock()


def build_embedding_matrix(db_path: str | Path) -> EmbeddingMatrix:
    """The process-wide EmbeddingMatrix for one memories.db file.

    PROCESS-WIDE CACHING, keyed by `str(db_path)`: constructing an
    EmbeddingMatrix is cheap (no DB touch — the lazy build happens on first
    `get`/`snapshot`), but callers must all share ONE matrix instance per
    file so a `put()`/`evict()` from one caller (e.g. embed-on-write in
    `MemoryStore.embed_row`) is visible to every other caller reading that
    same file (e.g. a recall-path `matrix.get(...)`). A fresh EmbeddingMatrix
    per call site would mean each held its own independent, unsynchronized
    copy of the warm cache — exactly the staleness this primitive exists to
    prevent.

    Model id comes from `model_tier.py` (`model_for_tier(TIER_EMBEDDING)`),
    never hardcoded here — same convention as every other tier lookup (see
    `build_embedding_provider`'s own docstring). Looked up via the `model_tier`
    MODULE (not a bare imported name) so a test that monkeypatches
    `brain.bridge.model_tier.model_for_tier` (or the `LOCAL_MODEL_IDS` dict it
    reads) intercepts this call too, mirroring `build_embedding_provider`'s
    own `model_for_tier` lookup.

    THREAD SAFETY: double-checked locking, identical shape to
    `build_embedding_provider` — an unlocked fast-path read handles the
    (overwhelmingly common) already-cached case with no lock at all; the
    lock is acquired — then re-checked, in case another thread won the race
      while this one was waiting — only the first time a given db_path
    actually needs a matrix constructed.
    """
    from brain.bridge import model_tier

    # Normalize before keying (increment-2 red-team fix): two differently
    # spelled paths to the SAME file (relative vs absolute, a symlink hop,
    # a trailing `..`) must land on the same cache entry, or callers split
    # into two independent matrices over one physical memories.db — a
    # `put()`/`evict()` from one caller would silently be invisible to a
    # reader that arrived via the other spelling. `str(db_path)` alone did
    # not do this. `Path.resolve()` is a no-op on an already-canonical path
    # (e.g. every real caller here, which passes `store.db_path`), so this
    # changes nothing for the common case and only collapses the aliasing
    # case.
    key = str(Path(db_path).resolve())

    matrix = _matrix_cache.get(key)
    if matrix is not None:
        return matrix

    with _matrix_cache_lock:
        matrix = _matrix_cache.get(key)  # re-check: lost the race?
        if matrix is not None:
            return matrix
        model_id = model_tier.model_for_tier(model_tier.TIER_EMBEDDING)
        matrix = EmbeddingMatrix(db_path, model_id=model_id)
        _matrix_cache[key] = matrix
        return matrix


def _reset_embedding_matrix_cache() -> None:
    """Test-only: clear the process-level matrix cache
    `build_embedding_matrix()` builds up.

    Wired into `tests/conftest.py`'s autouse `_reset_embedding_matrix_cache`
    fixture (before AND after every test), mirroring
    `embeddings._reset_embedding_provider_cache` — needed because this dict
    is process-global and `tmp_path` is unique per test, so without a reset a
    LATER test using the (astronomically unlikely but not impossible)
    reused/short path, or a test that constructs `build_embedding_matrix`
    against a shared fixture path, could read back a stale matrix left by an
    earlier test.
    """
    with _matrix_cache_lock:
        _matrix_cache.clear()
