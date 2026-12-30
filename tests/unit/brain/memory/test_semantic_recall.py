"""Tests for brain.memory.semantic_recall — Stage 3 (semantic-PRIMARY
retrieval) + #231 RERANKER RE-ARCHITECTURE (floor-gated standout selection,
replacing the cosine-era per-persona calibration/shape classifier).

Covers the pure floor-gating/surfacing-tier logic directly (cheap, exact
boundary control at 5/6/9/10 candidates) and the candidate-pool builder's
warm-up/scoring-safety/state-filter contract. The end-to-end #88 case, the
surfacing tiers wired through the real recall block, and the recall-counter
tick semantics are covered as integration tests through
`brain.chat.prompt._build_recall_block` in
`tests/unit/brain/chat/test_semantic_primary_recall.py` — this file is the
unit layer underneath that.
"""

from __future__ import annotations

import json
import uuid
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pytest

import brain.memory.semantic_recall as semantic_recall_mod
from brain.bridge import model_tier
from brain.dev_constants import RERANK_MIN_REAL_CANDIDATES
from brain.memory.embedding_matrix import EmbeddingMatrix
from brain.memory.embeddings import FakeEmbeddingProvider
from brain.memory.reranker import ANCHOR_POOL, FakeRerankerProvider
from brain.memory.semantic_recall import (
    FULL_INJECT_STANDOUT_MAX,
    MAX_STANDOUT_COUNT,
    build_semantic_candidate_pool,
    run_semantic_recall,
    select_standouts,
)
from brain.memory.store import Memory, MemoryStore

_TEST_MODEL_ID = "fake-test-model"
# The seeded row vectors have the query embedder's dimension (the suite's
# default fake embedder). Name-recall fix R6 (plan P-23) scores the pool with
# one matrix product, which needs the two to agree; the old per-row
# `cosine_similarity` returned 0.0 for a zero vector before looking at its
# length, so these tests used to seed an unrelated 384.
_SEED_DIM = FakeEmbeddingProvider().embedding_dim()

# F2a inc8 cutover: `select_standouts` takes the floor as an explicit
# parameter now (no more module-level `RERANK_FLOOR`) — this is an
# arbitrary reference value for the pure floor-gating unit tests below, with
# no production significance (mirrors the deleted constant's numeric value
# only for continuity with this file's existing test data, not because it
# means anything here).
_TEST_FLOOR = -9.25
# `FakeRerankerProvider().model_id()` is always this literal string
# (`brain/memory/reranker.py`) — the model_id `run_semantic_recall`/
# `_semantic_top_k` key their `store.get_reranker_floor` lookup on whenever
# a test lets the suite's default fake reranker provider run.
_FAKE_RERANKER_MODEL_ID = "fake-reranker"


def _seed_floor(
    store: MemoryStore, floor: float = _TEST_FLOOR, *, model_id: str = _FAKE_RERANKER_MODEL_ID
) -> None:
    """Write a calibrated floor row directly (F2a inc8: `run_semantic_recall`
    now reads `store.get_reranker_floor(reranker_provider.model_id())` live
    instead of a module constant) — the integration-style `run_semantic_
    recall` tests below need a row present before they can get a CONCLUSIVE
    result."""
    store.write_reranker_floor(
        model_id, floor=floor, raw_fit_floor=floor, sample_pairs=10, is_cold_start=False
    )


def _seed_row_vector(store: MemoryStore, memory_id: str, vec: np.ndarray, *, model_id: str = _TEST_MODEL_ID) -> None:
    """F1 #259 step 2/3: write a vector directly onto a row's `embedding` /
    `embedding_model_id` columns — the matrix reads THIS (the memories.db
    row), not the old content-hash `embeddings.db` cache these tests used to
    seed. Bypasses the real provider entirely: these tests exercise the pool
    builder / fail-soft plumbing against a KNOWN vector, not a real embed."""
    store._conn.execute(  # noqa: SLF001
        "UPDATE memories SET embedding = ?, embedding_model_id = ? WHERE id = ?",
        (np.asarray(vec, dtype=np.float32).tobytes(), model_id, memory_id),
    )
    store._conn.commit()  # noqa: SLF001


def _align_embedding_tier(monkeypatch: pytest.MonkeyPatch, model_id: str = _TEST_MODEL_ID) -> None:
    """`run_semantic_recall` sources its matrix via `build_embedding_matrix`,
    which derives the matrix's filter model_id from
    `model_tier.model_for_tier(TIER_EMBEDDING)` (F1 #259 step 0) — NOT from
    whatever provider `build_embedding_provider()` is monkeypatched to for a
    given test. A test that seeds rows under `_TEST_MODEL_ID` and drives the
    REAL `run_semantic_recall` (as opposed to constructing its own
    `EmbeddingMatrix` directly, like the pool-builder tests below) must align
    the two so the matrix's lazy-build filter actually matches the seeded
    rows — otherwise the first `matrix.get`/`snapshot()` reloads from disk
    filtered to the (unrelated) real production model id, finds nothing, and
    silently discards whatever this test put there."""
    monkeypatch.setitem(model_tier.LOCAL_MODEL_IDS, model_tier.TIER_EMBEDDING, model_id)


def _mem(store: MemoryStore, content: str, *, state: str = "active") -> Memory:
    m = Memory(
        id=str(uuid.uuid4()),
        content=content,
        memory_type="event",
        domain="d",
        created_at=datetime.now(UTC),
        importance=1.0,
        state=state,
    )
    store.create(m)
    return m


# Name-recall fix R1 (S5/S23): a rerank runs only with at least
# RERANK_MIN_REAL_CANDIDATES real candidates in the pool, so a test that
# drives `run_semantic_recall` through the reranker pads a smaller pool with
# filler memories the fake reranker leaves unscored (its far-below-any-floor
# default), which therefore never surface.
_FILLER_PREFIX = "unscored filler memory"
# Anchors (appended on top of every rerank since R1) scored at 0.0, so the
# anchor median is 0.0 and each scripted score's normalized value equals the
# raw value these tests script against the seeded floor.
_ANCHORS_AT_ZERO = dict.fromkeys(ANCHOR_POOL, 0.0)


def _pad_to_rerank_minimum(store: MemoryStore, have: int) -> list[Memory]:
    fillers = []
    for i in range(RERANK_MIN_REAL_CANDIDATES - have):
        filler = _mem(store, f"{_FILLER_PREFIX} {i}")
        _seed_row_vector(store, filler.id, np.zeros(_SEED_DIM, dtype=np.float32))
        fillers.append(filler)
    return fillers


def _fillers(store: MemoryStore) -> list[Memory]:
    return [m for m in store.list_active() if m.content.startswith(_FILLER_PREFIX)]


# ---------------------------------------------------------------------------
# select_standouts — floor filtering
# ---------------------------------------------------------------------------


def test_nothing_clears_the_floor_returns_none() -> None:
    scored = [("a", _TEST_FLOOR - 5.0), ("b", _TEST_FLOOR - 1.0)]
    assert select_standouts(scored, _TEST_FLOOR) is None


def test_a_below_floor_candidate_never_enters_the_standout_set() -> None:
    scored = [("a", _TEST_FLOOR + 1.0), ("b", _TEST_FLOOR - 0.01)]
    tiers = select_standouts(scored, _TEST_FLOOR)
    assert tiers is not None
    assert tiers.full_ids == ["a"]
    assert tiers.snippet_ids == []


def test_a_score_exactly_at_the_floor_clears_it() -> None:
    """The floor comparison is >=, not > — a candidate scoring exactly at
    the floor counts as a standout, matching the pre-#231 classifier's own
    `< calibration.floor` (strict) exclusion rule."""
    scored = [("a", _TEST_FLOOR)]
    tiers = select_standouts(scored, _TEST_FLOOR)
    assert tiers is not None
    assert tiers.full_ids == ["a"]


# ---------------------------------------------------------------------------
# select_standouts — boundary counts (5 / 6 / 9 / 10+)
# ---------------------------------------------------------------------------


def _above_floor_scores(n: int, *, top: float = 5.0, step: float = 0.5) -> list[float]:
    """n scores, each clearing `_TEST_FLOOR` (the floor no longer cares
    about the GAP between them — every above-floor candidate is a
    standout)."""
    return [top - i * step for i in range(n)]


@pytest.mark.parametrize("n", [1, 5])
def test_le_5_standouts_all_full(n: int) -> None:
    scores = _above_floor_scores(n)
    scored = [(f"m{i}", s) for i, s in enumerate(scores)]
    tiers = select_standouts(scored, _TEST_FLOOR)
    assert tiers is not None
    assert tiers.full_ids == [f"m{i}" for i in range(n)]
    assert tiers.snippet_ids == []


@pytest.mark.parametrize("n", [6, 9])
def test_6_to_9_standouts_top5_full_rest_snippet(n: int) -> None:
    scores = _above_floor_scores(n)
    scored = [(f"m{i}", s) for i, s in enumerate(scores)]
    tiers = select_standouts(scored, _TEST_FLOOR)
    assert tiers is not None
    assert tiers.full_ids == [f"m{i}" for i in range(FULL_INJECT_STANDOUT_MAX)]
    assert tiers.snippet_ids == [f"m{i}" for i in range(FULL_INJECT_STANDOUT_MAX, n)]


def test_10_or_more_above_floor_caps_at_max_standout_count_not_lexical() -> None:
    """#231 correction: the old cosine-era '10+ = clump -> lexical' bucket
    is DROPPED. A trustworthy per-candidate reranker floor means 10+
    above-floor candidates are 10+ genuinely relevant results -- capped at
    MAX_STANDOUT_COUNT (top 5 full + 4 snippet), never demoted to the
    lexical fallback."""
    scores = _above_floor_scores(12)
    scored = [(f"m{i}", s) for i, s in enumerate(scores)]
    tiers = select_standouts(scored, _TEST_FLOOR)
    assert tiers is not None
    assert tiers.full_ids == [f"m{i}" for i in range(FULL_INJECT_STANDOUT_MAX)]
    assert tiers.snippet_ids == [f"m{i}" for i in range(FULL_INJECT_STANDOUT_MAX, MAX_STANDOUT_COUNT)]
    assert len(tiers.full_ids) + len(tiers.snippet_ids) == MAX_STANDOUT_COUNT


def test_surfacing_tier_ids_are_in_reranker_selection_order() -> None:
    """full/snippet ids come out highest-reranker-score-first — presentation
    re-ordering is the CALLER's job (prompt.py), not this function's."""
    scores = _above_floor_scores(6)
    scored = [(f"m{i}", s) for i, s in enumerate(scores)]
    tiers = select_standouts(scored, _TEST_FLOOR)
    assert tiers is not None
    assert tiers.full_ids == sorted(tiers.full_ids, key=lambda mid: -dict(scored)[mid])
    assert tiers.snippet_ids == sorted(tiers.snippet_ids, key=lambda mid: -dict(scored)[mid])


# ---------------------------------------------------------------------------
# build_semantic_candidate_pool — warm-up + bump-free scoring + #231
# fold-in fix (b): state=='active' filter.
# ---------------------------------------------------------------------------


def test_empty_cache_yields_empty_pool_no_active_scan(tmp_path: Path) -> None:
    """Warm-up / cold-start: a matrix with nothing embedded yet must
    short-circuit to an empty pool without even scanning list_active()."""
    store = MemoryStore(tmp_path / "memories.db")
    _mem(store, "some memory nobody has embedded yet")
    matrix = EmbeddingMatrix(store.db_path, model_id=_TEST_MODEL_ID)
    pool = build_semantic_candidate_pool(store, matrix)
    assert pool == {}


def test_pool_only_includes_memories_with_a_cached_vector(tmp_path: Path) -> None:
    """A memory whose row has no embedding yet (embed-on-write / backfill
    hasn't reached it) is simply absent from the pool — the pool builder
    reads only what the matrix already has, it never computes a new embed
    itself (the matrix primitive has no embed capability at all)."""
    store = MemoryStore(tmp_path / "memories.db")
    embedded = _mem(store, "this one is already embedded")
    not_embedded = _mem(store, "this one is NOT embedded yet")
    _seed_row_vector(store, embedded.id, np.zeros(_SEED_DIM, dtype=np.float32))

    matrix = EmbeddingMatrix(store.db_path, model_id=_TEST_MODEL_ID)
    pool = build_semantic_candidate_pool(store, matrix)

    assert embedded.id in pool
    assert not_embedded.id not in pool


def test_pool_excludes_fading_state_memories_even_if_cached(tmp_path: Path) -> None:
    """#231 fold-in fix (b): a memory in state='fading' is still active=1
    (list_active() filters only the deactivation flag), so without this
    filter it could enter the semantic pool and double-render/double-bump
    alongside the separately-computed fading partition. The pool must
    filter to state=='active'.

    NOTE: ``store.create()`` does not persist an arbitrary ``Memory.state``
    passed to it (schema column ``state`` isn't in its INSERT column list;
    every row lands ``state='active'`` regardless of the dataclass value) —
    the only real way a memory transitions to ``state='fading'`` is the
    production path, ``store.fade(id, summary=...)``, which is what every
    other fading-memory test in this suite uses (see e.g.
    tests/unit/brain/memory/test_store.py, tests/unit/brain/chat/
    test_prompt.py). Mirror that here rather than constructing a Memory with
    state='fading' directly, which would silently exercise a state create()
    can never actually produce.

    Seeds vectors directly onto the rows AFTER `fade()` runs — `fade()` now
    synchronously re-embeds as an F1 #259 step 5 side effect (via the real,
    suite-faked provider), so seeding afterward pins the exact vector +
    model_id this test controls rather than depending on that side effect's
    output."""
    store = MemoryStore(tmp_path / "memories.db")
    active_mem = _mem(store, "an active memory")
    fading_mem = _mem(store, "the original content before it faded")
    fading_summary = "a softened fading memory"
    store.fade(fading_mem.id, summary=fading_summary)

    _seed_row_vector(store, active_mem.id, np.zeros(_SEED_DIM, dtype=np.float32))
    _seed_row_vector(store, fading_mem.id, np.ones(_SEED_DIM, dtype=np.float32))

    matrix = EmbeddingMatrix(store.db_path, model_id=_TEST_MODEL_ID)
    pool = build_semantic_candidate_pool(store, matrix)

    assert active_mem.id in pool
    assert fading_mem.id not in pool, "a state='fading' memory must never enter the semantic pool"


def test_pool_build_never_bumps_recall_count(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path / "memories.db")
    m = _mem(store, "scored but maybe not surfaced")
    before = store._conn.execute(  # noqa: SLF001
        "SELECT recall_count FROM memories WHERE id = ?", (m.id,)
    ).fetchone()[0]

    _seed_row_vector(store, m.id, np.zeros(_SEED_DIM, dtype=np.float32))
    matrix = EmbeddingMatrix(store.db_path, model_id=_TEST_MODEL_ID)
    build_semantic_candidate_pool(store, matrix)

    after = store._conn.execute(  # noqa: SLF001
        "SELECT recall_count FROM memories WHERE id = ?", (m.id,)
    ).fetchone()[0]
    assert after == before, "scoring/pool-building must never tick recall_count"


# ---------------------------------------------------------------------------
# run_semantic_recall — fail-soft contract (module docstring: "ANY failure
# ... must never break recall"). Regression coverage for the defect where
# only the cache-open and query-embed steps were individually wrapped in
# try/except; everything after (pool build, cosine scoring, reranking,
# floor-gating) sat inside a bare try/finally with NO except, so an
# exception there propagated straight out of run_semantic_recall instead of
# demoting the turn to the lexical fallback.
# ---------------------------------------------------------------------------


def test_run_semantic_recall_is_fail_soft_when_pool_build_raises(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A failure inside the candidate-pool read (e.g. a real
    `sqlite3.OperationalError: database is locked` from the store, plausible
    given the supervisor's background-thread embedding backfill racing this
    call) must not propagate -- run_semantic_recall must catch it and return
    None, exactly like the already-caught cache-open/query-embed failures.
    (Name-recall fix R6, plan P-27: the pool is read by the lean
    `active_state_memory_types` SELECT; the matrix holds a vector, so the read
    is actually reached.)"""
    reached: list[bool] = []

    def _raise(self: MemoryStore, min_chars: int) -> tuple:
        reached.append(True)
        raise RuntimeError("sqlite3.OperationalError: database is locked (simulated)")

    monkeypatch.setattr(MemoryStore, "active_state_memory_types", _raise)
    _align_embedding_tier(monkeypatch)

    store = MemoryStore(tmp_path / "memories.db")
    mem = _mem(store, "something the pool build never gets a chance to see")
    _seed_row_vector(store, mem.id, np.ones(_SEED_DIM, dtype=np.float32))

    result = run_semantic_recall(store, tmp_path, "any query")

    assert reached, "the pool read must have been reached (else the test is vacuous)"
    assert result is None, "a pool-build failure must demote this turn to the lexical fallback, not raise"


def test_run_semantic_recall_is_fail_soft_when_scoring_raises(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Same contract, but the failure is AFTER a non-empty pool is built —
    inside cosine scoring — proving the catch covers the whole body, not
    just the pool-build call specifically. Seeds the vector directly onto
    the row and aligns `model_tier`'s embedding tier to the seeded model id
    (`_align_embedding_tier`) so `run_semantic_recall`'s internal
    `build_embedding_matrix` lazy-build actually finds it — a mismatched
    model id would make the pool come back empty and never reach scoring at
    all (see `_align_embedding_tier`'s docstring)."""

    reached: list[bool] = []

    def _raise_cosine(*args: object, **kwargs: object) -> list:
        reached.append(True)
        raise RuntimeError("simulated scoring failure")

    # Name-recall fix R6 (plan P-23): scoring is one matrix product per query
    # followed by the coarse-cut walk; the failure is injected in the walk.
    monkeypatch.setattr(semantic_recall_mod, "_walk_coarse_cut", _raise_cosine)
    _align_embedding_tier(monkeypatch)

    store = MemoryStore(tmp_path / "memories.db")
    mem = _mem(store, "a memory that DOES have a cached vector")
    _seed_row_vector(store, mem.id, np.zeros(_SEED_DIM, dtype=np.float32))
    _pad_to_rerank_minimum(store, 1)

    result = run_semantic_recall(store, tmp_path, "any query")

    assert reached, "scoring must have been reached (else the test is vacuous)"
    assert result is None, "a scoring failure must demote this turn to the lexical fallback, not raise"


def test_run_semantic_recall_is_fail_soft_when_reranker_raises(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A reranker failure never raises. Name-recall fix R2 (spec §2): it no
    longer demotes straight to the lexical fallback: the turn takes the
    COSINE path, gated by the cosine floor (results in
    `test_no_rerank_cosine_path.py`). The suite's default cosine floor never
    clears, so here that means no semantic result: the keyword fallback."""

    class _BoomReranker(FakeRerankerProvider):
        def rerank(self, query: str, documents: list[str]):
            raise RuntimeError("simulated reranker failure")

    # semantic_recall.py calls `reranker_mod.build_reranker_provider()` — a
    # dynamic attribute lookup on the imported `reranker` MODULE at call
    # time (`from brain.memory import reranker as reranker_mod`), not a
    # name bound directly into semantic_recall's own namespace. Patch the
    # attribute on the reranker module itself (mirrors how conftest.py's
    # own `_fake_reranker_provider_by_default` fixture patches it).
    monkeypatch.setattr(
        "brain.memory.reranker.build_reranker_provider", lambda **kwargs: _BoomReranker()
    )
    _align_embedding_tier(monkeypatch)

    store = MemoryStore(tmp_path / "memories.db")
    mem = _mem(store, "a memory that DOES have a cached vector")
    _seed_row_vector(store, mem.id, np.zeros(_SEED_DIM, dtype=np.float32))
    _pad_to_rerank_minimum(store, 1)

    result = run_semantic_recall(store, tmp_path, "any query")

    assert result is None, "a reranker failure must not raise (cosine path, never-clearing default floor)"


# ---------------------------------------------------------------------------
# calibration-log write (F2a #250 inc4, spec Section 4 / acceptance #5) —
# every conclusive recall turn logs the REAL query + already-computed
# candidate ids/scores, and a logging failure must never demote a good
# semantic result to the lexical fallback.
# ---------------------------------------------------------------------------


def test_run_semantic_recall_writes_one_calibration_log_row_with_real_query(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A conclusive recall turn writes exactly one `calibration_log` row:
    the literal raw query string (byte-identical, never reconstructed —
    acceptance #5), the turn's candidate ids + reranker scores (the
    ALREADY-COMPUTED rerank output, reused as-is), and the reranker's
    model_id. The tie-break label columns (Section 6/F2c) start null."""
    content = "a memory that clears the floor"
    query = "  query with odd\twhitespace and Ünicode  "

    monkeypatch.setattr(
        "brain.memory.reranker.build_reranker_provider",
        lambda **kwargs: FakeRerankerProvider(scores={**_ANCHORS_AT_ZERO, content: _TEST_FLOOR + 1.0}),
    )
    _align_embedding_tier(monkeypatch)

    store = MemoryStore(tmp_path / "memories.db")
    _seed_floor(store)
    mem = _mem(store, content)
    _seed_row_vector(store, mem.id, np.zeros(_SEED_DIM, dtype=np.float32))
    _pad_to_rerank_minimum(store, 1)

    result = run_semantic_recall(store, tmp_path, query)

    assert result is not None
    rows = store._conn.execute(  # noqa: SLF001
        "SELECT query, candidate_ids, reranker_scores, reranker_model_id, "
        "day_bucket, local_judge_label, haiku_label FROM calibration_log"
    ).fetchall()
    assert len(rows) == 1, "exactly one calibration row per recall turn"
    row = rows[0]
    assert row["query"] == query, "logged query must be byte-identical to the literal recall-call argument"
    candidate_ids = json.loads(row["candidate_ids"])
    scores = json.loads(row["reranker_scores"])
    assert mem.id in candidate_ids
    assert scores[candidate_ids.index(mem.id)] == pytest.approx(_TEST_FLOOR + 1.0)
    assert row["reranker_model_id"] == "fake-reranker"  # FakeRerankerProvider.model_id()
    assert row["day_bucket"]  # populated, non-empty
    assert row["local_judge_label"] is None
    assert row["haiku_label"] is None


def test_run_semantic_recall_logs_candidate_docs_as_recall_time_snapshot(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """F2c inc1 (data foundation only, spec §3 Addition B — BITE test): the
    logged `candidate_docs` column must hold the RECALL-TIME doc text
    (`real_documents`, positionally aligned with `candidate_ids` the same
    way `reranker_scores` already is), NOT a later re-fetch from `memories`
    — editing the stored memory's content AFTER the recall turn that logged
    it must NOT change what the calibration row already persisted. This is
    the exact drift `store.log_calibration_sample`'s docstring calls out:
    a label-time re-fetch would silently pick up post-recall edits.

    Seeds TWO candidates (not one): with a single candidate, a positional
    mix-up of `candidate_docs` relative to `candidate_ids` (e.g. an
    accidental reorder of one of the two lists before the log write) is
    invisible — reversing a 1-element list is a no-op. Two distinct
    candidates make the alignment check below actually bite: each logged
    doc must land at the same index as the id of the memory it came from,
    not merely be *a* content string that appears somewhere in the row."""
    original_content = "a memory that clears the floor, before any edit"
    edited_content = "a memory that clears the floor, AFTER being edited"
    other_content = "a second, distinct candidate that is never edited"
    query = "any query"

    monkeypatch.setattr(
        "brain.memory.reranker.build_reranker_provider",
        lambda **kwargs: FakeRerankerProvider(
            scores={
                **_ANCHORS_AT_ZERO,
                original_content: _TEST_FLOOR + 1.0, other_content: _TEST_FLOOR + 0.5}
        ),
    )
    _align_embedding_tier(monkeypatch)

    store = MemoryStore(tmp_path / "memories.db")
    _seed_floor(store)
    mem = _mem(store, original_content)
    other = _mem(store, other_content)
    _seed_row_vector(store, mem.id, np.zeros(_SEED_DIM, dtype=np.float32))
    _seed_row_vector(store, other.id, np.zeros(_SEED_DIM, dtype=np.float32))
    _pad_to_rerank_minimum(store, 2)

    result = run_semantic_recall(store, tmp_path, query)
    assert result is not None

    # Edit the memory's content AFTER the recall turn already logged it —
    # simulates the days-later drift between recall time and F2c's
    # eventual weekly consume.
    store.update(mem.id, content=edited_content)

    row = store._conn.execute(  # noqa: SLF001
        "SELECT candidate_ids, candidate_docs FROM calibration_log"
    ).fetchone()
    candidate_ids = json.loads(row["candidate_ids"])
    candidate_docs = json.loads(row["candidate_docs"])
    assert len(candidate_docs) == len(candidate_ids), "candidate_docs must be 1:1 with candidate_ids"
    assert {mem.id, other.id} <= set(candidate_ids), (
        "test precondition: both seeded candidates must have been scored"
    )

    # Positional alignment: the doc at each index must be the RECALL-TIME
    # content of the memory whose id sits at that same index — not some
    # other candidate's content shifted into its slot by a reorder.
    expected_content_by_id = {mem.id: original_content, other.id: other_content}
    expected_content_by_id.update({f.id: f.content for f in _fillers(store)})
    for cand_id, cand_doc in zip(candidate_ids, candidate_docs, strict=True):
        assert cand_doc == expected_content_by_id[cand_id], (
            "candidate_docs must be positionally aligned with candidate_ids — the doc logged at "
            f"this position must be memory {cand_id!r}'s own recall-time content"
        )

    idx = candidate_ids.index(mem.id)
    assert candidate_docs[idx] == original_content, (
        "the persisted snapshot must be the RECALL-TIME text, unaffected by a later content edit"
    )
    assert candidate_docs[idx] != edited_content

    # And the live row itself really did change, proving this is a genuine
    # snapshot-vs-live-drift check, not a no-op comparison.
    live = store.get(mem.id, bump=False)
    assert live is not None
    assert live.content == edited_content


def test_calibration_log_write_failure_does_not_break_recall(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A logging failure must never demote a good semantic result to the
    lexical fallback — it only loses that one turn's calibration row. The
    write is wrapped in its OWN try/except, separate from the outer
    fail-soft catch that governs the rest of the recall path."""
    content = "a memory that clears the floor"
    monkeypatch.setattr(
        "brain.memory.reranker.build_reranker_provider",
        lambda **kwargs: FakeRerankerProvider(scores={**_ANCHORS_AT_ZERO, content: _TEST_FLOOR + 1.0}),
    )
    _align_embedding_tier(monkeypatch)

    def _boom(*args: object, **kwargs: object) -> None:
        raise RuntimeError("simulated calibration-log write failure")

    monkeypatch.setattr(MemoryStore, "log_calibration_sample", _boom)

    store = MemoryStore(tmp_path / "memories.db")
    _seed_floor(store)
    mem = _mem(store, content)
    _seed_row_vector(store, mem.id, np.zeros(_SEED_DIM, dtype=np.float32))
    _pad_to_rerank_minimum(store, 1)

    result = run_semantic_recall(store, tmp_path, "any query")

    assert result is not None, "a calibration-log write failure must not fall back to lexical"
    assert mem.id in [m.id for m in result.full]


# ---------------------------------------------------------------------------
# F2a inc8 (#250 §7/§8 cutover) — the calibrated-floor read itself: the
# keep/abstain sides of a real floor comparison, the "no row yet" fallback,
# and fail-soft when the read raises. Each test must genuinely BITE: the
# keep/abstain pair proves the floor value is actually READ and actually
# GATES (not merely present), and the no-row/raise tests prove neither case
# crashes a turn or silently invents a floor.
# ---------------------------------------------------------------------------


def test_run_semantic_recall_uses_the_calibrated_floor_to_keep_a_candidate(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A candidate scoring ABOVE the persisted calibrated floor is surfaced
    — proves the floor value written via `store.write_reranker_floor` is
    the one actually consulted (not some other value/the deleted constant)."""
    content = "a memory scored just above the calibrated floor"
    seeded_floor = 2.5  # an arbitrary value, deliberately far from _TEST_FLOOR,
    # so this test could not pass by accident against a stale/wrong floor.
    monkeypatch.setattr(
        "brain.memory.reranker.build_reranker_provider",
        lambda **kwargs: FakeRerankerProvider(scores={**_ANCHORS_AT_ZERO, content: seeded_floor + 0.01}),
    )
    _align_embedding_tier(monkeypatch)

    store = MemoryStore(tmp_path / "memories.db")
    _seed_floor(store, seeded_floor)
    mem = _mem(store, content)
    _seed_row_vector(store, mem.id, np.zeros(_SEED_DIM, dtype=np.float32))
    _pad_to_rerank_minimum(store, 1)

    result = run_semantic_recall(store, tmp_path, "any query")

    assert result is not None, "a score just above the SEEDED floor must surface, not abstain"
    assert mem.id in [m.id for m in result.full]


def test_run_semantic_recall_uses_the_calibrated_floor_to_abstain(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A candidate scoring BELOW the persisted calibrated floor is dropped
    -> INCONCLUSIVE -> falls back to lexical. Same seeded floor as the
    keep-side test above, only the score moves — proves the comparison is a
    genuine two-sided gate, not e.g. an accidental always-True/always-False
    stub."""
    content = "a memory scored just below the calibrated floor"
    seeded_floor = 2.5
    monkeypatch.setattr(
        "brain.memory.reranker.build_reranker_provider",
        lambda **kwargs: FakeRerankerProvider(scores={**_ANCHORS_AT_ZERO, content: seeded_floor - 0.01}),
    )
    _align_embedding_tier(monkeypatch)

    store = MemoryStore(tmp_path / "memories.db")
    _seed_floor(store, seeded_floor)
    mem = _mem(store, content)
    _seed_row_vector(store, mem.id, np.zeros(_SEED_DIM, dtype=np.float32))
    _pad_to_rerank_minimum(store, 1)

    result = run_semantic_recall(store, tmp_path, "any query")

    assert result is None, "a score just below the SEEDED floor must abstain, not surface"


def test_run_semantic_recall_uses_the_bootstrap_floor_when_no_row_exists_yet(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """F2a inc8 (#250 §7 UPDATED, Roy 2026-09-18 bootstrap-floor ruling) —
    REPLACES the pre-ruling `test_run_semantic_recall_falls_back_to_lexical_
    when_no_floor_row_exists`, whose premise ("no row -> lexical") this
    ruling explicitly overturns: "no floor -> lexical" permanently coupled
    semantic recall's EXISTENCE to the daily calibration tick ever having
    fired. No `reranker_floor_calibration` row yet for the runtime model_id
    now means `run_semantic_recall` gets a DERIVED bootstrap floor instead —
    a CONCLUSIVE semantic result, not a demotion to lexical. Deliberately
    does NOT call `_seed_floor` — this is the "no row at all" case."""
    content = "a memory that would clear any floor this suite ever seeds"
    monkeypatch.setattr(
        "brain.memory.reranker.build_reranker_provider",
        lambda **kwargs: FakeRerankerProvider(scores={**_ANCHORS_AT_ZERO, content: 1_000.0}),
    )
    _align_embedding_tier(monkeypatch)

    store = MemoryStore(tmp_path / "memories.db")
    mem = _mem(store, content)
    _seed_row_vector(store, mem.id, np.zeros(_SEED_DIM, dtype=np.float32))
    _pad_to_rerank_minimum(store, 1)

    # S85 (revised): the bootstrap is computed at process start, never by a read.
    from brain.memory import floor_calibration

    assert store.get_reranker_floor("fake-reranker") is None, "a read never computes it"
    assert floor_calibration.run_rerank_bootstrap("fake-reranker") is not None
    floor = store.get_reranker_floor("fake-reranker")
    assert floor is not None, "test precondition: no persisted row, but a bootstrap must be served"
    assert floor["updated_at"] is None, "test precondition: this must be the transient bootstrap"

    result = run_semantic_recall(store, tmp_path, "any query")

    assert result is not None, (
        "no persisted floor row must no longer demote to lexical — the bootstrap floor makes "
        "this turn's well-above-any-plausible-floor score CONCLUSIVE"
    )
    assert mem.id in result.scores

    count = store._conn.execute(  # noqa: SLF001
        "SELECT COUNT(*) AS n FROM reranker_floor_calibration"
    ).fetchone()["n"]
    assert count == 0, "reading/using the bootstrap floor must never persist a row"


def test_run_semantic_recall_has_no_semantic_result_when_the_rerank_bootstrap_fails_and_the_cosine_floor_never_clears(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The bootstrap floor's OWN fail-soft path (spec Section 7: the
    bootstrap computation itself must never crash a turn): if deriving the
    bootstrap raises (a reranker load/fit failure), `get_reranker_floor`
    degrades to the pre-ruling `None` contract, and `run_semantic_recall`
    (name-recall fix R2) takes the cosine path instead of demoting straight
    to lexical; the suite's never-clearing default cosine floor leaves that
    turn with no semantic result."""
    content = "a memory that would clear any floor this suite ever seeds"
    monkeypatch.setattr(
        "brain.memory.reranker.build_reranker_provider",
        lambda **kwargs: FakeRerankerProvider(scores={**_ANCHORS_AT_ZERO, content: 1_000.0}),
    )

    def _boom(model_id: str):
        raise RuntimeError("simulated bootstrap reranker provider failure")

    monkeypatch.setattr("brain.memory.reranker._bootstrap_reranker_provider", _boom)
    _align_embedding_tier(monkeypatch)

    store = MemoryStore(tmp_path / "memories.db")
    mem = _mem(store, content)
    _seed_row_vector(store, mem.id, np.zeros(_SEED_DIM, dtype=np.float32))
    _pad_to_rerank_minimum(store, 1)

    assert store.get_reranker_floor("fake-reranker") is None, (
        "test precondition: a failed bootstrap computation must degrade to None"
    )

    result = run_semantic_recall(store, tmp_path, "any query")

    assert result is None, "a failed rerank bootstrap must not crash (cosine path, never-clearing default floor)"


def test_run_semantic_recall_is_fail_soft_when_floor_read_raises(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A `store.get_reranker_floor` failure (e.g. a transient sqlite error)
    must never propagate out of `run_semantic_recall` (R2: it makes this a
    cosine-path turn; the suite's never-clearing default cosine floor leaves
    no semantic result, i.e. the lexical fallback)."""
    content = "a memory that DOES have a cached vector"
    monkeypatch.setattr(
        "brain.memory.reranker.build_reranker_provider",
        lambda **kwargs: FakeRerankerProvider(scores={**_ANCHORS_AT_ZERO, content: 1_000.0}),
    )
    _align_embedding_tier(monkeypatch)

    def _boom(self: MemoryStore, reranker_model_id: str) -> None:
        raise RuntimeError("simulated get_reranker_floor failure")

    monkeypatch.setattr(MemoryStore, "get_reranker_floor", _boom)

    store = MemoryStore(tmp_path / "memories.db")
    mem = _mem(store, content)
    _seed_row_vector(store, mem.id, np.zeros(_SEED_DIM, dtype=np.float32))
    _pad_to_rerank_minimum(store, 1)

    result = run_semantic_recall(store, tmp_path, "any query")

    assert result is None, "a floor-read failure must not raise (cosine path, never-clearing default floor)"


