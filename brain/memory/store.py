"""Memory dataclass + SQLite-backed MemoryStore.

Design per spec Section 4.1 (brain/memory/store.py) and Section 10.1
(SQLite data layer replaces OG JSON/numpy files).

Memory is the canonical record type. MemoryStore is the CRUD surface over
a single SQLite database containing the `memories` table. Tasks 3-5 add
sibling modules (embeddings, hebbian, search) that read from and strengthen
this store.
"""

from __future__ import annotations

import functools
import itertools
import json
import logging
import math
import re
import sqlite3
import sys
import uuid
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple, Protocol

import numpy as np

from brain import dev_constants, tunables
from brain.health.integrity_retry import DATABASE_FAULTS
from brain.memory import cost_series
from brain.memory.floor_calibration import RETENTION_WINDOW_DAYS_DEFAULT
from brain.utils.log_throttle import warn_throttled
from brain.utils.sqlite_open import (
    OpenProfile,
    drop_search_index,
    hand_over_a_search_index,
    mend_transaction,
    open_store_connection,
    rebuild_search_index,
    save_past_a_damaged_index,
    search_index_is_the_app_s,
    unrecorded_transaction,
)
from brain.utils.time import lenient_utc

if TYPE_CHECKING:
    from brain.emotion.vocabulary_access import FeelingsCheck

logger = logging.getLogger(__name__)

# F2a (#250 inc5, FINALIZED inc7, SHRUNK pre-flip revision Change 1):
# calibration_log retention window (spec Section 5 / acceptance 5b). inc5
# shipped this as a PROVISIONAL flat 14.0 placeholder; inc7 replaced it with
# a derived max(sample-drawable-days, drift-responsiveness) formula sized to
# cover the (then-pooled) multi-day fit. Change 1 re-points the fit to read
# only the MOST RECENTLY COMPLETED DAY (`MemoryStore.labeled_calibration_
# pairs`, day-scoped), so retention no longer needs to cover a multi-day
# accumulation window — only today's in-progress bucket, yesterday's (the
# day actually read), and a small safety buffer. See
# `floor_calibration.derive_retention_window_days` for the current
# derivation, imported here as `RETENTION_WINDOW_DAYS_DEFAULT`. The
# derivation's one home stays in floor_calibration.py; this module keeps
# owning the tunable KEY (`calibration.retention_window_days`) and `prune_
# calibration_log`'s contract, unchanged from inc5. A value an operator set in
# tunables.toml is unaffected by this swap from a flat default to a derived
# one.
CALIBRATION_LOG_RETENTION_WINDOW_DAYS: float = tunables.register(
    "calibration.retention_window_days", RETENTION_WINDOW_DAYS_DEFAULT,
    description="Days of recall history kept for tuning the memory score cutoff. The app works out the default.",
)

# F2b (#276 §5): the score scale every `calibration_log` row `log_
# calibration_sample` writes FROM HERE ON is stamped with — a single named
# constant (never a bare string literal at either the write site or the
# fit-sample filter site) so the two stay in lockstep by construction. Once
# F2b ships, `reranker_scores` is always the per-query anchor-normalized
# value (`brain.memory.reranker.normalize_against_anchors`), never the raw
# cross-encoder score — see the `calibration_log` schema comment above for
# why the two scales must never be mixed into one floor fit.
CALIBRATION_SCORE_SCALE = "normalized"

# Name-recall fix R2 (spec §2, S25/S38/S60): the OTHER scale a `calibration_log`
# row can carry: raw cosine similarities from the no-rerank path (fewer than 5
# real candidates fit or exist, or the reranker failed). The two scales are
# never mixed in a fit: `labeled_calibration_pairs` takes the scale it fits,
# and the cosine floor lives in its own table (`cosine_floor_calibration`).
COSINE_SCORE_SCALE = "cosine"


def _haiku_decision_count(haiku_label_json: str | None) -> int:
    """Number of Haiku decisions a `calibration_log` row carries: its non-None
    `haiku_label` POSITIONS (F2c spec §2's pinned counting unit — NOT "the
    column is non-NULL", since `write_calibration_labels` writes an all-None
    list on every judge-labeled row). The ONE definition shared by the weekly
    gate (`count_new_haiku_decisions`) and the one-week retention hold
    (`_delete_unheld_before`, F2c inc8), so the two can never drift."""
    if haiku_label_json is None:
        return 0
    return sum(1 for label in json.loads(haiku_label_json) if label is not None)


def _selftune_week_cutoff(now: datetime | None) -> str:
    """The rolling one-week cutoff (F2c inc8, spec §3/AC14): `now` minus ONE
    weekly self-tune cadence (`dev_constants.JUDGE_TUNE_INTERVAL_HOURS`, read
    at call time — derived from the weekly cadence, not a second hand-typed
    "7 days"), rendered in the exact text format SQLite's `CURRENT_TIMESTAMP`
    writes into `calibration_log.logged_at` (`YYYY-MM-DD HH:MM:SS`, UTC), so a
    plain string compare against `logged_at` is a correct time compare.

    Rolling on `logged_at` (a timestamp), not `day_bucket` (a date): a date
    compare would keep a row up to ~8 days, and the owner's rule is that
    nothing is kept past a week. Note: this follows the weekly-cadence
    CONSTANT; `supervisor.run_folded`'s `judge_selftune_interval_s` defaults
    to that same constant and differs from it only in tests."""
    ref = now if now is not None else datetime.now(UTC)
    if ref.tzinfo is not None:
        ref = ref.astimezone(UTC)
    return (ref - timedelta(hours=dev_constants.JUDGE_TUNE_INTERVAL_HOURS)).strftime("%Y-%m-%d %H:%M:%S")


def _coerce_utc(ts: str) -> datetime:
    """Parse ISO-8601 timestamp; coerce tz-naive values to UTC.

    Shared by Memory.from_dict and MemoryStore._row_to_memory so both paths
    from storage apply identical naive→UTC handling — no drift risk when a
    third reader (e.g. migrator) is added.
    """
    dt = datetime.fromisoformat(ts)
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=UTC)


def clamp_importance(x: float) -> float:
    """Clamp a raw importance value into the store's [0.0, 10.0] scale.

    Shared boundary guard (P3 retention rework, Change 1): every producer's
    importance, however derived, passes through here before it can reach a
    Memory row. Applied inside Memory.create_new (covers an unclamped
    emotion-sum default, e.g. engines/dream.py's saturated aggregate) AND
    inside migrator/transform.py's Memory.from_stored_row construction (which
    bypasses create_new). One helper, both boundaries: no producer can ever
    emit importance > 10.0, and a legitimate value already in range is
    never altered.
    """
    return min(10.0, max(0.0, float(x)))


def _json_column(value: dict[str, Any]) -> str:
    """Encode a mapping for a JSON text column (``emotions_json``). The batch and
    the refresh writers and the x10 fix share this one encoder, so they add no direct ``json.dumps`` site to ``store.py`` (the
    json-io allowlist's count for this file does not grow)."""
    return json.dumps(value)


def _merge_emotions(target_emotions: dict, cand_emotions: dict) -> dict[str, float]:
    """The emotions of two memories that merge. Each memory goes through the engine's one name-resolution step first
    (`resolve_emotions`: each name in its standard spelling, two spellings of one emotion one entry with their average, every
    value held to 0-10, a value that is not a finite number dropped with a log line). Then an emotion on both memories is the
    average of the two, and an emotion on one memory only is copied (a lone ``Joy`` 5 becomes ``joy`` 5). Each memory counts
    once in the average across the two. Returns a new dict, the target's names first.

    `brain.emotion.engine_utils` is imported here, not at the top: it pulls `brain.utils.memory`, which imports this module.
    """
    from brain.emotion.engine_utils import resolve_emotions

    # "tidy": a merge moves feelings the rows already hold, so it makes no check on her vocabulary (spec section 6: rows keep their keys).
    merged = resolve_emotions(target_emotions, check="tidy")
    for name, value in resolve_emotions(cand_emotions, check="tidy").items():
        merged[name] = (merged[name] + value) / 2 if name in merged else value
    return merged


def _metadata_or_none(raw: object) -> dict[str, Any] | None:
    """The mapping a `metadata_json` value holds, or None when it cannot be read as one.

    An empty value or JSON `null` (what a legacy writer stored) is the empty mapping. Text that is not JSON (or nested past the
    parser's limit, or an integer past its digit limit), or JSON that is not a mapping, is None. The ONE reader of the metadata
    column: `_safe_load_metadata` turns None into `{}` for every ordinary read, and the x10 fix leaves a row whose metadata is None
    alone (a row the writers could not have made; nothing is lost; the row is skipped with a warning).
    """
    if not raw:
        return {}
    try:
        loaded = json.loads(raw)
    except (TypeError, ValueError, RecursionError):
        return None
    if loaded is None:
        return {}
    return loaded if isinstance(loaded, dict) else None


def times_if_finite(value: object, factor: float) -> float | None:
    """`value * factor` for a number (not a bool) whose product is finite, else None.

    One rule for the score of a row and of a queued candidate in the x10 fix: text, a bool, NaN, an infinity, a number whose
    product overflows (a whole number too large for a float, which `json.loads` accepts, raises `OverflowError` here) are None.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        product = value * factor
    except OverflowError:
        return None
    return product if math.isfinite(product) else None


def has_feeling_at_or_above(emotions: object, threshold: float) -> bool:
    """True when `emotions` is a mapping holding a number (not a bool) at or above `threshold`: its largest value is not below it.

    The quiet half of the x10 fix's selection for a queued candidate (the database half selects by the stored peak column): an
    entry already on the 0-10 scale is simply not selected, with no warning, because most queued entries are. NaN is not at or
    above anything; `scaled_small_emotions` then refuses it with a warning.
    """
    return isinstance(emotions, dict) and any(
        isinstance(v, (int, float)) and not isinstance(v, bool) and v >= threshold for v in emotions.values()
    )


def scaled_small_emotions(emotions: object, *, factor: float, threshold: float, where: str) -> dict[str, float] | None:
    """The feelings of one row or queued candidate of the x10 fix, every member held to 0 or more and multiplied by `factor`, or None to leave it.

    THE one multiply rule of the fix, shared by the database half (`_scaled_small_feelings`) and the queue half
    (`brain/memory/pending.py`). None, with a warning that names `where` (an id, never content), when the feelings are not a
    mapping of numbers, or hold a number at or above `threshold` or one that cannot be held (NaN) or whose product with `factor`
    is not finite (`_small_feeling_times`). A negative number (a peer's model delta keeps its sign) is held to 0.0 and then
    multiplied with the rest, so it becomes 0.0 (the owner's ruling of 2026-10-06; the engine holds a stored negative at 0.0
    before any fold in any case) and the positive members reach the 0-10 scale. The empty mapping gives the empty mapping: a row
    or entry with no feelings is still multiplied in its peak and score (Planning B27 Q15), so no caller skips it.
    """
    if not isinstance(emotions, dict):
        logger.warning("x10 fix: %s skipped, its feelings are not a mapping of numbers", where)
        return None
    multiplied: dict[str, float] = {}
    for name, value in emotions.items():
        product = _small_feeling_times(value, factor, threshold)
        if product is None:
            logger.warning(
                "x10 fix: %s skipped, a stored feeling is not a number below %s that times %s stays finite", where, threshold, factor
            )
            return None
        multiplied[name] = product
    return multiplied


def _scaled_small_feelings(row: sqlite3.Row, factor: float, threshold: float) -> tuple[str, float, float] | None:
    """The new `(emotions_json, score, peak)` of one row of the x10 fix (`MemoryStore.scale_up_small_nudge_rows`), or None to leave it.

    The feelings and the peak are each held to 0.0 or more and multiplied (`scaled_small_emotions`, `_small_feeling_times`);
    the score is multiplied as stored (it is a creation-time snapshot, not recomputed). A row with no feelings is multiplied like any other, in its peak
    and score (Planning B27 Q15): its peak survives the decay of its feelings, so it can still be on the old scale.

    None WITH a warning naming the row's id (never its content) for a row that cannot be multiplied safely: `metadata_json` that
    is not a mapping (`_metadata_or_none`: a row the writers could not have made, left as it is; Planning B29 C2 item 3, P4),
    feelings that cannot be multiplied (`scaled_small_emotions`), a score that is not a number, or a score or peak whose product
    is not finite (the peak is a REAL column the caller's selector has already compared with the threshold, so it is a number).
    The caller has already selected rows whose stored peak is below the threshold, so a feeling at or above it is a row whose own
    columns disagree.
    """
    memory_id = row["id"]
    if _metadata_or_none(row["metadata_json"]) is None:
        logger.warning("x10 fix: row %s skipped, its metadata is not a mapping", memory_id)
        return None
    try:
        emotions = json.loads(row["emotions_json"])
    except (TypeError, ValueError, RecursionError):
        emotions = None
    multiplied = scaled_small_emotions(emotions, factor=factor, threshold=threshold, where=f"row {memory_id}")
    if multiplied is None:
        return None
    new_score = times_if_finite(row["score"], factor)
    if new_score is None:
        logger.warning("x10 fix: row %s skipped, its score is not a number, or its score times %s is not a finite number", memory_id, factor)
        return None
    new_peak = _small_feeling_times(row["peak_emotion_intensity"], factor, threshold)
    if new_peak is None:
        logger.warning("x10 fix: row %s skipped, its peak is not a number below %s that times %s stays finite", memory_id, threshold, factor)
        return None
    return _json_column(multiplied), new_score, new_peak


def _small_feeling_times(value: object, factor: float, threshold: float) -> float | None:
    """The held `value` times `factor` for a stored feeling the x10 fix can multiply, else None.

    A number (not a bool) below the threshold. A negative one is held to 0.0 first, by `engine_utils._hold`, the engine's own
    hold (Planning B29 C2 item 1; the owner ruled on 2026-10-06 that negatives are converted to 0), so the product is 0.0. THE
    one place the fix holds a value: the feelings and the peak of a row, and the feelings of a queued candidate, all come through
    here. `engine_utils` is imported here, not at the top (the same cycle `day_of` avoids, see its use above). A value `_hold`
    cannot hold (NaN stays NaN), an infinity, and a number whose product overflows (a finite 1e308-sized value, or a whole number
    too large for a float, which `json.loads` accepts and whose comparison or product raises `OverflowError`) are None: storing
    an infinity or a NaN would be a new damaged row.
    """
    from brain.emotion.engine_utils import _hold

    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        if value >= threshold:
            return None
        product = _hold(value) * factor
    except OverflowError:
        return None
    return product if math.isfinite(product) else None


# PLACEHOLDER WORDING. The date the temp gate's write-back puts at the start of a recalled memory's text (spec section 7
# item 12, sfa S31(c)) is persona-facing: its exact form is the owner's byte-exact call at the end of the build, and this
# constant is working text until then. `{date}` stands for the day as YYYY-MM-DD and must appear exactly once. The test for "the
# text already starts with a date" is built from this same constant, so re-wording it changes the add, the skip and `carry_date_prefix` together.
DATE_PREFIX_FORMAT_PLACEHOLDER = "{date}: "


@functools.lru_cache(maxsize=8)
def _date_prefix_pattern(fmt: str) -> re.Pattern[str]:
    """The pattern for text that already starts with a date in the format `fmt` (one `{date}` marker, or ValueError)."""
    parts = fmt.split("{date}")
    if len(parts) != 2:
        raise ValueError(f"the date prefix format must hold exactly one {{date}} marker: {fmt!r}")
    return re.compile(re.escape(parts[0]) + r"[0-9]{4}-[0-9]{2}-[0-9]{2}" + re.escape(parts[1]))


def _with_date_prefix(text: str, created_at: datetime) -> str:
    """`text` with the local calendar day of `created_at` at its start, unless it already starts with a date in the working form.

    The day is `engine_utils.day_of`, the one day rule the engine uses. It is imported here, not at the top: `brain.emotion.engine_utils`
    pulls `brain.utils.memory`, which imports this module.
    """
    from brain.emotion.engine_utils import day_of

    fmt = DATE_PREFIX_FORMAT_PLACEHOLDER
    if _date_prefix_pattern(fmt).match(text):
        return text
    return fmt.replace("{date}", day_of(created_at)) + text


def carry_date_prefix(old_text: str, new_text: str) -> str:
    """`new_text` with the date `old_text` starts with put at its start, when `old_text` has one and `new_text` does not.

    Every rewrite of a row's text goes through this (`MemoryStore.update`, `MemoryStore.fade`): a write-back put the day the memory
    was made at the start of the text and moved ``created_at``, so a rewrite that drops that date would make the next write-back
    stamp the reset day as the day it was made. A blank rewrite and an old text with no date are returned unchanged. A rewrite's leading whitespace is
    dropped (the write-back's "already dated" test does not skip whitespace, so a date behind whitespace would be stamped over
    by the next write-back): a rewrite that starts with a date of its own keeps it, and otherwise the old date goes in front.
    The form is the same `DATE_PREFIX_FORMAT_PLACEHOLDER` the write-back uses, read when this is called.
    """
    pattern = _date_prefix_pattern(DATE_PREFIX_FORMAT_PLACEHOLDER)
    if not new_text.strip():
        return new_text
    text = new_text.lstrip()
    if pattern.match(text):
        return text
    old = pattern.match(old_text)
    if old is None:
        return new_text
    return old.group(0) + text


def _safe_load_metadata(raw: str | None) -> dict[str, Any]:
    """Decode a metadata_json column value into a dict, defending against
    manual DB edits or legacy writers that stored the string "null",
    malformed JSON, or non-dict top-level values.
    """
    return _metadata_or_none(raw) or {}


@dataclass
class Memory:
    """A single memory — content, context, emotional weight, and metadata.

    Attributes:
        id: UUID string, canonical form (36 chars with hyphens).
        content: The memory's textual content.
        memory_type: "conversation", "meta", "dream", "consolidated",
            "heartbeat", "reflex", or any persona-defined category.
        domain: "us", "work", "craft", or any persona-defined scope.
        _stored_emotions: {emotion_name: intensity} as stored at creation time.
            Private: the only readers are the store and the emotion engine
            (`engine_utils.memory_feelings`, `EmotionEngine.memory_feelings`).
            Every other reader asks the engine for the memory's feelings.
        tags: free-form labels.
        importance: 0.0..10.0 (normalised). Auto-defaults to score/10 if
            not explicitly specified at create_new() time.
        _stored_score: sum of emotion intensities, a snapshot at construction.
            Private like `_stored_emotions`; read through `MemoryFeelings.score`.
        _stored_peak: the highest stored intensity. Private like
            `_stored_emotions`; read through `MemoryFeelings.peak`.
        created_at: tz-aware UTC datetime of creation.
        last_accessed_at: tz-aware UTC datetime of most recent read, or None.
        active: F22 deactivation flag. Inactive memories are excluded from
            default queries but remain in the database (reversible).
        metadata: free-form dict for fields not modelled as first-class
            attributes — absorbs OG-only fields (source_date, supersedes,
            etc.) during migration without proliferating the dataclass.
            Forward-compatible: future engines read metadata[key] as needed.
        rowid: the row's SQLite rowid (insertion order; it never moves on an update), or None for a memory that was not
            read through a query that selects it. Filled by `get` and `list_engine_window` and handed to the emotion
            engine by the store's two hooks; not part of equality, so a fetched and a created memory stay equal.
    """

    id: str
    content: str
    memory_type: str
    domain: str
    created_at: datetime
    _stored_emotions: dict[str, float] = field(default_factory=dict)
    tags: list[str] = field(default_factory=list)
    importance: float = 0.0
    _stored_score: float = 0.0
    last_accessed_at: datetime | None = None
    active: bool = True
    metadata: dict[str, Any] = field(default_factory=dict)
    state: str = "active"
    content_snapshot: str | None = None
    recall_count: float = 0.0
    _stored_peak: float = 0.0
    rowid: int | None = field(default=None, compare=False)

    @classmethod
    def from_stored_row(
        cls,
        *,
        id: str,
        content: str,
        memory_type: str,
        domain: str,
        created_at: datetime,
        emotions: dict[str, float] | None = None,
        tags: list[str] | None = None,
        importance: float = 0.0,
        score: float = 0.0,
        last_accessed_at: datetime | None = None,
        active: bool = True,
        metadata: dict[str, Any] | None = None,
        state: str = "active",
        content_snapshot: str | None = None,
        recall_count: float = 0.0,
        peak_emotion_intensity: float = 0.0,
        rowid: int | None = None,
    ) -> Memory:
        """Rebuild a memory from a stored row's own values, under public parameter names.

        The one way to build a `Memory` that is not new (the row mapper, `from_dict`, the migrator,
        recovery): the private field names stay inside this module and the emotion engine.
        """
        return cls(
            id=id,
            content=content,
            memory_type=memory_type,
            domain=domain,
            created_at=created_at,
            _stored_emotions=emotions if emotions is not None else {},
            tags=tags if tags is not None else [],
            importance=importance,
            _stored_score=score,
            last_accessed_at=last_accessed_at,
            active=active,
            metadata=metadata if metadata is not None else {},
            state=state,
            content_snapshot=content_snapshot,
            recall_count=recall_count,
            _stored_peak=peak_emotion_intensity,
            rowid=rowid,
        )

    @classmethod
    def create_new(
        cls,
        content: str,
        memory_type: str,
        domain: str,
        emotions: dict[str, float] | None = None,
        tags: list[str] | None = None,
        importance: float | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> Memory:
        """Factory: new memory with generated UUID, current UTC time,
        and auto-computed score + importance (if importance is None).

        Score = sum of emotion intensities.
        Importance defaults to score/10.0 (normalised to 0..10 scale).
        """
        emotions = dict(emotions or {})
        # One non-finite strength makes the score, importance and peak non-finite (#466).
        for name in [n for n, v in emotions.items() if not math.isfinite(float(v))]:
            logger.warning(
                "memory.create_new: dropped non-finite emotion %s=%r (%s/%s)",
                name, emotions.pop(name), memory_type, domain,
            )
        tags = list(tags or [])
        score = float(sum(emotions.values()))
        metadata = dict(metadata or {})
        raw_importance = importance if importance is not None else score / 10.0
        return cls(
            id=str(uuid.uuid4()),
            content=content,
            memory_type=memory_type,
            domain=domain,
            created_at=datetime.now(UTC),
            _stored_emotions=emotions,
            tags=tags,
            importance=clamp_importance(raw_importance),
            _stored_score=score,
            metadata=metadata,
            _stored_peak=max(
                (float(v) for v in emotions.values()), default=0.0
            ),
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialise to a plain-dict form suitable for JSON or SQLite storage."""
        return {
            "id": self.id,
            "content": self.content,
            "memory_type": self.memory_type,
            "domain": self.domain,
            "emotions": dict(self._stored_emotions),
            "tags": list(self.tags),
            "importance": self.importance,
            "score": self._stored_score,
            "created_at": self.created_at.isoformat(),
            "last_accessed_at": self.last_accessed_at.isoformat()
            if self.last_accessed_at
            else None,
            "active": self.active,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Memory:
        """Restore from a dict produced by to_dict.

        Tz-naive timestamps are coerced to UTC (permissive for migrator input).
        """
        created = _coerce_utc(data["created_at"])
        last_accessed = (
            _coerce_utc(data["last_accessed_at"]) if data.get("last_accessed_at") else None
        )
        return cls.from_stored_row(
            id=data["id"],
            content=data["content"],
            memory_type=data["memory_type"],
            domain=data["domain"],
            created_at=created,
            emotions=dict(data.get("emotions", {})),
            tags=list(data.get("tags", [])),
            importance=float(data.get("importance") or 0.0),  # null reads as missing (#463)
            score=float(data.get("score") or 0.0),
            last_accessed_at=last_accessed,
            active=bool(data.get("active", True)),
            metadata=dict(data.get("metadata") or {}),
        )


# The memories' search index and its vocabulary, and the triggers that keep it. The salvage and the mend make them with these,
# never with what a damaged file says of them.
SEARCH_NAMES = ("memories_fts", "memories_vocab")
SEARCH_TABLES = (
    """CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(
    content, content='memories', content_rowid='rowid'
)""",
    "CREATE VIRTUAL TABLE IF NOT EXISTS memories_vocab USING fts5vocab('memories_fts', 'row')",
)
SEARCH_TRIGGERS = (
    """CREATE TRIGGER IF NOT EXISTS memories_fts_ai AFTER INSERT ON memories BEGIN
    INSERT INTO memories_fts(rowid, content) VALUES (new.rowid, new.content);
END""",
    """CREATE TRIGGER IF NOT EXISTS memories_fts_ad AFTER DELETE ON memories BEGIN
    INSERT INTO memories_fts(memories_fts, rowid, content)
        VALUES ('delete', old.rowid, old.content);
END""",
    """CREATE TRIGGER IF NOT EXISTS memories_fts_au AFTER UPDATE OF content ON memories BEGIN
    INSERT INTO memories_fts(memories_fts, rowid, content)
        VALUES ('delete', old.rowid, old.content);
    INSERT INTO memories_fts(rowid, content) VALUES (new.rowid, new.content);
END""",
)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS memories (
    id TEXT PRIMARY KEY,
    content TEXT NOT NULL,
    memory_type TEXT NOT NULL,
    domain TEXT NOT NULL,
    emotions_json TEXT NOT NULL,
    tags_json TEXT NOT NULL,
    importance REAL NOT NULL DEFAULT 0.0,
    score REAL NOT NULL DEFAULT 0.0,
    created_at TEXT NOT NULL,
    last_accessed_at TEXT,
    active INTEGER NOT NULL DEFAULT 1,
    protected INTEGER NOT NULL DEFAULT 0,
    metadata_json TEXT NOT NULL DEFAULT '{}',
    state TEXT NOT NULL DEFAULT 'active',
    content_snapshot TEXT,
    recall_count REAL NOT NULL DEFAULT 0,
    peak_emotion_intensity REAL NOT NULL DEFAULT 0.0,
    embedding BLOB,
    embedding_model_id TEXT,
    cluster_id INTEGER,
    cluster_model_id TEXT
);

CREATE INDEX IF NOT EXISTS idx_memories_domain ON memories(domain);
CREATE INDEX IF NOT EXISTS idx_memories_type ON memories(memory_type);
CREATE INDEX IF NOT EXISTS idx_memories_active ON memories(active);
CREATE INDEX IF NOT EXISTS idx_memories_created ON memories(created_at);

-- F1 (#259): per-cluster centroid vectors, relocated into memories.db so
-- every per-persona vector artifact lives in the one DB (I1) instead of the
-- old content-hash-keyed side file (embeddings.db's MemoryClusterStore).
-- Keyed by (model_id, cluster_id) — centroids are per-cluster, not
-- per-memory, so they have no row on `memories` to live on. Shape mirrors
-- `MemoryClusterStore.memory_cluster_centroids`
-- (brain/memory/clustering.py) column-for-column so the later read/write
-- swap-over is a straight port, not a reshape.
CREATE TABLE IF NOT EXISTS cluster_centroids (
    model_id TEXT NOT NULL,
    cluster_id INTEGER NOT NULL,
    centroid BLOB NOT NULL,
    dim INTEGER NOT NULL,
    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (model_id, cluster_id)
);

-- F2a (#250 inc4): real-query calibration log — one row per recall turn,
-- logging the REAL (never synthetic) query, the retrieved candidate ids, and
-- the reranker scores ALREADY computed that turn, so a later idle-gated
-- daily tick (spec Section 5/7, not yet built) can judge-label a SAMPLE of
-- these rows and re-derive RERANK_FLOOR against the actual corpus and the
-- actual reranker model in use. Lives in memories.db per I1 — same posture
-- as `cluster_centroids` above (a per-persona artifact, not per-memory; no
-- separate .db file). `reranker_model_id` is logged per row so a later floor
-- derivation can filter to one model's score scale and never mixes scores
-- across a reranker swap (F2a's own jina swap, or any future one).
-- `day_bucket` mirrors `logged_at`'s date so the daily tick can select one
-- day's rows cheaply without parsing timestamps. `local_judge_label` /
-- `haiku_label` are nullable and start empty on day one — populated by the
-- offline judge pass (Section 6, not yet built) and read by F2c's later
-- fine-tuning (Out-of-scope) — logged from day one per spec so F2c has data
-- to start from once it exists.
--
-- Retention/pruning (F2a #250 inc5, spec Section 5 / acceptance 5b): the
-- daily calibration tick (`_run_calibration_tick` in brain/bridge/
-- supervisor.py) calls `MemoryStore.prune_calibration_log` every firing, so
-- this table stays bounded to a rolling `day_bucket` window instead of
-- growing unbounded — see CALIBRATION_LOG_RETENTION_WINDOW_DAYS above for
-- the window's FINALIZED (inc7) value and derivation. F2c inc8: a row that
-- carries an untrained Haiku decision is HELD past that window for up to one
-- weekly self-tune cadence (see `prune_calibration_log`,
-- `clear_selftune_held_rows` and the `calibration_log_retention_state` table
-- below); F2a's own reads never see a held row.
-- `score_scale` (F2b, #276 §5): marks whether `reranker_scores` on this row
-- is on the PRE-F2b raw reranker-score scale or the POST-F2b per-query
-- anchor-normalized scale (`brain.memory.reranker.normalize_against_
-- anchors`) — the two are not comparable (a constant per-query offset
-- separates them) and must never be mixed into one floor fit. DEFAULT
-- 'raw' so every row written before this column existed (and every legacy
-- row picked up by the migration below) reads as raw without a backfill;
-- `log_calibration_sample` (F2b) always stamps the CURRENT scale
-- (`CALIBRATION_SCORE_SCALE` = 'normalized') explicitly on every row it
-- writes from here on, never relying on the column default. Read by
-- `labeled_calibration_pairs`'s fit-sample filter (F2b §5) so a post-deploy
-- floor fit draws only from normalized-scale rows. This same marker is a
-- candidate for F2c/inc3's deploy-time one-time-recalibration trigger
-- (spec §6) — "has a normalized-scale row ever been logged" is exactly a
-- deploy-detection signal, though wiring that trigger is out of scope here.
-- Name-recall fix R2 (spec §2, S25): a third value, 'cosine', marks rows the
-- no-rerank path logs (raw cosine similarities, the EMBEDDER model id in
-- `reranker_model_id`). The scales are never mixed: each floor is fit from
-- its own scale's rows only (`labeled_calibration_pairs(..., score_scale)`).
-- `local_judge_raw_score` (F2c inc1, data foundation only — spec §3
-- Addition A): the bge judge's RAW per-candidate score/logit, JSON-encoded
-- and positionally aligned with `candidate_ids` (same convention as
-- `reranker_scores`/`local_judge_label`). Today `relevance_judge.
-- label_calibration_sample` computes this score (`judge.score(query,
-- mem.content)`) and discards it after deriving the label — F2c's
-- knob-refit (later increment) needs the raw score itself to fit a
-- threshold/Platt mapping, not just the derived label. Nullable: NULL on
-- every legacy row and on any position this judge pass never scored
-- (`"unknown"`/`"error"` sentinels — see `write_calibration_labels`).
-- `candidate_docs` (F2c inc1, data foundation only — spec §3 Addition B):
-- a JSON list of candidate DOC-TEXT strings, positionally aligned with
-- `candidate_ids`, snapshotted at RECALL time (`log_calibration_sample`'s
-- caller, `semantic_recall.run_semantic_recall`, already holds this text
-- as `real_documents` that turn) rather than re-fetched from `memories` at
-- label time — a memory can be edited/pruned/forgotten in the days between
-- being logged and being labeled, so a label-time re-fetch would drift
-- from what the judge/reranker actually scored. F2c's later LoRA/full-FT
-- tiers need `(query, doc, label)` triples built from this exact snapshot.
-- Nullable: NULL on every legacy row (I9 — legacy import stays working).
-- `selftune_consumed_at` (F2c inc2, red-team fix F-1, spec §2 consume-once
-- contract): per-ROW consumed marker for F2c's weekly judge self-tune gate,
-- replacing the `judge_selftune_state.consumed_through_id` MAX(id)
-- watermark that F-1 found could strand an out-of-order low-id label (see
-- that table's comment above for the mechanism). NULL means "not yet
-- consumed by a firing weekly tick"; `MemoryStore.mark_selftune_consumed`
-- is the only writer, stamping the tick's wall-clock time on every row it
-- scanned this firing. Per-ROW (not per-position) granularity suffices:
-- `write_calibration_labels` is the ONLY writer of `local_judge_label`/
-- `haiku_label`, and it writes a row's COMPLETE `haiku_label` list in one
-- atomic UPDATE — `sample_unlabeled_calibration_rows`'s `WHERE
-- local_judge_label IS NULL` clause then permanently excludes that row from
-- ever being sampled/labeled again (see that method's own docstring), so a
-- labeled row's `haiku_label` list never gains or loses non-None positions
-- after the fact. `MemoryStore.count_new_haiku_decisions` reads unconsumed
-- rows (`selftune_consumed_at IS NULL`) and sums non-None `haiku_label`
-- positions across them — the gate's pinned counting unit (spec §2/AC3).
-- Nullable, no migration-time backfill: every pre-existing row reads as
-- unconsumed, which is the honest/safe default (never silently "already
-- counted").
CREATE TABLE IF NOT EXISTS calibration_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    logged_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    day_bucket TEXT NOT NULL DEFAULT (strftime('%Y-%m-%d', 'now')),
    query TEXT NOT NULL,
    candidate_ids TEXT NOT NULL,
    reranker_scores TEXT NOT NULL,
    reranker_model_id TEXT NOT NULL,
    local_judge_label TEXT,
    haiku_label TEXT,
    score_scale TEXT NOT NULL DEFAULT 'raw',
    local_judge_raw_score TEXT,
    candidate_docs TEXT,
    selftune_consumed_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_calibration_log_day_bucket ON calibration_log(day_bucket);

-- F2c inc8 (spec §3 "Retention vs the weekly tick", AC14/AC10): the F2a VIEW
-- CUTOFF — the latest (high-water) `day_bucket` cutoff F2a's own 3-day
-- retention rule has applied (`prune_calibration_log`). Rows that carry an
-- untrained Haiku decision are HELD past that cutoff for up to one weekly
-- cadence so the weekly judge self-tune can count and train on them; every
-- row with `day_bucket` below this cutoff therefore exists ONLY because of
-- that hold (before inc8 the same prune deleted all of them), and F2a's floor
-- fit reader (`labeled_calibration_pairs`) ignores it, so F2a sees exactly
-- the rows it saw before inc8. Single row (`id = 1`), no seed: an absent row
-- means "no prune has run since inc8" ⇒ no row is held ⇒ no filter. A
-- separate table, not a column, so `calibration_log`'s shape is unchanged
-- (CREATE TABLE IF NOT EXISTS: legacy-safe, I9).
CREATE TABLE IF NOT EXISTS calibration_log_retention_state (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    f2a_view_cutoff_bucket TEXT NOT NULL
);

-- F2a (#250 inc7): the DB-adaptive abstention floor itself (spec Section 7)
-- — the per-persona replacement for the hardcoded
-- `semantic_recall.RERANK_FLOOR` constant. Lives in memories.db per I1, same
-- posture as `cluster_centroids`/`calibration_log` above (a per-persona
-- artifact, never a side file). Keyed by `reranker_model_id`, mirroring
-- `cluster_centroids`' model_id keying, so a reranker precision flip
-- (fp32<->fp16, #250 §2) or any future model_tier swap never mixes a floor
-- fit against one score scale with scores from another — each model_id
-- tracks its own independently-derived, independently-EMA-smoothed floor.
-- `floor` is the value actually in effect (EMA-smoothed once past cold
-- start); `raw_fit_floor` is that cycle's pre-EMA fit, kept for
-- diagnostics/tests. `is_cold_start` distinguishes a bootstrap-pairs fit
-- (not yet enough real labeled data — spec's outcome-based cold-start exit)
-- from a real corpus-derived fit. WRITTEN by
-- `brain.memory.floor_calibration.derive_and_persist_floor` (inc7, called
-- from the daily calibration tick); READ live by `_reranked_ranking`
-- (`brain/memory/semantic_recall.py`) and the reranker precision self-check
-- (`brain/memory/reranker.py`) as of inc8's cutover — the bare
-- `RERANK_FLOOR` constant this table replaces no longer exists. A model_id
-- with NO row here yet is a fresh-install/early-days state: `MemoryStore.
-- get_reranker_floor` serves a derived, transient BOOTSTRAP floor instead of
-- None in that case (F2a inc8, #250 §7 UPDATED, Roy 2026-09-18) — never
-- written to this table; the first accepted daily-tick write always
-- supersedes it.
-- `score_scale` (F2b, #276 §6): mirrors `calibration_log.score_scale`
-- (same rationale, same DEFAULT 'raw' — see that column's comment above)
-- but marks the SCALE OF THE PERSISTED FLOOR ITSELF rather than a logged
-- score row. A pre-F2b row (written before this column existed) reads as
-- 'raw' via the column default without a backfill; every write FROM HERE
-- ON (`MemoryStore.write_reranker_floor`, called only by
-- `floor_calibration.derive_and_persist_floor`) stamps the CURRENT scale
-- (`CALIBRATION_SCORE_SCALE` = 'normalized', post-§5b true for BOTH the
-- real-fit and cold-start branches) explicitly, never relying on the
-- default. Read by `MemoryStore.reranker_floor_is_stale` — the deploy-time
-- one-time-recalibration trigger (spec §6, #276 inc3,
-- `brain.bridge.supervisor._run_deploy_recalibration_check`): an ABSENT
-- row or a row still reading 'raw' means the persisted floor predates
-- F2b's normalized-scale gate and needs one out-of-cycle recalibration
-- pass, rather than waiting for the next scheduled daily tick.
CREATE TABLE IF NOT EXISTS reranker_floor_calibration (
    reranker_model_id TEXT PRIMARY KEY,
    floor REAL NOT NULL,
    raw_fit_floor REAL NOT NULL,
    sample_pairs INTEGER NOT NULL,
    is_cold_start INTEGER NOT NULL DEFAULT 1,
    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    score_scale TEXT NOT NULL DEFAULT 'raw'
);

-- Name-recall fix R2 (spec §2, S18/S25/S38): the COSINE pass mark the no-rerank
-- path gates on, in its OWN table keyed by the EMBEDDER model id. It is not a
-- row in `reranker_floor_calibration`: that table's stale-scale refit
-- (`reranker_floor_is_stale`) would read a cosine row as a raw-scale floor and
-- re-fit it forever. Same columns as the rerank floor minus `score_scale` (the
-- scale is the table). Written only by the daily calibration tick
-- (`floor_calibration.derive_and_persist_cosine_floor`); until a row exists,
-- `MemoryStore.get_cosine_floor` serves the process-cached, never-persisted
-- bootstrap computed at process start (S85 revised), or None before it ran.
-- `CREATE TABLE IF NOT EXISTS` on open: legacy-safe and idempotent (I9), no
-- existing table or row is touched.
CREATE TABLE IF NOT EXISTS cosine_floor_calibration (
    embedder_model_id TEXT PRIMARY KEY,
    floor REAL NOT NULL,
    raw_fit_floor REAL NOT NULL,
    sample_pairs INTEGER NOT NULL,
    is_cold_start INTEGER NOT NULL DEFAULT 1,
    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

-- Cost series (name-recall fix S146, S159, S163, S164, S41, I9): the measured
-- timings behind the per-message recall time budget, kept over a rolling
-- 24-hour window and saved so a restart continues from them.
-- `cost_series_samples` holds one row per measurement (the window is the rows
-- with `taken_at` inside the last 24 hours; each flush prunes its key's older
-- rows); its covering index serves the window aggregate without touching the
-- table. `cost_series_carried` holds, per key, the estimate in effect after the
-- last flush and the largest size measured, for a window that is empty or has
-- one size (the ratio series, S178, never reads it: an empty window has no figure). `host` is this machine's random id (a copied database starts as a
-- first startup on the new machine). `CREATE TABLE IF NOT EXISTS` on open:
-- legacy-safe and idempotent (I9), no existing table or row is touched.
CREATE TABLE IF NOT EXISTS cost_series_samples (
    series TEXT NOT NULL,
    host TEXT NOT NULL,
    series_key TEXT NOT NULL,
    x INTEGER NOT NULL,
    seconds REAL NOT NULL,
    taken_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_cost_series_samples
    ON cost_series_samples (series, host, series_key, taken_at, x, seconds);
CREATE TABLE IF NOT EXISTS cost_series_carried (
    series TEXT NOT NULL,
    host TEXT NOT NULL,
    series_key TEXT NOT NULL,
    overhead REAL NOT NULL,
    rate REAL NOT NULL,
    samples INTEGER NOT NULL,
    max_x INTEGER NOT NULL,
    fitted_at REAL NOT NULL,
    PRIMARY KEY (series, host, series_key)
);
-- `cost_series_verdicts` (S179): the S127 "too long" verdict of a key, saved so a
-- restart does not re-run the over-budget re-measure. One row per (series, host,
-- key): `taken_at` is the wall time the verdict was reached at and `held` how many
-- window samples had been taken at or before it; it holds while no sample was taken
-- after `taken_at` and the window still holds `held` samples at or before it (S175).
-- A row older than the window cannot hold any more (its samples have aged out) and
-- is pruned by the next write.
CREATE TABLE IF NOT EXISTS cost_series_verdicts (
    series TEXT NOT NULL,
    host TEXT NOT NULL,
    series_key TEXT NOT NULL,
    taken_at REAL NOT NULL,
    held INTEGER NOT NULL,
    PRIMARY KEY (series, host, series_key)
);

-- F2c (inc2, red-team fix F-1, spec §2): per-persona weekly judge self-tune
-- MARKER — mirrors `reranker_floor_calibration`'s posture immediately above
-- (a small per-persona artifact table in memories.db, never a side file,
-- I1). `last_trained_at` is the wall-clock timestamp of the most recent
-- ACCEPTED weekly firing (NULL before the first one). Keyed by
-- `judge_model_id` (mirrors `reranker_floor_calibration`'s
-- `reranker_model_id` keying) so a future local-judge model swap never
-- mixes one model's progress with another's. `CREATE TABLE IF NOT EXISTS`
-- (legacy-safe, I9): a fresh table needs no ALTER/migration path, and an
-- absent row (fresh install/pre-F2c persona) reads as "never trained" via
-- `MemoryStore.get_judge_selftune_state` returning `None`, not an error.
--
-- inc2 ORIGINALLY also carried a `consumed_through_id` MAX(id) watermark
-- column here. Red-team F-1 found that watermark VIOLATES the pinned
-- consume-once contract (spec §2): `sample_unlabeled_calibration_rows`
-- samples unlabeled rows via `ORDER BY RANDOM() LIMIT`, so a LOW-id row can
-- be judge-labeled (and get its `haiku_label` written) in a LATER week than
-- a higher-id row — a monotonic `MAX(id)` cursor would then permanently
-- strand that low-id row's Haiku decision below the watermark, uncounted
-- forever. The fix moves the consumed marker to PER-ROW granularity, on
-- `calibration_log.selftune_consumed_at` itself (see that column's comment
-- below) — this table no longer needs a cursor column, only the cadence
-- timestamp.
CREATE TABLE IF NOT EXISTS judge_selftune_state (
    judge_model_id TEXT PRIMARY KEY,
    last_trained_at TEXT,
    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

-- F2c (inc3, spec §5): per-persona JUDGE KNOB-REFIT calibration — the
-- fitted Platt slope+intercept `judge_selftune.fit_platt_knob` derives from
-- this persona's accumulated (judge-raw-score, effective-label) pairs on a
-- firing weekly tick, which `relevance_judge.label_for_score` can apply
-- instead of its fixed sigmoid-0.5 default. Mirrors `judge_selftune_state`
-- immediately above in every respect (a tiny per-persona artifact table in
-- memories.db, never a side file, I1; keyed by `judge_model_id` so a
-- future local-judge model swap never mixes one model's fitted knob with
-- another's; `CREATE TABLE IF NOT EXISTS`, legacy-safe, I9). An absent row
-- (fresh install, or any persona that has never had a weekly tick complete
-- a knob-refit) reads as `None` via `MemoryStore.get_judge_knob_calibration`
-- — ABSENT-SAFE per spec §5 ("absent params -> unchanged fixed behavior"),
-- never an error and never a silently-fabricated default.
-- Per-persona-by-construction (AC11): each persona keeps its own
-- memories.db (I1), so this table can never bleed across personas — the
-- DATABASE FILE itself is the isolation boundary, same as every other
-- per-persona table here, no persona-scoping column needed.
-- F2c INC4a wires the LOAD side: `relevance_judge.label_calibration_
-- sample` reads this table (via `get_judge_knob_calibration`, keyed by
-- the live judge's own `model_id()`) once per daily-calibration-tick pass
-- and threads the result into every `label_for_score` call that pass
-- makes, so the live judge pass now genuinely applies a persona's own
-- fitted knob once inc3's weekly tick has written one.
-- F2c INC9 (spec §5 knob-first order): the key names the exact model the knob
-- was fit on: the plain base model id for the base judge, or
-- `<base id>@<checkpoint dir name>` for a persona's tuned checkpoint
-- (`relevance_judge.judge_knob_key`). The weekly tick writes a new
-- checkpoint's row BEFORE swapping it in and deletes the previous one's
-- after; rows of checkpoints the pointer does not name are reaped next tick.
CREATE TABLE IF NOT EXISTS judge_knob_calibration (
    judge_model_id TEXT PRIMARY KEY,
    slope REAL NOT NULL,
    intercept REAL NOT NULL,
    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

-- External-content FTS5 shadow index (P2 relevance overhaul). `memories` is a
-- rowid table (id TEXT PRIMARY KEY → implicit integer rowid), so external
-- content with content_rowid='rowid' indexes only `content` (no duplication).
-- (the statement, and the vocabulary's below, are `SEARCH_TABLES`)
""" + ";\n".join(SEARCH_TABLES) + """;

-- Tier-1 passive-recall salience: zero-dependency corpus IDF straight from
-- SQLite's own fts5vocab shadow of memories_fts ('row' mode → one row per
-- term with its document frequency in column `doc`). Virtual/read-only (no
-- storage, no write path); must be created AFTER memories_fts since it
-- indexes that table's content.

-- Schema-level sync triggers: they live in the DB and fire on WHICHEVER
-- connection performs the write, so every one of the ~15 MemoryStore
-- connections maintains the index atomically within its own transaction.
-- (the statements are `SEARCH_TRIGGERS`)
""" + ";\n".join(SEARCH_TRIGGERS) + """;
"""


# The columns of ``memories`` that an older file lacks until the store opens it, with what each is added as. The salvage reads
# the names too (#838 S235).
ADDED_COLUMNS = {
    "state": "TEXT NOT NULL DEFAULT 'active'",
    "content_snapshot": "TEXT",
    "recall_count": "REAL NOT NULL DEFAULT 0",
    "peak_emotion_intensity": "REAL NOT NULL DEFAULT 0.0",  # filled too: `_add_peak_column`
    # F1 (#259): nullable with no default; the embedding backfill picks the rows up.
    "embedding": "BLOB",
    "embedding_model_id": "TEXT",
    "cluster_id": "INTEGER",
    "cluster_model_id": "TEXT",
}
# Columns a file can hold that this version does not make. A table or column that a later version stops making belongs here, or
# the salvage takes every older file for a damaged one (#838 S235).
FORMER_COLUMNS = {"judge_selftune_state": {"consumed_through_id": "INTEGER"}}

_ALLOWED_FILTER_COLUMNS = frozenset({"domain", "memory_type"})

# Minimum token length fed into the FTS5 MATCH sanitizer. Default 3 keeps short
# proper-ish terms while still dropping the shortest stopword-shaped fragments;
# every term is double-quoted anyway, so a token colliding with an FTS keyword
# (AND/OR/NOT/NEAR) is treated as a literal string, not an operator. Sibling to
# the recall/tool tokenizers' min_len=4.
_FTS_TOKEN_MIN_LEN = 3


def split_by_raw_query_floor(tokens: Sequence[str]) -> tuple[list[str], list[str]]:
    """``(kept, short)``: the tokens the raw-string query builder admits, and the
    ones its ``_FTS_TOKEN_MIN_LEN`` floor drops. Lets a caller search the first
    group exactly as a raw string always was (name-recall fix R4, S79) and route
    the second (2-letter names, acronyms, digits, S36) elsewhere, without
    duplicating the floor."""
    kept = [t for t in tokens if len(t) >= _FTS_TOKEN_MIN_LEN]
    return kept, [t for t in tokens if len(t) < _FTS_TOKEN_MIN_LEN]


class FtsPhrases(tuple):
    """A keyword query made of whole PHRASES (name-recall fix R5, spec §5, S47).

    Each element is one phrase: its words (letter/digit runs) must occur
    consecutively, in order. ``_to_fts_match`` sends each element as ONE quoted
    FTS phrase and OR-joins them, with no length floor and no splitting into
    separate terms: a listed name is matched as the name ("new york" does not
    match "new dress ... york street"), and a 2-letter name is not dropped. A
    plain ``tuple`` subclass so it travels through every ``str | Sequence[str]``
    query parameter (``rank_memories``, ``search_fts_scored``) unchanged.
    """

    __slots__ = ()


def _to_fts_match(query: str | Sequence[str]) -> str:
    """Build an FTS5 MATCH expression from a query.

    A raw query STRING is tokenized (split on ``[^A-Za-z0-9]+``, drop tokens
    shorter than ``_FTS_TOKEN_MIN_LEN``, dedup case-insensitively) and
    **OR-joins each term wrapped in double-quotes** — e.g.
    ``'"henryk" OR "preferences"'``.

    A query given as a token LIST is the recall selector's own output
    (name-recall fix R4, spec §5, S36): the caller has already applied the
    stopword and shape rules, so EVERY token it kept is admitted here whatever
    its length (a 2-letter name or an acronym included) — only the
    alphanumeric split and the case-insensitive dedup are applied.

    The OR is mandatory, not cosmetic: FTS5's default bare-term MATCH is an
    implicit AND, so a disjoint multi-term query would return ZERO rows. The
    double-quoting makes each term a literal FTS string, immune to a token that
    collides with an FTS keyword (AND/OR/NOT/NEAR) or a special char.

    A :class:`FtsPhrases` query (the known-names query, R5) is a list of whole
    phrases: each is sent as one double-quoted FTS phrase (its words re-joined
    by single spaces, so nothing but letters, digits and spaces can reach the
    expression), OR-joined, with no length floor.

    Returns ``""`` when the query yields no usable tokens (caller returns no
    matches rather than issuing a MATCH).
    """
    if isinstance(query, FtsPhrases):
        seen_phrases: set[str] = set()
        phrases: list[str] = []
        for phrase in query:
            words = re.findall(r"[A-Za-z0-9]+", phrase)
            if not words:
                continue
            text = " ".join(words)
            low = text.lower()
            if low in seen_phrases:
                continue
            seen_phrases.add(low)
            phrases.append(f'"{text}"')
        return " OR ".join(phrases)
    if isinstance(query, str):
        pieces = re.split(r"[^A-Za-z0-9]+", query)
        min_len = _FTS_TOKEN_MIN_LEN
    else:
        pieces = [p for token in query for p in re.split(r"[^A-Za-z0-9]+", token)]
        min_len = 1
    seen: set[str] = set()
    terms: list[str] = []
    for piece in pieces:
        if len(piece) < min_len:
            continue
        low = piece.lower()
        if low in seen:
            continue
        seen.add(low)
        terms.append(f'"{piece}"')
    return " OR ".join(terms)


def _bump_amount(bump: bool | float) -> float | None:
    """Normalize a ``bump`` kwarg (bool | float) to a concrete increment.

    ``True`` -> 1.0 (the genuine full-read amount); ``False`` -> ``None`` (no
    bump); a positive float -> that amount (the passive-recall fractional bump).
    A zero amount (``0``, ``0.0``, or ``False``) -> ``None``: it is a no-op, not
    a real bump. Returning 0.0 would still fire a ``recall_count + 0.0`` UPDATE
    (and, on the ``get()`` path, reset ``last_accessed_at``) for no
    reinforcement. Shared by every ``recall_count`` writer so the bool/float
    widening stays in one place.
    """
    if isinstance(bump, bool):
        return 1.0 if bump else None
    amount = float(bump)
    return amount if amount != 0.0 else None



class KeepBudget(Protocol):
    """The time budget of a filtered FTS search's continuation (name-recall fix
    S145, S155, S160, S170): see `MemoryStore._fts_rows_kept`. `now()` is the
    budget's own clock in seconds (the walk's timing uses it, so a test can
    script it); `begin()` starts the walk and returns the seconds left for it
    (`None`: none, read no continuation); `allows(rows_judged, chars)` is asked
    before each continuation row is judged (`chars` = the characters of the rows
    judged so far, including that row); `finish(chars)` is called once when the
    walk ends, with the characters judged (0 when it judged no row)."""

    def now(self) -> float: ...

    def begin(self) -> float | None: ...

    def allows(self, rows_judged: int, chars: int) -> bool: ...

    def finish(self, chars: int) -> None: ...


def _page_rows(remaining: float, per_row: float) -> int:
    """How many rows one page of the budgeted walk may hold (S170): the rows
    that fit `remaining` seconds at `per_row` seconds each. 0 = no time left or
    not even one row fits (the walk ends); a `per_row` of 0 (no cost was measurable) gives
    a page of one row, never an unlimited fetch; a quotient too large for an
    int is capped at `sys.maxsize`."""
    if remaining <= 0.0 or remaining < per_row:
        return 0
    if per_row <= 0.0:
        return 1
    rows = remaining / per_row
    if rows >= sys.maxsize:
        return sys.maxsize
    return int(rows)


_WIDE_SELECT = "SELECT m.*, "

# An id list as one bound JSON array: any number of ids costs one SQL variable (SQLite caps how many a statement may bind).
_IDS_FROM_JSON = "(SELECT value FROM json_each(?))"


def _ordering_sql(sql: str) -> str:
    """The narrow ordering statement of a wide `search_fts_scored` statement: the
    same FROM, WHERE and ORDER BY, selecting only `m.id` and the score, so the
    sort carries no row (S170: with `m.*` SQLite sorts every match with its whole
    row, the embedding included, before it returns the first one)."""
    if not sql.startswith(_WIDE_SELECT):
        raise ValueError("the statement must begin with 'SELECT m.*, '")
    return "SELECT m.id, " + sql[len(_WIDE_SELECT) :]


def memories_profile() -> OpenProfile:
    """The open profile of memories.db: the long busy timeout (S48, S58), and every row change recorded (#838 spec 8.4).

    Built on every open, not once at import, because the constant is read at each
    construction (tests and tuning change it).
    """
    return OpenProfile(busy_timeout_s=dev_constants.MEMORIES_DB_BUSY_TIMEOUT_S, record_changes=True)


class BacklogRow(NamedTuple):
    """One row of the embedding backfill's backlog: the row's SQLite ``rowid`` (its position in insertion order, which the
    backfill persists as its cursor) and the memory itself."""

    rowid: int
    memory: Memory


class MemoryStore:
    """SQLite-backed store for Memory records.

    Pass `":memory:"` as db_path for in-memory databases (used in tests).
    Any filesystem path creates or opens a persistent database.

    This class is the only code that writes memories.db. A module that needs a
    new write adds a method here; `tests/unit/test_memories_db_single_writer.py`
    fails on any other writer and names the few read-only exceptions.
    """

    @classmethod
    def layout_setup(cls, db_path: str | Path) -> Callable[[sqlite3.Connection], None]:
        """This store's own layout step, as the ``setup`` of an open that is not a store: the repair runs it on a restored copy
        before the logged changes are applied, so that a column or table a newer version added is there (#838 spec 8.7)."""
        store = cls.__new__(cls)
        store._db_path = Path(db_path)
        return store._finish_open

    def __init__(self, db_path: str | Path, *, integrity_check: bool = True, dry_reads: object | None = None) -> None:
        self._db_path = Path(db_path)
        # The open sequence is shared (brain.utils.sqlite_open): connect, integrity
        # check, WAL, busy_timeout, then `_finish_open` (row factory, schema,
        # migrations). Hot request paths may pass integrity_check=False and leave
        # deep checks to health. The busy timeout is the long memories.db one: see
        # `memories_profile` and `dev_constants` for its sizing.
        self._conn: sqlite3.Connection = open_store_connection(
            db_path,
            caller="MemoryStore",
            integrity_check=integrity_check,
            profile=memories_profile(),
            setup=self._finish_open,
            dry_reads=dry_reads,
        )

    def _add_peak_column(self, conn: sqlite3.Connection, *, seed: bool) -> None:
        """Add ``peak_emotion_intensity`` and fill it from each row's current intensities, in one transaction that records
        nothing (#838 spec 8.4, "The peak column"): both happen or neither, and a database that cannot be written fails the
        open, so the next open does both. Column existence is the marker that the fill was done (v0.0.33 Track 3).

        Accepted edge (#838 B21, P4): with room on the disk to add the column but not to fill it, the store does not open
        until both can be done.

        ``seed`` is False for an old layout with no ``emotions_json`` (v0.0.12 has ``emotions``): its rows keep 0.0.
        Intensities already erased by the pre-v0.0.32 stub decay are unrecoverable and keep 0.0 too (spec D4). A row whose
        own data cannot be read keeps 0.0: it must not fail every open."""
        with unrecorded_transaction(conn, self._db_path):
            # looked at again under the write lock: another process may have added it meanwhile
            if "peak_emotion_intensity" in {row[1] for row in conn.execute("PRAGMA table_info(memories)").fetchall()}:
                return
            conn.execute("ALTER TABLE memories ADD COLUMN peak_emotion_intensity REAL NOT NULL DEFAULT 0.0")
            if not seed:
                return
            # read as bytes and by rowid, so that text that is not UTF-8 cannot fail the read
            for row in conn.execute("SELECT rowid, CAST(emotions_json AS BLOB) AS emotions FROM memories").fetchall():
                try:
                    emotions = json.loads(row["emotions"]) or {}
                    values = [float(v) for v in emotions.values() if isinstance(v, (int, float))]
                except (ValueError, TypeError, AttributeError, OverflowError, RecursionError):
                    continue
                values = [v for v in values if not math.isnan(v)]  # NaN is stored as NULL, which the column refuses
                if values:
                    conn.execute("UPDATE memories SET peak_emotion_intensity = ? WHERE rowid = ?", (max(values), row["rowid"]))

    def _finish_open(self, conn: sqlite3.Connection) -> None:
        self._conn = conn
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(_SCHEMA)
        # Idempotent column migration for upgraded personas — _SCHEMA's
        # CREATE TABLE IF NOT EXISTS leaves pre-existing tables alone, so
        # we check for missing columns + add them with their defaults.
        existing = {row[1] for row in self._conn.execute("PRAGMA table_info(memories)").fetchall()}
        for column, declared in ADDED_COLUMNS.items():
            if column in existing:
                continue
            if column == "peak_emotion_intensity":
                self._add_peak_column(conn, seed="emotions_json" in existing)
            else:
                self._conn.execute(f"ALTER TABLE memories ADD COLUMN {column} {declared}")
        # F2b (#276 §5): score_scale migration for a `calibration_log` table
        # that pre-dates this column (I9 — legacy DBs keep working; never
        # drop/rewrite). Same idempotent existing-columns-check pattern as
        # the `memories` migrations above, scoped to `calibration_log`.
        # DEFAULT 'raw' matches the CREATE TABLE default: every row that
        # existed before this migration ran was logged on the pre-F2b raw
        # scale, so backfilling them as 'raw' (rather than leaving them
        # NULL) is the honest label, not a guess.
        existing_calibration_log = {
            row[1] for row in self._conn.execute("PRAGMA table_info(calibration_log)").fetchall()
        }
        if "score_scale" not in existing_calibration_log:
            self._conn.execute(
                "ALTER TABLE calibration_log ADD COLUMN score_scale TEXT NOT NULL DEFAULT 'raw'"
            )
        # F2c inc1 (data foundation only, spec §3): same idempotent
        # existing-columns-check pattern, scoped to `calibration_log`'s two
        # new additive columns. Both are nullable with NO default (unlike
        # `score_scale`'s 'raw' default) — there is no honest backfill
        # value for a pre-F2c row's raw judge score or doc-text snapshot
        # (unlike `score_scale`, where "every prior row was on the raw
        # scale" is a true fact); NULL correctly means "not captured for
        # this legacy row" (I9 — legacy rows keep reading, just without
        # this data).
        if "local_judge_raw_score" not in existing_calibration_log:
            self._conn.execute(
                "ALTER TABLE calibration_log ADD COLUMN local_judge_raw_score TEXT"
            )
        if "candidate_docs" not in existing_calibration_log:
            self._conn.execute("ALTER TABLE calibration_log ADD COLUMN candidate_docs TEXT")
        # F2c inc2 red-team fix F-1: per-row consumed marker for the weekly
        # judge self-tune gate (see the column's own comment on the CREATE
        # TABLE above). Same idempotent pattern; NULL/unconsumed for every
        # pre-existing row is the honest default.
        if "selftune_consumed_at" not in existing_calibration_log:
            self._conn.execute(
                "ALTER TABLE calibration_log ADD COLUMN selftune_consumed_at TEXT"
            )
        # F2b (#276 §6): same migration shape, scoped to
        # `reranker_floor_calibration` — a legacy DB's persisted floor row
        # predates the scale marker and must read as 'raw' (never a guess)
        # so `reranker_floor_is_stale` correctly flags it for the deploy-time
        # one-time recalibration (§6) rather than silently trusting a
        # raw-scale floor under the normalized gate.
        existing_floor_calibration = {
            row[1]
            for row in self._conn.execute(
                "PRAGMA table_info(reranker_floor_calibration)"
            ).fetchall()
        }
        if "score_scale" not in existing_floor_calibration:
            self._conn.execute(
                "ALTER TABLE reranker_floor_calibration ADD COLUMN score_scale "
                "TEXT NOT NULL DEFAULT 'raw'"
            )
        # Index on state — used by forgetting pass to find fading rows fast.
        self._conn.execute("CREATE INDEX IF NOT EXISTS idx_memories_state ON memories(state)")
        self._conn.commit()
        # The FTS5 integrity-check/rebuild backstop (formerly `_boot_fts_backstop`,
        # run unconditionally on EVERY open) is `brain.memory.db_health`, called
        # at the bridge's start, by the hourly copy job, and by the shared open
        # when an integrity check does not pass (#838 B90), not from this
        # constructor, so a later `MemoryStore()` open never takes the write lock
        # this check needs.

    def close(self) -> None:
        """Close the underlying connection. Safe to call multiple times."""
        self._conn.close()

    # --- FTS health check (brain.memory.db_health) -----------------------------
    # The FTS check of an open and of the hourly copy job runs on a connection of
    # its own, never through a MemoryStore: constructing one would run the
    # integrity check (raising instead of classifying) and create the schema
    # (hiding the `no_schema` and `fts_missing` outcomes). So these are
    # static, take that bare connection, and hold the SQL; db_health decides what
    # the result means and when to end the transaction.

    @staticmethod
    def connect_for_fts_health(db_path: str | Path) -> sqlite3.Connection:
        """Open `db_path` for the FTS health check: the long memories busy timeout at
        connect and as a pragma, and change recording; no integrity check, no schema, no WAL
        change. A database whose layout cannot be read for the triggers does not open: the
        store's own open and its integrity check follow."""
        return open_store_connection(
            db_path,
            caller="MemoryStore",
            integrity_check=False,
            profile=replace(memories_profile(), wal_fallback=False, journal_mode=None),
        )

    # The write a save makes, into `memories` so that the triggers run, for the trial that is rolled back (#838 B89).
    FTS_TRIAL_WRITE = (
        "INSERT INTO memories (id, content, memory_type, domain, emotions_json, tags_json, created_at) "
        "VALUES ('trial', 'trial', 'trial', 'trial', '{}', '[]', '2000-01-01T00:00:00+00:00')"
    )

    @staticmethod
    def fts_integrity_check(conn: sqlite3.Connection) -> None:
        """Run the FTS5 integrity-check command; raises `sqlite3.DatabaseError` on damage. Rank 1 compares the index with the
        memories' texts too: a text changed without its trigger reads as damage of the index, which is then made from the text
        as it now is (#838 B76)."""
        conn.execute("INSERT INTO memories_fts(memories_fts, rank) VALUES('integrity-check', 1)")

    @staticmethod
    def fts_is_the_app_s(conn: sqlite3.Connection) -> bool:
        """False when a statement of the search index, or a trigger on `memories`, is not the one the app makes."""
        return search_index_is_the_app_s(conn, _SCHEMA, SEARCH_NAMES, "memories")

    @staticmethod
    def fts_row_counts(conn: sqlite3.Connection) -> tuple[int, int]:
        """The memories, and the texts in their index (read from `_docsize`: the external-content index counts the memories)."""
        memories = conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0]
        return memories, conn.execute("SELECT COUNT(*) FROM memories_fts_docsize").fetchone()[0]

    @staticmethod
    def fts_remake(conn: sqlite3.Connection) -> None:
        """The one mend of the search index, for a connection with no open transaction: everything of it is dropped, made anew
        and filled from the memories, and committed only when the new index passes; otherwise this raises and what was there
        stays."""
        with mend_transaction(conn):
            MemoryStore.fts_drop(conn)
            MemoryStore.fts_make_and_rebuild(conn)
            for statement in SEARCH_TRIGGERS:
                conn.execute(statement)
            MemoryStore.fts_integrity_check(conn)
            memories, indexed = MemoryStore.fts_row_counts(conn)
            if memories != indexed or not MemoryStore.fts_is_the_app_s(conn):
                raise sqlite3.DatabaseError(
                    "the search index is damaged, and the new one the app made does not pass its check"
                )

    @staticmethod
    def fts_rebuild(conn: sqlite3.Connection) -> None:
        """Rebuild the FTS5 index from the `memories` table. The caller ends the transaction."""
        rebuild_search_index(conn, "memories_fts")

    @staticmethod
    def fts_drop(conn: sqlite3.Connection) -> None:
        """Drop the search index, its vocabulary and every trigger on `memories`; a statement or table of it that damage made
        unloadable raises."""
        drop_search_index(conn, SEARCH_NAMES, "memories")

    @staticmethod
    def fts_make_and_rebuild(conn: sqlite3.Connection) -> None:
        """Make the search index, and nothing else of the schema, on a database that holds ``memories`` and none, and fill it
        (a salvage's new database, #838 8.11). The caller ends the transaction."""
        for statement in SEARCH_TABLES:
            conn.execute(statement)
        MemoryStore.fts_rebuild(conn)

    @property
    def db_path(self) -> Path:
        """Filesystem path of the backing SQLite database (or ':memory:')."""
        return self._db_path

    @property
    def persona_dir(self) -> Path:
        """Persona directory containing this store — the parent of db_path.

        Function-style writers use this to locate the sibling pending-candidate
        queue (``pending_candidates.jsonl``) without threading persona_dir
        through every call. An in-memory store has no directory (the parent of
        ':memory:' is the process's working directory, #375), so asking for one
        raises ValueError instead of pointing a queue at the cwd.
        """
        if str(self._db_path) == ":memory:":
            raise ValueError("an in-memory MemoryStore has no persona directory")
        return self._db_path.parent

    @contextmanager
    def _rolls_back_on_error(self) -> Iterator[bool]:
        """Run a write and its commit; if either raises, roll back the transaction this block opened and re-raise.

        Yields whether this block is the one that opens the transaction. A commit that reports an error for a change that
        did land raises here like any other, except for a new memory (`_commit_new_memory`).

        sqlite3 opens a transaction before a write, and a write that fails leaves the connection inside it: the next
        writer's commit would then take the failed call's earlier statements with it, and the code that refuses to start
        inside an open transaction would refuse until then. A transaction the caller already had open on entry is not
        this block's to end, so it is left as it was. If the rollback itself raises, that error goes out and the original
        one stays attached to it as its context.
        """
        opened_here = not self._conn.in_transaction
        try:
            yield opened_here
        except BaseException:
            if opened_here and self._conn.in_transaction:
                self._conn.rollback()
            raise

    def _has_row(self, memory_id: str) -> bool:
        """True when a memory with this id is there. A plain look: no recall bump."""
        return self._conn.execute("SELECT 1 FROM memories WHERE id = ?", (memory_id,)).fetchone() is not None

    def _commit_new_memory(self, memory_id: str, opened_here: bool) -> None:
        """Commit the insert of a new memory; a commit SQLite refused counts as done when the row is there (#838 B107).

        `memories.db` is written before the change log, so a commit refused at the log leaves the row saved. Raised,
        each new try would save one more. The look is by the new row's own id: the change counter, which the links go by
        (`HebbianMatrix._write`), can be moved by another writer and would take a lost row for saved. No look while a
        transaction is open (a caller's own), and a look that fails leaves the commit's error to go out.

        Only a new memory: any other write of this store that did land is still reported as an error and the steps after it
        are skipped. Left as it is on purpose (owner, 2026-12-27): on a disk that full or broken little else works either.
        """
        try:
            self._conn.commit()
        except sqlite3.Error as exc:
            if opened_here and self._conn.in_transaction:
                self._conn.rollback()
            landed = False
            if not self._conn.in_transaction:
                try:
                    landed = self._has_row(memory_id)
                except sqlite3.Error:
                    pass
            if not landed:
                raise
            logger.warning("memory %s is saved, but its commit reported an error: %s", memory_id, exc)

    def checked_emotions(self, emotions: dict[str, Any], *, half_lives: Mapping[str, float | None] | None = None) -> dict[str, Any]:
        """The map of feelings checked against her vocabulary (see `checked`): the names to store, under her spellings, with their values.

        `half_lives` maps a raw name to the half-life a NEW name is added with (#784 A4 item 1); see `checked_emotions_report`."""
        if not emotions:
            return emotions
        return self.checked_emotions_report(emotions, half_lives=half_lives).kept

    def checked_emotions_report(
        self, emotions: Mapping[str, Any], *, half_lives: Mapping[str, float | None] | None = None
    ) -> FeelingsCheck:
        """`checked_emotions` with the names it dropped (`vocabulary_access.check_feelings_report`). A half-life given for a name she
        already has is ignored (her entry's stands); one that is not a finite number above 0 or null refuses the name."""
        from brain.emotion import vocabulary_access

        try:
            persona_dir: Path | None = self.persona_dir
        except ValueError:
            persona_dir = None
        fields = None
        if half_lives:
            # A half-life finds its feeling by tidied name, so "brand-new ache" applies to "Brand New Ache".
            from brain.emotion.vocabulary import canonical_name

            by_tidied = {canonical_name(k): v for k, v in half_lives.items() if isinstance(k, str)}
            fields = {
                raw: {"decay_half_life_days": by_tidied[canonical_name(raw)]}
                for raw in emotions
                if isinstance(raw, str) and canonical_name(raw) in by_tidied
            }
        return vocabulary_access.check_feelings_report(persona_dir, emotions, fields)

    def checked(self, memory: Memory) -> Memory:
        """The memory with its feelings checked against her vocabulary (spec section 6): the one place a write runs the check.

        Each name is used under the spelling her vocabulary has for it, a new name that passes the gate is added (by the owner, or
        through the bridge), and a name that cannot be used is dropped with its value; two spellings of one feeling carry their mean
        (`vocabulary_access.check_feelings`). A memory the check changes in no way is returned as it is. Otherwise a copy comes back
        with the checked feelings and with `_stored_score` and `_stored_peak` worked out from them, so a dropped name leaves no peak or
        score behind. An in-memory store has no persona folder, so only this process's registry answers.

        It runs BEFORE any write transaction (it may ask the bridge or take the vocabulary file's lock): called inside a transaction
        the caller already has open, it runs under that transaction's lock.
        """
        kept = self.checked_emotions(memory._stored_emotions)
        if kept == memory._stored_emotions:
            return memory
        from brain.emotion.vocabulary_access import finite_number

        numbers = [float(v) for v in kept.values() if finite_number(v)]
        return replace(memory, _stored_emotions=kept, _stored_score=float(sum(numbers)), _stored_peak=max(numbers, default=0.0))

    def create(self, memory: Memory, *, fold: bool = True, check_names: bool = True) -> str:
        """Insert a memory. Returns the id. Raises on duplicate id.

        The memory's feelings are checked against her vocabulary first (`checked`), before the write transaction and before the peak
        is worked out; the engine is told the checked memory. `check_names=False` keeps the names as given: for a write that moves
        feelings the memory already holds (a restore, an import), which must not lose a name, and for a caller that has just run
        `checked_emotions` itself (`add_memory`, which gates on the checked feelings) so the check runs once.

        A failed write is rolled back when this call opened the transaction it ran in (a transaction the caller already
        had open is left as it was), so a failure does not leave one open for the next writer. A refused commit whose row is
        there is a save (`_commit_new_memory`). A write that fails as over a
        damaged search index is the exception: any open transaction is rolled back, the index is checked and mended
        (`_mend_search_index`), and when that leaves no damage unmended the memory is written once more. A caller's earlier
        writes in that transaction are then lost although this call succeeds, so no caller holds one across it.

        After the commit, when `fold` is true, the emotion engine is told (`on_memory_committed`): the hook applies the
        memory's own emotions to the engine's state under its lock (a commit is never queued) and never raises into this call. `fold=False` is for a write that is not new
        experience (a restore, an import). An in-memory store tells nobody.

        Deliberately does NOT itself touch embeddings — MemoryStore has no
        embeddings dependency baked into `create()` (~11 call sites use it
        directly: brain/tools/impls/add_memory.py, crystallize_soul.py,
        brain/memory/pending.py, etc.). Embedding a memory on write,
        everywhere, would mean either threading an embeddings dependency
        through every one of those call sites, or this method spawning
        off-thread work itself (its own new sqlite connection per call, on a
        hot synchronous path some of those sites sit on) — both more
        invasive and riskier than the alternative that was chosen instead:
        the idle-chipped embedding backfill (brain/memory/embedding_backfill.py),
        which scans `memories` every supervisor tick and catches whatever a
        `create()` call didn't embed, regardless of which call site wrote it.
        New memories are lexically recallable immediately either way; an
        un-embedded one becomes semantically recallable within one backfill
        tick at the latest.

        ONE caller is the deliberate exception: `brain.engines.consolidation.
        _dispatch`'s promote branch calls this method, then immediately
        calls `embed_row(cand.id, cand.content)` on the freshly-inserted id
        (F1 #259 step 4, embed-on-write at pending-queue -> committed-memory
        promotion) — the steady-state path a promoted memory takes, so it is
        recallable semantically on the very next turn rather than waiting
        for backfill. This method itself stays embedding-agnostic; the two
        calls are simply sequenced at that one call site. See that module's
        docstring and hunts/semantic-retrieval/plan.md Part A #7 for the
        full backfill reasoning (Stage 2 of the local semantic-retrieval
        build).
        """
        if check_names:
            memory = self.checked(memory)

        def save() -> int | None:
            with self._rolls_back_on_error() as opened_here:
                rowid = self._insert_memory_row(memory)
                self._commit_new_memory(memory.id, opened_here)
            return rowid

        rowid = save_past_a_damaged_index(self._conn, save, self._mend_search_index)
        if fold:
            self._notify_committed(memory, rowid)
        return memory.id

    def _mend_search_index(self) -> bool:
        """Check the search index on this store's own connection and mend it, when the save of a new memory failed as it does
        over a damaged index (#838 B76, B86); True when the check ran to its end and left no damage unmended, also when
        another process had mended it just before. An index that is left unmended is asked about once more, and a file that
        cannot be saved into goes to the repair (B89).

        This is done for a new memory only. A change of an old memory's words, a fade, an unfade or a delete that fails over a
        damaged index fails until the index is mended (the memory stays as it was), and a search of an index damaged since
        the last check of it can come back empty or with an error until a save fails, a restart of the bridge or the next
        hourly copy run (#838 B90)."""
        if str(self._db_path) == ":memory:":
            return False
        # imported here: db_health imports this module
        from brain.memory.db_health import check_and_mend_search_index

        if check_and_mend_search_index(self._conn, self._db_path):
            return True
        hand_over_a_search_index(Path(self._db_path), "MemoryStore")
        return False

    def _insert_memory_row(self, memory: Memory) -> int | None:
        """The one INSERT of a memory row, uncommitted: `create` and `create_grief_touch_unless_recent` both run it, so the column list is written once.

        Returns the new row's rowid (`cursor.lastrowid`), which the caller hands to the emotion engine after the commit.
        """
        columns = _memory_columns(memory)
        cursor = self._conn.execute(
            f"INSERT INTO memories ({', '.join(columns)}) VALUES ({', '.join('?' * len(columns))})",  # noqa: S608
            tuple(columns.values()),
        )
        return cursor.lastrowid

    def merge_into(self, target: Memory, candidate: Memory, merged_content: str, *, engine_live: bool) -> None:
        """Write the consolidation merge's result into `target`: the merged content and, once the engine is live, the
        two memories' stored emotions merged (`_merge_emotions`), in ONE `update` call with ``fold=False``.

        This reads the stored emotions of both memories on purpose and is not a reader of their feelings: the merged map is
        written back to the row under its old ``created_at``, so a value already faded by age would be faded twice. A
        merge before the switch-over (``engine_live`` False) writes the content only. Raises `KeyError` as `update` does when
        the target row no longer exists.
        """
        fields: dict[str, Any] = {"content": merged_content}
        if engine_live:
            fields.update(emotions=_merge_emotions(target._stored_emotions, candidate._stored_emotions), fold=False, check_names=False)
        self.update(target.id, **fields)

    def emotion_engine(self) -> Any | None:
        """The emotion engine for this store's persona directory, or None for an in-memory store (it has no directory).

        `brain.emotion.engine` is imported here, not at the top: it pulls `brain.utils.memory`, which imports this module.
        """
        try:
            persona_dir = self.persona_dir
        except ValueError:
            return None
        from brain.emotion import engine

        return engine.engine_for(persona_dir)

    def _notify_committed(self, memory: Memory, rowid: int | None) -> None:
        """Tell the engine a row was committed, with the rowid the insert gave it (on a copy: the caller's memory is not changed).

        All of it is inside the guard: a failure here must not reach the write.
        """
        try:
            target = self.emotion_engine()
            if target is not None:
                target.on_memory_committed(replace(memory, rowid=rowid))
        except Exception:
            logger.error("MemoryStore.create: telling the emotion engine about %s failed", memory.id, exc_info=True)

    def _notify_assigned(self, before: Memory, new_emotions: dict[str, float]) -> None:
        """Tell the engine a row that had no feelings now has some: the row as it was before the update (its rowid from the update's own lookup), with the new emotions."""
        try:
            if before._stored_emotions or not new_emotions:
                return
            target = self.emotion_engine()
            if target is not None:
                target.on_emotions_assigned(replace(before, _stored_emotions=dict(new_emotions)))
        except Exception:
            logger.error("MemoryStore.update: telling the emotion engine about %s failed", before.id, exc_info=True)

    def embed_row(self, memory_id: str, content: str) -> None:
        """Compute + persist the retrieval embedding for one existing row
        (F1 #259 step 4: embed-on-write).

        Embeds `content` via the process-cached production provider
        (`brain.memory.embeddings.build_embedding_provider()`, looked up
        through the module so a test's monkeypatch on the module attribute
        is honored, mirroring every other dynamic-lookup call site in this
        codebase), writes
        `embedding` + `embedding_model_id` straight onto the row (no
        content-hash side table involved), and pushes the vector into this
        db's warm `EmbeddingMatrix` (`brain.memory.embedding_matrix.
        build_embedding_matrix(self.db_path)`) so it is immediately
        recall-visible in this process without waiting for a lazy rebuild.

        In the bridge it never waits for the model's download: while the model
        is not built it raises `EmbeddingNotReadyError` at once (#833).

        Raises on any failure computing/persisting the embedding itself
        (provider/model error, sqlite error) — deliberately NOT fail-soft
        there. The caller decides how to handle a failed embed; e.g.
        `brain.engines.consolidation._dispatch` wraps its call in a local
        try/except and leaves the row's embedding NULL for the later idle
        backfill to pick up, rather than aborting the whole drain tick over
        one bad embed. `MemoryStore._reembed_or_clear` below is the other
        caller, with its own failure handling (clear + evict).

        The warm-matrix `put` AFTER the row commit is different: by that
        point the row is already durably embedded (the DB is the source of
        truth; the matrix is a cache that self-heals on rebuild — see
        `build_embedding_matrix`), so a `put` failure must NOT be reported
        as an embed failure (F1 #259 increment-3 red-team fix, F3) — it is
        logged and swallowed, never raised out of this method, so a caller
        counting embed successes/failures (the backfill's `errors` field)
        doesn't misclassify an already-committed row as failed.

        Computes, then delegates the persist step to `write_embedding` (F1
        #259 F3) — see that method for the row-UPDATE + matrix-`put` details.
        `write_embedding` exists as its own method so a caller that has
        ALREADY computed a vector elsewhere (consolidation's Pass-2 judge,
        F3 below) can persist it directly without a second, redundant
        provider call.
        """
        from brain.memory import embeddings as embeddings_mod

        provider = embeddings_mod.get_ready_embedding_provider()
        vec = provider.embed(content).astype("float32")
        self.write_embedding(memory_id, vec, provider.model_id())

    def write_embedding(self, memory_id: str, vector: np.ndarray, model_id: str) -> None:
        """Persist a PRECOMPUTED embedding vector directly onto a row + the
        warm matrix, without calling the embedding provider (F1 #259 F3:
        consolidation's Pass-2 now embeds a candidate ONCE, before the Haiku
        judge runs — so the vector is available for the cosine
        `_related_existing` retrieval — and reuses that SAME vector here at
        promotion instead of a second, redundant `embed_row` compute; see
        `brain.engines.consolidation._dispatch`'s promote branch).

        Mirrors `embed_row`'s persist step exactly (row UPDATE + matrix
        `put`, with the identical matrix-put-failure-is-swallowed contract
        below) but skips the compute step — `embed_row` itself now computes
        the vector, then calls this method to do the actual persisting, so
        the two never drift apart.
        """
        from brain.memory.embedding_matrix import build_embedding_matrix

        vec = np.asarray(vector, dtype=np.float32)
        self._conn.execute(
            "UPDATE memories SET embedding = ?, embedding_model_id = ? WHERE id = ?",
            (vec.tobytes(), model_id, memory_id),
        )
        self._conn.commit()
        try:
            build_embedding_matrix(self.db_path).put(memory_id, vec)
        except Exception:  # noqa: BLE001 — row is already committed-embedded; a
            # matrix-cache write failure must not surface as an embed failure.
            logger.warning(
                "MemoryStore.write_embedding: warm-matrix put failed for id=%s after "
                "the row's embedding was already committed — the matrix "
                "self-heals on rebuild, so this is logged, not raised",
                memory_id,
                exc_info=True,
            )

    def _reembed_or_clear(self, memory_id: str, content: str) -> None:
        """Keep a row's embedding coherent with its content after ANY
        content-mutating path (F1 #259 step 5, flag-2 resolved: SYNCHRONOUS
        re-embed, mirroring `fade()`'s existing synchronous-rewrite
        behavior). Called AFTER the row's content UPDATE has already
        committed, from `fade()`, `update(memory_id, content=...)`,
        `unfade()` and `refresh_faded_emotions` (when it dated the text).

        Row-id keying is NOT self-healing the way the old content-hash cache
        was: new content under the SAME id has no `embedding IS NULL` signal
        for the idle backfill to catch, so every content-changing path must
        re-embed synchronously or explicitly clear the now-stale vector —
        never leave a vector on the row that no longer matches its content.

        On success: re-embeds via `embed_row` (row + warm matrix updated
        together). On failure (provider/model error): CLEARS the row's
        `embedding`/`embedding_model_id` columns and evicts the matrix
        entry — a NULL row (picked up by the later idle backfill) is always
        safer than a vector silently describing stale content. Best-effort:
        an error clearing/evicting is logged, never raised — a content
        mutation must not fail because embedding bookkeeping failed.
        """
        from brain.memory import embeddings as embeddings_mod

        try:
            self.embed_row(memory_id, content)
            return
        except embeddings_mod.EmbeddingNotReadyError:
            # The bridge's background thread is still building the model (#833): clear the stale vector below, the
            # idle backfill embeds the new text once the model is built.
            logger.debug("MemoryStore._reembed_or_clear: embedding model not built yet for id=%s", memory_id)
        except Exception:  # noqa: BLE001 — degrade to clear, never raise
            logger.warning(
                "MemoryStore._reembed_or_clear: embed failed for id=%s — "
                "clearing the now-stale embedding instead",
                memory_id,
                exc_info=True,
            )
        try:
            self._conn.execute(
                "UPDATE memories SET embedding = NULL, embedding_model_id = NULL WHERE id = ?",
                (memory_id,),
            )
            self._conn.commit()
            from brain.memory.embedding_matrix import build_embedding_matrix

            build_embedding_matrix(self.db_path).evict(memory_id)
        except Exception:  # noqa: BLE001 — best-effort cleanup, never raise
            logger.warning(
                "MemoryStore._reembed_or_clear: failed to clear/evict stale embedding for id=%s",
                memory_id,
                exc_info=True,
            )

    def set_cluster_memberships(
        self,
        memberships: dict[str, int],
        centroids: np.ndarray,
        *,
        model_id: str,
    ) -> None:
        """Atomically replace `model_id`'s cluster memberships (on the
        `memories` row's `cluster_id`/`cluster_model_id` columns) + its
        centroids (`cluster_centroids` table) with the result of one
        clustering pass (F1 #259 increment 4).

        This is the row/table-based successor to the old
        `MemoryClusterStore.replace_pass` (`brain/memory/clustering.py`) —
        it ports that method's two load-bearing properties onto the new
        storage rather than reinventing them:

        WHOLESALE-REPLACE, scoped to `model_id`: every row currently
        tagged `cluster_model_id = model_id` is cleared FIRST (`cluster_id`
        / `cluster_model_id` -> NULL), then every memory id present in
        `memberships` gets its `cluster_id`/`cluster_model_id` (re)stamped.
        A memory id clustered by a PRIOR pass but absent from THIS pass's
        `memberships` (its embedding was evicted/faded/dropped out of the
        warm-matrix snapshot since) ends up NULL, not a stale `cluster_id`
        pointing at a centroid this pass may have deleted — mirroring
        `replace_pass`'s own delete-then-reinsert symmetry, just keyed by
        memory id instead of content_hash (I2: two byte-identical memories
        no longer share one tag, each gets its own — the intended identity
        change per spec §1).

        ONE transaction, ONE commit: the membership clear, the membership
        (re)stamps, AND the centroid replace below all share one
        uncommitted SQLite transaction, committed once at the end — a
        crash mid-write leaves this at exactly the LAST successfully
        committed pass's state (never a mix of old/new memberships, and
        never memberships without their matching centroids). This is what
        makes `run_clustering_pass` idempotent/resumable, same guarantee
        `replace_pass` provided for the old side table.
        """
        self._conn.execute(
            "UPDATE memories SET cluster_id = NULL, cluster_model_id = NULL "
            "WHERE cluster_model_id = ?",
            (model_id,),
        )
        self._conn.executemany(
            "UPDATE memories SET cluster_id = ?, cluster_model_id = ? WHERE id = ?",
            [(cluster_id, model_id, mem_id) for mem_id, cluster_id in memberships.items()],
        )
        self._conn.execute("DELETE FROM cluster_centroids WHERE model_id = ?", (model_id,))
        self._conn.executemany(
            "INSERT INTO cluster_centroids (model_id, cluster_id, centroid, dim) "
            "VALUES (?, ?, ?, ?)",
            [
                (model_id, i, centroid.astype(np.float32).tobytes(), centroid.shape[0])
                for i, centroid in enumerate(centroids)
            ],
        )
        self._conn.commit()

    def get_cluster_id(self, memory_id: str) -> tuple[int, str] | None:
        """`(cluster_id, cluster_model_id)` for `memory_id`'s row, or
        `None` when the row doesn't exist or hasn't been clustered
        (`cluster_id IS NULL`) — the raw row read `cluster_tag_for_memory`
        (`brain/memory/clustering.py`) layers its model_id-scoping check on
        top of (never bumps recall — this is a metadata read, not a
        surfacing event)."""
        row = self._conn.execute(
            "SELECT cluster_id, cluster_model_id FROM memories WHERE id = ?",
            (memory_id,),
        ).fetchone()
        if row is None or row["cluster_id"] is None:
            return None
        return int(row["cluster_id"]), row["cluster_model_id"]

    def log_calibration_sample(
        self,
        query: str,
        candidate_ids: list[str],
        reranker_scores: list[float],
        reranker_model_id: str,
        candidate_docs: list[str] | None = None,
        *,
        score_scale: str = CALIBRATION_SCORE_SCALE,
    ) -> None:
        """Log one recall turn's (query, candidate ids, reranker scores) row
        to `calibration_log` (F2a #250 inc4).

        `query` must be the literal raw `user_input` string the caller
        embedded/reranked this turn — byte-identical, never a synthesized
        or reconstructed query (spec Section 4 / acceptance #5). `candidate_
        ids` and `reranker_scores` are the ALREADY-COMPUTED per-turn rerank
        output (same order, 1:1) — this method does no scoring of its own.
        `reranker_model_id` is stamped per row so a later floor-derivation
        pass can filter to one reranker's score scale.

        `candidate_docs` (F2c inc1, data foundation only — spec §3 Addition
        B): the RECALL-TIME candidate doc-text snapshot, positionally
        aligned with `candidate_ids` 1:1 — the caller's already-in-hand
        content strings for this turn's candidates (e.g. `semantic_recall.
        run_semantic_recall`'s `real_documents`, sliced the same way
        `candidate_ids` itself is), never a re-fetch from `memories` at some
        later time (a memory can be edited/pruned/forgotten between being
        logged and being labeled/trained on, so a later re-fetch would
        silently drift from what was actually scored this turn). Optional
        and defaults to `None` (stored as SQL NULL) so callers that don't
        have doc text in hand keep working unchanged — this method does no
        fetching of its own.

        F2b (#276 §5): on the reranked path `reranker_scores` is the caller's
        already-NORMALIZED per-query anchor-corrected value (`brain.memory.
        reranker.normalize_against_anchors`'s output), not the raw
        cross-encoder score, stamped `score_scale = CALIBRATION_SCORE_SCALE`
        ('normalized', the default). This method does no normalization
        itself; it trusts the caller the same way it already trusts
        `candidate_ids`/`reranker_scores` to be the already-computed per-turn
        output.

        Name-recall fix R2 (spec §2, S25, S60): the no-rerank path logs its
        cosine similarities with `score_scale=COSINE_SCORE_SCALE` and the
        EMBEDDER model id in `reranker_model_id` (the legacy column name; the
        cosine floor is keyed by that same id). The row is stamped with the
        scale the scores are actually on, so a fit never sees a score on the
        wrong scale. An unknown scale is refused rather than stamped.

        ONE bounded INSERT — no embedding, no model call, off the hot path
        in every sense except this single cheap write (I6). Fail-soft is
        the CALLER's job (`semantic_recall.run_semantic_recall` wraps this
        call in its own try/except so a logging failure here can never
        break recall) — this method itself does not swallow errors, so a
        caller that forgets to guard it fails loudly instead of silently
        losing calibration data.
        """
        if score_scale not in (CALIBRATION_SCORE_SCALE, COSINE_SCORE_SCALE):
            raise ValueError(f"log_calibration_sample: unknown score_scale {score_scale!r}")
        self._conn.execute(
            "INSERT INTO calibration_log "
            "(query, candidate_ids, reranker_scores, reranker_model_id, score_scale, "
            "candidate_docs) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (
                query,
                json.dumps(list(candidate_ids)),
                json.dumps([float(s) for s in reranker_scores]),
                reranker_model_id,
                score_scale,
                json.dumps(list(candidate_docs)) if candidate_docs is not None else None,
            ),
        )
        self._conn.commit()

    def prune_calibration_log(
        self, *, window_days: float | None = None, now: datetime | None = None
    ) -> int:
        """Delete `calibration_log` rows whose `day_bucket` falls outside the
        rolling retention window (F2a #250 inc5, spec Section 5 / acceptance
        5b), keeping the table bounded instead of growing forever.

        `window_days` defaults to the live `calibration.retention_window_days`
        tunable (see `CALIBRATION_LOG_RETENTION_WINDOW_DAYS` above) when not
        passed explicitly — read at call time via `tunables.get_tunable` so an
        operator's change applies with no restart, mirroring
        `brain/memory/reranker.py`'s `LATENCY_BUDGET_SECONDS` pattern. The
        window itself is PROVISIONAL (see the tunable's own comment) — its
        full derivation is finalized in F2a inc7 once the calibration sample
        size exists.

        `day_bucket` is a `YYYY-MM-DD` string (see the CREATE TABLE default
        above), so a lexicographic string comparison against the cutoff date
        is a correct date comparison with no parsing needed.

        F2c inc8 — the one-week Haiku HOLD (spec §3 "Retention vs the weekly
        tick", AC14): a row outside this window is still KEPT when it carries
        a Haiku decision (≥1 non-None `haiku_label` position) that the weekly
        judge self-tune has not yet trained on (`selftune_consumed_at IS
        NULL`) and it was logged less than one weekly cadence ago
        (`_selftune_week_cutoff`). Every other row outside the window is
        deleted exactly as before; this method never deletes a row the
        window keeps. It also records the window's cutoff as the F2a VIEW
        CUTOFF (high-water, `calibration_log_retention_state`) so F2a's floor
        fit ignores held rows and sees exactly what it saw before inc8
        (AC10; see `labeled_calibration_pairs`).

        Called from the daily calibration tick (`_run_calibration_tick` in
        `brain/bridge/supervisor.py`), off the hot path (I6) — never from a
        per-turn recall path. Returns the number of rows deleted (0 if none
        were due).
        """
        if window_days is None:
            window_days = tunables.get_tunable(
                "calibration.retention_window_days", CALIBRATION_LOG_RETENTION_WINDOW_DAYS
            )
        ref = now if now is not None else datetime.now(UTC)
        if ref.tzinfo is not None:
            # F2c inc9: same normalization as `_selftune_week_cutoff`, so a
            # tz-aware non-UTC `now` cuts on its UTC date (identity for UTC).
            ref = ref.astimezone(UTC)
        cutoff_bucket = (ref - timedelta(days=window_days)).strftime("%Y-%m-%d")
        stored = self._f2a_view_cutoff_bucket()
        view = cutoff_bucket if stored is None else max(stored, cutoff_bucket)
        self._conn.execute(
            "INSERT INTO calibration_log_retention_state (id, f2a_view_cutoff_bucket) VALUES (1, ?) "
            "ON CONFLICT(id) DO UPDATE SET f2a_view_cutoff_bucket = excluded.f2a_view_cutoff_bucket",
            (view,),
        )
        deleted = self._delete_unheld_before(cutoff_bucket, now=ref)
        self._conn.commit()
        return deleted

    def _f2a_view_cutoff_bucket(self) -> str | None:
        """The stored F2a view cutoff (F2c inc8), or `None` when no prune has
        run since inc8 (then no row is held and F2a reads are unfiltered)."""
        row = self._conn.execute(
            "SELECT f2a_view_cutoff_bucket FROM calibration_log_retention_state WHERE id = 1"
        ).fetchone()
        return row["f2a_view_cutoff_bucket"] if row is not None else None

    def _delete_unheld_before(self, cutoff_bucket: str, *, now: datetime | None) -> int:
        """Delete every `calibration_log` row with `day_bucket < cutoff_bucket`
        that the one-week Haiku hold does NOT keep (F2c inc8). Held = carries
        ≥1 Haiku decision (`_haiku_decision_count`, the gate's own unit) AND is
        unconsumed AND `logged_at >= _selftune_week_cutoff(now)`. Does not
        commit (callers do). Returns the number of rows deleted."""
        week_cutoff = _selftune_week_cutoff(now)
        cur = self._conn.execute(
            "DELETE FROM calibration_log WHERE day_bucket < ? AND ("
            "haiku_label IS NULL OR selftune_consumed_at IS NOT NULL OR logged_at < ?)",
            (cutoff_bucket, week_cutoff),
        )
        deleted = cur.rowcount
        # The rows left below the cutoff all have a non-NULL `haiku_label`, are
        # unconsumed and are inside the week; drop the ones whose list carries
        # no Haiku decision at all (all-None — judge-labeled with no tie-break).
        remaining = self._conn.execute(
            "SELECT id, haiku_label FROM calibration_log WHERE day_bucket < ?", (cutoff_bucket,)
        ).fetchall()
        no_decision = [(int(r["id"]),) for r in remaining if _haiku_decision_count(r["haiku_label"]) == 0]
        if no_decision:
            self._conn.executemany("DELETE FROM calibration_log WHERE id = ?", no_decision)
            deleted += len(no_decision)
        return deleted

    def clear_selftune_held_rows(self, *, now: datetime | None = None) -> int:
        """Clear the weekly self-tune's accumulated rows once it has trained on
        them (F2c inc8, spec §3: "the accumulated rows are cleared once the
        weekly self-tune has trained on them"). Deletes every row that exists
        ONLY because of the one-week hold (`day_bucket` below the stored F2a
        view cutoff) and no longer qualifies for it — consumed (= trained on,
        spec §2) or past a week. Never touches a row inside F2a's own window
        (F2a's daily fit may still read it, AC10): a consumed in-window row is
        already out of the self-tune's accumulated list via its consumed
        marker and is pruned later by F2a's own 3-day rule. An UNCONSUMED held
        row (e.g. spec §5 2B's legacy doc-absent row on an ACCEPT week) stays
        held and counted until it passes a week.

        No-op (returns 0) when no view cutoff is stored: no prune has run
        since inc8, so no row is held. Called only at the end of a FIRED
        weekly self-tune tick (`judge_selftune._run_judge_selftune_tick`),
        offline (I6). Returns the number of rows deleted."""
        view = self._f2a_view_cutoff_bucket()
        if view is None:
            return 0
        deleted = self._delete_unheld_before(view, now=now)
        self._conn.commit()
        return deleted

    def sample_unlabeled_calibration_rows(
        self, limit: int, *, cosine: bool | None = None
    ) -> list[dict[str, Any]]:
        """Return up to `limit` `calibration_log` rows with no
        `local_judge_label` yet (F2a #250 inc6, spec Section 6/7) — the daily
        judge pass's SAMPLE, not every logged row (the spec's explicit
        "sampling IS the design"). `limit` bounds the local judge's daily
        compute on the no-AVX2 potato baseline — see
        `relevance_judge.CALIBRATION_SAMPLE_ROWS` for that value's
        derivation.

        Randomized via SQL `RANDOM()` rather than oldest/newest-N, so an
        unlabeled backlog doesn't systematically bias the sample toward one
        time-of-day's query mix. `candidate_ids` / `reranker_scores` are
        decoded from their stored JSON here so callers work with plain
        Python lists, not raw JSON strings — mirrors how `get()` decodes
        `metadata_json` before returning a `Memory`.

        `cosine` (name-recall fix R2, S25: the tick labels the two scales
        separately, so neither dilutes the other's daily sample): `None`
        (default) samples every unlabeled row, `False` only rows NOT on the
        cosine scale, `True` only cosine-scale rows.

        Read-only: does not bump `recall_count` (reads `calibration_log`,
        not `memories`) and does not label anything itself — labeling +
        writeback is the caller's job (`relevance_judge.
        label_calibration_sample` + `write_calibration_labels` below).
        """
        scale_clause = ""
        params: tuple[Any, ...] = ()
        if cosine is True:
            scale_clause = " AND score_scale = ?"
            params = (COSINE_SCORE_SCALE,)
        elif cosine is False:
            scale_clause = " AND score_scale != ?"
            params = (COSINE_SCORE_SCALE,)
        rows = self._conn.execute(
            "SELECT id, query, candidate_ids, reranker_scores, reranker_model_id "
            "FROM calibration_log WHERE local_judge_label IS NULL"
            + scale_clause
            + " ORDER BY RANDOM() LIMIT ?",
            (*params, int(limit)),
        ).fetchall()
        return [
            {
                "id": row["id"],
                "query": row["query"],
                "candidate_ids": json.loads(row["candidate_ids"]),
                "reranker_scores": json.loads(row["reranker_scores"]),
                "reranker_model_id": row["reranker_model_id"],
            }
            for row in rows
        ]

    def write_calibration_labels(
        self,
        row_id: int,
        local_judge_label: list[str],
        haiku_label: list[str | None],
        local_judge_raw_score: list[float | None] | None = None,
    ) -> None:
        """Write back the local judge's + Haiku tie-break's per-candidate
        labels for one `calibration_log` row (F2a #250 inc6, spec Section 6).

        Both lists are POSITIONALLY aligned with that row's `candidate_ids`
        (same convention `candidate_ids`/`reranker_scores` already use),
        stored as JSON in their respective TEXT columns. `haiku_label`
        entries are `None` except at the ambiguous-band positions the local
        judge routed to Haiku (non-ambiguous positions never call Haiku, per
        acceptance #7) — a `None` means "no override; the local judge's own
        provisional label at that position stands."

        `local_judge_raw_score` (F2c inc1, data foundation only — spec §3
        Addition A): the bge judge's RAW per-candidate score/logit, also
        POSITIONALLY aligned with `candidate_ids`, stored as JSON in
        `local_judge_raw_score`. A `None` entry means this position was
        never scored (the `"unknown"`/`"error"` label sentinels — a deleted
        candidate or a judge failure on that candidate, see
        `relevance_judge.label_calibration_sample`), distinct from a real
        score of 0.0. Optional and defaults to `None` (the whole column
        stays NULL for this row) so a caller that doesn't have raw scores
        in hand — e.g. any test exercising only the label-writing path —
        keeps working unchanged.

        Once `local_judge_label` is non-NULL the row no longer matches
        `sample_unlabeled_calibration_rows`'s `WHERE` clause, so a row is
        never re-sampled or re-labeled on a later tick.
        """
        self._conn.execute(
            "UPDATE calibration_log SET local_judge_label = ?, haiku_label = ?, "
            "local_judge_raw_score = ? WHERE id = ?",
            (
                json.dumps(local_judge_label),
                json.dumps(haiku_label),
                json.dumps(local_judge_raw_score) if local_judge_raw_score is not None else None,
                row_id,
            ),
        )
        self._conn.commit()

    def labeled_calibration_pairs(
        self, reranker_model_id: str, score_scale: str = CALIBRATION_SCORE_SCALE
    ) -> list[tuple[float, str]]:
        """`(reranker_score, effective_label)` pairs for the MOST RECENTLY
        COMPLETED DAY's LABELED `calibration_log` rows matching
        `reranker_model_id` (F2a #250 inc7, spec Section 7; pre-flip
        revision Change 1, "nimble floor") — the floor-derivation fit's
        ONLY caller/input (`floor_calibration.derive_and_persist_floor`).

        Pre-flip revision Change 1 DAY-SCOPES this read: before Change 1,
        this method drew from EVERY currently-retained labeled row for this
        model_id (the full multi-day retention window, pooled). That pooled
        read let one severely-stale day keep outvoting a genuine, fast
        corpus shift for as long as the retention window stayed wide — the
        confirmed root cause of a permanent floor lock (spec's T7 Part A).
        Change 1's fix: scope to the MOST RECENTLY COMPLETED DAY only —
        this method's own `day_bucket` boundary (Change 1's Open
        Reconfirmation "the single-day fit window's exact bound"), resolved
        here as: the MAX `day_bucket` among this model_id's own USABLE
        labeled rows (same WHERE clause as the pair read itself, below) —
        reusing the EXISTING `day_bucket` column (the same one `prune_
        calibration_log`'s retention window already keys on) rather than
        introducing a second, rolling-24h time-anchoring scheme. This
        naturally tracks whichever day a caller's own seeded/logged data
        actually lands on, with no dependency on wall-clock `now` at call
        time — a day is "the most recently completed one" once no later
        day's rows have been judge-labeled yet for this model_id.

        Each row's `candidate_ids` / `reranker_scores` / `local_judge_label`
        / `haiku_label` are all POSITIONALLY aligned (the convention every
        calibration_log writer/reader in this module already follows); this
        method zips them per-row and, per candidate position, takes the
        EFFECTIVE label as `haiku_label[i]` when non-null (the Haiku
        tie-break OVERRIDES the local judge at ambiguous-band positions),
        else `local_judge_label[i]` (spec Section 6/7's stated precedence).
        Positions labeled `"unknown"` (candidate no longer exists) or
        `"error"` (judge failure on that candidate) are SKIPPED — neither
        is a usable relevant/irrelevant ground-truth label for a threshold
        fit.

        F2b (#276 §5): additionally filters to `score_scale =
        CALIBRATION_SCORE_SCALE` ('normalized') — this is the floor-fit's
        ONLY sampler (see `floor_calibration.py`), so this is the one place
        the raw/normalized scale split actually matters. A pre-F2b row
        logged on the raw scale is excluded outright, never mixed into a
        fit trained against normalized-scale scores (mixing scales would
        silently corrupt the derived floor — the two are not comparable, a
        constant per-query offset separates them). The MAX-`day_bucket`
        lookup below is scoped by this same score_scale filter, so a
        raw-scale row can never be picked as "the most recent day" either.

        Name-recall fix R2 (S25, "floor fits never mix scales"): `score_scale`
        picks the ONE scale this read fits (default 'normalized', the
        reranker floor; the cosine floor's fit passes 'cosine' with the
        embedder model id in the `reranker_model_id` slot). The day-scoping,
        labels and the F2c hold filter are identical for both.

        Read-only: does not bump `recall_count` and does not label or
        write anything (mirrors `sample_unlabeled_calibration_rows`'s own
        read-only posture).
        """
        # F2c inc8 (AC10): a row whose `day_bucket` is below the stored F2a view
        # cutoff exists only because the weekly self-tune's one-week Haiku hold
        # kept it (before inc8 the prune that set the cutoff deleted it), so
        # this fit must not see it — otherwise, after a few idle days, a held
        # Haiku-only day would become "the most recently completed day". No
        # stored cutoff (no prune since inc8) ⇒ no row is held ⇒ no filter.
        view = self._f2a_view_cutoff_bucket() or ""
        max_day_row = self._conn.execute(
            "SELECT MAX(day_bucket) AS max_day FROM calibration_log "
            "WHERE reranker_model_id = ? AND local_judge_label IS NOT NULL AND score_scale = ? "
            "AND day_bucket >= ?",
            (reranker_model_id, score_scale, view),
        ).fetchone()
        most_recent_day = max_day_row["max_day"] if max_day_row is not None else None
        if most_recent_day is None:
            return []
        rows = self._conn.execute(
            "SELECT reranker_scores, local_judge_label, haiku_label FROM calibration_log "
            "WHERE reranker_model_id = ? AND local_judge_label IS NOT NULL "
            "AND score_scale = ? AND day_bucket = ? AND day_bucket >= ?",
            (reranker_model_id, score_scale, most_recent_day, view),
        ).fetchall()
        pairs: list[tuple[float, str]] = []
        for row in rows:
            scores = json.loads(row["reranker_scores"])
            local_labels = json.loads(row["local_judge_label"])
            haiku_labels = (
                json.loads(row["haiku_label"]) if row["haiku_label"] is not None else [None] * len(scores)
            )
            for score, local_label, haiku_label in zip(scores, local_labels, haiku_labels, strict=False):
                effective = haiku_label if haiku_label is not None else local_label
                if effective in ("relevant", "irrelevant"):
                    pairs.append((float(score), effective))
        return pairs

    def get_persisted_reranker_floor(self, reranker_model_id: str) -> dict[str, Any] | None:
        """Return ONLY the PERSISTED `reranker_floor_calibration` row for
        `reranker_model_id`, or `None` if none exists — never the transient
        bootstrap fallback `get_reranker_floor` serves on a miss (F2a
        inc8). Read-only: does not write or bump anything.

        Pre-flip revision Change 1: this is the persisted-only half
        `get_reranker_floor` below was refactored to share with
        `floor_calibration.derive_and_persist_floor`'s own data-starvation
        backstop, which needs to tell "a real prior row exists to hold"
        apart from "no row exists, and the caller would otherwise be
        looking at the transient bootstrap" — `get_reranker_floor` itself
        conflates the two (by design, for its OWN callers, which want
        SOME floor, persisted or not); the backstop must not.
        """
        row = self._conn.execute(
            "SELECT reranker_model_id, floor, raw_fit_floor, sample_pairs, is_cold_start, "
            "updated_at, score_scale "
            "FROM reranker_floor_calibration WHERE reranker_model_id = ?",
            (reranker_model_id,),
        ).fetchone()
        if row is None:
            return None
        return {
            "reranker_model_id": row["reranker_model_id"],
            "floor": float(row["floor"]),
            "raw_fit_floor": float(row["raw_fit_floor"]),
            "sample_pairs": int(row["sample_pairs"]),
            "is_cold_start": bool(row["is_cold_start"]),
            "updated_at": row["updated_at"],
            "score_scale": row["score_scale"],
        }

    def get_reranker_floor(self, reranker_model_id: str) -> dict[str, Any] | None:
        """Return the operative reranker floor for `reranker_model_id`
        (F2a #250 inc7/inc8, spec Section 7).

        Checks the PERSISTED `reranker_floor_calibration` row first (written
        by the daily calibration tick, `floor_calibration.derive_and_
        persist_floor`, via `get_persisted_reranker_floor` above) — if one
        exists, it is returned and this method does no further work.

        If no row exists yet (fresh install / early days / a brand-new
        reranker model_id that has never been calibrated, or a deploy still
        inside the data-starvation backstop's ramp), F2a inc8 (#250 §7 UPDATED,
        Roy 2026-09-18's bootstrap-floor ruling) serves a derived,
        process-wide-cached BOOTSTRAP floor instead of `None`
        (`floor_calibration.get_bootstrap_floor`, jina-only, torch-free, from
        the bundled `_FP16_GATE_PAIRS`), never persisted to this table.

        Name-recall fix S85 (revised): this method NEVER computes that
        bootstrap. It returns the persisted row, else the cached bootstrap
        (`floor_calibration.peek_bootstrap_floor`), else `None`. The bootstrap
        is computed in the background on FIRST NEED (S91: a reranked turn that
        finds no floor takes the cosine path and flags it,
        `brain.memory.floor_startup.request_rerank_bootstrap`); a failed one
        is retried in the background on each incoming message (S92) and at the
        next lull by the central cadence job; `None` (not computed yet, or it
        failed) means the reranker cannot gate the turn and recall takes the
        no-rerank path (name-recall fix R2, spec §2), which is keyword-only
        while the cosine floor is also missing.

        A persisted row, once the tick writes one, is read FIRST on every
        subsequent call and supersedes the bootstrap for good.

        Read-only: does not write or bump anything.
        """
        persisted = self.get_persisted_reranker_floor(reranker_model_id)
        if persisted is not None:
            return persisted
        from brain.memory.floor_calibration import peek_bootstrap_floor

        # S85 (revised): the reply path only PEEKS the process cache; the
        # bootstrap is computed at process start / retried at the next lull.
        return peek_bootstrap_floor(reranker_model_id)

    def reranker_floor_is_stale(self, reranker_model_id: str) -> bool:
        """True iff `reranker_model_id`'s PERSISTED `reranker_floor_
        calibration` row is either ABSENT or still on the pre-F2b RAW score
        scale (F2b #276 §6, inc3's deploy-time one-time-recalibration
        trigger).

        Reads the persisted row DIRECTLY (not through `get_reranker_floor`,
        which serves a transient, never-persisted bootstrap floor on a miss
        — that in-memory fallback is irrelevant here: this check exists
        purely to decide whether the ON-DISK row needs one out-of-cycle
        `floor_calibration.derive_and_persist_floor` pass, so an ABSENT row
        must read as stale exactly like a present-but-'raw' one, not be
        masked by the bootstrap's existence).

        Called ONLY by the bridge-startup deploy-recalibration check
        (`brain.bridge.supervisor._run_deploy_recalibration_check`) — never
        by the per-recall floor gate itself, which always goes through
        `get_reranker_floor` (persisted-or-bootstrap) unconditionally and
        does not care about staleness on a per-turn basis.

        A model_id that has never had ANY row written (fresh install, or a
        newly-registered reranker model_id) reads as stale too — the
        out-of-cycle pass then runs F2a's own cold-start path (now
        normalized-scale per §5b), landing a scale-correct floor
        immediately instead of waiting on the bootstrap's transient,
        never-persisted default.

        Read-only: does not write or bump anything.
        """
        row = self._conn.execute(
            "SELECT score_scale FROM reranker_floor_calibration WHERE reranker_model_id = ?",
            (reranker_model_id,),
        ).fetchone()
        if row is None:
            return True
        return row["score_scale"] != CALIBRATION_SCORE_SCALE

    def write_reranker_floor(
        self,
        reranker_model_id: str,
        *,
        floor: float,
        raw_fit_floor: float,
        sample_pairs: int,
        is_cold_start: bool,
        score_scale: str = CALIBRATION_SCORE_SCALE,
    ) -> None:
        """Upsert this cycle's derived floor for `reranker_model_id` (F2a
        #250 inc7, spec Section 7) — the ONLY write path into
        `reranker_floor_calibration` (I1: a table in memories.db, never a
        side file). `INSERT ... ON CONFLICT DO UPDATE` keyed on
        `reranker_model_id` (its PRIMARY KEY): a model_id's row is replaced
        wholesale each accepted cycle, never accumulated — this table
        tracks the CURRENT floor per model_id, not a history of past ones.
        Pre-flip revision Change 1 removed the EMA smoothing this docstring
        used to cite here as the reason no history is kept — post-Change-1
        there is no smoothing left to carry history forward AT ALL: `floor`
        is simply THIS cycle's raw fit, and the prior value is either held
        untouched (never reaching this method — see below) or fully
        replaced, never blended.

        Called only when a cycle's derivation is ACCEPTED (the most
        recently completed day's raw fit, per Change 1 — no more cold-start
        branch) — a held/rejected cycle (`FloorDerivationOutcome.accepted
        is False`, Change 1's data-starvation backstop) must NOT call this,
        leaving the previously persisted row (or its absence) untouched.

        `score_scale` (F2b #276 §6): defaults to the CURRENT scale
        (`CALIBRATION_SCORE_SCALE` = 'normalized') — post-§5b, the only
        remaining caller (`floor_calibration.derive_and_persist_floor`'s
        real-fit branch; Change 1 removed its cold-start branch, which used
        to be this method's other caller) always scores/fits on the
        anchor-normalized scale, so it never needs to override this. The
        parameter exists (rather than a bare hardcoded value in the SQL) so
        a test can exercise a legacy 'raw' row without reaching around this
        method's public contract.
        """
        self._conn.execute(
            "INSERT INTO reranker_floor_calibration "
            "(reranker_model_id, floor, raw_fit_floor, sample_pairs, is_cold_start, "
            "updated_at, score_scale) "
            "VALUES (?, ?, ?, ?, ?, CURRENT_TIMESTAMP, ?) "
            "ON CONFLICT(reranker_model_id) DO UPDATE SET "
            "floor = excluded.floor, raw_fit_floor = excluded.raw_fit_floor, "
            "sample_pairs = excluded.sample_pairs, is_cold_start = excluded.is_cold_start, "
            "updated_at = excluded.updated_at, score_scale = excluded.score_scale",
            (
                reranker_model_id,
                float(floor),
                float(raw_fit_floor),
                int(sample_pairs),
                int(is_cold_start),
                str(score_scale),
            ),
        )
        self._conn.commit()

    def get_persisted_cosine_floor(self, embedder_model_id: str) -> dict[str, Any] | None:
        """Return ONLY the PERSISTED `cosine_floor_calibration` row for
        `embedder_model_id`, or `None` (name-recall fix R2, spec §2, S38) —
        never the transient bootstrap `get_cosine_floor` serves on a miss.
        Mirrors `get_persisted_reranker_floor`; read-only."""
        row = self._conn.execute(
            "SELECT embedder_model_id, floor, raw_fit_floor, sample_pairs, is_cold_start, "
            "updated_at FROM cosine_floor_calibration WHERE embedder_model_id = ?",
            (embedder_model_id,),
        ).fetchone()
        if row is None:
            return None
        return {
            "embedder_model_id": row["embedder_model_id"],
            "floor": float(row["floor"]),
            "raw_fit_floor": float(row["raw_fit_floor"]),
            "sample_pairs": int(row["sample_pairs"]),
            "is_cold_start": bool(row["is_cold_start"]),
            "updated_at": row["updated_at"],
        }

    # ------------------------------------------------------------------
    # Cost series (name-recall fix S146, S164): `brain.memory.cost_series`
    # owns the maths and the buffer; these three methods are its storage.
    # ------------------------------------------------------------------

    # Test seam, `None` in production: called inside `record_cost_samples`'s
    # transaction, between reading the window and writing the carried row.
    _cost_record_hook: Callable[[], None] | None = None

    def _cost_window_sums(
        self, series: str, host: str, key: str, cut: float
    ) -> cost_series.LinearSums:
        n, sum_x, sum_y, sum_xy, sum_xx, max_x = self._conn.execute(
            "SELECT COUNT(*), COALESCE(SUM(x), 0), COALESCE(SUM(seconds), 0.0), "
            "COALESCE(SUM(x * seconds), 0.0), COALESCE(SUM(x * x), 0), COALESCE(MAX(x), 0) "
            "FROM cost_series_samples "
            "WHERE series = ? AND host = ? AND series_key = ? AND taken_at > ?",
            (series, host, key, cut),
        ).fetchone()
        return cost_series.LinearSums(
            n=int(n),
            sum_x=int(sum_x),
            sum_y=float(sum_y),
            sum_xy=float(sum_xy),
            sum_xx=int(sum_xx),
            max_x=int(max_x),
        )

    def _cost_carried_row(self, series: str, host: str, key: str) -> cost_series.RangedFit | None:
        row = self._conn.execute(
            "SELECT overhead, rate, samples, max_x FROM cost_series_carried "
            "WHERE series = ? AND host = ? AND series_key = ?",
            (series, host, key),
        ).fetchone()
        if row is None:
            return None
        overhead, rate, samples, max_x = row
        return cost_series.RangedFit(
            cost_series.LinearFit(float(overhead), float(rate), int(samples)), int(max_x)
        )

    def cost_series_state(
        self, series: str, host: str, key: str, *, now: float, window_seconds: float
    ) -> tuple[cost_series.LinearSums, cost_series.RangedFit | None]:
        """The window's sums (samples with `taken_at > now - window_seconds`)
        and the carried estimate for one series key on one machine. The
        window is one aggregate `SELECT` served by the covering index."""
        return (
            self._cost_window_sums(series, host, key, now - window_seconds),
            self._cost_carried_row(series, host, key),
        )

    def cost_series_window_counts(
        self,
        series: str,
        host: str,
        key: str,
        *,
        since: float,
        now: float,
        window_seconds: float,
    ) -> tuple[int, int]:
        """`(before, after)`: the window's samples taken at or before `since`
        and after it (S127: "has the estimate changed since the verdict")."""
        row = self._conn.execute(
            "SELECT COALESCE(SUM(taken_at <= ?), 0), COALESCE(SUM(taken_at > ?), 0) "
            "FROM cost_series_samples "
            "WHERE series = ? AND host = ? AND series_key = ? AND taken_at > ?",
            (since, since, series, host, key, now - window_seconds),
        ).fetchone()
        return int(row[0]), int(row[1])

    def cost_series_shape_groups(
        self, series: str, host: str, key: str, *, now: float, window_seconds: float
    ) -> list[tuple[int, int, float]]:
        """A shape series' window (S220) as one `(x, count, sum of seconds)` row per distinct
        packed shape, one aggregate `SELECT ... GROUP BY x` served by the covering index."""
        rows = self._conn.execute(
            "SELECT x, COUNT(*), COALESCE(SUM(seconds), 0.0) FROM cost_series_samples "
            "WHERE series = ? AND host = ? AND series_key = ? AND taken_at > ? GROUP BY x",
            (series, host, key, now - window_seconds),
        ).fetchall()
        return [(int(x), int(n), float(total)) for x, n, total in rows]

    def record_cost_samples(
        self,
        series: str,
        host: str,
        key: str,
        samples: Sequence[tuple[int, float, float]],
        *,
        now: float,
        window_seconds: float,
    ) -> None:
        """Save `samples` (`(x, seconds, taken_at)`) for one series key, prune
        the key's rows outside the window and save the estimate in effect after
        them as the carried row, all in ONE write transaction (`BEGIN
        IMMEDIATE`: a second writer waits for this one, so the carried row is
        never computed from a window another flush is changing). Called only by
        `cost_series.flush`. Raises when the connection is already inside a
        transaction (the commit would take someone else's writes with it) and on
        any database error, after rolling back."""
        if self._conn.in_transaction:
            raise RuntimeError("cost series: cannot save inside an open transaction")
        cut = now - window_seconds
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            self._conn.executemany(
                "INSERT INTO cost_series_samples (series, host, series_key, x, seconds, taken_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                [(series, host, key, x, seconds, taken_at) for x, seconds, taken_at in samples],
            )
            # Every expired row of this series goes, whatever its host or key: rows
            # of a retired model id or of another machine's id would otherwise stay
            # for good.
            self._conn.execute(
                "DELETE FROM cost_series_samples WHERE series = ? AND taken_at <= ?",
                (series, cut),
            )
            if series in cost_series.SHAPE_SERIES:
                # S220: no carried row, and no sums over the packed x (their squares would
                # overflow SQLite integers). The retired per-token series goes in the same
                # transaction, so its rows do not linger for good.
                for retired in cost_series.RETIRED_SERIES:
                    self._conn.execute("DELETE FROM cost_series_samples WHERE series = ?", (retired,))
                    self._conn.execute("DELETE FROM cost_series_carried WHERE series = ?", (retired,))
                if self._cost_record_hook is not None:
                    self._cost_record_hook()
                self._conn.commit()
                return
            sums = self._cost_window_sums(series, host, key, cut)
            carried = self._cost_carried_row(series, host, key)
            if self._cost_record_hook is not None:
                self._cost_record_hook()
            estimate = cost_series.SeriesState(sums, carried).estimate()
            if estimate is not None:
                self._conn.execute(
                    "INSERT INTO cost_series_carried "
                    "(series, host, series_key, overhead, rate, samples, max_x, fitted_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?) "
                    "ON CONFLICT (series, host, series_key) DO UPDATE SET "
                    "overhead = excluded.overhead, rate = excluded.rate, "
                    "samples = excluded.samples, max_x = excluded.max_x, "
                    "fitted_at = excluded.fitted_at",
                    (
                        series,
                        host,
                        key,
                        estimate.fit.overhead,
                        estimate.fit.rate,
                        estimate.fit.samples,
                        estimate.max_x,
                        now,
                    ),
                )
            self._conn.commit()
        except BaseException:
            self._conn.rollback()
            raise

    def save_cost_verdict(
        self,
        series: str,
        host: str,
        key: str,
        taken_at: float,
        held: int,
        *,
        now: float,
        window_seconds: float,
    ) -> None:
        """Save the S127 "too long" verdict of one series key (S179) and prune the
        series' verdict rows older than the window, any host or key (a verdict
        cannot outlive the samples it counted). One write transaction; raises on
        any database error (after rolling back) and when the connection is
        already inside a transaction. Called only by the lull job that reached
        the verdict."""
        if self._conn.in_transaction:
            raise RuntimeError("cost series: cannot save a verdict inside an open transaction")
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            self._conn.execute(
                "DELETE FROM cost_series_verdicts WHERE series = ? AND taken_at <= ?",
                (series, now - window_seconds),
            )
            self._conn.execute(
                "INSERT OR REPLACE INTO cost_series_verdicts "
                "(series, host, series_key, taken_at, held) VALUES (?, ?, ?, ?, ?)",
                (series, host, key, taken_at, held),
            )
            self._conn.commit()
        except BaseException:
            self._conn.rollback()
            raise

    def cost_verdict(self, series: str, host: str, key: str) -> tuple[float, int] | None:
        """`(taken_at, held)` of the saved verdict of one series key on one machine,
        or `None` (S179). Read-only."""
        row = self._conn.execute(
            "SELECT taken_at, held FROM cost_series_verdicts "
            "WHERE series = ? AND host = ? AND series_key = ?",
            (series, host, key),
        ).fetchone()
        return None if row is None else (float(row[0]), int(row[1]))

    def clear_cost_verdict(self, series: str, host: str, key: str, taken_at: float) -> None:
        """Delete the saved verdict of one series key if it is still the one reached
        at `taken_at` (a newer verdict written meanwhile survives). Same transaction
        rules as `save_cost_verdict`."""
        if self._conn.in_transaction:
            raise RuntimeError("cost series: cannot clear a verdict inside an open transaction")
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            self._conn.execute(
                "DELETE FROM cost_series_verdicts "
                "WHERE series = ? AND host = ? AND series_key = ? AND taken_at = ?",
                (series, host, key, taken_at),
            )
            self._conn.commit()
        except BaseException:
            self._conn.rollback()
            raise

    def get_cosine_floor(self, embedder_model_id: str) -> dict[str, Any] | None:
        """Return the operative COSINE floor for `embedder_model_id` (name-
        recall fix R2, spec §2, S18/S25/S38): the gate the no-rerank path
        applies to raw cosine similarities.

        The PERSISTED `cosine_floor_calibration` row first (written by the
        daily tick, `floor_calibration.derive_and_persist_cosine_floor`); if
        none exists yet, the process-cached BOOTSTRAP the central cadence job
        computed (`floor_calibration.run_cosine_bootstrap`: the same F-beta
        fit over the same bundled example pairs the rerank floor bootstraps
        from, scored by this embedder), never persisted. This method NEVER
        computes the bootstrap (name-recall fix S85 revised: it is computed at
        process start, `brain.memory.floor_startup`): it returns `None` while
        neither a persisted row nor the cached bootstrap exists (the startup
        computation has not finished, or it failed and awaits the next-lull
        retry by the central cadence job). The
        caller then has no cosine gate and the turn contributes no semantic
        results (keyword only), never an ungated cosine ranking.

        Read-only: does not write or bump anything.
        """
        persisted = self.get_persisted_cosine_floor(embedder_model_id)
        if persisted is not None:
            return persisted
        from brain.memory import floor_calibration

        # S85 (revised): the reply path only PEEKS the process cache; the
        # bootstrap is computed at process start, retried at the next lull.
        return floor_calibration.peek_cosine_bootstrap_floor(embedder_model_id)

    def write_cosine_floor(
        self,
        embedder_model_id: str,
        *,
        floor: float,
        raw_fit_floor: float,
        sample_pairs: int,
        is_cold_start: bool,
    ) -> None:
        """Upsert this cycle's derived cosine floor for `embedder_model_id`
        (name-recall fix R2, spec §2, S38): the ONLY write path into
        `cosine_floor_calibration`, called only by the daily tick's
        `floor_calibration.derive_and_persist_cosine_floor` on an accepted
        cycle. Same wholesale-replace upsert as `write_reranker_floor`."""
        self._conn.execute(
            "INSERT INTO cosine_floor_calibration "
            "(embedder_model_id, floor, raw_fit_floor, sample_pairs, is_cold_start, updated_at) "
            "VALUES (?, ?, ?, ?, ?, CURRENT_TIMESTAMP) "
            "ON CONFLICT(embedder_model_id) DO UPDATE SET "
            "floor = excluded.floor, raw_fit_floor = excluded.raw_fit_floor, "
            "sample_pairs = excluded.sample_pairs, is_cold_start = excluded.is_cold_start, "
            "updated_at = excluded.updated_at",
            (
                embedder_model_id,
                float(floor),
                float(raw_fit_floor),
                int(sample_pairs),
                int(is_cold_start),
            ),
        )
        self._conn.commit()

    def get_judge_selftune_state(self, judge_model_id: str) -> dict[str, Any] | None:
        """Return the PERSISTED `judge_selftune_state` marker row for
        `judge_model_id`, or `None` if this persona's judge has never been
        self-tuned yet (F2c inc2, spec §2). Persisted-only reader — mirrors
        `get_persisted_reranker_floor`'s posture exactly: no derived/
        bootstrap fallback here.

        Red-team fix F-1: this row no longer carries a `consumed_through_id`
        cursor — the consumed marker lives per-row on
        `calibration_log.selftune_consumed_at` now (see that column's
        comment). This table is purely the cadence-adjacent "last trained"
        record; `MemoryStore.count_new_haiku_decisions` needs no state from
        here to compute the gate's count.

        Read-only: does not write or bump anything.
        """
        row = self._conn.execute(
            "SELECT judge_model_id, last_trained_at, updated_at "
            "FROM judge_selftune_state WHERE judge_model_id = ?",
            (judge_model_id,),
        ).fetchone()
        if row is None:
            return None
        return {
            "judge_model_id": row["judge_model_id"],
            "last_trained_at": row["last_trained_at"],
            "updated_at": row["updated_at"],
        }

    def write_judge_selftune_state(
        self,
        judge_model_id: str,
        *,
        last_trained_at: datetime,
    ) -> None:
        """Upsert this persona's judge self-tune marker for `judge_model_id`
        (F2c inc2, spec §2) — the ONLY write path into
        `judge_selftune_state` (I1: a table in memories.db, never a side
        file). `INSERT ... ON CONFLICT DO UPDATE` keyed on `judge_model_id`
        (its PRIMARY KEY), mirroring `write_reranker_floor`'s upsert shape:
        the row is replaced wholesale on each accepted weekly firing, never
        accumulated (a current-state row, not a history of past firings).

        Red-team fix F-1: no longer takes a `consumed_through_id` — the
        per-row consumed marker (`calibration_log.selftune_consumed_at`,
        written by `mark_selftune_consumed`) is the consume-once mechanism
        now; this call is purely "stamp the last-trained timestamp."

        Called only when the weekly tick's >handful gate FIRES (spec §2/§3)
        — a tick that does not fire (not enough new Haiku-labeled decisions
        yet) must NOT call this.
        """
        self._conn.execute(
            "INSERT INTO judge_selftune_state "
            "(judge_model_id, last_trained_at, updated_at) "
            "VALUES (?, ?, CURRENT_TIMESTAMP) "
            "ON CONFLICT(judge_model_id) DO UPDATE SET "
            "last_trained_at = excluded.last_trained_at, "
            "updated_at = excluded.updated_at",
            (judge_model_id, last_trained_at.isoformat()),
        )
        self._conn.commit()

    def count_new_haiku_decisions(self, *, now: datetime | None = None) -> tuple[int, list[int]]:
        """Count UNCONSUMED non-None `haiku_label` POSITIONS across
        `calibration_log` (F2c inc2's >handful gate, spec §2/§3, pinned
        counting unit) — the weekly judge self-tune tick's ONLY signal for
        whether new Haiku tie-break decisions have accumulated.

        Red-team fixes F-1 + F-2, both folded into this one method:

        F-2 (counting unit): `haiku_label` is written (as a JSON list,
        possibly all-`None` entries) by `write_calibration_labels` for
        EVERY judge-labeled row, whether or not any individual candidate
        position actually triggered a Haiku tie-break call that turn. A
        `haiku_label IS NOT NULL` ROW count (inc2's original query) counts
        newly JUDGE-LABELED rows, not oracle Haiku decisions — a week of
        many judge-labeled rows whose lists are all-`None` would wrongly
        fire the gate on zero new signal. This method instead parses each
        candidate row's `haiku_label` JSON list and sums the non-`None`
        POSITIONS across all of them — one Haiku decision = one non-`None`
        position (spec §2's pinned unit, the SAME unit §4's 2/3-1/3 split
        rations against).

        F-1 (consume-once): the SQL scans `WHERE haiku_label IS NOT NULL
        AND selftune_consumed_at IS NULL` — unconsumed rows, per-row,
        rather than an `id > since_id` MAX(id) watermark. A watermark
        strands a low-id row whose `haiku_label` is written OUT OF ORDER in
        a later week (`sample_unlabeled_calibration_rows` samples via
        `ORDER BY RANDOM() LIMIT`, so this is reachable); a per-row
        unconsumed marker cannot strand it — the row simply stays in this
        scan until some firing tick consumes it, however out of order its
        label arrived.

        Returns `(count, row_ids)`. `row_ids` is EVERY unconsumed
        judge-labeled row this scan considered (including any whose
        `haiku_label` list is all-`None` and so contributes 0 to `count`) —
        the caller passes this full list to `mark_selftune_consumed` on a
        firing tick, so an all-`None` row is marked consumed too (it has
        already contributed everything it ever will: nothing) rather than
        being re-scanned forever. `count == 0` implies `row_ids` may still
        be non-empty (the all-`None`-rows case, AC3's bite); the caller
        must not consume anything when the gate does not fire regardless of
        `row_ids`'s contents (a non-firing tick leaves everything
        untouched, spec §2).

        F2c inc8 (spec §3 "Retention vs the weekly tick", AC14): only rows
        logged within ONE weekly cadence of `now` (`_selftune_week_cutoff`,
        rolling on `logged_at`; `now=None` = wall-clock) are scanned — "only
        entries that are within a week are calibrated against". A decision
        that rolled past a week before a slightly late run is intentionally
        dropped: it is neither counted nor returned in `row_ids`, so nothing
        trains on it (every training read is scoped to `row_ids`), and the
        next prune deletes it.

        Read-only: does not write or bump anything.
        """
        rows = self._conn.execute(
            "SELECT id, haiku_label FROM calibration_log "
            "WHERE haiku_label IS NOT NULL AND selftune_consumed_at IS NULL AND logged_at >= ?",
            (_selftune_week_cutoff(now),),
        ).fetchall()
        count = 0
        row_ids: list[int] = []
        for row in rows:
            count += _haiku_decision_count(row["haiku_label"])
            row_ids.append(int(row["id"]))
        return count, row_ids

    def mark_selftune_consumed(self, row_ids: list[int], *, consumed_at: datetime) -> None:
        """Stamp `calibration_log.selftune_consumed_at` for every id in
        `row_ids` (F2c inc2, red-team fix F-1) — the consume-once
        mechanism's ONLY writer. Called only on a firing weekly tick, with
        the exact `row_ids` `count_new_haiku_decisions` returned for that
        same tick (every unconsumed judge-labeled row it scanned), so a row
        is marked consumed precisely once it has been accounted for in a
        gate count — never before, never twice (once stamped, the row no
        longer matches `count_new_haiku_decisions`'s `selftune_consumed_at
        IS NULL` filter, so it can never contribute to a later gate count
        again).

        No-op on an empty list (nothing to stamp). Read the module-level
        note above `_run_judge_selftune_tick` in `brain.memory.
        judge_selftune` for why inc2 consumes without training yet, and
        what inc3 must change about when this is called.
        """
        if not row_ids:
            return
        now_iso = consumed_at.isoformat()
        self._conn.executemany(
            "UPDATE calibration_log SET selftune_consumed_at = ? WHERE id = ?",
            [(now_iso, row_id) for row_id in row_ids],
        )
        self._conn.commit()

    def judge_knob_refit_pairs(self, row_ids: list[int]) -> list[tuple[float, str]]:
        """`(judge_raw_score, effective_label)` pairs for F2c inc3's
        knob-refit, built from the EXACT `calibration_log` row set a firing
        weekly tick's gate considered (`count_new_haiku_decisions`'s
        `row_ids` return) — never a fresh independent scan, so the pairs
        the fit is built from and the rows a completed refit is allowed to
        mark consumed are always the identical set (spec §2's "consume =
        trained-on" contract).

        REUSES `labeled_calibration_pairs`'s exact effective-label
        precedence (the Haiku tie-break OVERRIDES the local judge at the
        ambiguous-band position it resolved; else the local judge's own
        label stands) and its `"unknown"`/`"error"` skip — the same
        pattern, not reimplemented, per that method's own docstring — but
        reads `local_judge_raw_score` (F2c inc1, the bge JUDGE's own raw
        score) instead of `reranker_scores` (jina's, F2a's floor-fit
        input): the knob-refit recalibrates the JUDGE's own
        score-to-label mapping, so it must fit on the JUDGE's score, never
        the reranker's. A `None` raw-score position (the
        `"unknown"`/`"error"` write sentinel in `write_calibration_labels`,
        or any row logged before F2c inc1 added this column) is skipped —
        no score to fit against. Not day-scoped (unlike
        `labeled_calibration_pairs`): the weekly tick accumulates across
        however many days elapsed since the last consume, not one day.

        Read-only: does not write or bump anything. Empty `row_ids` or no
        usable positions returns `[]` — `fit_platt_knob` raises on empty
        input, which `_run_judge_selftune_tick` treats as "no train" (spec
        AC3's pinned consume-only-on-a-completed-tune contract).
        """
        if not row_ids:
            return []
        placeholders = ",".join("?" for _ in row_ids)
        rows = self._conn.execute(
            "SELECT local_judge_raw_score, local_judge_label, haiku_label "
            f"FROM calibration_log WHERE id IN ({placeholders})",
            row_ids,
        ).fetchall()
        pairs: list[tuple[float, str]] = []
        for row in rows:
            if row["local_judge_raw_score"] is None or row["local_judge_label"] is None:
                continue
            raw_scores = json.loads(row["local_judge_raw_score"])
            local_labels = json.loads(row["local_judge_label"])
            haiku_labels = (
                json.loads(row["haiku_label"])
                if row["haiku_label"] is not None
                else [None] * len(local_labels)
            )
            for raw_score, local_label, haiku_label in zip(
                raw_scores, local_labels, haiku_labels, strict=False
            ):
                if raw_score is None:
                    continue
                effective = haiku_label if haiku_label is not None else local_label
                if effective in ("relevant", "irrelevant"):
                    pairs.append((float(raw_score), effective))
        return pairs

    def judge_lora_training_triples(self, row_ids: list[int]) -> list[tuple[str, str, str]]:
        """`(query, doc, label)` triples for F2c inc5b's LoRA/full-FT
        weight-retrain tiers (`judge_lora.build_lora_retrain_fn` +
        `judge_eval.split_train_test`) — the Haiku-ONLY extraction
        `judge_eval.py`'s own module docstring flags as owed before those
        tiers can be wired for real.

        NARROWER than `judge_knob_refit_pairs` above: a position qualifies
        here ONLY when `haiku_label[i]` is non-None — the SAME pinned
        counting unit spec §2 pins for the weekly gate and
        `count_new_haiku_decisions` counts ("the accumulated Haiku
        decisions", individual Haiku-labeled (query, doc) pairs) — never a
        position where only the local judge labeled. `judge_knob_refit_
        pairs` intentionally includes those local-only positions too (more
        training signal, no guard needed for a knob refit); reusing it
        unchanged here would leak non-oracle-backed positions into the
        LoRA/full-FT champion/challenger eval split, per `judge_eval.py`'s
        own "Production NOTE for inc5/6" docstring.

        `label` is `haiku_label[i]` itself, with no local-label precedence
        to apply — unlike `labeled_calibration_pairs`/`judge_knob_refit_
        pairs`'s "Haiku overrides local" logic (which only matters when a
        position might NOT have a Haiku label), every position this method
        emits already IS a Haiku position, so Haiku's label is simply the
        effective label. `doc` is `candidate_docs[i]` — the RECALL-TIME
        doc-text snapshot (`log_calibration_sample`'s `candidate_docs`
        param, F2c inc1), never a re-fetch from `memories` at train time (a
        candidate can be edited/forgotten between being logged and being
        trained on — see that method's own docstring for why a re-fetch
        would silently drift).

        A position is emitted only when ALL of: `haiku_label[i]` is not
        None; `haiku_label[i]` is `"relevant"`/`"irrelevant"` (defensive —
        in production a `haiku_label` entry is never the `"unknown"`/
        `"error"` sentinel, those only ever land in `local_judge_label`;
        see `relevance_judge.label_calibration_sample`'s per-candidate
        loop, which always pairs an `"unknown"`/`"error"` local label with
        a `None` haiku_label at that same position); and `candidate_docs[i]`
        is present and non-empty. That last check also SKIPS a LEGACY row:
        `candidate_docs` was added in F2c inc1 with no migration-time
        backfill (see the `CREATE TABLE calibration_log` comment above) and
        `log_calibration_sample`'s `candidate_docs` parameter is optional,
        so a row logged before inc1 — or by any caller that never passed
        doc text — can have a non-None `haiku_label` list but a NULL
        `candidate_docs` column entirely. No doc text means no triple,
        however good the label is.

        `row_ids` is the exact scoping contract every F2c weekly-tick
        data-assembly method on this class shares (`judge_knob_refit_pairs`
        above): the caller passes the SAME row_ids `count_new_haiku_
        decisions` returned for a firing tick, so the triples a tier trains
        on and the rows that tick is allowed to mark consumed are always
        the identical set.

        Returns `list[(query, doc, label)]`, ordered by row id then
        candidate position — deterministic and stable across repeated
        calls with the same `row_ids`, which matters because `judge_eval.
        split_train_test` partitions PURELY by position and documents that
        a caller wanting a reproducible split across re-fetches should sort
        by a stable key first; ordering by row id here does exactly that
        without asking the caller to re-sort. The tuple shape is the exact
        one `judge_lora.LabeledTriple` names (`tuple[str, str, str]`) — this
        method does not import that alias itself, since `store.py` sits
        below `judge_lora.py` in the dependency graph and this return type
        needs no torch-adjacent import to express — and slots straight into
        `judge_eval.split_train_test`'s generic `Sequence[T]` for the
        2/3-1/3 train/test split, and from there into `judge_lora.
        build_lora_retrain_fn`'s `Sequence[LabeledTriple]` training input.

        Defensively skips a malformed row — unparseable `haiku_label`/
        `candidate_docs` JSON — fail-soft, never raising into the caller
        (this method's own posture; `judge_knob_refit_pairs` above has no
        such guard and would raise `json.JSONDecodeError` into its own
        caller on malformed JSON, so this is not a mirror of it). A row
        whose `haiku_label`/`candidate_docs` lists come back mismatched in
        length is not treated as malformed: `zip(..., strict=False)` just
        truncates to the shorter list, so the aligned prefix still emits
        triples and the extra positions are silently dropped. Empty
        `row_ids` or no usable positions returns `[]`.

        Read-only: does not write or bump anything.
        """
        if not row_ids:
            return []
        placeholders = ",".join("?" for _ in row_ids)
        rows = self._conn.execute(
            "SELECT id, query, candidate_docs, haiku_label FROM calibration_log "
            f"WHERE id IN ({placeholders}) ORDER BY id",
            row_ids,
        ).fetchall()
        triples: list[tuple[str, str, str]] = []
        for row in rows:
            if row["haiku_label"] is None or row["candidate_docs"] is None:
                continue
            try:
                haiku_labels = json.loads(row["haiku_label"])
                docs = json.loads(row["candidate_docs"])
                query = row["query"]
                # `zip()` eagerly calls `iter()` on both arguments at
                # construction time, so a well-formed-but-wrong-type decode
                # (e.g. a bare JSON number/null instead of a list) raises
                # `TypeError` right here, not lazily inside the loop below —
                # this call must stay INSIDE the try block (not after it)
                # so that failure is caught by the same fail-soft skip as a
                # `json.JSONDecodeError`, never escaping to the caller.
                for haiku_label, doc in zip(haiku_labels, docs, strict=False):
                    if haiku_label not in ("relevant", "irrelevant"):
                        continue
                    if not doc:
                        continue
                    triples.append((query, doc, haiku_label))
            except (TypeError, ValueError):
                continue
        return triples

    def judge_knob_refit_rescore_items(self, row_ids: list[int]) -> list[tuple[str, str, str]]:
        """`(query, doc, effective_label)` items for F2c inc5b-2's ACCEPT-path
        knob RE-SCORE (spec §5 "On the updated model = RE-SCORE"). Same BROAD
        effective-label population `judge_knob_refit_pairs` fits the knob on
        (Haiku-over-local precedence; skip `unknown`/`error`), but carries the
        `(query, doc)` needed to forward-pass each position through the UPDATED
        (tuned) model to get a FRESH raw score — which `judge_knob_refit_pairs`
        (raw-score-only, no text) cannot supply.

        DOC-REQUIRED (Planning OPTION A, 2026-09-24): a position is emitted
        only when `candidate_docs[i]` is present and non-empty — a position
        with no doc snapshot CANNOT be forward-passed, so it cannot be
        re-scored. This is why the ACCEPT-path knob fits the doc-HAVING rows
        while the WEAK/REVERT-path knob (`judge_knob_refit_pairs`, logged
        scores) fits the FULL logged set: on the accept path there is no valid
        way to include a doc-absent position (mixing its stale logged score
        into a tuned-model fit would misplace the cutoff). `doc` is
        `candidate_docs[i]` — the recall-time snapshot, never a re-fetch.

        `effective_label` = `haiku_label[i]` where present, else
        `local_judge_label[i]` — the SAME precedence as `judge_knob_refit_pairs`
        / `labeled_calibration_pairs`, so the accept knob and the weak/revert
        knob calibrate over the same effective-label semantics (only the score
        SOURCE differs: fresh tuned vs logged). Ordered by row id then position
        (stable), fail-soft on malformed JSON (mirrors `judge_lora_training_
        triples`). Read-only. Empty `row_ids` / no usable positions → `[]`.
        """
        if not row_ids:
            return []
        placeholders = ",".join("?" for _ in row_ids)
        rows = self._conn.execute(
            "SELECT id, query, candidate_docs, local_judge_label, haiku_label "
            f"FROM calibration_log WHERE id IN ({placeholders}) ORDER BY id",
            row_ids,
        ).fetchall()
        items: list[tuple[str, str, str]] = []
        for row in rows:
            if row["candidate_docs"] is None or row["local_judge_label"] is None:
                continue
            try:
                docs = json.loads(row["candidate_docs"])
                local_labels = json.loads(row["local_judge_label"])
                haiku_labels = (
                    json.loads(row["haiku_label"])
                    if row["haiku_label"] is not None
                    else [None] * len(local_labels)
                )
                query = row["query"]
                for doc, local_label, haiku_label in zip(
                    docs, local_labels, haiku_labels, strict=False
                ):
                    effective = haiku_label if haiku_label is not None else local_label
                    if effective not in ("relevant", "irrelevant"):
                        continue
                    if not doc:
                        continue
                    items.append((query, doc, effective))
            except (TypeError, ValueError):
                continue
        return items

    def rows_with_doc_snapshot(self, row_ids: list[int]) -> list[int]:
        """The subset of `row_ids` whose `candidate_docs` column is NON-NULL —
        the DOC-HAVING rows (F2c inc5b-2, Planning consume-semantics 2B). On an
        ACCEPT tick the accept-path knob + LoRA train set both train ONLY on
        doc-having rows, so consume retires ONLY these (a legacy
        score-present/doc-absent row, `candidate_docs IS NULL`, is left
        UNCONSUMED — it is still trainable by the doc-agnostic logged-knob fit
        on a future weak/revert week; §2 forbids retiring a still-trainable row
        untrained). Weak/revert ticks consume the full `row_ids` instead (their
        logged-knob fit trains on every row). Read-only. Empty → `[]`."""
        if not row_ids:
            return []
        placeholders = ",".join("?" for _ in row_ids)
        rows = self._conn.execute(
            f"SELECT id FROM calibration_log WHERE id IN ({placeholders}) "
            "AND candidate_docs IS NOT NULL",
            row_ids,
        ).fetchall()
        return [int(row["id"]) for row in rows]

    def get_judge_knob_calibration(self, judge_model_id: str) -> dict[str, Any] | None:
        """Return the PERSISTED `judge_knob_calibration` row for
        `judge_model_id`, or `None` if this persona's judge has never had a
        knob-refit complete yet (F2c inc3, spec §5). ABSENT-SAFE reader —
        `None` is the honest "use the fixed sigmoid-0.5 default" signal
        the caller (`relevance_judge.label_calibration_sample`, F2c inc4a)
        checks for before applying `label_for_score`'s `slope`/`intercept`
        params. Read-only: does not write or bump anything.
        """
        row = self._conn.execute(
            "SELECT judge_model_id, slope, intercept, updated_at "
            "FROM judge_knob_calibration WHERE judge_model_id = ?",
            (judge_model_id,),
        ).fetchone()
        if row is None:
            return None
        return {
            "judge_model_id": row["judge_model_id"],
            "slope": row["slope"],
            "intercept": row["intercept"],
            "updated_at": row["updated_at"],
        }

    def write_judge_knob_calibration(
        self, judge_model_id: str, *, slope: float, intercept: float
    ) -> None:
        """Upsert this persona's fitted knob-refit params for
        `judge_model_id` (F2c inc3, spec §5) — the ONLY write path into
        `judge_knob_calibration` (I1: a table in memories.db, never a side
        file). `INSERT ... ON CONFLICT DO UPDATE` keyed on `judge_model_id`
        (its PRIMARY KEY), mirroring `write_judge_selftune_state`'s upsert
        shape: the row is replaced wholesale on each COMPLETED weekly
        refit, never accumulated as a history.

        Called only after `judge_selftune.fit_platt_knob` has returned
        successfully — a tick that fails before reaching this call (no
        usable pairs, or any other fault) must NOT call this, mirroring
        `write_judge_selftune_state`'s own "only on a completed firing"
        contract.
        """
        self._conn.execute(
            "INSERT INTO judge_knob_calibration "
            "(judge_model_id, slope, intercept, updated_at) "
            "VALUES (?, ?, ?, CURRENT_TIMESTAMP) "
            "ON CONFLICT(judge_model_id) DO UPDATE SET "
            "slope = excluded.slope, intercept = excluded.intercept, "
            "updated_at = excluded.updated_at",
            (judge_model_id, float(slope), float(intercept)),
        )
        self._conn.commit()

    def list_judge_knob_keys(self) -> list[str]:
        """Every `judge_knob_calibration` key (F2c inc9) — read by the weekly
        tick's orphan knob-row reap (`judge_selftune._reap_orphan_knob_rows`).
        Read-only."""
        rows = self._conn.execute("SELECT judge_model_id FROM judge_knob_calibration").fetchall()
        return [row["judge_model_id"] for row in rows]

    def delete_judge_knob_calibration(self, judge_model_id: str) -> int:
        """Delete the knob row keyed `judge_model_id` (F2c inc9: a superseded
        checkpoint's knob after the swap, or an orphan left by a staged
        checkpoint that was never swapped in). A missing row is a no-op.
        Returns the number of rows deleted."""
        cur = self._conn.execute(
            "DELETE FROM judge_knob_calibration WHERE judge_model_id = ?", (judge_model_id,)
        )
        self._conn.commit()
        return cur.rowcount

    def get(self, memory_id: str, *, bump: bool | float = True) -> Memory | None:
        """Return the Memory with the given id, or None. Bumps
        last_accessed_at + recall_count on hit so salience scoring sees
        the access (Forgetting integration — spec v0.0.14-alpha.3).

        bump: when True (default), a hit updates recall_count (+1.0) and
        last_accessed_at — the correct behaviour for a genuine full-read.
        False skips the bump entirely — internal existence-checks (e.g.
        update()/deactivate()'s pre-write lookup) pass ``bump=False`` so a
        maintenance write doesn't count as engagement. A float bumps
        recall_count by that amount instead of 1.0 (also touching
        last_accessed_at — this is a genuine-access path, unlike
        ``bump_recall``).
        """
        row = self._conn.execute("SELECT rowid, * FROM memories WHERE id = ?", (memory_id,)).fetchone()
        if row is None:
            return None
        amount = _bump_amount(bump)
        if amount is not None:
            now_iso = datetime.now(UTC).isoformat()
            self._conn.execute(
                "UPDATE memories SET recall_count = recall_count + ?, last_accessed_at = ? "
                "WHERE id = ?",
                (amount, now_iso, memory_id),
            )
            self._conn.commit()
        return _row_to_memory(row)

    def bump_recall(self, memory_id: str, amount: float) -> None:
        """Fractional ``recall_count`` bump for the snippet surface path.

        A single atomic ``UPDATE`` incrementing ``recall_count`` ONLY: it
        deliberately does NOT touch ``last_accessed_at``. Only the recall block's
        snippet rows use it (``_bump_active_entries`` and the fading tier in
        ``prompt.py``), at 0.8 for the top rank down to 0.1. A memory shown in
        full does not: it goes through ``open_memory``, which uses
        ``get(bump=True)`` and sets ``last_accessed_at`` too. A snippet is not a
        full showing, and resetting the freshness anchor at full strength for
        every snippet (including the rank-bottom ~0.1 one) would give an
        un-discounted freshness boost, defeating the rank-discount rationale
        (``salience.py``'s freshness arm anchors on ``last_accessed_at``).
        Callers already hold the ``Memory`` objects (``_build_recall_block``),
        so this does not re-``get()`` each surfaced memory.
        """
        self._conn.execute(
            "UPDATE memories SET recall_count = recall_count + ? WHERE id = ?",
            (amount, memory_id),
        )
        self._conn.commit()

    def list_by_domain(
        self, domain: str, active_only: bool = True, limit: int | None = None
    ) -> list[Memory]:
        """Return memories in the given domain, ordered by created_at desc."""
        return self._list_filter("domain", domain, active_only, limit)

    def list_by_type(
        self, memory_type: str, active_only: bool = True, limit: int | None = None
    ) -> list[Memory]:
        """Return memories of the given type, ordered by created_at desc."""
        return self._list_filter("memory_type", memory_type, active_only, limit)

    def update(self, memory_id: str, *, fold: bool = True, check_names: bool = True, **fields: Any) -> None:
        """Update the given fields on an existing memory.

        Accepts: content, memory_type, domain, emotions (dict), tags (list),
        importance, score, last_accessed_at, active.

        `emotions` is checked against her vocabulary first (spec section 6; `checked`, before the write and before the peak is
        worked out); the engine hook and the peak use the checked map. `check_names=False` keeps the names as given, for a write
        that moves feelings the row already holds (the consolidation merge).

        `fold` is not a field. When true and `emotions` is among the fields, a row that had no emotions and gets some now
        is reported to the emotion engine (`on_emotions_assigned`), once the update, and the re-embed of a changed content,
        are done; the hook never raises into this call. Whether the row counts is judged on the row as it was BEFORE this
        update (its type, tags and metadata included, whatever else is updated together with the emotions). A content-only
        update, or emotions written onto a row that already had some, report nothing.

        Raises KeyError if memory_id does not exist.
        """
        before = self.get(memory_id, bump=False)
        if before is None:
            raise KeyError(f"Unknown memory id: {memory_id!r}")
        if "content" in fields:
            fields["content"] = carry_date_prefix(before.content, fields["content"])
        if check_names and fields.get("emotions"):
            fields["emotions"] = self.checked_emotions(dict(fields["emotions"]))

        column_map: dict[str, tuple[str, Any]] = {}
        extra_clauses: list[str] = []
        extra_values: list[Any] = []
        for key, value in fields.items():
            if key == "emotions":
                column_map["emotions_json"] = ("emotions_json", json.dumps(value))
                new_max = max((float(v) for v in (value or {}).values()), default=0.0)
                extra_clauses.append(
                    "peak_emotion_intensity = MAX(peak_emotion_intensity, ?)"
                )
                extra_values.append(new_max)
            elif key == "tags":
                column_map["tags_json"] = ("tags_json", json.dumps(value))
            elif key == "metadata":
                column_map["metadata_json"] = ("metadata_json", json.dumps(value))
            elif key == "last_accessed_at":
                column_map[key] = (
                    key,
                    value.isoformat() if value else None,
                )
            elif key == "active":
                column_map[key] = (key, 1 if value else 0)
            elif key in (
                "content",
                "memory_type",
                "domain",
                "importance",
                "score",
            ):
                column_map[key] = (key, value)
            else:
                raise ValueError(f"Unknown update field: {key!r}")

        # F1 #259 increment-2 red-team fix (crash-window data integrity): NULL
        # the embedding/embedding_model_id columns IN THE SAME UPDATE/commit
        # as the content change, not in the separate re-embed commit below.
        # A crash between "content committed" and "re-embed committed" used
        # to leave the row durably {new content, OLD embedding} — a stale
        # vector with no `embedding IS NULL` signal for the idle backfill to
        # catch, so recall could keep surfacing the memory on its
        # pre-mutation content indefinitely. Folding the NULL into this same
        # UPDATE makes the durable intermediate state {new content, NULL
        # embedding}: backfill-eligible and crash-safe.
        if "content" in fields:
            column_map["embedding"] = ("embedding", None)
            column_map["embedding_model_id"] = ("embedding_model_id", None)

        # Empty `fields` kwargs — existence already verified above, nothing to write.
        if not column_map and not extra_clauses:
            return
        set_clause = ", ".join(
            [f"{col} = ?" for col, _ in column_map.values()] + extra_clauses
        )
        values = [v for _, v in column_map.values()] + extra_values
        values.append(memory_id)
        with self._rolls_back_on_error():
            self._conn.execute(f"UPDATE memories SET {set_clause} WHERE id = ?", values)
            self._conn.commit()

        # F1 #259 step 5 (increment-2 red-team fix): a content mutation
        # invalidates the row's embedding — row-id keying has no
        # `embedding IS NULL` signal for the backfill to catch new content
        # under the SAME id, so re-embed synchronously (or clear on
        # failure) right here, only when `content` was actually one of the
        # updated fields.
        if "content" in fields:
            # Evict the in-memory matrix entry at the same point the row's
            # embedding went NULL (above), so a concurrent recall in the
            # brief re-embed window below degrades to lexical rather than
            # serving the stale in-memory vector.
            try:
                from brain.memory.embedding_matrix import build_embedding_matrix

                build_embedding_matrix(self.db_path).evict(memory_id)
            except Exception:  # noqa: BLE001 — best-effort, must not block the write
                logger.warning(
                    "MemoryStore.update: matrix evict failed for id=%s", memory_id, exc_info=True
                )
            # Happy-path synchronous re-embed repopulates embedding + matrix;
            # on failure the row is already NULL (self-healing) — the
            # clear-on-failure branch in `_reembed_or_clear` is now
            # belt-and-suspenders, since the row is already NULL going in.
            self._reembed_or_clear(memory_id, fields["content"])

        if fold and "emotions" in fields:
            self._notify_assigned(before, fields["emotions"])

    def refresh_faded_emotions(
        self, memory_id: str, emotions: dict[str, float], created_at: datetime
    ) -> None:
        """Write a remembered memory's faded emotion values and a fresh ``created_at`` in ONE UPDATE (the temp gate's write-back),
        and put the date the row had before the reset at the start of its text.

        A stored emotion value means "as of the last time this memory was written or remembered", so ``created_at`` moves with
        it. ``created_at`` is written as ``created_at.isoformat()`` (the ``+00:00`` form `create` writes, because rows are
        compared as text); the caller passes a timezone-aware UTC value. ``emotions`` may be ``{}``: the row's emotions stay
        empty and ``created_at`` is still written. ``peak_emotion_intensity`` is NOT touched: it is monotone and exists to survive
        fading. No hook fires. Not gated here: the caller decides whether the engine is live.

        The date: so a displayed memory keeps the day it was made once ``created_at`` moves, the row's text gets the local
        calendar day of its ``created_at`` BEFORE this reset at its start (`DATE_PREFIX_FORMAT_PLACEHOLDER`), unless it already
        starts with a date in that form, so a second write-back adds nothing (`update` and `fade` keep that date when they rewrite
        the text: `carry_date_prefix`). A fading row's original text (``content_snapshot``,
        which `unfade` restores) is judged and dated the same way, so the day survives an unfade. The row's own text is read
        here, in the same write transaction (`BEGIN IMMEDIATE`) as the UPDATE, so a text change that landed since the caller
        loaded the row is kept and the old date is the one the row really held. When the text changed, the same UPDATE clears
        the row's embedding (a crash then leaves a backfill-eligible NULL, never a vector for the old text), and after the commit
        the matrix entry is evicted and the row is re-embedded as every content-changing path does (`_reembed_or_clear`); the
        full-text index follows by its update trigger. An unchanged text keeps its vector.

        Raises KeyError if memory_id does not exist and RuntimeError when the connection is already inside a transaction. On any
        error the transaction is rolled back and the error raised again, so the store never stays holding the write lock.
        """
        if self._conn.in_transaction:
            raise RuntimeError("refresh_faded_emotions: cannot write inside an open transaction")
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            row = self._conn.execute(
                "SELECT content, content_snapshot, created_at FROM memories WHERE id = ?", (memory_id,)
            ).fetchone()
            if row is None:
                raise KeyError(f"Unknown memory id: {memory_id!r}")
            before = _coerce_utc(row["created_at"])
            content = _with_date_prefix(row["content"], before)
            snapshot = row["content_snapshot"]
            # A fading row's snapshot (the original text `unfade` restores) is dated with the same origin day, so an unfade after
            # this write-back keeps the day the memory was made.
            new_snapshot = None if snapshot is None else _with_date_prefix(snapshot, before)
            assignments = ["emotions_json = ?", "created_at = ?"]
            values: list[Any] = [_json_column(emotions), created_at.isoformat()]
            text_changed = content != row["content"]
            if text_changed:
                assignments += ["content = ?", "embedding = NULL", "embedding_model_id = NULL"]
                values.append(content)
            if new_snapshot != snapshot:
                assignments.append("content_snapshot = ?")
                values.append(new_snapshot)
            values.append(memory_id)
            self._conn.execute(f"UPDATE memories SET {', '.join(assignments)} WHERE id = ?", values)
            self._conn.commit()
        except BaseException:
            self._conn.rollback()
            raise
        if text_changed:
            # As `update(content=...)` does: evict the warm matrix entry (a concurrent recall degrades to lexical rather than
            # serving the old text's vector), then re-embed synchronously (or clear on failure).
            try:
                from brain.memory.embedding_matrix import build_embedding_matrix

                build_embedding_matrix(self.db_path).evict(memory_id)
            except Exception:  # noqa: BLE001 (best-effort, must not block the write)
                logger.warning(
                    "MemoryStore.refresh_faded_emotions: matrix evict failed for id=%s", memory_id, exc_info=True
                )
            self._reembed_or_clear(memory_id, content)

    # --- the emotion engine's window reads (Engine 4, #579) -------------------------------------------------
    #
    # Plain SELECTs on the engine's behalf, in the one module that owns `memories.db`: no bump of `recall_count` or
    # `last_accessed_at`, no hook, no embedding column. The catch-up replays what happened since a backup state was saved.

    _ENGINE_WINDOW_COLUMNS = (
        "rowid, id, content, memory_type, domain, emotions_json, tags_json, importance, score, created_at, "
        "last_accessed_at, active, metadata_json, state, content_snapshot, recall_count, "
        "peak_emotion_intensity"
    )

    @staticmethod
    def _window_bounds(since: datetime) -> tuple[datetime, str]:
        """`since` as an aware UTC time and the TEXT bound of the SQL prefilter: a day earlier than `since`.

        The stored times are ISO text in whatever offset the writer used, so a text compare alone can miss a row whose
        instant is inside the window; the prefilter is therefore widened by a day and the caller filters on parsed times.
        """
        when = lenient_utc(since)
        if when is None:
            raise ValueError(f"since is not a usable time: {since!r}")
        return when, (when - timedelta(days=1)).isoformat()

    def list_engine_window(self, since: datetime, *, rowid_above: int | None = None) -> list[Memory]:
        """The rows created OR last accessed at or after `since` (any type, any state), oldest first. Bumps nothing.

        Each Memory carries its `rowid`. With `rowid_above`, only rows whose rowid is greater than it are returned: the filter
        wraps the time condition (`(created_at >= ? OR last_accessed_at >= ?) AND rowid > ?`), so it binds to both terms.
        A `rowid_above` that is not a whole number (a bool is not one) raises ValueError.

        A row whose columns cannot be parsed (a bad time or bad JSON) is logged with its id and skipped, so one damaged row
        does not stop every catch-up.
        """
        when, bound = self._window_bounds(since)
        sql = f"SELECT {self._ENGINE_WINDOW_COLUMNS} FROM memories WHERE (created_at >= ? OR last_accessed_at >= ?)"  # noqa: S608
        params: list[Any] = [bound, bound]
        if rowid_above is not None:
            if type(rowid_above) is not int:
                raise ValueError(f"rowid_above must be a whole number or None, found {rowid_above!r}")
            sql += " AND rowid > ?"
            params.append(rowid_above)
        rows = self._conn.execute(sql, params).fetchall()
        found: list[Memory] = []
        for row in rows:
            try:
                memory = _row_to_memory(row)
            except Exception as exc:  # noqa: BLE001 - one damaged row must not stop the window
                logger.warning("MemoryStore.list_engine_window: row %s skipped, its columns cannot be read (%s)", row["id"], exc)
                continue
            if memory.created_at >= when or (memory.last_accessed_at is not None and memory.last_accessed_at >= when):
                found.append(memory)
        found.sort(key=lambda m: (m.created_at, m.id))
        return found

    def creation_stamps_since(self, since: datetime) -> list[datetime]:
        """The creation time of every row (any type, any state) created at or after `since`, oldest first.

        A row whose time cannot be parsed is logged with its id and skipped.
        """
        when, bound = self._window_bounds(since)
        rows = self._conn.execute("SELECT id, created_at FROM memories WHERE created_at >= ?", (bound,)).fetchall()
        stamps: list[datetime] = []
        for row in rows:
            try:
                created = _coerce_utc(row["created_at"])
            except Exception as exc:  # noqa: BLE001
                logger.warning("MemoryStore.creation_stamps_since: row %s skipped, its time cannot be read (%s)", row["id"], exc)
                continue
            if created >= when:
                stamps.append(created)
        stamps.sort()
        return stamps

    def oldest_created_at(self) -> datetime | None:
        """The creation time of the oldest row of any type and state (`SELECT MIN(created_at)`), None for an empty database or an unreadable minimum."""
        row = self._conn.execute("SELECT MIN(created_at) AS oldest FROM memories").fetchone()
        if row is None or row["oldest"] is None:
            return None
        try:
            return _coerce_utc(row["oldest"])
        except Exception as exc:  # noqa: BLE001
            logger.warning("MemoryStore.oldest_created_at: the oldest created_at %r cannot be read (%s)", row["oldest"], exc)
            return None

    def x10_progress(self) -> int:
        """The progress note of the one-time x10 fix: `PRAGMA user_version` of this database (0 when the fix never ran).

        Nothing else uses `user_version` on `memories.db`. 0 = nothing done, `dev_constants.NUDGE_SCALE_FIX_PROGRESS_ROWS_DONE`
        = the rows are multiplied (set in the rows' own transaction), `NUDGE_SCALE_FIX_PROGRESS_QUEUE_STARTED` = the
        pending-queue step has started (set by `PendingQueue.scale_up_small_making_candidates` before it rewrites any file, so
        it does not mean the files are done).
        Read and written only through this method and `set_x10_progress` (P7). It is a fresh read each time, not a cached one.
        """
        return int(self._conn.execute("PRAGMA user_version").fetchone()[0])

    def set_x10_progress(self, number: int) -> None:
        """Set the x10 fix's progress note (`PRAGMA user_version`) and commit it; see `x10_progress`. A failure raises with the number as it was."""
        with self._rolls_back_on_error():
            self._conn.execute(f"PRAGMA user_version = {int(number)}")  # noqa: S608 (an int, not text)
            self._conn.commit()

    def scale_up_small_nudge_rows(self) -> int:
        """The one-time x10 fix of small feelings (the emotion engine's first start, `brain/emotion/nudge_scale_fix.py`): returns how many rows it multiplied.

        Rows of the types in `dev_constants.NUDGE_SCALE_FIX_MEMORY_TYPES` whose stored peak is below the threshold, AND whose
        feelings are all numbers below the threshold, get `emotions_json`, `score` and `peak_emotion_intensity` multiplied by the
        factor, the whole row at once (`importance` is not touched). A negative feeling or peak (in practice only a peer's model
        delta is one) is held to 0.0 first and then multiplied, so it becomes 0.0 (Planning B29 C2 item 1; the owner ruled on
        2026-10-06 that negatives are converted to 0); the score is multiplied as stored. A row with no feelings is multiplied
        in its peak and score too (Planning B27 Q15). A row whose `emotions_json` cannot be read as a mapping of numbers (NaN
        included), whose `metadata_json` cannot be read as a mapping, whose score is not a number, with a stored peak below the
        threshold while a feeling is not, or whose multiplied values would not be finite, is left as it is with a logged warning
        naming its id, and is not counted: one damaged row must not stop every start-up for good.

        No row carries a marker (the owner ruled out per-row markers, S77). The progress note is `PRAGMA user_version` (see
        `x10_progress`): inside the one write transaction (`BEGIN IMMEDIATE`, which also serialises two starters, the bridge and a
        CLI command) the number is read; if it is not 0 the rows were done by an earlier start and nothing is multiplied; if it is
        0 the rows are multiplied and the number is set to `NUDGE_SCALE_FIX_PROGRESS_ROWS_DONE` in the same transaction, so a
        crash leaves either both or neither. The transaction also holds the selection and the updates; SQLite makes it
        all-or-nothing, so no value or row-count check is repeated here (owner S84: what the database already recovers is not
        done again); any error rolls everything back and raises. A row written by something else while the app is down
        between the steps of a start-up is missed (accepted edge, owner S77). The cut is not by date: a row written at the old
        scale before the switch-over exists is multiplied too. The count and every multiplied row's id are logged once, after
        the commit.
        """
        types = dev_constants.NUDGE_SCALE_FIX_MEMORY_TYPES
        factor = dev_constants.NUDGE_SCALE_FIX_FACTOR
        threshold = dev_constants.NUDGE_SCALE_FIX_THRESHOLD
        if self._conn.in_transaction:
            raise RuntimeError("the x10 fix cannot run inside an open transaction (its commit would take the caller's writes)")
        with self._rolls_back_on_error():
            self._conn.execute("BEGIN IMMEDIATE")
            if self.x10_progress() != 0:
                self._conn.rollback()  # an earlier start did the rows: nothing to do, nothing written
                return 0
            marks = ",".join("?" * len(types))
            rows = self._conn.execute(
                "SELECT id, emotions_json, score, peak_emotion_intensity, metadata_json FROM memories "  # noqa: S608
                f"WHERE memory_type IN ({marks}) AND peak_emotion_intensity < ?",
                (*types, threshold),
            ).fetchall()
            scaled: list[tuple[str, str, float, float]] = []
            for row in rows:
                new_values = _scaled_small_feelings(row, factor, threshold)
                if new_values is not None:
                    scaled.append((row["id"], *new_values))
            for memory_id, emotions_json, score, peak in scaled:
                self._conn.execute(
                    "UPDATE memories SET emotions_json = ?, score = ?, peak_emotion_intensity = ? WHERE id = ?",
                    (emotions_json, score, peak, memory_id),
                )
            self._conn.execute(f"PRAGMA user_version = {int(dev_constants.NUDGE_SCALE_FIX_PROGRESS_ROWS_DONE)}")  # noqa: S608 (an int)
            self._conn.commit()
        # The ids go in the log in full, in this one record, so the rows can be found by hand if the fix ever has to be undone
        # (a multiplied row cannot be told from one that was always on this scale).
        logger.info(
            "MemoryStore.scale_up_small_nudge_rows: multiplied the feelings of %d rows by %s (ids: %s)",
            len(scaled),
            factor,
            ", ".join(memory_id for memory_id, *_ in scaled),
        )
        return len(scaled)

    def deactivate(self, memory_id: str) -> None:
        """Mark a memory inactive (F22 semantics). Raises KeyError if unknown."""
        if self.get(memory_id, bump=False) is None:
            raise KeyError(f"Unknown memory id: {memory_id!r}")
        with self._rolls_back_on_error():
            self._conn.execute("UPDATE memories SET active = 0 WHERE id = ?", (memory_id,))
            self._conn.commit()

    def fade(self, memory_id: str, *, summary: str) -> None:
        """Fade a memory: snapshot content into content_snapshot, replace
        content with summary (keeping the made-on date: `carry_date_prefix`),
        set state='fading'. Raises KeyError if unknown.
        """
        row = self._conn.execute("SELECT state, content FROM memories WHERE id = ?", (memory_id,)).fetchone()
        if row is None:
            raise KeyError(f"Unknown memory id: {memory_id!r}")
        if row["state"] == "fading":
            logger.warning(
                "fade called on memory id=%s already in fading state — noop to preserve content_snapshot",
                memory_id,
            )
            return
        summary = carry_date_prefix(row["content"], summary)
        # F1 #259 increment-2 red-team fix: embedding/embedding_model_id are
        # NULLed IN THE SAME UPDATE/commit as the content change, so the
        # durable intermediate state after a crash right here is {summary
        # content, NULL embedding} — backfill-eligible, never a stale vector
        # against the pre-fade content. See `update()`'s matching comment.
        self._conn.execute(
            "UPDATE memories SET content_snapshot = content, content = ?, "
            "state = 'fading', embedding = NULL, embedding_model_id = NULL "
            "WHERE id = ?",
            (summary, memory_id),
        )
        self._conn.commit()
        # Evict the in-memory matrix entry at the same point, so a
        # concurrent recall in the brief re-embed window below degrades to
        # lexical rather than serving the stale in-memory vector.
        try:
            from brain.memory.embedding_matrix import build_embedding_matrix

            build_embedding_matrix(self.db_path).evict(memory_id)
        except Exception:  # noqa: BLE001 — best-effort, must not block fade()
            logger.warning(
                "MemoryStore.fade: matrix evict failed for id=%s", memory_id, exc_info=True
            )
        # F1 #259 step 5: content changed (full body -> summary) — re-embed
        # synchronously so the row's vector reflects the faded summary, not
        # the pre-fade content (or clear on failure; see
        # `_reembed_or_clear`'s docstring). On failure the row is already
        # NULL (self-healing) — that clear-on-failure branch is now
        # belt-and-suspenders.
        self._reembed_or_clear(memory_id, summary)

    def unfade(self, memory_id: str) -> None:
        """Unfade a memory: restore content from content_snapshot, clear
        snapshot, set state='active'. NULL snapshot logs a warning and
        returns without mutating (defensive). Raises KeyError if unknown.
        """
        if not self._has_row(memory_id):
            raise KeyError(f"Unknown memory id: {memory_id!r}")
        row = self._conn.execute(
            "SELECT content_snapshot FROM memories WHERE id = ?", (memory_id,)
        ).fetchone()
        if row["content_snapshot"] is None:
            logger.warning(
                "unfade called on memory id=%s with NULL content_snapshot — noop",
                memory_id,
            )
            return
        restored_content = row["content_snapshot"]
        # F1 #259 increment-2 red-team fix: embedding/embedding_model_id are
        # NULLed IN THE SAME UPDATE/commit as the content change, so the
        # durable intermediate state after a crash right here is {restored
        # content, NULL embedding} — backfill-eligible, never a stale vector
        # against the pre-unfade (summary) content. See `update()`'s
        # matching comment.
        self._conn.execute(
            "UPDATE memories SET content = content_snapshot, content_snapshot = NULL, "
            "state = 'active', embedding = NULL, embedding_model_id = NULL "
            "WHERE id = ?",
            (memory_id,),
        )
        self._conn.commit()
        # Evict the in-memory matrix entry at the same point, so a
        # concurrent recall in the brief re-embed window below degrades to
        # lexical rather than serving the stale in-memory vector.
        try:
            from brain.memory.embedding_matrix import build_embedding_matrix

            build_embedding_matrix(self.db_path).evict(memory_id)
        except Exception:  # noqa: BLE001 — best-effort, must not block unfade()
            logger.warning(
                "MemoryStore.unfade: matrix evict failed for id=%s", memory_id, exc_info=True
            )
        # F1 #259 step 5: content changed back (summary -> restored full
        # body) — re-embed synchronously so the row's vector reflects the
        # restored content (or clear on failure; see `_reembed_or_clear`'s
        # docstring). On failure the row is already NULL (self-healing) —
        # that clear-on-failure branch is now belt-and-suspenders.
        self._reembed_or_clear(memory_id, restored_content)

    def set_active_clear_snapshot(self, memory_id: str) -> None:
        """Set `state='active'` and clear `content_snapshot` on one row, then commit.

        For recovery, which writes the source persona's content back with `update()`
        and then needs the row out of the faded state. `unfade()` cannot do that: it
        restores content FROM the snapshot. Does not touch content, the embedding
        or any other row, and does not check that the id exists.
        """
        self._conn.execute(
            "UPDATE memories SET state='active', content_snapshot=NULL WHERE id=?",
            (memory_id,),
        )
        self._conn.commit()

    def hard_delete(self, memory_id: str) -> None:
        """Drop the row. Caller MUST write the graveyard entry first.
        Raises KeyError if unknown.
        """
        if not self._has_row(memory_id):
            raise KeyError(f"Unknown memory id: {memory_id!r}")
        self._conn.execute("DELETE FROM memories WHERE id = ?", (memory_id,))
        self._conn.commit()
        # F1 #259 step 5: the row (and its embedding) is gone — evict the
        # warm-matrix entry too, best-effort, so a deleted memory's vector
        # cannot linger in the matrix (the resurrection hazard `EmbeddingMatrix`
        # itself guards against on the BUILD side; this is the delete-side
        # half of "never orphan a vector on hard_delete", I2/spec §2).
        try:
            from brain.memory.embedding_matrix import build_embedding_matrix

            build_embedding_matrix(self.db_path).evict(memory_id)
        except Exception:  # noqa: BLE001 — best-effort, hard_delete must not fail over this
            logger.warning(
                "MemoryStore.hard_delete: matrix evict failed for id=%s", memory_id, exc_info=True
            )

    def count(self, active_only: bool = True) -> int:
        """Return the total count of memories."""
        sql = "SELECT COUNT(*) FROM memories"
        if active_only:
            sql += " WHERE active = 1"
        return int(self._conn.execute(sql).fetchone()[0])

    def term_stats(self, terms: list[str], *, exclude_types: Collection[str] = ()) -> dict[str, tuple[int, float]]:
        """Return per-term document frequency + corpus IDF (Tier-1 recall salience).

        Looks up ``doc`` (document frequency) for each (lowercased) term from
        ``memories_vocab`` — the ``fts5vocab('memories_fts', 'row')`` shadow
        table — and computes ``idf = log(N / (1 + df))`` where ``N`` is the
        **all-indexed-docs** count (``SELECT count(*) FROM memories``). This
        deliberately does NOT reuse :meth:`count`, whose ``active_only=True``
        default would risk ``N < df`` and a negative IDF.

        Returns ``{lowered_term: (df, idf)}`` for every requested term — a
        term absent from the vocabulary gets ``df=0`` (present in the store's
        vocabulary is exactly what "absent" means here; the caller treats
        ``df=0`` as both lowest-recall-value and, in ``_build_recall_block``,
        "not recognised"). An empty store gives ``(0, 0.0)`` for every term.
        ``exclude_types``: a term that only rows of these types hold gets ``df=0``.
        Fail-soft: returns ``{}`` on any sqlite error — callers fall back to
        non-IDF, non-``in_store`` salience and must not call a term absent
        (#428). Read-only: no write, no recall_count bump.
        """
        if not terms:
            return {}
        lowered = [t.lower() for t in terms]
        try:
            n = int(self._conn.execute("SELECT count(*) FROM memories").fetchone()[0])
            if n == 0:
                return dict.fromkeys(lowered, (0, 0.0))
            placeholders = ",".join("?" * len(lowered))
            rows = self._conn.execute(
                f"SELECT term, doc FROM memories_vocab WHERE term IN ({placeholders})",
                lowered,
            ).fetchall()
            df_by_term = {row["term"]: int(row["doc"]) for row in rows}
            if exclude_types:
                # Only whether another type holds the word: the df of such a word still counts the excluded rows, since
                # an exact recount costs tens of milliseconds on the reply path.
                held = (
                    "SELECT 1 FROM memories_fts JOIN memories m ON m.rowid = memories_fts.rowid "
                    f"WHERE memories_fts MATCH ? AND m.memory_type NOT IN ({','.join('?' * len(exclude_types))}) LIMIT 1"
                )
                for term in list(df_by_term):
                    if self._conn.execute(held, (_to_fts_match([term]), *exclude_types)).fetchone() is None:
                        del df_by_term[term]
        except DATABASE_FAULTS:
            warn_throttled(logger, "term_stats", "recall: could not look up the words of a message", exc_message=False)
            return {}
        stats: dict[str, tuple[int, float]] = {}
        for term in lowered:
            df = df_by_term.get(term, 0)
            stats[term] = (df, math.log(n / (1 + df)))
        return stats

    def search_text(
        self,
        query: str,
        active_only: bool = True,
        limit: int | None = None,
        include_fading: bool = True,
        *,
        bump: bool | float = True,
        memory_types: Collection[str] | None = None,
        only_ids: Collection[str] | None = None,
        exclude_types: Collection[str] = (),
    ) -> list[Memory]:
        """Case-insensitive substring search on content.

        `%` and `_` in `query` are escaped so a caller passing `"%"` does
        not match every row. Empty queries are rejected; use list_active()
        when the caller intentionally wants a bounded/all-memory scan.

        include_fading: when True (default), faded memories appear in
        results with their summary as content and state='fading'.
        When False, only active memories are returned. Set False on
        callers that need pre-Forgetting search semantics.

        bump: when True (default), matched rows have recall_count (+1.0) and
        last_accessed_at updated — the correct behaviour for a genuine
        recall. False skips the bump — the consolidation gate's internal
        dedup/context scans pass ``bump=False`` so an evaluation read does
        not inflate committed-row salience (which would perturb the
        forgetting pass). A float bumps recall_count by that amount instead
        of 1.0.

        memory_types: when given, only rows of these memory types match; the filter is part of the SQL, so it applies
        before ``limit``. None (default) is every type; an empty collection matches nothing.

        only_ids: when given, only rows with these ids match, applied before ``limit`` the same way (#343). None (default) is
        every row; an empty collection matches nothing.

        exclude_types: rows of these memory types do not match, applied before ``limit`` too. Empty (default): none.
        """
        if query == "":
            raise ValueError("empty query passed to search_text; use list_active() instead")
        if memory_types is not None and not memory_types:
            return []
        escaped = query.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
        sql = "SELECT * FROM memories WHERE content LIKE ? ESCAPE '\\' COLLATE NOCASE"
        params: list[Any] = [f"%{escaped}%"]
        if active_only:
            sql += " AND active = 1"
        if not include_fading:
            sql += " AND state != 'fading'"
        if memory_types is not None:
            types = sorted(memory_types)
            sql += f" AND memory_type IN ({','.join('?' * len(types))})"
            params.extend(types)
        if only_ids is not None:
            sql += f" AND id IN {_IDS_FROM_JSON}"
            params.append(json.dumps(list(only_ids)))
        if exclude_types:
            sql += f" AND memory_type NOT IN ({','.join('?' * len(exclude_types))})"
            params.extend(exclude_types)
        sql += " ORDER BY created_at DESC"
        if limit is not None:
            sql += " LIMIT ?"
            params.append(limit)
        rows = self._conn.execute(sql, params).fetchall()
        amount = _bump_amount(bump)
        if rows and amount is not None:
            now_iso = datetime.now(UTC).isoformat()
            ids = [row["id"] for row in rows]
            placeholders = ",".join("?" * len(ids))
            self._conn.execute(
                f"UPDATE memories SET recall_count = recall_count + ?, last_accessed_at = ? "
                f"WHERE id IN ({placeholders})",
                (amount, now_iso, *ids),
            )
            self._conn.commit()
        return [_row_to_memory(row) for row in rows]

    def search_fts_scored(
        self,
        query: str | Sequence[str],
        *,
        active_only: bool = True,
        include_fading: bool = True,
        limit: int | None = None,
        bump: bool | float = False,
        family_types: Collection[str] = (),
        keep: Callable[[str], bool] | None = None,
        keep_budget: KeepBudget | None = None,
        only_ids: Collection[str] | None = None,
        exclude_types: Collection[str] = (),
    ) -> list[tuple[Memory, float]]:
        """FTS5/BM25 text-match search, best-match first.

        Runs the sanitized query (``_to_fts_match``) as an FTS5 ``MATCH``,
        joins back to ``memories``, and returns each Memory **with its raw
        bm25 score** ordered by ``bm25(memories_fts)`` ascending (lower is a
        better match). The ranker (:mod:`brain.memory.relevance`) inverts and
        normalizes the score; it is surfaced here because the ranker needs it.

        Applies the same ``active``/``state`` filters ``search_text`` does, so
        an ``active_only`` caller gets no fading rows. ``bump`` defaults
        **False** (surfacing must not inflate ``recall_count``); when True the
        matched rows' ``recall_count`` (+1.0) / ``last_accessed_at`` are
        bumped; a float bumps ``recall_count`` by that amount instead.

        ``query`` may be a raw string (tokens under 3 characters dropped) or the
        recall selector's token list (every token admitted, see
        ``_to_fts_match``). An empty/all-tokens-dropped query returns ``[]``
        (no MATCH is issued).

        ``family_types`` (name-recall fix R4, spec §4, S16): memory types
        ordered AFTER every other match before ``limit`` applies (each group by
        bm25), so a flood of monologue-family matches can never fill the
        candidate pool and keep a genuine match out of it. Empty (default): pure
        bm25 order, unchanged.

        ``keep`` (name-recall fix, names increment, S121/S129): a row filter on
        the raw ``content``, applied BEFORE ``limit`` so rejected rows never take a
        place in the result. The first query is today's, with ``LIMIT``; only when
        it dropped a row and came back full does the walk continue past it, in the
        same order and skipping every id the first one returned, until ``limit``
        rows passed. Only the returned rows are bumped. None (default): today's
        single query, unchanged.

        ``keep_budget`` (name-recall fix S145, S155, S160, S170): a time budget for
        that continuation only (the first page and today's no-budget path are
        unchanged); see ``_fts_rows_kept``.

        ``only_ids`` (#343): only rows with these ids match. It is part of the SQL, so it applies before ``limit``: a
        listed row is found however many better matches are not listed. None (default): every row; an empty
        collection matches nothing.

        ``exclude_types``: as in ``search_text``.
        """
        match = _to_fts_match(query)
        if not match:
            return []
        sql = (
            "SELECT m.*, bm25(memories_fts) AS _bm25 "
            "FROM memories_fts f JOIN memories m ON m.rowid = f.rowid "
            "WHERE memories_fts MATCH ?"
        )
        params: list[Any] = [match]
        if active_only:
            sql += " AND m.active = 1"
        if not include_fading:
            sql += " AND m.state != 'fading'"
        if only_ids is not None:
            sql += f" AND m.id IN {_IDS_FROM_JSON}"
            params.append(json.dumps(list(only_ids)))
        if exclude_types:
            sql += f" AND m.memory_type NOT IN ({','.join('?' * len(exclude_types))})"
            params.extend(exclude_types)
        if family_types:
            family = sorted(family_types)
            sql += f" ORDER BY (m.memory_type IN ({','.join('?' * len(family))})) ASC, _bm25 ASC"
            params.extend(family)
        else:
            sql += " ORDER BY _bm25 ASC"
        if keep is None:
            if limit is not None:
                sql += " LIMIT ?"
                params.append(limit)
            rows = self._conn.execute(sql, params).fetchall()
        else:
            rows = self._fts_rows_kept(sql, params, limit, keep, keep_budget)
        amount = _bump_amount(bump)
        if rows and amount is not None:
            now_iso = datetime.now(UTC).isoformat()
            ids = [row["id"] for row in rows]
            placeholders = ",".join("?" * len(ids))
            self._conn.execute(
                f"UPDATE memories SET recall_count = recall_count + ?, "
                f"last_accessed_at = ? WHERE id IN ({placeholders})",
                (amount, now_iso, *ids),
            )
            self._conn.commit()
        return [(_row_to_memory(row), float(row["_bm25"])) for row in rows]

    def _fts_rows_kept(
        self,
        sql: str,
        params: list[Any],
        limit: int | None,
        keep: Callable[[str], bool],
        keep_budget: KeepBudget | None = None,
    ) -> list[sqlite3.Row]:
        """``search_fts_scored``'s rows that pass ``keep``, in the query's order,
        at most ``limit`` (see its docstring). ``sql`` must begin ``SELECT m.*, ``
        and end with its ORDER BY.

        With a ``keep_budget`` the continuation (read only when the first page
        came back full and dropped a row) runs under it (S145, S170). The first
        page is timed with the budget's clock: the seconds ``execute`` took (the
        scan, scoring and sort SQLite does before it returns a row) and the
        seconds per row of fetching and judging it. ``begin()`` gives the seconds
        left; unless one row is affordable after that first-page cost, no
        continuation statement runs and the first page's kept rows are the result.
        Otherwise a narrow ordering statement (the same order, selecting only the
        id and the score, so the sort carries no row) runs once and its cursor is
        read in pages. Before each page its size is the rows that fit the time
        remaining at the measured per-row cost; a page that judged rows replaces
        that cost with its own (the worst seen on the continuation's own pages is
        kept, so a slower page makes the next smaller). A row is read in full by
        id, one at a time, in rank order, so the clock (``allows``) can stop the
        walk after any row: it is the hard stop inside a page, because a page is
        sized from an estimate. ``finish`` is told the characters judged. The
        walk's rows follow the ordering statement's order, which has matched the
        wide statement's (the unbudgeted walk's) in every case checked; rows are
        skipped by id, so the walk loses and repeats none even if it did not;
        any ``sqlite3.OperationalError`` propagates."""
        if limit is None:
            return [row for row in self._conn.execute(sql, params).fetchall() if keep(row["content"])]
        if keep_budget is None:
            first = self._conn.execute(sql + " LIMIT ?", [*params, limit]).fetchall()
        else:
            began = keep_budget.now()
            cursor = self._conn.execute(sql + " LIMIT ?", [*params, limit])
            executed = keep_budget.now()
            first = cursor.fetchall()
        kept = [row for row in first if keep(row["content"])]
        if len(kept) == len(first) or len(first) < limit:
            return kept
        seen = {row["id"] for row in first}
        if keep_budget is None:
            cursor = self._conn.execute(sql, params)
            try:
                for row in cursor:
                    if row["id"] in seen:
                        continue
                    seen.add(row["id"])
                    if keep(row["content"]):
                        kept.append(row)
                        if len(kept) >= limit:
                            break
            finally:
                cursor.close()
            return kept
        overhead = executed - began
        per_row = (keep_budget.now() - executed) / len(first)
        left = keep_budget.begin()
        if left is None:
            return kept
        judged = 0
        chars = 0
        try:
            started = keep_budget.now()
            if left - overhead < per_row:
                return kept
            ordering = self._conn.execute(_ordering_sql(sql), params)
            try:
                own_worst = 0.0
                done = False
                while not done:
                    page = _page_rows(left - (keep_budget.now() - started), per_row)
                    if page < 1:
                        break
                    rows = list(itertools.islice(ordering, page))
                    page_began = keep_budget.now()
                    page_judged = 0
                    for ordered in rows:
                        if ordered["id"] in seen:
                            continue
                        seen.add(ordered["id"])
                        row = self._conn.execute(
                            _WIDE_SELECT + "? AS _bm25 FROM memories m WHERE m.id = ?",
                            (ordered["_bm25"], ordered["id"]),
                        ).fetchone()
                        if row is None:
                            continue
                        text = row["content"] or ""
                        if not keep_budget.allows(judged, chars + len(text)):
                            done = True
                            break
                        judged += 1
                        page_judged += 1
                        chars += len(text)
                        if keep(row["content"]):
                            kept.append(row)
                            if len(kept) >= limit:
                                done = True
                                break
                    if page_judged:
                        own_worst = max(own_worst, (keep_budget.now() - page_began) / page_judged)
                        per_row = own_worst
                    if len(rows) < page:
                        done = True
            finally:
                ordering.close()
        finally:
            keep_budget.finish(chars if judged else 0)
        return kept

    def active_state_memory_types(self, min_chars: int) -> tuple[dict[str, str], set[str]]:
        """`{id: memory_type}` for every memory that is `active = 1` AND in
        `state = 'active'`, and which of those ids have content under
        `min_chars`: the semantic candidate pool's membership in one
        narrow SELECT (name-recall fix R6, plan P-27), no JSON
        decoding, no bump. The full rows are fetched afterwards for the few
        candidates that survive the cosine cut (`get_active_by_ids`)."""
        rows = self._conn.execute(
            "SELECT id, memory_type, length(content) < ? FROM memories WHERE active = 1 AND state = 'active'",
            (min_chars,),
        ).fetchall()
        return {row[0]: row[1] for row in rows}, {row[0] for row in rows if row[2]}

    def active_emotion_names(self) -> dict[str, list[str]]:
        """`{id: [stored emotion name, ...]}` for every `active = 1` memory (fading ones included) that has stored emotions.

        The search tool's emotion filter reads it (#343). Two columns, no values, no bump. Names come back as they are stored,
        like `stored_emotion_names`; a row whose `emotions_json` is not a JSON object is skipped, not an error.
        """
        found: dict[str, list[str]] = {}
        for memory_id, stored in self._conn.execute(
            "SELECT id, emotions_json FROM memories WHERE active = 1 AND emotions_json != '{}'"
        ):
            try:
                emotions = json.loads(stored)
            except (TypeError, ValueError, RecursionError):  # RecursionError: nested past the parser's limit
                continue
            if isinstance(emotions, dict) and emotions:
                found[memory_id] = list(emotions)
        return found

    def get_active_by_ids(self, ids: Sequence[str]) -> dict[str, Memory]:
        """`{id: Memory}` for those of `ids` that are still `active = 1` and in
        `state = 'active'` (a row that faded or was deactivated since the
        pool was read is simply absent). A plain SELECT: never bumps
        `recall_count` or `last_accessed_at` (name-recall fix R6, plan P-27)."""
        wanted = list(dict.fromkeys(ids))
        if not wanted:
            return {}
        placeholders = ",".join("?" * len(wanted))
        rows = self._conn.execute(
            f"SELECT * FROM memories WHERE id IN ({placeholders})"
            " AND active = 1 AND state = 'active'",
            wanted,
        ).fetchall()
        return {row["id"]: _row_to_memory(row) for row in rows}

    def list_active(self, limit: int | None = None, *, exclude_types: Collection[str] = ()) -> list[Memory]:
        """Return active memories ordered by created_at desc. ``exclude_types``: as in ``search_text``."""
        sql = "SELECT * FROM memories WHERE active = 1"
        params: list[Any] = []
        if exclude_types:
            sql += f" AND memory_type NOT IN ({','.join('?' * len(exclude_types))})"
            params.extend(exclude_types)
        sql += " ORDER BY created_at DESC"
        if limit is not None:
            sql += " LIMIT ?"
            params.append(limit)
        rows = self._conn.execute(sql, params).fetchall()
        return [_row_to_memory(row) for row in rows]

    def list_active_with_strong_feelings(self, min_value: float, min_count: int = 2) -> list[Memory]:
        """Active memories holding at least `min_count` numeric stored feelings at or above `min_value`, oldest first (`created_at`, then
        `id`, so tied times come back in one order on every platform).

        The vocabulary crystallizer's read (#784 A4 item 4): the filter runs in SQL through `json_each`, so the rows that cannot form a
        blend are never loaded. Only top-level numbers count; a row whose `emotions_json` is not a JSON object is skipped, not an error.
        Needs SQLite 3.38 or later (`json_each` in the core); an older SQLite raises `sqlite3.OperationalError`, which the caller handles.
        """
        # The nested CASE keeps a damaged row away from json_type and json_each (both raise on malformed JSON): SQLite evaluates a
        # CASE lazily, but promises no order for the terms of a WHERE.
        sql = (
            "SELECT * FROM memories m WHERE m.active = 1 "
            "AND (SELECT COUNT(*) FROM json_each(CASE WHEN json_valid(m.emotions_json) THEN "
            "CASE WHEN json_type(m.emotions_json) = 'object' THEN m.emotions_json ELSE '{}' END ELSE '{}' END) e "
            "WHERE e.type IN ('integer', 'real') AND e.value >= ?) >= ? "
            "ORDER BY m.created_at, m.id"
        )
        rows = self._conn.execute(sql, (min_value, min_count)).fetchall()
        return [_row_to_memory(row) for row in rows]

    @staticmethod
    def has_stored_emotions(memory: Memory) -> bool:
        """True when the memory carries any stored emotion (the emotion tagger's emptiness check on a loaded row).

        A check of whether the row was ever given feelings, not a read of their values: the values go through `memory_feelings`.
        """
        return bool(memory._stored_emotions)

    @staticmethod
    def stored_emotion_names(memory: Memory) -> list[str]:
        """The names the memory has stored emotions under, text names only (a name that is not text cannot be named canonically).

        The temp-gate write-back's guard input: it compares these names, in canonical form, with the names the one read returns.
        Names only, never values: the values go through `memory_feelings`.
        """
        return [name for name in memory._stored_emotions if isinstance(name, str)]

    def list_unembedded_since(
        self,
        cursor: int | None,
        *,
        limit: int,
        current_model_id: str,
        min_chars: int,
    ) -> list[BacklogRow]:
        """Return up to `limit` ACTIVE memories that are backlog for the
        embedding backfill, strictly after `cursor`, ordered ASCENDING by the
        row's SQLite ``rowid`` (insertion order): the embedding backfill's
        own backlog query (F1 #259 increment 3; model-mismatch clause +
        SQL-level short-row exclusion folded in on Fixing's inc3 spec-gap,
        Planning-ruled 2026-09-16). Each result carries its rowid
        (`BacklogRow`), which the caller persists as its cursor.

        The cursor walks insertion order, not ``created_at`` (sfa S31(b)): a
        row's ``created_at`` can move (the temp gate's write-back resets it
        when a memory is remembered), and a cursor keyed on it would skip or
        revisit such a row. ``cursor`` None starts at the top; an int returns
        rows with ``rowid > cursor``. Memory ids are random (uuid4), so the
        rowid is the insertion order; nothing in `brain/` runs VACUUM, which
        is the only thing that renumbers it. A rowid is reused when the
        highest-rowid row is deleted (the table has no AUTOINCREMENT); the
        caller's cursor reset, when a tick exhausts the backlog, bounds that
        harm.

        Backlog membership is `embedding IS NULL OR embedding_model_id !=
        current_model_id` — determined directly off the row's OWN columns,
        not a content-hash side-table lookup: unlike the old `embeddings.db`
        cache, a row's presence here is purely a function of its current
        `embedding`/`embedding_model_id` values, so a row that gets (re-)
        embedded under the current model (by this backfill, by embed-on-
        write at promotion, or by a synchronous re-embed in
        `fade`/`update`/`unfade`) simply stops appearing in this query's
        results — no separate bookkeeping needed.

        The `embedding_model_id != current_model_id` half restores the
        model-scoped self-healing the old content-hash cache had: after a
        `MODEL_EMBEDDING` swap, old-model rows stay non-NULL (so an
        IS-NULL-only backlog would never re-embed them) but the warm matrix
        filters them out by model_id, so without this clause they'd fall to
        lexical recall forever with no re-embed path. It's a no-op in
        steady state (every row already matches `current_model_id`) and
        only fires on a swap.

        `min_chars` excludes rows too short to ever be embed-worthy
        (`MIN_CHARS_TO_EMBED` — the caller's constant, passed through rather
        than duplicated here) directly in SQL rather than filtering them out
        Python-side after the fact: this is what keeps the cursor-reset
        no-op cheap in steady state (see `run_embedding_backfill_tick`) —
        once every EMBEDDABLE row is embedded, this query returns empty
        without ever re-scanning the permanently-short rows on every tick.
        `length()` on a SQLite TEXT column counts characters, matching
        Python's `len()`; `content` is `NOT NULL` per schema so no NULL
        handling is needed here.

        The caller (embedding backfill) decides whether to persist a forward
        cursor after a tick, and, as of F1 #259 increment 7, that decision
        is `hit_batch_limit`-aware, not simply "got back fewer than `limit`
        rows": a tick that stops early because it hit its own `batch_size`
        cap (rows still remain in the fetched window) DOES persist a forward
        cursor even though it saw fewer than `limit` candidates, so a
        long-lived persona's no-sleep drain keeps making forward progress
        instead of re-scanning full history every tick. A cursor is only
        reset to `None` when a tick both (a) did NOT stop early on its batch
        cap and (b) fetched fewer than `limit` rows — i.e. it genuinely
        EXHAUSTED the whole currently-backlogged set in one scan. See
        `run_embedding_backfill_tick`'s closing comment in
        `brain/memory/embedding_backfill.py` for the exact condition.
        Backlog membership is not append-only per id regardless — a row can
        re-enter it a SECOND time (a later content edit, or a temp-gate
        write-back, whose synchronous re-embed attempt fails; see
        `_reembed_or_clear`, or a model swap) at a rowid the cursor may have
        already passed. Such a row is offered again only after a tick resets
        the cursor: a persisted forward position is only ever a scan-cost
        optimization, never a correctness mechanism (a missing/stale cursor
        just means more re-scanning, never a skipped row).
        """
        sql = (
            "SELECT rowid AS _rowid, * FROM memories WHERE active = 1 "
            "AND (embedding IS NULL OR embedding_model_id != ?) "
            "AND length(content) >= ?"
        )
        params: list[Any] = [current_model_id, min_chars]
        if cursor is not None:
            sql += " AND rowid > ?"
            params.append(cursor)
        sql += " ORDER BY rowid ASC LIMIT ?"
        params.append(limit)
        rows = self._conn.execute(sql, params).fetchall()
        return [BacklogRow(int(row["_rowid"]), _row_to_memory(row)) for row in rows]

    def count_unembedded(self, *, current_model_id: str, min_chars: int) -> int:
        """Return a plain, cursor-free COUNT of `list_unembedded_since`'s own
        backlog predicate (F1 #259 increment 6): active, long-enough rows
        with `embedding IS NULL OR embedding_model_id != current_model_id`.

        Unlike `list_unembedded_since`, this ignores any persisted backfill
        cursor entirely — it is a full-table count from the top, used by the
        one-go backfill CLI (`nell embed backfill`) to size its progress
        ticker's denominator before the drain starts, and by
        `run_embedding_backfill_to_completion` to report the TRUE remaining
        backlog after the drain stops (a scattered permanently-failing row
        can sit BEHIND a persisted forward cursor and so never reappear in a
        cursor-bounded `list_unembedded_since` call again within the same
        run, even though it is still un-embedded — this method still counts
        it, because it does not consult the cursor at all).
        """
        sql = (
            "SELECT COUNT(*) FROM memories WHERE active = 1 "
            "AND (embedding IS NULL OR embedding_model_id != ?) "
            "AND length(content) >= ?"
        )
        return int(self._conn.execute(sql, (current_model_id, min_chars)).fetchone()[0])

    def _recent_grief_touch_exists(self, referent_id: str, hours: float) -> bool:
        """True if a grief_event memory with grief_referent_id == referent_id was created within the last `hours`.

        SQL filter on (memory_type='grief_event', created_at >= cutoff), then a Python-side filter on
        metadata.grief_referent_id. Recent grief volume is sparse, so the linear filter costs nothing, and it avoids
        depending on SQLite json_extract. Spec §4 + §6. The one place this query is written: both checks of
        `create_grief_touch_unless_recent` run it.
        """
        cutoff = (datetime.now(UTC) - timedelta(hours=hours)).isoformat()
        cursor = self._conn.execute(
            "SELECT metadata_json FROM memories "
            "WHERE memory_type = 'grief_event' AND created_at >= ?",
            (cutoff,),
        )
        for row in cursor:
            meta = _safe_load_metadata(row["metadata_json"])
            if meta.get("grief_referent_id") == referent_id:
                return True
        return False

    def arc_close_grief_exists(self, arc_id: str) -> bool:
        """True if the close of this arc was already grieved, so a close that is tried again does not grieve twice (#953).

        Read as bytes: one grief memory with a damaged text must not fail the look, and with it every close (#992)."""
        for (raw,) in self._conn.execute("SELECT CAST(metadata_json AS BLOB) FROM memories WHERE memory_type = 'grief_event'"):
            meta = _safe_load_metadata(raw.decode("utf-8", "replace") if raw is not None else None)
            if meta.get("grief_subtype") == "arc_close" and meta.get("grief_referent_id") == arc_id:
                return True
        return False

    def create_grief_touch_unless_recent(self, memory: Memory, *, hours: float, fold: bool = True) -> str | None:
        """Insert a grief touch unless one for the same referent was created within the last `hours`; the check and the insert are one step (#342).

        Two turns that recall the same forgotten memory at once used to both pass the check and both write a touch,
        because the check and the write were two calls. Here the referent is read from
        `memory.metadata["grief_referent_id"]` (a missing, non-text or empty one raises ValueError), so the referent that
        is checked is the referent that is written.

        A read-only look comes first: on most turns the touch is debounced, and that path takes no write lock. Only when
        the look finds no touch does the method begin one write transaction (`BEGIN IMMEDIATE`) and check again; that
        second check is the one that closes the race, since another writer may have inserted between the look and the
        lock. Returns the new id, or None when a touch for that referent already exists (nothing is written and the
        engine is told nothing). After the commit, when `fold` is true, the engine hears of the row as `create` tells it.

        Raises RuntimeError when the connection is already inside a transaction, as its siblings do, and, on any
        database error inside the transaction, rolls back and raises it again (over a damaged search index, after the check,
        the transaction runs once more, as in `create`). A refused commit whose row is there is a save
        (`_commit_new_memory`).
        """
        referent_id = memory.metadata.get("grief_referent_id")
        if not isinstance(referent_id, str) or not referent_id:
            raise ValueError("a grief touch needs a non-empty text metadata['grief_referent_id']")
        if self._conn.in_transaction:
            raise RuntimeError("grief touch: cannot write inside an open transaction")
        if self._recent_grief_touch_exists(referent_id, hours):
            return None
        memory = self.checked(memory)  # before the write lock is taken, and only when a touch will be written

        def save() -> int | None:  # None: a touch is there and nothing is written
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                if self._recent_grief_touch_exists(referent_id, hours):
                    self._conn.rollback()
                    return None
                rowid = self._insert_memory_row(memory)
                self._commit_new_memory(memory.id, True)  # the transaction is the one begun above
            except BaseException:
                self._conn.rollback()
                raise
            return rowid

        rowid = save_past_a_damaged_index(self._conn, save, self._mend_search_index)
        if rowid is None:
            return None
        if fold:
            self._notify_committed(memory, rowid)
        return memory.id

    def list_since_iso(self, opened_at_iso: str, *, include_fading: bool = True) -> list[Memory]:
        """Return memories with created_at > opened_at_iso, ordered ascending.

        Used by narrative_memory ArcUpdatePass to draw the candidate pool —
        memories born after the arc opened (or after the last pass ts).

        Includes ``state='fading'`` rows by default — their content is a
        deterministic summary, still eligible for arc membership. Lost
        rows are gone (hard-deleted) so they never appear here.
        """
        sql = "SELECT * FROM memories WHERE created_at > ?"
        if not include_fading:
            sql += " AND state = 'active'"
        sql += " ORDER BY created_at ASC"
        rows = self._conn.execute(sql, (opened_at_iso,)).fetchall()
        return [_row_to_memory(row) for row in rows]

    def _list_filter(
        self, column: str, value: str, active_only: bool, limit: int | None
    ) -> list[Memory]:
        if column not in _ALLOWED_FILTER_COLUMNS:
            raise ValueError(f"Invalid filter column: {column!r}")
        sql = f"SELECT * FROM memories WHERE {column} = ?"
        params: list[Any] = [value]
        if active_only:
            sql += " AND active = 1"
        sql += " ORDER BY created_at DESC"
        if limit is not None:
            sql += " LIMIT ?"
            params.append(limit)
        rows = self._conn.execute(sql, params).fetchall()
        return [_row_to_memory(row) for row in rows]


def _memory_columns(memory: Memory) -> dict[str, Any]:
    """The columns of a new memory's row and their values, as `MemoryStore` writes them; the salvage fills a damaged column
    with the same values (#838 8.11)."""
    try:
        metadata_json = json.dumps(memory.metadata)
    except TypeError as exc:
        raise TypeError(f"Memory.metadata for id={memory.id!r} contains non-JSON-serialisable values: {exc}") from exc
    return {
        "id": memory.id,
        "content": memory.content,
        "memory_type": memory.memory_type,
        "domain": memory.domain,
        "emotions_json": json.dumps(memory._stored_emotions),
        "tags_json": json.dumps(memory.tags),
        "importance": memory.importance,
        "score": memory._stored_score,
        "created_at": memory.created_at.isoformat(),
        "last_accessed_at": memory.last_accessed_at.isoformat() if memory.last_accessed_at else None,
        "active": 1 if memory.active else 0,
        "metadata_json": metadata_json,
        "peak_emotion_intensity": max([memory._stored_peak] + [float(v) for v in memory._stored_emotions.values()]),
        # a new memory holds the defaults; one added back by a recovery holds its fading, full text and recall count
        "state": memory.state,
        "content_snapshot": memory.content_snapshot,
        "recall_count": memory.recall_count,
    }


def _row_to_memory(row: sqlite3.Row) -> Memory:
    """Materialise a sqlite row into a Memory dataclass."""
    created = _coerce_utc(row["created_at"])
    last_accessed = _coerce_utc(row["last_accessed_at"]) if row["last_accessed_at"] else None
    row_keys = row.keys()
    return Memory.from_stored_row(
        id=row["id"],
        content=row["content"],
        memory_type=row["memory_type"],
        domain=row["domain"],
        created_at=created,
        emotions=json.loads(row["emotions_json"]),
        tags=json.loads(row["tags_json"]),
        importance=float(row["importance"]),
        score=float(row["score"]),
        last_accessed_at=last_accessed,
        active=bool(row["active"]),
        metadata=_safe_load_metadata(row["metadata_json"]),
        state=row["state"] if "state" in row_keys else "active",
        content_snapshot=row["content_snapshot"] if "content_snapshot" in row_keys else None,
        recall_count=row["recall_count"] if "recall_count" in row_keys else 0,
        peak_emotion_intensity=(
            float(row["peak_emotion_intensity"])
            if "peak_emotion_intensity" in row_keys
            else 0.0
        ),
        rowid=row["rowid"] if "rowid" in row_keys else None,
    )
