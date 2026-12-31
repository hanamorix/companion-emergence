"""Persistence + grounding gate for the attunement subsystem."""
from __future__ import annotations

import hashlib
import json
import logging
import re
import sqlite3
import unicodedata
from collections.abc import Iterable, Iterator
from contextlib import closing, contextmanager
from dataclasses import asdict, dataclass, fields, replace
from datetime import UTC, datetime
from pathlib import Path

from brain import dev_constants
from brain.attunement.schemas import (
    CurrentRead,
    LearnedPattern,
    PatternCandidate,
    pattern_id,
)
from brain.health.anomaly import BrainIntegrityError
from brain.health.integrity_retry import DATABASE_FAULTS
from brain.health.json_io import (
    Recovery,
    append_jsonl,
    iter_jsonl_raw,
    keep_lines_aside,
    read_json,
    write_json,
)
from brain.health.report import reporting_io_fault
from brain.state_compat import from_known_fields
from brain.utils.damaged_files import move_aside
from brain.utils.file_lock import file_lock
from brain.utils.file_ops import make_dirs, read_bytes_stat, stat_path
from brain.utils.finite import clamp_nonfinite
from brain.utils.llm_output import whole_texts
from brain.utils.log_throttle import warn_throttled
from brain.utils.sqlite_open import open_store_connection
from brain.utils.time import _filename_safe_timestamp

log = logging.getLogger(__name__)

_ATTUNEMENT_DIR = "attunement"
_CURRENT_READ_FILE = "current_read.json"


def _attunement_dir(persona_dir: Path) -> Path:
    return persona_dir / _ATTUNEMENT_DIR


def _current_read_path(persona_dir: Path) -> Path:
    return _attunement_dir(persona_dir) / _CURRENT_READ_FILE


def write_current_read(persona_dir: Path, read: CurrentRead) -> None:
    """Overwrite the current-read snapshot file. Atomic via .tmp + rename."""
    data = clamp_nonfinite(asdict(read), where="attunement current_read")  # a model's mood can be NaN or 1e999
    write_json(_current_read_path(persona_dir), data, indent=2, sort_keys=True, fsync=False)


def read_current_read(persona_dir: Path) -> CurrentRead | None:
    """Return the latest current-read snapshot, or None if missing/corrupt."""
    # CONTENT: an unreadable file raises (as it always did); a missing or corrupt one is "no snapshot".
    payload = read_json(
        _current_read_path(persona_dir), default=dict, recover=Recovery.CONTENT, expect=dict, persona_dir=persona_dir
    )
    if not payload:
        return None
    try:
        return from_known_fields(CurrentRead, payload)
    except (TypeError, ValueError) as exc:
        log.warning("attunement: corrupt current_read.json — treating as missing: %s", exc)
        return None

_WHITESPACE_RE = re.compile(r"\s+")


@dataclass(frozen=True)
class BufferTurn:
    """Minimal buffer-turn view consumed by the grounding validator.

    Constructed from `active_conversations/*.jsonl` rows or buffer slices.
    """

    id: str
    content: str


def _normalise(text: str) -> str:
    """Normalise text for substring matching.

    Applies NFC (canonical composition) so precomposed and decomposed
    Unicode forms of the same string match. Uses casefold() rather than
    .lower() for correctness on a few edge cases (German ß).

    NFKD is intentionally NOT used — it folds compatibility forms
    (ligatures, superscripts, full-width digits) which would enable
    false-positive matches against text the user did not write. Dashes
    (-/–/—) and smart-quote variants are deliberately left distinct;
    folding them is out of scope for the spec's grounding gate.
    """
    return _WHITESPACE_RE.sub(" ", unicodedata.normalize("NFC", text)).strip().casefold()


_LEARNED_PATTERNS_FILE = "learned_patterns.jsonl"  # the file of before the database (#854)
_PATTERNS_DB_FILE = "patterns.db"
_REJECTIONS_FILE = "attunement_rejections.jsonl"

# `embedding`, `embedding_model_id` and `checked` belong to the same-pattern job; `imported_files` holds the hashes of
# copied-in pattern files.
_SCHEMA = """
CREATE TABLE IF NOT EXISTS patterns (
    id                  TEXT PRIMARY KEY NOT NULL,
    category            TEXT NOT NULL,
    canonical_key       TEXT NOT NULL,
    description         TEXT NOT NULL,
    evidence_count      INTEGER NOT NULL,
    maturity            TEXT NOT NULL,
    first_seen_at       TEXT NOT NULL,
    last_confirmed_at   TEXT NOT NULL,
    last_addressed_at   TEXT,
    crystallised_at     TEXT,
    falsified_at        TEXT,
    examples            TEXT NOT NULL,
    schema_version      TEXT NOT NULL,
    merged_into         TEXT,
    first_description   TEXT NOT NULL,
    checked             INTEGER NOT NULL DEFAULT 0,
    embedding           BLOB,
    embedding_model_id  TEXT,
    active              INTEGER GENERATED ALWAYS AS (merged_into IS NULL) VIRTUAL
);
CREATE TABLE IF NOT EXISTS imported_files (sha256 TEXT PRIMARY KEY);
"""

_COLUMNS = tuple(f.name for f in fields(LearnedPattern))
# An upsert, never REPLACE: the row keeps its place, `first_description`, `checked` and its vector.
_UPSERT = (
    f"INSERT INTO patterns ({', '.join(_COLUMNS)}, first_description) "
    f"VALUES ({', '.join(f':{c}' for c in _COLUMNS)}, :description) "
    f"ON CONFLICT(id) DO UPDATE SET {', '.join(f'{c} = excluded.{c}' for c in _COLUMNS if c != 'id')}"
)


def _learned_patterns_path(persona_dir: Path) -> Path:
    return _attunement_dir(persona_dir) / _LEARNED_PATTERNS_FILE


def patterns_db_path(persona_dir: Path) -> Path:
    return _attunement_dir(persona_dir) / _PATTERNS_DB_FILE


def _rejections_path(persona_dir: Path) -> Path:
    return persona_dir / _REJECTIONS_FILE


def _now_iso() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _log_rejection(persona_dir: Path, candidate: PatternCandidate, reason: str) -> None:
    entry = {
        "ts": _now_iso(),
        "category": candidate.category,
        "canonical_key": candidate.canonical_key,
        "evidence": [{"quote": ev.quote, "turn_id": ev.turn_id} for ev in candidate.evidence],
        "reason": reason,
    }
    append_jsonl(_rejections_path(persona_dir), entry)


def _setup_patterns_db(conn: sqlite3.Connection) -> None:
    conn.row_factory = sqlite3.Row
    conn.executescript(_SCHEMA)
    conn.commit()


@contextmanager
def patterns_db(persona_dir: Path, *, write: bool = False) -> Iterator[sqlite3.Connection]:
    """A fresh connection to the patterns database for one call, committed on a normal exit. The process's first open checks
    its integrity (#838).

    ``write`` takes the write lock before the first read (``BEGIN IMMEDIATE``), so a read-then-write is one transaction.
    An old pattern file that is still there is moved in first. Never held across a model call. A database that cannot
    be used raises ``OSError``, what callers of the old pattern file handle."""
    path = patterns_db_path(persona_dir)
    try:
        make_dirs(path.parent)
        conn = open_store_connection(path, caller="attunement", integrity_check=False, setup=_setup_patterns_db)
        with closing(conn), conn:
            _move_old_file(persona_dir, conn)
            if write:
                conn.execute("BEGIN IMMEDIATE")
            yield conn
    except (*DATABASE_FAULTS, BrainIntegrityError) as exc:
        raise OSError(f"patterns database: {exc}") from exc


def _select(conn: sqlite3.Connection, where: str = "") -> dict[str, LearnedPattern]:
    """The stored patterns by id, in the order the ids first appeared; no vectors are read."""
    by_id: dict[str, LearnedPattern] = {}
    for row in conn.execute(f"SELECT {', '.join(_COLUMNS)} FROM patterns {where} ORDER BY rowid"):
        try:
            by_id[row["id"]] = from_known_fields(LearnedPattern, {**dict(row), "examples": json.loads(row["examples"])})
        except (TypeError, ValueError):
            continue  # a category or maturity this version does not know
    return by_id


def _save(conn: sqlite3.Connection, pattern: LearnedPattern) -> None:
    conn.execute(_UPSERT, {**asdict(pattern), "examples": json.dumps(pattern.examples)})


def _add_quotes(old: list[str], new: Iterable[str]) -> list[str]:
    """``old`` then ``new``, without a quote twice. No cap."""
    return list(dict.fromkeys([*old, *new]))


def read_learned_patterns(persona_dir: Path) -> list[LearnedPattern]:
    """Return the learned patterns, in the order their ids first appear; those merged into another are left out."""
    with patterns_db(persona_dir) as conn:
        return list(_select(conn, "WHERE active").values())


@contextmanager
def learned_patterns_lock(persona_dir: Path) -> Iterator[None]:
    """The lock of the old ``learned_patterns.jsonl``, for moving that file into the database (#854)."""
    with file_lock(_learned_patterns_path(persona_dir)):
        yield


def _append_pattern(persona_dir: Path, *patterns: LearnedPattern) -> None:
    """Store these patterns as they are (insert, or update by id). For the tests."""
    with patterns_db(persona_dir, write=True) as conn:
        for pattern in patterns:
            _save(conn, pattern)


def _follow_merged(by_id: dict[str, LearnedPattern], pid: str) -> LearnedPattern:
    """The pattern ``pid`` (present in ``by_id``) stands for: ``merged_into`` followed, stopping at a loop or at a
    target that is not stored."""
    seen = {pid}
    while (target := by_id[pid].merged_into) in by_id and target not in seen:
        seen.add(target)
        pid = target
    return by_id[pid]


def _maturity_for_count(count: int) -> str:
    if count >= dev_constants.ATTUNEMENT_MATURITY_KNOWN_MIN:
        return "known"
    if count >= dev_constants.ATTUNEMENT_MATURITY_FORMING_MIN:
        return "forming"
    return "immature"


def merge_into_learned(
    persona_dir: Path,
    candidates: list[PatternCandidate],
    buffer_slice: list[BufferTurn],
    *,
    now_iso: str | None = None,
) -> None:
    """Merge a batch of candidates into the learned patterns.

    Each candidate is validated via validate_grounded() first; ungrounded
    candidates are dropped + logged to attunement_rejections.jsonl with full
    payload (auditable hallucination rate per spec §13 Risk 1).

    Matching canonical_key increments evidence_count and advances maturity
    per spec §6 thresholds (<3 immature, 3-9 forming, >=10 known). A quote
    that is not identical with a stored one is added; the stored description stays.

    Confirmation clears any prior falsified_at — a pattern can recover from
    sustained contradiction via fresh evidence.
    """
    # PASS2-AT-LEAST-ONCE: a pass-2 crash/restart repeat (see
    # pass2_queue.py's drain_all_locked pop-after-process step) can call
    # this twice for one logical item, adding one extra evidence-count
    # increment to a pattern. Owner-accepted 2026-09-26: "the odds of it
    # happening are tiny, the consequence if it happens are small." See
    # #240 (emotion-system untangle) for the durable fix.
    now = now_iso or _now_iso()

    with patterns_db(persona_dir, write=True) as conn:
        existing = _select(conn)
        for candidate in candidates:
            if not validate_grounded(candidate, buffer_slice):
                _log_rejection(persona_dir, candidate, "evidence_quote_not_in_turn")
                continue

            pid = pattern_id(candidate.category, candidate.canonical_key)
            quotes = [ev.quote for ev in candidate.evidence]
            if pid in existing:
                prev = _follow_merged(existing, pid)
                new_count = prev.evidence_count + 1
                updated = replace(
                    prev,
                    evidence_count=new_count,
                    maturity=_maturity_for_count(new_count),
                    last_confirmed_at=now,
                    falsified_at=None,  # confirmation clears any prior falsified state
                    examples=_add_quotes(prev.examples, quotes),
                    schema_version=dev_constants.ATTUNEMENT_SCHEMA_VERSION,
                )
            elif conn.execute("SELECT 1 FROM patterns WHERE id = ?", (pid,)).fetchone():
                continue  # a row this version cannot read (a newer one wrote it): its counts are not overwritten
            else:
                updated = LearnedPattern(
                    id=pid,
                    category=candidate.category,
                    canonical_key=candidate.canonical_key,
                    description=candidate.description,
                    evidence_count=1,
                    maturity="immature",
                    first_seen_at=now,
                    last_confirmed_at=now,
                    last_addressed_at=None,
                    crystallised_at=None,
                    falsified_at=None,
                    examples=_add_quotes([], quotes),
                    schema_version=dev_constants.ATTUNEMENT_SCHEMA_VERSION,
                )

            _save(conn, updated)
            existing[updated.id] = updated


def apply_contradiction(
    persona_dir: Path, pattern_id_value: str, *, now_iso: str | None = None
) -> None:
    """Decrement evidence_count on a pattern in response to contradicting evidence.

    Drops below dev_constants.ATTUNEMENT_MATURITY_FALSIFIED_MAX (3) → marks `falsified` with
    `falsified_at`. A single contradiction cannot erase a well-confirmed
    pattern, but sustained contradiction can falsify it. Confirmation
    later via merge_into_learned clears falsified_at and lets the pattern
    recover its maturity per count — contradiction is not permanent erasure.
    """
    now = now_iso or _now_iso()
    with patterns_db(persona_dir, write=True) as conn:
        prev = _select(conn, "WHERE active").get(pattern_id_value)
        if prev is None:
            return

        new_count = max(0, prev.evidence_count - 1)
        new_maturity = (
            "falsified"
            if new_count < dev_constants.ATTUNEMENT_MATURITY_FALSIFIED_MAX
            else _maturity_for_count(new_count)
        )
        # Only stamp falsified_at on the transition into falsified; keep existing
        # timestamp if already falsified (to preserve the original falsification time).
        if new_maturity == "falsified" and prev.maturity != "falsified":
            new_falsified_at: str | None = now
        else:
            new_falsified_at = prev.falsified_at

        updated = replace(
            prev,
            evidence_count=new_count,
            maturity=new_maturity,
            falsified_at=new_falsified_at,
            schema_version=dev_constants.ATTUNEMENT_SCHEMA_VERSION,
        )
        _save(conn, updated)


def mark_addressed(
    persona_dir: Path, pattern_ids: list[str], *, now_iso: str | None = None
) -> None:
    """Stamp last_addressed_at=now on each named pattern (reply-side naming).

    Patterns named in Nell's reply get their cooldown clock reset so the
    ambient block stops re-surfacing them for dev_constants.ATTUNEMENT_ADDRESS_COOLDOWN_HOURS. Unknown
    ids (a pattern since forgotten) are ignored — never raises (spec §9)."""
    if not pattern_ids:
        return
    now = now_iso or _now_iso()
    with patterns_db(persona_dir, write=True) as conn:
        by_id = _select(conn)
        for pid in pattern_ids:
            if pid not in by_id:
                continue
            updated = replace(
                _follow_merged(by_id, pid),
                last_addressed_at=now,
                schema_version=dev_constants.ATTUNEMENT_SCHEMA_VERSION,
            )
            _save(conn, updated)


def job_rows(persona_dir: Path, model_id: str) -> list[sqlite3.Row]:
    """What the same-pattern job needs of the active patterns, in the order their ids first appeared (#854).
    ``checked``: the job has dealt with it. ``embedded``: it has a vector of ``model_id``."""
    with patterns_db(persona_dir) as conn:
        return conn.execute(
            "SELECT id, category, canonical_key, first_description, checked, embedding_model_id IS ? AS embedded "
            "FROM patterns WHERE active ORDER BY rowid",
            (model_id,),
        ).fetchall()


def save_vector(persona_dir: Path, row: sqlite3.Row, model_id: str, vector: bytes) -> None:
    """Store the vector made from ``row``'s text, unless that text is no longer the stored one."""
    with patterns_db(persona_dir, write=True) as conn:
        conn.execute(
            "UPDATE patterns SET embedding = ?, embedding_model_id = ? "
            "WHERE id = ? AND canonical_key = ? AND first_description = ?",
            (vector, model_id, row["id"], row["canonical_key"], row["first_description"]),
        )


def mark_checked(persona_dir: Path, ids: Iterable[str]) -> None:
    with patterns_db(persona_dir, write=True) as conn:
        conn.executemany("UPDATE patterns SET checked = 1 WHERE id = ?", [(i,) for i in ids])


def _combine(survivor: LearnedPattern, other: LearnedPattern) -> LearnedPattern:
    """``survivor`` with the counts, quotes and dates of ``other`` added; its wording stays (the merge rules, #854)."""
    count = survivor.evidence_count + other.evidence_count
    return replace(
        survivor,
        evidence_count=count,
        maturity=_maturity_for_count(count),
        first_seen_at=min(survivor.first_seen_at, other.first_seen_at),
        last_confirmed_at=max(survivor.last_confirmed_at, other.last_confirmed_at),
        last_addressed_at=max(filter(None, (survivor.last_addressed_at, other.last_addressed_at)), default=None),
        crystallised_at=min(filter(None, (survivor.crystallised_at, other.crystallised_at)), default=None),
        falsified_at=None,
        examples=_add_quotes(survivor.examples, other.examples),
        schema_version=dev_constants.ATTUNEMENT_SCHEMA_VERSION,
    )


def merge_patterns(persona_dir: Path, first_id: str, second_id: str) -> bool:
    """Merge two stored patterns judged the same (#854); the one that appeared first survives.

    False, with nothing written, when the two are one pattern by now or either is missing."""
    with patterns_db(persona_dir, write=True) as conn:
        by_id = _select(conn)
        ends = {_follow_merged(by_id, i).id for i in (first_id, second_id) if i in by_id}
        pair = [p for p in by_id.values() if p.id in ends and p.merged_into is None]
        if len(pair) != 2:
            return False
        survivor, absorbed = pair
        _save(conn, replace(absorbed, merged_into=survivor.id))
        _save(conn, _combine(survivor, absorbed))
    return True


def _old_records(path: Path, persona_dir: Path) -> tuple[list[tuple[LearnedPattern, str]], list[tuple[int, str]]]:
    """The old file's patterns, in the order their ids first appear: every field from the id's last valid record, with
    every quote of all its valid records (older ones hold quotes the old cap pushed out), and the first's description.
    A record that cannot be built is left out, as the old reader left it out; a line that cannot be loaded is skipped
    alone, and these damaged lines are returned too, for ``keep_lines_aside``. Half an emoji, which the database
    refuses, becomes "?"."""
    latest: dict[str, LearnedPattern] = {}
    first: dict[str, str] = {}
    quotes: dict[str, list[str]] = {}
    damaged: list[tuple[int, str]] = []
    # RAISE: a read fault must not move a part of the file
    lines = iter_jsonl_raw(path, recover=Recovery.RAISE, bad_lines=True, persona_dir=persona_dir)
    for position, (text, row) in enumerate(lines, start=1):
        if row is None:
            damaged.append((position, text))
            continue
        try:
            pattern = from_known_fields(LearnedPattern, whole_texts(row))
            quotes[pattern.id] = _add_quotes(quotes.get(pattern.id, []), pattern.examples)
        except (TypeError, ValueError, RecursionError) as exc:
            log.warning("attunement: a record of pattern %s of the old file is left out: %s", row.get("id"), type(exc).__name__)
            continue
        if isinstance(pattern.description, str):  # a null one cannot be stored as the first description
            first.setdefault(pattern.id, pattern.description)
        latest[pattern.id] = pattern
    return [(replace(p, examples=quotes[pid]), first.get(pid, p.description)) for pid, p in latest.items()], damaged


# What one record of the old file can fail with. A failing database or disk (OperationalError) is not among them.
_BAD_RECORD = (
    sqlite3.IntegrityError, sqlite3.InterfaceError, sqlite3.ProgrammingError, sqlite3.DataError,
    KeyError, OverflowError, TypeError, ValueError,
)


def _copy_in(conn: sqlite3.Connection, records: list[tuple[LearnedPattern, str]]) -> None:
    """Add the old file's records inside the open transaction, then read them back. Raises if anything is not there.
    A record that cannot be stored is logged and left out, of the check too.

    An unknown id is inserted as it is. A known one adds its count, quotes and dates to the entry it stands for now; a
    record folded in the file does not add its count (its survivor's record holds it)."""
    before = _select(conn)
    stored = {row["id"] for row in conn.execute("SELECT id FROM patterns")}  # also rows this version cannot build
    entries = dict(before)
    inserted: list[tuple[LearnedPattern, str]] = []
    added: dict[str, list[LearnedPattern]] = {}  # by the entry they are added to
    for pattern, first_description in records:
        try:
            if pattern.id not in stored:
                _save(conn, pattern)
                conn.execute("UPDATE patterns SET first_description = ? WHERE id = ?", (first_description, pattern.id))
                inserted.append((pattern, first_description))
                continue
            target = _follow_merged(entries, pattern.id)  # KeyError for a row that cannot be built
            other = pattern if pattern.merged_into is None else replace(pattern, evidence_count=0)
            combined = _combine(target, other)
            _save(conn, combined)
            entries[target.id] = combined
            added.setdefault(target.id, []).append(pattern)
        except _BAD_RECORD as exc:
            log.warning("attunement: pattern %s of the old file is left out: %s", pattern.id, type(exc).__name__)

    after = _select(conn)
    for pattern, first_description in inserted:
        first = conn.execute("SELECT first_description FROM patterns WHERE id = ?", (pattern.id,)).fetchone()[0]
        if after.get(pattern.id) != pattern or first != first_description:
            raise ValueError(f"pattern {pattern.id} was not inserted as it is in the file")
    for pid, others in added.items():
        got, parts = after[pid], [before[pid], *others]
        count = before[pid].evidence_count + sum(p.evidence_count for p in others if p.merged_into is None)
        dates = (("first_seen_at", min), ("last_confirmed_at", max), ("last_addressed_at", max), ("crystallised_at", min))
        if (
            got.evidence_count != count
            or not {q for p in parts for q in p.examples} <= set(got.examples)
            or any(
                getattr(got, name) != pick(filter(None, (getattr(p, name) for p in parts)), default=None)
                for name, pick in dates
            )
        ):
            raise ValueError(f"pattern {pid} does not hold what the file adds to it")


def _move_old_file(persona_dir: Path, conn: sqlite3.Connection) -> None:
    """Copy ``learned_patterns.jsonl`` into the database, check it, commit, and only then move the file to the rubbish
    folder ``damaged_files/`` (#854). Never raises: what fails is logged and tried again at the next open.

    A damaged file goes the way of every other (#838): a read fault is reported and noted, and the look at unreadable files
    restores the file or moves it aside; damaged lines are kept aside with their report before the file moves. That is
    after the commit, so that a move that keeps failing does not keep them again at every open; a stop between the two
    loses that report, not the lines, which are in the moved file.

    The file's hash is recorded in the same transaction, so a stop between commit and move adds nothing twice. An older
    app run after the move writes a new file, which is added the same way. Accepted: if that older app had also lost its
    backfill state it recounts history and counts are added twice; so is a file changed between a failed or killed move
    and the next open."""
    path = _learned_patterns_path(persona_dir)
    try:
        if stat_path(path) is None:
            return
        with learned_patterns_lock(persona_dir):
            if stat_path(path) is None:  # another open moved it while this one waited
                return
            with reporting_io_fault(persona_dir, path):
                data, _ = read_bytes_stat(path)
            damaged: list[tuple[int, str]] = []
            with conn:
                conn.execute("BEGIN IMMEDIATE")
                digest = hashlib.sha256(data).hexdigest()
                if conn.execute("INSERT OR IGNORE INTO imported_files VALUES (?)", (digest,)).rowcount:
                    records, damaged = _old_records(path, persona_dir)  # the lock keeps the file as `data` was read
                    _copy_in(conn, records)
            keep_lines_aside(path, persona_dir, damaged)
            # without `keep_aside_decision`: a file behind a linked folder is refused here, and stays
            move_aside(path, persona_dir, _filename_safe_timestamp(datetime.now(UTC)))
    except Exception:  # noqa: BLE001 # json-io: ok -- #854 "The move": nothing here may reach the chat; the reads report a fault
        warn_throttled(
            log, "attunement:old_file", "attunement: the old pattern file is not moved; it is tried again", exc_message=False
        )


def validate_grounded(
    candidate: PatternCandidate, buffer_slice: list[BufferTurn]
) -> bool:
    """Every Evidence quote must be a normalised-substring of its named turn.
    Relational additionally requires evidence from >=2 turns. Load-bearing
    hallucination control; the strictest gate falls on the most inferential category.
    """
    if candidate.category == "relational" and len({e.turn_id for e in candidate.evidence}) < 2:
        return False
    if not candidate.evidence:
        return False
    by_id = {t.id: t for t in buffer_slice}
    for ev in candidate.evidence:
        turn = by_id.get(ev.turn_id)
        if turn is None or _normalise(ev.quote) not in _normalise(turn.content):
            return False
    return True
