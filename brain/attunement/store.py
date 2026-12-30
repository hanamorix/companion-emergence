"""Persistence + grounding gate for the attunement subsystem."""
from __future__ import annotations

import functools
import logging
import re
import unicodedata
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Concatenate

from brain import dev_constants
from brain.attunement.schemas import (
    CurrentRead,
    LearnedPattern,
    PatternCandidate,
    pattern_id,
)
from brain.health.json_io import Recovery, append_jsonl, read_json, read_jsonl, write_json
from brain.state_compat import from_known_fields
from brain.utils.file_lock import file_lock

log = logging.getLogger(__name__)

_ATTUNEMENT_DIR = "attunement"
_CURRENT_READ_FILE = "current_read.json"


def _attunement_dir(persona_dir: Path) -> Path:
    return persona_dir / _ATTUNEMENT_DIR


def _current_read_path(persona_dir: Path) -> Path:
    return _attunement_dir(persona_dir) / _CURRENT_READ_FILE


def write_current_read(persona_dir: Path, read: CurrentRead) -> None:
    """Overwrite the current-read snapshot file. Atomic via .tmp + rename."""
    write_json(_current_read_path(persona_dir), asdict(read), indent=2, sort_keys=True, fsync=False)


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


_LEARNED_PATTERNS_FILE = "learned_patterns.jsonl"
_REJECTIONS_FILE = "attunement_rejections.jsonl"
_EXAMPLES_CAP = 5


def _learned_patterns_path(persona_dir: Path) -> Path:
    return _attunement_dir(persona_dir) / _LEARNED_PATTERNS_FILE


def _rejections_path(persona_dir: Path) -> Path:
    return persona_dir / _REJECTIONS_FILE


def _now_iso() -> str:
    from datetime import UTC, datetime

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


def read_learned_patterns(persona_dir: Path) -> list[LearnedPattern]:
    """Return all learned patterns. Last entry per id wins (append-only file)."""
    path = _learned_patterns_path(persona_dir)
    by_id: dict[str, LearnedPattern] = {}
    # RAISE: this result feeds read-modify-append-supersede (evidence, contradiction, addressed), so a failed
    # read must not look like "no patterns" and then supersede the real record.
    for row in read_jsonl(path, recover=Recovery.RAISE, persona_dir=persona_dir):
        try:
            pattern = from_known_fields(LearnedPattern, row)
        except (TypeError, ValueError):
            continue
        by_id[pattern.id] = pattern
    return list(by_id.values())


@contextmanager
def learned_patterns_lock(persona_dir: Path) -> Iterator[None]:
    """Hold the lock every read-then-append writer of ``learned_patterns.jsonl`` takes across its whole read..append
    (`merge_into_learned`, `apply_contradiction`, `mark_addressed`, `check_crystallisations`): pass 2 runs on its own thread,
    beside the start-up backfill, and an append between another writer's read and append would be superseded by it. The
    shared ``file_lock`` on the file itself (the same lock a plain append takes, so the append inside uses ``lock="held"``);
    not re-entrant. Never held across a model call (the detector runs before the writers are called)."""
    with file_lock(_learned_patterns_path(persona_dir)):
        yield


def holds_learned_patterns_lock[**P, R](fn: Callable[Concatenate[Path, P], R]) -> Callable[Concatenate[Path, P], R]:
    """Decorator for a writer whose first argument is the persona dir: the whole call runs under `learned_patterns_lock`."""

    @functools.wraps(fn)
    def wrapper(persona_dir: Path, *args: P.args, **kwargs: P.kwargs) -> R:
        with learned_patterns_lock(persona_dir):
            return fn(persona_dir, *args, **kwargs)

    return wrapper


def _append_pattern(persona_dir: Path, pattern: LearnedPattern) -> None:
    """Append one pattern row. The caller holds `learned_patterns_lock` (every caller reads first, then appends)."""
    append_jsonl(_learned_patterns_path(persona_dir), asdict(pattern), lock="held")


def _maturity_for_count(count: int) -> str:
    if count >= dev_constants.ATTUNEMENT_MATURITY_KNOWN_MIN:
        return "known"
    if count >= dev_constants.ATTUNEMENT_MATURITY_FORMING_MIN:
        return "forming"
    return "immature"


@holds_learned_patterns_lock
def merge_into_learned(
    persona_dir: Path,
    candidates: list[PatternCandidate],
    buffer_slice: list[BufferTurn],
    *,
    now_iso: str | None = None,
) -> None:
    """Merge a batch of candidates into the learned-patterns file.

    Each candidate is validated via validate_grounded() first; ungrounded
    candidates are dropped + logged to attunement_rejections.jsonl with full
    payload (auditable hallucination rate per spec §13 Risk 1).

    Matching canonical_key increments evidence_count and advances maturity
    per spec §6 thresholds (<3 immature, 3-9 forming, >=10 known). Examples
    list capped at _EXAMPLES_CAP most-recent entries.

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
    existing = {p.id: p for p in read_learned_patterns(persona_dir)}

    for candidate in candidates:
        if not validate_grounded(candidate, buffer_slice):
            _log_rejection(persona_dir, candidate, "evidence_quote_not_in_turn")
            continue

        pid = pattern_id(candidate.category, candidate.canonical_key)
        if pid in existing:
            prev = existing[pid]
            new_count = prev.evidence_count + 1
            new_examples = (prev.examples + [ev.quote for ev in candidate.evidence])[-_EXAMPLES_CAP:]
            updated = LearnedPattern(
                id=pid,
                category=prev.category,
                canonical_key=prev.canonical_key,
                description=candidate.description,  # take latest description
                evidence_count=new_count,
                maturity=_maturity_for_count(new_count),
                first_seen_at=prev.first_seen_at,
                last_confirmed_at=now,
                last_addressed_at=prev.last_addressed_at,
                crystallised_at=prev.crystallised_at,
                falsified_at=None,  # confirmation clears any prior falsified state
                examples=new_examples,
                schema_version=dev_constants.ATTUNEMENT_SCHEMA_VERSION,
            )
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
                examples=[ev.quote for ev in candidate.evidence],
                schema_version=dev_constants.ATTUNEMENT_SCHEMA_VERSION,
            )

        _append_pattern(persona_dir, updated)
        existing[pid] = updated


@holds_learned_patterns_lock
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
    by_id = {p.id: p for p in read_learned_patterns(persona_dir)}
    prev = by_id.get(pattern_id_value)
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

    updated = LearnedPattern(
        id=prev.id,
        category=prev.category,
        canonical_key=prev.canonical_key,
        description=prev.description,
        evidence_count=new_count,
        maturity=new_maturity,
        first_seen_at=prev.first_seen_at,
        last_confirmed_at=prev.last_confirmed_at,
        last_addressed_at=prev.last_addressed_at,
        crystallised_at=prev.crystallised_at,
        falsified_at=new_falsified_at,
        examples=prev.examples,
        schema_version=dev_constants.ATTUNEMENT_SCHEMA_VERSION,
    )
    _append_pattern(persona_dir, updated)


@holds_learned_patterns_lock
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
    by_id = {p.id: p for p in read_learned_patterns(persona_dir)}
    for pid in pattern_ids:
        prev = by_id.get(pid)
        if prev is None:
            continue
        updated = LearnedPattern(
            id=prev.id,
            category=prev.category,
            canonical_key=prev.canonical_key,
            description=prev.description,
            evidence_count=prev.evidence_count,
            maturity=prev.maturity,
            first_seen_at=prev.first_seen_at,
            last_confirmed_at=prev.last_confirmed_at,
            last_addressed_at=now,
            crystallised_at=prev.crystallised_at,
            falsified_at=prev.falsified_at,
            examples=prev.examples,
            schema_version=dev_constants.ATTUNEMENT_SCHEMA_VERSION,
        )
        _append_pattern(persona_dir, updated)


def validate_grounded(
    candidate: PatternCandidate, buffer_slice: list[BufferTurn]
) -> bool:
    """Every Evidence quote must be a normalised-substring of its named turn.
    Relational additionally requires >=2 evidence entries. Load-bearing
    hallucination control; the strictest gate falls on the most inferential category.
    """
    if candidate.category == "relational" and len(candidate.evidence) < 2:
        return False
    if not candidate.evidence:
        return False
    by_id = {t.id: t for t in buffer_slice}
    for ev in candidate.evidence:
        turn = by_id.get(ev.turn_id)
        if turn is None or _normalise(ev.quote) not in _normalise(turn.content):
            return False
    return True
