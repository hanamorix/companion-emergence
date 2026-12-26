"""anchors.py — unified anchor stream from existing JSONL sources.

Spec §2 anchors.py + §4 anchor types: dream, growth, soul, arc. (The
weather_shift anchor never fired and was removed in #785.)
Pure functions; no side effects.

Line numbers in source_ref are valid-entry-index (1-based count of dicts
yielded by iter_jsonl_skipping_corrupt), not raw file-line numbers.
Corrupt/blank lines are already skipped by the canonical reader, so the
index is contiguous over valid entries. Downstream callers treat
source_ref as an audit-trail string, not a seek offset, so this is fine.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from brain.felt_time.state import Anchor
from brain.health.json_io import iter_jsonl
from brain.health.jsonl_reader import iter_jsonl_skipping_corrupt
from brain.health.log_rotation import year_archives
from brain.utils.time import too_far_ahead


def _parse_ts(text: object) -> datetime | None:
    """An anchor timestamp as an aware UTC datetime, or None (#676 D10).

    The writers disagree on form (dreams and growth end in `Z`, soul and the tick in
    `+00:00`, with or without a fraction), so every ordering and newer-than check
    compares parsed times, never text. A naive stamp is rejected rather than read as
    UTC (unlike `lenient_utc`): no writer produces one, so it is a damaged row and is
    skipped like a corrupt line. Never raises.
    """
    if not isinstance(text, str) or not text:
        return None
    try:
        dt = datetime.fromisoformat(text[:-1] + "+00:00" if text.endswith("Z") else text)
        if dt.tzinfo is None or dt.utcoffset() is None:
            return None
        return dt.astimezone(UTC)
    except (ValueError, OverflowError):  # overflow: a time whose UTC form falls outside the calendar
        return None


def _parse_past_ts(text: object, now: datetime) -> datetime | None:
    """`_parse_ts`, and None too for a time saved while the clock ran ahead of `now` (#1025): it can't be the newest."""
    parsed = _parse_ts(text)
    return None if parsed is None or too_far_ahead(parsed, now) else parsed


@dataclass(frozen=True)
class _Source:
    """One anchor source. label_key names the field carrying the anchor text;
    ts_key names the timestamp field; events (if set) restricts which entries
    count as anchors via their "event" field."""

    filename: str
    label_key: str | None  # None: the row carries no label (a dream's text lives in memories.db)
    ts_key: str = "ts"
    events: frozenset[str] | None = None  # None → all entries
    counts: Callable[[dict], bool] | None = None  # row predicate; None → every row
    id_key: str | None = None  # a row id carried out beside the anchor, never persisted


@dataclass(frozen=True)
class ExtractMeta:
    """What extract_all_with_meta returns beside the anchors. Nothing here is persisted.

    dream_ids: a dream anchor's source_ref -> the `dream_id` its row names (rows with a
    string `dream_id` only), for the tick path's label lookup (#676 D5, D16)."""

    dream_ids: dict[str, str]
    skipped_rows: int = 0  # counting rows skipped because their time did not parse (D10)


def _growth_counts(row: dict) -> bool:
    """A growth row counts only when it records something added (#676 D2): today
    `emotion_added` and `arc_added`; `arc_pruned_by_brain` and any other type never."""
    type_ = row.get("type")
    return isinstance(type_, str) and type_.endswith("_added")


def _soul_counts(row: dict) -> bool:
    """A soul row counts only when it crystallised for real (#676 D3, D19): a non-empty
    string `crystallization_id` and `dry_run` exactly False. Defer, reject, parse-error and
    accept-without-id rows carry no id; a dry run, or a row with no `dry_run` key (the real
    writer always writes it), never counts."""
    cid = row.get("crystallization_id")
    return isinstance(cid, str) and bool(cid) and row.get("dry_run") is False


# source-type -> _Source
_SOURCES: dict[str, _Source] = {
    "dream": _Source("dreams.log.jsonl", None, ts_key="timestamp", id_key="dream_id"),
    "growth": _Source("emotion_growth.log.jsonl", "name", ts_key="timestamp", counts=_growth_counts),
    "soul": _Source("soul_audit.jsonl", "candidate_text", counts=_soul_counts),
    "arc": _Source(
        "arcs.log.jsonl",
        "title",
        ts_key="ts_iso",
        events=frozenset({"arc_opened", "arc_closed"}),
    ),
}


def extract_all(persona_dir: Path) -> list[Anchor]:
    """Return every anchor across all sources, sorted by ts ascending."""
    return extract_all_with_meta(persona_dir)[0]


def extract_all_with_meta(persona_dir: Path) -> tuple[list[Anchor], ExtractMeta]:
    """extract_all, plus the side data the tick path needs (ExtractMeta). Pure: reads the
    logs only, never memories.db; a dream anchor leaves here with an empty label."""
    keyed: list[tuple[datetime, int, Anchor]] = []
    dream_ids: dict[str, str] = {}
    skipped = 0
    for type_, src in _SOURCES.items():
        for parsed, anchor, entry in _counting_rows(persona_dir, type_):
            if parsed is None:
                skipped += 1
                continue
            if anchor is None:
                continue
            if src.id_key is not None and isinstance(entry.get(src.id_key), str):
                dream_ids[anchor.source_ref] = entry[src.id_key]
            keyed.append((parsed, len(keyed), anchor))
    # Parsed time first; on equal times the row read later (later in its file) sorts last,
    # so "newest" picks it (#676 D22).
    keyed.sort(key=lambda k: (k[0], k[1]))
    return [a for _, _, a in keyed], ExtractMeta(dream_ids=dream_ids, skipped_rows=skipped)


def _rows(log_path: Path) -> Iterator[tuple[str, dict]]:
    """(source_ref, row) for every valid row of a log, its year archives first: the rotation moves a year's rows whether
    they were read or not (#954). An unreadable log raises; a truncated or unreadable archive gives the rows before the
    damage and a warning, because it never heals and would stop felt time for good. A line the parser cannot load raises
    in either, but the rotation leaves such a line out of an archive."""
    for archive in year_archives(log_path):
        for idx, row in enumerate(iter_jsonl(archive), start=1):
            yield f"{archive.name}:{idx}", row
    for idx, row in enumerate(iter_jsonl_skipping_corrupt(log_path), start=1):
        yield f"{log_path.name}:{idx}", row


def _counting_rows(persona_dir: Path, type_: str) -> Iterator[tuple[datetime | None, Anchor | None, dict]]:
    """One source's rows that count, in file order: (parsed time, anchor, row). The time is None for a row whose time
    cannot be ordered; the anchor is None too then, and for a row whose label is empty. An unreadable log raises."""
    src = _SOURCES[type_]
    for source_ref, entry in _rows(persona_dir / src.filename):
        if src.events is not None and entry.get("event") not in src.events:
            continue
        if src.counts is not None and not src.counts(entry):
            continue
        ts = entry.get(src.ts_key)
        label = entry.get(src.label_key) if src.label_key is not None else ""
        # A row whose time does not parse, or parses with no timezone, cannot be ordered
        # and is skipped like a corrupt line (#676 D10). The stored Anchor.ts keeps the
        # row's own text; only ordering uses the parsed time.
        parsed = _parse_ts(ts)
        if parsed is None or (src.label_key is not None and not label):
            yield parsed, None, entry
            continue
        yield parsed, Anchor(
            type=type_,
            ts=ts,
            label=str(label),
            source_ref=source_ref,
            event_type=entry.get("event", "") if src.events is not None else "",
        ), entry


def extract_moments_with_rows(persona_dir: Path) -> list[tuple[Anchor, dict]]:
    """Every dream, growth and soul anchor with its log row, in extract_all's order: what the arcs pass seeds arcs from
    (#676 D18, D20). An arc is not a moment (D13), so arcs.log.jsonl is not read."""
    keyed = [
        (parsed, anchor, entry)
        for type_ in ("dream", "growth", "soul")
        for parsed, anchor, entry in _counting_rows(persona_dir, type_)
        if parsed is not None and anchor is not None
    ]
    keyed.sort(key=lambda k: k[0])  # stable: equal times keep read order, as in extract_all_with_meta
    return [(anchor, entry) for _, anchor, entry in keyed]


def scan_since(persona_dir: Path, since_ts: str | None) -> list[Anchor]:
    """Return anchors with ts strictly greater than since_ts.

    since_ts=None returns all anchors (supervisor first-tick path), as does a since_ts
    that does not parse. Compared as parsed UTC times (#676 D10).
    """
    all_anchors = extract_all(persona_dir)
    since = _parse_ts(since_ts)
    if since is None:
        return all_anchors
    # Every anchor extract_all returns has a parseable ts, so the `or since` never fires.
    return [a for a in all_anchors if (_parse_ts(a.ts) or since) > since]
