"""ArcsState persistence + JSONL lifecycle log.

Two files in <persona_dir>:
  - arcs_state.json  — current open + recently_closed (snapshot)
  - arcs.log.jsonl   — append-only lifecycle events (source of truth on recovery)

Recovery model (spec §3): if state.json is corrupt or the log holds events it
has not seen, replay arcs.log.jsonl from beginning to rebuild state.
"""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from brain.felt_time.anchors import _parse_ts
from brain.health.json_io import Recovery, append_jsonl, iter_jsonl, read_json, write_json
from brain.narrative_memory.arc import Arc, ArcMember
from brain.utils.file_lock import file_lock
from brain.utils.finite import clamp_nonfinite

_LOG = logging.getLogger(__name__)

# State + log filenames inside persona_dir
STATE_FILENAME = "arcs_state.json"
LOG_FILENAME = "arcs.log.jsonl"

# Cap for in-state recently_closed list. Older closed arcs remain reachable
# via JSONL log scan (recall_arc fallback path).
RECENTLY_CLOSED_CAP = 20


@dataclass
class ArcsState:
    """Snapshot of current open arcs + recently-closed arcs.

    Atomic-written to arcs_state.json on every pass. last_pass_ts_iso
    is the pass-completion wall-clock — used to detect state staleness
    vs. JSONL log on recovery.

    replayed is True iff this state was rebuilt from JSONL log on
    bridge startup (rather than loaded as-is). Cleared on next pass.

    anchor_cursor_iso is the time the last pass that took moments read the
    moment logs (#676 D4): the next pass takes only moments after it. None:
    no pass has taken moments yet, so the next one only sets it (the cutover,
    D2). A field of its own because last_pass_ts_iso also moves on a pass that
    took none.
    """

    open: dict[str, Arc] = field(default_factory=dict)
    recently_closed: list[Arc] = field(default_factory=list)
    last_pass_ts_iso: str | None = None
    replayed: bool = False
    anchor_cursor_iso: str | None = None


def save_state(persona_dir: Path, state: ArcsState) -> None:
    """Atomic JSON save of ArcsState via json_io.write_json (.bak rotation).

    Arc + ArcMember dataclasses serialise via _arc_to_dict; tuples become
    lists in JSON, deserialised back to tuples on load.
    """
    payload = {
        "open": {arc_id: _arc_to_dict(arc) for arc_id, arc in state.open.items()},
        "recently_closed": [_arc_to_dict(arc) for arc in state.recently_closed],
        "last_pass_ts_iso": state.last_pass_ts_iso,
        "anchor_cursor_iso": state.anchor_cursor_iso,
        # How much of the log this state holds. A clock can run ahead, a count cannot (#955).
        "log_events": _scan_log(persona_dir / LOG_FILENAME).events,
    }
    write_json(persona_dir / STATE_FILENAME, payload, backups=3)


def _arc_to_dict(arc: Arc) -> dict[str, Any]:
    return {
        "id": arc.id,
        "state": arc.state,
        "seed_anchor_type": arc.seed_anchor_type,
        "seed_anchor_ref": arc.seed_anchor_ref,
        "seed_memory_ids": list(arc.seed_memory_ids),
        "title": arc.title,
        "opened_at_iso": arc.opened_at_iso,
        "lived_age_at_open": arc.lived_age_at_open,
        "last_extended_at_iso": arc.last_extended_at_iso,
        "closed_at_iso": arc.closed_at_iso,
        "lived_age_at_close": arc.lived_age_at_close,
        "members": [
            {
                "memory_id": m.memory_id,
                "joined_at_iso": m.joined_at_iso,
                "lived_age_at_join": m.lived_age_at_join,
                "salience_at_join": m.salience_at_join,
            }
            for m in arc.members
        ],
        "max_member_emotion_normalised": arc.max_member_emotion_normalised,
        "dominant_non_grief_emotion": (
            list(arc.dominant_non_grief_emotion)
            if arc.dominant_non_grief_emotion is not None
            else None
        ),
        "had_loss": arc.had_loss,
    }


def _arc_from_dict(d: dict[str, Any]) -> Arc:
    raw_dom = d.get("dominant_non_grief_emotion")
    dom: tuple[str, float] | None = None
    if raw_dom and len(raw_dom) == 2:
        dom = (str(raw_dom[0]), float(raw_dom[1]))
    return Arc(
        id=d["id"],
        state=d["state"],
        seed_anchor_type=d["seed_anchor_type"],
        seed_anchor_ref=d["seed_anchor_ref"],
        seed_memory_ids=tuple(d["seed_memory_ids"]),
        title=d["title"],
        opened_at_iso=d["opened_at_iso"],
        lived_age_at_open=d["lived_age_at_open"],
        last_extended_at_iso=d["last_extended_at_iso"],
        closed_at_iso=d.get("closed_at_iso"),
        lived_age_at_close=d.get("lived_age_at_close"),
        members=tuple(
            ArcMember(
                memory_id=m["memory_id"],
                joined_at_iso=m["joined_at_iso"],
                lived_age_at_join=m["lived_age_at_join"],
                salience_at_join=m["salience_at_join"],
            )
            for m in d.get("members", [])
        ),
        max_member_emotion_normalised=float(d.get("max_member_emotion_normalised") or 0.0),
        dominant_non_grief_emotion=dom,
        had_loss=d.get("had_loss") is True,
    )


def append_event(persona_dir: Path, event: dict[str, Any]) -> None:
    """Append one lifecycle event to arcs.log.jsonl with file_lock + fsync.

    Mirrors the brain.growth.arc_storage.append_removed_arc precedent —
    file_lock for cross-process safety, fsync for durability.
    """
    append_events(persona_dir, [event])


def append_events(persona_dir: Path, events: Sequence[dict[str, Any]]) -> None:
    """Append several events in ONE write, so a pass that dies leaves all of them or none (#676 D27).

    A full disk or a power cut can still leave only the first lines of it, so each carries its place, `"batch": [i, n]` (#955).
    """
    if not events:
        return
    finite = [clamp_nonfinite(e, where=f"arc log event {e.get('event')}") for e in events]  # replay float()s these
    if len(finite) > 1:
        finite = [{**e, "batch": [i, len(finite)]} for i, e in enumerate(finite)]
    append_jsonl(persona_dir / LOG_FILENAME, finite, fsync=True)


def drop_cut_short_batch(persona_dir: Path) -> None:
    """Take an unfinished batch off the end of arcs.log.jsonl (#955). The pass that wrote it never saved its state, so
    the next one takes the same moments again. Kept, its lines would count as all that pass had to log."""
    log_path = persona_dir / LOG_FILENAME
    if not log_path.exists():
        return
    with file_lock(log_path), log_path.open("rb+") as fh:
        start: int | None = None  # where a batch begins that has not reached its last line
        offset = lines = 0
        for line in fh:
            try:
                row = json.loads(line)
            except (ValueError, RecursionError):
                row = None
            match row:
                case {"batch": [0, int() as total]} if total > 1:
                    start, lines = offset, 1
                case {"batch": [int() as place, int() as total]} if start is not None and place == lines < total - 1:
                    lines += 1
                case None if not line.endswith(b"\n"):
                    pass  # as far as the write got
                case _:
                    start = None  # the batch is whole, or this line belongs to none
            offset += len(line)
        if start is not None:
            _LOG.warning("arcs.log.jsonl ends in a write that was cut short: taking its %d whole lines off", lines)
            fh.truncate(start)
            fh.flush()
            os.fsync(fh.fileno())


def load_or_recover(persona_dir: Path) -> ArcsState:
    """Load arcs_state.json, falling back to JSONL log replay on miss/corrupt.

    Per spec §3 recovery model:
      1. If state.json exists, the log holds no more events than the state
         counted (a state without a count: none newer than last_pass_ts_iso,
         #955) AND the log is not ahead of the state, load as-is.
      2. Otherwise, replay arcs.log.jsonl from beginning to reconstruct state.
      3. Empty dir → fresh empty ArcsState.

    The log is ahead (#676 D22) when it holds an open arc the state lacks, or
    shows closed an arc the state holds open: a pass appended events and then
    failed before its save. The time check alone misses that, because a seed
    event carries its moment's time, not the pass's. An open arc the log does not
    know (an emptied log) is kept, and a closed arc missing from the state (past
    the recently_closed cap) never forces a replay.
    """
    state_path = persona_dir / STATE_FILENAME
    log_path = persona_dir / LOG_FILENAME

    loaded_state: ArcsState | None = None
    # CONTENT: an unreadable file raises (as it always did); a missing or corrupt one falls through to the replay.
    raw = read_json(state_path, default=lambda: None, recover=Recovery.CONTENT, expect=dict)
    if raw is not None:
        try:
            loaded_state = ArcsState(
                open={arc_id: _arc_from_dict(d) for arc_id, d in raw.get("open", {}).items()},
                recently_closed=[_arc_from_dict(d) for d in raw.get("recently_closed", [])],
                last_pass_ts_iso=raw.get("last_pass_ts_iso"),
                anchor_cursor_iso=cursor if isinstance(cursor := raw.get("anchor_cursor_iso"), str) else None,
            )
        except (KeyError, TypeError):
            loaded_state = None

    if loaded_state is not None:
        if not log_path.exists():
            return loaded_state
        scan = _scan_log(log_path)
        ahead = (scan.opened - scan.closed) - loaded_state.open.keys() or scan.closed & loaded_state.open.keys()
        held = raw.get("log_events")  # None: saved by a brain that did not count, so only the times can tell
        if not ahead and not (scan.events > held if isinstance(held, int) else _newer(scan, loaded_state)):
            cursor_at = _parse_ts(loaded_state.anchor_cursor_iso)
            if cursor_at is not None and cursor_at > datetime.now(UTC):
                # A clock that ran ahead set it, and every moment up to then would be skipped (#955).
                loaded_state.anchor_cursor_iso = _replay_from_log(log_path).anchor_cursor_iso or loaded_state.anchor_cursor_iso
            return loaded_state

    if not log_path.exists():
        # No state + no log → fresh empty state
        return ArcsState()

    return _replay_from_log(log_path)


def _log_newer_than_state(log_path: Path, state: ArcsState) -> bool:
    """True iff the JSONL log's newest event is newer than state.last_pass_ts_iso.

    Conservative: if the state has no last_pass_ts_iso or any event has no
    ts_iso, treat as stale (force replay).
    """
    return log_path.exists() and _newer(_scan_log(log_path), state)


@dataclass(frozen=True)
class _LogScan:
    """What one read of arcs.log.jsonl says: its newest event time (as text) and which arcs it opened and closed."""

    newest_ts_iso: str | None
    opened: frozenset[str]
    closed: frozenset[str]
    events: int = 0


def _scan_log(log_path: Path) -> _LogScan:
    newest: str | None = None
    now = datetime.now(UTC)
    ids: dict[str, set[str]] = {"arc_opened": set(), "arc_closed": set()}
    events = 0
    for event in iter_jsonl(log_path, recover=Recovery.RAISE):
        events += 1
        ts = event.get("ts_iso")
        # A time later than now came from a clock that ran ahead; counting it would rebuild the state on every load.
        ahead = (at := _parse_ts(ts)) is not None and at > now
        if isinstance(ts, str) and not ahead and (newest is None or ts > newest):
            newest = ts
        kind, arc_id = event.get("event"), event.get("arc_id")
        if isinstance(kind, str) and kind in ids and isinstance(arc_id, str):
            ids[kind].add(arc_id)
    return _LogScan(newest, frozenset(ids["arc_opened"]), frozenset(ids["arc_closed"]), events)


def _newer(scan: _LogScan, state: ArcsState) -> bool:
    if state.last_pass_ts_iso is None:
        return True
    return scan.newest_ts_iso is not None and scan.newest_ts_iso > state.last_pass_ts_iso


def _close_weight(event: dict[str, Any]) -> tuple[float, tuple[str, float] | None]:
    """The weight an `arc_closed` event carries (#676 D22), or 0.0 / None where it is absent (an event written before
    the fields existed) or damaged."""
    weight = event.get("max_member_emotion_normalised")
    match event.get("dominant_non_grief_emotion"):
        case [str() as name, int() | float() as value]:
            dominant: tuple[str, float] | None = (name, float(value))
        case _:
            dominant = None
    return (float(weight) if isinstance(weight, (int, float)) else 0.0), dominant


def _replay_from_log(log_path: Path) -> ArcsState:
    """Reconstruct ArcsState by replaying arcs.log.jsonl event-by-event.

    Idempotent across event types. Sets replayed=True so the frontend
    recovery banner can fire on next persona-state read. The cursor becomes the
    latest event time (#676 D19), compared as parsed times because the events mix
    `Z` and `+00:00`; None when no event time parses, so the next pass is a cutover.
    """
    state = ArcsState(replayed=True)
    newest: datetime | None = None
    now = datetime.now(UTC)  # a later event time came from a clock that ran ahead: a cursor there would skip real moments

    for event in iter_jsonl(log_path, recover=Recovery.RAISE):
        at = _parse_ts(event.get("ts_iso"))
        if at is not None and at <= now and (newest is None or at > newest):
            newest = at
            state.anchor_cursor_iso = event["ts_iso"]
        kind = event.get("event")
        arc_id = event.get("arc_id")
        if kind == "arc_opened" and isinstance(arc_id, str):
            # An arc opens with exactly its seeds. Taken from this event, not only from the member_added events after
            # it: a pass that died between them would leave an arc with no members, closed at once as all lost.
            logged = event.get("seed_memory_ids")
            seed_ids = tuple(dict.fromkeys(i for i in logged if isinstance(i, str))) if isinstance(logged, list) else ()
            seeds = tuple(
                ArcMember(sid, event.get("ts_iso", ""), float(event.get("lived_age_hours", 0.0)), 0.0) for sid in seed_ids
            )
            state.open[arc_id] = Arc(
                id=arc_id,
                state="open",
                seed_anchor_type=event.get("seed_anchor_type", "dream"),
                seed_anchor_ref=event.get("seed_anchor_ref", ""),
                seed_memory_ids=seed_ids,
                title=event.get("title", ""),
                opened_at_iso=event.get("ts_iso", ""),
                lived_age_at_open=float(event.get("lived_age_hours", 0.0)),
                last_extended_at_iso=event.get("ts_iso", ""),
                closed_at_iso=None,
                lived_age_at_close=None,
                members=seeds,
                max_member_emotion_normalised=0.0,
                dominant_non_grief_emotion=None,
            )
        elif kind == "member_added" and isinstance(arc_id, str) and arc_id in state.open:
            arc = state.open[arc_id]
            member_id = event.get("memory_id", "")
            # Idempotent — skip if already a member.
            if any(m.memory_id == member_id for m in arc.members):
                continue
            new_member = ArcMember(
                memory_id=member_id,
                joined_at_iso=event.get("ts_iso", ""),
                lived_age_at_join=float(event.get("lived_age_hours", 0.0)),
                salience_at_join=float(event.get("salience_at_join", 0.0)),
            )
            state.open[arc_id] = _arc_with_member(arc, new_member, event.get("ts_iso", ""))
        elif kind == "member_evicted" and isinstance(arc_id, str) and arc_id in state.open:
            arc = state.open[arc_id]
            evicted_id = event.get("memory_id", "")
            new_members = tuple(m for m in arc.members if m.memory_id != evicted_id)
            state.open[arc_id] = _arc_replace_members(arc, new_members)
        elif kind == "arc_closed" and isinstance(arc_id, str) and arc_id in state.open:
            arc = state.open.pop(arc_id)
            # The event carries the weight the arc closed with, so the grief block still
            # ranks a rebuilt arc. An open arc's weight is not in the log: the next
            # pass recomputes it (#676 D9).
            weight, dominant = _close_weight(event)
            closed = Arc(
                id=arc.id,
                state="closed",
                seed_anchor_type=arc.seed_anchor_type,
                seed_anchor_ref=arc.seed_anchor_ref,
                seed_memory_ids=arc.seed_memory_ids,
                title=arc.title,
                opened_at_iso=arc.opened_at_iso,
                lived_age_at_open=arc.lived_age_at_open,
                last_extended_at_iso=arc.last_extended_at_iso,
                closed_at_iso=event.get("ts_iso"),
                lived_age_at_close=float(event.get("lived_age_hours", 0.0)),
                members=arc.members,
                max_member_emotion_normalised=weight,
                dominant_non_grief_emotion=dominant,
                had_loss=event.get("had_loss") is True,
            )
            state.recently_closed.append(closed)

    # Cap recently_closed at RECENTLY_CLOSED_CAP after replay.
    if len(state.recently_closed) > RECENTLY_CLOSED_CAP:
        state.recently_closed = state.recently_closed[-RECENTLY_CLOSED_CAP:]
    return state


def _arc_with_member(arc: Arc, member: ArcMember, ts_iso: str) -> Arc:
    return Arc(
        id=arc.id,
        state=arc.state,
        seed_anchor_type=arc.seed_anchor_type,
        seed_anchor_ref=arc.seed_anchor_ref,
        seed_memory_ids=arc.seed_memory_ids,
        title=arc.title,
        opened_at_iso=arc.opened_at_iso,
        lived_age_at_open=arc.lived_age_at_open,
        last_extended_at_iso=ts_iso or arc.last_extended_at_iso,
        closed_at_iso=arc.closed_at_iso,
        lived_age_at_close=arc.lived_age_at_close,
        members=arc.members + (member,),
        max_member_emotion_normalised=arc.max_member_emotion_normalised,
        dominant_non_grief_emotion=arc.dominant_non_grief_emotion,
    )


def _arc_replace_members(arc: Arc, members: tuple[ArcMember, ...]) -> Arc:
    return Arc(
        id=arc.id,
        state=arc.state,
        seed_anchor_type=arc.seed_anchor_type,
        seed_anchor_ref=arc.seed_anchor_ref,
        seed_memory_ids=arc.seed_memory_ids,
        title=arc.title,
        opened_at_iso=arc.opened_at_iso,
        lived_age_at_open=arc.lived_age_at_open,
        last_extended_at_iso=arc.last_extended_at_iso,
        closed_at_iso=arc.closed_at_iso,
        lived_age_at_close=arc.lived_age_at_close,
        members=members,
        max_member_emotion_normalised=arc.max_member_emotion_normalised,
        dominant_non_grief_emotion=arc.dominant_non_grief_emotion,
    )
