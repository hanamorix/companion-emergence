"""ArcsState persistence + JSONL lifecycle log.

Two files in <persona_dir>:
  - arcs_state.json  — current open + recently_closed (snapshot)
  - arcs.log.jsonl   — append-only lifecycle events (source of truth on recovery)

Recovery model (spec §3): a damaged state.json is repaired entry by entry
(#838 3.8); one that lacks events arcs.log.jsonl holds is rebuilt by replaying
it from the beginning.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field, fields, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from brain.felt_time.anchors import _parse_ts
from brain.felt_time.state import _finite_number
from brain.health.entries import Items, Members, Parts, Value
from brain.health.json_io import Recovery, append_jsonl, iter_jsonl, read_json, write_json
from brain.narrative_memory.arc import Arc, ArcMember
from brain.utils.finite import clamp_nonfinite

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

    anchor_cursor_iso is the time of the last moment a pass read (#676 D4,
    #955), at first the cutover: a pass takes only moments after it. None:
    no pass has taken moments yet, so the next one only sets it (the cutover,
    D2). A field of its own because last_pass_ts_iso also moves on a pass that
    took none.
    """

    open: dict[str, Arc] = field(default_factory=dict)
    recently_closed: list[Arc] = field(default_factory=list)
    last_pass_ts_iso: str | None = None
    replayed: bool = False
    extra: dict = field(default_factory=dict)  # saved names this app does not know, written back as read
    anchor_cursor_iso: str | None = None


def save_state(persona_dir: Path, state: ArcsState) -> None:
    """Atomic JSON save of ArcsState via json_io.write_json (.bak rotation).

    Arc + ArcMember dataclasses serialise via _arc_to_dict; tuples become
    lists in JSON, deserialised back to tuples on load.
    """
    payload = {
        **state.extra,
        "open": {arc_id: _arc_to_dict(arc) for arc_id, arc in state.open.items()},
        "recently_closed": [_arc_to_dict(arc) for arc in state.recently_closed],
        "last_pass_ts_iso": state.last_pass_ts_iso,
        "anchor_cursor_iso": state.anchor_cursor_iso,
        # How much of the log this state holds. A clock can run ahead, a count cannot (#955).
        "log_events": _scan_log(persona_dir / LOG_FILENAME, persona_dir=persona_dir).events,
    }
    write_json(persona_dir / STATE_FILENAME, payload, backups=3, persona_dir=persona_dir)


def _arc_to_dict(arc: Arc) -> dict[str, Any]:
    return {
        **dict(arc.extra),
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
                **dict(m.extra),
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


def _figures(d: dict[str, Any]) -> tuple[float, tuple[str, float] | None]:
    """``(max_member_emotion_normalised, dominant_non_grief_emotion)`` of a saved arc."""
    raw_dom = d.get("dominant_non_grief_emotion")
    dom: tuple[str, float] | None = None
    if raw_dom and len(raw_dom) == 2:
        dom = (str(raw_dom[0]), float(raw_dom[1]))
    return float(d.get("max_member_emotion_normalised") or 0.0), dom


def _extra(d: dict[str, Any], known: frozenset[str]) -> tuple[tuple[str, object], ...]:
    return tuple((k, v) for k, v in d.items() if k not in known)


_ARC_KEYS = frozenset(f.name for f in fields(Arc)) - {"extra"}
_MEMBER_KEYS = frozenset(f.name for f in fields(ArcMember)) - {"extra"}


def _arc_from_dict(d: dict[str, Any]) -> Arc:
    max_emotion, dom = _figures(d)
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
                extra=_extra(m, _MEMBER_KEYS),
            )
            for m in d.get("members", [])
        ),
        max_member_emotion_normalised=max_emotion,
        dominant_non_grief_emotion=dom,
        had_loss=d.get("had_loss") is True,
        extra=_extra(d, _ARC_KEYS),
    )


def _empty_document() -> dict[str, Any]:
    return {"open": {}, "recently_closed": [], "last_pass_ts_iso": None}


def _check_pass_ts(value: object) -> None:
    if value is not None and not isinstance(value, str):
        raise TypeError("a time as text, or null")


# One entry per arc, by its id (#838 3.13, 3.16). A repair writes the last pass as null, which forces the replay of the log at
# every load until a pass has saved again (3.8: the log is newer than any backup). The cursor is not `always`: a version
# before #676 did not write it, so a file without it is not damaged for that.
_ENTRIES = Parts(
    {
        "open": Members(_arc_from_dict),
        "recently_closed": Items(_arc_from_dict, name=lambda d: d["id"]),
        "last_pass_ts_iso": Value(_check_pass_ts, written=(str, type(None)), default=lambda: None),
        "anchor_cursor_iso": Value(_check_pass_ts, written=(str, type(None)), always=False),
    },
    unset="last_pass_ts_iso",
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


def load_or_recover(persona_dir: Path) -> ArcsState:
    """Load arcs_state.json, replaying the JSONL log when it is newer.

    Per spec §3 recovery model:
      1. A damaged snapshot is first repaired entry by entry (#838 3.8).
      2. If there is no log, or the log holds no more events than the state
         counted (a state without a count, or just repaired: none newer than
         last_pass_ts_iso, #955) AND the log is not ahead of the state, load
         as-is.
      3. Otherwise, replay arcs.log.jsonl from beginning to reconstruct state.
      4. Empty dir → fresh empty ArcsState.

    The log is ahead (#676 D22) when it holds an open arc the state lacks, or
    shows closed an arc the state holds open: a pass appended events and then
    failed before its save. The time check alone misses that, because a seed
    event carries its moment's time, not the pass's. An open arc the log does not
    know (an emptied log) is kept, and a closed arc missing from the state (past
    the recently_closed cap) never forces a replay. Nor does an arc the state holds
    closed whose close line the log has lost: a replay would open it again.
    Accepted (issue 1023): a replay forced for another reason still opens such an arc, and past
    the cap the state no longer holds it, so it forces one.
    """
    log_path = persona_dir / LOG_FILENAME

    # CONTENT: an unreadable file raises; a damaged one is repaired; a missing one is the empty state.
    raw = read_json(
        persona_dir / STATE_FILENAME,
        default=_empty_document,
        recover=Recovery.CONTENT,
        entries=_ENTRIES,
        persona_dir=persona_dir,
    )
    loaded = ArcsState(
        open={arc_id: _arc_from_dict(d) for arc_id, d in raw.get("open", {}).items()},
        recently_closed=[_arc_from_dict(d) for d in raw.get("recently_closed", [])],
        last_pass_ts_iso=raw.get("last_pass_ts_iso"),
        anchor_cursor_iso=raw.get("anchor_cursor_iso"),
        extra={k: v for k, v in raw.items() if k not in _ENTRIES.parts},
    )

    if not log_path.exists():
        return loaded
    scan = _scan_log(log_path, persona_dir=persona_dir)
    lacks = (scan.opened - scan.closed) - loaded.open.keys() - {arc.id for arc in loaded.recently_closed}
    ahead = lacks or scan.closed & loaded.open.keys()
    held = raw.get("log_events")  # None: saved by a brain that did not count, so only the times can tell
    # A repair writes the last pass as null, which forces the replay whatever was counted.
    counted = isinstance(held, int) and loaded.last_pass_ts_iso is not None
    if not ahead and not (scan.events > held if counted else _newer(scan, loaded)):
        return loaded

    return _replay_from_log(log_path, loaded, persona_dir=persona_dir)


def _log_newer_than_state(log_path: Path, state: ArcsState, *, persona_dir: Path | None = None) -> bool:
    """True iff the JSONL log's newest event is newer than state.last_pass_ts_iso.

    Conservative: if the state has no last_pass_ts_iso or any event has no
    ts_iso, treat as stale (force replay).
    """
    return log_path.exists() and _newer(_scan_log(log_path, persona_dir=persona_dir), state)


@dataclass(frozen=True)
class _LogScan:
    """What one read of arcs.log.jsonl says: its newest event time (as text) and which arcs it opened and closed."""

    newest_ts_iso: str | None
    opened: frozenset[str]
    closed: frozenset[str]
    events: int = 0


def whole_events(log_path: Path, *, persona_dir: Path | None = None) -> Iterator[dict[str, Any]]:
    """The log's events without a batch whose last line is missing (#955): the pass that wrote it failed before its save,
    so the next one takes the same moments again and logs them whole.

    Accepted edge (P4): a last line that was written and is damaged later counts as missing, so its batch is not replayed."""
    batch: list[dict[str, Any]] = []
    for event in map(_readable, iter_jsonl(log_path, recover=Recovery.RAISE, persona_dir=persona_dir)):
        match event.get("batch"):
            case [int() as place, int() as total]:
                if batch and place <= batch[-1]["batch"][0]:
                    batch = []  # the lines before this one were cut short
                batch.append(event)
                if place == total - 1:
                    yield from batch
                    batch = []
            case _:
                batch = []
                yield event


def _readable(event: dict[str, Any]) -> dict[str, Any]:
    """Remove a field of the wrong kind, so a reader takes it as missing. The close line's two figures stay: the replay
    takes their absence for an old event."""
    for name in ("lived_age_hours", "salience_at_join"):
        if name in event and _finite_number(event[name]) is None:
            del event[name]
    for name, kind in (("ts_iso", str), ("title", str), ("seed_memory_ids", list)):
        if name in event and not isinstance(event[name], kind):
            del event[name]
    if not isinstance(event.get("memory_id", ""), str):
        event.pop("event", None)  # no reader takes the line, and it still counts
    return event


def _scan_log(log_path: Path, *, persona_dir: Path | None = None) -> _LogScan:
    newest: str | None = None
    now = datetime.now(UTC)
    ids: dict[str, set[str]] = {"arc_opened": set(), "arc_closed": set()}
    events = 0
    for event in whole_events(log_path, persona_dir=persona_dir):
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
    weight = _finite_number(event.get("max_member_emotion_normalised"))
    match event.get("dominant_non_grief_emotion"):
        case [str() as name, value] if (number := _finite_number(value)) is not None:
            dominant: tuple[str, float] | None = (name, number)
        case _:
            dominant = None
    return (0.0 if weight is None else weight), dominant


def _replay_from_log(log_path: Path, snapshot: ArcsState | None = None, *, persona_dir: Path | None = None) -> ArcsState:
    """Reconstruct ArcsState by replaying arcs.log.jsonl event-by-event.

    Idempotent across event types. Sets replayed=True so the frontend
    recovery banner can fire on next persona-state read. The cursor becomes the
    latest event time (#676 D19), compared as parsed times because the events mix
    `Z` and `+00:00`; None when no event time parses, so the next pass is a cutover.
    ``snapshot`` (the saved state) gives the two figures of a closed arc whose
    event has none, and keeps an arc the log no longer has.
    """
    snapshot = ArcsState() if snapshot is None else snapshot
    state = ArcsState(replayed=True, extra=snapshot.extra)
    seen: set[str] = set()
    no_figures: set[str] = set()
    newest: datetime | None = None
    now = datetime.now(UTC)  # a later event time came from a clock that ran ahead: a cursor there would skip real moments

    for event in whole_events(log_path, persona_dir=persona_dir):
        at = _parse_ts(event.get("ts_iso"))
        if at is not None and at <= now and (newest is None or at > newest):
            newest = at
            state.anchor_cursor_iso = event["ts_iso"]
        kind = event.get("event")
        arc_id = event.get("arc_id")
        if isinstance(arc_id, str):
            seen.add(arc_id)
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
            # The event carries the weight the arc closed with, so the grief block still ranks a rebuilt arc; an event of
            # an older version has none, and it is then carried over from the snapshot below. An open arc's weight is not
            # in the log: the next pass recomputes it (#676 D9).
            if "max_member_emotion_normalised" not in event:
                no_figures.add(arc_id)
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

    held = {arc.id: arc for arc in (*snapshot.open.values(), *snapshot.recently_closed)}
    for index, arc in enumerate(state.recently_closed):
        old = held.get(arc.id)
        if old is not None and arc.id in no_figures:
            state.recently_closed[index] = replace(
                arc,
                max_member_emotion_normalised=old.max_member_emotion_normalised,
                dominant_non_grief_emotion=old.dominant_non_grief_emotion,
            )
    state.open = {arc_id: _with_unknown_names(arc, held.get(arc_id)) for arc_id, arc in state.open.items()}
    state.recently_closed = [_with_unknown_names(arc, held.get(arc.id)) for arc in state.recently_closed]
    for arc_id, arc in snapshot.open.items():
        if arc_id not in seen:
            state.open[arc_id] = arc
    gone = [arc for arc in snapshot.recently_closed if arc.id not in seen]
    if gone:
        state.recently_closed = sorted([*state.recently_closed, *gone], key=lambda a: a.closed_at_iso or "")

    # Cap recently_closed at RECENTLY_CLOSED_CAP after replay.
    if len(state.recently_closed) > RECENTLY_CLOSED_CAP:
        state.recently_closed = state.recently_closed[-RECENTLY_CLOSED_CAP:]
    return state


def _with_unknown_names(arc: Arc, held: Arc | None) -> Arc:
    """A replayed arc with the names the app does not know that the snapshot holds for it: the log has none of them."""
    if held is None:
        return arc
    members = {m.memory_id: m.extra for m in held.members}
    return replace(arc, extra=held.extra, members=tuple(replace(m, extra=members.get(m.memory_id, ())) for m in arc.members))


def _arc_with_member(arc: Arc, member: ArcMember, ts_iso: str) -> Arc:
    return replace(arc, last_extended_at_iso=ts_iso or arc.last_extended_at_iso, members=arc.members + (member,))


def _arc_replace_members(arc: Arc, members: tuple[ArcMember, ...]) -> Arc:
    return replace(arc, members=members)
