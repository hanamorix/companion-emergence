"""ArcsState persistence + JSONL lifecycle log.

Two files in <persona_dir>:
  - arcs_state.json  — current open + recently_closed (snapshot)
  - arcs.log.jsonl   — append-only lifecycle events (source of truth on recovery)

Recovery model (spec §3): if state.json is corrupt or staler than the
newest log event, replay arcs.log.jsonl from beginning to rebuild state.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields, replace
from pathlib import Path
from typing import Any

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
    """

    open: dict[str, Arc] = field(default_factory=dict)
    recently_closed: list[Arc] = field(default_factory=list)
    last_pass_ts_iso: str | None = None
    replayed: bool = False
    extra: dict = field(default_factory=dict)  # saved names this app does not know, written back as read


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
    }


def _figures(d: dict[str, Any]) -> tuple[float, tuple[str, float] | None]:
    """``(max_member_emotion_normalised, dominant_non_grief_emotion)`` of a saved arc or of its ``arc_closed`` event."""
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
        extra=_extra(d, _ARC_KEYS),
    )


def _empty_document() -> dict[str, Any]:
    return {"open": {}, "recently_closed": [], "last_pass_ts_iso": None}


def _check_pass_ts(value: object) -> None:
    if value is not None and not isinstance(value, str):
        raise TypeError("a time as text, or null")


# One entry per arc, by its id (#838 3.13, 3.16). A repair writes the last pass as null, which forces the replay of the log at
# every load until a pass has saved again (3.8: the log is newer than any backup).
_ENTRIES = Parts(
    {
        "open": Members(_arc_from_dict),
        "recently_closed": Items(_arc_from_dict, name=lambda d: d["id"]),
        "last_pass_ts_iso": Value(_check_pass_ts, written=(str, type(None)), default=lambda: None),
    },
    unset="last_pass_ts_iso",
)


def append_event(persona_dir: Path, event: dict[str, Any]) -> None:
    """Append one lifecycle event to arcs.log.jsonl with file_lock + fsync.

    Mirrors the brain.growth.arc_storage.append_removed_arc precedent —
    file_lock for cross-process safety, fsync for durability.
    """
    append_jsonl(persona_dir / LOG_FILENAME, clamp_nonfinite(event, where=f"arc log event {event.get('event')}"), fsync=True)  # replay float()s these


def load_or_recover(persona_dir: Path) -> ArcsState:
    """Load arcs_state.json, replaying the JSONL log when it is newer.

    Per spec §3 recovery model:
      1. A damaged snapshot is first repaired entry by entry (#838 3.8).
      2. If last_pass_ts_iso is newer than the newest log event, or there is no
         log, load as-is.
      3. Otherwise, replay arcs.log.jsonl from beginning to reconstruct state.
      4. Empty dir → fresh empty ArcsState.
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
        extra={k: v for k, v in raw.items() if k not in _empty_document()},
    )

    if not _log_newer_than_state(log_path, loaded, persona_dir=persona_dir):
        return loaded

    return _replay_from_log(log_path, loaded, persona_dir=persona_dir)


def _log_newer_than_state(log_path: Path, state: ArcsState, *, persona_dir: Path | None = None) -> bool:
    """True iff the JSONL log's newest event is newer than state.last_pass_ts_iso.

    Conservative: if the state has no last_pass_ts_iso or any event has no
    ts_iso, treat as stale (force replay).
    """
    if not log_path.exists():
        return False
    if state.last_pass_ts_iso is None:
        return True
    state_ts = state.last_pass_ts_iso
    newest_event_ts: str | None = None
    for event in iter_jsonl(log_path, recover=Recovery.RAISE, persona_dir=persona_dir):
        ts = event.get("ts_iso")
        if isinstance(ts, str) and (newest_event_ts is None or ts > newest_event_ts):
            newest_event_ts = ts
    if newest_event_ts is None:
        return False
    return newest_event_ts > state_ts


def _replay_from_log(log_path: Path, snapshot: ArcsState | None = None, *, persona_dir: Path | None = None) -> ArcsState:
    """Reconstruct ArcsState by replaying arcs.log.jsonl event-by-event.

    Idempotent across event types. Sets replayed=True so the frontend
    recovery banner can fire on next persona-state read. ``snapshot`` (the
    saved state) gives the two figures of a closed arc whose event has none,
    and keeps an arc the log no longer has.
    """
    snapshot = ArcsState() if snapshot is None else snapshot
    state = ArcsState(replayed=True, extra=snapshot.extra)
    seen: set[str] = set()
    no_figures: set[str] = set()

    for event in iter_jsonl(log_path, recover=Recovery.RAISE, persona_dir=persona_dir):
        kind = event.get("event")
        arc_id = event.get("arc_id")
        if isinstance(arc_id, str):
            seen.add(arc_id)
        if kind == "arc_opened" and isinstance(arc_id, str):
            state.open[arc_id] = Arc(
                id=arc_id,
                state="open",
                seed_anchor_type=event.get("seed_anchor_type", "dream"),
                seed_anchor_ref=event.get("seed_anchor_ref", ""),
                seed_memory_ids=tuple(event.get("seed_memory_ids", [])),
                title=event.get("title", ""),
                opened_at_iso=event.get("ts_iso", ""),
                lived_age_at_open=float(event.get("lived_age_hours", 0.0)),
                last_extended_at_iso=event.get("ts_iso", ""),
                closed_at_iso=None,
                lived_age_at_close=None,
                members=(),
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
            # The event records the two figures run_pass works out at close time; an event of an older version has
            # none, and they are then carried over from the snapshot below.
            if "max_member_emotion_normalised" not in event:
                no_figures.add(arc_id)
            max_emotion, dominant = _figures(event)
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
                max_member_emotion_normalised=max_emotion,
                dominant_non_grief_emotion=dominant,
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
