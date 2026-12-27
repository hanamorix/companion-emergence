"""brain.narrative_memory — anchor-seeded narrative arcs over memory.

Third member of the Memory & time cluster (Tier 1 #1). Public surface:
    run_pass(persona_dir, *, event_bus, ...) — ArcUpdatePass orchestrator

Inherits substrate from felt-time (FeltTimeState anchors + lived_age) and
forgetting (soul-linked ids + salience.score). Its spec (the 2026-05-19
narrative-memory design) was never committed and is lost (#797).
"""

from __future__ import annotations

import hashlib
import logging
import math
import sqlite3
import time
import uuid
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

from brain import dev_constants
from brain.felt_time.anchors import _parse_ts
from brain.narrative_memory.arc import Arc, ArcMember
from brain.narrative_memory.membership import HebbianView, is_candidate
from brain.narrative_memory.policy import arc_title, arc_to_extend, should_close
from brain.narrative_memory.state import (
    RECENTLY_CLOSED_CAP,
    append_event,
    append_events,
    load_or_recover,
    save_state,
)
from brain.utils.sqlite_open import DamagedTextError

_LOG = logging.getLogger(__name__)


class _MomentLike(Protocol):
    """A felt-time dream, growth or soul moment with the memories its log row names. `label` is raw: the pass cuts it."""

    type: str
    ref: str
    label: str
    ts_iso: str
    seed_memory_ids: tuple[str, ...]


class _MemoryLike(Protocol):
    id: str
    created_at_iso: str


def _now_iso() -> str:
    return datetime.now(UTC).isoformat()


def _make_arc_id(seed_anchor_ref: str, ts_iso: str) -> str:
    # arc_<YYYYMMDD>_<8hex>
    yyyymmdd = ts_iso[:10].replace("-", "") if len(ts_iso) >= 10 else "00000000"
    digest = hashlib.sha256(f"{seed_anchor_ref}:{ts_iso}:{uuid.uuid4()}".encode()).hexdigest()[:8]
    return f"arc_{yyyymmdd}_{digest}"


def run_pass(
    persona_dir: Path,
    *,
    event_bus: Any,
    anchor_sweep: Callable[[Path, str | None], list[_MomentLike]],
    candidate_pool: Callable[..., list[_MemoryLike]],
    salience_score: Callable[..., float],
    is_exempt: Callable[[_MemoryLike], bool],
    hebbian: HebbianView,
    felt_time_state: Any,
    store_available: bool = True,
) -> dict[str, int | float]:
    """Run one arc-update pass. Returns aggregate counts for telemetry.

    Per spec §5:
      1. Load state from disk
      2. Anchor sweep — open new arcs / extend existing arcs
      3. Candidate sweep — apply is_candidate against each open arc
      4. Member-cap enforcement — past MAX_ARC_MEMBERS evict related memories first, a moment's own last
      5. Close sweep — staleness + all-members-lost
      6. Persist state.json + publish event_bus aggregate

    Args are injected so the orchestrator stays unit-testable without the
    full supervisor stack — the supervisor wrapper (Phase 8) wires up the
    real anchor extraction, salience scoring, exemption check, and stores.
    """
    t0 = time.monotonic()
    state = load_or_recover(persona_dir)

    counts: dict[str, int] = {"opened": 0, "extended": 0, "closed": 0, "evicted": 0}
    seedless = untitled = 0  # moments that name no memory; moments with no label that no open arc took
    lived_age_now = getattr(felt_time_state, "lived_age_hours", None)
    if isinstance(lived_age_now, float) and not math.isfinite(lived_age_now):
        # A NaN/Infinity lived age (from the felt-time state, which is not ours to change) is unknown, exactly like
        # a missing one: every use below already handles None, and the strict state save would raise on it.
        _LOG.warning("narrative_memory: felt-time lived age is not finite (%r); treating it as unknown", lived_age_now)
        lived_age_now = None
    # Arcs opened or extended in THIS pass — staleness check skips them
    # so a freshly-touched arc can't close in the same tick.
    touched_arc_ids: set[str] = set()

    # --- Moment sweep (#676 D2, D4) ---
    sweep_time = _now_iso()
    cursor = _parse_ts(state.anchor_cursor_iso)
    moments: list[_MomentLike] = []
    if cursor is None:  # no pass has taken moments yet: what is already logged is history, not news
        cursor_move = "cutover"
    elif lived_age_now is None:  # nothing to stamp an arc with; the moments wait for a pass that knows her age
        cursor_move = "held"
    else:
        cursor_move = "moved"
        timed = [(_parse_ts(m.ts_iso), m) for m in anchor_sweep(persona_dir, state.anchor_cursor_iso)]
        # One dated later than this pass (a clock ran ahead) waits: taken now, it would stay after the cursor.
        until = _parse_ts(sweep_time)
        fresh = [(at, m) for at, m in timed if at is not None and cursor < at <= until]
        moments = [m for _, m in sorted(fresh, key=lambda pair: pair[0])]
    if cursor_move == "cutover":
        state.anchor_cursor_iso = sweep_time
    elif moments:  # the last moment read, not this pass's time: a clock that runs ahead must not skip what follows (#955)
        state.anchor_cursor_iso = moments[-1].ts_iso

    # What this pass opens, adds and evicts, logged in one write before anything grieves or closes (#676 D27). Several
    # moments can share one time, so a rebuilt cursor cannot tell which of them a half-written log had taken.
    events: list[dict[str, Any]] = []

    for anchor in moments:
        if not anchor.seed_memory_ids:
            seedless += 1
            continue

        anchor_age = lived_age_now
        title = arc_title(anchor.label)
        target_arc_id = arc_to_extend(tuple(anchor.seed_memory_ids), title, open_arcs=state.open)
        if target_arc_id is None and not title:
            untitled += 1
        elif target_arc_id is None:
            arc_id = _make_arc_id(anchor.ref, anchor.ts_iso)
            # A moment's own memories are never scored: 0.0 marks them, and the member cap evicts them last (#952).
            seed_members: list[ArcMember] = []
            for sid in anchor.seed_memory_ids:
                seed_members.append(
                    ArcMember(
                        memory_id=sid,
                        joined_at_iso=anchor.ts_iso,
                        lived_age_at_join=anchor_age,
                        salience_at_join=0.0,
                    )
                )
            new_arc = Arc(
                id=arc_id,
                state="open",
                seed_anchor_type=anchor.type,
                seed_anchor_ref=anchor.ref,
                seed_memory_ids=tuple(anchor.seed_memory_ids),
                title=title,
                opened_at_iso=anchor.ts_iso,
                lived_age_at_open=anchor_age,
                last_extended_at_iso=anchor.ts_iso,
                closed_at_iso=None,
                lived_age_at_close=None,
                members=tuple(seed_members),
            )
            state.open[arc_id] = new_arc
            touched_arc_ids.add(arc_id)
            events.append(
                {
                    "event": "arc_opened",
                    "arc_id": arc_id,
                    "seed_anchor_type": anchor.type,
                    "seed_anchor_ref": anchor.ref,
                    "seed_memory_ids": list(anchor.seed_memory_ids),
                    "title": title,
                    "ts_iso": anchor.ts_iso,
                    "lived_age_hours": anchor_age,
                },
            )
            for sm in seed_members:
                events.append(
                    {
                        "event": "member_added",
                        "arc_id": arc_id,
                        "memory_id": sm.memory_id,
                        "ts_iso": anchor.ts_iso,
                        "lived_age_hours": anchor_age,
                        "salience_at_join": sm.salience_at_join,
                        "via": "seed",
                    },
                )
            counts["opened"] += 1
        else:
            arc = state.open[target_arc_id]
            existing_ids = {m.memory_id for m in arc.members}
            new_members = list(arc.members)
            extended_now = False
            for sid in anchor.seed_memory_ids:
                if sid in existing_ids:
                    continue
                new_member = ArcMember(
                    memory_id=sid,
                    joined_at_iso=anchor.ts_iso,
                    lived_age_at_join=anchor_age,
                    salience_at_join=0.0,
                )
                new_members.append(new_member)
                existing_ids.add(sid)
                extended_now = True
                events.append(
                    {
                        "event": "member_added",
                        "arc_id": target_arc_id,
                        "memory_id": sid,
                        "ts_iso": anchor.ts_iso,
                        "lived_age_hours": anchor_age,
                        "salience_at_join": 0.0,
                        "via": "seed",
                    },
                )
            if extended_now:
                state.open[target_arc_id] = _replace(
                    arc,
                    members=tuple(new_members),
                    last_extended_at_iso=anchor.ts_iso,
                )
                touched_arc_ids.add(target_arc_id)
                counts["extended"] += 1

    # --- Candidate sweep ---
    for arc_id, arc in list(state.open.items()):
        for memory in candidate_pool(persona_dir, opened_at_iso=arc.opened_at_iso):
            if any(m.memory_id == memory.id for m in arc.members):
                continue
            if is_exempt(memory):
                continue
            if not is_candidate(memory, arc, hebbian=hebbian):
                continue
            sal = salience_score(memory, ctx=None)
            over = len(arc.members) - dev_constants.MAX_ARC_MEMBERS
            if over >= 0:
                # No room: it must outrank a related member that stays, or the cap below evicts one of them and the next
                # pass adds it again. Such an arc never closes (#952).
                related = sorted(m.salience_at_join for m in arc.members if m.salience_at_join > 0.0)
                if over >= len(related) or sal <= related[over]:
                    continue
            new_member = ArcMember(
                memory_id=memory.id,
                joined_at_iso=_now_iso(),
                lived_age_at_join=lived_age_now if lived_age_now is not None else 0.0,
                salience_at_join=sal,
            )
            arc = _replace(
                arc, members=arc.members + (new_member,), last_extended_at_iso=_now_iso()
            )
            state.open[arc_id] = arc
            touched_arc_ids.add(arc_id)
            events.append(
                {
                    "event": "member_added",
                    "arc_id": arc_id,
                    "memory_id": memory.id,
                    "ts_iso": new_member.joined_at_iso,
                    "lived_age_hours": new_member.lived_age_at_join,
                    "salience_at_join": sal,
                    "via": "hebbian",
                },
            )
            counts["extended"] += 1

    # --- Member-cap enforcement ---
    for arc_id, arc in list(state.open.items()):
        if len(arc.members) <= dev_constants.MAX_ARC_MEMBERS:
            continue
        # Related memories go first, the lowest salience before the rest; a moment's own memories (0.0) last, oldest first.
        sorted_members = sorted(arc.members, key=lambda m: m.salience_at_join or math.inf)
        evictions = len(arc.members) - dev_constants.MAX_ARC_MEMBERS
        evicted = sorted_members[:evictions]
        kept = sorted(sorted_members[evictions:], key=lambda m: m.joined_at_iso)
        for ev in evicted:
            events.append(
                {
                    "event": "member_evicted",
                    "arc_id": arc_id,
                    "memory_id": ev.memory_id,
                    "ts_iso": _now_iso(),
                    "reason": "max_members",
                },
            )
            counts["evicted"] += 1
        state.open[arc_id] = _replace(arc, members=tuple(kept))

    append_events(persona_dir, events)

    # --- Membership refresh: detect lost members in open arcs, fire grief touches ---
    # Per spec §6 Phase 9.2: when an arc member-id resolves to a graveyard entry
    # rather than a live memory, call handle_recall_touch with triggering_arc_id set
    # so the breadcrumb attributes the touch to both the lost memory and the open arc.
    db_path = persona_dir / "memories.db"
    store_for_grief = None
    if store_available and db_path.exists():
        from brain.memory.store import MemoryStore

        try:
            store_for_grief = MemoryStore(db_path)
        except Exception:  # noqa: BLE001
            _LOG.warning("narrative_memory: memories.db cannot be opened; no arc closes this pass", exc_info=True)

    # Read once: the file only grows, and every open arc is weighed below. None when it cannot be read.
    grave_by_id: dict[Any, dict] | None = None
    if store_for_grief is not None and state.open:
        try:
            from brain.forgetting import graveyard as _grave

            grave_entries = _grave.read_all(persona_dir)
            grave_by_id = {e.get("memory_id"): e for e in grave_entries if "memory_id" in e}
            if grave_by_id:
                for arc_id, arc in state.open.items():
                    lost_member_ids = []
                    for member in arc.members:
                        if member.memory_id in grave_by_id:
                            live = store_for_grief.get(member.memory_id, bump=False)  # a check, not a recall (#587)
                            if live is None:
                                lost_member_ids.append(member.memory_id)
                    if lost_member_ids:
                        try:
                            from brain import grief as _grief

                            _grief.handle_recall_touch(
                                touched_ids=sorted(lost_member_ids),
                                graveyard_entries=grave_entries,
                                persona_dir=persona_dir,
                                store=store_for_grief,
                                lived_age_hours_now=lived_age_now
                                if lived_age_now is not None
                                else 0.0,
                                triggering_arc_id=arc_id,
                            )
                        except Exception:  # noqa: BLE001
                            _LOG.exception(
                                "grief.handle_recall_touch (membership) failed for arc_id=%s",
                                arc_id,
                            )
        except Exception:  # noqa: BLE001
            _LOG.exception("narrative_memory membership refresh (grief) raised")

    # --- Close sweep ---
    try:
        from brain import grief as _grief

        # A close reads what its arc felt from the store and whether it lost a memory from the graveyard. Without either it
        # would never grieve (#676 D23, D25): wait a pass. The graveyard is only read when the store is open.
        for arc_id, arc in list(state.open.items()) if grave_by_id is not None else ():
            # Use lived_age_at_join of the most recent member as the "last extended" lived age
            last_ext_lived_age = max(
                (m.lived_age_at_join for m in arc.members), default=arc.lived_age_at_open
            )
            reason: str | None = None
            if not arc.members:
                reason = "all_members_lost"
            elif arc_id in touched_arc_ids:
                # Freshly opened/extended this pass — cannot be stale by definition.
                reason = None
            elif should_close(
                arc, lived_age_now=lived_age_now, last_extended_lived_age=last_ext_lived_age
            ):
                reason = "stale_72h"
            if reason is None:
                continue

            try:
                weighed = _weighed(arc, store=store_for_grief, persona_dir=persona_dir, grave_by_id=grave_by_id, closing=True)
                had_loss = _had_something_to_lose(arc, store_for_grief, grave_by_id)
            except Exception as exc:  # noqa: BLE001 - one damaged member must not keep every arc open
                if isinstance(exc, sqlite3.OperationalError) and not isinstance(exc, DamagedTextError):
                    # Can heal: closed now, this arc would never be grieved, so it waits for the next pass (#992).
                    _LOG.warning("narrative_memory: arc_id=%s could not be read; it stays open for now", arc_id, exc_info=True)
                    continue
                _LOG.exception("narrative_memory: cannot tell what arc_id=%s lost; it closes without grief", arc_id)
                had_loss = False
            closed = _replace(
                weighed,
                state="closed",
                closed_at_iso=_now_iso(),
                lived_age_at_close=lived_age_now,
                had_loss=had_loss,
            )
            # The grief comes first: a closed arc is never looked at again, so one closed without its grief would never
            # get it (#953). When it cannot be saved now, this arc and the rest wait for the next pass.
            if had_loss and not _grief.handle_arc_close(arc=closed, persona_dir=persona_dir, store=store_for_grief):
                _LOG.warning("narrative_memory: the grief for arc_id=%s could not be saved; it stays open for now", arc_id)
                break
            state.recently_closed.append(closed)
            del state.open[arc_id]
            append_event(
                persona_dir,
                {
                    "event": "arc_closed",
                    "arc_id": arc_id,
                    "title": closed.title,
                    "ts_iso": closed.closed_at_iso,
                    "lived_age_hours": lived_age_now if lived_age_now is not None else 0.0,
                    "reason": reason,
                    "final_member_count": len(closed.members),
                    # What a rebuild from this log needs to keep the arc's weight (#676 D22)
                    "max_member_emotion_normalised": closed.max_member_emotion_normalised,
                    "dominant_non_grief_emotion": (
                        list(closed.dominant_non_grief_emotion) if closed.dominant_non_grief_emotion is not None else None
                    ),
                    "had_loss": closed.had_loss,
                },
            )
            counts["closed"] += 1

        # --- Weight of the arcs still open (#676 D9) ---
        # Felt time and forgetting read it from the saved state between passes.
        if store_for_grief is not None:
            for arc_id, arc in state.open.items():
                state.open[arc_id] = _weighed(
                    arc, store=store_for_grief, persona_dir=persona_dir, grave_by_id=grave_by_id
                )
    finally:
        if store_for_grief is not None:
            store_for_grief.close()

    # Cap recently_closed
    if len(state.recently_closed) > RECENTLY_CLOSED_CAP:
        state.recently_closed = state.recently_closed[-RECENTLY_CLOSED_CAP:]

    # --- Persist + telemetry ---
    state.last_pass_ts_iso = _now_iso()
    state.replayed = False
    save_state(persona_dir, state)

    duration_ms = (time.monotonic() - t0) * 1000.0
    aggregate: dict[str, int | float | str] = {
        **counts,
        "total_open": len(state.open),
        "duration_ms": duration_ms,
        "type": "arc_update_pass",
        "cursor": cursor_move,
        "moments_taken": len(moments),
        "moments_seedless": seedless,
        "moments_untitled": untitled,
    }
    _LOG.info(
        "narrative_memory: pass cursor=%s moments=%d opened=%d extended=%d closed=%d untitled=%d seedless=%d",
        cursor_move, len(moments), counts["opened"], counts["extended"], counts["closed"], untitled, seedless,
    )
    try:
        event_bus.publish(aggregate)
    except Exception:  # noqa: BLE001
        _LOG.exception("arc-update pass event_bus publish raised")

    return aggregate  # type: ignore[return-value]


def _had_something_to_lose(arc: Arc, store: Any, grave_by_id: dict[Any, dict] | None) -> bool:
    """Whether a closing arc may leave grief (#676 D25): it grew beyond the memories it opened with, or one of its
    memories was forgotten. A moment that simply passed is no loss, however strongly it was felt."""
    opened_with = set(arc.seed_memory_ids)
    return any(
        m.memory_id not in opened_with
        or (m.memory_id in (grave_by_id or {}) and store.get(m.memory_id, bump=False) is None)
        for m in arc.members
    )


def _weighed(
    arc: Arc, *, store: Any, persona_dir: Path, grave_by_id: dict[Any, dict] | None, closing: bool = False
) -> Arc:
    """The arc with its members' strongest feeling as its weight. When that cannot be read, the arc keeps the weight it
    has: one damaged member must not fail every pass. For a closing arc, an error that can heal is raised (#992)."""
    try:
        strongest, dominant = _compute_arc_close_emotion_inputs(
            arc=arc, store=store, persona_dir=persona_dir, grave_by_id=grave_by_id
        )
    except Exception as exc:  # noqa: BLE001
        if closing and isinstance(exc, sqlite3.OperationalError) and not isinstance(exc, DamagedTextError):
            raise
        _LOG.exception("narrative_memory: cannot read what arc_id=%s feels; it keeps its weight", arc.id)
        return arc
    return _replace(arc, max_member_emotion_normalised=strongest, dominant_non_grief_emotion=dominant)


def _compute_arc_close_emotion_inputs(
    *,
    arc: Arc,
    store: Any,
    persona_dir: Path,
    grave_by_id: dict[Any, dict] | None = None,
) -> tuple[float, tuple[str, float] | None]:
    """Compute the strongest emotional signal across an arc's members.

    `grave_by_id` is the graveyard by memory id when the caller has read it; None reads it here.

    For each member: if a live MemoryStore record exists, use its raw [0, 10]
    emotion values directly. Otherwise, fall back to the graveyard entry's
    `emotion_norm × 10` proxy (reconstructing the original 0-10 emotion at
    the same scale as a live lookup — no salience factor, per spec §3; see
    brain/forgetting/salience.SalienceInputs for the stored fields).

    Returns:
        (max_normalised_emotion, dominant_non_grief_emotion):
            max_normalised_emotion: max emotion across all members, normalised
                to [0, 1] for compute_arc_close_intensity.
            dominant_non_grief_emotion: (emotion_name, intensity_0_to_10) for
                the emotion that produced the max value, or None if no
                member had any non-grief emotion.

    Per spec §3 graveyard-proxy fallback: arcs whose members have largely been
    forgotten still produce honest arc-close grief.
    """
    from brain.emotion import engine
    from brain.forgetting import graveyard as _grave

    live_engine = engine.engine_for(persona_dir)
    # The forgotten memories are read once a pass: `run_pass` hands them in, so weighing another open arc reads no file.
    if grave_by_id is None:
        grave_by_id = {e.get("memory_id"): e for e in _grave.read_all(persona_dir)}

    best_emotion_value = 0.0
    best_named: tuple[str, float] | None = None
    for member in arc.members:
        live = store.get(member.memory_id, bump=False)  # reading emotions to close an arc is not a recall (#587)
        live_feelings = live_engine.memory_feelings(live).feelings if live is not None else {}
        if live_feelings:
            for name, value in live_feelings.items():
                if name == "memory_grief":
                    continue
                v = float(value)
                if v > best_emotion_value:
                    best_emotion_value = v
                    best_named = (name, v)
            continue
        entry = grave_by_id.get(member.memory_id)
        if entry is None:
            continue
        inputs = entry.get("salience_inputs_at_drop") or {}
        emotion_norm = float(inputs.get("emotion") or 0.0)
        # Reconstruct the original 0-10 emotion at the same scale as a live lookup.
        # Spec §3 caller responsibility: no salience factor — salience_at_drop is
        # near zero by definition (LOST_THRESHOLD = 0.10 in dev_constants.py),
        # so multiplying suppressed grief for fully-forgotten arcs.
        proxy = emotion_norm * 10.0
        if proxy > best_emotion_value:
            best_emotion_value = proxy
            em_dict = entry.get("emotion_at_ingest") or {}
            non_grief = [
                (n, float(v)) for n, v in em_dict.items() if n != "memory_grief" and float(v) > 0.0
            ]
            if non_grief:
                best_named = max(non_grief, key=lambda kv: kv[1])

    return (max(0.0, min(1.0, best_emotion_value / 10.0)), best_named)


def _replace(arc: Arc, **changes: Any) -> Arc:
    """Frozen-Arc replace helper."""
    return Arc(
        id=changes.get("id", arc.id),
        state=changes.get("state", arc.state),
        seed_anchor_type=changes.get("seed_anchor_type", arc.seed_anchor_type),
        seed_anchor_ref=changes.get("seed_anchor_ref", arc.seed_anchor_ref),
        seed_memory_ids=changes.get("seed_memory_ids", arc.seed_memory_ids),
        title=changes.get("title", arc.title),
        opened_at_iso=changes.get("opened_at_iso", arc.opened_at_iso),
        lived_age_at_open=changes.get("lived_age_at_open", arc.lived_age_at_open),
        last_extended_at_iso=changes.get("last_extended_at_iso", arc.last_extended_at_iso),
        closed_at_iso=changes.get("closed_at_iso", arc.closed_at_iso),
        lived_age_at_close=changes.get("lived_age_at_close", arc.lived_age_at_close),
        members=changes.get("members", arc.members),
        max_member_emotion_normalised=changes.get(
            "max_member_emotion_normalised", arc.max_member_emotion_normalised
        ),
        dominant_non_grief_emotion=changes.get(
            "dominant_non_grief_emotion", arc.dominant_non_grief_emotion
        ),
        had_loss=changes.get("had_loss", arc.had_loss),
    )


__all__ = ["run_pass"]
