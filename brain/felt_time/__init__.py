"""brain.felt_time — felt-time texture for Nell.

Public surface:
    FeltTime          — orchestrator. tick(ctx) on the supervisor cadence;
                        get_state() to read; persists automatically.
    TickContext       — what the supervisor passes on each tick.

Spec: the 2026-05-17 felt-time design, never committed and lost (#797).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from pathlib import Path

from brain.body.energy import EnergyCarry, EnergyInputs, advance_energy
from brain.felt_time.anchors import _parse_past_ts, _parse_ts, extract_all_with_meta, scan_since
from brain.felt_time.lived_age import _MIGRATION_SEED_RATE, IntensityDrivers, advance
from brain.felt_time.pressure import TickInput, apply_horizon_tick, apply_tick
from brain.felt_time.state import (
    Anchor,
    FeltTimeState,
    HorizonBucket,
    PressureCounters,
    load_or_recover,
    persist,
)

logger = logging.getLogger(__name__)

_ARC_ANCHOR_CAP = 20
# The moment types whose anchor is the newest row by parsed time (#676 D7); arcs fold by position.
_MOMENT_TYPES = ("dream", "growth", "soul")


@dataclass(frozen=True)
class TickContext:
    now_iso: str  # ISO 8601 UTC of this tick
    heartbeats_in_tick: int
    chat_turns_in_tick: int
    reflex_firings_in_tick: int
    wall_clock_s_in_tick: float
    drivers: IntensityDrivers
    # What the body energy step reads (`brain.body.energy_inputs`). None: no energy step this tick, the saved energy fields
    # carry as they are (tests; the supervisor always gives it).
    energy: EnergyInputs | None = None


def _compute_first_tick_ts(prev: FeltTimeState, now_iso: str) -> str:
    """Seed/carry the felt-time start anchor (#67).

    - already set → carry it forward;
    - no last tick (fresh persona, true first tick; a saved one that does not
      parse counts as none, the one rule `_parse_ts`, #676 D12) → now;
    - else (existing persona that predates the anchor) → back-date at the
      midpoint rate so the computed rate starts at ~_MIGRATION_SEED_RATE and
      self-corrects as new ticks accumulate.
    """
    if prev.first_tick_ts is not None:
        return prev.first_tick_ts
    if _parse_ts(prev.last_tick_ts) is None:
        return now_iso
    wall_hours = prev.lived_age_hours / _MIGRATION_SEED_RATE
    return (
        datetime.fromisoformat(now_iso) - timedelta(hours=wall_hours)
    ).isoformat()


def _arc_log_index(anchor: Anchor) -> int | None:
    """Position of an arc anchor in arcs.log.jsonl, from its source_ref
    ("arcs.log.jsonl:N", N = 1-based valid-entry index, i.e. append order).
    None when the ref has no parseable index."""
    _, _, tail = anchor.source_ref.rpartition(":")
    return int(tail) if tail.isdigit() else None


_DREAM_PREFIX = "DREAM: "


def _strip_dream_prefix(text: str) -> str:
    """Dream content starts with `DREAM: ` (the dream prompt asks for it); the label drops it (#676 D24)."""
    return text[len(_DREAM_PREFIX) :] if text.startswith(_DREAM_PREFIX) else text


def _dream_label(persona_dir: Path, row: Anchor, dream_id: str | None, now: datetime) -> str:
    """The label for the newest dream row, or "" (#676 D5, D6, D20, D26). Never raises.

    First daemon_state.json's last_dream summary, when that record is at or after the row:
    the heartbeat writes it in the same heartbeat, just after the log row, so in the normal
    case the label is there on the first tick and memories.db is not opened. Read-only.
    """
    from brain.health.json_io import Recovery, read_json_result

    row_t = _parse_ts(row.ts)
    try:
        raw = read_json_result(
            persona_dir / "daemon_state.json", default=dict, recover=Recovery.DEFAULT, expect=dict
        ).data
        last = raw.get("last_dream") if isinstance(raw, dict) else None
        if isinstance(last, dict) and isinstance(last.get("summary"), str):
            last_t = _parse_past_ts(last.get("timestamp"), now)  # a dream from the future is not this row's (#1025)
            if last_t is not None and row_t is not None and last_t >= row_t:
                return _strip_dream_prefix(last["summary"])
    except Exception:  # noqa: BLE001 - a bad record falls through to the memory lookup
        logger.debug("felt_time: daemon_state last_dream unreadable", exc_info=True)

    # Otherwise (a CLI dream, or no record) the dream memory's content, read with bump=False so
    # the lookup is not a recall; a faded memory's summary is used as returned (D20). Only with
    # a string dream_id, and only if memories.db exists: a missing store is never created.
    if dream_id is None:
        return ""
    db_path = persona_dir / "memories.db"
    if not db_path.exists():
        return ""
    from brain.memory.store import MemoryStore
    from brain.utils.log_throttle import warn_throttled

    try:
        store = MemoryStore(str(db_path), integrity_check=False)
    except Exception as exc:  # noqa: BLE001 - D6: unopenable counts unlabelled; retried next tick
        # Retried every tick while the dream is the newest, so throttled (#367): one WARNING an hour.
        warn_throttled(
            logger, "felt_time_dream_store_open", "felt_time: memories.db could not be opened for a dream label: %.200s",
            exc, exc_info=False,
        )
        return ""
    try:
        mem = store.get(dream_id, bump=False)
    except Exception as exc:  # noqa: BLE001
        warn_throttled(logger, "felt_time_dream_lookup", "felt_time: dream label lookup failed: %.200s", exc, exc_info=False)
        return ""
    finally:
        store.close()
    if mem is None:  # hard-deleted, unknown, dropped by deduplication, or not committed yet
        # Visible but quiet: a dropped dream is looked up on every tick until a newer one
        # arrives (an accepted known state); one INFO line an hour, the rest at DEBUG.
        from brain.utils.log_throttle import count_throttled

        count_throttled(
            logger,
            "felt_time_dream_label_not_found",
            logging.INFO,
            "felt_time: dream memory not found yet; looked up again while it is the newest dream",
            interval_s=3600,
        )
        return ""
    return _strip_dream_prefix(mem.content or "")


class FeltTime:
    """Composes state + anchors + pressure + lived_age behind one tick()."""

    def __init__(self, *, persona_dir: Path):
        self.persona_dir = persona_dir
        self._state, self._recovered = load_or_recover(persona_dir)

    @classmethod
    def from_logs(cls, *, persona_dir: Path) -> FeltTime:
        """Rebuild state purely from existing JSONL logs. Used by load_or_recover."""
        inst = cls.__new__(cls)
        inst.persona_dir = persona_dir
        inst._state = _replay_from_logs(persona_dir)
        inst._recovered = True
        return inst

    @property
    def recovered_from_logs(self) -> bool:
        return self._recovered

    def get_state(self) -> FeltTimeState:
        return self._state

    def interval_start(self, now: datetime, wall_clock_s: float) -> datetime:
        """When the interval this tick covers began: the saved `last_tick_ts`, or `wall_clock_s` before `now` when there is none.

        Read before `tick` overwrites `last_tick_ts`; the supervisor asks it to gather the energy step's inputs. A saved value
        that does not parse counts as none, the same rule `tick` applies (#676 D12): one parse, `_parse_ts`.
        """
        last_tick = _parse_ts(self._state.last_tick_ts)
        if last_tick is None:
            return now - timedelta(seconds=wall_clock_s)
        return last_tick

    def tick(self, ctx: TickContext) -> None:
        # Parse the logs once.
        all_anchors, _meta = extract_all_with_meta(self.persona_dir)
        # A last tick that does not parse counts as none (#676 D12): nothing restarts.
        last_tick = _parse_ts(self._state.last_tick_ts)

        # Dream, growth, soul (#676 D7, D22): the newest counting row of each type (by parsed
        # time; all_anchors is sorted, later rows last on a tie) replaces the stored anchor
        # when it is newer, or when none is stored or the stored ts no longer parses. No
        # marker: re-running changes nothing, so older history fills each type once and a
        # row stamped before the last tick but read only now is still taken. A row or a stored
        # anchor saved while the clock ran ahead doesn't count (#1025).
        now = datetime.fromisoformat(ctx.now_iso)
        anchors = dict(self._state.anchors)
        newest: dict[str, Anchor] = {}
        for a in reversed(all_anchors):
            if a.type in _MOMENT_TYPES and a.type not in newest and _parse_past_ts(a.ts, now) is not None:
                newest[a.type] = a
        taken: list[Anchor] = []
        for type_, row in newest.items():
            stored = anchors.get(type_)
            stored_t = _parse_past_ts(stored.ts, now) if stored is not None else None
            row_t = _parse_ts(row.ts)
            if row_t is not None and (stored_t is None or row_t > stored_t):
                anchors[type_] = row
                taken.append(row)

        # Dream label (#676 D5, D23, D26): resolved on the tick path only. A dream anchor leaves
        # extract_all unlabelled; while the stored dream anchor is unlabelled and is still the
        # newest dream row, look its label up (again, each tick: its memory is still pending
        # when felt time first sees it). A fill keeps the same ts and is not a taken row, so it
        # never restarts the stretch. A dream that is no longer the newest is never relabelled.
        dream_row = newest.get("dream")
        stored_dream = anchors.get("dream")
        if (
            dream_row is not None
            and stored_dream is not None
            and stored_dream.label == ""
            and (stored_dream.source_ref, stored_dream.ts) == (dream_row.source_ref, dream_row.ts)
        ):
            label = _dream_label(self.persona_dir, dream_row, _meta.dream_ids.get(dream_row.source_ref), now)
            if label:
                anchors["dream"] = replace(stored_dream, label=label)

        # Arc anchor list — append arc events not yet folded in, cap at _ARC_ANCHOR_CAP.
        # Selected by position in arcs.log.jsonl, not by timestamp: an arc_opened row is
        # stamped with its SEED anchor's time, which is at or before the last tick, so a
        # timestamp scan would never see it. Folding by position is idempotent (an event
        # is folded once, never re-added after the cap evicts it).
        arc_anchors = list(self._state.arc_anchors)
        folded_upto = max((i for i in map(_arc_log_index, arc_anchors) if i is not None), default=0)
        new_arc_anchors = sorted(
            (a for a in all_anchors if a.type == "arc" and (_arc_log_index(a) or 0) > folded_upto),
            key=lambda a: _arc_log_index(a) or 0,  # log order, so the cap evicts the oldest-appended
        )
        # Positions can shift down: #618's one-time NUL repair restores a record a NUL run
        # swallowed, so every row after it moves down one. A row already folded then shows
        # up again past folded_upto; skip any event identical to one already held (a copy
        # carries nothing new). The restored record itself sits below folded_upto and is
        # not folded. Known limit: if arcs.log.jsonl were ever replaced by a shorter log,
        # folding pauses until it grows past folded_upto. The copy check compares the
        # timestamp text as written, not parsed time (#676 D28).
        held = {(a.event_type, a.ts, a.label) for a in arc_anchors}
        new_arc_anchors = [a for a in new_arc_anchors if (a.event_type, a.ts, a.label) not in held]
        arc_anchors.extend(new_arc_anchors)
        if len(arc_anchors) > _ARC_ANCHOR_CAP:
            arc_anchors = arc_anchors[-_ARC_ANCHOR_CAP:]
        # Keep anchors["arc"] in sync with the most recent arc anchor.
        if arc_anchors:
            anchors["arc"] = arc_anchors[-1]

        # The stretch restarts on a row taken or folded this tick whose parsed time is
        # strictly after the last tick (#676 D11, D12, D18); several restart it once. A row
        # restarts only on the tick that takes it, so a row stamped after this tick's now_iso
        # but read now cannot restart it again next tick. With no last tick, none does.
        restart = [
            a
            for a in (*taken, *new_arc_anchors)
            if last_tick is not None and (_parse_ts(a.ts) or last_tick) > last_tick
        ]
        # First fill (#676 D25): her saved counters have never been reset, so on the tick
        # where she goes from holding no dream, growth or soul anchor to holding one, the
        # stretch restarts once whatever D12 says. Presence, not parse: replacing a stored
        # anchor whose ts no longer parses (D22) is not a first fill.
        had_moment = any(t in self._state.anchors for t in _MOMENT_TYPES)
        if not had_moment and taken:
            restart = restart or taken

        # One INFO line per dream, growth or soul anchor taken or dream label filled; no labels
        # and no ids (plan instrumentation).
        changed = {a.type for a in taken} | ({"dream"} if anchors.get("dream") is not stored_dream else set())
        for type_ in sorted(changed & set(_MOMENT_TYPES)):
            skipped = f", skipped_rows={_meta.skipped_rows}" if _meta.skipped_rows else ""
            logger.info(
                "felt_time: anchor %s updated (restart=%s, label=%s%s)",
                type_,
                bool(restart),
                "filled" if anchors[type_].label else "empty",
                skipped,
            )

        # Pressure aggregation.
        pressure = apply_tick(
            self._state.pressure,
            tick=TickInput(
                heartbeats=ctx.heartbeats_in_tick,
                chat_turns=ctx.chat_turns_in_tick,
                reflex_firings=ctx.reflex_firings_in_tick,
                wall_clock_s_delta=ctx.wall_clock_s_in_tick,
            ),
            new_anchors=restart,
        )

        # Horizon buckets — accumulate on wall-clock cadence (not anchor-reset).
        horizon_pressure = apply_horizon_tick(
            self._state.horizon_pressure,
            tick=TickInput(
                heartbeats=ctx.heartbeats_in_tick,
                chat_turns=ctx.chat_turns_in_tick,
                reflex_firings=ctx.reflex_firings_in_tick,
                wall_clock_s_delta=ctx.wall_clock_s_in_tick,
            ),
            now_ts=ctx.now_iso,
        )

        # Lived-age advancement.
        # When last_tick_ts is None (cold start or first tick after replay),
        # use wall_clock_s_in_tick as the dt — the supervisor knows the real
        # elapsed wall time even when we have no prior timestamp baseline.
        # A last tick that does not parse counts as none here too (the one rule, `last_tick` above).
        if last_tick is None:
            dt_s = ctx.wall_clock_s_in_tick
        else:
            dt_s = (datetime.fromisoformat(ctx.now_iso) - last_tick).total_seconds()
        lived = advance(
            prev_lived_hours=self._state.lived_age_hours,
            dt_seconds=dt_s,
            drivers=ctx.drivers,
        )

        # Body energy (#650, spec 1.2): stepped here and saved in this tick's single write. The saved feelings are a NEW dict
        # (the old state's is never mutated); when the engine gave nothing to read, the saved ones stay.
        carry = EnergyCarry(
            level=self._state.energy_level,
            long_avg=self._state.energy_long_avg,
            long_weight=self._state.energy_long_weight,
        )
        feelings = self._state.energy_feelings
        if ctx.energy is not None:
            result = advance_energy(
                carry,
                prev_feelings=self._state.energy_feelings,
                inputs=ctx.energy,
                now=datetime.fromisoformat(ctx.now_iso),
                # The previous step's time, parsed above before `tick` overwrites it (None when it does not parse): the daily +2
                # compares it with the engine's day, and no last tick means no +2.
                last_tick_ts=last_tick,
            )
            carry = result.carry
            if result.feelings is not None:
                feelings = result.feelings
        feelings = None if feelings is None else dict(feelings)

        first_tick_ts = _compute_first_tick_ts(self._state, ctx.now_iso)
        self._state = FeltTimeState(
            lived_age_hours=lived,
            anchors=anchors,
            pressure=pressure,
            last_tick_ts=ctx.now_iso,
            first_tick_ts=first_tick_ts,
            weather_baselines=self._state.weather_baselines,
            replayed=False,  # first real tick clears the recovery banner
            horizon_pressure=horizon_pressure,
            arc_anchors=arc_anchors,
            energy_level=carry.level,
            energy_long_avg=carry.long_avg,
            energy_long_weight=carry.long_weight,
            energy_feelings=feelings,
        )
        persist(self._state, self.persona_dir)


def _replay_from_logs(persona_dir: Path) -> FeltTimeState:
    """Reconstruct FeltTimeState from JSONLs only. Does NOT advance lived_age
    (we don't have intensity samples back in history). lived_age starts at 0
    after a replay — this is honest: a recovered brain doesn't get to fabricate
    its accumulated age."""
    # Arc anchors only (#676 D16): dream, growth and soul are filled by the next tick under
    # D7, so the read-only loader never opens memories.db for a dream label. Like a tick, keep
    # the last _ARC_ANCHOR_CAP arc events and take the last as the arc anchor, in write order
    # (position in arcs.log.jsonl), not by timestamp (#676 D27): an arc_opened row is stamped
    # with its seed's earlier time, and a rebuild that kept by timestamp would leave the next
    # tick to fold back events it dropped.
    arc_anchors_from_logs = sorted(
        (a for a in scan_since(persona_dir, since_ts=None) if a.type == "arc"),
        key=lambda a: _arc_log_index(a) or 0,
    )
    if len(arc_anchors_from_logs) > _ARC_ANCHOR_CAP:
        arc_anchors_from_logs = arc_anchors_from_logs[-_ARC_ANCHOR_CAP:]
    anchors_by_type: dict[str, Anchor] = {"arc": arc_anchors_from_logs[-1]} if arc_anchors_from_logs else {}

    # last_tick_ts stays None: the first real tick after a rebuild takes the newest dream,
    # growth and soul rows (D7) and, its anchors first filling, restarts the stretch once
    # (D25); with no last tick no row restarts it otherwise (D12). The lived-age step
    # then uses wall_clock_s_in_tick from the TickContext instead.
    return FeltTimeState(
        lived_age_hours=0.0,
        anchors=anchors_by_type,
        pressure=PressureCounters(),
        last_tick_ts=None,
        first_tick_ts=None,
        weather_baselines={},
        replayed=True,
        horizon_pressure={},
        arc_anchors=arc_anchors_from_logs,
    )


__all__ = ["FeltTime", "TickContext", "IntensityDrivers", "HorizonBucket"]
