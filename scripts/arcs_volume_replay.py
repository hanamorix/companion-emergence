"""Read-only replay of the narrative arcs pass over a persona's past moments (#676 D8, C18).

Since #676 dreams, growth and soul moments open arcs, and nothing caps how many are open at once. This script
replays the persona's own history through the real pass, so the owner can judge the volume before it ships.

It copies the logs, the vocabulary and `memories.db` with its `-wal`, as plain files, into a temp dir. SQLite opens
only that copy, so nothing is written under the persona dir. A store the app writes to meanwhile is refused. There it
runs `brain.narrative_memory.run_pass` with the live moment sweep, once per estimated maintenance pass.

Output is counts and durations only, never titles, labels or ids. What it cannot know:
  - pass times are ESTIMATES: every 6 wall hours, at the next heartbeat in heartbeats.log.jsonl;
  - lived time is an ESTIMATE: wall time at the persona's current average lived rate;
  - only seeds join arcs, as live, where a related memory has to be newer than the arc and older than the 30-day
    forgetting grace (`RECENT_LIVED_HOURS`), and an arc rarely lives that long. If that rule changes, arcs will hold
    more, and these figures no longer describe them;
  - soul decisions logged before #676 hold no memory ids, so they open no arc here, where a new one does. After many
    soul decisions in a short time the live figures are higher than these;
  - feelings are the values stored today. Once the emotion engine is live they are read faded, at today's clock,
    so the weight and grief figures are then too low.

Usage (from the repo root):
    uv run python scripts/arcs_volume_replay.py --persona-dir <persona dir>
    uv run python scripts/arcs_volume_replay.py --self-test
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import shutil
import sqlite3
import statistics
import sys
import tempfile
from collections import Counter
from contextlib import closing
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

sys.path[:0] = [str(Path(__file__).resolve().parent.parent), str(Path(__file__).resolve().parent)]

from felt_time_stretch_replay import independent_counts  # noqa: E402

import brain.grief as grief  # noqa: E402
import brain.narrative_memory as arcs  # noqa: E402
from brain.emotion import engine  # noqa: E402
from brain.felt_time.anchors import _parse_ts  # noqa: E402
from brain.felt_time.lived_age import (  # noqa: E402
    DEFAULTS,
    NARRATIVE_WEIGHT_HORIZON_HOURS,
    narrative_weight,
)
from brain.health.log_rotation import year_archives  # noqa: E402
from brain.memory.store import Memory, MemoryStore  # noqa: E402
from brain.narrative_memory.moments import sweep_moments  # noqa: E402
from brain.narrative_memory.state import (  # noqa: E402
    LOG_FILENAME,
    ArcsState,
    load_or_recover,
    save_state,
)

_PASS_EVERY = timedelta(hours=6)  # the maintenance cadence
_COPIED = (
    "dreams.log.jsonl", "emotion_growth.log.jsonl", "soul_audit.jsonl", "forgotten_memories.jsonl",
    "heartbeats.log.jsonl", "felt_time_state.json", "emotion_vocabulary.json",
)
_TYPES = ("dream", "growth", "soul")


class _Nothing:
    """No event bus, no co-activation, no vectors: seeds only."""

    def publish(self, _event: dict) -> None: ...

    def weight(self, _a: str, _b: str) -> float:
        return 0.0

    def get(self, _memory_id: str) -> None:
        return None


def copy_persona(source: Path, copy: Path) -> None:
    copy.mkdir(parents=True)
    for name in _COPIED:
        if (source / name).exists():
            shutil.copyfile(source / name, copy / name)
        for archive in year_archives(source / name):  # felt time reads a log's earlier years from these (#954)
            shutil.copyfile(archive, copy / archive.name)
    if (source / "state").is_dir():  # the emotion engine's state, on a persona that has been switched over
        shutil.copytree(source / "state", copy / "state")
    # Plain copies: SQLite would leave a -wal or -shm file beside a WAL database it opens, even read-only.
    database = (source / "memories.db").resolve()  # its -wal lies beside the real file
    files = [f for f in (database, database.with_name(database.name + "-wal")) if f == database or f.exists()]
    before = [_stamp(f) for f in files]
    for file, name in zip(files, ("memories.db", "memories.db-wal"), strict=False):
        shutil.copyfile(file, copy / name)
    unchanged = before == [_stamp(f) for f in files]
    with closing(sqlite3.connect(copy / "memories.db")) as copied:
        if not unchanged or copied.execute("PRAGMA integrity_check").fetchone() != ("ok",):
            raise SystemExit("memories.db changed while it was copied; run the replay again")


def _stamp(file: Path) -> tuple[int, int] | None:
    return ((found := file.stat()).st_size, found.st_mtime_ns) if file.exists() else None


def pass_times(persona: Path) -> list[datetime]:
    """Every 6 wall hours, at the first heartbeat at or after that time."""
    beats = []
    with (persona / "heartbeats.log.jsonl").open(encoding="utf-8") as f:
        for line in f:
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if isinstance(row, dict) and row.get("trigger") != "close" and (at := _parse_ts(row.get("timestamp"))):
                beats.append(at)
    due: list[datetime] = []
    for at in sorted(beats):
        if not due or at - due[-1] >= _PASS_EVERY:
            due.append(at)
    return due


def _spread(values: list[float], *, digits: int = 1) -> dict[str, float] | None:
    if not values:
        return None
    ordered = sorted(values)
    return {
        "median": round(statistics.median(ordered), digits),
        "p90": round(ordered[math.ceil(0.9 * len(ordered)) - 1], digits),
        "max": round(ordered[-1], digits),
    }


def replay(persona: Path) -> dict:
    """Run every pass on `persona`, which must be a copy: the passes write into it."""
    felt = json.loads((persona / "felt_time_state.json").read_text(encoding="utf-8"))
    first_tick, last_tick = _parse_ts(felt["first_tick_ts"]), _parse_ts(felt["last_tick_ts"])
    rate = felt["lived_age_hours"] / ((last_tick - first_tick).total_seconds() / 3600.0)
    times = pass_times(persona)

    store = MemoryStore(persona / "memories.db")
    now = times[0]
    touches = 0
    real_touch, real_now, real_loss = grief.handle_recall_touch, arcs._now_iso, arcs._had_something_to_lose

    def lost_by_now(entry: dict) -> bool:
        """The graveyard read here is today's: a memory lost after this pass was still there."""
        return bool((at := _parse_ts(entry.get("forgotten_at_iso"))) and at <= now)

    def touch_if_lost_by_now(*, graveyard_entries: list[dict], **rest) -> None:
        """A touch is stamped with today's clock, which would debounce every later pass, so it is moved to the pass's
        own time."""
        nonlocal touches
        lost = [e for e in graveyard_entries if lost_by_now(e)]
        before = {m.id for m in store.list_by_type("grief_event")}
        real_touch(graveyard_entries=lost, **rest)
        for memory in store.list_by_type("grief_event"):
            if memory.id not in before:
                touches += 1
                store._conn.execute("UPDATE memories SET created_at = ? WHERE id = ?", (now.isoformat(), memory.id))
        store._conn.commit()

    try:
        grief.handle_recall_touch = touch_if_lost_by_now
        arcs._now_iso = lambda: now.isoformat()
        arcs._had_something_to_lose = lambda arc, store, grave: real_loss(
            arc, store, {i: e for i, e in (grave or {}).items() if lost_by_now(e)}
        )
        moments = sweep_moments(persona, None, store=store, felt_dream=None)
        timed = [(_parse_ts(m.ts_iso), m) for m in moments]
        # The first pass only sets the cursor (the cutover), as the first pass after the update will.
        save_state(persona, ArcsState())
        totals: Counter[str] = Counter()
        open_after: list[int] = []
        weights: list[float] = []
        members = 0
        grief_before = _arc_close_griefs(store)
        for now in times:
            lived = (now - first_tick).total_seconds() / 3600.0 * rate
            result = arcs.run_pass(
                persona,
                event_bus=_Nothing(),
                anchor_sweep=lambda _dir, _cursor, upto=now: [m for at, m in timed if at is not None and at <= upto],
                candidate_pool=lambda _dir, *, opened_at_iso: [],
                salience_score=lambda _memory, *, ctx=None: 0.0,
                is_exempt=lambda _memory: False,
                hebbian=_Nothing(),
                embeddings=_Nothing(),
                felt_time_state=SimpleNamespace(lived_age_hours=lived),
            )
            totals.update({k: v for k, v in result.items() if isinstance(v, int)})
            held = load_or_recover(persona).open.values()
            open_after.append(len(held))
            members = max([members, *(len(a.members) for a in held)])
            weights.append(
                narrative_weight(
                    [(max(0.0, lived - a.lived_age_at_open), a.max_member_emotion_normalised) for a in held],
                    horizon=NARRATIVE_WEIGHT_HORIZON_HOURS,
                )
            )
        still_open = len(load_or_recover(persona).open)
        griefs = _arc_close_griefs(store) - grief_before
    finally:
        grief.handle_recall_touch, arcs._now_iso, arcs._had_something_to_lose = real_touch, real_now, real_loss
        store.close()

    wall, lived_open = _closed_durations(persona)
    weeks = (times[-1] - times[0]).total_seconds() / (7 * 86400.0)
    in_window = [m for at, m in timed if at is not None and times[0] < at <= times[-1]]
    return {
        "window_days": round(weeks * 7, 1),
        "passes_estimate": len(times),
        "lived_hours_per_wall_hour_estimate": round(rate, 3),
        "moments_all": {t: sum(m.type == t for m in moments) for t in _TYPES},
        "moments_independent_count": independent_counts(persona),
        "moments_in_window": {t: sum(m.type == t for m in in_window) for t in _TYPES},
        "moments_without_seeds": {t: sum(m.type == t and not m.seed_memory_ids for m in in_window) for t in _TYPES},
        "moments_without_title_or_arc": totals["moments_untitled"],
        "arcs_opened": totals["opened"],
        "arcs_opened_per_week": round(totals["opened"] / weeks, 2),
        "extensions": totals["extended"],
        "open_at_once_lower_bound": _spread([float(n) for n in open_after], digits=0),
        "still_open_at_the_end": still_open,
        "open_wall_hours_lower_bound": _spread(wall),
        "open_lived_hours_lower_bound": _spread(lived_open),
        "arcs_closed": totals["closed"],
        "closes_that_write_grief": griefs,
        "grief_closes_per_week_either_way": round(griefs / weeks, 2),
        "grief_for_lost_members_of_open_arcs": touches,
        "largest_arc_members_lower_bound": members,
        "seeds_evicted_by_member_cap": totals["evicted"],
        "share_of_passes_with_weight_at_least_lower_bound": {
            str(level): round(sum(w >= level for w in weights) / len(weights), 3) for level in (0.25, 0.5, 0.75)
        },
        "lived_rate_added_by_weight_lower_bound": _spread([DEFAULTS.delta * w for w in weights], digits=3),
        "forgetting_divisor_lower_bound": _spread([1.0 + w for w in weights], digits=3),
        "feelings_read_faded_so_too_low": engine.engine_for(persona).is_live(),
    }


def _arc_close_griefs(store: MemoryStore) -> int:
    return sum(m.metadata.get("grief_subtype") == "arc_close" for m in store.list_by_type("grief_event"))


def _closed_durations(persona: Path) -> tuple[list[float], list[float]]:
    """Wall and lived hours each closed arc was open, from the arcs log the passes wrote."""
    opened: dict[str, dict] = {}
    wall, lived = [], []
    log = persona / LOG_FILENAME
    if not log.exists():
        return wall, lived
    for line in log.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row["event"] == "arc_opened":
            opened[row["arc_id"]] = row
        elif row["event"] == "arc_closed":
            start = opened[row["arc_id"]]
            wall.append((_parse_ts(row["ts_iso"]) - _parse_ts(start["ts_iso"])).total_seconds() / 3600.0)
            lived.append(row["lived_age_hours"] - start["lived_age_hours"])
    return wall, lived


def report(persona_dir: Path) -> dict:
    """Replay a copy of `persona_dir`; counts and durations only."""
    home = os.environ.get("KINDLED_HOME")
    with tempfile.TemporaryDirectory() as d:
        os.environ["KINDLED_HOME"] = d  # nothing the brain resolves by itself may land in the real home
        try:
            copy = Path(d) / "personas" / "replay"
            copy_persona(persona_dir, copy)
            return replay(copy)
        finally:
            if home is None:
                del os.environ["KINDLED_HOME"]
            else:
                os.environ["KINDLED_HOME"] = home


def write_known_persona(persona: Path) -> None:
    """A persona whose figures can be worked out by hand: a heartbeat every 3 h for 300 h, lived time = wall time.

    Passes run at 0, 6, ... 300 h (51). The dream at 10 h opens an arc at the 12 h pass; the dream at 20 h shares its
    seed and extends it at 24 h, so it closes 72 lived hours later, at 96 h. The growth at 31 h opens a second arc at
    36 h, closed at 108 h. The soul moment is an older row: it holds excerpts and no ids. And the dream at 50 h has no text to be titled from.
    One seed of the first arc (felt at 9) is lost at 15 h: every pass from 18 h to 96 h grieves it again.
    """
    persona.mkdir(parents=True)
    t0 = datetime(2026, 9, 1, tzinfo=UTC)

    def at(hours: float) -> str:
        return (t0 + timedelta(hours=hours)).isoformat()

    def write(name: str, rows: list[dict]) -> None:
        (persona / name).write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")

    store = MemoryStore(persona / "memories.db")
    ids = {}
    for name, feelings in {"harbour": {"joy": 8.0}, "stair": {"joy": 3.0}, "plain": {}, "dream one": {}, "dream two": {}}.items():
        memory = Memory.create_new(content=name, memory_type="event", domain="d", emotions=feelings)
        store.create(memory)
        ids[name] = memory.id
    store.close()
    write("heartbeats.log.jsonl", [{"timestamp": at(h)} for h in range(0, 301, 3)])
    write("dreams.log.jsonl", [
        {"timestamp": at(10), "dream_id": ids["dream one"], "seed_id": ids["harbour"], "neighbour_ids": ["lost"]},
        {"timestamp": at(20), "dream_id": ids["dream two"], "seed_id": ids["harbour"], "neighbour_ids": []},
        {"timestamp": at(50), "dream_id": "never stored", "seed_id": ids["plain"], "neighbour_ids": []},
    ])
    write("emotion_growth.log.jsonl", [
        {"timestamp": at(31), "type": "emotion_added", "name": "stillness", "evidence_memory_ids": [ids["stair"]]},
    ])
    write("soul_audit.jsonl", [
        {"ts": at(40), "crystallization_id": "c", "dry_run": False, "candidate_text": "a vow",
         "related_memories": ["we sat in the garden"]},
    ])
    write("forgotten_memories.jsonl", [
        {"memory_id": "lost", "forgotten_at_iso": at(15), "lived_age_hours_at_forgetting": 15.0,
         "emotion_at_ingest": {"love": 9.0}, "salience_inputs_at_drop": {"emotion": 0.9}, "summary": "a lost one"},
    ])
    (persona / "felt_time_state.json").write_text(
        json.dumps({"first_tick_ts": at(0), "last_tick_ts": at(300), "lived_age_hours": 300.0}), encoding="utf-8"
    )


KNOWN_FIGURES = {
    "window_days": 12.5,
    "passes_estimate": 51,
    "lived_hours_per_wall_hour_estimate": 1.0,
    "moments_all": {"dream": 3, "growth": 1, "soul": 1},
    "moments_independent_count": {"dream": 3, "growth": 1, "soul": 1},
    "moments_in_window": {"dream": 3, "growth": 1, "soul": 1},
    "moments_without_seeds": {"dream": 0, "growth": 0, "soul": 1},
    "moments_without_title_or_arc": 1,
    "arcs_opened": 2,
    "arcs_opened_per_week": 1.12,
    "extensions": 1,
    "open_at_once_lower_bound": {"median": 0.0, "p90": 2.0, "max": 2.0},
    "still_open_at_the_end": 0,
    "open_wall_hours_lower_bound": {"median": 81.5, "p90": 86.0, "max": 86.0},  # 10 h -> 96 h and 31 h -> 108 h
    "open_lived_hours_lower_bound": {"median": 78.0, "p90": 84.0, "max": 84.0},  # from the pass that opened them
    "arcs_closed": 2,
    "closes_that_write_grief": 1,  # the first arc grew and is felt at 9 (0.9 x 7 >= 3); the second did not grow
    "grief_closes_per_week_either_way": 0.56,
    "grief_for_lost_members_of_open_arcs": 14,
    "largest_arc_members_lower_bound": 4,
    "seeds_evicted_by_member_cap": 0,
    # (lived - 12) / 168 x 0.9, at its highest at the 90 h pass; at least 0.25 from 60 h, six passes of 51
    "share_of_passes_with_weight_at_least_lower_bound": {"0.25": 0.118, "0.5": 0.0, "0.75": 0.0},
    "lived_rate_added_by_weight_lower_bound": {"median": 0.0, "p90": 0.129, "max": 0.209},
    "forgetting_divisor_lower_bound": {"median": 1.0, "p90": 1.257, "max": 1.418},
    "feelings_read_faded_so_too_low": False,
}


def _self_test() -> None:
    """Known rows -> figures worked out by hand (the pytest twin is tests/narrative_memory/test_volume_replay_676.py)."""
    with tempfile.TemporaryDirectory() as d:
        write_known_persona(Path(d) / "source")
        out = report(Path(d) / "source")
    wrong = {k: (out.get(k), v) for k, v in KNOWN_FIGURES.items() if out.get(k) != v}
    assert not wrong and out.keys() == KNOWN_FIGURES.keys(), f"(got, expected): {wrong}"
    print("self-test ok")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Read-only replay of the narrative arcs pass (#676).")
    ap.add_argument("--persona-dir", type=Path)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args(argv)
    if args.self_test:
        _self_test()
        return 0
    if args.persona_dir is None:
        ap.error("--persona-dir or --self-test is required")
    logging.disable(logging.CRITICAL)  # the brain's log reader quotes damaged lines, which are the persona's own text
    print(json.dumps(report(args.persona_dir), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
