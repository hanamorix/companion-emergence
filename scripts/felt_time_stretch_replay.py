"""Read-only replay of felt time's "current stretch" over a persona's real log timestamps (#676 D11, C15).

Felt time's stretch restarts when a dream, growth or soul moment newer than the last tick arrives
(#676 D11, D12), and once on the tick where the persona's anchors first fill (D25). This script replays
that rule over the persona's own moment logs and prints how long stretches would run, so the owner can
judge it before ship. It reads the logs only and writes nothing.

Output is counts and durations only, never labels or ids:
  - moment rows per type, counted twice: through brain.felt_time.anchors (what felt time sees) and by an
    independent stdlib count with the same rules written out (a cross-check);
  - restarts per week; stretch length median, p90 and max in wall hours;
  - the share of time the stretch tag reads quiet / steady / dense (prompt.py's thresholds), over the
    window chat_turns.log.jsonl covers (about 30 days). Both inputs to the tag are ESTIMATES: chat turns
    come from chat_turns.log.jsonl (one row per felt tick); heartbeats come from heartbeats.log.jsonl
    (close rows excluded), scaled to the persisted heartbeat counter's rate, since the log undercounts it.

Usage (from the repo root):
    uv run python scripts/felt_time_stretch_replay.py --persona-dir <persona dir>
    uv run python scripts/felt_time_stretch_replay.py --self-test
"""

from __future__ import annotations

import argparse
import gzip
import json
import statistics
import sys
import tempfile
from datetime import UTC, datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from brain.felt_time.anchors import _parse_ts, extract_all  # noqa: E402

_MOMENTS = ("dream", "growth", "soul")
# prompt.py's stretch tag thresholds.
_DENSE_TURNS, _DENSE_HEARTBEATS = 20, 200
_QUIET_TURNS, _QUIET_HEARTBEATS = 5, 50
_TICK = timedelta(minutes=15)  # the supervisor heartbeat, so moments in one tick restart the stretch once


def _rows(path: Path) -> list[dict]:
    """Every JSON object line of a JSONL file (`.gz` too); a bad line is skipped (stdlib only, read-only)."""
    if not path.exists():
        return []
    out = []
    with (gzip.open if path.suffix == ".gz" else open)(path, "rt", encoding="utf-8") as f:
        for line in f:
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if isinstance(row, dict):
                out.append(row)
    return out


def _stdlib_aware(text: object) -> bool:
    """A timestamp that parses with an offset, by stdlib alone: the cross-check must not share felt time's parser."""
    if not isinstance(text, str) or not text:
        return False
    try:
        dt = datetime.fromisoformat(text[:-1] + "+00:00" if text.endswith("Z") else text)
    except ValueError:
        return False
    return dt.utcoffset() is not None


def independent_counts(persona_dir: Path) -> dict[str, int]:
    """The three sources' counting rules written out again, with their own time check, for the
    cross-check (#676 D2, D3, D5, D10)."""
    dream = sum(1 for r in _rows(persona_dir / "dreams.log.jsonl") if _stdlib_aware(r.get("timestamp")))
    growth = sum(
        1
        for r in _rows(persona_dir / "emotion_growth.log.jsonl")
        if isinstance(r.get("type"), str)
        and r["type"].endswith("_added")
        and r.get("name")
        and _stdlib_aware(r.get("timestamp"))
    )
    soul = sum(
        1
        for path in (*persona_dir.glob("soul_audit.*.jsonl.gz"), persona_dir / "soul_audit.jsonl")  # its year archives too (#954)
        for r in _rows(path)
        if isinstance(r.get("crystallization_id"), str)
        and r["crystallization_id"]
        and r.get("dry_run") is False
        and r.get("candidate_text")
        and _stdlib_aware(r.get("ts"))
    )
    return {"dream": dream, "growth": growth, "soul": soul}


def restart_times(moment_times: list[datetime]) -> list[datetime]:
    """When the stretch restarts, replaying D11, D12 and D25 over the moment times.

    A moment restarts the stretch at the first tick after it; the first moment is the first fill (D25);
    moments within one tick of the last restart land in the same tick and restart it once (D11)."""
    out: list[datetime] = []
    for t in sorted(moment_times):
        if not out or t - out[-1] >= _TICK:
            out.append(t)
    return out


def _tag(turns: float, heartbeats: float) -> str:
    if turns >= _DENSE_TURNS or heartbeats >= _DENSE_HEARTBEATS:
        return "dense"
    if heartbeats < _QUIET_HEARTBEATS and turns < _QUIET_TURNS:
        return "quiet"
    return "steady"


def heartbeat_scale(persona_dir: Path, heartbeat_times: list[datetime]) -> float:
    """The persisted heartbeat counter's rate over the log's rate (above 1 when the log undercounts).

    Counter: heartbeat_state.json `tick_count` over the days from felt_time_state.json `first_tick_ts` to
    heartbeat_state.json `last_tick_at`. 1.0 when either file is missing or unreadable."""
    try:
        state = json.loads((persona_dir / "heartbeat_state.json").read_text(encoding="utf-8"))
        felt = json.loads((persona_dir / "felt_time_state.json").read_text(encoding="utf-8"))
        first = _parse_ts(felt.get("first_tick_ts"))
        last = _parse_ts(state.get("last_tick_at"))
        count = float(state["tick_count"])
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return 1.0
    if first is None or last is None or len(heartbeat_times) < 2 or last <= first:
        return 1.0
    counter_rate = count / ((last - first).total_seconds() / 86400.0)
    span = (heartbeat_times[-1] - heartbeat_times[0]).total_seconds() / 86400.0
    log_rate = len(heartbeat_times) / span if span > 0 else 0.0
    return counter_rate / log_rate if log_rate > 0 else 1.0


def tag_share(
    restarts: list[datetime], chat: list[tuple[datetime, int]], heartbeats: list[datetime], scale: float
) -> dict[str, float]:
    """Share of wall time each tag shows over the chat-turns window (each chat row is one felt tick)."""
    if len(chat) < 2:
        return {}
    weight = {"quiet": 0.0, "steady": 0.0, "dense": 0.0}
    for (t, _), (t_next, _) in zip(chat, chat[1:], strict=False):
        start = max((r for r in restarts if r <= t), default=chat[0][0])
        turns = sum(n for ts, n in chat if start < ts <= t)
        beats = scale * sum(1 for h in heartbeats if start < h <= t)
        weight[_tag(turns, beats)] += (t_next - t).total_seconds()
    total = sum(weight.values())
    return {k: round(v / total, 3) for k, v in weight.items()} if total else {}


def report(persona_dir: Path, *, now: datetime | None = None) -> dict:
    """Counts and durations only; reads the logs, writes nothing."""
    anchors = [a for a in extract_all(persona_dir) if a.type in _MOMENTS]
    via_felt_time = {t: sum(1 for a in anchors if a.type == t) for t in _MOMENTS}
    restarts = restart_times([t for a in anchors if (t := _parse_ts(a.ts)) is not None])
    end = now or datetime.now(UTC)
    bounds = [*restarts, end] if restarts else []
    lengths = [(b - a).total_seconds() / 3600.0 for a, b in zip(bounds, bounds[1:], strict=False)]
    weeks = (end - restarts[0]).total_seconds() / (7 * 86400.0) if restarts else 0.0

    chat = sorted(
        (t, int(r.get("turns") or 0))
        for r in _rows(persona_dir / "chat_turns.log.jsonl")
        if (t := _parse_ts(r.get("ts"))) is not None
    )
    heartbeats = sorted(
        t
        for r in _rows(persona_dir / "heartbeats.log.jsonl")
        if r.get("trigger") != "close" and (t := _parse_ts(r.get("timestamp"))) is not None
    )
    scale = heartbeat_scale(persona_dir, heartbeats)
    return {
        "rows_via_felt_time": via_felt_time,
        "rows_independent_count": independent_counts(persona_dir),
        "restarts": len(restarts),
        "restarts_per_week": round(len(restarts) / weeks, 2) if weeks else None,
        "stretch_hours_median": round(statistics.median(lengths), 1) if lengths else None,
        "stretch_hours_p90": round(statistics.quantiles(lengths, n=10)[-1], 1) if len(lengths) >= 2 else None,
        "stretch_hours_max": round(max(lengths), 1) if lengths else None,
        "tag_share_estimate": tag_share(restarts, chat, heartbeats, scale),
        "tag_window_days": round((chat[-1][0] - chat[0][0]).total_seconds() / 86400.0, 1) if len(chat) >= 2 else 0.0,
        "heartbeat_scale_estimate": round(scale, 3),
        "notes": (
            "dream, growth and soul restarts only; arc events are not counted (with narrative arcs off, #676 D9,"
            " no new arc opens, and an existing arc's close is rare); restarts assume a 15-minute tick"
        ),
    }


def _self_test() -> None:
    """Known rows in a temp persona -> exact numbers (the pytest twin is tests/felt_time/test_stretch_replay_676.py)."""
    with tempfile.TemporaryDirectory() as d:
        p = Path(d)
        t0 = datetime(2026, 9, 1, tzinfo=UTC)

        def write(name: str, rows: list[dict]) -> None:
            (p / name).write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")

        write("dreams.log.jsonl", [{"timestamp": (t0 + timedelta(hours=10)).isoformat().replace("+00:00", "Z")}])
        write("emotion_growth.log.jsonl", [
            {"timestamp": (t0 + timedelta(hours=30)).isoformat(), "type": "emotion_added", "name": "x"},
        ])
        write("chat_turns.log.jsonl", [{"ts": (t0 + timedelta(hours=h)).isoformat(), "turns": 1} for h in range(0, 50, 10)])
        out = report(p, now=t0 + timedelta(hours=50))
        assert out["rows_via_felt_time"] == out["rows_independent_count"] == {"dream": 1, "growth": 1, "soul": 0}, out
        assert out["restarts"] == 2 and out["stretch_hours_median"] == 20.0, out
    print("self-test ok")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Read-only replay of felt time's current stretch (#676).")
    ap.add_argument("--persona-dir", type=Path)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args(argv)
    if args.self_test:
        _self_test()
        return 0
    if args.persona_dir is None:
        ap.error("--persona-dir or --self-test is required")
    print(json.dumps(report(args.persona_dir), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
