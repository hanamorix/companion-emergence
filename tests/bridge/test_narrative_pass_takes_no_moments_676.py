"""#676 D9: narrative arcs and grief stay off. With real dream, growth and soul rows on disk,
the narrative pass seeds no arc from them and writes no grief, while the rest of the pass
still runs. Temp persona dirs only."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import MagicMock

import pytest


def _persona_with_real_moments(persona_dir: Path) -> list[str]:
    """Real rows from the real writers, the growth row naming real memories (the arc seed an
    adapter restored with the corrected file names would use). Returns the memory ids."""
    from brain.growth.log import GrowthLogEvent, append_growth_event
    from brain.memory.store import Memory, MemoryStore
    from brain.soul.audit import append_audit_entry
    from brain.soul.review import Decision

    store = MemoryStore(persona_dir / "memories.db")
    try:
        mems = [Memory.create_new(content=f"tea in the garden {i}", memory_type="event", domain="us") for i in range(3)]
        for m in mems:
            m.importance = 8.0
            store.create(m)
    finally:
        store.close()
    ids = [m.id for m in mems]
    now = datetime.now(UTC)
    append_growth_event(
        persona_dir / "emotion_growth.log.jsonl",
        GrowthLogEvent(now, "emotion_added", "tenderness", "d", None, "r", tuple(ids), 0.9, None),
    )
    with (persona_dir / "dreams.log.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps({"timestamp": now.isoformat().replace("+00:00", "Z"), "seed_id": ids[0], "neighbour_ids": ids[1:], "dream_id": ids[0], "provider": "fake"}) + "\n")
    append_audit_entry(
        persona_dir,
        Decision(candidate_id="c1", decision="accept", confidence=8, reasoning="r"),
        {"text": "the kitchen light"},
        ids,
        "calm",
        crystallization_id="cr-1",
        dry_run=False,
    )
    return ids


@pytest.mark.no_base_failure(
    reason="main's pass reads dead file names and seeds nothing either; the proof is the mutant that restores anchor_sources with the corrected names (#676 C6)"
)
def test_the_narrative_pass_opens_no_arc_and_writes_no_grief_from_real_moments(tmp_path, monkeypatch):
    """C6 (D9). Mutant: restore anchor_sources with the corrected file names."""
    from brain.bridge.supervisor import _run_narrative_memory_pass
    from brain.memory.store import MemoryStore
    from brain.narrative_memory.state import load_or_recover

    _persona_with_real_moments(tmp_path)
    seen: list[list] = []
    import brain.bridge.supervisor as sup

    real_run_pass = sup.narrative_memory_run_pass

    def spy(*args, **kwargs):
        seen.append(kwargs["anchor_sweep"](tmp_path, None))
        return real_run_pass(*args, **kwargs)

    monkeypatch.setattr(sup, "narrative_memory_run_pass", spy)
    _run_narrative_memory_pass(tmp_path, provider=MagicMock(), event_bus=MagicMock())

    assert seen == [[]], "the anchor sweep must yield nothing from dream, growth or soul rows"
    assert not (tmp_path / "arcs.log.jsonl").exists()
    assert load_or_recover(tmp_path).open == {}
    store = MemoryStore(tmp_path / "memories.db")
    try:
        assert store.list_by_type("grief_event") == []
    finally:
        store.close()


@pytest.mark.no_base_failure(reason="pins the unchanged half of the pass (C6): an existing open arc is still closed when stale")
def test_the_pass_still_closes_a_stale_open_arc(tmp_path):
    """C6, the pass still runs: with the moment sweep empty, an existing open arc whose last
    extension is 72+ lived hours ago is still closed (staleness)."""
    from brain.bridge.supervisor import _run_narrative_memory_pass
    from brain.felt_time.state import FeltTimeState, persist
    from brain.narrative_memory.arc import Arc, ArcMember
    from brain.narrative_memory.state import ArcsState, load_or_recover, save_state

    ids = _persona_with_real_moments(tmp_path)
    persist(FeltTimeState(lived_age_hours=500.0, last_tick_ts=datetime.now(UTC).isoformat()), tmp_path)
    opened = "2026-08-01T10:00:00+00:00"
    member = ArcMember(memory_id=ids[0], joined_at_iso=opened, lived_age_at_join=100.0, salience_at_join=0.9)
    arc = Arc(
        id="arc_1",
        state="open",
        seed_anchor_type="dream",
        seed_anchor_ref="dreams.log.jsonl:1",
        seed_memory_ids=(ids[0],),
        title="tea",
        opened_at_iso=opened,
        lived_age_at_open=100.0,
        last_extended_at_iso=opened,
        closed_at_iso=None,
        lived_age_at_close=None,
        members=(member,),
    )
    save_state(tmp_path, ArcsState(open={"arc_1": arc}, last_pass_ts_iso=datetime.now(UTC).isoformat()))

    _run_narrative_memory_pass(tmp_path, provider=MagicMock(), event_bus=MagicMock())

    state = load_or_recover(tmp_path)
    assert "arc_1" not in state.open


def test_the_empty_moment_sweep_does_not_parse_the_moment_logs(tmp_path, monkeypatch):
    """C6 follow-on (stage-6 review): with no moment source mapped, the sweep returns nothing
    without reading the logs (soul_audit.jsonl only rotates yearly), and the pass still runs."""
    import brain.felt_time.anchors as anchors_mod
    from brain.bridge.supervisor import _run_narrative_memory_pass

    _persona_with_real_moments(tmp_path)
    import brain.bridge.supervisor as sup

    calls: list = []
    swept: list = []
    monkeypatch.setattr(anchors_mod, "scan_since", lambda *a, **k: calls.append(a) or [])
    real_run_pass = sup.narrative_memory_run_pass

    def spy(*args, **kwargs):
        swept.append(kwargs["anchor_sweep"](tmp_path, None))
        return real_run_pass(*args, **kwargs)

    monkeypatch.setattr(sup, "narrative_memory_run_pass", spy)
    _run_narrative_memory_pass(tmp_path, provider=MagicMock(), event_bus=MagicMock())
    assert swept == [[]], "the pass must reach the sweep, or the empty call list proves nothing"
    assert calls == []
