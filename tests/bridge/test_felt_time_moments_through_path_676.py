"""#676 C13 and C3b, through the live path in the live order.

Real writers (DreamEngine inside the supervisor heartbeat, append_growth_event,
append_audit_entry), then the supervisor's `_heartbeat_and_felt_time`, then
`_build_felt_time_block`. No manual consolidation: the next heartbeat's gate promotes the
dream. The seam is the heartbeat's tier providers: the classifier tier answers a `new`
verdict (an unusable reply would quarantine the dream), every other tier is FakeProvider
(an unpatched call would spawn a real `claude`). Temp KINDLED_HOME only.
"""

from __future__ import annotations

import json
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import MagicMock

import pytest


class _NewVerdict:
    """The consolidation gate's classifier: every candidate is new."""

    def name(self) -> str:
        return "fake-classifier"

    def generate(self, prompt, *, system=None):
        return json.dumps({"verdict": "new", "names": []})


@pytest.fixture
def persona(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    from brain.bridge import model_tier
    from brain.bridge.provider import FakeProvider
    from brain.engines.heartbeat import HeartbeatConfig
    from brain.memory.store import Memory, MemoryStore

    monkeypatch.setenv("KINDLED_HOME", str(tmp_path))
    p = tmp_path / "personas" / "nell"
    p.mkdir(parents=True)
    (p / "persona_config.json").write_text('{"provider": "fake", "searcher": "fake"}', encoding="utf-8")

    def tier_provider(_persona_dir, tier):
        return _NewVerdict() if tier == model_tier.TIER_BACKGROUND_CLASSIFIER else FakeProvider()

    monkeypatch.setattr("brain.engines.heartbeat.build_tier_provider", tier_provider)
    monkeypatch.setattr("brain.bridge.model_tier.build_tier_provider", tier_provider)

    store = MemoryStore(p / "memories.db")
    try:
        seed = Memory.create_new(content="a walk by the river", memory_type="conversation", domain="us",
                                 emotions={"love": 9.0})
        seed.importance = 9.0
        store.create(seed)
    finally:
        store.close()
    # Under the hour `_make_dream_due` takes off, so that makes a dream due; long enough that a slow runner's pause
    # between two heartbeats never does (0.001, 3.6 s, let a second dream fire mid-test on Windows CI).
    HeartbeatConfig(dream_every_hours=0.5).save(p / "heartbeat_config.json")
    return p


def _heartbeat(persona: Path):
    """One supervisor heartbeat + felt tick, 15 minutes after the last."""
    from brain.bridge.provider import FakeProvider
    from brain.bridge.supervisor import _heartbeat_and_felt_time

    return _heartbeat_and_felt_time(persona, FakeProvider(), MagicMock(), time.monotonic() - 900.0, 900.0)


def _make_dream_due(persona: Path) -> None:
    from brain.engines.heartbeat import HeartbeatState

    state = HeartbeatState.load(persona / "heartbeat_state.json")
    state.last_dream_at = state.last_dream_at - timedelta(hours=1)
    state.save(persona / "heartbeat_state.json")


def _felt(persona: Path):
    from brain.felt_time.state import load_or_recover

    return load_or_recover(persona)[0]


def _dream_text(persona: Path) -> tuple[str, str]:
    """(dream_id, content) of the dream the heartbeat logged, read from the store or the queue."""
    from brain.memory.pending import PendingQueue
    from brain.memory.store import MemoryStore

    rows = [json.loads(line) for line in (persona / "dreams.log.jsonl").read_text(encoding="utf-8").splitlines()]
    dream_id = rows[-1]["dream_id"]
    store = MemoryStore(persona / "memories.db")
    try:
        mem = store.get(dream_id, bump=False)
        if mem is None:
            mem = next(c for c in PendingQueue(persona).read_recent("dream", limit=10) if c.id == dream_id)
        return dream_id, mem.content
    finally:
        store.close()


def test_a_heartbeat_dream_labels_the_dream_on_its_own_felt_tick(persona):
    """C3a through the path (D26): the heartbeat writes daemon_state's last_dream just after
    the log row, so the same heartbeat's felt tick has the label."""
    from brain.chat.prompt import _build_felt_time_block

    _heartbeat(persona)  # the heartbeat's first-ever tick initialises; no dream
    _make_dream_due(persona)
    _heartbeat(persona)
    _dream_id, content = _dream_text(persona)
    expected = content[len("DREAM: "):] if content.startswith("DREAM: ") else content
    assert expected
    assert _felt(persona).anchors["dream"].label == expected
    assert "  last dream: " in _build_felt_time_block(persona)


def test_without_the_record_the_label_fills_after_the_next_heartbeat_promotes_the_dream(persona, monkeypatch):
    """C3b (D23): with daemon_state's last_dream gone, the dreaming heartbeat's felt tick
    stores the dream unlabelled (its memory is still in the pending queue). The next
    heartbeat's consolidation commits it; that heartbeat's felt tick fills the label. The
    lookup is not a recall, and the fill is not a new moment: the stretch is not restarted.
    Mutants: never retry; restart on fill."""
    import brain.bridge.supervisor as sup
    from brain.memory.store import MemoryStore

    real_heartbeat = sup._run_heartbeat_tick

    def heartbeat_then_drop_last_dream(persona_dir, provider, event_bus):
        result = real_heartbeat(persona_dir, provider, event_bus)
        # its backups too: a section the file lacks and a backup holds is put back by the read (#838 3.14)
        for path in persona_dir.glob("daemon_state.json*"):
            if path.suffix == ".lock":
                continue
            data = json.loads(path.read_text(encoding="utf-8"))
            data.pop("last_dream", None)
            path.write_text(json.dumps(data), encoding="utf-8")
        return result

    monkeypatch.setattr(sup, "_run_heartbeat_tick", heartbeat_then_drop_last_dream)
    _heartbeat(persona)
    _make_dream_due(persona)
    _heartbeat(persona)
    dream_id, content = _dream_text(persona)
    store = MemoryStore(persona / "memories.db")
    try:
        assert store.get(dream_id, bump=False) is None  # still pending: the live order
    finally:
        store.close()
    assert _felt(persona).anchors["dream"].label == ""
    before = _felt(persona).pressure

    _heartbeat(persona)  # consolidation promotes the dream, then the felt tick looks it up
    store = MemoryStore(persona / "memories.db")
    try:
        promoted = store.get(dream_id, bump=False)
    finally:
        store.close()
    assert promoted is not None
    expected = content[len("DREAM: "):] if content.startswith("DREAM: ") else content
    assert _felt(persona).anchors["dream"].label == expected
    assert promoted.recall_count == 0
    after = _felt(persona).pressure
    assert after.heartbeats == before.heartbeats + 1


def test_every_moment_from_its_real_writer_reaches_the_felt_time_block(persona):
    """C13 (D14): dream (heartbeat), growth (append_growth_event) and soul (append_audit_entry)
    each show their `last …` line after the supervisor's felt tick, with the dream labelled,
    and the stretch line names the newest. The able-to-fail proof is carried by the C3
    mutants (a base run fails here for the dead file names, not for a rule)."""
    from brain.chat.prompt import _build_felt_time_block
    from brain.growth.log import GrowthLogEvent, append_growth_event
    from brain.soul.audit import append_audit_entry
    from brain.soul.review import Decision

    _heartbeat(persona)
    append_growth_event(
        persona / "emotion_growth.log.jsonl",
        GrowthLogEvent(datetime.now(UTC), "emotion_added", "tenderness", "d", None, "r", (), 0.9, None),
    )
    append_audit_entry(
        persona,
        Decision(candidate_id="c1", decision="accept", confidence=8, reasoning="r"),
        {"text": "the kitchen light"},
        [],
        "calm",
        crystallization_id="cr-1",
        dry_run=False,
    )
    _make_dream_due(persona)
    _heartbeat(persona)
    _heartbeat(persona)

    block = _build_felt_time_block(persona)
    lines = block.splitlines()
    _dream_id, content = _dream_text(persona)
    label = content[len("DREAM: "):] if content.startswith("DREAM: ") else content
    assert any(ln.startswith("  last dream: ") and f'— "{label[:10]}' in ln for ln in lines), block
    assert any(ln.startswith("  last crystallization: ") and ln.endswith('— "tenderness"') for ln in lines), block
    assert any(ln.startswith("  last soul moment: ") and ln.endswith('— "the kitchen light"') for ln in lines), block
    assert any(ln.startswith("  current stretch (since the dream): ") for ln in lines), block
