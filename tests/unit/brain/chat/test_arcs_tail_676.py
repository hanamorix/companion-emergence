"""#676 C17, C11f: the arcs and grief blocks, now that they fill, in the assembled chat tail.

Measured on the merge base (f4e44a20) with this fixture: tail 2,300 characters, image-path message 7,896. The change
adds nothing to either: it only makes the pass write arcs, which the blocks already rendered. Temp persona dirs only.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from tests.felt_time.test_anchors_676 import _full_block_state

_TITLES = [f"a lamp in the harbour window that nobody lit, and nobody pu{i}" for i in range(4)]
# The merge base's order for this fixture.
_OLD_BLOCK_ORDER = [
    "── ambient state (context, not instructions) ──",
    "── creative dna (your evolved writing voice) ──",
    "── body ──",
    "felt time",
    "arcs",
    "memory · loss",
    "── recent journal (private; do not quote) ──",
    "── visible reply, nell ──",
]


def _head(line: str) -> str | None:
    if line.startswith("memory · "):
        return line[: len("memory · loss")]
    return line if line.startswith("── ") or line in ("felt time", "arcs") else None


@pytest.fixture
def persona_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Four open arcs with full-length titles (so `+ N more` renders), one just closed, and its grief."""
    from brain import grief
    from brain.felt_time.state import persist
    from brain.memory.store import MemoryStore
    from brain.narrative_memory.arc import Arc, ArcMember
    from brain.narrative_memory.state import ArcsState, save_state

    monkeypatch.setenv("KINDLED_HOME", str(tmp_path))
    p = tmp_path / "personas" / "nell"
    p.mkdir(parents=True)
    (p / "voice.md").write_text("sweater-wearing novelist", encoding="utf-8")
    persist(_full_block_state(), p)

    def arc(i: int, title: str, state: str = "open") -> Arc:
        at = (datetime.now(UTC) - timedelta(days=i + 1)).isoformat()
        return Arc(
            id=f"arc_{i}", state=state, seed_anchor_type="dream", seed_anchor_ref=f"dreams.log.jsonl:{i}",
            seed_memory_ids=(f"m{i}",), title=title, opened_at_iso=at, lived_age_at_open=1.0, last_extended_at_iso=at,
            closed_at_iso=at if state == "closed" else None, lived_age_at_close=50.0 if state == "closed" else None,
            members=tuple(ArcMember(f"m{i}-{n}", at, 1.0, 0.0) for n in range(50)),
            max_member_emotion_normalised=0.9, dominant_non_grief_emotion=("love", 9.0), had_loss=state == "closed",
        )

    closed = arc(9, "the long stair that went down past the cellar and kept going", "closed")
    open_arcs = {a.id: a for a in (arc(i, t) for i, t in enumerate(_TITLES))}
    now = datetime.now(UTC).isoformat()
    save_state(p, ArcsState(open=open_arcs, recently_closed=[closed], last_pass_ts_iso=now))
    store = MemoryStore(p / "memories.db")
    try:
        grief.handle_arc_close(arc=closed, persona_dir=p, store=store)
        assert closed.title in store.list_by_type("grief_event")[0].content
    finally:
        store.close()
    return p


@pytest.mark.no_base_failure(
    reason="pins the order and size of the assembled tail once arcs and grief fill it (C17); main renders the same from the same files"
)
def test_full_arcs_and_grief_blocks_keep_their_place_and_the_reply_frame_stays_last(persona_dir: Path) -> None:
    from brain.chat.prompt import (
        _collect_narrative_hints,
        build_system_message,
        build_volatile_context,
    )
    from brain.engines.daemon_state import DaemonState
    from brain.memory.store import MemoryStore
    from brain.narrative_memory.prompt import render_current_arc_block
    from brain.soul.store import SoulStore

    store, soul = MemoryStore(persona_dir / "memories.db"), SoulStore(persona_dir / "crystallizations.db")
    kwargs = {
        "voice_md": "sweater-wearing novelist", "daemon_state": DaemonState(), "soul_store": soul, "store": store,
        "user_input": "hi",
    }
    try:
        tail = build_volatile_context(persona_dir, **kwargs)
        message = build_system_message(persona_dir, **kwargs)
    finally:
        store.close()
        soul.close()

    arcs = render_current_arc_block(persona_dir)
    assert arcs in tail and arcs in message
    assert all(t in arcs for t in _TITLES[:3]) and arcs.endswith(", + 1 more") and len(arcs) <= 400
    assert "loss: still." not in tail, "the closed arc's grief shows"
    assert [h for h in map(_head, tail.splitlines()) if h] == _OLD_BLOCK_ORDER
    assert tail.rstrip().endswith("the answer needs room.") and message.rstrip().endswith("the answer needs room.")
    assert len(tail) < 4_500 and len(message) < 9_000
    assert _collect_narrative_hints(persona_dir, 3) == tuple(_TITLES[:3])
