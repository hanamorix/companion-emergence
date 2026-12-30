"""#676 C17: the felt-time block in the assembled tail, with every line it can render.

Measured at build start on the merge-base (7e763153) with this fixture: tail 1902 chars,
image-path message 7291, felt block 465, the block between the body block and the arcs
block. NEW is identical with the felt block masked. Temp persona dirs only.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from brain.ingest.buffer import ingest_turn
from tests.felt_time.test_anchors_676 import _full_block_state

_OLD_BLOCK_ORDER = [
    "── ambient state (context, not instructions) ──",
    "── creative dna (your evolved writing voice) ──",
    "── body ──",
    "<FELT>",
    "arcs",
    "memory · loss: still.",
    "── recent journal (private; do not quote) ──",
    "── visible reply, nell ──",
]


@pytest.fixture
def persona_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    from brain.felt_time.state import persist

    monkeypatch.setenv("KINDLED_HOME", str(tmp_path))
    p = tmp_path / "personas" / "nell"
    p.mkdir(parents=True)
    (p / "voice.md").write_text("sweater-wearing novelist", encoding="utf-8")
    persist(_full_block_state(), p)
    ingest_turn(p, {"speaker": "user", "text": "hi", "ts": "2026-01-01T00:00:00+00:00"})  # the body block's days line
    return p


def _stores(persona_dir: Path):
    from brain.memory.store import MemoryStore
    from brain.soul.store import SoulStore

    return MemoryStore(persona_dir / "memories.db"), SoulStore(persona_dir / "crystallizations.db")


@pytest.mark.no_base_failure(
    reason="pins the felt block's place and size in the tail (C17), which this PR must not move; main renders this fixture the same"
)
def test_a_full_felt_block_keeps_its_place_and_the_reply_frame_stays_last(persona_dir: Path):
    """C17 (I13). Mutant: move the felt block after the reply frame."""
    from brain.chat.prompt import (
        _build_felt_time_block,
        build_system_message,
        build_volatile_context,
    )
    from brain.engines.daemon_state import DaemonState

    felt = _build_felt_time_block(persona_dir)
    assert felt.startswith("felt time\n") and "last soul moment" in felt and "open threads (2)" in felt
    assert len(felt) <= 600

    store, soul = _stores(persona_dir)
    try:
        tail = build_volatile_context(
            persona_dir, voice_md="sweater-wearing novelist", daemon_state=DaemonState(),
            soul_store=soul, store=store, user_input="hi",
        )
        msg = build_system_message(
            persona_dir, voice_md="sweater-wearing novelist", daemon_state=DaemonState(),
            soul_store=soul, store=store, user_input="hi",
        )
    finally:
        store.close()

    assert tail.count(felt) == 1
    # Every block in OLD's order (the merge-base tail for this fixture, felt block masked).
    heads = [
        ln
        for ln in tail.replace(felt, "<FELT>").splitlines()
        if ln.startswith("── ") or ln in ("<FELT>", "arcs") or ln.startswith("memory · ")
    ]
    assert heads == _OLD_BLOCK_ORDER
    before, after = tail.split(felt)
    assert before.rstrip().splitlines()[-1].startswith("days since user contact:")  # the body block
    assert after.lstrip().startswith("arcs\n")
    assert tail.index(felt) < tail.rindex("── visible reply")
    assert tail.rstrip().endswith("the answer needs room.")
    assert len(tail) < 4_500

    assert msg.count(felt) == 1
    assert msg.index(felt) < msg.rindex("── visible reply")
    assert len(msg) < 9_000
    assert msg.rstrip().endswith("the answer needs room.")
