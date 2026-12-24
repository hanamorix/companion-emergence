"""End-to-end: a substantive chat turn fires record_monologue → digest + pass 2 → memory."""
from __future__ import annotations

import json
from pathlib import Path

from brain.bridge.chat import ChatMessage, ChatResponse, ToolCall


class _SubstantiveProvider:
    def __init__(self) -> None:
        self.chat_calls = 0

    def chat(self, messages, *, tools=None, options=None):
        self.chat_calls += 1
        if self.chat_calls == 1:
            return ChatResponse(
                content="",
                tool_calls=(
                    ToolCall(
                        id="t1",
                        name="record_monologue",
                        arguments={
                            "monologue": (
                                "Hana mentioned Loopy as if I should know. "
                                "I searched my memory and nothing surfaced. "
                                "There's a small warmth in not faking it."
                            ),
                            "feed_digest": "she met a name she didn't know and didn't pretend",
                        },
                    ),
                ),
                raw=None,
            )
        return ChatResponse(
            content="I don't recognise Loopy — what is that?",
            tool_calls=(),
            raw=None,
        )

    def generate(self, prompt, *, system=None):
        return json.dumps(
            {
                "memory_writes": [
                    {
                        "episode": "Hana referenced Loopy as known; I'd never met the name. Acknowledged honestly.",
                        "salience": 0.45,
                    }
                ],
                "emotion_delta": {"curious": 0.05},
                "crystallisation": [],
                "reflex_audit": [],
            }
        )

    def name(self):
        return "substantive"


def test_full_turn_updates_all_surfaces(tmp_path: Path, monkeypatch):
    from brain.chat.tool_loop import build_tools_list, run_tool_loop
    from brain.memory.hebbian import HebbianMatrix
    from brain.memory.store import MemoryStore

    persona_dir = tmp_path / "personas" / "nell"
    persona_dir.mkdir(parents=True)
    provider = _SubstantiveProvider()
    store = MemoryStore(persona_dir / "memories.db")
    hebbian = HebbianMatrix(persona_dir / "hebbian.db")

    # #154: pass-2 extraction now builds its own classifier-tier provider
    # internally rather than reusing the chat provider above — this test's
    # conftest.py autouse fixture already prevents a real subprocess call, but
    # its generic stand-in returns an empty extraction, so the "Loopy" memory
    # this test asserts on would never get written. Reuse THIS test's own
    # `_SubstantiveProvider` (whose `.generate()` already has the crafted
    # extraction content) for the classifier tier too.
    monkeypatch.setattr(
        "brain.bridge.model_tier.build_tier_provider",
        lambda _persona_dir, _tier: provider,
    )

    try:
        resp, invocations = run_tool_loop(
            messages=[ChatMessage(role="user", content="how is Loopy?")],
            provider=provider,
            tools=build_tools_list("Nell"),
            store=store,
            hebbian=hebbian,
            persona_dir=persona_dir,
            companion_name=persona_dir.name,
        )
        assert "Loopy" in resp.content

        # Digest written synchronously — already present when run_tool_loop returns.
        digest_log = persona_dir / "monologue_digest.jsonl"
        assert digest_log.exists()
        assert "didn't pretend" in digest_log.read_text()

        # Pass 2 work is saved in the persisted pass2_queue (no worker thread, #27).
        # Drain it synchronously so the memory write lands (cli_throttle idle in tests).
        from brain.bridge import cli_throttle
        from brain.chat import pass2_queue

        cli_throttle.reset()
        pass2_queue.drain_pending(persona_dir)

        # memory-consolidation migration: the pass-2 "monologue" write is a gated
        # type → enqueued as a pending candidate, not a memories.db row. Promote
        # the queue (id preserved) so the end-state list_by_type assertion holds.
        from brain.engines.consolidation import Decision, run_consolidation

        run_consolidation(
            store,
            persona_dir=store.persona_dir,
            classifier=lambda _c, _ctx: Decision("new"),
        )

        recent = list(store.list_by_type("monologue", active_only=True, limit=10))
        assert any("Loopy" in m.content for m in recent), (
            f"no Loopy memory found in {[m.content for m in recent]}"
        )
    finally:
        store.close()
        hebbian.close()
