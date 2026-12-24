"""#426: what the pass-2 extractor cuts from a reply, or leaves out of her feelings, is countable in ``/health``.

Through the saved pass-2 queue, as after a real chat reply.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from brain.bridge.server import build_app
from brain.chat import pass2_queue
from brain.utils import log_throttle


@pytest.fixture(autouse=True)
def _fresh_counts(monkeypatch):
    monkeypatch.setattr(log_throttle, "_last", {})
    monkeypatch.setattr(log_throttle, "_counts", {})


def _extract(persona_dir: Path, monkeypatch, answer: dict) -> None:
    """Queue one monologue and drain it, with the model answering ``answer``."""
    import brain.bridge.model_tier as model_tier

    class _Fake:
        def generate(self, prompt, *, system=None):
            return json.dumps(answer)

    monkeypatch.setattr(model_tier, "build_tier_provider", lambda *_a, **_k: _Fake())
    record = {"id": "m1", "kind": "monologue", "monologue_text": "thinking", "visible_reply": "hi", "recent_user_msgs": []}
    pass2_queue.enqueue(record, persona_dir=persona_dir)
    assert pass2_queue.drain_pending(persona_dir) == 1


def _extractor_counts(counts: dict[str, int]) -> dict[str, int]:
    return {k: n for k, n in counts.items() if k.startswith("extractor:")}


def test_health_counts_each_field_the_extractor_cuts(persona_dir: Path, monkeypatch) -> None:
    """Once per cut value: a field at its limit, or one that only loses spaces at its end, is whole."""
    answer = {
        "crystallisation": [
            {"theme": "t" * 201, "evidence": "e" * 501, "importance": 3},
            {"theme": "u" * 200 + "  ", "evidence": "f" * 500, "importance": 3},
            {"theme": "v" * 201, "evidence": "short", "importance": 3},
        ],
        "reflex_audit": [{"tool": "x" * 65, "reason": "r" * 301}, {"tool": "search", "reason": "why"}],
        "interest_candidate": {"topic": " " + "i" * 101, "keywords": [], "why": ""},
    }
    with TestClient(build_app(persona_dir=persona_dir, client_origin="tests")) as c:
        _extract(persona_dir, monkeypatch, answer)
        counts = c.get("/health").json()["cap_counts_since_start"]
    assert _extractor_counts(counts) == {
        "extractor:cut_theme": 2,
        "extractor:cut_evidence": 1,
        "extractor:cut_tool": 1,
        "extractor:cut_reason": 1,
        "extractor:cut_topic": 1,
    }


def test_health_counts_an_emotion_channel_her_vocabulary_refuses(persona_dir: Path, monkeypatch) -> None:
    """In the bridge a new name is added to her vocabulary, so only one the gate refuses is dropped."""
    refused = "not a feeling " * 20
    with TestClient(build_app(persona_dir=persona_dir, client_origin="tests")) as c:
        _extract(persona_dir, monkeypatch, {"emotion_delta": {"joy": 0.1, "quietly amused": 0.1, refused: 0.2}})
        counts = c.get("/health").json()["cap_counts_since_start"]
    assert _extractor_counts(counts) == {"extractor:dropped_emotion": 1}


def test_a_new_emotion_channel_is_counted_as_dropped_where_no_bridge_can_add_it(persona_dir: Path, monkeypatch) -> None:
    """``nell chat --no-bridge``: the name is discarded there, and the count is that process's own."""
    _extract(persona_dir, monkeypatch, {"emotion_delta": {"joy": 0.1, "quietly amused": 0.1}})
    assert _extractor_counts(log_throttle.counts_since_start()) == {"extractor:dropped_emotion": 1}
