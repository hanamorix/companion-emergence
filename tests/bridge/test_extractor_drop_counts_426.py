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
from brain.emotion import engine, engine_files, vocabulary_access
from brain.utils import log_throttle


@pytest.fixture(autouse=True)
def _fresh_counts(monkeypatch):
    monkeypatch.setattr(log_throttle, "_last", {})
    monkeypatch.setattr(log_throttle, "_counts", {})
    monkeypatch.setattr(vocabulary_access, "_ADD_RETRY_AFTER", {})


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


@pytest.mark.parametrize("spelling,outcome", [("quietly amused", "used"), (None, "cannot_write")])
def test_a_name_the_fold_kept_is_not_counted_and_is_asked_about_once(persona_dir: Path, monkeypatch, spelling, outcome) -> None:
    """In a process that is not the bridge the name check adds a new name through the bridge, so a count must not ask again.
    A name that could not be written just now is folded all the same."""
    asked = []

    def bridge(_persona_dir, route, body, *, timeout):
        asked.append((route, [item["name"] for item in body["items"]]))
        return {"results": [{"name": "quietly amused", "spelling": spelling, "outcome": outcome, "changed": outcome == "used"}]}

    monkeypatch.setattr(vocabulary_access, "post_to_bridge", bridge)
    _extract(persona_dir, monkeypatch, {"emotion_delta": {"joy": 0.1, "quietly amused": 0.1}})
    assert _extractor_counts(log_throttle.counts_since_start()) == {}
    assert asked == [(vocabulary_access.ADD_ROUTE, ["quietly amused"])]


def test_the_fold_says_how_many_names_it_dropped_and_counts_none_itself(persona_dir: Path) -> None:
    """The self-read tool folds too: what it loses is not the extractor's."""
    emotions = {"joy": 0.5, "quietly amused": 0.5, "not a feeling " * 20: 0.5, "calm": float("nan")}
    outcome = engine.engine_for(persona_dir).fold_change(emotions, None, "self_model_reconcile")
    assert (outcome.queued, outcome.dropped_names) == (True, 2)  # a value that is not a number is not a dropped name
    assert _extractor_counts(log_throttle.counts_since_start()) == {}


def test_the_fold_says_what_it_dropped_when_nothing_was_queued(persona_dir: Path) -> None:
    """A change left with no name is dropped whole, and one whose queue append fails is lost: the dropped names count in both."""
    folds = engine.engine_for(persona_dir)
    refused = "not a feeling " * 20
    whole = folds.fold_change({"quietly amused": 0.5, refused: 0.5}, None, "test")
    assert (whole.queued, whole.failure, whole.dropped_names) == (False, None, 2)

    engine_files.queue_path(persona_dir).mkdir(parents=True)  # a folder where the queue file belongs: the append fails
    failed = folds.fold_change({"joy": 0.5, refused: 0.5}, None, "test")
    assert (failed.queued, failed.failure, failed.dropped_names) == (False, OSError, 1)
