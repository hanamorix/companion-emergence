"""#501: work a cap or gate drops is countable in ``/health``.

Each test makes one cap bind through its real path and reads the count from the real response.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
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


def _client(persona_dir: Path) -> TestClient:
    return TestClient(build_app(persona_dir=persona_dir, client_origin="tests"))


def _cap_counts(persona_dir: Path) -> dict[str, int]:
    with _client(persona_dir) as c:
        return c.get("/health").json()["cap_counts_since_start"]


def test_health_counts_an_attunement_pass_dropped_by_the_daily_budget(persona_dir: Path) -> None:
    from brain import dev_constants
    from brain.attunement import budget

    now = datetime.now(UTC)
    for _ in range(dev_constants.ATTUNEMENT_DAILY_BUDGET_DEFAULT):
        assert budget.consume_call(persona_dir, now=now)
    pass2_queue.enqueue(
        {
            "id": "a1", "kind": "attunement", "turn_id": "t1", "user_message": "I had a long day.",
            "reply_text": "Tell me.", "buffer_slice": [{"id": "m0", "content": "I had a long day."}],
        },
        persona_dir=persona_dir,
    )
    assert pass2_queue.drain_pending(persona_dir) == 1
    assert _cap_counts(persona_dir) == {"attunement:daily_budget": 1}


def test_health_counts_a_saved_pass2_queue_lost_to_a_damaged_file(persona_dir: Path) -> None:
    """The damaged file reads as empty and the next save replaces it: that is where its items are lost. A queue that is
    missing or was saved empty has lost nothing."""
    probe = {"id": "p", "kind": "test_probe"}
    pass2_queue.enqueue(probe, persona_dir=persona_dir)  # no file yet
    pass2_queue.reset(persona_dir)  # saved empty
    pass2_queue.enqueue(probe, persona_dir=persona_dir)
    assert log_throttle.counts_since_start() == {}

    (persona_dir / "pass2_queue.json").write_text('[{"id": "x", "kind": "mono', encoding="utf-8")
    pass2_queue.enqueue(probe, persona_dir=persona_dir)
    pass2_queue.reset(persona_dir)
    assert _cap_counts(persona_dir) == {"pass2_queue:damaged_file": 1}


def test_health_counts_a_turn_whose_prompt_was_cut_to_the_budget(persona_dir: Path) -> None:
    """Through ``POST /chat``: a session whose history is over the prompt cap."""
    from brain.ingest.buffer import ingest_turn

    with _client(persona_dir) as c:
        sid = c.post("/session/new", json={"client": "tests"}).json()["session_id"]
        for i in range(50):
            speaker = "assistant" if i % 2 else "user"
            ingest_turn(persona_dir, {"session_id": sid, "speaker": speaker, "text": "long " * 2_000})
        assert c.post("/chat", json={"session_id": sid, "message": "hi"}).status_code == 200
        counts = c.get("/health").json()["cap_counts_since_start"]
    assert counts["chat_budget:prompt_truncated"] == 1


def test_health_names_the_site_of_a_count_and_nothing_of_the_persona(persona_dir: Path) -> None:
    """Some throttle keys carry a path or an emotion's name after the site, so each file warns on its own."""
    from brain.emotion import engine_files

    for name in ("a private feeling", "another one"):
        engine_files._snapshot_from_json(name, "not a list", str(persona_dir / "emotion_state.json"))
    with _client(persona_dir) as c:
        counts = c.get("/health").json()["cap_counts_since_start"]
    assert counts["engine_files:snapshot"] == 2
    text = json.dumps(counts)
    assert "private" not in text and persona_dir.name not in text
