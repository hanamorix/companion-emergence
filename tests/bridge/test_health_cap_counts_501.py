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
from brain.health import json_io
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


_PROBE = {"id": "p", "kind": "test_probe"}


@pytest.mark.parametrize("damaged", [b"", b"[", b"[{", b"{}\n", b'[{"id": "x", "kind": "mono'], ids=["empty", "1", "2", "object", "cut"])
def test_health_counts_a_saved_pass2_queue_lost_to_a_damaged_file(persona_dir: Path, damaged: bytes) -> None:
    """One loss is one count, however often the damaged file is read before the next save replaces it."""
    (persona_dir / "pass2_queue.json").write_bytes(damaged)
    assert [pass2_queue.queue_length(persona_dir) for _ in range(3)] == [0, 0, 0]
    pass2_queue.enqueue(_PROBE, persona_dir=persona_dir)
    pass2_queue.reset(persona_dir)
    assert _cap_counts(persona_dir) == {"pass2_queue:damaged_file": 1}


def test_health_counts_a_saved_pass2_queue_that_lost_one_record(persona_dir: Path) -> None:
    """The repair leaves out the damaged record only, keeps the file's damaged bytes aside, and the loss is counted."""
    (persona_dir / "pass2_queue.json").write_bytes(b'[{"id": "p", "kind": "test_probe"}, {"id": 7}]')
    assert pass2_queue.queue_length(persona_dir) == 1
    assert len(list(persona_dir.glob("damaged_files/*/pass2_queue.json"))) == 1
    assert _cap_counts(persona_dir) == {"pass2_queue:damaged_file": 1}


def test_health_counts_a_pass2_queue_damaged_while_an_item_ran(persona_dir: Path) -> None:
    """Taking the finished item off saves the queue too, so what stood behind it is lost there."""
    pass2_queue.register_test_side_effect("p", lambda: (persona_dir / "pass2_queue.json").write_bytes(b""))
    pass2_queue.enqueue(_PROBE, persona_dir=persona_dir)
    pass2_queue.enqueue({"id": "behind", "kind": "test_probe"}, persona_dir=persona_dir)
    pass2_queue.drain_pending(persona_dir)
    assert _cap_counts(persona_dir) == {"pass2_queue:damaged_file": 1}


@pytest.mark.parametrize("saved", [None, b"[]\n", b"[]\r\n", b"\xef\xbb\xbf[]\n"], ids=["missing", "lf", "crlf", "bom"])
def test_a_pass2_queue_that_is_missing_or_empty_has_lost_nothing(persona_dir: Path, saved: bytes | None) -> None:
    if saved is not None:
        (persona_dir / "pass2_queue.json").write_bytes(saved)
    pass2_queue.enqueue(_PROBE, persona_dir=persona_dir)
    assert pass2_queue.drain_pending(persona_dir) == 1
    assert log_throttle.counts_since_start() == {}


def test_health_counts_an_item_a_full_pass2_queue_dropped(persona_dir: Path, monkeypatch, caplog) -> None:
    """Once per item dropped; the log keeps its one warning per drop, which names the item."""
    monkeypatch.setattr(pass2_queue, "_MAX_QUEUE", 2)
    with caplog.at_level("INFO", logger="brain.chat.pass2_queue"):
        for i in range(4):
            pass2_queue.enqueue({"id": f"i{i}", "kind": "test_probe"}, persona_dir=persona_dir)
    lines = [r.getMessage() for r in caplog.records if r.name == "brain.chat.pass2_queue"]
    assert lines == [f"pass2_queue overflow (cap=2); dropped oldest (id=i{i}, kind=test_probe)" for i in range(2)]
    pass2_queue.reset(persona_dir)
    assert _cap_counts(persona_dir) == {"pass2_queue:full": 2}


def _add(persona_dir: Path) -> None:
    pass2_queue.enqueue({"id": "new", "kind": "test_probe"}, persona_dir=persona_dir)


def _take_off(persona_dir: Path) -> None:
    pass2_queue._pop_by_id_locked(persona_dir, "p")


def _refuse(*_args, **_kwargs):
    raise PermissionError("the file is held by another program")


@pytest.mark.parametrize("save", [_add, _take_off])
def test_a_pass2_queue_is_counted_as_lost_only_once_it_was_replaced(persona_dir: Path, monkeypatch, caplog, save) -> None:
    """While the file can be neither read nor written it still holds its items, however often a save is tried."""
    pass2_queue.enqueue(_PROBE, persona_dir=persona_dir)
    with monkeypatch.context() as held:
        held.setattr(json_io, "read_bytes_stat", _refuse)
        held.setattr(pass2_queue, "write_json", _refuse)
        for _ in range(2):
            with pytest.raises(PermissionError):
                save(persona_dir)
    assert log_throttle.counts_since_start() == {} and "lost" not in caplog.text
    assert pass2_queue.queue_length(persona_dir) == 1

    with monkeypatch.context() as held:
        held.setattr(json_io, "read_bytes_stat", _refuse)
        save(persona_dir)
    assert log_throttle.counts_since_start() == {"pass2_queue:damaged_file": 1}


def test_a_full_pass2_queue_that_could_not_be_saved_has_dropped_nothing(persona_dir: Path, monkeypatch) -> None:
    monkeypatch.setattr(pass2_queue, "_MAX_QUEUE", 1)
    pass2_queue.enqueue(_PROBE, persona_dir=persona_dir)
    monkeypatch.setattr(pass2_queue, "write_json", _refuse)
    with pytest.raises(PermissionError):
        _add(persona_dir)
    assert log_throttle.counts_since_start() == {}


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
