"""Half an emoji in a model's answer costs nothing, wherever that answer is read (#1008). It is read as "?", as in #1001."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from brain.bridge.chat import ChatMessage, StreamDone, TextDelta
from brain.bridge.provider import ClaudeCliProvider
from brain.emotion import vocabulary_access
from brain.engines._interests import InterestSet
from brain.engines.consolidation import run_consolidation
from brain.engines.interest_sweep import run_sweep_tick
from brain.health.vocab_repair import run_vocab_repair
from brain.ingest.buffer import ingest_turn
from brain.ingest.pipeline import extract_session_snapshot
from brain.initiate.draft import append_draft_fragment, compose_draft_fragment
from brain.kindled_link.relationship import get_relationship_state, run_relationship_reflection
from brain.kindled_link.store import KindledLinkStore
from brain.memory.hebbian import HebbianMatrix
from brain.memory.pending import PendingQueue
from brain.memory.store import Memory, MemoryStore
from brain.soul.review import review_pending_candidates
from brain.soul.store import SoulStore
from tests.bridge.test_provider_builtin_tool_audit import _stream
from tests.kindled_link.test_relationship_reflection import _P, NOW, _Grant
from tests.unit.brain.engines.test_research import (
    DEFAULT_INTERESTS_PATH,
    ScriptedProvider,
    _build_engine,
    _interest_dict,
    _write_interests,
)
from tests.unit.brain.health.test_vocab_repair import _stub_entry, _write_vocab
from tests.unit.brain.soul.test_review import _make_candidate, _write_candidates

HALF = "\ud83d"


def _shown(*texts: str) -> list[str]:
    """The texts with half an emoji escaped, so a failure can be printed and reported."""
    return [t.encode("ascii", "backslashreplace").decode() for t in texts]


def _says(answer: object) -> MagicMock:
    return MagicMock(spec=["generate"], generate=MagicMock(return_value=json.dumps(answer)))


def _cli(text: str, call):
    """``call`` with the real provider, whose CLI answers ``text``."""
    out = json.dumps({"type": "result", "subtype": "success", "is_error": False, "result": text})
    done = subprocess.CompletedProcess(["claude"], 0, out, "")
    with patch("brain.bridge.provider.subprocess.run", return_value=done):
        return call(ClaudeCliProvider(probe_model="haiku", timeout_seconds=60))


@pytest.fixture
def store(tmp_path: Path):
    s = MemoryStore(tmp_path / "memories.db")
    yield s
    s.close()


@pytest.fixture
def hebbian(tmp_path: Path):
    h = HebbianMatrix(tmp_path / "hebbian.db")
    yield h
    h.close()


def test_a_chat_reply() -> None:
    ask = [ChatMessage(role="user", content="hi")]
    assert _shown(_cli(f"the sea {HALF}", lambda p: p.chat(ask, tools=None)).content) == ["the sea ?"]


def test_a_streamed_reply() -> None:
    delta = {"type": "content_block_delta", "delta": {"type": "text_delta", "text": f"sea {HALF}"}}
    snapshot = {"type": "assistant", "message": {"content": [{"type": "text", "text": f"sea {HALF}"}]}}
    streamed = _stream(None, iter([json.dumps({"type": "stream_event", "event": delta}) + "\n"]), tools=None)
    assert _shown("".join(e.text for e in streamed if isinstance(e, TextDelta))) == ["sea ?"]
    fallback = _stream(None, iter([json.dumps(snapshot) + "\n"]), tools=None)
    assert _shown(*(e.content for e in fallback if isinstance(e, StreamDone))) == ["sea ?"]


def _pieces(*texts: str, end: dict | None = None) -> list:
    """What the stream gives for a reply that arrives in these pieces, with ``end`` as its last frame (default: none)."""
    deltas = [{"type": "content_block_delta", "delta": {"type": "text_delta", "text": t}} for t in texts]
    frames = [{"type": "stream_event", "event": d} for d in deltas] + ([end] if end else [])
    return _stream(None, iter([json.dumps(f) + "\n" for f in frames]), tools=None)


@pytest.mark.parametrize(
    ("pieces", "shown"),
    [
        (["the sea \ud83c", "\udf0a at night"], ["the sea ", "\U0001f30a at night"]),
        (["\ud83c", "\udf0a"], ["\U0001f30a"]),
        (["the sea \ud83c", " at night"], ["the sea ", "? at night"]),
        (["the sea \ud83c"], ["the sea ", "?"]),
    ],
    ids=["whole again", "nothing but the emoji", "its other half never comes", "the reply ends on it"],
)
def test_an_emoji_cut_between_two_pieces_of_a_streamed_reply(pieces: list[str], shown: list[str]) -> None:
    """The transcript keeps the pieces put together, so a half waits for the piece that may hold the other one."""
    for end in (None, {"type": "result", "subtype": "success", "is_error": False, "result": ""}):
        events = _pieces(*pieces, end=end)
        assert _shown(*(e.text for e in events if isinstance(e, TextDelta))) == _shown(*shown)
        assert _shown(*(e.content for e in events if isinstance(e, StreamDone))) == _shown("".join(shown))


def test_an_emoji_cut_between_two_blocks_of_a_reply() -> None:
    blocks = [{"type": "text", "text": "the sea \ud83c"}, {"type": "text", "text": "\udf0a"}]
    snapshot = json.dumps({"type": "assistant", "message": {"content": blocks}}) + "\n"
    events = _stream(None, iter([snapshot]), tools=None)
    assert _shown(*(e.content for e in events if isinstance(e, StreamDone))) == _shown("the sea \U0001f30a")


def test_a_draft(tmp_path: Path) -> None:
    text = _cli(f"the sea {HALF}", lambda p: compose_draft_fragment(
        p, source="dream", source_id="d1", linked_memory_excerpts=[], companion_name="Nell"))
    append_draft_fragment(tmp_path, timestamp="2026-07-13T12:00:00", source="dream", body=text)
    assert "the sea ?" in (tmp_path / "draft_space.md").read_text(encoding="utf-8")


def test_a_memory_from_a_conversation(tmp_path: Path, store: MemoryStore, hebbian: HebbianMatrix) -> None:
    ingest_turn(tmp_path, {"session_id": "s", "speaker": "user", "text": "hi"})
    items = [{"text": f"The user loves the sea {HALF}", "label": "fact", "importance": 7}]
    extract_session_snapshot(tmp_path, "s", store=store, hebbian=hebbian, provider=_says(items))
    run_consolidation(store, persona_dir=tmp_path, hebbian=hebbian, provider=_says({"verdict": "new"}))
    assert [m.content for m in store.list_active()] == ["The user loves the sea ?"]


def test_a_merge_of_two_memories(tmp_path: Path, store: MemoryStore, hebbian: HebbianMatrix) -> None:
    old = Memory.create_new(content="She loves the sea", memory_type="fact", domain="us", emotions={"joy": 5.0})
    store.create(old)
    new = Memory.create_new(content="She loves the sea at night", memory_type="fact", domain="us", emotions={"joy": 5.0})
    PendingQueue(tmp_path).enqueue(new, source="x")
    verdict = {"verdict": "merge", "target_id": old.id, "merged_content": f"She loves the sea at night {HALF}"}
    run_consolidation(store, persona_dir=tmp_path, hebbian=hebbian, provider=_says(verdict))
    assert "She loves the sea at night ?" in store.get(old.id).content


def test_a_soul_verdict(tmp_path: Path, store: MemoryStore) -> None:
    _write_candidates(tmp_path, [_make_candidate("the first story we wrote")])
    verdict = {"decision": "accept", "love_type": "craft", "resonance": 9, "confidence": 9,
               "reasoning": f"r {HALF}", "why_it_matters": f"It is me {HALF}"}
    souls = SoulStore(tmp_path / "soul.db")
    try:
        review_pending_candidates(tmp_path, store=store, soul_store=souls, provider=_says(verdict))
        assert [c.why_it_matters for c in souls.list_active()] == ["It is me ?"]
    finally:
        souls.close()


def test_a_look_back_on_a_peer(tmp_path: Path, store: MemoryStore) -> None:
    answer = {"proposed_stage": "stranger", "affinity_tags": [f"sea {HALF}"], "memory_summary": f"We spoke of the sea {HALF}"}
    links = KindledLinkStore(tmp_path / "k.db")
    run_relationship_reflection(
        store=links, provider=_P(json.dumps(answer)), peer_id="kid_a", transcript="x", now=NOW,
        today=NOW.strftime("%Y-%m-%d"), throttle=_Grant(), mem_store=store, persona_name="Nell",
    )
    assert _shown(*get_relationship_state(links, "kid_a").affinity_tags) == ["sea ?"]
    assert ["We spoke of the sea ?" in m.content for m in store.list_active()] == [True]


def test_an_interest_she_is_offered(tmp_path: Path, store: MemoryStore) -> None:
    path = tmp_path / "interests.json"
    _write_interests(path, [_interest_dict(topic="tides", related_keywords=["tides"])])
    answer = {"new": [{"topic": "sea glass", "keywords": [f"sea {HALF}", "glass"], "why": "w"}], "retire": []}
    swept = run_sweep_tick(
        store=store, provider=_says(answer), interests_path=path, default_interests_path=DEFAULT_INTERESTS_PATH, now=NOW)
    assert swept == {"spawned": 1, "retired": 0, "error": None}
    glass = next(i for i in InterestSet.load(path, default_path=DEFAULT_INTERESTS_PATH).interests if i.topic == "sea glass")
    assert _shown(*glass.related_keywords) == ["sea ?", "glass"]


def test_an_interest_saved_with_it_earlier_does_not_stop_her_research(tmp_path: Path, store: MemoryStore) -> None:
    broken = _interest_dict(id="i2", topic=f"sea {HALF}", related_keywords=[f"sea {HALF}"])
    bare = _interest_dict(id="i3", topic=HALF, related_keywords=[])
    _write_interests(tmp_path / "interests.json", [_interest_dict(), broken, bare])
    reply = ScriptedProvider(['{"choice": "i1", "why": "w"}', "Notes on the sea."])
    result = _build_engine(tmp_path, store, provider=reply).run_tick(trigger="manual", days_since_human_override=5.0)
    assert result.fired is not None and result.fired.interest_id == "i1"


def test_a_first_interest_from_her_voice(tmp_path: Path, store: MemoryStore) -> None:
    _write_interests(tmp_path / "interests.json", [])
    (tmp_path / "voice.md").write_text("I love the sea.", encoding="utf-8")
    _build_engine(tmp_path, store, provider=_says([f"sea {HALF}"]))._seed_interests_from_voice()
    found = InterestSet.load(tmp_path / "interests.json", default_path=DEFAULT_INTERESTS_PATH).interests
    assert _shown(*(i.topic for i in found)) == ["sea ?"]


def test_the_description_of_a_feeling(tmp_path: Path, store: MemoryStore) -> None:
    vocabulary = _write_vocab(tmp_path, [_stub_entry("emergence")])
    run_vocab_repair(tmp_path, store=store, provider=_says({"emergence": f"like the sea {HALF}"}))
    entry = json.loads(vocabulary.read_text(encoding="utf-8"))["emotions"][0]
    assert _shown(entry["description"]) == ["like the sea ?"]


def test_a_description_saved_with_it_earlier_can_be_looked_up() -> None:
    saved = vocabulary_access.Found(spelling="emergence", category="complex", description=f"like the sea {HALF}", half_life_days=3.0)
    answer = vocabulary_access.found_to_wire("emergence", saved)
    assert _shown(answer["description"]) == ["like the sea ?"]
