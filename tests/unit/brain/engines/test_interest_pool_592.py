"""#592: research's eligible-interest pool must be able to grow, not only shrink.

Two causes, both through the real heartbeat tick:

1. Research tangents were spawned with no keywords, and the heartbeat's pull bump matches keywords only, so a tangent
   sat at its seed pull (5.0) below the research threshold (6.0) forever.
2. Chat memories reach ``memories.db`` through the pending queue, which the consolidation gate drains AFTER the bump
   ran, keeping their original ``created_at``; the bump's created-since-last-tick window never saw them.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from brain.bridge.provider import FakeProvider
from brain.engines._interests import InterestSet, spawn_interest
from brain.engines.consolidation import Decision
from brain.engines.heartbeat import HeartbeatConfig, HeartbeatEngine, HeartbeatState
from brain.ingest.buffer import ingest_turn
from brain.memory.hebbian import HebbianMatrix
from brain.memory.pending import route_write
from brain.memory.store import Memory, MemoryStore
from brain.search.base import NoopWebSearcher

_REPO = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").exists())
DEFAULT_REFLEX_ARCS_PATH = _REPO / "brain" / "engines" / "default_reflex_arcs.json"
DEFAULT_INTERESTS_PATH = _REPO / "brain" / "engines" / "default_interests.json"


@pytest.fixture(autouse=True)
def _no_real_claude(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every tier provider the tick builds is a FakeProvider, and the consolidation gate promotes every candidate (its
    Haiku classifier would otherwise judge a FakeProvider echo)."""
    monkeypatch.setattr("brain.engines.heartbeat.build_tier_provider", lambda persona_dir, tier: FakeProvider())
    monkeypatch.setattr("brain.engines.research.build_tier_provider", lambda persona_dir, tier: FakeProvider())
    monkeypatch.setattr(
        "brain.engines.consolidation._make_haiku_classifier", lambda sessions: lambda _c, _ctx: Decision("new")
    )


def _interest(id_: str, topic: str, pull: float, keywords: list[str]) -> dict:
    return {
        "id": id_,
        "topic": topic,
        "pull_score": pull,
        "scope": "either",
        "related_keywords": keywords,
        "notes": "",
        "first_seen": "2026-01-01T00:00:00Z",
        "last_fed": "2026-01-01T00:00:00Z",
        "last_researched_at": None,
        "feed_count": 1,
        "source_types": ["manual"],
    }


def _setup(tmp_path: Path, interests: list[dict], **config) -> None:
    (tmp_path / "interests.json").write_text(json.dumps({"version": 1, "interests": interests}), encoding="utf-8")
    HeartbeatConfig(
        **{"reflex_enabled": False, "research_enabled": False, "interest_bump_per_match": 0.5, **config}
    ).save(tmp_path / "heartbeat_config.json")


def _engine(tmp_path: Path, store: MemoryStore, hm: HebbianMatrix, provider: FakeProvider) -> HeartbeatEngine:
    return HeartbeatEngine(
        store=store,
        hebbian=hm,
        provider=provider,
        state_path=tmp_path / "heartbeat_state.json",
        config_path=tmp_path / "heartbeat_config.json",
        dream_log_path=tmp_path / "dreams.log.jsonl",
        heartbeat_log_path=tmp_path / "heartbeats.log.jsonl",
        reflex_arcs_path=tmp_path / "reflex_arcs.json",
        reflex_log_path=tmp_path / "reflex_log.json",
        reflex_default_arcs_path=DEFAULT_REFLEX_ARCS_PATH,
        searcher=NoopWebSearcher(),
        interests_path=tmp_path / "interests.json",
        research_log_path=tmp_path / "research_log.json",
        default_interests_path=DEFAULT_INTERESTS_PATH,
        persona_name="Nell",
        persona_system_prompt="You are Nell.",
    )


def _chat_memory(content: str, *, created_at: datetime | None = None) -> Memory:
    mem = Memory.create_new(
        content=content,
        memory_type="fact",
        domain="brain",
        emotions={"love": 5.0},
        tags=["auto_ingest", "conversation", "fact"],
        metadata={"source_summary": "conversation:sess-592"},
    )
    # Default: a minute ago, after the last tick and before this one. The bump's window ends at the tick's start, and
    # Windows' ~15 ms clock can give a row made just before run_tick the tick's own timestamp.
    mem.created_at = created_at or datetime.now(UTC) - timedelta(minutes=1)
    return mem


def _set_last_tick(tmp_path: Path, when: datetime) -> None:
    path = tmp_path / "heartbeat_state.json"
    state = (HeartbeatState.load(path) if path.exists() else None) or HeartbeatState.fresh("manual")
    state.last_tick_at = when
    state.save(path)


def _pull(tmp_path: Path, topic: str) -> float:
    found = InterestSet.load(tmp_path / "interests.json", default_path=DEFAULT_INTERESTS_PATH).find_by_topic(topic)
    assert found is not None, topic
    return found.pull_score


# ── cause 1: tangents get keywords ───────────────────────────────────────────────


def test_spawn_interest_with_no_keywords_derives_them_from_the_topic() -> None:
    interests, created = spawn_interest(
        InterestSet(interests=()),
        topic="the history of lighthouse keepers in Maine",
        keywords=(),
        why="tangent",
        origin="side_quest",
        now=datetime.now(UTC),
    )
    assert created
    kws = interests.interests[0].related_keywords
    assert {"lighthouse", "keepers", "maine"} <= set(kws)
    assert not {"the", "of", "in"} & set(kws)
    assert len(kws) <= 5


@pytest.mark.parametrize(
    ("topic", "expected"),
    [
        ("what happens to memory when we sleep", ("memory", "sleep")),
        ("where rivers go underground", ("rivers", "underground")),
        ("why there are more stars than we see", ("stars",)),
        ("the sea and its art", ("sea", "art")),
        ("let's map the tides", ("map", "tides")),
        # A piece of a possessive ("s") would match "it's" and "that's" in any chat.
        ("Maine's lighthouse keepers", ("maine", "lighthouse", "keepers")),
        ("why cats don\u2019t swim", ("cats", "swim")),  # a contraction is a function word
        ("3D maps of world war 2 in 1944", ("3d", "maps", "world", "war", "1944")),  # digits count; a lone "2" says nothing
        ("हिन्दी कविता", ("हिन्दी", "कविता")),  # "Hindi poetry": its vowel signs are part of the word
    ],
)
def test_derived_keywords_leave_out_words_that_match_any_conversation(topic: str, expected: tuple[str, ...]) -> None:
    """ToT's review of #887: "when", "where", "there", "more" would bump an interest on nearly any chat. Short content
    words stay: the match is by whole word, so "sea" no longer needs a length floor to keep it out of "season"."""
    from brain.engines._interests import derive_topic_keywords

    assert derive_topic_keywords(topic) == expected


def test_research_tangent_becomes_researchable_through_the_heartbeat(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """ORGAN-DOD (#592 acceptance 1): a tangent spawned by a heartbeat-driven research fire gains pull from later chat
    that reaches memories.db through the pending queue, and becomes eligible for research."""

    class ScriptedProvider(FakeProvider):
        def __init__(self, replies: list[str]) -> None:
            self._replies = replies
            self.calls = 0

        def generate(self, prompt: str, *, system: str | None = None) -> str:
            self.calls += 1
            return self._replies[min(self.calls - 1, len(self._replies) - 1)]

    provider = ScriptedProvider(
        [
            '{"choice": "i1", "why": "it connects"}',
            "NOTES:\nlights\n\nMEMORY:\nI followed the thread.\n\nVERDICT:\nspawn: lighthouse keepers",
        ]
    )
    monkeypatch.setattr("brain.engines.heartbeat.build_tier_provider", lambda persona_dir, tier: provider)
    _setup(
        tmp_path,
        [_interest("i1", "coastal navigation", 7.0, ["navigation"])],
        research_enabled=True,
        research_days_since_human_min=1.5,
    )
    store = MemoryStore(tmp_path / "memories.db")
    hm = HebbianMatrix(":memory:")
    try:
        old = Memory.create_new(content="we talked long ago", memory_type="conversation", domain="us", emotions={})
        old.created_at = datetime.now(UTC) - timedelta(days=3)
        store.create(old)
        ingest_turn(tmp_path, {"speaker": "user", "text": "hi", "ts": old.created_at.isoformat()})
        _set_last_tick(tmp_path, datetime.now(UTC) - timedelta(hours=1))
        engine = _engine(tmp_path, store, hm, provider)

        assert engine.run_tick(trigger="manual", dry_run=False).research_fired == "coastal navigation"
        assert _pull(tmp_path, "lighthouse keepers") == pytest.approx(5.0)

        # Two later chats mention it, each through the pending queue; each tick bumps it once (0.5). The bump runs before
        # the research step, so the tick that lifts it to the threshold (6.0) also researches it.
        fired = []
        for _ in range(2):
            _set_last_tick(tmp_path, datetime.now(UTC) - timedelta(minutes=10))
            route_write(store, _chat_memory("Hana told me about an old lighthouse on the coast"), source="ingest")
            fired.append(engine.run_tick(trigger="manual", dry_run=False).research_fired)

        assert fired == [None, "lighthouse keepers"]
        assert _pull(tmp_path, "lighthouse keepers") == pytest.approx(6.0)
    finally:
        store.close()
        hm.close()


_STILL_MATCHES = pytest.mark.no_base_failure(
    reason="a real mention main's substring match already finds; pins that whole-word matching still finds it"
)


@pytest.mark.parametrize(
    ("content", "bumped"),
    [
        ("let's start over tomorrow", False),  # "star" inside "start": not a mention
        pytest.param("the stars were out", True, marks=_STILL_MATCHES),  # a plural is the same word
        pytest.param("a star, low on the horizon", True, marks=_STILL_MATCHES),
        # a keyword of several words matches them in a row
        pytest.param("we kept talking about the night sky", True, marks=_STILL_MATCHES),
        ("the sky at night, starting late", False),  # neither "night sky" in a row nor "star" as a word
        ("the night skyline", False),
        pytest.param("reading 1984 again", True, marks=_STILL_MATCHES),  # a number is a word too
    ],
)
def test_the_bump_matches_whole_words_not_substrings(tmp_path: Path, content: str, bumped: bool) -> None:
    """ToT's review of #887: the bump was a substring test, so a keyword hit inside any longer word ("star" in "start").

    The memory is written straight to the store (a direct write the created-since-last-tick window sees), so each
    no-bump case also fails on main's substring match."""
    _setup(tmp_path, [_interest("i1", "star charts", 5.0, ["star", "night sky", "1984"])])
    store = MemoryStore(tmp_path / "memories.db")
    hm = HebbianMatrix(":memory:")
    try:
        _set_last_tick(tmp_path, datetime.now(UTC) - timedelta(hours=1))
        store.create(_chat_memory(content), fold=False)

        result = _engine(tmp_path, store, hm, FakeProvider()).run_tick(trigger="manual", dry_run=False)

        assert result.interests_bumped == int(bumped)
        assert _pull(tmp_path, "star charts") == pytest.approx(5.5 if bumped else 5.0)
    finally:
        store.close()
        hm.close()


@pytest.mark.no_base_failure(
    reason="main's substring match already finds these; pins that matching by word still does in scripts without spaces"
)
@pytest.mark.parametrize(
    ("keyword", "content"),
    [
        ("東京", "東京に行った"),  # Japanese: "Tokyo" in "went to Tokyo"
        ("灯台", "灯台が好きです"),  # Japanese: "lighthouse" in "I like lighthouses"
        ("灯塔", "我们聊了灯塔的历史"),  # Chinese: "lighthouse" in "we talked about the history of lighthouses"
        ("บ้าน", "ที่บ้านของฉัน"),  # Thai: "house" in "at my house"
        ("서울", "서울에서 만났다"),  # Korean: "Seoul" with its particle, "met in Seoul"
        ("NASA", "NASAのロケット"),  # a Latin word with Japanese right after it: "NASA's rocket"
        ("AI研究", "昨日はAI研究の話をした"),  # one keyword in both scripts: "AI research"
    ],
)
def test_the_bump_finds_a_keyword_in_a_script_written_without_spaces(tmp_path: Path, keyword: str, content: str) -> None:
    """ToT's second review of #887: an unbroken run of characters was one word, so these interests could never gain pull."""
    _setup(tmp_path, [_interest("i1", "travel plans", 5.0, [keyword])])
    store = MemoryStore(tmp_path / "memories.db")
    hm = HebbianMatrix(":memory:")
    try:
        _set_last_tick(tmp_path, datetime.now(UTC) - timedelta(hours=1))
        store.create(_chat_memory(content), fold=False)

        assert _engine(tmp_path, store, hm, FakeProvider()).run_tick(trigger="manual", dry_run=False).interests_bumped == 1
    finally:
        store.close()
        hm.close()


def test_keywordless_interest_already_on_disk_is_bumped_by_its_topic_words(tmp_path: Path) -> None:
    """Tangents saved before the fix have no keywords; they must not stay frozen at 5.0."""
    _setup(tmp_path, [_interest("old", "lighthouse keepers", 5.0, [])])
    store = MemoryStore(tmp_path / "memories.db")
    hm = HebbianMatrix(":memory:")
    try:
        _set_last_tick(tmp_path, datetime.now(UTC) - timedelta(hours=1))
        store.create(_chat_memory("we read about an old lighthouse and its logs"))

        result = _engine(tmp_path, store, hm, FakeProvider()).run_tick(trigger="manual", dry_run=False)

        assert result.interests_bumped == 1
        assert _pull(tmp_path, "lighthouse keepers") == pytest.approx(5.5)
    finally:
        store.close()
        hm.close()


# ── cause 2: chat that arrives through the pending queue bumps interests ──────────


def test_chat_memory_through_the_pending_queue_bumps_a_matching_interest(tmp_path: Path) -> None:
    """A chat memory made since the last tick waits in the pending queue; the tick that commits it bumps the interest."""
    _setup(tmp_path, [_interest("i1", "lispector", 5.0, ["lispector", "clarice"])])
    store = MemoryStore(tmp_path / "memories.db")
    hm = HebbianMatrix(":memory:")
    try:
        _set_last_tick(tmp_path, datetime.now(UTC) - timedelta(hours=1))
        mem = _chat_memory("Hana sent me a passage about clarice lispector today")
        route_write(store, mem, source="ingest")
        assert store.get(mem.id, bump=False) is None, "the chat memory must arrive through the pending queue"

        result = _engine(tmp_path, store, hm, FakeProvider()).run_tick(trigger="manual", dry_run=False)

        assert store.get(mem.id, bump=False) is not None, "the tick's consolidation gate commits it"
        assert result.interests_bumped == 1
        assert _pull(tmp_path, "lispector") == pytest.approx(5.5)
    finally:
        store.close()
        hm.close()


def test_a_memory_committed_from_the_queue_bumps_once_not_every_tick(tmp_path: Path) -> None:
    _setup(tmp_path, [_interest("i1", "lispector", 5.0, ["lispector"])])
    store = MemoryStore(tmp_path / "memories.db")
    hm = HebbianMatrix(":memory:")
    try:
        _set_last_tick(tmp_path, datetime.now(UTC) - timedelta(minutes=15))
        route_write(store, _chat_memory("lispector again", created_at=datetime.now(UTC) - timedelta(days=2)), source="ingest")
        engine = _engine(tmp_path, store, hm, FakeProvider())

        assert engine.run_tick(trigger="manual", dry_run=False).interests_bumped == 1
        assert engine.run_tick(trigger="manual", dry_run=False).interests_bumped == 0
        assert _pull(tmp_path, "lispector") == pytest.approx(5.5)
    finally:
        store.close()
        hm.close()


@pytest.mark.no_base_failure(
    reason="guards the double count #887's first commit introduced by moving the bump after the gate; main bumps "
    "before the gate, so it cannot count a row the gate touches twice"
)
def test_a_memory_the_gate_touches_mid_tick_bumps_once_across_ticks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """ToT's review of #887: a recalled memory's queued re-appraisal makes the gate move its created_at to now, after the
    tick started. The bump's window must end at the tick's start, or the row counts in this tick and again in the next."""
    from brain.engines.consolidation import Reappraisal
    from brain.memory.pending import PendingQueue
    from tests.unit.brain.emotion._engine_support import make_live

    monkeypatch.setattr(
        "brain.engines.consolidation._make_haiku_reappraiser",
        lambda sessions, persona_dir=None: lambda memory: Reappraisal(importance=memory.importance),
    )
    make_live(tmp_path, datetime(2030, 1, 1, tzinfo=UTC))
    _setup(tmp_path, [_interest("i1", "lispector", 5.0, ["lispector"])])
    store = MemoryStore(tmp_path / "memories.db")
    hm = HebbianMatrix(":memory:")
    try:
        old = _chat_memory("we talked about lispector", created_at=datetime.now(UTC) - timedelta(days=30))
        store.create(old, fold=False)
        _set_last_tick(tmp_path, datetime.now(UTC) - timedelta(minutes=15))
        PendingQueue(tmp_path).enqueue_reappraisal(old.id, source="recall")
        engine = _engine(tmp_path, store, hm, FakeProvider())

        bumped = [engine.run_tick(trigger="manual", dry_run=False).interests_bumped for _ in range(3)]

        assert store.get(old.id, bump=False).created_at > datetime.now(UTC) - timedelta(minutes=5)  # the gate touched it
        assert sum(bumped) == 1, bumped
        assert _pull(tmp_path, "lispector") == pytest.approx(5.5)
    finally:
        store.close()
        hm.close()


def test_chat_memory_committed_late_from_the_queue_still_bumps(tmp_path: Path) -> None:
    """A candidate made long before the last tick (the gate deferred it, e.g. through an expired login) still bumps the
    interest on the tick that finally commits it: its old created_at must not hide it."""
    _setup(tmp_path, [_interest("i1", "lispector", 5.0, ["lispector"])])
    store = MemoryStore(tmp_path / "memories.db")
    hm = HebbianMatrix(":memory:")
    try:
        _set_last_tick(tmp_path, datetime.now(UTC) - timedelta(minutes=15))
        old = _chat_memory("more lispector", created_at=datetime.now(UTC) - timedelta(days=2))
        route_write(store, old, source="ingest")

        result = _engine(tmp_path, store, hm, FakeProvider()).run_tick(trigger="manual", dry_run=False)

        assert store.get(old.id, bump=False) is not None
        assert result.interests_bumped == 1
        assert _pull(tmp_path, "lispector") == pytest.approx(5.5)
    finally:
        store.close()
        hm.close()
