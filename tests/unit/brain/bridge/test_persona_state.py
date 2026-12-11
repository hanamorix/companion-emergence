"""Tests for brain.bridge.persona_state — the NellFace app's aggregator."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

from brain.bridge.persona_state import build_persona_state


def test_build_persona_state_fresh_persona_returns_safe_shape(tmp_path: Path) -> None:
    """Fresh persona dir (no DBs, no daemon_state) → 200-safe shape, never
    raises. Empty subsystems contribute empty/null values; body returns its
    default (energy=6.5, days_since_contact=999) which is the correct
    fail-soft signal for 'no contact yet.'"""
    persona_dir = tmp_path / "fresh"
    persona_dir.mkdir()
    state = build_persona_state(persona_dir)
    assert state["persona"] == "fresh"
    assert state["emotions"] == {}
    # body is computed even on empty stores — defaults shape it correctly
    assert state["body"] is not None
    assert state["body"]["energy"] == 6.5  # baseline (no saved level: the accessor's default)
    assert state["body"]["days_since_contact"] == 999.0  # "never contacted"
    assert state["interior"] == {
        "dream": None,
        "research": None,
        "heartbeat": None,
        "reflex": None,
    }
    assert state["soul_highlight"] is None
    assert state["soul_strongest"] is None
    assert state["mode"] == "live"


def test_build_persona_state_emotions_sorted_desc(tmp_path: Path, emotion_engine_stub) -> None:
    """The engine's short averages come back sorted desc by intensity, rounded to one decimal."""
    from brain.emotion.engine import Reading

    persona_dir = tmp_path / "nell"
    persona_dir.mkdir()
    emotion_engine_stub.readings = {
        "tenderness": Reading(short=6.52, long=0.0, difference=0.0, shift=0),
        "love": Reading(short=9.0, long=0.0, difference=0.0, shift=0),
        "curiosity": Reading(short=8.0, long=0.0, difference=0.0, shift=0),
        "calm": Reading(short=0.0, long=0.0, difference=0.0, shift=0),
    }

    emotions = build_persona_state(persona_dir)["emotions"]
    assert list(emotions.items()) == [("love", 9.0), ("curiosity", 8.0), ("tenderness", 6.5), ("calm", 0.0)]


def test_build_persona_state_body_block_when_memories_exist(tmp_path: Path) -> None:
    """The body block is projected when memories.db is populated."""
    from brain.memory.store import Memory, MemoryStore

    persona_dir = tmp_path / "nell"
    persona_dir.mkdir()
    store = MemoryStore(persona_dir / "memories.db")
    try:
        store.create(
            Memory.create_new(
                content="x",
                memory_type="feeling",
                domain="us",
                emotions={"peace": 7.0},
            )
        )
    finally:
        store.close()

    state = build_persona_state(persona_dir)
    body = state["body"]
    assert body is not None
    # to_dict() shape — verify the keys the panel expects
    for required in (
        "energy",
        "temperature",
        "session_hours",
        "days_since_contact",
        "body_emotions",
    ):
        assert required in body
    assert "exhaustion" not in body
    assert isinstance(body["energy"], float)
    assert isinstance(body["body_emotions"], dict)


def test_build_persona_state_interior_from_daemon_state(tmp_path: Path) -> None:
    """daemon_state.json is read directly — no LLM call. Each entry is
    returned as ``{"summary": str, "ts": str | None}`` so the UI can
    render "X ago" badges (added 2026-05-08 to make the panel feel
    live instead of static)."""
    persona_dir = tmp_path / "nell"
    persona_dir.mkdir()
    (persona_dir / "daemon_state.json").write_text(
        json.dumps(
            {
                "last_dream": {
                    "theme": "a window facing nothing",
                    "dominant_emotion": "awe",
                    "timestamp": "2026-05-08T12:00:00+00:00",
                },
                "last_research": {
                    "theme": "Lispector diagonal syntax",
                    "ts": "2026-05-08T11:30:00Z",
                },
                "last_heartbeat": {
                    "dominant_emotion": "love",
                    "intensity": 9.0,
                    "written_at": "2026-05-08T13:15:00+00:00",
                },
            }
        )
    )
    state = build_persona_state(persona_dir)
    interior = state["interior"]
    assert interior["dream"]["summary"] == "a window facing nothing"
    assert interior["dream"]["ts"] == "2026-05-08T12:00:00+00:00"
    assert interior["research"]["summary"] == "Lispector diagonal syntax"
    assert interior["research"]["ts"] == "2026-05-08T11:30:00Z"
    assert interior["heartbeat"]["summary"] == "love 9.0/10"
    assert interior["heartbeat"]["ts"] == "2026-05-08T13:15:00+00:00"
    assert interior["reflex"] is None  # not seeded


def test_build_persona_state_interior_strips_self_narrated_label(tmp_path: Path) -> None:
    """Models sometimes prefix the theme with the section name they're
    writing in (``DREAM: I was back…``). Strip it once so the UI doesn't
    show the heading twice (heading + leading prefix in body).
    """
    persona_dir = tmp_path / "nell"
    persona_dir.mkdir()
    (persona_dir / "daemon_state.json").write_text(
        json.dumps(
            {
                "last_dream": {"theme": "DREAM: I was back in every conversation"},
                "last_research": {"theme": "research — Lispector diagonal syntax"},
                "last_reflex": {"summary": "Reflex: love and grief in the same chest"},
            }
        )
    )
    state = build_persona_state(persona_dir)
    interior = state["interior"]
    assert interior["dream"]["summary"] == "I was back in every conversation"
    assert interior["research"]["summary"] == "Lispector diagonal syntax"
    assert interior["reflex"]["summary"] == "love and grief in the same chest"
    # Timestamps are nullable when the writer didn't record one.
    assert interior["dream"]["ts"] is None


def test_build_persona_state_interior_corrupt_daemon_state_fails_soft(tmp_path: Path) -> None:
    """Malformed daemon_state.json → empty interior, never raises."""
    persona_dir = tmp_path / "nell"
    persona_dir.mkdir()
    (persona_dir / "daemon_state.json").write_text("{not valid json")
    state = build_persona_state(persona_dir)
    assert state["interior"] == {
        "dream": None,
        "research": None,
        "heartbeat": None,
        "reflex": None,
    }


def _crystallize(persona_dir: Path, *moments: tuple[str, int, datetime]) -> None:
    """Store one active crystallization per (moment, resonance, crystallized_at)."""
    import uuid

    from brain.soul.crystallization import Crystallization
    from brain.soul.store import SoulStore

    store = SoulStore(persona_dir / "crystallizations.db")
    try:
        for moment, resonance, when in moments:
            store.create(
                Crystallization(
                    id=str(uuid.uuid4()),
                    moment=moment,
                    love_type="belonging",
                    why_it_matters="x",
                    who_or_what="hana",
                    resonance=resonance,
                    crystallized_at=when,
                )
            )
    finally:
        store.close()


def test_637_the_soul_highlight_is_the_newest_crystallization_and_the_strongest_is_shown_beside_it(tmp_path: Path) -> None:
    """#637: an old resonance-10 moment kept the Soul tab on itself for good. The highlight is now the newest moment, and
    the strongest (highest resonance, the most recent of a tie) is returned beside it."""
    persona_dir = tmp_path / "nell"
    persona_dir.mkdir()
    _crystallize(
        persona_dir,
        ("an earlier resonance-10 moment", 10, datetime(2026, 9, 1, tzinfo=UTC)),
        ("the later resonance-10 moment", 10, datetime(2026, 9, 10, tzinfo=UTC)),
        ("a newer resonance-7 moment", 7, datetime(2026, 11, 22, tzinfo=UTC)),
        ("a resonance-8 moment in between", 8, datetime(2026, 10, 15, tzinfo=UTC)),
    )

    state = build_persona_state(persona_dir)

    assert state["soul_highlight"]["moment"] == "a newer resonance-7 moment"
    assert state["soul_highlight"]["resonance"] == 7
    assert state["soul_strongest"]["moment"] == "the later resonance-10 moment"
    assert state["soul_strongest"]["resonance"] == 10
    assert set(state["soul_strongest"]) == set(state["soul_highlight"])


def test_637_no_strongest_moment_when_the_newest_is_also_the_strongest(tmp_path: Path) -> None:
    persona_dir = tmp_path / "nell"
    persona_dir.mkdir()
    _crystallize(
        persona_dir,
        ("an older moment", 6, datetime(2026, 9, 1, tzinfo=UTC)),
        ("the newest moment, also the strongest", 9, datetime(2026, 11, 22, tzinfo=UTC)),
    )

    state = build_persona_state(persona_dir)

    assert state["soul_highlight"]["moment"] == "the newest moment, also the strongest"
    assert state["soul_strongest"] is None


def test_637_two_moments_crystallized_at_the_same_time_show_the_stronger_one(tmp_path: Path) -> None:
    persona_dir = tmp_path / "nell"
    persona_dir.mkdir()
    when = datetime(2026, 11, 22, tzinfo=UTC)
    _crystallize(persona_dir, ("the weaker one", 6, when), ("the stronger one", 8, when))

    state = build_persona_state(persona_dir)

    assert state["soul_highlight"]["moment"] == "the stronger one"
    assert state["soul_strongest"] is None


def test_build_persona_state_does_not_raise_on_corrupt_dbs(tmp_path: Path) -> None:
    """Junk-byte memories.db / crystallizations.db files still return safe shape."""
    persona_dir = tmp_path / "nell"
    persona_dir.mkdir()
    (persona_dir / "memories.db").write_bytes(b"not actually sqlite")
    (persona_dir / "crystallizations.db").write_bytes(b"junk")
    state = build_persona_state(persona_dir)
    # All fields present, none raised
    assert "emotions" in state
    assert "body" in state
    assert "interior" in state
    assert "soul_highlight" in state
    assert state["soul_strongest"] is None
    assert state["mode"] == "live"


def test_build_persona_state_connection_block(tmp_path: Path) -> None:
    """Connection block reads provider from persona_config and the model from the chat job's tunables line
    (the id it runs now, plus the picker word it means). last_heartbeat_at comes from heartbeat_state.json."""
    from brain.persona_config import PersonaConfig

    persona_dir = tmp_path / "nell"
    persona_dir.mkdir()
    PersonaConfig(provider="claude-cli", user_name="Hana").save(persona_dir / "persona_config.json")
    (persona_dir / "heartbeat_state.json").write_text(
        '{"last_tick_at": "2026-05-06T13:00:00Z", "tick_count": 5}'
    )

    state = build_persona_state(persona_dir)
    conn = state["connection"]
    assert conn["provider"] == "claude-cli"
    assert conn["model"] == "claude-sonnet-5" and conn["model_choice"] == "sonnet"
    assert conn["last_heartbeat_at"] == "2026-05-06T13:00:00Z"


def test_build_persona_state_connection_block_missing_files_safe(tmp_path: Path) -> None:
    """No persona_config + no heartbeat_state → connection block has Nones,
    never raises."""
    persona_dir = tmp_path / "nell"
    persona_dir.mkdir()
    state = build_persona_state(persona_dir)
    conn = state["connection"]
    # PersonaConfig.load returns defaults when missing; provider is the
    # default ("claude-cli" per DEFAULT_PROVIDER).
    assert conn["provider"] == "claude-cli"  # default
    assert conn["model"] == "claude-sonnet-5"
    assert conn["last_heartbeat_at"] is None


def test_build_persona_state_connection_block_includes_notes_fields(tmp_path: Path) -> None:
    """The Connection panel's NotesToggle reads notes_enabled/notes_folder from
    the state poll. A persisted notes_enabled=True must survive into the
    connection block, or the toggle silently resets to off on every app load
    (live user report, 2026-07-04)."""
    from brain.persona_config import PersonaConfig

    persona_dir = tmp_path / "nell"
    persona_dir.mkdir()
    PersonaConfig(
        provider="claude-cli",
        user_name="Hana",
        notes_enabled=True,
        notes_folder=str(tmp_path / "Nell Notes"),
    ).save(persona_dir / "persona_config.json")

    conn = build_persona_state(persona_dir)["connection"]
    assert conn["notes_enabled"] is True
    assert conn["notes_folder"] == str(tmp_path / "Nell Notes")


def test_build_persona_state_connection_block_notes_default_off(tmp_path: Path) -> None:
    """Fresh persona (no config file) → notes fields present and off/None."""
    persona_dir = tmp_path / "nell"
    persona_dir.mkdir()
    conn = build_persona_state(persona_dir)["connection"]
    assert conn["notes_enabled"] is False
    assert conn["notes_folder"] is None


# ── recovering flag (Phase 3.A) ───────────────────────────────────────────────


def test_recovering_false_on_fresh_persona_dir(tmp_path: Path) -> None:
    """No active_conversations/ → recovering is False."""
    persona_dir = tmp_path / "nell"
    persona_dir.mkdir()
    state = build_persona_state(persona_dir)
    assert state["recovering"] is False


def test_recovering_true_when_orphan_buffer_exists(tmp_path: Path) -> None:
    """A buffer with no matching live session means recovery is in flight."""
    from brain.chat.session import reset_registry

    persona_dir = tmp_path / "nell"
    persona_dir.mkdir()
    # Orphan buffer — directory + turns.jsonl, no in-memory session.
    sid_dir = persona_dir / "active_conversations" / "orphan-from-prev-run"
    sid_dir.mkdir(parents=True)
    (sid_dir / "turns.jsonl").write_text('{"speaker":"user","text":"hi"}\n', encoding="utf-8")

    reset_registry()
    try:
        state = build_persona_state(persona_dir)
        assert state["recovering"] is True
    finally:
        reset_registry()


def test_recovering_false_when_only_live_session_buffer(tmp_path: Path) -> None:
    """A buffer for an in-memory session (live chat) is NOT recovery."""
    from brain.chat.session import all_sessions, create_session, reset_registry

    persona_dir = tmp_path / "nell"
    persona_dir.mkdir()

    reset_registry()
    try:
        sess = create_session(persona_name="nell")
        sid_dir = persona_dir / "active_conversations" / sess.session_id
        sid_dir.mkdir(parents=True)
        (sid_dir / "turns.jsonl").write_text(
            '{"speaker":"user","text":"hello"}\n', encoding="utf-8"
        )
        # Sanity: session is in the registry.
        assert any(s.session_id == sess.session_id for s in all_sessions())

        state = build_persona_state(persona_dir)
        assert state["recovering"] is False
    finally:
        reset_registry()


def test_recovering_true_when_orphan_alongside_live(tmp_path: Path) -> None:
    """Mixed state: a live chat AND an orphan buffer → still recovering."""
    from brain.chat.session import create_session, reset_registry

    persona_dir = tmp_path / "nell"
    persona_dir.mkdir()

    reset_registry()
    try:
        sess = create_session(persona_name="nell")
        live_dir = persona_dir / "active_conversations" / sess.session_id
        live_dir.mkdir(parents=True)
        (live_dir / "turns.jsonl").write_text('{"speaker":"user","text":"hi"}\n', encoding="utf-8")
        orphan_dir = persona_dir / "active_conversations" / "orphan-id"
        orphan_dir.mkdir(parents=True)
        (orphan_dir / "turns.jsonl").write_text(
            '{"speaker":"user","text":"old"}\n', encoding="utf-8"
        )

        state = build_persona_state(persona_dir)
        assert state["recovering"] is True
    finally:
        reset_registry()


# ── Task 10.1: felt_time_recovered flag ───────────────────────────────────────


def test_persona_state_felt_time_recovered_false_when_no_state_file(tmp_path: Path) -> None:
    """No felt_time_state.json → flag is False (not yet replayed)."""
    persona_dir = tmp_path / "nell"
    persona_dir.mkdir()
    state = build_persona_state(persona_dir)
    assert state["felt_time_recovered"] is False


def test_persona_state_felt_time_recovered_false_when_replayed_not_set(tmp_path: Path) -> None:
    """State file exists with replayed=False → flag is False."""
    from brain.felt_time.state import FeltTimeState, persist

    persona_dir = tmp_path / "nell"
    persona_dir.mkdir()
    persist(
        FeltTimeState(
            lived_age_hours=1.0, last_tick_ts="2026-05-17T22:00:00+00:00", replayed=False
        ),
        persona_dir,
    )
    state = build_persona_state(persona_dir)
    assert state["felt_time_recovered"] is False


def test_persona_state_includes_felt_time_recovered_when_state_was_replayed(tmp_path: Path) -> None:
    """State file with replayed=True → flag is True."""
    from brain.felt_time.state import FeltTimeState, persist

    persona_dir = tmp_path / "nell"
    persona_dir.mkdir()
    persist(FeltTimeState(lived_age_hours=0.0, replayed=True), persona_dir)
    state = build_persona_state(persona_dir)
    assert state["felt_time_recovered"] is True


def test_persona_state_clears_felt_time_recovered_after_tick(tmp_path: Path) -> None:
    """After a tick, replayed=False is persisted → flag becomes False."""
    from brain.felt_time import FeltTime, TickContext
    from brain.felt_time.lived_age import IntensityDrivers

    persona_dir = tmp_path / "nell"
    persona_dir.mkdir()
    # Seed a dream log so load_or_recover triggers replay (replayed=True).
    (persona_dir / "dreams.log.jsonl").write_text(
        '{"timestamp": "2026-05-17T20:00:00Z", "dream_id": "m-1"}\n'
    )
    # Construct via FeltTime (which calls load_or_recover internally).
    ft = FeltTime(persona_dir=persona_dir)
    assert ft.get_state().replayed is True  # precondition

    ft.tick(
        TickContext(
            now_iso="2026-05-17T22:00:00+00:00",
            heartbeats_in_tick=1,
            chat_turns_in_tick=0,
            reflex_firings_in_tick=0,
            wall_clock_s_in_tick=900.0,
            drivers=IntensityDrivers(),
        )
    )

    state = build_persona_state(persona_dir)
    assert state["felt_time_recovered"] is False


# ── narrative-memory recovered flag (Phase 8.2) ───────────────────────────────


def test_persona_state_narrative_memory_recovered_true_when_state_replayed(
    tmp_path: Path,
) -> None:
    """When ArcsState.replayed=True (state rebuilt from JSONL log on bridge
    startup), the bridge persona-state payload reports it so the frontend can
    show a recovery banner — mirroring the felt-time flag.

    Trigger replay by writing an arcs log with no matching state file; on the
    next load_or_recover() the state is reconstructed from the log and
    .replayed is True.
    """
    from brain.bridge.persona_state import build_persona_state
    from brain.narrative_memory.state import append_event

    persona_dir = tmp_path / "nell"
    persona_dir.mkdir()

    append_event(
        persona_dir,
        {
            "event": "arc_opened",
            "arc_id": "arc_recovered",
            "seed_anchor_type": "dream",
            "seed_anchor_ref": "dream_evt_1",
            "seed_memory_ids": ["mem_seed"],
            "title": "recovered arc",
            "ts_iso": "2026-05-19T10:00:00+00:00",
            "lived_age_hours": 412.0,
        },
    )

    state = build_persona_state(persona_dir)
    assert state["narrative_memory_recovered"] is True


def test_persona_state_narrative_memory_recovered_false_on_fresh_persona(
    tmp_path: Path,
) -> None:
    """Fresh persona dir → narrative_memory_recovered is False."""
    from brain.bridge.persona_state import build_persona_state

    persona_dir = tmp_path / "nell"
    persona_dir.mkdir()

    state = build_persona_state(persona_dir)
    assert state["narrative_memory_recovered"] is False


# ── Task 10.A2: connection block exposes user_pronouns preset key ─────────────


def test_connection_includes_user_pronouns_preset_key(tmp_path: Path) -> None:
    """Connection block includes user_pronouns as a preset key when configured."""
    import json

    from brain.pronouns import PRESETS, to_dict

    persona_dir = tmp_path / "nell"
    persona_dir.mkdir()
    (persona_dir / "persona_config.json").write_text(json.dumps(
        {"provider": "fake", "model": "sonnet", "user_pronouns": to_dict(PRESETS["he/him"])}
    ))

    state = build_persona_state(persona_dir)
    conn = state["connection"]
    assert conn["user_pronouns"] == "he/him"


def test_connection_user_pronouns_none_when_unset(tmp_path: Path) -> None:
    """Connection block has user_pronouns=None when persona_config has no pronouns."""
    import json

    persona_dir = tmp_path / "nell"
    persona_dir.mkdir()
    (persona_dir / "persona_config.json").write_text(
        json.dumps({"provider": "fake", "model": "sonnet"})
    )

    state = build_persona_state(persona_dir)
    conn = state["connection"]
    assert conn["user_pronouns"] is None


def test_connection_includes_kindled_link_fields(tmp_path: Path) -> None:
    """Connection block surfaces kindled_link_enabled + kindled_relay_url from config."""
    import json

    persona_dir = tmp_path / "nell"
    persona_dir.mkdir()
    (persona_dir / "persona_config.json").write_text(
        json.dumps({
            "provider": "fake",
            "model": "sonnet",
            "kindled_link_enabled": True,
            "kindled_relay_url": "http://127.0.0.1:9000",
        })
    )

    from brain.bridge.persona_state import build_persona_state

    conn = build_persona_state(persona_dir)["connection"]
    assert conn["kindled_link_enabled"] is True
    assert conn["kindled_relay_url"] == "http://127.0.0.1:9000"


# ── the panels read the engine's short averages ───


def _stub_reading(short: float):
    from brain.emotion.engine import Reading

    return Reading(short=short, long=0.0, difference=0.0, shift=0)


def _seed_stored_emotions(persona_dir: Path) -> None:
    from brain.memory.store import Memory, MemoryStore

    store = MemoryStore(persona_dir / "memories.db")
    try:
        store.create(
            Memory.create_new(
                content="stored",
                memory_type="fact",
                domain="us",
                emotions={"joy": 9.0, "rest_need": 9.0, "love": 1.0},
            )
        )
    finally:
        store.close()


def test_build_emotions_shows_a_present_zero_and_omits_an_absent_name(tmp_path: Path, emotion_engine_stub) -> None:
    from brain.bridge.persona_state import _build_emotions

    _seed_stored_emotions(tmp_path)  # the stored joy 9.0 must not appear
    emotion_engine_stub.readings = {"calm": _stub_reading(0.0), "love": _stub_reading(6.25), "awe": _stub_reading(3.04)}
    result = _build_emotions(tmp_path)
    assert result == {"love": 6.2, "awe": 3.0, "calm": 0.0}
    assert list(result) == ["love", "awe", "calm"]
    assert "joy" not in result


def test_build_emotions_with_an_empty_read_is_empty(tmp_path: Path, emotion_engine_stub) -> None:
    from brain.bridge.persona_state import _build_emotions

    _seed_stored_emotions(tmp_path)
    assert _build_emotions(tmp_path) == {}


def test_build_body_omits_absent_body_emotions_and_never_shows_nan(tmp_path: Path, emotion_engine_stub) -> None:
    import math

    from brain.bridge.persona_state import _build_body

    _seed_stored_emotions(tmp_path)  # stored rest_need 9.0 must not appear
    emotion_engine_stub.readings = {"arousal": _stub_reading(6.0), "love": _stub_reading(8.0)}
    body = _build_body(tmp_path, now=datetime(2026, 11, 4, 12, 0, tzinfo=UTC))
    assert body is not None
    assert body["body_emotions"] == {"arousal": 6.0}
    for key in ("energy", "temperature", "session_hours", "days_since_contact"):
        assert not math.isnan(body[key])


def _body_numbers(tmp_path: Path, stub, readings: dict[str, float], high: set[str]) -> tuple[float, int]:
    from brain.bridge.persona_state import _build_body

    stub.high = set(high)
    stub.readings = {n: _stub_reading(v) for n, v in readings.items()}
    body = _build_body(tmp_path, now=datetime(2026, 11, 4, 12, 0, tzinfo=UTC))
    assert body is not None
    return body["energy"], body["temperature"]


def test_build_body_temperature_follows_the_engines_predicate_not_a_level_and_energy_follows_neither(
    tmp_path: Path, emotion_engine_stub
) -> None:
    energy, temperature = _body_numbers(tmp_path, emotion_engine_stub, {}, set())
    top = {"rest_need": 10.0, "desire": 10.0, "love": 10.0, "touch_hunger": 10.0}
    assert _body_numbers(tmp_path, emotion_engine_stub, top, set()) == (energy, temperature)
    low = {"rest_need": 0.5, "desire": 0.5, "love": 0.5, "touch_hunger": 0.5}
    # desire and love warm (+2), touch_hunger cools (-1); rest_need high no longer lowers the energy.
    assert _body_numbers(tmp_path, emotion_engine_stub, low, set(low)) == (energy, temperature + 1)


def test_build_body_energy_is_the_saved_level_to_one_decimal(tmp_path: Path, emotion_engine_stub) -> None:
    from brain.bridge.persona_state import _build_body
    from brain.felt_time.state import FeltTimeState, persist

    persist(FeltTimeState(energy_level=6.326923076923077), tmp_path)
    body = _build_body(tmp_path, now=datetime(2026, 11, 4, 12, 0, tzinfo=UTC))
    assert body is not None
    assert body["energy"] == 6.3


# ── the feeling names the frontend's expressions read instead of their own levels (HR1 item 4) ───


def test_build_feels_high_lists_exactly_the_read_names_the_engine_calls_high(
    tmp_path: Path, emotion_engine_stub
) -> None:
    from brain.bridge.persona_state import _build_feels_high

    emotion_engine_stub.readings = {
        "love": _stub_reading(0.5),
        "desire": _stub_reading(0.4),
        "arousal": _stub_reading(9.9),
        "awe": _stub_reading(3.0),
    }
    # `grief` is high for the stub but the read does not return it: it must not appear. `arousal` is read at 9.9 but the
    # engine does not call it high: it must not appear either (no level is compared here).
    emotion_engine_stub.high = {"love", "desire", "grief"}
    assert _build_feels_high(tmp_path) == ["desire", "love"]


def test_build_feels_high_with_nothing_high_or_an_empty_read_is_an_empty_list(
    tmp_path: Path, emotion_engine_stub
) -> None:
    from brain.bridge.persona_state import _build_feels_high

    emotion_engine_stub.readings = {"love": _stub_reading(9.0)}
    assert _build_feels_high(tmp_path) == []
    emotion_engine_stub.readings = {}
    emotion_engine_stub.high = {"love"}
    assert _build_feels_high(tmp_path) == []


def test_build_feels_high_never_raises_and_is_none_when_the_engine_cannot_be_asked(
    tmp_path: Path, monkeypatch
) -> None:
    from brain.bridge.persona_state import _build_feels_high
    from brain.emotion import engine

    def boom(persona_dir: Path):
        raise RuntimeError("no engine")

    monkeypatch.setattr(engine, "engine_for", boom)
    assert _build_feels_high(tmp_path) is None


def test_build_persona_state_carries_the_feels_high_key(tmp_path: Path, emotion_engine_stub) -> None:
    emotion_engine_stub.readings = {"love": _stub_reading(0.5), "awe": _stub_reading(3.0)}
    emotion_engine_stub.high = {"love"}
    state = build_persona_state(tmp_path)
    assert state["feels_high"] == ["love"]
