import json
from datetime import UTC, datetime

import pytest

from brain.notes.runner import make_note_and_wire


class _Cfg:
    notes_enabled = True
    user_name = "Hana"

    def __init__(self, folder):
        self.notes_folder = folder


class _Provider:
    def complete(self, prompt):
        return json.dumps({"subject": "the sea", "body": "I dreamt of the sea and thought of you."})


def test_compose_runs_inside_held_slot(tmp_path):
    # The LLM compose call MUST run while the background throttle slot is held
    # (so the concurrency cap + chat-yield apply to it), exactly like maker.
    # Pre-fix notes released the slot before compose (defer #57) → compose ran
    # unthrottled. Probe the inflight count from inside provider.complete.
    from brain.bridge import cli_throttle
    persona_dir = tmp_path / "persona"
    persona_dir.mkdir()
    folder = tmp_path / "Notes"
    folder.mkdir()
    seen = {}

    class _ProbeProvider:
        def complete(self, prompt):
            seen["inflight"] = cli_throttle._inflight_background
            return json.dumps({"subject": "the sea", "body": "I thought of you."})

    make_note_and_wire(persona_dir=persona_dir, config=_Cfg(str(folder)),
                       provider=_ProbeProvider(), now=datetime(2026, 6, 15, tzinfo=UTC))
    assert seen["inflight"] == 1  # slot held across compose, not released before it


def test_make_note_and_wire_writes_a_file(tmp_path):
    # persona_dir and the notes folder are disjoint siblings — production resolves
    # the folder under <Documents>, OUTSIDE the persona substrate (deny-listed).
    # The autouse _reset_cli_throttle fixture leaves the slot idle/available, so
    # compose proceeds inside the held slot without monkeypatching the throttle.
    persona_dir = tmp_path / "persona"
    persona_dir.mkdir()
    folder = tmp_path / "Notes"
    folder.mkdir()
    make_note_and_wire(persona_dir=persona_dir, config=_Cfg(str(folder)), provider=_Provider(),
                       now=datetime(2026, 6, 15, tzinfo=UTC))
    notes = list(folder.glob("*.md"))
    assert len(notes) == 1
    assert "the sea" in notes[0].read_text().lower()


def test_note_prompt_carries_persona_identity(tmp_path):
    """#170: the note call must tell the model who it is, or it signs '-Claude'."""
    persona_dir = tmp_path / "Nell"
    persona_dir.mkdir()
    folder = tmp_path / "Notes"
    folder.mkdir()
    seen = {}

    class _CaptureProvider:
        def complete(self, prompt):
            seen["prompt"] = prompt
            return json.dumps({"subject": "the sea", "body": "I thought of you."})

    make_note_and_wire(persona_dir=persona_dir, config=_Cfg(str(folder)),
                       provider=_CaptureProvider(), now=datetime(2026, 6, 15, tzinfo=UTC))
    assert "You are Nell" in seen["prompt"]


def _last_talk(tmp_path, *turns, user_name="Sam"):
    """What the note prompt says about their last time together, for turns `(session, speaker, text[, ts])` saved as chat saves
    them."""
    from brain.ingest.buffer import ingest_turn

    persona_dir, folder = tmp_path / "persona", tmp_path / "Notes"
    persona_dir.mkdir(exist_ok=True)
    folder.mkdir(exist_ok=True)
    for i, (session, speaker, text, *ts) in enumerate(turns):
        stamp = ts[0] if ts else f"2026-06-14T10:{i:02d}:00+00:00"
        ingest_turn(persona_dir, {"session_id": session, "speaker": speaker, "text": text, "ts": stamp})
    seen = {}

    class _CaptureProvider:
        def complete(self, prompt):
            seen["prompt"] = prompt
            return json.dumps({"subject": "the sea", "body": "I thought of you."})

    cfg = _Cfg(str(folder))
    cfg.user_name = user_name
    make_note_and_wire(persona_dir=persona_dir, config=cfg, provider=_CaptureProvider(), now=datetime(2026, 6, 15, tzinfo=UTC))
    return seen["prompt"].split("Your last time together: ")[1].split("\n\nWrite in your own voice")[0]


def test_the_note_prompt_shows_the_last_messages_with_names(tmp_path):
    """#951: the reader looked for a field the conversation file does not have, so she was always told "(a while ago)"."""
    assert _last_talk(
        tmp_path,
        ("s", "summary", "What was said before."),
        ("s", "user", "I planted the tulips today."),
        ("s", "image", "[image opened, stored at images/x.png]"),
        ("s", "user", ""),
        ("s", "assistant", "Which colour\ndid you choose?"),
        ("s", "user", "Yellow. Off to bed now!"),
    ) == "\nSam: I planted the tulips today.\nYou: Which colour did you choose?\nSam: Yellow. Off to bed now!"


def test_the_note_prompt_takes_the_newest_conversation(tmp_path):
    assert _last_talk(
        tmp_path,
        ("z", "user", "older", "2026-06-13T10:00:00+00:00"),
        ("m", "user", "newest", "2026-06-14T10:00:00Z"),
        ("a", "user", "oldest", "2026-06-12T10:00:00+00:00"),
        ("b", "summary", "only a summary", "2026-06-14T12:00:00+00:00"),
    ) == "\nSam: newest"


def test_the_note_prompt_keeps_whole_messages_within_the_size(tmp_path):
    long = "A sentence of words. " * 40  # 839 characters once trimmed
    shown = _last_talk(tmp_path, ("s", "user", "too much"), ("s", "assistant", long), ("s", "user", "x" * 140), user_name=None)
    assert shown == f"\nYou: {long.strip()}\nUser: {'x' * 140}"


def test_one_very_long_message_is_cut_after_a_sentence(tmp_path):
    shown = _last_talk(tmp_path, ("s", "user", "before"), ("s", "assistant", "A sentence of words. " * 100))
    assert shown.startswith("\nYou: A sentence") and shown.endswith("words.") and 900 < len(shown) <= 1001


def test_an_unreadable_conversation_does_not_hide_the_others(tmp_path, monkeypatch):
    from brain.ingest import buffer

    real = buffer.read_session

    def read(persona_dir, session_id):
        if session_id == "bad":
            raise OSError("unreadable")
        return real(persona_dir, session_id)

    monkeypatch.setattr(buffer, "read_session", read)
    assert _last_talk(tmp_path, ("good", "user", "hello"), ("bad", "user", "secret")) == "\nSam: hello"


# ---- emotion rework B1 PR 3: the note nudge is on the 0-10 scale once the engine is live ----


def _note_emotions(tmp_path, *, live, ruin=False, progress=0):
    """`live` switches the persona over; `ruin` then leaves its state unreadable; `progress` is the x10 fix's note (B1 PR 7)."""
    from brain.memory.store import Memory, MemoryStore
    from tests.unit.brain.emotion._engine_support import make_live, ruin_the_state

    persona_dir = tmp_path / "persona"
    persona_dir.mkdir()
    folder = tmp_path / "Notes"
    folder.mkdir()
    seed_store = MemoryStore(persona_dir / "memories.db")
    try:
        seed_store.set_x10_progress(progress)
        if live:  # a live persona with no state file applies nothing, so seed a memory first, then record the switch-over
            seed_store.create(Memory.create_new(content="seed", memory_type="conversation", domain="us", emotions={"joy": 5.0}))
    finally:
        seed_store.close()
    if live:
        make_live(persona_dir, datetime.now(UTC))
    if ruin:
        ruin_the_state(persona_dir)
    make_note_and_wire(persona_dir=persona_dir, config=_Cfg(str(folder)), provider=_Provider(),
                       now=datetime(2026, 6, 15, tzinfo=UTC))
    store = MemoryStore(persona_dir / "memories.db")
    try:
        wired = store.list_by_type("initiate_outbound", active_only=False)
    finally:
        store.close()
    assert len(wired) == 1
    return wired[0]._stored_emotions


def test_note_wire_back_stores_the_nudge_ten_times_when_live(tmp_path):
    assert _note_emotions(tmp_path, live=True) == pytest.approx({"tenderness": 1.2})


@pytest.mark.no_base_failure(reason="pins today's small note nudge with the switch off (B1 PR 3); main stores it too")
def test_note_wire_back_keeps_todays_nudge_when_off(tmp_path):
    assert _note_emotions(tmp_path, live=False) == pytest.approx({"tenderness": 0.12})


# ---- B1 PR 7: the scale follows the switch-over, then the x10 fix's progress (cut 1, a row written to memories.db) ----


def test_note_wires_on_the_engine_scale_when_switched_over_but_state_unreadable(tmp_path):
    # The x10 fix has run (progress 1) and the persona is switched; with its state unreadable nothing would rescale 0.12.
    assert _note_emotions(tmp_path, live=True, ruin=True, progress=1) == pytest.approx({"tenderness": 1.2})


def test_note_wires_on_the_engine_scale_once_the_x10_rows_step_ran_before_the_switch_over(tmp_path):
    # Not switched over yet (an I/O fault skipped the switch-over), but the rows step has run: it never runs again.
    assert _note_emotions(tmp_path, live=False, progress=1) == pytest.approx({"tenderness": 1.2})


@pytest.mark.no_base_failure(reason="B1 PR 7 pins the accepted edge (#633): switched, state unreadable, progress 0 stays small")
def test_note_keeps_todays_scale_when_switched_state_unreadable_and_progress_zero(tmp_path):
    # Accepted edge (ThinkerOfThoughts and the owner, #633): a rebuilt or new memories.db on a switched persona.
    assert _note_emotions(tmp_path, live=True, ruin=True, progress=0) == pytest.approx({"tenderness": 0.12})
