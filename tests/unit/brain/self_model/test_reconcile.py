"""Self-authored reconcile tool — reconcile_self_read.

She revises her own read of herself (accept/revise), lets a gap pass (dismiss),
or names an unnamed pressure into a vocab-crystalliser CANDIDATE (name).

Load-bearing guards:
  - R-B2: post-reconcile channel cooldown blocks a new gap on that channel.
  - R-A:  name → candidate ONLY via the guarded crystalliser path; never a
          direct/placeholder mint into emotion_vocabulary.json (the v0.0.32 bug).
"""
from __future__ import annotations

from pathlib import Path

import pytest

from brain.self_model.gap import Gap
from brain.self_model.reconcile import reconcile_self_read
from brain.self_model.state import SelfModelState, load_or_recover, save


def _seed_open_gap(persona_dir: Path, **kw) -> None:
    base = {
        "per_channel": {"grief": 4.0},
        "magnitude": 4.0,
        "unnamed_pressure": 0.0,
        "status": "open",
    }
    base.update(kw)
    save(persona_dir, SelfModelState(current_gap=Gap(**base)))


def test_accept_marks_gap_acknowledged_and_sets_cooldown(tmp_path: Path) -> None:
    _seed_open_gap(tmp_path)
    result = reconcile_self_read(
        persona_dir=tmp_path, action="accept", channel="grief", delta=0.2
    )
    assert result.get("ok") is True
    state, _ = load_or_recover(tmp_path)
    assert state.current_gap is not None
    assert state.current_gap.status == "acknowledged"
    assert "grief" in state.current_gap.channel_cooldowns


def test_revise_writes_no_row_and_still_acknowledges_the_gap(tmp_path: Path) -> None:
    """Accept/revise used to commit a standalone `self_model_reconcile` row for the old aggregate to pool. That aggregate
    is gone, so no row is written; the gap is still acknowledged and the channel still gets its cooldown."""
    from brain.memory.store import MemoryStore

    _seed_open_gap(tmp_path)
    result = reconcile_self_read(persona_dir=tmp_path, action="revise", channel="grief", delta=0.5)
    assert result.get("ok") is True

    store = MemoryStore(tmp_path / "memories.db")
    try:
        mems = [m for m in store.list_active() if m.memory_type == "self_model_reconcile"]
    finally:
        store.close()
    assert mems == []
    state, _ = load_or_recover(tmp_path)
    assert state.current_gap is not None
    assert state.current_gap.status == "acknowledged"
    assert "grief" in state.current_gap.channel_cooldowns


def test_dismiss_marks_gap_dismissed_and_sets_cooldown(tmp_path: Path) -> None:
    _seed_open_gap(tmp_path)
    result = reconcile_self_read(persona_dir=tmp_path, action="dismiss", channel="grief")
    assert result.get("ok") is True
    state, _ = load_or_recover(tmp_path)
    assert state.current_gap is not None
    assert state.current_gap.status == "dismissed"
    assert "grief" in state.current_gap.channel_cooldowns


def test_reconcile_cooldown_blocks_new_gap_on_channel(tmp_path: Path) -> None:
    # R-B2: after a reconcile, the channel is in cooldown — a new gap on it is
    # suppressed until the cooldown expires.
    from datetime import UTC, datetime, timedelta

    from brain.self_model.reconcile import is_channel_in_cooldown

    _seed_open_gap(tmp_path)
    reconcile_self_read(persona_dir=tmp_path, action="accept", channel="grief", delta=0.2)
    state, _ = load_or_recover(tmp_path)
    gap = state.current_gap
    now = datetime.now(UTC)

    # Right now (within the window) → in cooldown, a new grief gap is blocked.
    assert is_channel_in_cooldown(gap, "grief", now=now) is True
    # A different channel is NOT in cooldown.
    assert is_channel_in_cooldown(gap, "joy", now=now) is False
    # Well past the cooldown window → no longer blocked.
    assert is_channel_in_cooldown(gap, "grief", now=now + timedelta(days=7)) is False


def _seed_blend_memories(persona_dir: Path, a: str, b: str, n: int = 3) -> None:
    """Commit n memories whose two strongest emotions are a+b (both intense),
    so crystallize_vocabulary detects a repeated blend."""
    from brain.memory.store import Memory, MemoryStore

    store = MemoryStore(persona_dir / "memories.db")
    try:
        for i in range(n):
            mem = Memory.create_new(
                content=f"a moment of {a} and {b} #{i}",
                memory_type="episodic",
                domain="self",
                emotions={a: 8.0, b: 7.0},
                importance=8.0,
            )
            store.create(mem)
    finally:
        store.close()


def test_name_grows_vocab_only_via_crystalliser_not_placeholder_stub(tmp_path: Path) -> None:
    """R-A (references the v0.0.32 stub-flood bug).

    A full name->candidate cycle grows emotion_vocabulary.json ONLY through the
    guarded crystalliser: the new entry carries a real 45-day half-life and a
    real description, NOT the 1.0-day placeholder stub the v0.0.32 bug minted.
    Her literal 'name' word is NEVER minted directly.
    """
    import json

    from brain.emotion import vocabulary

    vocabulary.set_bridge_owner(True)  # as in the bridge, the one process that adds a name (tests/conftest.py restores the flag)
    _seed_open_gap(tmp_path, per_channel={}, magnitude=0.0, unnamed_pressure=0.6)
    _seed_blend_memories(tmp_path, "grief", "loneliness", n=3)

    vocab_path = tmp_path / "emotion_vocabulary.json"
    assert not vocab_path.exists()  # nothing minted yet

    # She names the pressure with an arbitrary word — must NOT be minted directly.
    result = reconcile_self_read(persona_dir=tmp_path, action="name", name="that-hollow-ache")
    assert result.get("ok") is True

    assert vocab_path.exists(), "crystalliser should have grown the vocab from real evidence"
    data = json.loads(vocab_path.read_text(encoding="utf-8"))
    names = [e["name"] for e in data["emotions"]]

    # Her literal word is NEVER a vocab entry (R-A: no direct mint).
    assert "that-hollow-ache" not in names
    # The crystalliser proposed an evidence-grounded blend instead.
    assert any(n.endswith("_blend") for n in names)

    entry = next(e for e in data["emotions"] if e["name"].endswith("_blend"))
    # Proper half-life — NOT the 1.0-day placeholder stub the v0.0.32 bug minted. Since #784 A4 item 3 a blend fades at the mean of
    # its parents' half-lives (it was a fixed 45 days).
    from brain.emotion.engine_utils import half_life_of

    assert entry["decay_half_life_days"] == (half_life_of("grief", None) + half_life_of("loneliness", None)) / 2
    assert entry["decay_half_life_days"] != 1.0
    # Real description, not an empty/placeholder string.
    assert isinstance(entry.get("description"), str) and len(entry["description"]) > 20


def test_name_dedups_near_duplicate_of_existing_channel(tmp_path: Path) -> None:
    """R-A: a blend whose name already exists in the vocabulary is not re-minted."""
    import json

    from brain.health.attempt_heal import save_with_backup

    # Pre-seed the vocab with the exact blend the evidence would propose.
    vocab_path = tmp_path / "emotion_vocabulary.json"
    save_with_backup(
        vocab_path,
        {
            "version": 1,
            "emotions": [
                {
                    "name": "grief_loneliness_blend",
                    "description": "an existing registered blend",
                    "category": "persona_extension",
                    "decay_half_life_days": 45.0,
                    "intensity_clamp": 10.0,
                }
            ],
        },
    )
    before = json.loads(vocab_path.read_text(encoding="utf-8"))

    _seed_open_gap(tmp_path, per_channel={}, magnitude=0.0, unnamed_pressure=0.6)
    _seed_blend_memories(tmp_path, "grief", "loneliness", n=3)

    result = reconcile_self_read(persona_dir=tmp_path, action="name", name="another-word")
    assert result.get("ok") is True

    after = json.loads(vocab_path.read_text(encoding="utf-8"))
    after_names = [e["name"] for e in after["emotions"]]
    # No duplicate grief_loneliness_blend entry — deduped by the guarded path.
    assert after_names.count("grief_loneliness_blend") == 1
    # The vocab did not grow (the only candidate was a near-duplicate).
    assert len(after["emotions"]) == len(before["emotions"])


def test_reconcile_through_dispatch(tmp_path: Path) -> None:
    """reconcile_self_read routes through the brain-tool dispatcher (5-edit)."""
    from brain.memory.hebbian import HebbianMatrix
    from brain.memory.store import MemoryStore
    from brain.tools.dispatch import dispatch

    _seed_open_gap(tmp_path)
    store = MemoryStore(tmp_path / "memories.db")
    hebbian = HebbianMatrix(db_path=tmp_path / "hebbian.db")
    try:
        result = dispatch(
            "reconcile_self_read",
            {"action": "accept", "channel": "grief", "delta": 0.2},
            store=store,
            hebbian=hebbian,
            persona_dir=tmp_path,
        )
    finally:
        store.close()
        hebbian.close()
    assert isinstance(result, dict)
    assert result.get("ok") is True
    state, _ = load_or_recover(tmp_path)
    assert state.current_gap.status == "acknowledged"


def test_successful_reconcile_increments_audit_counter(tmp_path: Path) -> None:
    """C2: a successful reconcile bumps reconciles_called (the dead-loop audit
    counter — resolve.py docstring claim becomes true).

    The counter makes 'she surfaces the gap repeatedly but never reconciles'
    observable; before this wiring it stayed 0 even on real reconciles.
    """
    from brain.memory.hebbian import HebbianMatrix
    from brain.memory.store import MemoryStore
    from brain.self_model.resolve import load_audit
    from brain.tools.dispatch import dispatch

    assert load_audit(tmp_path)["reconciles_called"] == 0

    _seed_open_gap(tmp_path)
    store = MemoryStore(tmp_path / "memories.db")
    hebbian = HebbianMatrix(db_path=tmp_path / "hebbian.db")
    try:
        dispatch(
            "reconcile_self_read",
            {"action": "dismiss", "channel": "grief"},
            store=store,
            hebbian=hebbian,
            persona_dir=tmp_path,
        )
    finally:
        store.close()
        hebbian.close()

    assert load_audit(tmp_path)["reconciles_called"] == 1


def test_name_does_not_acknowledge_a_pure_channel_gap(tmp_path: Path) -> None:
    """Minor: ``name`` resolves unnamed pressure. A gap with NO unnamed_pressure
    (a pure declared/derived channel divergence) is not what ``name`` addresses,
    so its status must be left untouched rather than spuriously acknowledged.
    """
    # A channel gap with zero unnamed pressure — name does not address it.
    _seed_open_gap(tmp_path, per_channel={"grief": 4.0}, magnitude=4.0, unnamed_pressure=0.0)
    result = reconcile_self_read(persona_dir=tmp_path, action="name", name="some-word")
    assert result.get("ok") is True
    state, _ = load_or_recover(tmp_path)
    assert state.current_gap is not None
    assert state.current_gap.status == "open", (
        "name must not acknowledge a gap it did not address (no unnamed_pressure)"
    )


def test_failed_reconcile_does_not_increment_audit_counter(tmp_path: Path) -> None:
    """C2: a malformed reconcile (error dict, no mutation) must NOT bump the counter."""
    from brain.self_model.resolve import load_audit

    # No 'channel' on an accept → error, nothing acted on.
    result = reconcile_self_read(persona_dir=tmp_path, action="accept")
    assert "error" in result
    assert load_audit(tmp_path)["reconciles_called"] == 0


def test_reconcile_keeps_the_gaps_directions_and_reset_seen(tmp_path: Path) -> None:
    """A field missing from the round trip would be dropped at the first reconcile or dismiss."""
    _seed_open_gap(
        tmp_path,
        directions={"grief": -1},
        reset_seen="2026-11-04T10:00:00+00:00",
    )
    reconcile_self_read(persona_dir=tmp_path, action="dismiss", channel="grief")
    state, _ = load_or_recover(tmp_path)
    assert state.current_gap.status == "dismissed"
    assert state.current_gap.directions == {"grief": -1}
    assert state.current_gap.reset_seen == "2026-11-04T10:00:00+00:00"


# ---------------------------------------------------------------------------
# Emotion rework B1 PR 2: a revision folds a signed change once the engine is live
# ---------------------------------------------------------------------------


def _go_live(persona_dir: Path, **seed: float):
    """A live persona with no state file applies nothing, so seed a memory first, then write the switch."""
    from datetime import UTC, datetime

    from brain.emotion import engine
    from brain.memory.store import Memory, MemoryStore
    from tests.unit.brain.emotion._engine_support import make_live

    store = MemoryStore(persona_dir / "memories.db")
    try:
        store.create(Memory.create_new(content="seed", memory_type="conversation", domain="us", emotions=seed or {"joy": 5.0}))
    finally:
        store.close()
    make_live(persona_dir, datetime.now(UTC))
    return engine.engine_for(persona_dir)


def _settled(eng):
    from datetime import UTC, datetime

    eng.note_active(datetime.now(UTC))
    return eng.read()


def _reconcile_rows(persona_dir: Path) -> list:
    from brain.memory.pending import PendingQueue
    from brain.memory.store import MemoryStore

    store = MemoryStore(persona_dir / "memories.db")
    try:
        stored = store.list_by_type("self_model_reconcile", active_only=False)
    finally:
        store.close()
    return stored + PendingQueue(persona_dir).read_recent("self_model_reconcile", limit=50)


def test_live_revise_lowers_the_feeling_and_writes_no_row(tmp_path: Path) -> None:
    eng = _go_live(tmp_path, joy=5.0)
    before = _settled(eng)["joy"].short
    result = reconcile_self_read(persona_dir=tmp_path, action="revise", channel="joy", delta=-0.2)
    assert result["delta_written"] is True
    assert _settled(eng)["joy"].short < before
    assert _reconcile_rows(tmp_path) == []


def test_live_revise_off_vocab_channel_in_the_bridge_adds_it_and_folds_it(tmp_path: Path) -> None:
    """In the bridge a channel she lacks is added as a placeholder entry and folded (#801 section 6; the review ruling accepts the placeholder)."""
    from brain.emotion import vocabulary

    vocabulary.set_bridge_owner(True)  # as in the bridge, the one process that adds a name (tests/conftest.py restores the flag)
    eng = _go_live(tmp_path, joy=5.0)
    assert vocabulary.get("joyy") is None
    result = reconcile_self_read(persona_dir=tmp_path, action="revise", channel="joyy", delta=0.5)
    assert result["ok"] is True
    assert result["delta_written"] is True
    assert vocabulary.get("joyy") is not None
    assert _settled(eng)["joyy"].short > 0
    assert _reconcile_rows(tmp_path) == []


def test_live_revise_off_vocab_channel_without_a_bridge_is_dropped(tmp_path: Path) -> None:
    """The channel is checked against her vocabulary (#801 section 6): with no bridge a channel she lacks is discarded, and
    the call says so instead of reporting success (#816)."""
    from brain.self_model.reconcile import _NAME_MISSING

    eng = _go_live(tmp_path, joy=5.0)
    before = _settled(eng)
    result = reconcile_self_read(persona_dir=tmp_path, action="revise", channel="zorblesque", delta=0.5)
    assert result == {"error": _NAME_MISSING.format(channel="zorblesque")}  # not folded, and the tool says so
    assert _settled(eng) == before
    assert _reconcile_rows(tmp_path) == []


# --- a step after the state change raises (RC18, #803 step 19): fail-soft, state kept, counter not incremented ---------------


def _raising_tick(exc: Exception):
    def tick(*_args, **_kwargs):
        raise exc

    return tick


_NAMING_STEM = "the naming step did not finish this time"
_CHANGE_STEM = "the step that applies your change to your emotions did not finish this time"

# The owner-approved wording of a lock that stayed busy (#803 m5), copied from the approved file, never built from the code's
# pieces. Messages 1-4: accept or revise; 5-8: name; each is the stem, then ": ", then the reason.
_CHANGE_FALLBACK_REASON = "another part of the app was using a file this step needed for the whole time this call waited, so your change was not applied. Make the same call again in this reply, which usually works because the other use is short. If it fails again, leave it: this gap is already marked as acknowledged, and the same channel will not come up in a new gap for about 24 hours."
_NAMING_FALLBACK_REASON = "another part of the app was using a file this step needed for the whole time this step waited, so it stopped there. Make the same call again in this reply. If it fails again, leave it: the part that was saved before this step stays saved."
_LOCK_MESSAGES = {
    1: "the step that applies your change to your emotions did not finish this time: another part of the app was using the file that holds the current state of your emotions (emotion_state.json) for the whole 5 seconds this call waited, so your change was not applied. Make the same call again in this reply, which usually works because the other use is short. If it fails again, leave it: this gap is already marked as acknowledged, and the same channel will not come up in a new gap for about 24 hours.",
    2: "the step that applies your change to your emotions did not finish this time: another part of the app was using the file that holds your list of emotion names (emotion_vocabulary.json) for the whole 5 seconds this call waited, so your change was not applied. Make the same call again in this reply, which usually works because the other use is short. If it fails again, leave it: this gap is already marked as acknowledged, and the same channel will not come up in a new gap for about 24 hours.",
    3: "the step that applies your change to your emotions did not finish this time: another part of the app was using a file this step needed for the whole 5 seconds this call waited, so your change was not applied. Make the same call again in this reply, which usually works because the other use is short. If it fails again, leave it: this gap is already marked as acknowledged, and the same channel will not come up in a new gap for about 24 hours.",
    4: "the step that applies your change to your emotions did not finish this time: another part of the app was using a file this step needed for the whole time this call waited, so your change was not applied. Make the same call again in this reply, which usually works because the other use is short. If it fails again, leave it: this gap is already marked as acknowledged, and the same channel will not come up in a new gap for about 24 hours.",
    5: "the naming step did not finish this time: another part of the app was using the file that holds your list of emotion names (emotion_vocabulary.json) for the whole 5 seconds this step waited, so it stopped there. Make the same call again in this reply. If it fails again, leave it: the part that was saved before this step stays saved.",
    6: "the naming step did not finish this time: another part of the app was using the file that holds the current state of your emotions (emotion_state.json) for the whole 5 seconds this step waited, so it stopped there. Make the same call again in this reply. If it fails again, leave it: the part that was saved before this step stays saved.",
    7: "the naming step did not finish this time: another part of the app was using a file this step needed for the whole 5 seconds this step waited, so it stopped there. Make the same call again in this reply. If it fails again, leave it: the part that was saved before this step stays saved.",
    8: "the naming step did not finish this time: another part of the app was using a file this step needed for the whole time this step waited, so it stopped there. Make the same call again in this reply. If it fails again, leave it: the part that was saved before this step stays saved.",
}
_BUSY_TEXTS = {
    "self_model": "another part of the app was using the file that holds your self-model state (self_model_state.json) for the whole 3 seconds this call waited, so nothing was changed. Make the same call again in this reply, which usually works because the other use is short. If it fails again, leave it: nothing was changed, so the gap stays as it was.",
    "other": "another part of the app was using a file this call needed for the whole 3 seconds this call waited, so nothing was changed. Make the same call again in this reply, which usually works because the other use is short. If it fails again, leave it: nothing was changed, so the gap stays as it was.",
    "fallback": "another part of the app was using a file this call needed for the whole time this call waited, so nothing was changed. Make the same call again in this reply, which usually works because the other use is short. If it fails again, leave it: nothing was changed, so the gap stays as it was.",
}

# The reason each error class gets (one table, both paths): (exception, reason).
def _reason_rows(change: bool = False):
    import sqlite3

    from brain.bridge.cli_throttle import ShutdownDeferred, ThrottleDeferred
    from brain.bridge.provider_auth import ProviderAuthDeferred
    from brain.utils.file_lock import LockTimeoutError

    return [
        (ShutdownDeferred("stop flag set"), "the app is shutting down."),
        (ProviderAuthDeferred("token rejected"), "background work needs the login renewed."),
        # A plain ThrottleDeferred has no row of its own (nothing on these paths raises one): the unexpected-error row.
        (ThrottleDeferred("a CLI slot was not free"), "an unexpected error happened."),
        (LockTimeoutError("waited for the vocabulary lock"), _CHANGE_FALLBACK_REASON if change else _NAMING_FALLBACK_REASON),
        (sqlite3.OperationalError("unable to open database file"), "your memory database could not be opened or read."),
        (PermissionError(13, "Permission denied", "emotion_vocabulary.json"), "something could not be read or saved."),
        (RuntimeError("a bug"), "an unexpected error happened."),
    ]


def test_name_growth_tick_raising_returns_error_keeps_state_and_skips_counter(tmp_path: Path, monkeypatch, caplog) -> None:
    import logging

    from brain.self_model.resolve import load_audit

    for exc, reason in _reason_rows():
        _seed_open_gap(tmp_path, per_channel={}, magnitude=0.0, unnamed_pressure=0.6)
        before = load_audit(tmp_path)["reconciles_called"]
        monkeypatch.setattr("brain.growth.scheduler.run_growth_tick", _raising_tick(exc))
        caplog.clear()

        with caplog.at_level(logging.WARNING):
            result = reconcile_self_read(persona_dir=tmp_path, action="name", name="that-hollow-ache")

        assert result == {"error": f"{_NAMING_STEM}: {reason}"}
        assert str(exc) not in result["error"]  # the raw error stays out of the message
        assert "nothing was changed" not in result["error"]
        logged = " ".join(r.getMessage() for r in caplog.records)  # and goes to the log: step, class, text, file when named
        assert "naming step failed" in logged and type(exc).__name__ in logged and str(exc) in logged
        if isinstance(exc, OSError) and exc.filename:
            assert "emotion_vocabulary.json" in logged
        state, _ = load_or_recover(tmp_path)
        assert state.current_gap is not None
        assert state.current_gap.status == "acknowledged"  # the state change comes first and stays saved
        assert load_audit(tmp_path)["reconciles_called"] == before


def test_the_reason_table_tests_the_most_specific_class_first() -> None:
    from brain.bridge.cli_throttle import ShutdownDeferred, ThrottleDeferred
    from brain.self_model.reconcile import _REASON_UNEXPECTED, _REASONS, _reason_for
    from brain.utils.file_lock import LockTimeoutError

    assert _reason_for(ShutdownDeferred, _CHANGE_STEM) == "the app is shutting down."
    assert _reason_for(ThrottleDeferred, _CHANGE_STEM) == _REASON_UNEXPECTED  # a plain ThrottleDeferred has no row
    assert not any(cls is ThrottleDeferred for cls, _reason in _REASONS)
    assert _reason_for(LockTimeoutError, _CHANGE_STEM) == _CHANGE_FALLBACK_REASON  # not the OSError row
    assert _reason_for(LockTimeoutError, _NAMING_STEM) == _NAMING_FALLBACK_REASON
    assert _reason_for(FileNotFoundError, _CHANGE_STEM) == "something could not be read or saved."
    assert _reason_for(Exception, _CHANGE_STEM) == "an unexpected error happened."
    texts = [reason for _cls, reason in _REASONS if isinstance(reason, str)]
    texts += [_REASON_UNEXPECTED, _NAMING_STEM, _CHANGE_STEM, *_LOCK_MESSAGES.values(), *_BUSY_TEXTS.values()]
    for text in texts:
        assert not {"she", "her"} & set(text.lower().replace(".", "").split())  # kindled-facing: "you", never "she/her"
        assert chr(0x2014) not in text


def _lock_error(path: str, seconds: str = "5") -> Exception:
    from brain.utils.file_lock import LockTimeoutError

    return LockTimeoutError(f"could not lock {path} within {seconds} s")


@pytest.mark.parametrize(
    ("number", "text", "stem"),
    [
        (1, "{d}/emotion_state.json within 5 s", "change"),
        (2, "{d}/emotion_vocabulary.json within 5 s", "change"),
        (3, "{d}/pending_something.json within 5 s", "change"),
        (4, "waited for the engine lock", "change"),
        (5, "{d}/emotion_vocabulary.json within 5 s", "name"),
        (6, "{d}/emotion_state.json within 5 s", "name"),
        (7, "{d}/pending_something.json within 5 s", "name"),
        (8, "waited for the vocabulary lock", "name"),
    ],
)
def test_a_lock_that_stayed_busy_gives_the_approved_message(tmp_path: Path, monkeypatch, number: int, text: str, stem: str) -> None:
    """Each of the eight approved messages, byte for byte, through the real tool paths (accept via the engine's state lock,
    name via the growth tick); the file and the wait come from the lock error's own message."""
    from brain.emotion import engine_files
    from brain.utils.file_lock import LockTimeoutError

    raised = LockTimeoutError(("could not lock " + text.format(d=tmp_path)) if "within" in text else text)
    if stem == "change":
        _go_live(tmp_path, joy=5.0)
        _seed_open_gap(tmp_path, per_channel={"joy": 4.0})

        def boom(*_a, **_k):
            raise raised

        monkeypatch.setattr(engine_files, "state_lock", boom)
        result = reconcile_self_read(persona_dir=tmp_path, action="accept", channel="joy", delta=0.3)
    else:
        _seed_open_gap(tmp_path, per_channel={}, magnitude=0.0, unnamed_pressure=0.6)
        monkeypatch.setattr("brain.growth.scheduler.run_growth_tick", _raising_tick(raised))
        result = reconcile_self_read(persona_dir=tmp_path, action="name", name="that-hollow-ache")
    assert result == {"error": _LOCK_MESSAGES[number]}


def test_the_lock_error_is_read_the_same_way_for_the_reason_and_the_busy_text() -> None:
    """One parsing rule: the file is the last path part, the wait is the number before ' s'; a part that cannot be read
    is replaced by the generic wording for that part alone."""
    from brain.self_model.reconcile import _busy_text, _lock_timeout_reason
    from brain.utils.file_lock import LockTimeoutError

    for path in ("/home/x/p/emotion_state.json", "C:\\Users\\x y\\p\\emotion_state.json", "/home/a within b/p/emotion_state.json"):
        reason = _lock_timeout_reason(_CHANGE_STEM, _lock_error(path))
        assert reason == _LOCK_MESSAGES[1].split(": ", 1)[1], path
    # The wait cannot be read (empty, not a plain number, an exponent): the file stays named, the number is replaced.
    for seconds in ("", "abc", "1e+06", "inf"):
        reason = _lock_timeout_reason(_CHANGE_STEM, _lock_error("/p/emotion_state.json", seconds))
        assert "(emotion_state.json) for the whole time this call waited, so your change" in reason, seconds
    assert "for the whole 0.5 seconds this step waited" in _lock_timeout_reason(_NAMING_STEM, _lock_error("/p/x.json", "0.5"))
    # No file name can be read (an empty last part, a message that is not the lock's): the file is replaced, the wait stays.
    assert "using a file this step needed for the whole 5 seconds" in _lock_timeout_reason(_CHANGE_STEM, _lock_error("/p/dir/"))
    assert _lock_timeout_reason(_CHANGE_STEM, LockTimeoutError("could not lock")) == _CHANGE_FALLBACK_REASON
    assert _lock_timeout_reason(_CHANGE_STEM, LockTimeoutError()) == _CHANGE_FALLBACK_REASON
    assert _lock_timeout_reason(_CHANGE_STEM, RuntimeError("could not lock /p/emotion_state.json within 5 s")) == _CHANGE_FALLBACK_REASON
    assert _lock_timeout_reason(_CHANGE_STEM, None) == _CHANGE_FALLBACK_REASON
    # The busy text takes the same parse; each text names only its own files.
    assert _busy_text(_lock_error("/p/self_model_state.json", "3")) == _BUSY_TEXTS["self_model"]
    assert _busy_text(_lock_error("C:\\p\\self_model_state.json", "3")) == _BUSY_TEXTS["self_model"]
    assert _busy_text(_lock_error("/p/emotion_state.json", "3")) == _BUSY_TEXTS["other"]
    assert _busy_text(_lock_error("/p/other.json", "3")) == _BUSY_TEXTS["other"]
    assert _busy_text(LockTimeoutError("busy")) == _BUSY_TEXTS["fallback"]
    assert "(emotion_state.json)" not in _lock_timeout_reason(_CHANGE_STEM, _lock_error("/p/self_model_state.json"))


def test_an_outcome_whose_failure_is_a_lock_timeout_without_a_readable_error_gets_the_generic_wording() -> None:
    from brain.emotion.engine import HookOutcome
    from brain.self_model.reconcile import _step_failed
    from brain.utils.file_lock import LockTimeoutError

    plain = _step_failed(_CHANGE_STEM, "change", outcome=HookOutcome(False, LockTimeoutError))
    assert plain == {"error": _LOCK_MESSAGES[4]}
    other = _step_failed(_CHANGE_STEM, "change", outcome=HookOutcome(False, LockTimeoutError, RuntimeError("could not lock /p/emotion_state.json within 5 s")))
    assert other == {"error": _LOCK_MESSAGES[4]}  # the row follows the guard's class; only a LockTimeoutError's message is read
    named = _step_failed(_CHANGE_STEM, "change", outcome=HookOutcome(False, LockTimeoutError, _lock_error("/p/emotion_state.json")))
    assert named == {"error": _LOCK_MESSAGES[1]}


@pytest.mark.parametrize(
    ("action", "path", "seconds", "expected"),
    [
        ("accept", "self_model_state.json", "3", "self_model"),
        ("dismiss", "self_model_state.json", "3", "self_model"),
        ("name", "something_else.json", "3", "other"),
        ("revise", None, None, "fallback"),
    ],
)
def test_a_state_lock_that_stayed_busy_gives_the_approved_busy_text(tmp_path: Path, monkeypatch, action, path, seconds, expected) -> None:
    from contextlib import contextmanager

    from brain.utils.file_lock import LockTimeoutError

    _seed_open_gap(tmp_path, per_channel={"joy": 4.0})

    @contextmanager
    def busy(_persona_dir):
        raise LockTimeoutError(f"could not lock {tmp_path / path} within {seconds} s" if path else "busy")
        yield

    monkeypatch.setattr("brain.self_model.reconcile.locked", busy)
    result = reconcile_self_read(persona_dir=tmp_path, action=action, channel="joy", delta=0.3, name="a-name")
    assert result == {"error": _BUSY_TEXTS[expected]}


def test_name_growth_tick_raising_on_a_pure_channel_gap_leaves_status_alone(tmp_path: Path, monkeypatch) -> None:
    from brain.self_model.resolve import load_audit

    _seed_open_gap(tmp_path, unnamed_pressure=0.0)
    monkeypatch.setattr("brain.growth.scheduler.run_growth_tick", _raising_tick(RuntimeError("boom")))
    result = reconcile_self_read(persona_dir=tmp_path, action="name", name="some-word")
    assert "error" in result
    state, _ = load_or_recover(tmp_path)
    assert state.current_gap is not None and state.current_gap.status == "open"
    assert load_audit(tmp_path)["reconciles_called"] == 0


def test_accept_and_revise_delta_step_raising_returns_error_keeps_state_and_skips_counter(tmp_path: Path, monkeypatch) -> None:
    from brain.self_model.resolve import load_audit

    for action in ("accept", "revise"):
        for exc, reason in _reason_rows(change=True):
            _seed_open_gap(tmp_path)

            def boom(*_args, _exc=exc, **_kwargs):
                raise _exc

            with monkeypatch.context() as m:
                # The fold, after the gap is acknowledged (the channel check before it is `names_used`, #816).
                m.setattr("brain.emotion.engine.engine_for", boom)
                result = reconcile_self_read(persona_dir=tmp_path, action=action, channel="grief", delta=0.3)
            assert result == {"error": f"{_CHANGE_STEM}: {reason}"}  # the reason by the class that reached the catch
            assert str(exc) not in result["error"]
            state, _ = load_or_recover(tmp_path)
            assert state.current_gap is not None
            assert state.current_gap.status == "acknowledged"
            assert "grief" in state.current_gap.channel_cooldowns
            assert load_audit(tmp_path)["reconciles_called"] == 0


def test_a_channel_check_raising_returns_error_and_leaves_the_gap_untouched(tmp_path: Path, monkeypatch) -> None:
    """#816: the channel is checked before the gap is touched, so a check that raises changes nothing, and a lock that stayed
    busy gets the text that says so (not the change step's text, which says the gap is already acknowledged)."""
    from brain.self_model.resolve import load_audit
    from brain.utils.file_lock import LockTimeoutError

    for exc, reason in _reason_rows(change=True):
        _seed_open_gap(tmp_path)

        def boom(*_args, _exc=exc, **_kwargs):
            raise _exc

        with monkeypatch.context() as m:
            m.setattr("brain.emotion.vocabulary_access.names_used", boom)
            result = reconcile_self_read(persona_dir=tmp_path, action="revise", channel="grief", delta=0.3)
        expected = _BUSY_TEXTS["fallback"] if isinstance(exc, LockTimeoutError) else f"{_CHANGE_STEM}: {reason}"
        assert result == {"error": expected}
        state, _ = load_or_recover(tmp_path)
        assert state.current_gap is not None
        assert state.current_gap.status == "open"
        assert "grief" not in (state.current_gap.channel_cooldowns or {})
        assert load_audit(tmp_path)["reconciles_called"] == 0


# --- a change the engine swallowed a failure for is not reported as written (RE19 item 2, #803 step 20) -----------------


def _change_log_lines(persona_dir: Path) -> int:
    from brain.emotion import engine_files

    return sum(len(p.read_text(encoding="utf-8").splitlines()) for p in engine_files.changes_dir(persona_dir).glob("*.jsonl"))


def test_a_failed_queue_append_returns_the_error_leaves_the_change_log_empty_and_a_retry_writes_one_copy(tmp_path: Path, monkeypatch) -> None:
    from brain.emotion import engine_files
    from brain.self_model.resolve import load_audit

    _go_live(tmp_path, joy=5.0)
    _seed_open_gap(tmp_path, per_channel={"joy": 4.0})
    queued_before = len(engine_files.read_queue(tmp_path, from_line=0).events)
    with monkeypatch.context() as m:
        m.setattr(engine_files, "append_event", lambda *_a, **_k: False)
        result = reconcile_self_read(persona_dir=tmp_path, action="revise", channel="joy", delta=-0.2)
    assert result == {"error": f"{_CHANGE_STEM}: something could not be read or saved."}
    assert "delta_written" not in result
    assert _change_log_lines(tmp_path) == 0  # nothing in either file
    assert len(engine_files.read_queue(tmp_path, from_line=0).events) == queued_before
    state, _ = load_or_recover(tmp_path)
    assert state.current_gap is not None and state.current_gap.status == "acknowledged"  # as RC18 left it
    assert load_audit(tmp_path)["reconciles_called"] == 0

    again = reconcile_self_read(persona_dir=tmp_path, action="revise", channel="joy", delta=-0.2)  # callable straight away
    assert again["delta_written"] is True
    assert len(engine_files.read_queue(tmp_path, from_line=0).events) == queued_before + 1
    assert _change_log_lines(tmp_path) == 1  # one copy of the change, not two


def test_a_lock_timeout_or_a_bug_inside_the_engine_is_an_error_not_a_written_change(tmp_path: Path, monkeypatch) -> None:
    from brain.emotion import engine_files
    from brain.self_model.resolve import load_audit
    from brain.utils.file_lock import LockTimeoutError

    _go_live(tmp_path, joy=5.0)
    for raised, reason in (
        (LockTimeoutError("engine lock"), _CHANGE_FALLBACK_REASON),
        (PermissionError("denied"), "something could not be read or saved."),
        (RuntimeError("engine bug"), "an unexpected error happened."),
    ):
        _seed_open_gap(tmp_path, per_channel={"joy": 4.0})

        def boom(*_a, _raised=raised, **_k):
            raise _raised

        with monkeypatch.context() as m:
            m.setattr(engine_files, "state_lock", boom)
            result = reconcile_self_read(persona_dir=tmp_path, action="accept", channel="joy", delta=0.3)
        assert result == {"error": f"{_CHANGE_STEM}: {reason}"}
        assert load_audit(tmp_path)["reconciles_called"] == 0
        assert engine_files.read_queue(tmp_path, from_line=0).events == []  # nothing reached the queue


def test_a_channel_no_bridge_can_add_is_refused_before_the_gap_is_touched(tmp_path: Path) -> None:
    """#816: with no bridge a channel she lacks cannot be folded, so the call says so and changes nothing: the gap stays open,
    the channel gets no cooldown and the counter is not incremented."""
    from brain.self_model.reconcile import _NAME_MISSING
    from brain.self_model.resolve import load_audit

    _go_live(tmp_path, joy=5.0)
    _seed_open_gap(tmp_path, per_channel={"zorblesque": 4.0})
    result = reconcile_self_read(persona_dir=tmp_path, action="revise", channel="zorblesque", delta=0.5)
    assert result == {"error": _NAME_MISSING.format(channel="zorblesque")}
    state, _ = load_or_recover(tmp_path)
    assert state.current_gap is not None
    assert state.current_gap.status == "open"
    assert "zorblesque" not in (state.current_gap.channel_cooldowns or {})
    assert load_audit(tmp_path)["reconciles_called"] == 0


def test_a_channel_the_name_gate_refuses_is_refused_in_the_bridge_before_the_gap_is_touched(tmp_path: Path) -> None:
    """#816: even the bridge cannot add a name the gate refuses (here, too long), so the call says so and changes nothing."""
    from brain.dev_constants import EMOTION_NAME_MAX_CHARS
    from brain.emotion import vocabulary
    from brain.self_model.reconcile import _NAME_REFUSED
    from brain.self_model.resolve import load_audit

    vocabulary.set_bridge_owner(True)  # as in the bridge (tests/conftest.py restores the flag)
    _go_live(tmp_path, joy=5.0)
    channel = "a" * (EMOTION_NAME_MAX_CHARS + 1)
    _seed_open_gap(tmp_path)
    result = reconcile_self_read(persona_dir=tmp_path, action="accept", channel=channel, delta=0.4)
    assert result == {"error": _NAME_REFUSED.format(channel=channel)}
    state, _ = load_or_recover(tmp_path)
    assert state.current_gap is not None
    assert state.current_gap.status == "open"
    assert channel not in (state.current_gap.channel_cooldowns or {})
    assert vocabulary.get(channel) is None
    assert load_audit(tmp_path)["reconciles_called"] == 0


@pytest.mark.no_base_failure(reason="pins behaviour #816 keeps: a zero change is never name-checked, so it adds no placeholder and is acknowledged as before")
def test_a_zero_change_on_a_channel_she_lacks_adds_no_placeholder_and_is_acknowledged(tmp_path: Path) -> None:
    from brain.emotion import vocabulary

    vocabulary.set_bridge_owner(True)  # as in the bridge, the one process that adds a name (tests/conftest.py restores the flag)
    _go_live(tmp_path, joy=5.0)
    _seed_open_gap(tmp_path, per_channel={"zorblesque": 4.0})
    result = reconcile_self_read(persona_dir=tmp_path, action="accept", channel="zorblesque", delta=0.0)
    assert result == {"ok": True, "action": "accept", "channel": "zorblesque", "delta_written": False}
    assert vocabulary.get("zorblesque") is None
    state, _ = load_or_recover(tmp_path)
    assert state.current_gap is not None and state.current_gap.status == "acknowledged"


# --- the channel vanishes from her vocabulary between the check and the fold (#875) --------------------------------------


def _write_vocabulary(persona_dir: Path, *names: str) -> None:
    """Rewrite her whole vocabulary file on disk with exactly these entries, as a rebuild or a repair does."""
    import json

    entries = [
        {"name": n, "description": "a word of her own", "category": "persona_extension", "decay_half_life_days": 5.0, "intensity_clamp": 10.0}
        for n in names
    ]
    (persona_dir / "emotion_vocabulary.json").write_text(json.dumps({"version": 1, "emotions": entries}), encoding="utf-8")


def _after_the_state_change(monkeypatch, then) -> None:
    """Run `then` once the real state change is saved and its lock released, before the fold: where another writer can land."""
    from brain.self_model import reconcile

    real = reconcile._change_current_gap

    def change_then(*args, **kwargs):
        result = real(*args, **kwargs)
        then()
        return result

    monkeypatch.setattr(reconcile, "_change_current_gap", change_then)


def _live_with_a_word_of_her_own(persona_dir: Path) -> None:
    """Live, no bridge in this process: her file holds "zorblesque", so the channel check passes; without it the fold drops it."""
    _write_vocabulary(persona_dir, "zorblesque")
    _go_live(persona_dir, joy=5.0)


@pytest.mark.parametrize(
    "previous",
    [
        {"status": "open", "last_seen_ts": "2026-12-01T10:00:00+00:00", "channel_cooldowns": {"joy": "2026-12-02T10:00:00Z"}},
        {"status": "acknowledged", "last_seen_ts": None, "channel_cooldowns": {"zorblesque": "2026-12-02T10:00:00Z"}},
    ],
    ids=["open", "acknowledged_earlier"],
)
def test_a_channel_gone_before_the_fold_is_an_error_and_the_gap_is_put_back(tmp_path: Path, monkeypatch, previous) -> None:
    """The change was dropped, so the call may not report ok, count a reconcile or leave the gap hidden for its cooldown."""
    from brain.emotion import engine_files
    from brain.self_model.reconcile import _NAME_MISSING
    from brain.self_model.resolve import load_audit

    _live_with_a_word_of_her_own(tmp_path)
    _seed_open_gap(tmp_path, per_channel={"zorblesque": 4.0}, **previous)
    earlier = Gap(per_channel={"grief": 2.0}, magnitude=2.0, unnamed_pressure=0.0, status="resolved", first_seen_ts="2026-11-01T10:00:00+00:00")
    save(tmp_path, SelfModelState(current_gap=load_or_recover(tmp_path)[0].current_gap, gap_history=[earlier]))
    before, _ = load_or_recover(tmp_path)
    assert before.gap_history == [earlier]
    queued = len(engine_files.read_queue(tmp_path, from_line=0).events)
    _after_the_state_change(monkeypatch, lambda: _write_vocabulary(tmp_path))

    result = reconcile_self_read(persona_dir=tmp_path, action="revise", channel="zorblesque", delta=0.5)

    assert result == {"error": _NAME_MISSING.format(channel="zorblesque")}
    assert load_or_recover(tmp_path)[0] == before  # status, cooldowns, last_seen_ts and the history exactly as they were
    assert load_audit(tmp_path)["reconciles_called"] == 0
    assert len(engine_files.read_queue(tmp_path, from_line=0).events) == queued


@pytest.mark.parametrize("writer", ["a_new_gap", "her_own_dismissal"])
def test_a_gap_another_writer_changed_before_the_undo_is_left_alone(tmp_path: Path, monkeypatch, writer: str) -> None:
    """The undo touches only the gap this call acknowledged: a gap saved in between, or a later choice on the same gap, wins.
    The result then does not claim that nothing was changed."""
    import threading

    from brain.self_model.resolve import load_audit
    from brain.self_model.state import locked, push_gap

    _live_with_a_word_of_her_own(tmp_path)
    _seed_open_gap(tmp_path, per_channel={"zorblesque": 4.0})
    written: list[SelfModelState] = []

    def write() -> None:
        with locked(tmp_path):
            state, _ = load_or_recover(tmp_path)
            assert state.current_gap is not None
            if writer == "a_new_gap":
                state = push_gap(state, Gap(per_channel={"grief": 2.0}, magnitude=2.0, unnamed_pressure=0.0))
            else:
                state.current_gap.status = "dismissed"
            save(tmp_path, state)
            written.append(state)

    def both() -> None:
        _write_vocabulary(tmp_path)
        t = threading.Thread(target=write, daemon=True)
        t.start()
        t.join(10)

    _after_the_state_change(monkeypatch, both)
    result = reconcile_self_read(persona_dir=tmp_path, action="revise", channel="zorblesque", delta=0.5)

    assert len(written) == 1
    assert load_or_recover(tmp_path)[0] == written[0]
    assert result == {"error": f"{_CHANGE_STEM}: an unexpected error happened."}
    assert load_audit(tmp_path)["reconciles_called"] == 0


def test_an_undo_that_cannot_get_the_lock_says_the_gap_is_still_acknowledged(tmp_path: Path, monkeypatch) -> None:
    from brain import dev_constants
    from brain.self_model.resolve import load_audit
    from brain.utils.file_lock import file_lock

    monkeypatch.setattr(dev_constants, "SELF_MODEL_LOCK_WAIT_S", 0.2)
    _live_with_a_word_of_her_own(tmp_path)
    _seed_open_gap(tmp_path, per_channel={"zorblesque": 4.0})
    holder = file_lock(tmp_path / "self_model_state.json")

    def both() -> None:
        _write_vocabulary(tmp_path)
        holder.__enter__()  # a stalled holder: it keeps the lock past the undo's whole wait

    _after_the_state_change(monkeypatch, both)
    try:
        result = reconcile_self_read(persona_dir=tmp_path, action="accept", channel="zorblesque", delta=0.5)
    finally:
        holder.__exit__(None, None, None)

    assert result == {"error": _LOCK_MESSAGES[3].replace("5 seconds", "0.2 seconds")}
    gap = load_or_recover(tmp_path)[0].current_gap
    assert gap is not None and gap.status == "acknowledged" and "zorblesque" in gap.channel_cooldowns  # as the text says
    assert load_audit(tmp_path)["reconciles_called"] == 0


def test_an_undo_whose_save_fails_returns_an_error_instead_of_raising(tmp_path: Path, monkeypatch) -> None:
    from brain.self_model.resolve import load_audit

    _live_with_a_word_of_her_own(tmp_path)
    _seed_open_gap(tmp_path, per_channel={"zorblesque": 4.0})

    def full_disk(*_args, **_kwargs):
        raise OSError(28, "No space left on device")

    def both() -> None:
        _write_vocabulary(tmp_path)
        monkeypatch.setattr("brain.self_model.reconcile.save", full_disk)  # from here on: only the undo saves

    _after_the_state_change(monkeypatch, both)
    result = reconcile_self_read(persona_dir=tmp_path, action="revise", channel="zorblesque", delta=0.5)

    assert result == {
        "error": f"{_CHANGE_STEM}: something could not be read or saved. "
        "The gap itself could not be reopened, so it still counts as acknowledged."  # the owner's yes on the wording: #956
    }
    gap = load_or_recover(tmp_path)[0].current_gap
    assert gap is not None and gap.status == "acknowledged"  # as the text says
    assert load_audit(tmp_path)["reconciles_called"] == 0


def test_an_undo_that_cannot_read_the_gap_says_it_is_still_acknowledged(tmp_path: Path, monkeypatch) -> None:
    """An unreadable state file loads as empty, which must not read as "somebody else changed the gap" (#956)."""
    from brain.health import json_io

    _live_with_a_word_of_her_own(tmp_path)
    _seed_open_gap(tmp_path, per_channel={"zorblesque": 4.0})
    read_bytes = json_io.read_bytes_stat

    def unreadable(path: Path, *args, **kwargs):
        if path.name.startswith("self_model_state.json"):
            raise OSError(5, "Input/output error")
        return read_bytes(path, *args, **kwargs)

    def both() -> None:
        _write_vocabulary(tmp_path)
        monkeypatch.setattr(json_io, "read_bytes_stat", unreadable)

    _after_the_state_change(monkeypatch, both)
    result = reconcile_self_read(persona_dir=tmp_path, action="revise", channel="zorblesque", delta=0.5)

    assert result == {
        "error": f"{_CHANGE_STEM}: something could not be read or saved. "
        "The gap itself could not be reopened, so it still counts as acknowledged."
    }


@pytest.mark.no_base_failure(reason="main never says the sentence; guards the first version of #985, which said it here too")
@pytest.mark.parametrize("status", ["acknowledged", "dismissed"])
def test_a_gap_that_was_not_open_is_not_called_reopened(tmp_path: Path, monkeypatch, status: str) -> None:
    _live_with_a_word_of_her_own(tmp_path)
    _seed_open_gap(tmp_path, per_channel={"zorblesque": 4.0}, status=status)

    def full_disk(*_args, **_kwargs):
        raise OSError(28, "No space left on device")

    def both() -> None:
        _write_vocabulary(tmp_path)
        monkeypatch.setattr("brain.self_model.reconcile.save", full_disk)

    _after_the_state_change(monkeypatch, both)
    result = reconcile_self_read(persona_dir=tmp_path, action="revise", channel="zorblesque", delta=0.5)
    assert result == {"error": f"{_CHANGE_STEM}: something could not be read or saved."}


def test_a_channel_gone_before_the_fold_with_no_current_gap_is_an_error_too(tmp_path: Path, monkeypatch) -> None:
    from brain.self_model.reconcile import _NAME_MISSING
    from brain.self_model.resolve import load_audit

    _live_with_a_word_of_her_own(tmp_path)
    _after_the_state_change(monkeypatch, lambda: _write_vocabulary(tmp_path))
    result = reconcile_self_read(persona_dir=tmp_path, action="revise", channel="zorblesque", delta=0.5)
    assert result == {"error": _NAME_MISSING.format(channel="zorblesque")}
    assert load_or_recover(tmp_path)[0].current_gap is None
    assert load_audit(tmp_path)["reconciles_called"] == 0


# --- the log line for a swallowed engine failure says specifically what went wrong (#803 step 20b) ----------------------


def _reconcile_log_records(caplog) -> list:
    return [r for r in caplog.records if r.getMessage().startswith("reconcile_self_read:")]


def test_the_log_line_for_a_swallowed_lock_timeout_names_the_class_and_text(tmp_path: Path, monkeypatch, caplog) -> None:
    import logging

    from brain.emotion import engine_files
    from brain.utils.file_lock import LockTimeoutError

    _go_live(tmp_path, joy=5.0)
    _seed_open_gap(tmp_path, per_channel={"joy": 4.0})

    def boom(*_a, **_k):
        raise LockTimeoutError("waited 30s for the engine lock")

    with monkeypatch.context() as m, caplog.at_level(logging.WARNING):
        m.setattr(engine_files, "state_lock", boom)
        result = reconcile_self_read(persona_dir=tmp_path, action="accept", channel="joy", delta=0.3)
    assert result == {"error": f"{_CHANGE_STEM}: {_CHANGE_FALLBACK_REASON}"}
    records = _reconcile_log_records(caplog)
    assert len(records) == 1
    logged = records[0].getMessage()
    assert "the change step failed" in logged and "LockTimeoutError: waited 30s for the engine lock" in logged
    assert "file: none named" in logged  # a lock timeout names no file
    assert records[0].exc_info is not None and records[0].exc_info[0] is LockTimeoutError


def test_the_log_line_for_a_swallowed_oserror_names_class_text_file_and_carries_the_traceback(tmp_path: Path, monkeypatch, caplog) -> None:
    import logging

    from brain.emotion import engine_files

    _go_live(tmp_path, joy=5.0)
    _seed_open_gap(tmp_path, per_channel={"joy": 4.0})
    refused = tmp_path / "emotion" / "queue.jsonl"

    def boom(*_a, **_k):
        raise PermissionError(13, "Permission denied", str(refused))

    with monkeypatch.context() as m, caplog.at_level(logging.WARNING):
        m.setattr(engine_files, "state_lock", boom)
        result = reconcile_self_read(persona_dir=tmp_path, action="accept", channel="joy", delta=0.3)
    assert result == {"error": f"{_CHANGE_STEM}: something could not be read or saved."}
    records = [r for r in caplog.records if r.getMessage().startswith("reconcile_self_read:")]
    assert len(records) == 1
    logged = records[0].getMessage()
    assert "PermissionError" in logged and "Permission denied" in logged and str(refused) in logged
    assert records[0].exc_info is not None and records[0].exc_info[0] is PermissionError  # the traceback is kept


def test_the_log_line_for_an_append_that_returned_false_says_so_and_names_the_queue_file(tmp_path: Path, monkeypatch, caplog) -> None:
    import logging

    from brain.emotion import engine_files

    _go_live(tmp_path, joy=5.0)
    _seed_open_gap(tmp_path, per_channel={"joy": 4.0})
    with monkeypatch.context() as m, caplog.at_level(logging.WARNING):
        m.setattr(engine_files, "append_event", lambda *_a, **_k: False)
        result = reconcile_self_read(persona_dir=tmp_path, action="revise", channel="joy", delta=-0.2)
    assert result == {"error": f"{_CHANGE_STEM}: something could not be read or saved."}
    records = [r for r in caplog.records if r.getMessage().startswith("reconcile_self_read:")]
    assert len(records) == 1
    logged = records[0].getMessage()
    assert "returned False" in logged and str(engine_files.queue_path(tmp_path)) in logged
    assert records[0].exc_info is None  # no exception exists for this kind


def test_the_log_line_for_an_unexpected_exception_in_the_engine_names_class_and_text(tmp_path: Path, monkeypatch, caplog) -> None:
    import logging

    from brain.bridge.cli_throttle import ThrottleDeferred
    from brain.emotion import engine_files

    _go_live(tmp_path, joy=5.0)
    _seed_open_gap(tmp_path, per_channel={"joy": 4.0})

    def boom(*_a, **_k):
        raise RuntimeError("a bug in the hook")

    with monkeypatch.context() as m, caplog.at_level(logging.WARNING):
        m.setattr(engine_files, "state_lock", boom)
        result = reconcile_self_read(persona_dir=tmp_path, action="accept", channel="joy", delta=0.3)
    assert result == {"error": f"{_CHANGE_STEM}: an unexpected error happened."}
    records = [r for r in caplog.records if r.getMessage().startswith("reconcile_self_read:")]
    assert len(records) == 1 and "RuntimeError: a bug in the hook" in records[0].getMessage()
    assert records[0].exc_info is not None and records[0].exc_info[0] is RuntimeError

    # The reason row follows the guard's class, not the swallowed exception's own class: a ThrottleDeferred that the
    # guard swallowed as a bug still gets the unexpected-error row, as before this step.
    _seed_open_gap(tmp_path, per_channel={"joy": 4.0})

    def deferred(*_a, **_k):
        raise ThrottleDeferred("a CLI slot was not free")

    with monkeypatch.context() as m:
        m.setattr(engine_files, "state_lock", deferred)
        again = reconcile_self_read(persona_dir=tmp_path, action="accept", channel="joy", delta=0.3)
    assert again == {"error": f"{_CHANGE_STEM}: an unexpected error happened."}
