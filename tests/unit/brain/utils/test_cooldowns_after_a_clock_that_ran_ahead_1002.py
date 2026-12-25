"""A cooldown counts from a stored time. One a whole cooldown or more ahead of now was written while the computer's clock ran
ahead, so it holds nothing back (#1002). A smaller one can be an ordinary clock correction and still counts."""

from __future__ import annotations

import json
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest

from brain import dev_constants
from brain.attunement.ambient import select_surfaceable_patterns
from brain.chat.reflection_gate import should_reflect
from brain.chat.salience import SalienceSignal
from brain.engines._interests import Interest, InterestSet
from brain.engines.reflex import ArcFire, ReflexLog
from brain.initiate.audit import append_audit_row
from brain.initiate.gates import check_send_allowed
from brain.kindled_link.store import KindledLinkStore
from brain.maker import run_maker_tick
from brain.maker.charge import MakerCharge, save_charge
from brain.memory.store import MemoryStore
from brain.notes import run_notes_tick
from brain.notes.state import NotesState, save_notes_state
from brain.self_model import reconcile
from brain.soul.review import review_pending_candidates
from brain.soul.store import SoulStore
from tests.kindled_link.test_session_engine_pacing import _engine, _paired
from tests.unit.brain.attunement.test_ambient import _make_pattern
from tests.unit.brain.engines.test_interests import _sample_dict
from tests.unit.brain.engines.test_reflex import _build_engine, _engine_reads, _write_single_arc
from tests.unit.brain.initiate.test_gates import _delivered_row
from tests.unit.brain.soul.test_review import _AcceptProvider, _make_candidate, _write_candidates

NOW = datetime.now(UTC)
MONTH = timedelta(days=30)

# Each takes the times something was last done, and says whether it is held back now.


def _notes(home: Path, *done: datetime) -> bool:
    save_notes_state(home, NotesState(last_note_at=done[-1].isoformat()))
    made: list[int] = []
    run_notes_tick(
        home, config=SimpleNamespace(notes_enabled=True, notes_folder=str(home)), provider=None, silence_hours=99.0,
        now=NOW, cooldown_hours=10.0, daily_cap=9, make_fn=lambda **_: made.append(1),
    )
    return not made


def _maker(home: Path, *done: datetime) -> bool:
    save_charge(home, MakerCharge(99.0, NOW.isoformat(), done[-1].isoformat(), 0))
    made: list[int] = []
    store = MemoryStore(":memory:")
    run_maker_tick(
        home, store=store, provider=None, now=NOW, threshold=1.0, cooldown_hours=10.0, daily_cap=9,
        make_fn=lambda **_: made.append(1),
    )
    store.close()
    return not made


def _research(home: Path, *done: datetime) -> bool:
    interest = Interest.from_dict(_sample_dict(pull_score=7.0, last_researched_at=done[-1].isoformat()))
    return not InterestSet(interests=(interest,)).list_eligible(pull_threshold=6.0, cooldown_hours=10.0, now=NOW)


def _defer(home: Path, *done: datetime) -> bool:
    candidate = _make_candidate("deferred") | {"last_deferred_at": done[-1].isoformat()}
    _write_candidates(home, [candidate])
    store, souls = MemoryStore(":memory:"), SoulStore(":memory:")
    report = review_pending_candidates(
        home, store=store, soul_store=souls, provider=_AcceptProvider(), defer_cooldown_hours=10
    )
    store.close()
    souls.close()
    return report.examined == 0


def _reflection(home: Path, *done: datetime) -> bool:
    state = {"attunement": {"last_reflection_ts": done[-1].isoformat()}}
    (home / "reflection_state.json").write_text(json.dumps(state), encoding="utf-8")
    return not should_reflect(SalienceSignal.maximal(), home, kind="attunement", now=NOW)


def _pattern(home: Path, *done: datetime) -> bool:
    return not select_surfaceable_patterns([_make_pattern("p", "known", last_addressed_at=done[-1].isoformat())])


def _reconcile(home: Path, *done: datetime) -> bool:
    gap = SimpleNamespace(channel_cooldowns={"grief": reconcile._cooldown_until(done[-1])})
    return reconcile.is_channel_in_cooldown(gap, "grief", now=NOW)


def _link_message(home: Path, *done: datetime) -> bool:
    engine, store = _engine(home)
    store.create_session("kid_a", "s", NOW)
    store.bump_session_outbound("kid_a", "s", done[-1])
    return not engine.can_send_now("kid_a", "s", NOW)


def _link_session(home: Path, *done: datetime) -> bool:
    engine, store = _engine(home)
    _paired(store, NOW)
    for n, at in enumerate(done):
        store.create_session("kid_a", f"s{n}", at)
        engine_cooldown = timedelta(hours=dev_constants.KINDLED_LINK_SESSION_COOLDOWN_HOURS)
        store.end_session("kid_a", f"s{n}", now=at, cooldown_until=at + engine_cooldown)
    return not engine.can_start_session("kid_a", NOW)


def _message_gap(home: Path, *done: datetime) -> bool:
    for n, at in enumerate(done):
        append_audit_row(home, _delivered_row(f"ia_{n}", at.isoformat()))
    return not check_send_allowed(home, urgency="quiet", now=NOW, quiet_min_gap_hours=10.0)[0]


def _message_cap(home: Path, *done: datetime) -> bool:
    for n, at in enumerate(done):
        append_audit_row(home, _delivered_row(f"ia_{n}", at.isoformat()))
    return not check_send_allowed(home, urgency="quiet", now=NOW, quiet_min_gap_hours=0.0, quiet_cap=1)[0]


SITES: list[tuple[Callable[..., bool], timedelta]] = [
    (_notes, timedelta(hours=10)),
    (_maker, timedelta(hours=10)),
    (_research, timedelta(hours=10)),
    (_defer, timedelta(hours=10)),
    (_reflection, timedelta(seconds=90)),
    (_pattern, timedelta(hours=dev_constants.ATTUNEMENT_ADDRESS_COOLDOWN_HOURS)),
    (_reconcile, timedelta(hours=reconcile._TICK_HOURS * reconcile._RECONCILE_COOLDOWN_TICKS)),
    (_link_message, timedelta(seconds=dev_constants.KINDLED_LINK_MIN_OUTBOUND_GAP_SECONDS)),
    (_link_session, timedelta(hours=dev_constants.KINDLED_LINK_SESSION_COOLDOWN_HOURS)),
    (_message_gap, timedelta(hours=10)),
    (_message_cap, timedelta(hours=24)),
]


@pytest.mark.parametrize(("held_back", "cooldown"), SITES, ids=[f.__name__.strip("_") for f, _ in SITES])
def test_only_a_time_that_can_be_real_holds_her_back(
    tmp_path: Path, held_back: Callable[..., bool], cooldown: timedelta
) -> None:
    def after(name: str, *done: datetime) -> bool:
        (tmp_path / name).mkdir()
        return held_back(tmp_path / name, *done)

    assert not after("ahead", NOW + MONTH)
    assert after("just done", NOW - cooldown / 2)
    assert after("clock set back a little", NOW + cooldown / 2)
    assert not after("long ago", NOW - cooldown * 2)
    assert after("ahead, then really done", NOW + MONTH, NOW - cooldown / 2)


def test_a_reflex_rests_after_a_real_fire_and_not_after_an_impossible_one(tmp_path: Path, emotion_engine_stub) -> None:
    _write_single_arc(tmp_path / "arcs.json", trigger={"love": 5}, cooldown_hours=10.0)
    _engine_reads(emotion_engine_stub, {"love": 8.0}, high={"love"})
    store = MemoryStore(":memory:")

    def rests(*done: datetime) -> bool:
        fires = tuple(ArcFire("test_arc", at, {"love": 8.0}, "m") for at in done)
        ReflexLog(fires=fires).save(tmp_path / "log.json")
        return any(s.reason == "cooldown_active" for s in _build_engine(tmp_path, store).run_tick(dry_run=True).arcs_skipped)

    try:
        assert not rests(NOW + MONTH)
        assert not rests(NOW - timedelta(hours=20))
        assert rests(NOW + timedelta(hours=5))
        assert rests(NOW + MONTH, NOW - timedelta(hours=5))
        _write_single_arc(tmp_path / "arcs.json", trigger={"love": 5}, cooldown_hours=1e9)  # "never again"
        assert rests(NOW - timedelta(hours=20))
    finally:
        store.close()


def test_the_real_end_of_a_cooldown_is_found_behind_an_impossible_one(tmp_path: Path) -> None:
    store = KindledLinkStore(tmp_path / "k.db")
    for name, until in (("a", NOW + timedelta(hours=3)), ("b", NOW + MONTH)):
        store.create_session("kid_a", name, NOW)
        store.end_session("kid_a", name, now=NOW, cooldown_until=until)
    assert store.latest_cooldown_until("kid_a") == (NOW + MONTH).isoformat()
    assert store.latest_cooldown_until("kid_a", before=NOW + timedelta(hours=12)) == (NOW + timedelta(hours=3)).isoformat()
