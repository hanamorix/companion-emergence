"""Every read repairs what it finds damaged (#838 step 10; spec 3.3, 3.8, 3.16; acceptance A-2, A-22, A-36, A-73, A-76, A-77).

Each declared file's own entry cases are in ``test_declarations_838.py``; this file holds the read policies and what step 10
needs beyond a declaration: the arcs' replay, the emotion state's rebuild and the reflection gate.
"""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest

from brain.chat.reflection_gate import should_reflect
from brain.emotion import engine_files, vocabulary_file
from brain.emotion.engine_utils import Average, EmotionState, EngineState, day_of
from brain.files import protected_memory
from brain.health import json_io
from brain.ingest import extraction_backfill
from brain.narrative_memory.state import load_or_recover
from brain.update import overlay
from tests.unit.brain.emotion._engine_support import NOW, install, make_persona, row

_T = "2026-12-01T10:00:00+00:00"


def text(value) -> bytes:
    return (json.dumps(value, indent=2) + "\n").encode()


def _files(folder: Path) -> list[Path]:
    return sorted(p for p in folder.rglob("*") if p.is_file() and not p.name.endswith(".lock"))


def _rows(persona: Path) -> list[dict]:
    log = persona / "heartbeats.log.jsonl"
    lines = log.read_text(encoding="utf-8").splitlines() if log.exists() else []
    return [a for line in lines for a in json.loads(line)["anomalies"]]


# --- the policies --------------------------------------------------------------------------------


@pytest.mark.parametrize("policy", [json_io.Recovery.DEFAULT, json_io.Recovery.CONTENT], ids=["default", "content"])
@pytest.mark.parametrize("backup", [{"a": 1}, None], ids=["backup", "no-backup"])
def test_damaged_content_is_repaired_and_the_damaged_bytes_kept(tmp_path: Path, policy, backup):
    path = tmp_path / "source-manifest.json"
    path.write_bytes(b"{broken")
    if backup is not None:
        path.with_name(f"{path.name}.bak1").write_bytes(text(backup))

    got = json_io.read_json(path, default=dict, recover=policy, expect=dict, persona_dir=tmp_path)

    assert got == (backup or {}) == json.loads(path.read_bytes())
    (kept,) = (tmp_path / "damaged_files").rglob(path.name)
    assert kept.read_bytes() == b"{broken"


@pytest.mark.parametrize("policy", [json_io.Recovery.DEFAULT, json_io.Recovery.CONTENT], ids=["default", "content"])
def test_a_repair_that_cannot_be_written_is_an_io_fault_under_each_policy(tmp_path: Path, monkeypatch, policy):
    path = tmp_path / "state.json"
    path.write_bytes(b"{broken")

    def refuse(*args, **kwargs):
        raise PermissionError("synthetic")

    monkeypatch.setattr(json_io, "link_aside", refuse)

    if policy is json_io.Recovery.DEFAULT:
        assert json_io.read_json(path, default=dict, recover=policy, persona_dir=tmp_path) == {}
    else:
        with pytest.raises(json_io.JsonFileError):
            json_io.read_json(path, default=dict, recover=policy, persona_dir=tmp_path)
    assert path.read_bytes() == b"{broken"


@pytest.mark.parametrize("policy", [json_io.Recovery.DEFAULT, json_io.Recovery.CONTENT], ids=["default", "content"])
def test_a_damaged_import_source_stops_the_import_and_is_left_as_it_is(tmp_path: Path, monkeypatch, policy):
    """5.1's refusal for a file under neither root. The import itself reads its sources with RAISE (3.12)."""
    monkeypatch.setenv("KINDLED_HOME", str(tmp_path / "home"))
    source = tmp_path / "another-install" / "nell_soul.json"
    source.parent.mkdir()
    source.write_bytes(b"{broken")

    with pytest.raises(json_io.JsonFileError):
        json_io.read_json(source, default=dict, recover=policy, expect=dict)

    assert _files(source.parent) == [source] and source.read_bytes() == b"{broken"


# --- the reflection gate (A-76) ------------------------------------------------------------------


@pytest.mark.parametrize(
    "entry",
    [5, {"last_reflection_ts": "soon"}, {"last_reflection_ts": "2026-12-23T00:00:00"}],
    ids=["not-an-object", "bad-time", "no-zone"],
)
def test_a_bad_reflection_entry_costs_one_reflection_not_one_on_every_turn(tmp_path: Path, entry):
    path = tmp_path / "reflection_state.json"
    path.write_bytes(text({"attunement": entry, "monologue": {"last_reflection_ts": _T}}))
    now = datetime(2026, 12, 23, tzinfo=UTC)
    signal = SimpleNamespace(score=1.0)

    decisions = [should_reflect(signal, tmp_path, kind="attunement", now=now + timedelta(seconds=n)) for n in range(3)]

    assert decisions == [True, False, False]
    assert json.loads(path.read_bytes())["monologue"] == {"last_reflection_ts": _T}


# --- the arcs (A-73) -----------------------------------------------------------------------------


def _arc(arc_id: str, state: str = "closed", **extra) -> dict:
    return {
        "id": arc_id,
        "state": state,
        "seed_anchor_type": "dream",
        "seed_anchor_ref": "r",
        "seed_memory_ids": [],
        "title": arc_id,
        "opened_at_iso": _T,
        "lived_age_at_open": 1.0,
        "last_extended_at_iso": _T,
        "closed_at_iso": _T if state == "closed" else None,
        "lived_age_at_close": 2.0 if state == "closed" else None,
        "members": [],
        "max_member_emotion_normalised": 0.7,
        "dominant_non_grief_emotion": ["joy", 6.0],
        **extra,
    }


def _events(arc_id: str, **closed) -> list[dict]:
    return [
        {"event": "arc_opened", "arc_id": arc_id, "title": arc_id, "ts_iso": _T},
        {"event": "arc_closed", "arc_id": arc_id, "ts_iso": _T, **closed},
    ]


def test_a_replay_keeps_a_closed_arcs_figures_and_an_arc_the_log_no_longer_has(tmp_path: Path):
    recorded = {"max_member_emotion_normalised": 0.4, "dominant_non_grief_emotion": ["grief", 3.0]}
    events = [*_events("with", **recorded), *_events("without")]
    (tmp_path / "arcs.log.jsonl").write_bytes("".join(json.dumps(e) + "\n" for e in events).encode())
    held = {"open": {"lost": _arc("lost", "open")}, "recently_closed": [_arc("without")], "last_pass_ts_iso": None}
    (tmp_path / "arcs_state.json").write_bytes(text(held))

    state = load_or_recover(tmp_path)

    figures = {a.id: (a.max_member_emotion_normalised, a.dominant_non_grief_emotion) for a in state.recently_closed}
    assert figures == {"with": (0.4, ("grief", 3.0)), "without": (0.7, ("joy", 6.0))}
    assert list(state.open) == ["lost"] and state.replayed


def test_a_repaired_snapshot_is_replayed_at_every_load_until_a_pass_saves(tmp_path: Path):
    # the snapshot's own time is newer than the log, so only the repair can force the replay
    (tmp_path / "arcs.log.jsonl").write_bytes((json.dumps(_events("logged")[0]) + "\n").encode())
    bad = {"open": {"a": 5}, "recently_closed": [], "last_pass_ts_iso": "2030-01-01T00:00:00+00:00"}
    (tmp_path / "arcs_state.json").write_bytes(text(bad))

    first, again = load_or_recover(tmp_path), load_or_recover(tmp_path)

    assert list(first.open) == list(again.open) == ["logged"] and again.replayed
    assert json.loads((tmp_path / "arcs_state.json").read_bytes())["last_pass_ts_iso"] is None


def test_a_closed_arc_whose_close_line_the_log_lost_is_not_opened_again(tmp_path: Path):
    (tmp_path / "arcs.log.jsonl").write_bytes((json.dumps(_events("done")[0]) + "\n").encode())
    saved = {"open": {}, "recently_closed": [_arc("done")], "last_pass_ts_iso": "2030-01-01T00:00:00+00:00"}
    (tmp_path / "arcs_state.json").write_bytes(text(saved))

    state = load_or_recover(tmp_path)

    assert not state.open and [a.id for a in state.recently_closed] == ["done"]


def test_a_state_without_the_moment_cursor_is_healthy_and_a_damaged_cursor_is_repaired_from_the_backup(tmp_path: Path):
    # no log here: with one, the repair forces a replay and the cursor is the log's (#676 D19)
    path = tmp_path / "arcs_state.json"
    old = text({"open": {}, "recently_closed": [], "last_pass_ts_iso": _T})  # as a version before #676 wrote it
    path.write_bytes(old)
    assert load_or_recover(tmp_path).anchor_cursor_iso is None and path.read_bytes() == old

    healthy = {"open": {}, "recently_closed": [], "last_pass_ts_iso": _T, "anchor_cursor_iso": _T}
    (tmp_path / "arcs_state.json.bak1").write_bytes(text(healthy))
    path.write_bytes(text({**healthy, "anchor_cursor_iso": 7}))
    assert load_or_recover(tmp_path).anchor_cursor_iso == _T


# --- the writes a read would undo ----------------------------------------------------------------


@pytest.mark.parametrize("write", ["add", "replace_fields"])
def test_a_feeling_the_read_would_take_out_is_refused_at_the_write(tmp_path: Path, write):
    path = tmp_path / "emotion_vocabulary.json"
    vocabulary_file.add(path, [("tideache", None)], persona_dir=tmp_path)
    before = path.read_bytes()
    bad = {"decay_half_life_days": "soon"}

    if write == "add":
        (result,) = vocabulary_file.add(path, [("saltgrief", bad)], persona_dir=tmp_path)
    else:
        (result,) = vocabulary_file.replace_fields(path, {"tideache": bad}, persona_dir=tmp_path)

    assert result.outcome == "refused" and path.read_bytes() == before


def test_a_backfill_target_is_found_by_its_session_when_one_before_it_was_left_out():
    targets = [{"sid": "s2", "from_ts": _T, "rows": 3, "seen": 3, "status": "open"}]
    plan = {"plan_id": "p", "status": "armed", "targets": targets, "counters": {"missing": 0}}

    done = extraction_backfill._close_target(plan, "p", {"sid": "s2", "from_ts": _T})
    gone = extraction_backfill._close_target(plan, "p", {"sid": "s1", "from_ts": _T})

    assert done["targets"][0]["status"] == "done" and gone is None


# --- the two files of no persona (A-36) ----------------------------------------------------------


def test_protected_identities_keeps_its_good_paths_and_is_repaired_by_the_next_check(tmp_path: Path, caplog):
    path = protected_memory.identities_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text({"/a": [[1, 2]], "/moved-away": "nonsense"}))

    assert protected_memory.load() == {"/a": frozenset({(1, 2)})}
    assert json.loads(path.read_bytes())["/moved-away"] == "nonsense"  # the check's read writes nothing

    with caplog.at_level(logging.WARNING):
        protected_memory.remember([])

    assert json.loads(path.read_bytes()) == {"/a": [[1, 2]]}
    assert "/moved-away" in caplog.text
    assert [p.name for p in path.parent.iterdir() if not p.name.endswith(".lock")] == [path.name]


def test_the_update_state_repairs_one_bad_entry_and_keeps_what_it_does_not_know(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("KINDLED_HOME", str(tmp_path))
    root = tmp_path / "brain-overlay"
    root.mkdir()
    (root / "current.json").write_bytes(text({"active": {"dir": "d1"}, "previous": {"dir": 5}, "later": 1}))

    assert overlay.read_state(root) == {"active": {"dir": "d1"}, "previous": None}
    overlay._write_state(root, {"dir": "d2"}, {"dir": "d1"})

    assert json.loads((root / "current.json").read_bytes())["later"] == 1
    assert not (tmp_path / "damaged_files").exists()


# --- the emotion state (A-77) --------------------------------------------------------------------

_SAVED = NOW - timedelta(hours=1)
_SWITCHED = NOW - timedelta(days=3)


def _feelings(saved: datetime, value: float) -> EngineState:
    day = day_of(saved)
    held = {name: EmotionState(Average(value, 1.0), Average(value, 1.0), day) for name in ("grief", "joy")}
    return EngineState(saved_at=saved, last_update=saved, active_day=day, switch_over_at=_SWITCHED, emotions=held)


def _damage(path: Path, how: str) -> None:
    if how == "unreadable":
        path.write_bytes(b"\0" * 30)
        return
    data = json.loads(path.read_bytes())
    if how == "no-feelings":  # the list of feelings itself is of the wrong type: no name in it to read
        data["emotions"] = None
    else:
        data["emotions"]["joy"]["short"]["weight"] = "x"
    path.write_bytes(json.dumps(data).encode())


def _persona(tmp_path: Path, saved: datetime = _SAVED) -> Path:
    """A persona whose state has a main copy and one backup, with `grief` and `joy` at 7, and one memory of joy since the
    save. No memory holds grief, so grief can only come from a copy."""
    persona = make_persona(tmp_path / "bob", [row(NOW - timedelta(minutes=30), emotions={"joy": 2.0})])
    engine_files.save_state(persona, _feelings(saved, 7.0))
    engine_files.save_state(persona, _feelings(saved, 7.0))
    return persona


@pytest.mark.parametrize(
    ("live", "backup", "age_days", "joy_from"),
    [
        ("feeling", "feeling", 0, "memories"),
        ("unreadable", "feeling", 0, "memories"),
        ("feeling", "good", 45, "backup"),
        ("no-feelings", "good", 45, "backup"),
    ],
    ids=["bad-in-every-copy", "live-unreadable", "old-backup", "live-list-of-feelings-gone"],
)
def test_a_recovery_keeps_every_feeling_that_reads_and_rebuilds_only_the_others(tmp_path, live, backup, age_days, joy_from):
    persona = _persona(tmp_path, _SAVED - timedelta(days=age_days))
    path = engine_files.state_path(persona)
    _damage(path, live)
    if backup != "good":
        _damage(path.with_name(f"{path.name}.bak1"), backup)
    damaged = path.read_bytes()
    engine = install(persona)

    assert engine.is_live()  # a new process still knows the persona was switched over
    engine.recovery_rebuild()

    loaded = engine_files.read_state(persona)
    assert loaded.source == "main" and loaded.state.switch_over_at == _SWITCHED
    grief, joy = loaded.state.emotions["grief"], loaded.state.emotions["joy"]
    assert 0.0 < grief.long.avg <= 7.0  # never stronger than saved, never rebuilt from memories that do not hold it
    assert (joy.long.avg < 2.5) if joy_from == "memories" else (2.0 < joy.long.avg <= 7.0)
    (kept,) = (persona / "damaged_files").rglob(path.name)
    assert kept.read_bytes() == damaged
    (said,) = [r for r in _rows(persona) if r["file"] == path.name]
    assert said["action"] == ("entries_left_out" if joy_from == "memories" else "entries_put_back")


def test_a_feeling_bad_in_the_live_file_comes_from_the_backup_without_a_rebuild(tmp_path):
    persona = _persona(tmp_path)
    path = engine_files.state_path(persona)
    _damage(path, "feeling")
    damaged = path.read_bytes()
    engine = install(persona)

    assert engine.is_live() and not engine.needs_recovery()
    engine.note_active(NOW)

    loaded = engine_files.read_state(persona)
    assert loaded.source == "main" and loaded.state.emotions["grief"].long.avg == pytest.approx(7.0)
    (kept,) = (persona / "damaged_files").rglob(path.name)
    assert kept.read_bytes() == damaged
    assert path.with_name(f"{path.name}.bak1").read_bytes() != damaged  # not rotated over a backup


@pytest.mark.no_base_failure(reason="pins that S9 and S78 still hold where nothing reads (spec 3.8 (5)): the old code did the same")
def test_a_state_of_which_nothing_reads_is_rebuilt_and_no_copy_is_kept(tmp_path):
    persona = _persona(tmp_path)
    path = engine_files.state_path(persona)
    for copy in (path, path.with_name(f"{path.name}.bak1")):
        _damage(copy, "unreadable")
    engine = install(persona)
    engine._switch_over_at = _SWITCHED  # this process saw the persona switched over

    engine.recovery_rebuild()

    assert set(engine_files.read_state(persona).state.emotions) == {"joy"}
    assert not (persona / "damaged_files").exists()
