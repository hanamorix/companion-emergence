"""The files that declare their entries (#838 step 9b; spec 3.13 to 3.16; acceptance A-69, A-75 and, per file, A-66 to A-68
and A-70). ``interests.json`` has its own tests (``test_entry_repair_838.py``), with the step itself."""

from __future__ import annotations

import ast
import copy
import json
import logging
from datetime import UTC, datetime
from pathlib import Path

import pytest

from brain import forgetting
from brain.bridge import call_counter
from brain.chat import pass2_queue, reflection_gate
from brain.creative import dna
from brain.emotion import vocabulary_file
from brain.engines import daemon_state, heartbeat, reflex, research
from brain.felt_time import state as felt_state
from brain.files import protected_memory
from brain.health import entries as entry_repair
from brain.health import json_io
from brain.ingest import extraction_backfill, ingest_utils
from brain.initiate import new_sources
from brain.maker import charge
from brain.migrator.og_reflex import migrate_reflex_arcs
from brain.narrative_memory import state as arcs
from brain.persona_config import _ENTRIES as PERSONA_ENTRIES
from brain.persona_config import PersonaConfig
from brain.self_model import resolve
from brain.self_model import state as self_model_state
from brain.update import overlay
from tests.source_tree import brain_sources, brain_trees

_T = "2026-12-01T10:00:00Z"


def text(value) -> bytes:
    return (json.dumps(value, indent=2) + "\n").encode()


def _changed(document, path, value):
    """``document`` with the member at ``path`` replaced (``...``: removed)."""
    out = copy.deepcopy(document)
    at = out
    for key in path[:-1]:
        at = at[key]
    if value is ...:
        del at[path[-1]]
    else:
        at[path[-1]] = value
    return out


def _feeling(name: str) -> dict:
    return {
        "name": name,
        "description": f"about {name}",
        "category": "persona_extension",
        "decay_half_life_days": 7.0,
        "mood": "unknown field",
    }


def _arc(name: str) -> dict:
    return {
        "name": name,
        "description": "d",
        "trigger": {"joy": 5.0},
        "days_since_human_min": 0.0,
        "cooldown_hours": 1.0,
        "action": "a",
        "output_memory_type": "reflex_journal",
        "prompt_template": "t",
        "mood": "unknown field",
    }


def _fire(name: str) -> dict:
    return {"arc": name, "fired_at": _T, "trigger_state": {"joy": 6.0}, "output_memory_id": None, "mood": "unknown field"}


def _research(name: str) -> dict:
    return {
        "interest_id": name,
        "topic": "tides",
        "fired_at": _T,
        "trigger": "manual",
        "web_used": False,
        "web_result_count": 0,
        "output_memory_id": None,
        "mood": "unknown field",
    }


def _tendency(name: str) -> dict:
    return {"name": name, "reasoning": "seen often", "mood": "unknown field"}


def _section(theme: str) -> dict:
    return {"timestamp": _T, "dominant_emotion": "joy", "intensity": 5, "theme": theme, "summary": "s", "mood": "unknown"}


_LATER = {"a newer version": ["wrote", "this"]}


def _moment(kind: str) -> dict:
    ref = f"{kind}.log.jsonl:1"
    return {"type": kind, "ts": _T, "label": "tides", "source_ref": ref, "event_type": "", "mood": "unknown field"}


def _gap(day: str) -> dict:
    return {
        "per_channel": {"joy": 1.0},
        "magnitude": 1.0,
        "unnamed_pressure": 0.0,
        "note": None,
        "status": "open",
        "first_seen_ts": f"{day}T10:00:00+00:00",
        "last_seen_ts": f"{day}T11:00:00+00:00",
        "sustained_ticks": 1,
        "channel_cooldowns": {},
        "directions": {"joy": 1},
        "mood": "unknown field",
    }


def _record(record_id: str) -> dict:
    return {"id": record_id, "kind": "monologue", "monologue_text": "tides", "mood": "unknown field"}


def _target(sid: str) -> dict:
    return {
        "sid": sid,
        "cutoff_ts": _T,
        "from_ts": _T,
        "to_ts": _T,
        "rows": 2,
        "seen": 0,
        "done_through_ts": None,
        "failures": 0,
        "status": "open",
        "mood": "unknown field",
    }


def _arc_of(arc_id: str) -> dict:
    return {
        "id": arc_id,
        "state": "open",
        "seed_anchor_type": "dream",
        "seed_anchor_ref": "r",
        "seed_memory_ids": ["m"],
        "title": arc_id,
        "opened_at_iso": _T,
        "lived_age_at_open": 1.0,
        "last_extended_at_iso": _T,
        "closed_at_iso": None,
        "lived_age_at_close": None,
        "members": [],
        "max_member_emotion_normalised": 0.0,
        "dominant_non_grief_emotion": None,
        "mood": "unknown field",
    }


# file -> (a healthy document with unknown names in it, the place of one entry, a wrong value there, what is left there when no
# backup has it: ``...`` for left out)
_FILES: dict[str, tuple[dict, tuple, object, object]] = {
    "emotion_vocabulary.json": (
        {"version": 1, "emotions": [_feeling("saltgrief"), _feeling("tideache"), _feeling("x" * 200)], "later": _LATER},
        ("emotions", 1),
        {**_feeling("tideache"), "decay_half_life_days": "soon"},
        ...,
    ),
    "reflex_arcs.json": (
        {"version": 1, "arcs": [_arc("a1"), _arc("a2"), _arc("a3")], "later": _LATER},
        ("arcs", 1),
        {**_arc("a2"), "trigger": {}},
        ...,
    ),
    "reflex_log.json": (
        {"version": 1, "fires": [_fire("a1"), _fire("a2"), _fire("a3")], "later": _LATER},
        ("fires", 1),
        {**_fire("a2"), "trigger_state": 5},
        ...,
    ),
    "research_log.json": (
        {"version": 1, "fires": [_research("i1"), _research("i2"), _research("i3")], "later": _LATER},
        ("fires", 1),
        {**_research("i2"), "web_result_count": "many"},
        ...,
    ),
    "creative_dna.json": (
        {
            "version": 1,
            "core_voice": "quiet",
            "strengths": ["listening", "waiting", "naming"],
            "tendencies": {"active": [_tendency("t1"), _tendency("t2")], "emerging": [], "fading": []},
            "influences": ["sea"],
            "avoid": ["haste"],
            "later": _LATER,
        },
        ("tendencies", "active", 1),
        {"name": "t2"},
        ...,
    ),
    "persona_config.json": (
        {
            "provider": "ollama",
            "searcher": "noop",
            "mcp_audit_log_level": "full",
            "user_name": "Bob",
            "last_opened_at": _T,
            "user_pronouns": {"subject": "they"},
            "notes_enabled": True,
            "notes_folder": "/notes",
            "kindled_link_enabled": False,
            "kindled_relay_url": None,
            "later": _LATER,
            "model": "sonnet",
        },
        ("provider",),
        "nobody",
        "claude-cli",
    ),
    "heartbeat_config.json": (
        {"dream_every_hours": 5.0, "reflex_enabled": False, "emit_memory": "never", "growth_every_hours": 9.0, "later": _LATER},
        ("dream_every_hours",),
        "often",
        ...,
    ),
    "heartbeat_state.json": (
        {
            "last_tick_at": _T,
            "last_dream_at": _T,
            "last_research_at": _T,
            "last_growth_at": _T,
            "tick_count": 41,
            "last_trigger": "open",
            "last_decay_at": None,  # every repair writes it null, so no backup's older time is used (#960)
            "later": _LATER,
        },
        ("tick_count",),
        "many",
        0,
    ),
    "daemon_state.json": (
        {
            "last_dream": _section("a dream"),
            "last_reflex": _section("a reflex"),
            "emotional_residue": {"emotion": "joy", "intensity": 2, "source": "dream", "decays_by": _T, "mood": "unknown"},
            "later": _LATER,
        },
        ("last_dream",),
        {**_section("a dream"), "intensity": "loud"},
        ...,
    ),
    "self_model_state.json": (
        {
            "current_gap": _gap("2026-12-04"),
            "gap_history": [_gap("2026-12-01"), _gap("2026-12-02"), _gap("2026-12-03")],
            "later": _LATER,
        },
        ("gap_history", 1),
        {**_gap("2026-12-02"), "magnitude": "big"},
        ...,
    ),
    "forgetting_state.json": ({"m1": 1, "m2": 2, "m3": 3}, ("m2",), "often", ...),
    "extraction_chunked_since.json": (
        {"sessions": {"s1": _T, "s2": _T, "s3": _T}, "later": _LATER},
        ("sessions", "s2"),
        "never",
        ...,
    ),
    "pass2_queue.json": ([_record("r1"), _record("r2"), _record("r3")], (1,), {"id": "r2", "kind": 5}, ...),
    "gate_thresholds.json": (
        {"reflex_confidence_min": 0.5, "meta_max_queue_depth": 3, "research_freshness_minutes": 12.5, "later": _LATER},
        ("meta_max_queue_depth",),
        "many",
        ...,
    ),
    "reflection_state.json": (
        {kind: {"last_reflection_ts": _T, "mood": "unknown field"} for kind in ("attunement", "monologue", "other")},
        ("monologue",),
        5,
        ...,
    ),
    "maker_charge.json": (
        {
            "charge": 3.0,
            "emotion_part": 1.0,
            "soul_part": 1.0,
            "dream_part": 1.0,
            "last_tick_ts": _T,
            "last_fire_ts": _T,
            "prior_soul_count": 4,
            "later": _LATER,
        },
        ("prior_soul_count",),
        "many",
        0,
    ),
    "self_model_audit.json": ({"gaps_surfaced": 3, "reconciles_called": 2, "later": _LATER}, ("gaps_surfaced",), "many", 0),
    "extraction_backfill_state.json": (
        {
            "schema_version": 1,
            "plan_id": "p1",
            "status": "armed",
            "mode": "heads",
            "cutoff_ts": _T,
            "sessions_cut_earlier": 0,
            "created_at": _T,
            "targets": [_target("s1"), _target("s2"), _target("s3")],
            "counters": dict.fromkeys(extraction_backfill._COUNTERS, 2),
            "later": _LATER,
        },
        ("targets", 1),
        {**_target("s2"), "rows": "many"},
        ...,
    ),
    "felt_time_state.json": (
        {
            "lived_age_hours": 500.5,
            "anchors": {"dream": _moment("dream"), "soul": _moment("soul"), "arc": _moment("arc")},
            "pressure": {"heartbeats": 5, "chat_turns": 2, "reflex_firings": 1, "wall_clock_s": 4500.0},
            "last_tick_ts": _T,
            "first_tick_ts": _T,
            "weather_baselines": {"joy": {"mean": 0.4}},
            "replayed": False,
            "horizon_pressure": {},
            "arc_anchors": [_moment("arc")],
            "energy_level": 8.0,
            "energy_long_avg": 7.0,
            "energy_long_weight": 1.0,
            "later": _LATER,
        },
        ("anchors", "dream"),
        {"type": "dream"},
        ...,
    ),
    # its "last pass" is null: a repair writes it so (the arcs' log is then replayed)
    "arcs_state.json": (
        {"open": {"a1": _arc_of("a1"), "a2": _arc_of("a2")}, "recently_closed": [], "last_pass_ts_iso": None, "later": _LATER},
        ("open", "a2"),
        5,
        ...,
    ),
}


def _load(name: str, persona: Path, **kwargs):
    """The file's own loader."""
    path = persona / name
    if name == "felt_time_state.json":
        return felt_state.load_or_recover(persona)[0]
    if name == "emotion_vocabulary.json":
        return vocabulary_file.read(path, persona_dir=persona, **kwargs).data
    if name == "reflex_arcs.json":
        return reflex.read_reflex_arcs(path, default_path=reflex.DEFAULT_ARCS_PATH, persona_dir=persona, **kwargs).data
    if name == "reflex_log.json":
        return reflex.ReflexLog.load(path, persona_dir=persona, **kwargs)
    if name == "research_log.json":
        return research.ResearchLog.load(path, persona_dir=persona, **kwargs)
    if name == "creative_dna.json":
        return dna.load_creative_dna(persona)
    if name == "persona_config.json":
        return PersonaConfig.load(path, persona_dir=persona, **kwargs)
    if name == "heartbeat_config.json":
        return heartbeat.HeartbeatConfig._load_internal(path, persona_dir=persona, **kwargs)
    if name == "heartbeat_state.json":
        return heartbeat.HeartbeatState.load(path, persona_dir=persona)
    if name == "self_model_state.json":
        return self_model_state.load_or_recover(persona)[0]
    if name == "forgetting_state.json":
        return forgetting._load_forgetting_state(persona)
    if name == "extraction_chunked_since.json":
        return ingest_utils._chunked_since(path, persona_dir=persona, **kwargs)
    if name == "pass2_queue.json":
        return pass2_queue._load_queue_unlocked(persona)
    if name == "gate_thresholds.json":
        return new_sources.load_gate_thresholds(persona)
    if name == "reflection_state.json":
        return reflection_gate._load(persona)
    if name == "maker_charge.json":
        return charge.load_charge(persona)
    if name == "self_model_audit.json":
        return resolve.load_audit(persona)
    if name == "extraction_backfill_state.json":
        return extraction_backfill.load_state(persona)
    if name == "arcs_state.json":
        return arcs.load_or_recover(persona)
    return daemon_state.load_daemon_state(persona)[0]


def _save(name: str, persona: Path, loaded) -> None:
    """The loader's own save of what it loaded."""
    path = persona / name
    if name == "felt_time_state.json":
        felt_state.persist(loaded, persona)
    elif name == "emotion_vocabulary.json":
        vocabulary_file.add(path, [("newfeeling", None)], persona_dir=persona)
    elif name == "reflex_arcs.json":
        return  # nothing saves a loaded arc set
    elif name == "creative_dna.json":
        dna.save_creative_dna(persona, loaded)
    elif name == "daemon_state.json":
        daemon_state.update_daemon_state(
            persona, daemon_type="research", dominant_emotion="joy", intensity=3, theme="t", summary="s"
        )
    elif name == "self_model_state.json":
        self_model_state.save(persona, loaded)
    elif name == "forgetting_state.json":
        forgetting._persist_forgetting_state(persona, loaded)
    elif name == "extraction_chunked_since.json":
        ingest_utils.mark_chunked_extraction(persona, "s9", None)
    elif name == "pass2_queue.json":
        pass2_queue.enqueue(_record("r9"), persona_dir=persona)
    elif name == "gate_thresholds.json":
        return  # hand-set: the app never writes it
    elif name == "reflection_state.json":
        reflection_gate._atomic_write(persona, loaded)
    elif name == "maker_charge.json":
        charge.save_charge(persona, loaded)
    elif name == "self_model_audit.json":
        resolve._save_audit(persona, loaded)
    elif name == "extraction_backfill_state.json":
        extraction_backfill.update_state(persona, lambda current: current)
    elif name == "arcs_state.json":
        arcs.save_state(persona, loaded)
    else:
        loaded.save(path, persona_dir=persona)


def _rows(persona: Path) -> list[dict]:
    log = persona / "heartbeats.log.jsonl"
    lines = log.read_text(encoding="utf-8").splitlines() if log.exists() else []
    return [a for line in lines for a in json.loads(line)["anomalies"]]


def _get(document, path):
    for key in path:
        document = document[key]
    return document


@pytest.mark.parametrize("name", list(_FILES))
def test_one_bad_entry_costs_only_itself_and_a_backup_gives_it_back(tmp_path: Path, name: str):
    healthy, at, wrong, left = _FILES[name]
    bad = _changed(healthy, at, wrong)
    for persona, backup in ((tmp_path / "with", healthy), (tmp_path / "without", None)):
        persona.mkdir()
        path = persona / name
        path.write_bytes(text(bad))
        if backup is not None:
            path.with_name(f"{name}.bak1").write_bytes(text(backup))

        _load(name, persona)

        now = json.loads(path.read_bytes())
        (row,) = _rows(persona)
        assert (persona / row["quarantine_path"]).read_bytes() == text(bad)
        if backup is not None:
            assert now == healthy and row["action"] == "entries_put_back"
        else:
            expected = _changed(healthy, at, left)
            # the two settings the app's first version wrote, and a state's counters, are written with their default
            assert now == expected, now
            assert row["action"] == "entries_left_out"


@pytest.mark.parametrize("name", list(_FILES))
def test_a_healthy_file_is_not_touched_and_a_save_keeps_what_the_app_does_not_know(tmp_path: Path, name: str):
    healthy, _at, _wrong, _left = _FILES[name]
    path = tmp_path / name
    path.write_bytes(text(healthy))
    path.with_name(f"{name}.bak1").write_bytes(b"not json")

    loaded = _load(name, tmp_path)
    assert path.read_bytes() == text(healthy) and not (tmp_path / "damaged_files").exists() and not _rows(tmp_path)

    _save(name, tmp_path, loaded)
    saved = json.loads(path.read_bytes())
    if isinstance(healthy, list):  # a file that is one list: no names of its own
        assert saved[0]["mood"] == healthy[0]["mood"]
        return
    if "later" in healthy:
        assert saved.get("later") == _LATER
    for key, value in healthy.items():  # every unknown field of an entry survives too
        first = value[0] if isinstance(value, list) and value else value
        if isinstance(first, dict) and "mood" in first and key != "emotional_residue":  # a fire writes a new residue
            now = saved[key][0] if isinstance(saved[key], list) else saved[key]
            assert now["mood"] == first["mood"], key
    assert not _rows(tmp_path)


_NO_DRY_RUN = (  # their loaders are reached by no dry-run mode and take no collector
    "creative_dna.json",
    "heartbeat_state.json",
    "daemon_state.json",
    "self_model_state.json",
    "forgetting_state.json",
    "pass2_queue.json",
    "gate_thresholds.json",
    "reflection_state.json",
    "maker_charge.json",
    "self_model_audit.json",
    "extraction_backfill_state.json",
    "arcs_state.json",
    "felt_time_state.json",
)


@pytest.mark.parametrize(
    "name",
    [n for n in _FILES if n not in _NO_DRY_RUN],
)
def test_a_dry_run_reads_the_merge_and_writes_nothing(tmp_path: Path, name: str):
    healthy, at, wrong, _left = _FILES[name]
    path = tmp_path / name
    path.write_bytes(text(_changed(healthy, at, wrong)))
    path.with_name(f"{name}.bak1").write_bytes(text(healthy))
    before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    reads = json_io.DryRunReads(tmp_path)

    _load(name, tmp_path, dry_reads=reads)

    assert {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()} == before
    assert [(d.path, d.copy) for d in reads.damaged] == [(path, "merged")]


# --------------------------------------------------------------------------------------------------
# A-66 to A-68: each file's declaration on a damaged copy, at sampled positions
# --------------------------------------------------------------------------------------------------

_SHAPES = {
    "felt_time_state.json": felt_state._ENTRIES,
    "emotion_vocabulary.json": vocabulary_file._ENTRIES,
    "reflex_arcs.json": reflex._ARC_ENTRIES,
    "reflex_log.json": reflex._FIRE_ENTRIES,
    "research_log.json": research._FIRE_ENTRIES,
    "creative_dna.json": dna._ENTRIES,
    "persona_config.json": PERSONA_ENTRIES,
    "heartbeat_config.json": heartbeat._CONFIG_ENTRIES,
    "heartbeat_state.json": heartbeat._STATE_ENTRIES,
    "daemon_state.json": daemon_state._ENTRIES,
    "self_model_state.json": self_model_state._ENTRIES,
    "forgetting_state.json": forgetting._ENTRIES,
    "extraction_chunked_since.json": ingest_utils._CHUNKED_SINCE_ENTRIES,
    "pass2_queue.json": pass2_queue._ENTRIES,
    "gate_thresholds.json": new_sources._ENTRIES,
    "reflection_state.json": reflection_gate._ENTRIES,
    "maker_charge.json": charge._ENTRIES,
    "self_model_audit.json": resolve._ENTRIES,
    "extraction_backfill_state.json": extraction_backfill._ENTRIES,
    "arcs_state.json": arcs._ENTRIES,
    # the two files of no persona, swept here; their reads are in test_flip_838
    "background_calls.json": call_counter._ENTRIES,
    "protected_identities.json": protected_memory._ENTRIES,
    "current.json": overlay._ENTRIES,
}
# a healthy document of each swept file that is not in _FILES
_OTHERS: dict[str, dict] = {
    "background_calls.json": {
        "days": {f"2026-12-0{n}": {"counts": {"bob": {"job": {"m": 2}}}, "hours": [0] * 24} for n in (1, 2, 3)}
    },
    "protected_identities.json": {f"/home/bob/{n}": [[1, n]] for n in (1, 2, 3)},
    "current.json": {"active": {"dir": "d2", "commit": "c"}, "previous": {"dir": "d1", "commit": "b"}},
}
_DAMAGE = {"zero": b"\0", "bad": b"\xff", "quote": b'"', "brace": b"}", "lost": b""}


def _names(document: dict, shape) -> set:
    """The entries of a document, by the part that holds them and their name."""
    read = entry_repair._read(text(document), shape, set(), set())
    return {(e.path, e.name) for e in read.good}


@pytest.mark.large_grid(reason="A-66 to A-68: each declared file, each kind of damage, positions through the whole file", ids=115)
@pytest.mark.parametrize("kind", list(_DAMAGE))
@pytest.mark.parametrize("name", [*_FILES, *_OTHERS])
def test_damage_anywhere_costs_nothing_a_backup_has_and_invents_nothing(name: str, kind: str):
    healthy = _FILES[name][0] if name in _FILES else _OTHERS[name]
    shape = _SHAPES[name]
    raw = text(healthy)
    original = _names(healthy, shape)
    wrong = []
    for a in range(1, len(raw) - 2, max(1, len(raw) // 60)):
        bad = raw[:a] + _DAMAGE[kind] + raw[a + 1 :]
        try:
            json.loads(bad)
            continue  # a change the file's own syntax does not show: limit 2 of 3.14
        except ValueError:
            pass
        alone = entry_repair.repair(bad, {}, shape)
        kept = set() if alone is None else _names(alone.data, shape)
        backed = entry_repair.repair(bad, {1: raw}, shape)
        merged = healthy if backed is None else backed.data  # None: the whole backup is restored
        if not original <= _names(merged, shape):
            wrong.append((a, "lost although the backup has it", original - _names(merged, shape)))
        if kind != "lost":
            invented = [n for n in kept - original if n[0][:1] != ("later",)]
            if kind == "quote":  # limit 2: one byte turned into exactly a quote can shorten a member's own name
                invented = [n for n in invented if not any(o[0] == n[0] and o[1].endswith(n[1]) for o in original)]
            if invented and alone is not None and not alone.maybe_missing:
                wrong.append((a, "an entry that was not in the file", invented))
    assert not wrong, wrong[:5]


# --------------------------------------------------------------------------------------------------
# A-75 and the unknown names
# --------------------------------------------------------------------------------------------------


def test_the_old_model_keys_survive_damage_at_every_position(tmp_path: Path):
    healthy = _changed(_FILES["persona_config.json"][0], ("tier_models",), {"background_classifier": "haiku"})
    raw = text(healthy)
    wrong = []
    for a in range(raw.index(b'"model"'), len(raw) - 1):
        repaired = entry_repair.repair(raw[:a] + b"\0" + raw[a + 1 :], {1: raw}, PERSONA_ENTRIES)
        if repaired is None or (repaired.data.get("model"), repaired.data.get("tier_models")) != (
            "sonnet",
            {"background_classifier": "haiku"},
        ):
            wrong.append(a)
    assert not wrong

    # removed at the last save, and the file then damaged: they come back and the row names them
    live = text(_changed(_changed(healthy, ("model",), ...), ("tier_models",), ...)).replace(b"}\n", b"\0\n")
    (tmp_path / "persona_config.json").write_bytes(live)
    (tmp_path / "persona_config.json.bak1").write_bytes(raw)
    assert PersonaConfig.load(tmp_path / "persona_config.json", persona_dir=tmp_path).legacy_model_settings == {
        "model": "sonnet",
        "tier_models": {"background_classifier": "haiku"},
    }
    (row,) = _rows(tmp_path)
    assert "model (bak1)" in row["detail"] and "tier_models (bak1)" in row["detail"]


@pytest.mark.parametrize(
    ("name", "part", "value", "standard"),
    [
        ("persona_config.json", "notes_enabled", "yes", False),  # a flag's check takes anything
        ("persona_config.json", "user_name", None, None),  # a text setting's check takes a blank
        ("heartbeat_config.json", "reflex_enabled", 1, True),
        ("heartbeat_config.json", "dream_every_hours", "7", 24.0),
    ],
    ids=["flag", "blank", "bool-setting", "float-setting"],
)
def test_an_unknown_name_is_not_read_as_a_missing_setting_of_another_type(tmp_path: Path, name, part, value, standard):
    healthy, *_ = _FILES[name]
    (tmp_path / f"{name}.bak1").write_bytes(text(healthy))
    live = {**_changed(healthy, (part,), ...), "zeta": value}
    (tmp_path / name).write_bytes(text(live))

    _load(name, tmp_path)

    now = json.loads((tmp_path / name).read_bytes())
    assert now["zeta"] == value and now[part] == standard


def test_a_non_date_day_is_carried_and_a_bad_day_of_the_counter_goes_to_the_apps_log(tmp_path: Path, caplog):
    path = call_counter.counts_path()  # under the data home, which the test fixtures point at a scratch folder
    path.parent.mkdir(parents=True, exist_ok=True)
    good = {"counts": {"bob": {"job": {"m": 2}}}, "hours": [0] * 24}
    path.write_bytes(text({"days": {"2026-12-01": good, "2026-12-02": {"hours": "x"}, "note": 5}}))

    with caplog.at_level(logging.WARNING):
        data = json_io.read_json(path, default=dict, entries=call_counter._ENTRIES, recover=json_io.Recovery.HEAL)

    assert data == json.loads(path.read_bytes()) == {"days": {"2026-12-01": good, "note": 5}}
    assert "not put back: days/2026-12-02" in caplog.text
    assert not (path.parent / "damaged_files").exists()


def test_a_heartbeat_state_of_which_nothing_reads_is_the_first_tick_again_and_stays_healthy(tmp_path: Path):
    path = tmp_path / "heartbeat_state.json"
    path.write_bytes(b"\0" * 20)

    assert heartbeat.HeartbeatState.load(path, persona_dir=tmp_path) is None
    state, anomaly = heartbeat.HeartbeatState.load_with_anomaly(path, persona_dir=tmp_path)

    assert anomaly is None and state is not None and state.tick_count == 0


def test_a_daemon_fire_keeps_the_growth_tick_and_the_other_sections(tmp_path: Path):
    healthy = {**_FILES["daemon_state.json"][0], "last_growth_tick_at": _T}
    (tmp_path / "daemon_state.json").write_bytes(text(healthy))

    _save("daemon_state.json", tmp_path, None)

    now = json.loads((tmp_path / "daemon_state.json").read_bytes())
    assert now["last_growth_tick_at"] == _T and now["last_reflex"] == healthy["last_reflex"]
    assert now["last_research"]["theme"] == "t"


def test_migrating_reflex_arcs_again_keeps_the_names_it_does_not_know(tmp_path: Path):
    bundled = json.loads(reflex.DEFAULT_ARCS_PATH.read_bytes())["arcs"][0]["name"]
    stamped = {**_arc(bundled), "created_at": _T}
    (tmp_path / "reflex_arcs.json").write_bytes(text({"version": 1, "arcs": [stamped], "later": _LATER}))

    migrate_reflex_arcs(persona_dir=tmp_path, og_reflex_engine_path=None)

    now = json.loads((tmp_path / "reflex_arcs.json").read_bytes())
    assert now["later"] == _LATER
    assert next(a for a in now["arcs"] if a["name"] == bundled)["mood"] == "unknown field"


# --------------------------------------------------------------------------------------------------
# A-69: every read of a declared file goes through its loader
# --------------------------------------------------------------------------------------------------

_DECLARED = ("interests.json", *_FILES, *_OTHERS, "emotion_state.json")
# names that stand for a declared file's path where a module builds it
_PATH_NAMES = {
    "counts_path", "vocabulary_path", "VOCABULARY_FILENAME", "CREATIVE_DNA_FILENAME", "_STATE_FILENAME", "identities_path",
    "_queue_path", "_audit_path", "_charge_path", "EMOTION_STATE_FILENAME", "FORGETTING_STATE_FILENAME",
}
# another install's file, the source of an import: not the app's own, so it keeps RAISE (3.12). The emotion state's owner reads
# it with the walk and puts it together itself (3.8): a heal could not bring a feeling to now.
_EXEMPT = {"brain/migrator/companion_emergence.py", "brain/emotion/engine_files.py"}


def _mentions(node: ast.AST, assigned: dict[str, list[ast.AST]], seen: set[str]) -> bool:
    for child in ast.walk(node):
        if isinstance(child, ast.Constant) and isinstance(child.value, str) and child.value.rsplit("/", 1)[-1] in _DECLARED:
            return True
        name = child.id if isinstance(child, ast.Name) else child.attr if isinstance(child, ast.Attribute) else None
        if name in _PATH_NAMES:
            return True
        if isinstance(child, ast.Name) and child.id in assigned and child.id not in seen:
            seen.add(child.id)
            if any(_mentions(value, assigned, seen) for value in assigned[child.id]):
                return True
    return False


def _assignments(nodes) -> dict[str, list[ast.AST]]:
    out: dict[str, list[ast.AST]] = {}
    for node in nodes:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    out.setdefault(target.id, []).append(node.value)
    return out


def test_every_read_of_a_declared_file_names_its_entries():
    offending = []
    for rel, tree in brain_trees().items():
        if rel in _EXEMPT or "read_json" not in brain_sources()[rel]:  # no loader is named: nothing to walk
            continue
        shared = _assignments(tree.body)  # the module's own constants
        scopes = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef | ast.AsyncFunctionDef)]
        for scope in [tree, *scopes]:  # a name means what its own function (or the module) assigned to it
            assigned = shared if scope is tree else {**shared, **_assignments(ast.walk(scope))}
            for node in ast.walk(scope):
                if not (isinstance(node, ast.Call) and node.args):
                    continue
                callee = getattr(node.func, "id", getattr(node.func, "attr", ""))
                if callee not in ("read_json", "read_json_result", "read_json_walk"):
                    continue
                if _mentions(node.args[0], assigned, set()) and not any(k.arg == "entries" for k in node.keywords):
                    offending.append(f"{rel}:{node.lineno}")
    assert not offending, sorted(set(offending))


def test_the_fresh_state_a_reset_writes_is_healthy():
    fresh = heartbeat.HeartbeatState.fresh("manual")._payload()
    assert entry_repair.check(text(fresh), heartbeat._STATE_ENTRIES, lambda: None) == fresh
    assert datetime.fromisoformat(fresh["last_tick_at"].replace("Z", "+00:00")) <= datetime.now(UTC)
