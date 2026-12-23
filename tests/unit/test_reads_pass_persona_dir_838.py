"""Every production read of a file inside a persona folder passes that folder (#838 spec 3.12, step 9).

Without the folder a repair keeps no damaged copy and writes no alarm-log row. Checked here: each call of a shared reader, and
each call of a function that reads a file it is only given the path of, has ``persona_dir=`` (not the constant None). The
allowances are the files of no persona, and the reads held for a later step.
"""

from __future__ import annotations

import ast

from tests.source_tree import brain_trees
from tests.unit.test_saves_pass_persona_dir_838 import _absent, _calls, _name

#: The shared readers that can repair a file or report it.
READERS = {
    "iter_jsonl",
    "iter_jsonl_raw",
    "iter_jsonl_reversed",
    "read_json",
    "read_json_result",
    "read_jsonl",
    "read_jsonl_tail",
    "read_text_result",
}
#: Functions that read a path they are given, so their caller must name the folder.
PATH_READERS = {
    "_chunked_since_entries",
    "_entry_timestamps",
    "_has_bad_line",
    "_is_queued",
    "_latest_user_ts_in_file",
    "_load_archive",
    "_load_internal",
    "_load_internal_with_anomaly",
    "_log_newer_than_state",
    "_read_command_run",
    "_read_jsonl_lines",
    "_read_vocabulary",
    "_read_vocabulary_with_entries",
    "_recent_stamps",
    "_reconstruct_arcs_from_log",
    "_replay_from_log",
    "is_healed",
    "load_with_anomaly",
    "read_behavioral_log",
    "read_growth_log",
    "read_raw_keys",
    "repair_and_clean",
}
#: ``<receiver>.<name>`` forms whose bare name is too common to match alone.
QUALIFIED = {
    *(f"{cls}.load" for cls in ("HeartbeatConfig", "HeartbeatState", "InterestSet", "PersonaConfig", "ReflexArcSet")),
    *(f"{cls}.load" for cls in ("ReflexLog", "ResearchLog", "UserPreferences")),
    *(f"vocabulary_file.{name}" for name in ("load", "read", "reload", "repair")),
    "recall_diagnostics.prune",
}
#: The same, matched by the bare name inside the module that defines them.
LOCAL = {
    "brain/emotion/vocabulary_file.py": {"load", "read", "reload", "repair"},
    "brain/files/pending.py": {"_read"},
    "brain/ingest/extraction_backfill.py": {"_read_rows"},
}

_HOME = "a file of the data home or the install, of no persona"
_BUNDLED = "a default bundled with the app"
_SOURCE = "another install's file, the source of an import"

#: (file, enclosing function, callee) of the reads that pass no folder, each with why.
ALLOWED = {
    ("brain/bridge/call_counter.py", "count_model_start", "read_json"): _HOME,
    ("brain/bridge/call_counter.py", "read_counts", "read_json"): _HOME,
    ("brain/files/protected_memory.py", "load", "read_json_result"): _HOME,
    ("brain/files/protected_memory.py", "_read_for_update", "read_json_result"): _HOME,
    ("brain/memory/relevance_judge.py", "_snapshot_complete", "read_json"): _HOME,
    ("brain/model_migration.py", "_marker_considered", "read_json_result"): _HOME,
    ("brain/tunables.py", "_read_marker", "read_json"): _HOME,
    ("brain/tunables_migration.py", "_fold", "read_json_result"): _HOME,
    ("brain/update/install.py", "apply_update", "read_json"): _HOME,
    ("brain/update/overlay.py", "loaded_overlay", "read_json"): _HOME,
    ("brain/update/overlay.py", "read_state", "read_json"): _HOME,
    ("brain/creative/dna.py", "_default_factory", "read_json"): _BUNDLED,
    ("brain/engines/_interests.py", "_default_factory", "read_json"): _BUNDLED,
    ("brain/engines/_interests.py", "load", "read_json"): _BUNDLED,
    ("brain/engines/reflex.py", "_default_factory", "read_json"): _BUNDLED,
    ("brain/migrator/companion_emergence.py", "_read_source_lived_age", "read_json"): _SOURCE,
    ("brain/migrator/companion_emergence.py", "preflight_companion_emergence", "read_json"): _SOURCE,
    ("brain/migrator/emergence_kit.py", "_read_emergence_kit_memories", "read_json"): _SOURCE,
    ("brain/migrator/emergence_kit.py", "_read_emergence_kit_soul", "read_json"): _SOURCE,
    ("brain/migrator/og_interests.py", "extract_interests_from_og", "read_json"): _SOURCE,
    ("brain/migrator/og_interests.py", "extract_soul_names_best_effort", "read_json"): _SOURCE,
    ("brain/migrator/og_journal_dna.py", "migrate_creative_dna", "read_json"): _SOURCE,
    ("brain/migrator/og_reflex.py", "migrate_reflex_arcs", "read_json"): _BUNDLED,
    ("brain/migrator/og_reflex_log.py", "migrate_reflex_log", "read_json"): _SOURCE,
    ("brain/migrator/og_soul.py", "extract_crystallizations_from_og", "read_json"): _SOURCE,
    ("brain/migrator/og_soul_candidates.py", "migrate_soul_candidates", "iter_jsonl"): _SOURCE,
    ("brain/narrative_memory/state.py", "load_or_recover", "read_json"): "the arcs snapshot: held with step 10",
    ("brain/health/log_rotation.py", "trim_jsonl_by_age", "iter_jsonl_raw"): "felt-time's trim: held until step 31",
    ("brain/initiate/emit.py", "remove_candidate", "iter_jsonl_raw"): "writes its own row, with what follows from the fault",
}


def _reads_a_persona_path(path: str, call: ast.Call) -> bool:
    name = _name(call.func)
    if name in READERS or name in PATH_READERS:
        return True
    if isinstance(call.func, ast.Name):
        return name in LOCAL.get(path, ())
    return isinstance(call.func, ast.Attribute) and f"{_name(call.func.value)}.{name}" in QUALIFIED


def test_every_persona_file_read_passes_its_persona_folder():
    found = [
        (path, function, _name(call.func), call.lineno)
        for path, tree in brain_trees().items()
        if path != "brain/health/json_io.py"  # the readers themselves
        for function, call in _calls(tree)
        if _reads_a_persona_path(path, call) and _absent({k.arg: k.value for k in call.keywords}.get("persona_dir"))
    ]
    assert [hit for hit in found if hit[:3] not in ALLOWED] == []
    assert {hit[:3] for hit in found} == set(ALLOWED), "an allowance with nothing left to allow is removed"
