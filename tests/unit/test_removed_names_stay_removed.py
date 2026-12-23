"""The one test that keeps removed code removed (#540, J1).

Removing something later = add a line to ``REMOVED`` below. Do not write a new "this name is gone" test.

Each entry names what was removed, why, and the commit or issue that removed it, and says where to look:

* ``kind="text"``: the text must not contain the name anywhere (code, comments and docstrings alike). A plain string
  is a substring, so ``cost_period`` also catches ``cost_period_v2``; set ``whole_word=True`` for a short name that
  other words contain. A ``re.Pattern`` is searched as given.
* ``kind="code"``: the name must not be used as a code identifier (a name, an attribute, a def or class, an import, a
  parameter or keyword argument) or equal a string literal. Prose that explains the history (a comment, a docstring)
  is not looked at. Use this when the module's own comments legitimately say what used to be there.
* ``kind="file"``: the file must not exist (a removed module). ``names`` are repository-relative paths.

``scope`` is the repository-relative files or directories scanned (default: all of ``brain/``). ``allow`` lists files
inside the scope where the name may appear (a migration that deletes old keys by name, for instance). A name that
other modules could reasonably reuse (``_rewrite``, ``_README``) gets a one-file scope. ``ignore_case`` applies to
``text`` entries only. A scope that no longer exists fails the test (a typo would otherwise scan nothing): delete the
entry then.
"""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass
from pathlib import Path

import pytest

from tests.source_tree import REPO, tree_asts, tree_sources

_SUFFIXES = (".py", ".toml", ".json", ".ts", ".tsx", ".rs")
_ROOTS = ("brain", "app/src")
_KINDS = ("text", "code", "file")


@dataclass(frozen=True)
class Removed:
    names: tuple[str | re.Pattern[str], ...]
    why: str
    ref: str
    kind: str = "text"
    scope: tuple[str, ...] = ("brain",)
    allow: tuple[str, ...] = ()
    ignore_case: bool = False
    whole_word: bool = False


_THINKING_REF = "9dd1320c bump to v0.0.26 (inner monologue, tool-call architecture); 7964e111 finish Phase A cleanup + add regression gate"
_JUDGE_REF = "ba2ca98a refactor(judge_selftune): collapse to one evolving model per persona (F2c inc7)"
_ATOMIC_REF = "e64cabec Move the identity key, judge pointer, legacy copy, blob, plist and unit-refresh writers onto the shared writer (#465)"
_FLOOR_REF = "0c4e7b23 fold pre-flip revision F2a fixes into #274"
_ST_REF = "108bb6c5 fix(recall): per-message rerank width, always-merged keyword search, known-names list (#321)"
_TIER_REF = "44af2447 Choose each job's model with one line in the user tunables file"
_IDLE_REF = "1f69f189 feat(ram-spike-fix): one shared chat-idle lull + is_chat_idle gate for every background caller (INC-6)"
_DEVCONST_REF = "7af1da3f #531 shared-settings guard, the constants move into brain/dev_constants.py (#553)"
_GUARD_REF = "7af1da3f #531 shared-settings guard (#553)"
_FILE_OPS_REF = "#643 shared file accessors (draft PR #644): the four private retry loops became brain/utils/file_ops.py"
_JSON_REF = "b826f01b refactor(brain): one shared JSON reader/writer for every JSON file read and write (#439)"

# Every public writer and helper of brain/utils/atomic_write.py except save_with_backup_text (attempt_heal imports that).
_MOVED_WRITERS = (
    "_REPLACE_RETRIES",
    "_REPLACE_RETRY_SLEEP_S",
    "_retry_perm",
    "_replace_with_retry",
    "_copy_for_backup",
    "_INFLIGHT",
    "_INFLIGHT_LOCK",
    "_owner_alive",
    "_remove_stale_temps",
    "_temp_scope",
    "_save_payload",
    "fsync_dir",
    "_write_temp_file",
    "save_bytes_atomic",
    "save_blob_once",
)
# A route through attempt_heal to ANY writer of the shared module, save_with_backup_text included, is a shim.
_MOVED_ALTERNATION = "|".join(re.escape(n) for n in (*_MOVED_WRITERS, "save_with_backup_text"))

REMOVED: tuple[Removed, ...] = (
    # --- extended thinking (v0.0.26) ---------------------------------------------------------------------------------
    Removed(
        names=(
            "thinking_budget_tokens",
            "--thinking",
            "--budget-tokens",
            "_write_thinking_log",
            "thinking_log.jsonl",
            "thinking_blocks",
            "setPersonaThinking",
            "/persona/config/thinking",
        ),
        why="extended-thinking plumbing, removed because the CLI never surfaces thinking blocks (spec 2026-05-30-inner-monologue-tool-call-design.md section 6)",
        ref=_THINKING_REF,
        scope=("brain", "app/src"),
    ),
    Removed(
        names=("thinking_log",),
        why="the health walker no longer reads the thinking log",
        ref=_THINKING_REF,
        scope=("brain/health/walker.py",),
    ),
    # --- voice reflection, pass 2, reply scaffold -----------------------------------------------------------------------
    Removed(
        names=("_read_recent_message_tones",),
        why="the message-tone placeholder was retired when voice reflection got real evidence text",
        ref="a20d82ba fix(voice): feed voice reflection real evidence text; retire the tone placeholder",
    ),
    Removed(
        names=("_ensure_worker", "_worker_loop", "_worker_thread", "_worker_inhibited"),
        why="the pass-2 worker thread is gone; pass 2 runs as a job of the central cadence function",
        ref="e1cd5047 Run gated background jobs from one central cadence function",
        scope=("brain/chat/pass2_queue.py",),
    ),
    Removed(
        names=("reply_scaffold", "strip_scaffold_tail"),
        why="the filter that stripped leaked scaffold tokens off the end of a reply was reverted",
        ref="99997bd7 revert the tail-stripping filter for leaked scaffold tokens (#227)",
    ),
    Removed(
        names=("brain/chat/reply_scaffold.py",),
        why="the scaffold filter module was reverted",
        ref="99997bd7 (#227)",
        kind="file",
    ),
    Removed(
        names=("_claude_context_jsonl_lines",),
        why="chat history renders as narrative lines; the JSONL context renderer is gone",
        ref="5e26300d render chat history as narrative lines instead of JSONL (#227)",
    ),
    # --- cost series, floor calibration, judge ---------------------------------------------------------------------------
    Removed(
        names=("cost_period",),
        why="S146 removed the per-period cost series and its tick hook",
        ref=_ST_REF,
    ),
    Removed(
        names=("brain/memory/cost_period.py",),
        why="S146 removed the per-period cost series module",
        ref=_ST_REF,
        kind="file",
    ),
    Removed(
        names=("start_new_period",),
        why="S146 removed the per-period reset at the compaction tick",
        ref=_ST_REF,
    ),
    Removed(
        names=("BACKOFF",),
        why="S85 (revised): the cosine bootstrap's retry rule has no time constants",
        ref="named in test_cosine_bootstrap_job.py (no commit found)",
        scope=("brain/memory/floor_calibration.py",),
        ignore_case=True,
    ),
    Removed(
        names=(
            "ema_update",
            "stability_gate_accepts",
            "_bootstrap_ci",
            "FLOOR_EMA_WINDOW_DAYS",
            "FLOOR_STABILITY_CI",
            "FLOOR_STABILITY_BOOTSTRAP_ITERATIONS",
            "_worst_case_daily_labeled_pairs",
        ),
        why="the floor's EMA layer and bootstrap-CI stability gate were removed entirely (Change 1); the floor is the raw fit",
        ref=_FLOOR_REF,
        kind="code",
        scope=("brain/memory/floor_calibration.py",),
    ),
    Removed(
        names=(
            "full_champion_dir",
            "resolve_serving_tuned_judge",
            "LoraAdapterJudge",
            "load_lora_scorer",
            "save_adapter_dir",
            "sibling_root",
        ),
        why="the adapter-era judge store: one evolving checkpoint per persona replaced per-tier adapters (F2c inc7)",
        ref=_JUDGE_REF,
    ),
    Removed(
        names=("load_adapter",),
        why="a judge adapter is never reloaded: weights are merged and stored as a plain checkpoint (F2c inc7, M4)",
        ref=_JUDGE_REF,
        kind="code",
    ),
    Removed(
        names=("adapter_dir",),
        why="build_judge_provider and label_calibration_sample no longer take an adapter directory (F2c inc7)",
        ref=_JUDGE_REF,
        kind="code",
        scope=("brain/memory",),
    ),
    Removed(
        names=(re.compile(r"PeftModel\s*\.\s*from_pretrained\s*\("),),
        why="a judge adapter is never reloaded from disk (F2c inc7, M4)",
        ref=_JUDGE_REF,
    ),
    Removed(
        names=(re.compile(r"noqa:\s*[\w, ]*\bARG001\b"),),
        why="_keep_after_accept lost its unused parameter, so the unused-argument suppression went too (F2c inc9)",
        ref="499b637c fix(judge_selftune): bind the knob to its checkpoint and close inc7/inc8 review findings (F2c inc9)",
        scope=("brain/memory/judge_selftune.py",),
    ),
    Removed(
        names=("lora_available", "_downgrade_for_missing_lora_extra", "_F2C_TRAINING_EXTRA_HINT"),
        why="peft and datasets are base dependencies now, so the optional-extra plumbing (inc5a) is gone",
        ref="f7c5f359 feat(judge_selftune): wire the LoRA/full-FT weight-retrain tick lifecycle (F2c inc5b-2)",
    ),
    Removed(
        names=("_Deadline", "interrupt", "deadline"),
        why="the name-budget search no longer interrupts a statement or tracks a deadline (CS8b)",
        ref=_ST_REF,
        scope=("brain/memory/store.py",),
        ignore_case=True,
    ),
    Removed(
        names=("threading",),
        why="the memory store holds no thread machinery after the name-budget rework (CS8b)",
        ref=_ST_REF,
        kind="code",
        scope=("brain/memory/store.py",),
    ),
    # --- RAM figure, rerank width, precision self-check ---------------------------------------------------------------------
    Removed(
        names=(
            "ram_bytes_per_token",
            "peak_padded_tokens",
            "ram_figure_kept",
            "_RamState",
            "_ram_state",
            "_ram_kept",
            "_note_ram_figure",
            "_full_pair_tokens",
            "_ram_figure_would_refuse",
            "_ram_figure_refusal",
            "_pair_ran_unrecorded",
            "THROUGH_ORIGIN_SERIES",
            "RAM_SERIES",
            "_ram_cost",
            "_current_rss_bytes",
            "_rss_delta",
            "rss_delta_bytes",
            "peak_x",
        ),
        why="S220 H10: the per-token RAM figure and everything built around it were replaced by the RAM fit",
        ref=_ST_REF,
        whole_word=True,
    ),
    Removed(
        names=(
            "get_rerank_width",
            "_latency_cache",
            "_memory_cache",
            "_warm_per_doc_latency",
            "_warm_per_doc_memory",
            "_measure_warm_per_doc_latency",
            "_measure_warm_per_doc_memory",
            "_LATENCY_RECOMPUTE_INTERVAL_SECONDS",
            "_MEMORY_RECOMPUTE_INTERVAL_SECONDS",
            "_MEASURE_RERANKS",
            "CALIBRATION_SAMPLE_SIZE",
        ),
        why="the hourly rerank-width measurement was replaced by a per-message width",
        ref=_ST_REF,
        kind="code",
        scope=("brain/memory/reranker.py",),
    ),
    Removed(
        names=(
            "_precision_decision_cache",
            "_choose_reranker_model_id",
            "_run_precision_selfcheck",
            "reset_precision_decision_for_floor_change",
            "agreement bar",
        ),
        why="the first-use precision self-check was removed; fp16 is the one quantisation lever (AC4)",
        ref=_FLOOR_REF,
        scope=("brain/memory/reranker.py", "brain/bridge/supervisor.py"),
    ),
    Removed(
        names=("int8",),
        why="int8 quantisation was dropped: a 278M model has less redundancy to absorb its accuracy loss (AC3, owner catch)",
        ref=_FLOOR_REF,
        scope=("brain/memory/reranker.py", "brain/bridge/model_tier.py"),
        ignore_case=True,
    ),
    Removed(
        names=("inactive_file",),
        why="inactive_file is not the reclaimable page-cache term here (G12); the formula uses the file counters",
        ref=_ST_REF,
    ),
    # --- model tiers, name rules ---------------------------------------------------------------------------------------------
    # The other removed model-tier names are swept, code and comments, everywhere, by
    # tests/unit/brain/bridge/test_model_tier.py::test_removed_names_exist_nowhere_in_code_or_comments.
    Removed(
        names=("is_valid_model", "KNOWN_MODELS"),
        why="persona_config holds no model name; each job's model comes from the tunables file",
        ref=_TIER_REF,
        kind="code",
        scope=("brain/persona_config.py",),
    ),
    Removed(
        names=("is_sentence_start",),
        why="S151 superseded S104/S121: no position rule is left in the shared name definition",
        ref="named in test_name_rules.py (no commit found)",
        kind="code",
        scope=("brain/memory/name_rules.py",),
    ),
    # --- ingest buffer, idle gate, images ---------------------------------------------------------------------------------
    Removed(
        names=("_fsync_dir",),
        why="the buffer's private directory fsync moved to the shared atomic writer (#465)",
        ref=_ATOMIC_REF,
        scope=("brain/ingest/buffer.py",),
    ),
    Removed(
        names=(
            "throttle.background_min_idle_seconds",
            "chat.pass2_min_idle_seconds",
            "self_model.articulate_min_idle_seconds",
        ),
        why="the per-caller idle tunables were retired for one shared lull key, chat.idle_lull_seconds (ram-spike-fix INC-6)",
        ref=_IDLE_REF,
        kind="code",
        allow=("brain/tunables_migration.py",),
    ),
    Removed(
        names=("_ACTIVE_CHAT_IDLE_MINUTES",),
        why="the idle-minutes constant was retired with the shared chat-idle lull (INC-6)",
        ref=_IDLE_REF,
        kind="code",
    ),
    Removed(
        names=("silence_minutes",),
        why="run_folded's silence_minutes kwarg was retired with the shared lull; the server forwards none (INC-6)",
        ref=_IDLE_REF,
        kind="code",
        scope=("brain/bridge/server.py",),
    ),
    Removed(
        names=("busy_timeout = 5000",),
        why="the memories.db open sequence and the other stores' busy timeout come from brain/utils/sqlite_open.py and dev_constants, not a written-out 5000; a store is added here in the commit that migrates it (#465 C9)",
        ref="25004f83 refactor: open WorksStore through the shared SQLite helper (#465 C9)",
        scope=(
            "brain/memory/hebbian.py",
            "brain/soul/store.py",
            "brain/kindled_link/store.py",
            "brain/memory/store.py",
            "brain/works/store.py",
            "brain/memory/embedding_matrix.py",
            "brain/initiate/resonance.py",
        ),
    ),
    Removed(
        names=("_chat_with_images", "_message_has_image", "_build_stream_json_user_message"),
        why="the image/text builder fork was dissolved; shared files route through read_file (P0 image-tool route)",
        ref="634cf0b3 feat(files): P0 image-tool route",
    ),
    Removed(
        names=("ImageBlock", "if image_shas", "image_shas=", "build_system_message("),
        why="the engine no longer forks on per-turn images; every turn takes the static plus volatile prompt split (P0, C6)",
        ref="634cf0b3 feat(files): P0 image-tool route",
        scope=("brain/chat/engine.py",),
    ),
    # --- name-extraction wording, toml, tunables ----------------------------------------------------------------------------
    Removed(
        names=("placeholder",),
        why="every placeholder in the name-extraction wording was replaced by the approved text (S107)",
        ref="named in test_name_extraction_placeholders.py (no commit found)",
        scope=(
            "brain/tools/schemas.py",
            "brain/tools/impls/add_known_name.py",
            "brain/tools/impls/remove_known_name.py",
            "brain/chat/tool_recruit.py",
        ),
        ignore_case=True,
    ),
    Removed(
        names=(re.compile(r"(?is)\[engines\.consolidation\](?:(?!\n\[).)*?placeholder"),),
        why="the consolidation prompts carry the approved text, no placeholder (S107)",
        ref="named in test_name_extraction_placeholders.py (no commit found)",
        scope=("brain/prompt_strings.toml",),
    ),
    Removed(
        names=("PLACEHOLDER",),
        why="the last wording placeholder in the app's job labels was replaced (wording file section 8)",
        ref="9907316a Set owner wording/layout/colour for the NellFace background-jobs line",
        scope=("app/src/App.tsx",),
    ),
    Removed(
        names=(re.compile(r"""(?i)["'](tomli|tomli[-_]w|tomlkit|toml)(?![\w.\-/])"""),),
        why="reading and writing toml goes through brain/toml_io.py on the standard library; no toml dependency is added",
        ref="named in test_toml_io.py (no commit found)",
        scope=("pyproject.toml",),
    ),
    Removed(
        names=("set_overrides", "get_override", "overrides_mtime", "write_defaults_section", "_README", "_overrides_is_object",
               "_load_overrides_locked", "_record_heal", "_same_content", "quarantine_damaged"),
        why="tunables moved from a JSON overrides file to the toml file; the JSON file's helpers and its heal notices are gone",
        ref=_TIER_REF,
        scope=("brain/tunables.py",),
    ),
    Removed(
        names=("migrate_idle_keys", "_read_state", "_rewrite", "_BACKUP_SUFFIX"),
        why="the idle-key migration was rewritten as one pre-check plus a locked rewrite; its old helpers are gone",
        ref=_TIER_REF,
        scope=("brain/tunables_migration.py",),
    ),
    # --- json io, atomic writer ---------------------------------------------------------------------------------------------
    Removed(
        names=("attempt_heal", "_heal_from_baks", "_load_and_validate", "__all__"),
        why="the load-and-heal functions were replaced by the shared JSON reader (#439); save_with_backup stays, with no __all__ shim",
        ref=_JSON_REF,
        kind="code",
        scope=("brain/health/attempt_heal.py",),
    ),
    Removed(
        names=("attempt_heal_text", "_heal_text_from_baks"),
        why="the plain-text heal was replaced by json_io's shared text read, one heal for JSON and text (#838 step 8, spec 3.10)",
        ref="#838 step 8: the heal takes the kind of file; the text read; attempt_heal_text deleted",
        kind="code",
    ),
    Removed(
        names=("_rename_aside",),
        why="known_names's own mover was replaced by the one database mover in sqlite_open.py, which moves the whole set into damaged_files/ (#838 step 19, spec 8.1); no second mover",
        ref="#838 step 19: the generic database operations and the mover in sqlite_open.py",
        kind="code",
    ),
    Removed(
        names=("_WALK_SOURCES",),
        why="the walk's copy names come from json_io._backups, the one function that builds the .bakN names (#838 step 8, spec 3.11)",
        ref="#838 step 8: the .bakN function",
        kind="code",
        scope=("brain/health/json_io.py",),
    ),
    Removed(
        names=("_DEFAULTS",),
        why="the walker reads each JSON file through that file's own loader; its table of default contents is gone (#838 step 8, spec 3.11, L2-7)",
        ref="#838 step 8: the walker through its loaders",
        kind="code",
        scope=("brain/health/walker.py",),
    ),
    Removed(
        names=("read_jsonl_skipping_corrupt", "iter_jsonl_streaming", "read_last_n_jsonl_lines"),
        why="the jsonl readers were replaced by iter_jsonl_skipping_corrupt and the shared reader (#439)",
        ref=_JSON_REF,
        kind="code",
        scope=("brain/health/jsonl_reader.py",),
    ),
    Removed(
        names=("mkstemp",),
        why="every atomic write names its own temp through the shared writer; no mkstemp (#465, G12)",
        ref=_ATOMIC_REF,
    ),
    Removed(
        names=("O_DIRECTORY",),
        why="the directory-fsync flag is named only in the shared writer (#465, G3b); the write guard opens folders by descriptor to pin a commit's target (#699), never to fsync",
        ref=_ATOMIC_REF,
        kind="code",
        allow=("brain/utils/atomic_write.py", "brain/files/write_guard.py"),
    ),
    Removed(
        names=("os.replace", "uuid", ".new"),
        why="the blob modules write through save_blob_once: no replace, no uuid and no new temp name of their own (#465, G4a)",
        ref=_ATOMIC_REF,
        scope=("brain/images.py", "brain/file_store.py"),
    ),
    Removed(
        names=_MOVED_WRITERS,
        why="the writers live in brain/utils/atomic_write.py; attempt_heal holds none of them (#465, G20a)",
        ref=_ATOMIC_REF,
        kind="code",
        scope=("brain/health/attempt_heal.py",),
    ),
    Removed(
        names=(re.compile(r"import\s+\*"),),
        why="attempt_heal re-exports nothing by star import: no shim for the moved writers (#465, G20a)",
        ref=_ATOMIC_REF,
        scope=("brain/health/attempt_heal.py",),
    ),
    Removed(
        names=(
            re.compile(rf"attempt_heal\s*\.\s*({_MOVED_ALTERNATION})\b"),
            re.compile(rf"from\s+brain\.health\.attempt_heal\s+import\s+[^(\n]*\b({_MOVED_ALTERNATION})\b"),
            re.compile(rf"from\s+brain\.health\.attempt_heal\s+import\s*\([^)]*\b({_MOVED_ALTERNATION})\b"),
            re.compile(rf"from\s+brain\.health\.attempt_heal\s+import\s+[^(\n]*\\\s*\n[^\n]*\b({_MOVED_ALTERNATION})\b"),
            re.compile(r"from\s+brain\.health\.attempt_heal\s+import\s+\*"),
            # An alias would hide the dotted route above: attempt_heal is imported under its own name or not at all.
            re.compile(r"import\s+brain\.health\.attempt_heal\s+as\b"),
            re.compile(r"from\s+brain\.health\s+import\s+[^\n]*\battempt_heal\s+as\b"),
        ),
        why="no module reaches a moved writer through attempt_heal: no import of one, no dotted name, no star import, no alias of the module (#465, G20b)",
        ref=_ATOMIC_REF,
    ),
    # --- shared constants moved to brain/dev_constants.py (#531) ----------------------------------------------------------
    # Only names that CHANGED are listed. A constant that kept its name (FADE_THRESHOLD, MAX_ARC_MEMBERS, ...) is the same
    # identifier in its new home, so a name scan cannot tell the old definition from the new read.
    Removed(
        names=("brain/kindled_link/limits.py",),
        why="the peer-link caps and disclosure-budget constants live in brain/dev_constants.py under a KINDLED_LINK_ prefix; the constants-only module is gone, no shim",
        ref=_DEVCONST_REF,
        kind="file",
    ),
    Removed(
        names=(
            "MIN_OUTBOUND_GAP_SECONDS", "SESSION_MSG_CAP", "SESSION_COOLDOWN_HOURS", "DAILY_OUTBOUND_CAP", "DAILY_PROVIDER_CAP",
            "BUDGET_MAX", "BUDGET_REFILL_PER_DAY", "BUDGET_TIGHTEN_THRESHOLD", "MIN_SEND_DEBIT", "BUDGET_DEPLETED_THRESHOLD",
            "PEER_EMOTION_WINDOW_CAP", "PEER_EMOTION_WINDOW_HOURS", "INBOUND_FLOOD_CAP",
            "_MIN_OUTBOUND_GAP_SECONDS", "_SESSION_MSG_CAP", "_SESSION_COOLDOWN_HOURS", "_DAILY_OUTBOUND_CAP", "_DAILY_PROVIDER_CAP",
        ),
        why="the peer-link constants are read as dev_constants.KINDLED_LINK_*; no local alias of a constant (#531)",
        ref=_DEVCONST_REF,
        kind="code",
        scope=("brain/kindled_link",),
    ),
    Removed(
        names=("SCHEMA_VERSION", "MATURITY_FORMING_MIN", "MATURITY_KNOWN_MIN", "MATURITY_FALSIFIED_MAX", "ADDRESS_COOLDOWN_HOURS", "DAILY_BUDGET_DEFAULT"),
        why="the attunement constants live in brain/dev_constants.py under an ATTUNEMENT_ prefix (#531)",
        ref=_DEVCONST_REF,
        kind="code",
        scope=("brain/attunement",),
    ),
    Removed(
        names=("TUNE_GRADE_KNOB_REFIT", "TUNE_GRADE_LORA", "TUNE_GRADE_FULL_FT", "_TUNE_GRADE_ORDER"),
        why="the judge self-tune grades and their order live in brain/dev_constants.py as JUDGE_TUNE_GRADE_* (#531)",
        ref=_DEVCONST_REF,
        kind="code",
        scope=("brain/memory", "brain/bridge"),
    ),
    Removed(
        names=("tests/unit/brain/bridge/test_model_guard.py",),
        why="the model guard is the model case of the shared-settings guard (tests/shared_settings.py and tests/unit/test_shared_settings_guard.py); one guard, not two",
        ref=_GUARD_REF,
        kind="file",
    ),
    Removed(
        names=("JUDGE_TUNE_GATE_HANDFUL_DECISIONS",),
        why="a second name for dev_constants.JUDGE_SELFTUNE_GATE_HANDFUL_DECISIONS in judge_selftune.py; readers use the dev constant",
        ref=_GUARD_REF,
        scope=("brain",),
    ),
    Removed(
        names=("offline_load_scope", "_hf_telemetry_lock", "_hf_telemetry_depth", "_hf_telemetry_before"),
        why="huggingface_hub's telemetry opt-out is one process-wide default set in brain/__init__.py, not a scoped flip of the library's flag around each offline load (#554)",
        ref="#554 (PR #561): the first commits of that PR added a scoped flip of the flag around each offline load, replaced by the process-wide default before merge",
        kind="code",
    ),
    # --- the archive-with-dedup write moved to the conversation buffer (#556) -------------------------------------------
    Removed(
        names=("_archive_once", "_archive_batch_key", "_turn_identity"),
        why="the dedup archive write and the turn identity moved to brain/ingest/buffer.py (archive_once, turn_identity) so the rollover archives through the same path as compaction and compaction keeps no private copy of it",
        ref="#556 rollover keeps every recent turn (the pull request that moved them)",
        kind="code",
        scope=("brain/chat",),
    ),
    Removed(
        names=("_summary_gen",),
        why="the summary generation reader is public as summary_gen in brain/chat/compaction.py because the rollover reads it too; no private name and no alias",
        ref="#556 review follow-up (the pull request that made it public)",
        kind="code",
        scope=("brain/chat",),
    ),
    # --- the four private retry loops became brain/utils/file_ops.py (#643) ----------------------------------------------
    Removed(
        names=(
            "_retry_perm",
            "_replace_with_retry",
            "_unlink_with_retry",
            "replace_retrying",
            "_REPLACE_RETRIES",
            "_REPLACE_RETRY_SLEEP_S",
            "_UNLINK_RETRIES",
            "_UNLINK_RETRY_SLEEP_S",
        ),
        why="the one retry for a transient PermissionError is brain/utils/file_ops.retry_transient (replace_file, delete_file, read_bytes_stat go through it); no module keeps a private loop or its constants",
        ref=_FILE_OPS_REF,
        kind="code",
    ),
    Removed(
        names=("_read_bytes", "_signature", "_IS_WINDOWS", "_READ_ATTEMPTS"),
        why="json_io reads its bytes with file_ops.read_bytes_stat and takes the key it compares from file_ops.stat_path; toml_io calls file_ops.read_bytes_stat; no private reader, key or platform flag of their own",
        ref=_FILE_OPS_REF,
        kind="code",
        scope=("brain/health/json_io.py", "brain/utils/toml_io.py"),
    ),
    Removed(
        names=("stat_key",),
        why="json_io compares the key of file_ops.stat_path(...), the one accessor for a metadata check; it does not build the key from a raw stat itself",
        ref=_FILE_OPS_REF,
        kind="code",
        scope=("brain/health/json_io.py",),
    ),
    Removed(
        names=("_RETRY_ATTEMPTS", "_RETRY_DELAY_S"),
        why="the overlay rename uses file_ops.replace_file and its shared schedule, not a schedule of its own",
        ref=_FILE_OPS_REF,
        kind="code",
        scope=("brain/update/overlay.py",),
    ),
    Removed(
        names=("exists_recent_grief_touch",),
        why="the grief touch's recent-touch check and its insert are one store call, MemoryStore.create_grief_touch_unless_recent (the race, #342); a lookup kept alone would let a caller check and write in two steps again",
        ref="#627 emotion rework Engine 3 (issue #578; the grief-touch race #342)",
        kind="code",
    ),
    Removed(
        names=("read_bytes",),
        why="file_ops.read_bytes had no production caller once read_jsonl_from streamed through open_read; the whole-file accessor is file_ops.read_bytes_stat (pathlib's Path.read_bytes is a different, attribute-call use elsewhere)",
        ref=_FILE_OPS_REF,
        kind="code",
        scope=("brain/utils/file_ops.py",),
    ),
    Removed(
        names=("oldest_entry_at",),
        why="the emotion state's oldest-entry time (and the engine's `oldest_entry_at()` stub) had no reader; dropped before any live persona's state file was written with it, so no migration is needed",
        ref="the maintainer's decision on PR #626 (Engine 2), 2026-11-05",
    ),
    # --- every full open is an access (#582) ----------------------------------------------------------------------------
    Removed(
        names=("deliberate",),
        why="open_memory has no deliberate parameter: every full open sets last_accessed_at and reports to the emotion engine, so no caller says whether the open was deliberate",
        ref="#582 (draft PR #631): the access fixes",
        kind="code",
        scope=(
            "brain/memory/recall_open.py",
            "brain/tools/impls/read_full_memory.py",
            "brain/chat/prompt.py",
        ),
    ),
    # --- the readers move onto the engine (#583, Readers 1) ---------------------------------------------------------------
    Removed(
        names=("_compute_unnamed_pressure",),
        why="renamed compute_unnamed_pressure: the supervisor's live self-model tick imports it, so it is public",
        ref="#583 (draft PR #632): Readers 1",
        kind="code",
    ),
    Removed(
        names=("_emotion_engine",),
        why="renamed MemoryStore.emotion_engine: the readers that hold a store use it, so it is public",
        ref="#583 (draft PR #632): Readers 1",
        kind="code",
    ),
    # --- the old reader paths go now that the engine is live (#585, Readers 2) ---------------------------------------------
    Removed(
        names=(
            "compute_gap",
            "compute_derived",
            "compute_baseline",
            "DerivedRead",
            "_channel_ema",
            "_CHANNEL_FLOOR",
            "_GAP_NOISE_FLOOR",
            "_SHORT_HALF_LIFE_HOURS",
            "_LONG_HALF_LIFE_HOURS",
        ),
        why=(
            "the self-model's own windows, half-lives, noise floors and gap computation: the gap is the engine's shifted "
            "channels (gap_from_read), so nothing derives a short and a long read from memory rows any more"
        ),
        ref="#585 (draft PR #634): Readers 2",
        kind="code",
    ),
    Removed(
        names=("_RECENT_EMOTION_WINDOW",),
        why="the maker's 200-row window over emotion-bearing memories: it reads the engine's short averages",
        ref="#585 (draft PR #634): Readers 2",
        kind="code",
        scope=("brain/maker",),
    ),
    # --- unused emotion code removed before the writer work (#672, A2a) ------------------------------------------------------
    Removed(
        names=("brain/emotion/blend.py",),
        why="the blend detector had no production caller; felt blends are named by the vocabulary crystallizer",
        ref="#672 A2a cleanup",
        kind="file",
    ),
    Removed(
        names=("BlendDetector", "DetectedBlend"),
        why="the blend detector had no production caller",
        ref="#672 A2a cleanup",
    ),
    Removed(
        names=("ResidueEntry", "add_residue", "residue_max"),
        why="EmotionalState's residue queue was never filled or read in production; daemon_state's emotional_residue is a separate, live thing",
        ref="#672 A2a cleanup",
    ),
    Removed(
        names=("residue",),
        why="EmotionalState holds no residue queue, and from_dict ignores a legacy residue key by not naming it",
        ref="#672 A2a cleanup",
        kind="code",
        scope=("brain/emotion/state.py",),
    ),
    Removed(
        names=("_EMOTION_BASE", "_EMOTION_ACCENT", "relationship_emotion_delta"),
        why="the peer emotion table had no live producer; a peer's emotion comes from the reflection reply through apply_peer_emotion",
        ref="#672 A2a cleanup",
        scope=("brain/kindled_link",),
    ),
    Removed(
        names=("protected",),
        why="no production code ever set the flag, so these paths stopped carrying it (#672); the Memory field, its insert and update went with the old decay pass (#586); only the database column stays",
        ref="#672 A2a cleanup; #586 Engine 7",
        kind="code",
        scope=("brain/migrator/transform.py", "brain/cli.py", "brain/recovery/source_reader.py"),
    ),
    Removed(
        names=("brain/emotion/aggregate.py",),
        why="the old max-pool of recent memory rows into a mood; the emotion engine is the one source of a felt state",
        ref="#586 Engine 7",
        kind="file",
    ),
    Removed(
        names=("_warned_unregistered",),
        why="the warn-once set of the deleted aggregate; the engine keeps its own warned-name sets on the engine instance",
        ref="#586 Engine 7",
        kind="code",
    ),
    # --- the user's last turn is read in one place (Engine 6 G3) ----------------------------------------------------------
    Removed(
        names=("_latest_user_turn_in_buffers", "_latest_conversation_memory_ts", "_compute_silence_days"),
        why="three readers of the time of the user's last turn (active buffers, the newest conversation memory, a silence-days oracle); brain.ingest.buffer.last_user_turn_ts is the one",
        ref="Engine 6 G3 (#584, draft PR #633)",
    ),
    # --- the x10 fix carries no marker on any row or queued candidate; its progress is `PRAGMA user_version` (Engine 6 Q10c, C2) ---
    Removed(
        names=("NUDGE_SCALE_FIX_MARKER", "NUDGE_SCALE_FIX_MARKER_KEY"),
        why="the single int the x10 fix once wrote to `PRAGMA user_version`, and the metadata key it marked each multiplied row and queued candidate with; the owner ruled out per-row and per-entry markers (S77), and the fix's progress is now the two named numbers NUDGE_SCALE_FIX_PROGRESS_ROWS_DONE and NUDGE_SCALE_FIX_PROGRESS_QUEUE_STARTED in `PRAGMA user_version`",
        ref="Engine 6 Q10c and C2 (#584, draft PR #633)",
        kind="code",
    ),
    # --- the x10 fix's queue step is simplified: no temporary copies, no check, no roll-forward (Engine 6 X10S, owner S84) ---
    Removed(
        names=("NUDGE_SCALE_FIX_PROGRESS_QUEUE_COPIES_CHECKED", "_x10_copy_path", "_check_x10_copy", "_prepare_x10_copy", "_x10_row_is_as_expected"),
        why="the x10 fix's temporary `.x10tmp` queue copies, their re-read check, the in-transaction value compare of the database half, and the constant that said the copies were checked; the owner ruled (S84) that what the shared atomic writer and the database's own transaction already make all-or-nothing is not done again, and 2 now means the queue step started",
        ref="Engine 6 X10S (#584, draft PR #633)",
        kind="code",
    ),
    # --- an unreadable emotion state is decided from the x10 record, never skipped (Engine 6 SW4) ---------------------------
    Removed(
        names=("_skip_start_for_unreadable_state",),
        why="the start-up skip for a state that exists but cannot be read; the owner ruled (S79) that such a state is decided from the database's x10 progress note and rebuilt",
        ref="Engine 6 SW4 (#584, draft PR #633)",
        kind="code",
    ),
    Removed(
        names=("_move_unreadable_state_aside", "state_copy_paths"),
        why="the rebuild's rename of an unreadable state file and its backups to `<name>.corrupt-<stamp>` (and the helper that listed those copies); the owner ruled (S88) that an unreadable state is simply replaced by the rebuild's normal state write, whose backup rotation ages the old copies out, and nothing is moved aside or deleted",
        ref="Engine 6 RD2 (#584, draft PR #633)",
        kind="code",
    ),
    # --- "switched over" is read off the state, not off a switch file (Engine 6 SW2) ----------------------------------------
    Removed(
        names=(
            "emotion_switch.json",
            "EMOTION_SWITCH_FILENAME",
            "switch_path",
            "write_switch",
            "read_switch",
            "switch_exists",
            "switch_state",
            "_switch_seen",
            "_switch_over_time",
            "_skip_for_unknown_switch",
            "_skip_start_for_unknown_switch",
        ),
        why="the switch file `state/emotion_switch.json` and the code that wrote, stat-ed and read it; the persona's one switch-over time is the `switch_over_at` field of the emotion state (`engine_files.switch_over_state` reads 'switched' off a loaded state)",
        ref="Engine 6 SW2 (#584, draft PR #633; Planning B25, owner S73)",
        kind="code",
    ),
    # --- the heartbeat no longer decays each memory's stored emotions (Engine 6 G4) -----------------------------------------
    Removed(
        names=("brain/emotion/decay.py",),
        why="per-memory emotion decay: the engine fades a stored value when it is read (engine_utils.fade), so nothing rewrites memories.db emotions on a timer",
        ref="Engine 6 G4 (#584, draft PR #633)",
        kind="file",
    ),
    Removed(
        names=(
            "apply_decay",
            "_apply_emotion_decay",
            "_resume_decay_only",
            "DecayCursor",
            "decay_cursor",
            "_parse_decay_cursor",
            "HEARTBEAT_DECAY_BATCH_BUDGET_S",
            "_DECAY_PAGE_SIZE",
            "memories_decayed",
            "update_emotions_batch",
            "list_active_since",
        ),
        why="the heartbeat's batched per-memory emotion decay pass with its resume cursor, its batch time budget, its page size, its count (`memories_decayed`) and the two store methods only it used; the engine fades on read, so nothing decays a stored emotion on a timer",
        ref="Engine 6 G4 (#584, draft PR #633)",
        kind="code",
    ),
    # --- one thing reads emotions (the stored feelings of a memory are private to the store and the engine) -------------
    Removed(
        names=("_stored_emotions", "_stored_score", "_stored_peak"),
        why="the private stored feelings of a `Memory` (its emotions, score and highest value as the row holds them, faded by nothing and held by nothing); only the store and the emotion engine may read them, and every other reader asks the engine for `memory_feelings` (faded by age, held to 0-10)",
        ref="Engine 7 ONE4 (#635)",
        kind="code",
        allow=(
            "brain/emotion/engine.py",
            "brain/emotion/engine_files.py",
            "brain/emotion/engine_rebuild.py",
            "brain/emotion/engine_utils.py",
            "brain/memory/store.py",
        ),
    ),
    # --- the predefined `body_grief` feeling (#652) -----------------------------------------------------------------------
    Removed(
        names=("body_grief",),
        why="a feeling like this comes from the kindled naming it herself, so it is not predefined: it left the migrator's canonical personal-emotions list and the body temperature rule; a persona whose memories carry it keeps it as an ordinary feeling through the vocabulary repair",
        ref="#652 (PR #656)",
        kind="code",
    ),
    # --- the research gate's emotion setting (#653) ------------------------------------------------------------------------
    Removed(
        names=("research_emotion_threshold",),
        why="the research gate asks the emotion engine's own reading of high (`feels_high`) and holds no level of its own, so the setting had no reader and left HeartbeatConfig; an old heartbeat_config.json that still holds the key loads and carries it, as any setting the app does not know (#838 3.13)",
        ref="#653 (PR #656)",
        kind="code",
    ),
    # --- the emotion backfill job (#747) -----------------------------------------------------------------------------------
    Removed(
        names=(
            "run_emotion_backfill",
            "has_emotion_backfill_work",
            "should_run_emotion_backfill",
            "EmotionBackfillState",
            "_make_default_tagger",
            "has_active_without_emotions",
            "emotion_backfill",
            "emotion_backfill_state.json",
            "emotion_backfill_budget.json",
        ),
        why="the emotion backfill is a step of the consolidation gate (a written or recalled memory without feelings is tagged by `tag_if_feelingless`), so the idle job with its cursor, daily cap, pacing, yield-to-chat and two state files is gone; the tagger now lives in brain/ingest/emotion_tagger.py and its prompt-string section is `[ingest.emotion_tagger]`",
        ref="#747 (PR #656)",
        kind="code",
    ),
    Removed(
        names=("ingest.emotion_backfill",),
        why="the tagger's prompt-string section is `[ingest.emotion_tagger]`; the old section name belonged to the removed backfill job",
        ref="#747 (PR #656)",
        scope=("brain/prompt_strings.toml", "brain/ingest/emotion_tagger.py"),
    ),
    Removed(
        names=("brain/ingest/emotion_backfill.py",),
        why="the emotion backfill module was deleted with the job (#747)",
        ref="#747 (PR #656)",
        kind="file",
    ),
    Removed(
        names=("emotion_backfill",),
        why="the app's status label for the removed emotion backfill job (#747)",
        ref="#747 (PR #656)",
        scope=("app/src",),
    ),
    # --- the old max-pool aggregate leaves the writers' off branches (B1 PR 7), so Engine 7 can delete it ----------------
    Removed(
        names=("aggregate_state", "compute_body_state"),
        why="the old max-pool of recent memory rows into a mood (`aggregate_state`) and the body state computed from it (`compute_body_state`); the emotion engine is the one source of a felt state, the last reader branches went in B1 PR 7 (#742) and Engine 7 deleted brain/emotion/aggregate.py",
        ref="emotion rework B1 PR 7 (#742) and Engine 7 (#635, #586)",
        kind="code",
        scope=("brain", "scripts"),
    ),
    Removed(
        names=("brain.emotion.aggregate",),
        why="the import path of the deleted aggregate module (see brain/emotion/aggregate.py above); nothing may import it back",
        ref="emotion rework B1 PR 7 (#742) and Engine 7 (#635, #586)",
        kind="text",
        scope=("brain", "scripts"),
    ),
    # --- the own-record test moved to process_identity (Engine 6 HR5, Hana's review of #633 point 5) ---------------------------
    Removed(
        names=("shutdown_progress.names_this_bridge",),
        why="`names_this_bridge` moved to `brain/process_identity.py`, the neutral module `brain/emotion` may import, because the engine's progress record used the same test as the bridge's watcher files (it now uses `is_own_identity`); its five callers were re-pointed and no alias was left behind",
        ref="Engine 6 HR5 (#584, draft PR #633)",
        kind="text",
    ),
    # --- the bridge and the commands stop rebuilding in-process (Engine 6 S107, HS7 and HS8) ----------------------------------
    Removed(
        names=("_StoppedWhileWaitingError", "stop_requested", "stop_requested_seen"),
        why="the stop check of the engine-lock wait: the bridge's start-up no longer rebuilds in-process, the rebuild process (`nell supervisor rebuild`) waits for the lock with no stop check and no limit (`_locked_rebuild(wait_for_lock=True)`), so the `stop_requested` parameters, the stopped-while-waiting error and the test stub's `stop_requested_seen` list went (`stop_requested_at`, the bridge's stop time, is a different name)",
        ref="Engine 6 S107 HS8 (#633, Planning B55)",
        kind="code",
    ),
    # --- one tidier and one gate for feeling names (#801) ----------------------------------------------------------------------
    Removed(
        names=("_is_valid_name", "_INVALID_NAME_CHARS"),
        why="the growth scheduler's own name check (refused only / \\ { } and empty) is replaced by `vocabulary.gate_name`, the one gate of a feeling name",
        ref="#801 (draft PR #803), build step 1",
        kind="code",
        scope=("brain/growth/scheduler.py",),
    ),
    # --- one shared writer of her vocabulary file (#741, #801 step 3) -----------------------------------------------------------
    Removed(
        names=("_append_to_vocabulary", "_atomic_write_vocab", "_merge_variant_entries", "_register_from_data", "_vocab_schema_validator", "_default_vocab_factory", "_DEFAULT_VOCAB", "_VOCABULARY_BACKUPS"),
        why="every change to her vocabulary file goes through `brain/emotion/vocabulary_file.py`: the scheduler's append, the vocabulary repair's atomic write and twin merge (now `merge_twin_entries`), the loader's own register helper, schema validator and default factory, and the swap's bare backup count (the shared `backup_count`) went",
        ref="#741 / #801 (draft PR #803), build step 3",
        kind="code",
    ),
    Removed(
        names=("_SEPARATOR_RUN",),
        why="the tagger's own separator step is removed: `vocabulary.canonical_name` is the one tidier (the same name now lives in `brain/emotion/vocabulary.py`, so the scope is the tagger file alone)",
        ref="#801 (draft PR #803), build step 1",
        kind="code",
        scope=("brain/ingest/emotion_tagger.py",),
    ),
    # --- the bridge owns her vocabulary; other readers use the lookup (#801 step 4) ---------------------------------------------
    Removed(
        names=("_VOCABULARY_FILENAME", "vocabulary_path", "_StatKey", "_Entry", "_Fault", "_emotions_list", "_classify", "_refresh"),
        why="the engine's half-life lookup no longer reads her vocabulary file (its stat-key cache, entry classifier and file-name helper went): `VocabularyHalfLives` asks `vocabulary_access.lookup`, and the one join of her file's name to a persona folder is `vocabulary_file.vocabulary_path`",
        ref="#801 (draft PR #803), build step 4",
        kind="code",
        scope=("brain/emotion/engine_files.py",),
    ),
    # --- the check on feeling names replaces the old filters (#801 step 5) ---------------------------------------------------
    Removed(
        names=("_filter_to_registered", "list_by_emotion", "valid_emotions", "_load_read_only"),
        why="the registered-name filters of the extractor, the tagger and ingest are replaced by the check on a memory's feeling names (`MemoryStore.checked`, `resolve_emotions`, `vocabulary_access.names_used`), which adds a name that passes the gate; `list_by_emotion` had no caller; the read-only load is the public `vocabulary_access.load_read_only`",
        ref="#801 (draft PR #803), build step 5",
        kind="code",
    ),
    # --- one spelling of her file's name (#803 step 17) -------------------------------------------------------------------------
    Removed(
        names=("_VOCABULARY_FILE",),
        why="the walker's own copy of her vocabulary file's name went: the name is spelled once, as `vocabulary.VOCABULARY_FILENAME`, and tests/unit/test_vocabulary_bypass_guards.py fails on the literal anywhere else in brain/",
        ref="#803 step 17 (bypass guards)",
        kind="code",
        scope=("brain/health/walker.py",),
    ),
    # --- core feelings are never in her file; the #648 swap is gone (#801 step 7) --------------------------------------------------
    Removed(
        names=("vocabulary_swap", "run_vocabulary_swap_648", "_SWAPPED_NAMES", "_swap_file", "vocabulary_swap_648.json"),
        why="the one-time #648 swap of four entries is replaced by section 8 of #801: a core feeling is never written to her vocabulary file, and `vocabulary_file.remove_core_entries` removes any entry the file holds for one at every bridge start-up and in the rebuild step; no marker file is kept, and an old `vocabulary_swap_648.json` is left on disk and never read",
        ref="#741 / #801 (draft PR #803), build step 7",
        kind="code",
    ),
    # --- the merge of saved feelings is one function over all the twins (#801 step 10) ---------------------------------------------
    Removed(
        names=("merge_emotion_states", "_merged_average"),
        why="saved keys that land on one name are merged by one function over the list of twins (`engine_utils.merge_twin_emotion_states`), not pairwise in file order, so no twin weighs more for its place in the file; the window cut and the per-day run build it shares with `close_days` are `cut_snapshot_window` and `run_record_after`",
        ref="#741 / #801 (draft PR #803), build step 10 (SV6)",
        kind="code",
    ),
    # --- every process's copy of her vocabulary follows the file (#803 step 15, VC2) ------------------------------------------------
    Removed(
        names=("register_entries", "_READ_ONLY_LOADED"),
        why="every load of her vocabulary file is one exact reload (`vocabulary_file.reload_entries`, `reload`: names the file no longer holds are removed, an unchanged file changes nothing), and the read-only copy's own stat-key dict is folded into the one check every copy goes through (`vocabulary.follow_file`)",
        ref="#741 / #801 (draft PR #803), build step 15 (VC2)",
        kind="code",
    ),
    # --- the reconcile tool's busy and lock-timeout texts name the file and the wait (#803 m5) -------------------------------------
    Removed(
        names=("background work was paused", "something you needed was busy for too long", "another update was saving"),
        why="the plain ThrottleDeferred row is gone (nothing on the accept, revise or name path raises one: provider.generate raises only ShutdownDeferred and ProviderAuthDeferred, which keep their own earlier rows), and the lock-timeout reason and the state-busy text are the owner-approved texts that name the file and the wait from the lock error's message",
        ref="#741 / #801 (draft PR #803), m5 strings",
        scope=("brain/self_model/reconcile.py",),
    ),
    # --- body energy as a carried level (#650 step 2): two engine helpers made public ----------------------------------------
    Removed(
        names=("_fold_average", "_decay"),
        why="the running-average fold and the weight ageing of the emotion engine became the public `fold_average` and `decay`, so body energy's long average folds with the engine's own functions instead of a copy; no private alias was left behind",
        ref="#650 body energy, spec 1.8 (draft PR #655)",
        kind="code",
        scope=("brain/emotion/engine_utils.py",),
    ),
    # --- body energy as a carried level (#650 step 4): the old computed energy and its inputs ---------------------------------
    Removed(
        names=(
            "_energy_from_flags",
            "BODY_ENERGY_HIGH_COUNT",
            "words_written",
            "count_words_in_session",
        ),
        why="the old energy rules (baseline 8, the session-length and words-written drains, the 'more than six feelings high' drain, the rest-need drain and the peace restore) and the word count only they used; energy is the level felt time carries from heartbeat to heartbeat, every reader reads the saved level and passes it to `body_state_from_short` as `energy`",
        ref="#650 body energy, spec 1.5 and builder note 3 (draft PR #655)",
        kind="code",
        scope=("brain", "scripts"),
    ),
    Removed(
        names=("brain/body/words.py",),
        why="the word counter of the old energy rules was deleted with them (#650)",
        ref="#650 body energy, spec builder note 3 (draft PR #655)",
        kind="file",
    ),
    Removed(
        names=("BODY_ENERGY_HEARTBEAT_S",),
        why="a second copy of the supervisor's heartbeat length that could drift from it; the energy catch-up counts closed time in the supervisor's own `heartbeat_interval_s`, handed in with the other inputs (`EnergyInputs.heartbeat_s`)",
        ref="#650 body energy, spec 2.5 (draft PR #655)",
        kind="code",
        scope=("brain", "scripts"),
    ),
    # --- body energy math round (#650 step M1): the funnel is replaced by one curve ------------------------------------------------
    Removed(
        names=("BODY_ENERGY_FUNNEL_PIVOT",),
        why="the funnel (a drop scaled by pivot / level, a rise by level / pivot) is replaced by one curve for every rise and drop, `energy.curve` with `BODY_ENERGY_CURVE_END`; no pivot constant is left",
        ref="#650 body energy, spec 2.1 and section 6 (math round step M1, draft PR #655)",
        kind="code",
        scope=("brain", "scripts"),
    ),
    Removed(
        names=("rise", "drop"),
        why="the funnel's two factor functions of the energy step; one `curve(level)` scales a rise and a drop alike",
        ref="#650 body energy, spec 2.1 (math round step M1, draft PR #655)",
        kind="code",
        scope=("brain/body/energy.py",),
    ),
    # --- body energy math round (#650 step M2): the V pair is replaced by the used-to-feelings rule R -----------------------------
    Removed(
        names=("v_lift", "v_drain", "V_lift", "V_drain"),
        why="the V pair (two multipliers from the ratio of the drain and lift means) is replaced by the used-to-feelings rule R, `UsedTo.rule`, built from `k` and the side she is used to (S87, S91, S123)",
        ref="#650 body energy, spec 2.2 (math round step M2, draft PR #655)",
        kind="code",
        scope=("brain/body/energy.py",),
    ),
    # --- body energy math round (#650 step M3): the message modifier and its own base cost replace the mood unit ----------------------
    Removed(
        names=("BODY_ENERGY_STEP",),
        why="the 0.375 unit was the per-heartbeat mood term's size and the message's cost at once; the mood term is gone (the feelings act through the message modifier) and a message's cost is its own `BODY_ENERGY_MESSAGE_COST`, so nothing reads it",
        ref="#650 body energy, spec section 6 and builder notes 24 and 30 (math round step M3, draft PR #655)",
        kind="code",
        scope=("brain", "scripts"),
    ),
    # --- body exhaustion removed (#650 step 5) --------------------------------------------------------------------------------
    Removed(
        names=("_UNNAMED_EXHAUSTION_FLOOR", "exhaustion_excess", "body_exhaustion"),
        why="the body exhaustion reading (`max(0, 7 - energy)`) was removed everywhere: energy alone is shown and drives the self-model's unnamed pressure (on at the floor 1.0); `BodyState.exhaustion`, the prompt text, the tool key and the app's bar and override went with it",
        ref="#650 body energy, spec section 3 (draft PR #655)",
        kind="code",
        scope=("brain",),
    ),
    # --- pass 2 on its own short-lived thread (#650 bug round step 4, finding 5) -----------------------------------------------
    Removed(
        names=(
            "needs_lull",
            "exempt_slot_available",
            "_pass2_run",
            "_pass2_pause",
            "_pass2_between_items",
            "pass2_between_items",
        ),
        why="pass 2 is no longer a job of the central pass (#817's run on the central pass's next run, its not-idle exemption and its slot peek went with it): each reply that queued work starts one short-lived thread, `pass2_queue.drain_in_own_thread`, which waits for no reply in flight and for the background slot and never runs the heartbeat",
        ref="#650 bug round step 4, finding 5 (draft PR #655); L2 item 32",
        kind="code",
        scope=("brain",),
    ),
    # --- recall queues a re-check only for a memory opened in full (#650 bug round step 6, S72 (b)) ---------------------------
    Removed(
        names=("snippet_enqueue_ids", "snippet_ids"),
        why="recall no longer queues a re-check for a snippet-surfaced memory (a snippet is bumped fractionally, not opened in full; invariant I5): the snippet id list, its parameter on `_bump_active_entries` and its flush went; only `open_memory`'s full-open ids are queued (`SemanticSurfacing.snippet_ids` in semantic_recall.py is another thing)",
        ref="#650 bug round step 6, S72 (b) (draft PR #655)",
        kind="code",
        scope=("brain/chat/prompt.py",),
    ),
    # --- the attunement detector sets no timeout of its own (#650 bug round step 7, S79) -----------------------------------
    Removed(
        names=("_DETECTOR_TIMEOUT_SECONDS",),
        why="the detector's own 60 s limit for its live call and backfill: the detector now takes ClaudeCliProvider's default limit like every other Claude call, so no second copy of a limit lives in detector.py",
        ref="#650 bug round step 7, S79 (draft PR #655)",
        kind="code",
        scope=("brain/attunement/detector.py",),
    ),
    # --- one containment-by-identity function, in path_identity (#838 step 3) ---------------------------------------------
    Removed(
        names=("_real",),
        why="write_guard's private realpath helper: it moved to brain/files/path_identity.py as real_path, together with is_within_authorized, so utils/damaged_files.py can use them without importing write_guard (a cycle through protected_memory and json_io); write_guard imports both back",
        ref="#838 step 3 (draft PR #881)",
        kind="code",
        scope=("brain/files/write_guard.py",),
    ),
    # --- one keep-aside step for damaged JSONL lines, in json_io (#838 step 13) -------------------------------------------
    Removed(
        names=("_read_keeping_damaged", "damaged_path"),
        why="the pending queue's own keep-aside method and the root path it appended to: the step moved to json_io.read_keeping_damaged (with keep_lines_aside), which keeps a damaged line under damaged_files/<stamp>/ of the persona folder and writes the alarm-log row; the queue calls it and holds no copy",
        ref="#838 step 13 (draft PR #881), spec 4.1",
        kind="code",
        scope=("brain/memory/pending.py",),
    ),
    # --- the JSONL pass replaces the one-time NUL repair (#838 step 14) ----------------------------------------------------
    Removed(
        names=(
            "should_run_jsonl_nul_repair",
            "_jsonl_nul_repair_should_run",
            "_jsonl_nul_repair_run",
            "BACKUP_SUFFIX",
            "_has_nul",
            "_backup_path",
            "jsonl_nul_repair_state",
        ),
        why="the #618 NUL repair ran once at start-up and kept a .pre-618 copy and a run-once marker; the JSONL pass (health/jsonl_nul_repair.run_jsonl_nul_repair) runs at each maintenance run, keeps a damaged line aside under damaged_files/ and has neither the copy nor the marker (files an older version left on disk are not touched)",
        ref="#838 step 14 (draft PR #881), spec 4.4, A-5",
    ),
    Removed(
        names=("save_stream_atomic",),
        why="the streaming atomic save had one production caller, the #618 repair's .pre-618 copy and rewrite; the pass rewrites with json_io.write_jsonl_bytes, so the helper had no caller left",
        ref="#838 step 14 (draft PR #881), spec 4.4",
        kind="code",
    ),
    # --- the yearly archives have one read and one walk (#838 step 16) ------------------------------------------------------
    Removed(
        names=("_ARCHIVE_PATTERN",),
        why="the two audit modules each walked the persona folder for their yearly archives with their own pattern and read them with iter_jsonl; the one walk is log_rotation.year_archives and the one read (which repairs a damaged archive) is log_rotation.read_year_archive",
        ref="#838 step 16 (draft PR #881), spec 9.1, A-28",
        kind="code",
        scope=("brain/soul/audit.py", "brain/initiate/audit.py"),
    ),
)


def _flags(entry: Removed) -> int:
    return re.IGNORECASE if entry.ignore_case else 0


def _text_regexes(entry: Removed) -> list[re.Pattern[str]]:
    """One alternation of the string names (substring, or whole word), then each ``re.Pattern`` as the entry gave it."""
    strings = [re.escape(n) for n in entry.names if isinstance(n, str)]
    out: list[re.Pattern[str]] = []
    if strings:
        body = "|".join(strings)
        if entry.whole_word:
            body = rf"(?<![A-Za-z0-9_])(?:{body})(?![A-Za-z0-9_])"
        out.append(re.compile(body, _flags(entry)))
    out += [n for n in entry.names if isinstance(n, re.Pattern)]
    return out


def _identifier_index(tree: ast.AST) -> dict[str, int]:
    """``{identifier or string literal: first line}`` for every code use in ``tree``. Comments and docstring prose are not code."""
    found: dict[str, int] = {}

    def add(name: str, line: int) -> None:
        found.setdefault(name, line)

    for node in ast.walk(tree):
        line = getattr(node, "lineno", 0)
        if isinstance(node, ast.Name):
            add(node.id, line)
        elif isinstance(node, ast.Attribute):
            add(node.attr, line)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            add(node.name, line)
        elif isinstance(node, ast.arg):
            add(node.arg, line)
        elif isinstance(node, ast.keyword) and node.arg:
            add(node.arg, line)
        elif isinstance(node, ast.alias):
            for part in node.name.split("."):
                add(part, line)
            if node.asname:
                add(node.asname, line)
        elif isinstance(node, ast.ImportFrom) and node.module:
            for part in node.module.split("."):
                add(part, line)
        elif isinstance(node, ast.ExceptHandler) and node.name:
            add(node.name, line)
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            for n in node.names:
                add(n, line)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            add(node.value, line)
    return found


def _under(rel: str, prefixes: tuple[str, ...]) -> bool:
    return any(rel == p or rel.startswith(p.rstrip("/") + "/") for p in prefixes)


def find_reappeared(entries: tuple[Removed, ...], texts: dict[str, str], trees: dict[str, ast.Module], repo: Path) -> list[str]:
    """One message per removed name found again, naming where, why it was removed and the reference."""
    problems: list[str] = []
    index: dict[str, dict[str, int]] = {}  # parsed identifiers per file, built once when a code entry first needs it
    for entry in entries:
        label = f"{entry.why} ({entry.ref})"
        assert entry.kind in _KINDS and entry.names, f"malformed REMOVED entry: {entry}"
        if entry.kind == "file":
            problems += [f"{p} exists again: {label}" for p in entry.names if (repo / str(p)).exists()]
            continue
        assert entry.kind == "text" or all(isinstance(n, str) for n in entry.names), f"a code entry takes plain names: {entry}"
        for scope in entry.scope:
            if not (repo / scope).exists():
                problems.append(f"entry scope {scope!r} no longer exists: delete or re-scope the entry ({label})")
        files = [rel for rel in sorted(texts) if _under(rel, entry.scope) and not _under(rel, entry.allow)]
        if not files or (entry.kind == "code" and not any(rel in trees for rel in files)):
            problems.append(f"entry scope {entry.scope} holds no scanned {'python ' if entry.kind == 'code' else ''}file: fix the scope ({label})")
            continue
        if entry.kind == "text":
            regexes = _text_regexes(entry)
            for rel in files:
                for regex in regexes:
                    for m in regex.finditer(texts[rel]):
                        line = texts[rel].count("\n", 0, m.start()) + 1
                        problems.append(f"{m.group(0)[:60]!r} is back in {rel}:{line}: {label}")
        else:
            wanted = set(entry.names)
            for rel in files:
                tree = trees.get(rel)
                if tree is None:
                    continue
                idx = index.get(rel)
                if idx is None:
                    idx = index[rel] = _identifier_index(tree)
                problems += [f"{name!r} is back in {rel}:{idx[name]}: {label}" for name in sorted(wanted & idx.keys())]
    return problems


def _scanned_texts() -> dict[str, str]:
    texts: dict[str, str] = {}
    for root in _ROOTS:
        texts.update(tree_sources(root, _SUFFIXES, ("node_modules",)))
    # A scope that is a single file outside brain/ and app/src (pyproject.toml) is read directly.
    for entry in REMOVED:
        for scope in entry.scope:
            path = REPO / scope
            if scope not in texts and path.is_file():
                texts[scope] = path.read_text(encoding="utf-8")
    return texts


@pytest.mark.no_base_failure(reason='#540 audit guard, snapshot or registry of what already exists (it replaces removed tests); passes on the old code by design')
def test_removed_names_stay_removed() -> None:
    """Nothing listed in ``REMOVED`` has come back; a failure names each name, where it reappeared and why it was removed."""
    texts = _scanned_texts()
    assert "brain/tunables.py" in texts and "app/src/App.tsx" in texts, "the scan did not read the source tree"
    # The consolidation entry is a regex over this section header; if the header is renamed the regex would match nothing.
    assert "[engines.consolidation]" in texts.get("brain/prompt_strings.toml", ""), "update the consolidation-section entry of REMOVED"
    problems = find_reappeared(REMOVED, texts, dict(tree_asts("brain")), REPO)
    assert not problems, (
        "Removed code has reappeared. If it is intended, delete its line from REMOVED in tests/unit/test_removed_names_stay_removed.py; "
        "otherwise remove it again:\n  " + "\n  ".join(problems)
    )
