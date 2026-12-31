"""Dev-facing constants — build-time judgment calls, never user tunables.

Sibling of `brain.tunables` (ops tier, user-facing, editable in
`$KINDLED_HOME/tunables.toml`) but the opposite half of the fence (I7): a
value here is EITHER not a runtime behaviour threshold (it exists to make a
mechanism correct or well-sized — a timeout, a batch budget) OR is a
behaviour-adjacent knob the owner has explicitly ruled is dev-level, not
user-tunable (S26: the self-tune gate; Q4/#531: the forgetting and narrative-memory thresholds, the
attunement numbers, the peer-link caps). Nothing in this module is registered
with `tunables.register` and nothing here is read via `tunables.get_tunable`
— a value moves to `tunables.py` only on an explicit owner decision to make
it user-facing (S6/S47 precedent: the chat-idle lull went the other way,
into tunables.py, because it IS user-facing timing).

Plain module-level constants, not `tunables.register()`-backed: no override
file, no runtime reload. Changing one of these requires a code change.

The module also holds the plain constants that used to sit beside the code that
reads them (the embedding backfill scan cap, the judge self-tune cadence and
grades, the forgetting and narrative-memory thresholds, the attunement schema
numbers, the kindled peer-link caps and budgets): a value shared between code and
tests has exactly one home here (#531), and
`tests/unit/test_dev_constants_snapshot.py` warns loudly when any of them changes.
Code reads them as `dev_constants.NAME` at call time, so a test can patch the
module attribute.
"""

from __future__ import annotations

# --- memories.db and hebbian.db busy timeout (S48, S58; #838 B77W) ----------
# Applied at BOTH `sqlite3.connect(..., timeout=...)` and
# `PRAGMA busy_timeout = ...`. MemoryStore gets it from `memories_profile()` in
# store.py and HebbianMatrix from the profile it opens with, which
# `brain.utils.sqlite_open.open_store_connection` applies at both
# places; `MemoryStore.connect_for_fts_health` (the once-per-process FTS check in
# db_health.py) applies it the same way, and embedding_matrix.py's `_load_from_db`
# connects directly and applies it itself.
# Sized above the longest single memories.db write transaction measured in
# 2-plan.md §4.3: clustering's `set_cluster_memberships` at 6.7 s on
# F-bob20k on the dev host; slower user hardware is 3-30x slower and was
# IO-saturated (O15/O23) -> ~20-27 s estimated; 30 s is the next round value
# above that. hebbian.db is written by the same callers, so its store waits the
# same: a strengthening dropped on a short wait is lost. The other stores keep
# SQLITE_STORE_BUSY_TIMEOUT_S below; this is not a global sqlite default.
MEMORIES_DB_BUSY_TIMEOUT_S: float = 30.0

# --- busy timeout of the other SQLite stores (consolidation C9) -------------
# The 5 s that soul.db, kindled_link's store, works.db (its store and its legacy
# merge) and memory_activation_baseline.db have always run on (Python's own
# default `timeout`), applied at connect and as `PRAGMA busy_timeout` by
# `brain.utils.sqlite_open.open_store_connection`. The repair's replay, the
# clearing of a change log and the copy job wait this long too, on memories.db
# and hebbian.db as on the others.
SQLITE_STORE_BUSY_TIMEOUT_S: float = 5.0

# --- known-names file name (name-recall fix N1, S26) -------------------------
# The kindled's running list of known name words: its own small SQLite file in
# the persona directory, NOT memories.db and not keyed to memories (S19, S26).
# A fixed dev-level file name: nothing reads or overrides it at run time. See
# `brain.memory.known_names`.
KNOWN_NAMES_DB_FILENAME: str = "known_names.db"

# --- emotion half-lives (emotion rework, Engine 0, #575) --------------------
# The built-in half-life, in days, of each named emotion. `brain.emotion.engine`
# answers `half_life(name)` from her vocabulary first (the lookup; a framework name has none there), then
# this table, then EMOTION_DEFAULT_HALF_LIFE_DAYS. Keys are canonical names
# (`vocabulary.canonical_name`). Emotions the old vocabulary stored as "never
# fades" and that have no entry here (anchor_pull, freedom_ache) take
# the default; love and belonging are given their long half-lives here.
EMOTION_HALF_LIFE_DAYS: dict[str, float] = {
    "love": 730.0,
    "belonging": 365.0,
    "joy": 3.0,
    "grief": 60.0,
    "anger": 1.0,
    "fear": 5.0,
    "desire": 2.0,
    "arousal": 0.5,
    "pride": 7.0,
    "shame": 14.0,
    "tenderness": 7.0,
    "awe": 3.0,
    "nostalgia": 21.0,
    "jealousy": 7.0,
    "guilt": 14.0,
    "relief": 2.0,
    "loneliness": 10.0,
    "curiosity": 2.0,
    "gratitude": 14.0,
    "defiance": 5.0,
    "vulnerability": 5.0,
    "memory_grief": 30.0,
    "climax": 0.125,
    "touch_hunger": 1.5,
    "comfort_seeking": 1.0,
    "rest_need": 0.75,
    "emergence": 60.0,
    "creative_hunger": 5.0,
    # The four feelings of #648 (contentment and its three flavours). Their half-lives are written only here: the four
    # `brain.emotion.vocabulary._BASELINE` entries read them from this table. The owner set them: contentment one day,
    # peace and calm four hours each, groundedness two days.
    "contentment": 1.0,
    "peace": 4.0 / 24.0,
    "calm": 4.0 / 24.0,
    "groundedness": 2.0,
}
# The half-life of an emotion that is in neither her vocabulary nor the table above.
EMOTION_DEFAULT_HALF_LIFE_DAYS: float = 14.0

# --- the rest of the emotion engine's numbers (emotion rework, Engine 1, #576) -----------------------------------------
# `brain.emotion.engine_utils`. The two averages every emotion keeps: the short one over about a day, the long one over about
# a month. The same 30 days is the rebuild window, the change-log retention, the shift window and the shift's start gate:
# one constant, not four.
EMOTION_SHORT_HALF_LIFE_H: float = 24.0
EMOTION_LONG_HALF_LIFE_D: float = 30.0
# Emotion values and averages are held to 0 to this.
EMOTION_VALUE_CAP: float = 10.0
# The climax reset, applied to the short averages when a newly committed memory carries a climax of at least the threshold:
# arousal x factor (never below the floor), desire x factor, comfort_seeking and rest_need + the bump (held to the cap), climax to 0.
EMOTION_CLIMAX_THRESHOLD: float = 7.0
EMOTION_CLIMAX_AROUSAL_FACTOR: float = 0.2
EMOTION_CLIMAX_AROUSAL_FLOOR: float = 0.5
EMOTION_CLIMAX_DESIRE_FACTOR: float = 0.6
EMOTION_CLIMAX_RELIEF_BUMP: float = 2.0
# A stored memory value never fades below this fraction of what was stored, for these emotions only; memory values only,
# never the averages.
EMOTION_FADE_FLOOR_FRACTION: dict[str, float] = {"love": 1 / 3, "belonging": 1 / 3}
# A memory shown again within the window after its first showing counts for the factor, then the factor squared, and so on.
EMOTION_REPEAT_WINDOW_H: float = 24.0
EMOTION_REPEAT_FACTOR: float = 0.5
# Seconds every acquisition of the engine's lock waits before giving up (`brain.utils.file_lock.locked_within`). Fixed here;
# a wait that calibrates itself to the machine is #642.
EMOTION_LOCK_WAIT_S: float = 5.0
# Seconds a change to her vocabulary file waits for the file's lock (`brain.emotion.vocabulary_file`) before it reports
# `cannot_write`. The same bound as `EMOTION_LOCK_WAIT_S`: a holder runs one read and one verified write of a small file, so a
# longer wait means a wedged holder, not a busy one.
EMOTION_VOCABULARY_LOCK_WAIT_S: float = 5.0
# Seconds another process waits for the bridge's answer to `POST /vocabulary/add` or `POST /vocabulary/lookup`
# (`brain.emotion.vocabulary_access`). An add waits for the vocabulary file's lock (up to `EMOTION_VOCABULARY_LOCK_WAIT_S`) and
# then makes one verified write, so the bound is twice that wait: room for a slow disk, and well under the claude CLI's 60 s
# tool-silence kill that the search call is sized against. A call that runs out is the same "bridge timeout" as for search, and
# the process goes on with the read-only file until its next turn (one wait per turn, not per call).
VOCABULARY_BRIDGE_TIMEOUT_S: float = 10.0
# Seconds a feeling name whose add could not be written (`cannot_write`: the file's lock wait ran out, or the disk is full) is left
# alone before the check asks again (`brain.emotion.vocabulary_access.names_used`). One failed add costs up to
# `EMOTION_VOCABULARY_LOCK_WAIT_S`, so without this a loop over the memories that hold the name would wait that long on every one
# of them; with it the loop waits at most once in six. The name is kept tidied meanwhile and the next read after the window
# tries again (spec section 4: "added by the next read of that memory").
EMOTION_VOCABULARY_ADD_RETRY_S: float = 30.0
# The longest a feeling name may be, in characters, once tidied (`vocabulary.gate_name`). A longer name is refused and
# dropped with its values. The owner's reason: "somethings clearly gone wrong if a name's that long".
EMOTION_NAME_MAX_CHARS: int = 100
# The engine's files, under `<persona_dir>/<state dir>/`; the change log is a folder of one file a day.
EMOTION_STATE_DIR: str = "state"
EMOTION_STATE_FILENAME: str = "emotion_state.json"
EMOTION_PENDING_FILENAME: str = "emotion_pending.jsonl"
EMOTION_CHANGES_DIRNAME: str = "emotion_changes"
# The progress record of a start-up step that can take long (the x10 fix, the first rebuild; HR5 of #633). It lives in the
# PERSONA directory beside `bridge.json` and the bridge's watcher files, not under `state/`, and is outside the engine lock.
ENGINE_PROGRESS_FILENAME: str = "engine_progress.json"
# The record of a switch-over that did not complete (Hana's 11-18 review of #633, point 5): why, per persona, while the persona is NOT switched
# over. It lives in the PERSONA directory beside `engine_progress.json` (not under `state/`), is outside the engine lock, and is read into
# `/persona/state` (`engine_files.settle_rebuild_notice`, `read_rebuild_notice`).
REBUILD_NOTICE_FILENAME: str = "rebuild_notice.json"
# The run records of commands (HS3 of #633): one `<pid>.json` per command process that touches the engine, in this folder of
# the PERSONA directory, written at the command's start and removed at its exit, so a start can find and end a command that
# runs (`engine_files.register_command_run`, `live_command_runs`, `kill.kill_command`).
COMMAND_RUNS_DIRNAME: str = "command_runs"
# Folders of the PERSONA directory that hold copies that look live (a kept-aside database set, a plain `.jsonl` copy, a backup),
# so the JSONL pass and the database walk skip them (#838 spec 5.1, 5.4; `brain.utils.damaged_files`). `damaged_files` holds one
# subfolder per repair event and, straight in it, the queue files that could not be read (below) and the records that could not
# be read, which are never deleted (`brain.health.unreadable.RECORD_FILES`); `recover-backup-<ts>` is what
# `nell recover` makes before it restores (a prefix, kept lower case: `is_skipped_dir_name` compares a folded name with it);
# `backups` holds the daily and weekly copies (#838 spec 7.8).
DAMAGED_FILES_DIRNAME: str = "damaged_files"
# How long what a repair kept aside stays, and the older set-aside files beside it (`brain.health.sidecar_sweep`); the texts
# about them say it (#838 6.5). The window's copy of the number is `KEPT_DAYS` in app/src/lib/damageNote.ts.
DAMAGED_FILES_MAX_AGE_DAYS: int = 14
# The files of the three queues, at the persona root: the memories waiting for the gate (with the batch a gate run has claimed and
# its marks), the reach-outs not yet reviewed and the work waiting to be done on a reply (pass 2). One that cannot be read is
# moved straight into `damaged_files/`, under its own name with the date behind it (#838 2.3;
# `brain.utils.damaged_files.queue_file_of` reads such a name).
PENDING_QUEUE_FILENAME: str = "pending_candidates.jsonl"
PENDING_PROCESSING_FILENAME: str = "pending_candidates.processing.jsonl"
PENDING_SETTLED_FILENAME: str = "pending_candidates.settled.jsonl"
OUTREACH_QUEUE_FILENAME: str = "initiate_candidates.jsonl"
PASS2_QUEUE_FILENAME: str = "pass2_queue.json"
# The folder of the change logs of `memories.db` and `hebbian.db`, one SQLite file each, and nothing else (#838 spec 8.4,
# `brain.utils.sqlite_open`). `is_skipped_dir_name` compares a folded name with it, so it is kept lower case.
CHANGE_LOG_DIRNAME: str = "change_log"
# How long one slice of a change log's clearing aims to hold the log's write lock beyond what any commit costs on the disk, and the
# pause after it (`sqlite_open.clear_change_log`). It is the longest sleep of SQLite's busy handler (its retry delays end at
# 100 ms), so a writer that is waiting retries about once inside every pause.
CHANGE_LOG_CLEAR_SLICE_S: float = 0.1
# The persona-folder lock a damaged blob's move holds (`brain.health.blob_repair.move_damaged_blob_aside`): the file name `file_lock`
# turns into the sidecar `<persona folder>/damaged_blob.move.lock`. One lock per persona folder, so two movers of one blob take turns
# (#838 spec 9.2: one move, one row; on Windows two overlapping renames of one path can both succeed).
DAMAGED_BLOB_MOVE_LOCK_NAME: str = "damaged_blob.move"
RECOVER_BACKUP_PREFIX: str = "recover-backup-"
BACKUPS_DIRNAME: str = "backups"
# The two zips inside it (#838 7.8, 7.9) and the weekly job that fills them (`brain.health.weekly_backup`).
CONVERSATIONS_BACKUP_ZIP: str = "conversations.zip"
UPLOADS_BACKUP_ZIP: str = "uploads.zip"
WEEKLY_BACKUP_CADENCE_FILE: str = "weekly_backup_cadence.json"
# The hourly database copy job's cadence file. The compare at open writes it due at once when a change log is missing changes
# (#838 spec 8.6, `brain.utils.sqlite_open`).
DB_COPY_CADENCE_FILE: str = "db_copy_cadence.json"
# How many pages the hourly copy takes in one step, between two of which the new file is flushed and a stop is asked (#838 B91;
# 1 MiB of 4 KiB pages, the size tried there). Tracked on #645.
DB_COPY_STEP_PAGES: int = 256
# The age at which the older copy of a database, `<name>.bak2`, is taken again from the current one (#838 B92).
DB_OLDER_COPY_AGE_HOURS: float = 24.0
BACKUP_ZIP_INTERVAL_HOURS: float = 168.0
# The companion files SQLite keeps beside a database file (the rollback journal, the write-ahead log and its shared-memory index).
# A kept-aside database set moves them with the main file (#838 spec 8.1, `sqlite_open.move_database_aside`).
DATABASE_SIDECAR_SUFFIXES: tuple[str, ...] = ("-journal", "-wal", "-shm")
# The record of the last good copy of the `memories.db` and `hebbian.db` pair, in the persona folder: each file's copy time,
# size and change counter (#838 spec 8.3, `brain.health.db_copy`). Empty or damaged reads as no pair.
DB_PAIR_RECORD_FILENAME: str = "db_pair_copy.json"
# The note of a damaged database, in the persona folder: while it exists no database of the folder opens (#838 spec 8.5,
# `brain.health.damage_note`).
DAMAGE_NOTE_FILENAME: str = "database_damage.json"
# The window's questions about damaged files: the notice, in a persona folder and in the app's home, and the start of the name of
# the one-per-press answer files beside it (#838 spec 6.5, `brain.health.question_notice`).
QUESTION_NOTICE_FILENAME: str = "questions.json"
QUESTION_REQUEST_PREFIX: str = "question_request"
# How long the repair of a damaged database waits before it tries again after a failed attempt (#838 spec 8.7 (d),
# `brain.bridge.db_repair`): after the first, second and third failure, then the last one for every failure after. Copies of the
# app's crash restarter delays (`CRASH_RESTART_DELAYS_MS`, app/src/hooks/useBridgeWatchdog.ts). Tracked on #645.
DATABASE_REPAIR_RETRY_1_S: float = 30.0
DATABASE_REPAIR_RETRY_2_S: float = 60.0
DATABASE_REPAIR_RETRY_3_S: float = 300.0
DATABASE_REPAIR_RETRY_4_S: float = 600.0
# The salvage of a damaged database with no verified copy (#838 spec 8.11, `brain.bridge.db_repair`, `brain.utils.sqlite_open`):
# the folder in the persona folder that it works in, removed when it ends.
SALVAGE_DIRNAME: str = "salvage.tmp"
# Files of a database's size that the salvage holds at once: the copy, what SQLite's program recovered and the new database.
SALVAGE_FILES_AT_ONCE: int = 3
# The bounds of SQLite's program, so that a damaged file cannot make it run or write for ever; past either, Python's reading is
# used. The time is far above what a large database takes. The new file may grow to this many times the damaged one (rows it
# cannot place carry extra columns), and for a very small one to the floor, which the tables and indexes alone need.
# Tracked on #645.
SALVAGE_PROGRAM_TIMEOUT_S: float = 600.0
SALVAGE_PROGRAM_CAP_MULTIPLE: int = 4
SALVAGE_PROGRAM_CAP_FLOOR_BYTES: int = 32 * 1024 * 1024
# The alarm log of a persona folder: every repair and every file that cannot be fixed is a row of it, and the alarm, the adaptive
# backup depth and `nell health` read it back (#838 spec 6.1, 6.2). `brain.health.report` is the only code that appends to it.
HEARTBEAT_LOG_NAME: str = "heartbeats.log.jsonl"
# The length of a file's `.bak1`..`.bakN` chain: how many backups a saver with no recent damage keeps (`adaptive.compute_treatment`, the
# vocabulary file's fallback) and how many `json_io._backups` reads back when it walks, picks and restores (#838 spec 3.11: one
# function builds the names).
BACKUP_COPIES: int = 3

# --- the one-time x10 fix of small feelings (emotion rework, Engine 6, #584) ------------------------------------------
# Three memory types hold feelings stored below 1, not on the 0-10 scale: reach-outs and notes (`initiate_outbound`, small
# constants such as 0.15 and 0.12), makings (`making`, small constants such as 0.12) and peer memories (`kindled_peer`, a
# model's deltas scaled so a peer's total stays within `KINDLED_LINK_PEER_EMOTION_WINDOW_CAP`). At the engine's first start
# the one-time fix (`brain/emotion/nudge_scale_fix.py`) multiplies the feelings, the score and the
# peak of those rows by the factor, but only for a row whose stored peak and every stored feeling are below the threshold (a
# row with any value of 1 or more is not multiplied; a negative value is held to 0.0 first). It also multiplies the `making`
# candidates still waiting in the pending queue, where the limit is not the threshold but the maker's smallest value times the
# factor (`brain.memory.pending`), and where the gate's claim tests them again. No row or candidate carries a marker: the
# fix's progress is one number in `memories.db`'s `PRAGMA user_version` (rows done, then queue step started), so a start-up
# that fails part way and is run again never multiplies twice. The list comes from a survey of every
# writer of feelings in `brain/`; `tests/unit/brain/emotion/test_nudge_scale_types.py` drives each known writer against it.
# They are separate named constants on purpose: the factor is the scale change itself, not the engine's value cap
# (`EMOTION_VALUE_CAP`); "below 1" is the owner's rule for what counts as a small row; the two progress numbers are a stored
# format of the one-time fix (the fix's progress note in `memories.db`'s `PRAGMA user_version`: nothing else uses it there).
# None is a tunable. They go with `nudge_scale_fix.py` when #388 removes it.
NUDGE_SCALE_FIX_MEMORY_TYPES: tuple[str, ...] = ("initiate_outbound", "kindled_peer", "making")
NUDGE_SCALE_FIX_FACTOR: float = 10.0
NUDGE_SCALE_FIX_THRESHOLD: float = 1.0
NUDGE_SCALE_FIX_PROGRESS_ROWS_DONE: int = 1
NUDGE_SCALE_FIX_PROGRESS_QUEUE_STARTED: int = 2

# --- sqlite store integrity-check transient-error retry (C16 Windows CI
# flake, INC-10 follow-up, ram-spike-fix; generalized from MemoryStore-only
# to all 4 sqlite stores per orchestrator directive 2026-09-28) ------------
# A PRAGMA integrity_check failure whose message matches a KNOWN-transient
# SQLite error class (see brain.health.integrity_retry
# .TRANSIENT_INTEGRITY_ERROR_SUBSTRINGS) is retried this many times total,
# this many seconds apart between attempts, before the open gives up and
# raises BrainIntegrityError. The one caller of the retry helper is
# brain.utils.sqlite_open.check_integrity, which MemoryStore, HebbianMatrix,
# KindledLinkStore and SoulStore reach through open_store_connection. Observed cause: Popen.kill() ->
# TerminateProcess on Windows can leave a killed process's WAL/-shm
# memory-mapped section released slightly after proc.wait() returns; the
# next store open against the same file can see a transient "disk I/O
# error" that clears within milliseconds. ATTEMPTS=3 means at most 2
# inter-attempt sleeps of DELAY_S=0.1s each = <=0.2s added latency, and
# ONLY on a path that already doesn't match today's fast success case (a
# message not on the allowlist -- i.e. probably real corruption, or
# unrecognized -- is never retried; see the classifier). Short enough not to
# be felt at a bridge start, long enough to clear the observed race; NOT
# meant to absorb a genuinely broken disk (an error that never clears still
# raises after the budget, same as today). ONE constant pair, read by the one
# retry helper, so the retry sizing can't drift between stores.
SQLITE_INTEGRITY_CHECK_RETRY_ATTEMPTS: int = 3
SQLITE_INTEGRITY_CHECK_RETRY_DELAY_S: float = 0.1

# --- F2c self-tune gate (S7, S26) ------------------------------------------
# ">a handful" gate for `judge_selftune._run_judge_selftune_tick`: the
# weekly tick only fires once MORE than this many new Haiku decisions have
# accumulated. OWNER 2026-09-26 raised the provisional 20 to 200 ("It should
# be 200!"), and ruled it a dev-level tunable rather than a user-tunable
# behaviour threshold (S26): it exists so there is enough data to derive
# meaningful drift signal and so calibration does not react to background
# noise, not to shape user-visible behaviour the way the chat-idle lull
# does — the behaviour threshold that DOES belong to I3 is the calibration's
# own result, not this gate. Read by `brain.memory.judge_selftune` where the
# weekly tick applies it.
JUDGE_SELFTUNE_GATE_HANDFUL_DECISIONS: int = 200

# --- pass-2 `--no-bridge` exit-drain time budget (S80) ---------------------
# Caps how long `nell chat --no-bridge`'s exit-drain (pass2_queue.py's
# `drain_all_locked`, called with no `should_pause` — there is no later lull
# in that process to wait for, S78) may run before it stops and leaves
# whatever's left in the durable, persisted queue for the next bridge (S64:
# lossless, nothing new needed for that half). Owner ruling (S80,
# "Time-limited + progress"): without a bound, a near-cap backlog (up to 200
# items x up to ~137s each, 2-plan.md §4.1) could hang a user's terminal for
# hours with zero feedback, against this project's low-end-hardware baseline
# (round-6 red-team MAJOR). Checked only between items (never mid-item), so
# the real worst case is this value plus one item's own duration, not this
# value alone (round-7 minor, 2-plan.md §3.5a).
PASS2_NOBRIDGE_DRAIN_BUDGET_S: float = 20.0

# --- search_memories-via-bridge call timeout (S67) -------------------------
# The MCP child's httpx call to the bridge's POST /tools/search_memories
# (brain/mcp_server/tools.py). Sized below the claude CLI's 60 s tool-silence
# kill (O18) so a slow bridge call returns a distinct "bridge timeout" error
# result instead of the whole turn being killed out from under it. A cold
# first search on a slow CPU can legitimately take 44-60 s+ (O7/O15) — that is
# a known, accepted consequence of this bound, not a defect.
SEARCH_BRIDGE_TIMEOUT_S: float = 45.0

# --- recall diagnostics log file name (name-recall fix D1, S59) -------------
# One JSONL record per passive recall or `search_memories` call, in the
# persona directory beside the other persona JSONL logs (NOT memories.db and
# NOT the calibration log, S30). A file name is a fixed dev-level constant:
# nothing reads or overrides it at run time. See
# `brain.memory.recall_diagnostics`.
RECALL_DIAGNOSTICS_LOG_FILENAME: str = "recall_diagnostics.log.jsonl"

# --- rerank minimum (name-recall fix R1, S5/S23/S24) ------------------------
# The fewest REAL memory candidates a rerank runs with: when fewer fit the
# latency budget (or the pool holds fewer), the rerank is skipped and the
# no-rerank path takes over; it is also the width before the first cost
# measurement of a process. The owner's number (S5: "if the number of
# candidates it can score in a given time is lower than 5, just don't rerank
# them"), not a tuned value. With it, a rerank always carries at least
# `reranker.K_MIN` anchors (k = min(8, real // 2) = 2 at 5 real).
RERANK_MIN_REAL_CANDIDATES: int = 5

# --- monologue family (name-recall fix R3, S13/S16; #550) --------------------
# The short version of the kindled's thought. In recall it ranks AFTER genuine
# memories within each path and genuine candidates are taken first for rerank
# slots (spec §4): a structural ordering, never a score multiplier. See
# `brain.memory.semantic_recall.is_monologue_family`.
MONOLOGUE_FAMILY_TYPES: frozenset[str] = frozenset({"monologue"})

# The other memories of a thought (#550): no search, recall section or grief note returns their text; upkeep sees them.
# Readers leave them out before their own limit, since old stores hold thousands.
MONOLOGUE_UNRETRIEVED_TYPES: frozenset[str] = frozenset({"monologue_trace", "monologue_soul_candidate", "monologue_emotion"})

# Tool log, `redacted` mode (#1060): besides the worded result fields, text stays readable only under these keys. The chat
# loop reads `capability` back from the log, the bridge `monologue_text`, scripts/digest_faithfulness.py `monologue` and
# `feed_digest`.
AUDIT_PLAIN_KEYS: frozenset[str] = frozenset(
    {"capability", "mode", "order", "resolved_order", "auto_link_error", "monologue", "feed_digest", "monologue_text"}
    | {"status", "op", "action", "match_type"}  # the app's own fixed words
)

# --- same-type merges (#619) ---------------------------------------------------
# The memory types that count as ONE type when the temp gate or the dedup sweep decides whether two memories may merge
# (owner S10: "a subset of the same category"). `monologue` is not one of them: its text and theirs never move into each
# other's rows, which are not retrieved (#550). See `brain.engines.consolidation.merge_type`.
MONOLOGUE_MERGE_TYPES: frozenset[str] = frozenset({"monologue_trace", "monologue_soul_candidate"})

# --- recall result order (name-recall fix, spec §4, S97, S98) ---------------
# The order of the six result groups of a recall (passive recall and the
# `search_memories` tool alike): reorder the names on this one line to change
# the order. The group names are fixed identifiers read by
# `brain.memory.semantic_recall.order_result_groups`; every name must appear
# exactly once. Sub-orders inside a group (scores, genuine first, each
# paragraph's guaranteed slot, name hits first) stay in code. A
# "cosine_family" memory is a monologue-family memory that was not reranked
# (gated only by the cosine floor: the cosine path and every reranked
# paragraph's unreranked tail); S97 puts it below the keyword genuine hits.
RECALL_RESULT_GROUP_ORDER: tuple[str, ...] = ("reranked_genuine", "reranked_family", "cosine_genuine", "keyword_genuine", "cosine_family", "keyword_family")  # fmt: skip

# --- recall budget (#550) ---------------------------------------------------
# The budget, in multiples of the longest body shown in full. The owner's value, tracked on #645.
RECALL_BUDGET_LONGEST_MULTIPLE: int = 9
# The share of the shown memories, from the top, that are in full (the owner's thirds).
RECALL_FULL_SHARE: float = 2 / 3

# --- cost-series window (name-recall fix S146) ------------------------------
# Every measured cost series (the rerank, paragraph-embed, recall-setup,
# paragraph-scan, keyword extra-words and name-matching timings) is a rolling
# average over this window: a sample counts for this long after it was taken,
# then drops out; there is no daily reset. The owner's number (S146: "a rolling
# average over the last 24 hours"). See `brain.memory.cost_series`.
COST_SERIES_WINDOW_S: float = 24 * 60 * 60

# --- RAM fit safety factor (name-recall fix S255, S260) ----------------------
# Every batch sized from the memory fit (`brain.memory.ram_fit.RamFit`) is sized so that the fit's
# PREDICTED growth multiplied by this factor fits the free memory (`RamFit.sized`). The largest
# underestimate the fit made on shapes it was not fitted on is the measured figure; the factor is
# 1 / (1 - that underestimate), so a prediction scaled by it covers the worst underestimate seen.
# Measured twice, shipped as one fixed number (not a tunable, not re-measured at run time; a per-machine
# factor is a follow-up, issue #379). The rule (S260): ship the larger of the two measurements.
# Both measurements: the dev VM (ONNX Runtime 1.29.0; fp16 jina v2 reranker), memory pool and patterns off,
# default model cache. The S260 host presented no AVX2 flag (its default latency budget resolved to 4 s, so its
# ladder rungs differ from S255's) and S260 downloaded nothing inside the measured process. Pre-registered stopping rule for each: settled at
# the first n >= 6 replicates where the running largest underestimate moves by less than 2.0 percentage points
# over the last 3 added replicates.
# (1) FRESH process per measurement (S255), 2026-10-13: 78 runs = 6 replicates x 13 shapes (7 shapes the fit was
#     fitted on, up to 8 pairs; 6 held out, up to 7 pairs). Settled at n = 6 (7.21 - 5.71 = 1.50 points). Largest
#     underestimate 7.21% (373 MB predicted against 402 MB measured) at 7 pairs x 300 tokens, replicate 5:
#     factor 1.0777. Record: name-recall-fix-records/R16/S255-REPORT.md in the owner's plans directory.
# (2) LONG-LIVED process (S260), 2026-10-14: each replicate is one process that runs the production ladder, takes
#     the production window fit, then measures the same 6 held-out shapes. 7 replicates, 42 cells. Settled at
#     n = 7 (14.23 - 14.23 = 0.00 points; n = 6 was 10.39 points, not yet). Largest underestimate 14.23% (371.1 MB
#     predicted against 432.7 MB measured) at 7 pairs x 300 tokens, replicate 4: factor 1.1659. Record:
#     name-recall-fix-records/R17/S260-REPORT.md.
# Shipped: max(1.0777, 1.1659) = 1.1659, so 0.14227 is the long-lived figure ((432.673 - 371.115) / 432.673 =
# 0.142274, rounded to five places; 1 / (1 - 0.14227) = 1.16587). Flagged and NOT used, per the pre-registered protocol: the
# secondary cross-replicate pairing analysis (fit of one replicate against the reading of another, 252 pairings) found
# a largest underestimate of 16.5%, which would give 1.197 (1.1971). Not covered: batches above 7 pairs were not held out;
# held-out calls did not feed back into the window as real recalls do; a lean process (provider and store only),
# not the bridge with its other models and caches; the 14.23% rests on one cell (replicate 4).
RAM_FIT_LARGEST_UNDERESTIMATE: float = 0.14227
RAM_FIT_SAFETY_FACTOR: float = 1.0 / (1.0 - RAM_FIT_LARGEST_UNDERESTIMATE)  # 1.1659

# --- transient file-access retry (#643) --------------------------------------
# Windows refuses to replace, delete or open a file another handle holds for a moment (WinError 32: a just-flushed writer,
# an antivirus scan or indexer on a freshly written file, a reader that is not yet closed). `brain.utils.file_ops
# .retry_transient` is the one retry for it, and replace, delete, the whole-file read and the open of a file that is streamed go through it. A failed try is
# repeated up to FILE_RETRY_ATTEMPTS tries in all, sleeping FILE_RETRY_SLEEP_S * n after the n-th failed try (0.05, 0.10 ...
# 0.35 s, about 1.4 s in all) before the error is let through, so a real permission problem still fails loudly. A read holds
# the file for microseconds, so it rides out a rename in progress with fewer tries, and only on Windows: on Linux and macOS a
# PermissionError is a real one and one attempt is made. These are the values that the copies of the loop in atomic_write and
# json_io used, moved here unchanged. The update overlay's rename has its own schedule (below), not this one.
FILE_RETRY_ATTEMPTS: int = 8
FILE_RETRY_SLEEP_S: float = 0.05
FILE_READ_ATTEMPTS: int = 3
# The update overlay's rename of the staged folder (brain/update/install.py, #302): the longest-held rename, since Windows
# refuses a folder rename while any file inside is open and an antivirus scan of a freshly unpacked overlay holds many. It used
# 6 doubling tries (0.05, 0.1, 0.2, 0.4, 0.8 s: 1.55 s in all). `retry_transient` waits sleep_s * n after the n-th failed try
# (linear, not doubling), so 6 tries at 0.05 s would give 0.75 s; 0.11 s is the smallest round step whose total,
# 0.11 * (1 + 2 + 3 + 4 + 5) = 1.65 s, is at or above the old 1.55 s. The old budget is kept, not shortened (D2).
OVERLAY_RENAME_ATTEMPTS: int = 6
OVERLAY_RENAME_SLEEP_S: float = 0.11

# --- settings-file lock wait (#529) ------------------------------------------
# How long a writer of $KINDLED_HOME/tunables.toml (the install-wide settings file: the picker, `nell model`, the
# bridge boot pass `sync_file`, the migrations) waits for the file's cross-process lock before it gives up and does not
# write (`brain.utils.file_lock.locked_within`). One constant serves the tunables lock and the model migration's own lock.
# It is DERIVED from constants that already exist, not sampled: the longest the holder itself can keep the lock is
# R_read + (K + 2) * R_replace, where
#   R_replace = FILE_RETRY_SLEEP_S * (1 + 2 + ... + (FILE_RETRY_ATTEMPTS - 1))        (brain.utils.file_ops.retry_transient)
#             = 0.05 * 28 = 1.4 s (a replace that keeps failing with PermissionError, Windows)
#   R_read    = the same sum over FILE_READ_ATTEMPTS = 0.05 * (1 + 2) = 0.15 s (Windows only; 0 elsewhere)
#   K         = the replaces made under the lock other than the single atomic write: 0. Nothing heals, quarantines or
#               writes a notice file while `sync_file` or `set_values` holds the lock (the `unreadable` notice is written
#               after the lock is released).
#   the "+ 2" = the write's own replace, plus an fsync allowance of one more R_replace: a filesystem operation that is stuck
#               (a slow disk, an antivirus scan on Windows) is modelled throughout as R_replace, the worst case the code
#               already tolerates for one replace, so the fsync before the replace adds no new number.
# 0.15 + 2 * 1.4 = 2.95 s, set to 3.0. Upper bound against the real budgets: the picker request first spends
# the 30 s model probe (`provider.model_check_timeout_seconds`) and THEN waits for this lock, and the webview cuts a
# request at about 60 s (see `brain/bridge/server.py`, the model-check comment), so the wait must stay well under 30 s.
# The test that holds the line (tests/unit/brain/test_locked_within.py) recomputes the bound from the LIVE retry
# constants, so changing them without re-deriving this one fails.
SETTINGS_FILE_LOCK_WAIT_S: float = 3.0
# How often the bounded wait retries the non-blocking lock attempt. A poll costs one open and one flock call.
SETTINGS_FILE_LOCK_POLL_S: float = 0.02

# --- self-model state lock wait (#558) ----------------------------------------
# How long a writer of <persona>/self_model_state.json (the reconcile tool, the supervisor's self-model tick, the
# start-up repair) waits for the file's lock before it gives up and writes nothing (`brain.self_model.state.locked`).
# Each holder does what a tunables holder does under its lock: one read and one atomic write of a small JSON file, with
# nothing slow in between (the tick's articulate call and resolution path run outside it). So the bound derived above
# holds unchanged: R_read + 2 * R_replace = 2.95 s, set to the same value. A reconcile runs inside a chat turn, so
# the wait must stay a few seconds at most.
SELF_MODEL_LOCK_WAIT_S: float = SETTINGS_FILE_LOCK_WAIT_S

# --- protected-folder identities lock wait (#704) ---------------------------
# How long a file-guard check waits for <KINDLED_HOME>/files/protected_identities.json's lock before it skips
# remembering a newly seen protected folder (`brain.files.protected_memory.remember`). A fixed 0.5 s, the owner's
# choice (sheet S13): the guard runs on every write proposal, commit and file read, and inline in two async bridge
# handlers, so a contended check may pause the bridge (S24, S25). Skipping only delays remembering to the next check;
# the check itself still decides with the identities it read.
PROTECTED_IDENTITIES_LOCK_WAIT_S: float = 0.5

# --- CLI log lock wait (#611) -------------------------------------------------
# How long a `nell` command waits for cli.log's lock (`brain.cli_logging`) before it goes on without saving details. A
# holder appends one record or, rarely, first compresses a full log (5 MB), well under a second on an ordinary disk.
NELL_CLI_LOG_LOCK_WAIT_S: float = 2.0

# --- embedding backfill scan cap (moved here, #531) --------------------------
# Bounds how many candidate rows are even *examined* (read from `memories`)
# in one tick: cheap (an indexed WHERE-clause row), independent of
# `batch_size` which bounds actual embed *compute* (the expensive part).
# Keeps a corpus with a long run of skip-worthy short/failing rows from
# spinning CPU scanning without also embedding anything.
# The default of `scan_cap` in `brain.memory.embedding_backfill`.
DEFAULT_SCAN_CAP = 500

# --- judge self-tune cadence and grades (moved here, #531) -------------------
# The persisted cadence file name and the weekly interval of the judge self-tune tick
# (`brain.memory.judge_selftune`, `brain.bridge.supervisor`).
JUDGE_TUNE_CADENCE_FILE = "judge_selftune_cadence.json"
JUDGE_TUNE_INTERVAL_HOURS = 168.0

# Tune-grade identifiers (spec §1 table). The weight-retrain GRADE selected by RAM tier and, if needed,
# downgraded by the cgroup-aware OOM-safety guard. Plain strings (not an enum) so they serialize directly
# into logging/marker state without a translation layer. The order is weakest box to beefiest box.
JUDGE_TUNE_GRADE_KNOB_REFIT = "knob_refit"  # weak box, always-safe floor
JUDGE_TUNE_GRADE_LORA = "lora"  # mid box
JUDGE_TUNE_GRADE_FULL_FT = "full_ft"  # beefy box
JUDGE_TUNE_GRADE_ORDER = (JUDGE_TUNE_GRADE_KNOB_REFIT, JUDGE_TUNE_GRADE_LORA, JUDGE_TUNE_GRADE_FULL_FT)

# --- forgetting thresholds (moved here, #531) --------------------------------
# `brain.forgetting.policy`: the state machine and the exemption gates.
#   FADE_THRESHOLD     salience < this drives active -> fading
#   LOST_THRESHOLD     salience < this for LOST_PASS_COUNT consecutive passes drives fading -> lost
#   LOST_PASS_COUNT    two-pass safety guard against single-pass dips
#   RECENT_LIVED_HOURS the shortest time a memory is exempt after it was made (see the note on the value)
# LOST_THRESHOLD and LOST_PASS_COUNT are the deletion floor (the cd808dbc invariant): a retention lever only delays
# fading, it does not lower the deletion floor. FADE_IMPORTANCE_GAIN and HORIZON_IMPORTANCE_GAIN below are such levers.
FADE_THRESHOLD = 0.25
LOST_THRESHOLD = 0.10
LOST_PASS_COUNT = 2
RECENT_LIVED_HOURS = 720.0  # 30 days. NOTE: compared against WALL-CLOCK age (see is_exempt), not lived-age: the name is historical. An active memory is safe longer the more important it is (memory_utils.importance_keep_stretch).
RECENT_KEEP_FROM_IMPORTANCE = 1.0  # the highest importance that still gets the plain 30 days

# P3 retention rework, Change 2: importance lowers the EFFECTIVE fade gate
# (never LOST_THRESHOLD/LOST_PASS_COUNT: those stay the final deletion gate,
# per the invariant above: a lever only delays fading, it does not lower
# the deletion floor). r = importance_ratio(memory.importance)
# (`brain/memory/memory_utils.py`); a no-op at r=0 (importance 0 -> today's
# behavior). Tuned against the C2 simulation so importance-10 survives >= 2
# lived-years while importance-0 is untouched and the response is monotonic +
# never-accelerating. The emotion fade does NOT use this gain: it lowers the
# fade gate of the forgetting pass only.
FADE_IMPORTANCE_GAIN = 2.0

# P3 retention rework, Change 2: importance extends the freshness age-horizon
# of `brain.forgetting.salience` (the OTHER decay lever, alongside
# FADE_IMPORTANCE_GAIN). This is the gain of `importance_stretch`
# (`brain/memory/memory_utils.py`), the one function that holds the formula;
# the forgetting freshness horizon and the emotion fade (`brain.emotion.engine_utils.fade`)
# both take their stretch from it, the top of `importance_keep_stretch` is its
# value at importance 10, and nothing else reads this gain. A no-op at
# importance 0 (the stretch is 1.0). Tuned against the C2 simulation alongside
# FADE_IMPORTANCE_GAIN so importance-10 survives >= 2 lived-years.
HORIZON_IMPORTANCE_GAIN = 52.0

# --- links by meaning (#960) ---------------------------------------------------
# `brain.memory.links`: a new memory, or a dream about a memory without links, is linked to the COUNT memories most like
# it, at the WEIGHT `add_memory` starts its links at (it fades in about 50 days unless a dream strengthens it). A memory
# that already has MAX_PER_MEMORY links gets no more this way, so no single memory becomes a neighbour of everything.
ALIKE_LINK_COUNT: int = 3
ALIKE_LINK_WEIGHT: float = 0.5
ALIKE_LINK_MAX_PER_MEMORY: int = 10

# --- narrative memory arcs (moved here, #531) --------------------------------
# `brain.narrative_memory.policy` (spec §2): an arc closes when its last extension was this many lived-hours ago,
# and keeps at most this many members (past it related memories are evicted first, the lowest salience before the rest).
ARC_STALE_LIVED_HOURS: float = 72.0
MAX_ARC_MEMBERS: int = 50
# The longest title an arc opened from a moment gets (`arc_title`, #676): a longer label is cut at a word and ends in an ellipsis.
ARC_TITLE_MAX_CHARS: int = 60

# `brain.narrative_memory.membership`: a memory joins an arc when its Hebbian weight to a member reaches this (#952).
MEMBER_HEBBIAN_THRESHOLD: float = 3.0

# --- attunement (moved here, #531) -------------------------------------------
# Schema version, pattern maturity thresholds (observation counts), the cooldown after an address, and the daily
# Haiku-call budget default of `brain.attunement`. Prefixed because other modules keep their own schema versions.
ATTUNEMENT_SCHEMA_VERSION = "0.0.29"

ATTUNEMENT_MATURITY_FORMING_MIN = 3
ATTUNEMENT_MATURITY_KNOWN_MIN = 10
ATTUNEMENT_MATURITY_FALSIFIED_MAX = 3

ATTUNEMENT_ADDRESS_COOLDOWN_HOURS = 6.0
ATTUNEMENT_DAILY_BUDGET_DEFAULT = 150
# Patterns that mean the same (#854, `brain.attunement.same`): the cosine a pair needs before the model is asked, the
# most pairs one call holds (the size measured), and the interval of the job over the stored patterns.
ATTUNEMENT_SAME_PATTERN_CUT = 0.88
ATTUNEMENT_SAME_PATTERN_PAIRS = 8
ATTUNEMENT_SAME_PATTERN_INTERVAL_S = 900

# --- kindled peer link caps and disclosure budget (moved here, #531) ---------
# Shared by `brain.kindled_link` (privacy_gate.py, session_engine.py, store.py, relationship.py, transport.py). This
# module imports nothing, so sharing it cannot create an import cycle.
# Pacing + caps (parent design §9). The daily provider cap includes the draft, the privacy-gate reflection, and the one
# allowed revision.
KINDLED_LINK_MIN_OUTBOUND_GAP_SECONDS = 60
KINDLED_LINK_SESSION_MSG_CAP = 24
KINDLED_LINK_SESSION_COOLDOWN_HOURS = 6
KINDLED_LINK_DAILY_OUTBOUND_CAP = 20
KINDLED_LINK_DAILY_PROVIDER_CAP = 60

# Cross-session disclosure budget (parent §12). Per-peer scalar in [0, MAX];
# each sent message debits its texture_score; refills linearly with wall-time.
KINDLED_LINK_BUDGET_MAX = 1.0
KINDLED_LINK_BUDGET_REFILL_PER_DAY = 0.5
KINDLED_LINK_BUDGET_TIGHTEN_THRESHOLD = 0.25
# Floor debit per send: ensures message COUNT depletes the budget even when a
# model self-reports texture_score=0.0, which bounds crumb-extraction via a long
# correspondence of "zero-texture" sends. At this floor ~50 sends exhaust the
# budget before the tighten threshold is hit.
KINDLED_LINK_MIN_SEND_DEBIT = 0.02
# Hard depletion floor (m10): below this a 'send' is held outright, not merely
# tightened to revise. "If you cannot afford the minimum debit, you cannot send."
# Closes the crumb-leak where a depleted budget downgraded send->revise and the
# re-gated revision could still send one KINDLED_LINK_MIN_SEND_DEBIT-floored crumb per attempt.
# Equals KINDLED_LINK_MIN_SEND_DEBIT by construction; named separately for intent + tuning.
KINDLED_LINK_BUDGET_DEPLETED_THRESHOLD = KINDLED_LINK_MIN_SEND_DEBIT

# Per-peer emotion influence cap (parent §14.3, anti love-bomb). Cumulative
# influence within a rolling window decays linearly to zero over the window.
# Its numbers are on the small scale (values below 1, as peer feelings were
# stored before the engine's 0-10): a 0-10 value goes through it at a tenth
# (relationship.py's engine-scale branch when the engine is not reading).
KINDLED_LINK_PEER_EMOTION_WINDOW_CAP = 0.6
KINDLED_LINK_PEER_EMOTION_WINDOW_HOURS = 24.0

# Local inbound flood cap (parent design §9): max envelopes decrypted/processed
# per poll PER PEER. Excess is left un-acked on the relay and surfaced as a
# degraded state; bounds local decrypt/provider work against a flooding peer.
KINDLED_LINK_INBOUND_FLOOD_CAP = 20

# --- emotion readers (B2 phase B) ----------------------------------------------
# The prompt's mood summary (`brain.chat.prompt._build_emotion_summary`) lists this many feelings by long average,
# highest first; None lists them all. Read at use time, inside the function.
EMOTION_SUMMARY_COUNT: int | None = 3
# How each listed feeling is written: "long" (name:L), "long_short" (name:L/S) or "long_difference" (name:L(D), D signed).
EMOTION_SUMMARY_MODE: str = "long"
# The self-model block (`brain.self_model.ambient.render_block`) names this many channels, the largest
# by absolute difference. Owner-accepted number; named here so the block's code holds no literal.
SELF_MODEL_BLOCK_CHANNEL_COUNT: int = 3

# A feeling counts as high (`engine.feels_high`, the one predicate the readers that used to fire on a fixed level call) when
# its short average today is at or above `lowest + FEELS_HIGH_RANGE_FRACTION * (highest - lowest)`, taken over that feeling's
# daily short averages in the 30-day snapshot (the shift reading, when it reads stronger, makes it high whatever its range), and either
# way only at or above the floor in the next constant. Owner-set, 2026-11-04: "upper half of the range". Read at call time, inside `engine_utils.feels_high_from`.
FEELS_HIGH_RANGE_FRACTION: float = 0.5
# A feeling whose short average is below this level (0 to 10 scale) is never high, whatever its range or its shift: a feeling
# that sits near zero all month has a tiny range, and without a floor its top half would count as "high" (a vulnerability at
# 0.02 started a self-check). The maintainer set 1.0 on 2026-11-10 (#674) from `scripts/measure_feels_high_thresholds.py`, run on the
# synthetic database and on a copy of one real persona: there, firings sit below 0.5 or at 1 and above, so any value from 0.5 to
# 1 gives the same answer, and "high" under 1 in 10 would not be honest. 0.1 still let the research gate open on feelings from
# 0.1 to 0.5, which the plateau rule does not count. The follow-up that makes the floor self-calibrating for a mature kindled
# is #661. Read at call time, inside `engine_utils.feels_high_from`.
FEELS_HIGH_FLOOR: float = 1.0
# The research gate's feeling half (`brain.engines.research.ResearchEngine.run_tick`): feelings that oppose research never open
# it themselves, and the highest of them raises the bar every other high feeling must clear. Both constants were picked by the
# owner on 2026-11-20 (ledger S18, S22, S24): the four names, and the seven (opposing value, threshold) points of a monotone
# cubic curve through them (`brain.utils.spline.monotone_spline`, evaluated by `brain.engines.research.opposing_threshold`).
# With no opposing feeling present the threshold is 0 and `engine.feels_high` alone decides. Read at call time.
RESEARCH_GATE_OPPOSING_FEELINGS: frozenset[str] = frozenset({"shame", "comfort_seeking", "rest_need", "grief"})
RESEARCH_GATE_OPPOSING_CURVE: tuple[tuple[float, float], ...] = (
    (0.0, 0.0),
    (1.0, 4.0),
    (2.0, 5.0),
    (3.0, 5.3),
    (5.0, 5.8),
    (7.0, 6.5),
    (10.0, 8.0),
)

# --- body energy as a carried level (#650, spec section 6) ----------------------------------------------------------------
# Owner-set values, each tracked on #645. `BODY_ENERGY_BASELINE` is read by felt time's state default and the light level
# accessor (`brain.felt_time.state`); `BODY_ENERGY_PASS2_WAIT_S` is read by the supervisor's felt-time part, which waits before the
# energy step (`brain.bridge.supervisor`); every other `BODY_ENERGY_*` constant is read by the per-heartbeat step
# (`brain.body.energy`) and its input gathering (`brain.body.energy_inputs`); `BODY_STATS_BUSIEST_COUNT` is read by the stats
# line writer (`brain.ingest.session_stats`). Read at call time as `dev_constants.NAME`.
# The level a kindled starts at, and that the drift returns to.
BODY_ENERGY_BASELINE: float = 6.5
# The level is held to this range (the 1 to 10 scale).
BODY_ENERGY_MIN: float = 1.0
BODY_ENERGY_MAX: float = 10.0
# The curve that scales every rise and drop (a message's change and the drift): 1 at level 5.5, falling to this value at the two
# ends of the scale (level 1 and level 10), a bell between them.
BODY_ENERGY_CURVE_END: float = 0.2
# The base cost of one average-length message, before its length factor, the speaker weight, the message modifier and the
# curve: the only message cost.
BODY_ENERGY_MESSAGE_COST: float = 0.075
# The message modifier's size `s` (spec 2.3 MSG): a message's cost is scaled by M = 1 - s x R(lh, dh), where lh and dh are how
# far the lift and drain feelings rose since the last heartbeat, each over 10. At 10, M goes below 0 once the lift feelings' rise
# passes 1 point (lh above 0.1): the message then gives a small rise instead of costing.
BODY_ENERGY_MODIFIER_SIZE: int = 10
# Speaker weights of a message's effect: hers and the user's.
BODY_ENERGY_HER_MESSAGE_WEIGHT: float = 1.0
BODY_ENERGY_USER_MESSAGE_WEIGHT: float = 0.5
# The drift toward the baseline, per heartbeat before the curve; it is calibrated for the supervisor's default 900 s
# heartbeat: from level 1 with nothing else acting, 48 steps (12 hours) reach the baseline.
BODY_ENERGY_DRIFT_STEP: float = 0.1753
# What one emotion-engine day close adds to the level, capped at the baseline (below the baseline she rises by this much but
# not past it; at or above it nothing happens). A flat addition, applied once by the heartbeat's energy step. A candidate to
# get her off the floor, decided after the Testing run (S104, S109).
BODY_ENERGY_DAILY_RAISE: float = 2.0
# The longest, in seconds, the heartbeat's energy step waits for the reply's feelings pass (pass 2, which applies that reply's
# feeling changes) to drain its queue, after the reply itself has ended. Pass 2's monologue call measured 3 to 7 s and the
# attunement detector 7.7 to 13 s; on the bound the step applies what has landed and goes on, and a change that lands later is
# counted at the next heartbeat (S131). A candidate for the Testing run.
BODY_ENERGY_PASS2_WAIT_S: float = 20.0
# Days of heartbeats the energy's long average must hold before the "used to energy" multipliers act (the week weight is
# worked out from this, the heartbeat interval and the long half-life, not stored).
BODY_ENERGY_USED_TO_WAIT_DAYS: int = 7
# The share of a message's excess length (over her average for that speaker) that counts.
BODY_ENERGY_LENGTH_EXCESS_SHARE: float = 0.5
# The used-to-feelings rule R (`brain.body.energy`) compares the mean long average of the lift feelings with that of the drain
# feelings; each mean counts as at least this, so the ratio k between them never starts from a near-zero mean.
BODY_ENERGY_MEAN_FLOOR: float = 1.0
# The rule's two exponents on k: the side she is used to weakens the other side's feelings by k to this power, and cancels
# at this power of k (spec 2.2). Both are 0.5, and with k = 1 the rule is lift minus drain.
BODY_ENERGY_USED_TO_DRAIN_POWER: float = 0.5
BODY_ENERGY_USED_TO_COUNTER_POWER: float = 0.5
# The feelings that lift energy, those that drain it, and those that calm the drift (the strongest of them sets its pace).
BODY_ENERGY_LIFT_FEELINGS: tuple[str, ...] = ("joy", "love", "gratitude", "belonging", "defiance")
BODY_ENERGY_DRAIN_FEELINGS: tuple[str, ...] = (
    "grief",
    "memory_grief",
    "shame",
    "guilt",
    "loneliness",
    "jealousy",
    "touch_hunger",
    "rest_need",
)
BODY_ENERGY_CALM_FEELINGS: tuple[str, ...] = ("peace", "calm", "contentment", "groundedness")
# How many days of conversation files a speaker's average message length is worked out from.
BODY_ENERGY_LENGTH_WINDOW_DAYS: int = 30
# The stats line lists the user's busiest stretches per day, at most this many.
BODY_STATS_BUSIEST_COUNT: int = 3

# The background-call counter (#799 step 1, `brain.bridge.call_counter`): how many local days of counts the file keeps
# (today and the 29 before it), and how long a count waits for the file's lock before the call goes ahead uncounted.
# Read at call time.
BACKGROUND_CALLS_KEEP_DAYS: int = 30
BACKGROUND_CALLS_LOCK_WAIT_S: float = 2.0

# The build identity (#594, `brain.build_identity`): how long the one `git status` in a checkout may take before the build
# reads as unknown. An installed build never asks git.
BUILD_IDENTITY_GIT_TIMEOUT_S: float = 2.0
# The persona's record of bridge starts and their builds: past this size it moves to one `.1` backup (about 600 starts each).
BRIDGE_STARTS_MAX_BYTES: int = 128 * 1024
