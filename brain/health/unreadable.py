"""A saved file whose bytes cannot be read (#838 spec 2.3, 2.4): the one list of what each file is, and the rule.

An I/O fault is not damage: no read moves, resets or overwrites anything. The reads note the path in the question notice
(``brain.health.question_notice``) and :func:`run_unreadable_pass`, run at each bridge start and as part of the maintenance job,
reads it once more. Only if it still cannot be read does the file's class decide:

* ``OFFER``: losing it is losing data. Nothing is put over it without a yes (6.5, build answer B29): a persona's file with a
  valid backup becomes a question in the notice, and only an answer file saying yes replaces it (:func:`answer_requests`). The
  other classes act at a maintenance pass only, never at a start.
* ``RESTORE``, ``CLASS_C`` and ``REBUILD``: the newest valid backup is put over it without asking; with none it is moved aside,
  so that the next read finds it missing and takes its default or rebuilds it. Two files differ (B73):
  ``soul_candidates.jsonl`` with no valid backup is asked about like an ``OFFER`` file and only a yes moves it aside (missing, it
  reads as "no candidates", and memories it protects could be forgotten), and in the place of the attunement backfill's state a
  state that says "done" is written, so that the same history is not counted twice.
* ``RESET`` (files of no persona, in the app's home): removed, no copy kept, app log only.
* ``LEAVE``: the engine's own files (its owner repairs them), the live process records, the tuned judge's pointer and the
  files of its stored checkpoints, a rolled conversation's pointer to the one that follows it, and the pass 2 queue (below).

The tuned judge's entry, listed under its pointer's path, stands for a fault on the pointer, its folder or the checkpoint it
names (3.10): the pass makes the judge's own second look and marks a fault still there as lasting, for the next judge step to
rebuild; a start does neither.

The queues (the pending queue's three files, the outreach queue and the pass 2 queue) are the one exception to "at the
maintenance pass": the write, gate run or drain step that meets the fault moves the file straight into ``damaged_files/``, under
its own name with the date behind it (:func:`move_queue_aside`), and goes on with a fresh one. The queue's own code takes it in
from there once it reads (the pass 2 drain runs its entries from the set-aside file itself); one that still cannot be read
after 14 days is deleted by the clean-up (owner S159).

Beside the replace offer, the notice holds the offers of ``voice.md`` and ``voicecraft.md``, the add-back and the new link key (6.5): the finder
makes each one, and the looks and the answers go through ``OFFERS`` here.

Before a file is moved or a backup put over it, its owner is given the right to read and write it, and one that then reads is
left as it is (B110, ``file_ops.give_owner_access``). What this pass sets aside of a record (``RECORD_FILES``) is never deleted:
it gets the flat name, which the clean-up leaves alone.

A path in no list is left as it is and reported. The lists are 2.4's placements; ``CLASS_C`` is apart from ``RESTORE`` only because
2.4 places them differently. Patterns are relative to the persona folder (to the home for ``HOME_FILES``), ``*`` within one name.

Accepted edge (#838 2.3, P4): a backup is checked by its file kind (JSON parses, every JSON line is an object, a gzip stream
decompresses, TOML parses, text is UTF-8 with no NUL, a blob hashes to its name, a database passes its integrity check), not by
the loader's own validator; a backup of the wrong shape is judged by the next read's heal.

Accepted edges of the replace offer (#838 6.5, P4):

* a single linked file, or a file in a linked folder, is never asked about, and where it would be restored, rebuilt or
  moved aside without asking it is only reported too: nothing is changed through a link (B33; the app makes no such link
  itself). A persona folder or app home that is itself reached through a link is no linked file;
* a file of no persona (the home's) is never on the list: the settings file keeps its own notice and question
  (``brain.tunables``), whose answer comes through the same answer files, and where another home file's kept copy would go is
  not settled;
* the link key's one valid copy is its second file (``identity.sibling_path``, 9.3), never a ``.bakN``, and not one the
  fingerprint record names another key than; a yes writes it back in the key's own write order. That second file and the fingerprint record are reported and never moved: with the record or the
  second copy moved aside while the key is gone, a new key could be made without a yes;
* a database another program only holds is not one that cannot be read.
"""

from __future__ import annotations

import contextlib
import enum
import gzip
import hashlib
import logging
import os
import sqlite3
import zlib
from collections.abc import Sequence
from contextlib import closing
from datetime import UTC, datetime
from fnmatch import fnmatchcase
from pathlib import Path

from brain import dev_constants, tunables
from brain.emotion import vocab_heal_marker
from brain.emotion.vocabulary import VOCABULARY_FILENAME
from brain.health import damage_note, question_notice
from brain.health.anomaly import AnomalyAction, BrainAnomaly, BrainIntegrityError
from brain.health.backup_zip import held_or_full, read_member
from brain.health.blob_repair import name_sha
from brain.health.integrity_retry import DATABASE_FAULTS, TRANSIENT_INTEGRITY_ERROR_SUBSTRINGS
from brain.health.json_io import (
    BadContentError,
    Recovery,
    parse_json_bytes,
    read_json,
    system_error,
)
from brain.health.jsonl_reader import classify_line
from brain.health.report import report_anomaly, report_io_fault, reporting_io_fault
from brain.kindled_link import identity as link_identity
from brain.paths import get_home
from brain.utils import toml_io
from brain.utils.atomic_write import save_bytes_atomic
from brain.utils.damaged_files import link_aside, move_aside, queue_file_of, relative_to_persona
from brain.utils.file_lock import file_lock, locked_within
from brain.utils.file_ops import (
    delete_file,
    give_owner_access,
    is_dangling_link,
    is_link,
    list_dir,
    open_read,
    read_bytes_stat,
    replace_file,
    stat_path,
)
from brain.utils.log_throttle import warn_throttled, without_messages
from brain.utils.sqlite_open import (
    copy_holds_its_table,
    database_copy_path,
    is_lock_error,
    open_copy_source,
    stored_counter,
)
from brain.utils.time import _filename_safe_timestamp, iso_utc, local_display, parse_iso_utc
from brain.works.location import WORKS_DB_FILENAME

logger = logging.getLogger(__name__)


class FileClass(enum.Enum):
    OFFER = "offer"
    RESTORE = "restore"
    CLASS_C = "class_c"
    REBUILD = "rebuild"
    RESET = "reset"
    LEAVE = "leave"


#: The one ``RESTORE`` file that is moved aside only on a yes (B73).
ASKED_WITHOUT_BACKUP = "soul_candidates.jsonl"
#: The attunement backfill's state: with no backup, a state that says "done" takes its place (B73).
BACKFILL_STATE = "attunement/backfill_state.json"
#: The records, at the persona folder's root: what the pass sets aside of one is kept for good (B110).
RECORD_FILES = (
    "forgotten_memories.jsonl",
    "soul_audit.jsonl",
    "soul_audit.*.jsonl.gz",
    "initiate_audit.jsonl",
    "initiate_audit.*.jsonl.gz",
)

#: The first pattern that matches wins. A database in ``REBUILDABLE_DATABASES`` (``damage_note``, the one list) is rebuilt, not
#: offered (2.3, S79), so it is on no list here: a damaged one is put back by the maintenance pass
#: (``db_repair.put_back_rebuildable``), and one that only cannot be read is reported and left. Every other database is ``OFFER``.
PERSONA_FILES: tuple[tuple[FileClass, tuple[str, ...]], ...] = (
    (
        FileClass.LEAVE,
        (
            "state/*.json",  # the emotion engine's: its owner rebuilds them (3.8)
            "state/*.jsonl",
            "state/emotion_changes/*.jsonl",
            "bridge.json",  # live process records: an older copy holds another run's pid, port and token
            "bridge_stop_progress.json",
            "bridge_stop_intent.json",
            "bridge_hard_exit_request.json",
            "command_runs/*.json",
            dev_constants.DAMAGE_NOTE_FILENAME,  # it counts as present while unreadable; only the repair changes it (8.5)
            dev_constants.QUESTION_NOTICE_FILENAME,
            f"{dev_constants.QUESTION_REQUEST_PREFIX}*.json",  # the window's answers, not yet carried out
            # the tuned judge's pointer: moved aside it would read as absent, and the judge clean-ups then delete every
            # stored checkpoint (3.10)
            "models/relevance_judge/current",
            # the files of a stored checkpoint: the judge's folder is one whole, rebuilt by the judge steps (3.10); one file
            # moved or put back on its own would leave a mixed judge
            "models/relevance_judge/*/config.json",
            "models/relevance_judge/*/tokenizer.json",
            "models/relevance_judge/*/tokenizer_config.json",
            "models/relevance_judge/*/modules.json",
            "models/relevance_judge/*/sentence_bert_config.json",
            "models/relevance_judge/*/config_sentence_transformers.json",
            # the link key's second copy and its fingerprint record (9.3): the key's load writes them
            "kindled_link/identity_ed25519.copy.key",
            "kindled_link/identity_fingerprint.json",
            # which conversation follows a rolled one: it has no backup and nothing can rebuild it; moved aside, a client
            # still holding the old id would no longer be sent on
            "active_conversations/*.rolled_to",
            # the pass 2 queue has its own way (2.3): the write or drain step that meets the fault moves it aside at once and the
            # drain runs its entries from there; moved by this pass it would lie where the drain does not look (B73)
            dev_constants.PASS2_QUEUE_FILENAME,
        ),
    ),
    (
        FileClass.OFFER,
        (
            "voice.md",
            "voicecraft.md",
            "draft_space.md",
            "research/*.md",
            "data/works/*.md",
            "persona_config.json",
            "user_preferences.json",
            "heartbeat_config.json",
            "gate_thresholds.json",
            "d_mode.json",
            "persona.toml",
            VOCABULARY_FILENAME,
            "interests.json",
            "creative_dna.json",
            "reflex_arcs.json",
            "arcs.log.jsonl",
            "removed_arcs.jsonl",
            "active_conversations/*.jsonl",
            "archived_conversations/*.jsonl",
            "archived_conversations/*.jsonl.gz",
            "images/*",
            "files/*",
            "memories.db",
            "hebbian.db",
            "crystallizations.db",
            WORKS_DB_FILENAME,
            f"data/{WORKS_DB_FILENAME}",
            dev_constants.KNOWN_NAMES_DB_FILENAME,
            "kindled_link/kindled_link.db",
            "attunement/patterns.db",
            "kindled_link/identity_ed25519.key",
            "self_model_state.json",
            "self_model_audit.json",
            "cadence/self_model_cadence_state.json",
            "self_model_cadence_state.json",
            "consolidation_archive.jsonl",
            "pending_candidates*.jsonl",  # queued memories and writes that nothing can make again
            "pending_writes/*.json",
            dev_constants.OUTREACH_QUEUE_FILENAME,  # the queue of reach-outs not yet reviewed
            "monologue_digest.jsonl",  # the Feed's inner-monologue entries
            "consolidation_quarantine.jsonl",  # the only copy of the candidates the gate set aside
        ),
    ),
    (
        FileClass.RESTORE,
        (
            "felt_time_state.json",
            *RECORD_FILES,
            ASKED_WITHOUT_BACKUP,
            "initiate_d_calls.jsonl",
            "d_calibration.jsonl",
            "source-manifest.json",
        ),
    ),
    (
        FileClass.CLASS_C,
        (
            "dreams.log.jsonl",
            "emotion_growth.log.jsonl",
            dev_constants.HEARTBEAT_LOG_NAME,
            "behavioral_log.jsonl",
            "learned_patterns.jsonl",
            "attunement/learned_patterns.jsonl",
            BACKFILL_STATE,
            "attunement/current_read.json",
            "forgetting_state.json",
            "research_log.json",
            "research_recovery_state.json",
        ),
    ),
    (
        FileClass.REBUILD,
        (
            "arcs_state.json",
            ".last_arc_snapshot.json",
            "heartbeat_state.json",
            "daemon_state.json",
            "reflex_log.json",
            "reflection_state.json",
            "interest_spawn_state.json",
            "presence_state.json",
            "maker_budget.json",
            "maker_charge.json",
            "notes_state.json",
            "notes_budget.json",
            "daily_articulate_budget.json",
            "pronoun_nudge.json",
            dev_constants.REBUILD_NOTICE_FILENAME,
            dev_constants.DB_PAIR_RECORD_FILENAME,
            "connection_matrix_ids.json",
            "*_cadence.json",
            "cadence/*.json",
            "*_repair_state.json",
            "vocab_heal_final.json",
            "bridge_start_backoff.json",
            "*_progress.json",
            "extraction_backfill_state.json",
            "extraction_chunked_since.json",
            "active_conversations/*.cursor",  # only marks of how far the work has come (3.10): it starts anew
            "archived_conversations/*.archived",
            "embedding_backfill_cursor.json",
            "draft_space_review_cursor.json",
            "soul_review_state.json",
            "stream_timeouts.jsonl",
            "tool_invocations.log.jsonl",
            "chat_usage.jsonl",
            "cache_debug.jsonl",
            "extractor_errors.jsonl",
            "extractor_scores.jsonl",
            "attunement_errors.jsonl",
            "attunement_rejections.jsonl",
            "gate_rejections.jsonl",
            "reflex_audit.jsonl",
            "write_audit.jsonl",
            "file_access.jsonl",
            "notes_audit.jsonl",
            "bridge_starts.jsonl",  # which build each bridge start ran (#594)
            dev_constants.RECALL_DIAGNOSTICS_LOG_FILENAME,
            "say_vs_do.jsonl",
            "chat_turns.log.jsonl",
            "reflection_rejections.jsonl",
            "dedup_sweep_report.jsonl",
            "research_recovery_written.jsonl",
            "research_log.pre_recovery.json",
            "self_model_articulate_errors.jsonl",
            "parse_failures.jsonl",
            "active_conversations/poison/*.jsonl",  # copies of turns that stay in the conversation's own files
            "attunement/*.json",
            "attunement/*.jsonl",
            "kindled_link/*.json",
            "kindled_link/*.jsonl",
            "trees/*.json",
        ),
    ),
)

#: ``app_config.json`` is on no list, a named exception (B33): only the app window reads it, so this pass never sees it. The
#: window logs a failed read and goes on with its defaults.
HOME_FILES: tuple[tuple[FileClass, tuple[str, ...]], ...] = (
    (FileClass.LEAVE, (dev_constants.QUESTION_NOTICE_FILENAME,)),
    (FileClass.OFFER, ("tunables.toml", "tunables.json")),
    (
        FileClass.RESET,
        (
            "files/protected_identities.json",
            "brain-overlay/current.json",
            "brain-overlay/*/stamp.json",
            "usage/background_calls.json",
            "tunables.notice.json",
        ),
    ),
)


def classify(relative: str, *, home: bool = False) -> FileClass | None:
    """The class of the saved file at ``relative`` (a posix path inside the persona folder, or inside the home with ``home``);
    None when it is in no list."""
    parts = relative.split("/")
    for file_class, patterns in HOME_FILES if home else PERSONA_FILES:
        for pattern in patterns:
            wanted = pattern.split("/")
            if len(wanted) == len(parts) and all(fnmatchcase(part, want) for part, want in zip(parts, wanted, strict=True)):
                return file_class
    return None


# ``brain.chat.voice`` and ``brain.recovery.engine`` are imported at the call: they load the chat engine, the tools and the
# emotion engine, which import the memory queues, which import this module.
def _look_add_back(persona_dir: Path, name: str, entry: dict) -> str | None:
    from brain.recovery import engine as recovery

    return recovery.look_add_back(persona_dir, name, entry)


def _add_back(persona_dir: Path, name: str) -> str:
    from brain.recovery import engine as recovery

    return recovery.add_back(persona_dir, name)


def _look_voice(persona_dir: Path, name: str, entry: dict) -> str | None:
    from brain.chat import voice

    return voice.look_offer(persona_dir, name, entry)


def _accept_voice(persona_dir: Path, name: str) -> str:
    from brain.chat import voice

    return voice.accept_offer(persona_dir, name)


#: Per offer: (look, accept). ``look(persona_dir, name, entry)`` gives the window's words while the problem lasts, else None;
#: ``accept(persona_dir, name)`` carries a yes out, gives the words to tell the user ("" for none) and raises when it cannot.
OFFERS = {
    question_notice.VOICE: (_look_voice, _accept_voice),
    question_notice.ADD_BACK: (_look_add_back, _add_back),
    question_notice.NEW_KEY: (link_identity.look_new_key, link_identity.accept_new_key),
}


def _look_at_offers(persona_dir: Path) -> None:
    """Drop each offer whose problem is gone and bring the others' words up to date; the same for the notice about a link whose
    target is gone.

    Accepted edge (#838 B73, P4): an entry of a question that this code does not know (only an unreleased build of #838 wrote
    one) is left as it is. It asks nothing, and it keeps its file from being offered or listed until the notice is removed."""
    try:
        files = question_notice.read(persona_dir)["files"]
    except (OSError, ValueError) as exc:  # json-io: ok -- #838 spec 6.5: an unreadable notice is read again at the next look
        logger.warning("the question notice of %s cannot be read (%s)", persona_dir, exc)
        return
    for name, entry in files.items():
        if entry.get("question") == question_notice.LINKED:  # the notice about a link whose target is gone (B75)
            path = (get_home() if name == tunables.FILE_NAME else persona_dir) / name
            try:
                question_notice.tell_while_linked(persona_dir, name, is_dangling_link(path))
            except Exception:  # one notice must not stop the look; it stays for the next
                logger.error("%s could not be looked at", path, exc_info=without_messages())
        if entry.get("question") not in OFFERS:
            continue
        try:
            why = OFFERS[entry["question"]][0](persona_dir, name, entry)
            if why == entry.get("why"):
                continue

            def change(data: dict, name: str = name, why: str | None = why) -> None:
                if why is None:
                    data["files"].pop(name, None)
                elif name in data["files"]:
                    data["files"][name]["why"] = why

            question_notice.update(persona_dir, change)
        except Exception:  # one offer must not stop the look at the others; it stays for the next
            logger.error("the offer about %s could not be looked at", name, exc_info=without_messages())


def run_unreadable_pass(persona_dir: Path, *, at_start: bool = False) -> list[Path]:
    """One look: carry out the waiting answers, then read each noted file of ``persona_dir`` (and of the home) once more. A file
    that reads again or is gone leaves its notice; the data-loss files that still cannot be read are returned. At a start
    (``at_start``) every "no" is asked again, and no file is touched without a yes. One file's failure never stops the rest.
    """
    persona_dir = Path(persona_dir)
    try:
        failed = answer_requests(persona_dir, at_start=at_start)
    except Exception:  # an answer that cannot be carried out must not stop the look
        logger.error("the answers of %s could not be carried out", persona_dir, exc_info=without_messages())
        failed = set()
    if at_start:
        try:
            _ask_again(persona_dir, failed)
        except (OSError, ValueError) as exc:  # json-io: ok -- #838 spec 6.5: an unreadable notice must not stop the look
            logger.warning("the question notice of %s cannot be read (%s)", persona_dir, exc)
    try:
        tunables.look_at_question(at_start=at_start and tunables.FILE_NAME not in failed)
    except Exception:  # the settings file's notice must not stop the look at the others
        logger.error("the look at the settings file's notice failed", exc_info=without_messages())
    _look_at_offers(persona_dir)
    offers: list[Path] = []
    for path in question_notice.noted(persona_dir):
        try:
            if _handle(persona_dir, path, at_start):
                offers.append(path)
        except Exception as exc:  # one file must not stop the pass for the others
            logger.error("unreadable pass: %s", path, exc_info=without_messages())
            _report(persona_dir, path, exc)
    return offers


def start_look(persona_dir: Path, *, marked_within_s: float | None = None) -> bool:
    """The look of a bridge start, before anything reads the kindled's files or opens a store; True when it was made. With
    ``marked_within_s`` (the bridge a start command starts) a mark that command left within that time means it has looked
    already: the two make one look. Never raises: a start goes on."""
    persona_dir = Path(persona_dir)
    try:
        if marked_within_s is not None and _take_mark(persona_dir, marked_within_s):
            return False
        run_unreadable_pass(persona_dir, at_start=True)
    except Exception:  # noqa: BLE001 - a look never stops a start
        logger.error("the look at the question notice failed for %s", persona_dir, exc_info=without_messages())
        return False
    return True


def mark_looked(persona_dir: Path) -> None:
    """Left by a start command just before it starts the bridge, after its own look. Never raises.

    Accepted edge (#838 6.5, P4): a start whose bridge never comes leaves the mark, and a bridge started another way within the
    readiness window skips its look once."""
    try:
        question_notice.update(Path(persona_dir), lambda data: data.__setitem__("looked_at", iso_utc(datetime.now(UTC))))
    except (OSError, ValueError) as exc:
        logger.warning("could not mark the look of %s (%s)", persona_dir, exc)


def _take_mark(persona_dir: Path, within_s: float) -> bool:
    stamps: list[object] = []
    try:  # an unreadable notice holds no mark: the look is made
        question_notice.update(persona_dir, lambda data: stamps.append(data.pop("looked_at", None)))
        age = (datetime.now(UTC) - parse_iso_utc(str(stamps[0]))).total_seconds()
    except (OSError, ValueError):
        return False
    return 0 <= age <= within_s


def _ask_again(persona_dir: Path, failed: set[str]) -> None:
    """At a start every "no" becomes a question again, except one a yes of this start could not settle."""

    def change(data: dict) -> None:
        for name, entry in data["files"].items():
            if entry.get("state") == question_notice.NO and name not in failed:
                entry["state"] = question_notice.ASK

    question_notice.update(persona_dir, change)


def answer_requests(persona_dir: Path, *, at_start: bool = False) -> set[str]:
    """Carry out the waiting answers (spec 6.5); the files a yes could not settle are returned. Only a file the notice asks about
    ("ask"), with the question the answer names, is acted on; the settings file by its own notice, first. A yes to an offer is
    carried out by ``OFFERS``. A yes to a replacement reads each file once more and leaves one that reads; the others are
    replaced by the newest valid backup (the soul list, which has none, is moved aside), the databases last, through the damage
    note (at a start the start itself then finds it; a running bridge stops).
    An answer file is deleted only after it was carried out, so one an app was killed in the middle of is carried out again.
    """
    persona_dir = Path(persona_dir)
    waiting = question_notice.requests(persona_dir)
    if not waiting:
        return set()
    answers: dict[str, tuple[str, str]] = {}  # name -> (question, answer)
    closed: set[str] = set()
    for _path, request in waiting:
        for name in (n for n in request["files"] if isinstance(n, str)):
            if request["answer"] == "close":
                closed.add(name)
            else:
                answers[name] = (request["question"], request["answer"])
    failed: set[str] = set()
    settings = answers.pop(tunables.FILE_NAME, None)
    if settings is not None:
        if not _answer_settings(persona_dir, settings[1]):
            failed.add(tunables.FILE_NAME)
        for path, request in waiting:  # carried out: it must not run again, on a later question, without a new press
            if request["answer"] != "close" and request["files"] == [tunables.FILE_NAME]:
                delete_file(path)
    listed = question_notice.read(persona_dir)["files"]
    answers = {
        name: (question, answer)
        for name, (question, answer) in answers.items()
        if listed.get(name, {}).get("state") == question_notice.ASK
        and listed[name].get("question", question_notice.REPLACE) == question
    }
    refused = {name for name, (_question, answer) in answers.items() if answer == "no"}

    def settle(data: dict) -> None:
        for name in refused:
            if name in data["files"]:
                data["files"][name]["state"] = question_notice.NO
        data["info"] = [entry for entry in data["info"] if entry.get("file") not in closed]
        for name in closed:  # the notice about a gone link stays closed until the next start, as after a "no"
            if data["files"].get(name, {}).get("question") == question_notice.LINKED:
                data["files"][name]["state"] = question_notice.NO

    question_notice.update(persona_dir, settle)
    for name in sorted(refused):
        _record_answer(persona_dir, answers[name][0], name, "no")

    wanted = {name: question for name, (question, answer) in answers.items() if answer == "yes"}
    for name in sorted(n for n, question in wanted.items() if question in OFFERS):
        try:
            words = OFFERS[wanted[name]][1](persona_dir, name)
        except Exception as exc:  # one offer must not hold the other answers
            logger.error("the yes about %s could not be carried out", name, exc_info=without_messages())
            _could_not(persona_dir, name, _offer_failed(persona_dir, wanted[name], name, exc))
            failed.add(name)
        else:
            # an add-back question takes further folders while the app runs: one that now names a folder which this yes did not
            # read stays and is asked again (#838 B83)
            read = set(listed[name].get("folders") or [name])

            def done(data: dict, name: str = name, read: set = read) -> None:
                if set(data["files"].get(name, {}).get("folders") or [name]) <= read:
                    data["files"].pop(name, None)

            question_notice.update(persona_dir, done)
            if words:
                question_notice.add_info(persona_dir, name, words, repaired=True)
        _record_answer(persona_dir, wanted[name], name, "yes")

    databases: list[str] = []
    for name in sorted(
        n
        for n, question in wanted.items()
        if question == question_notice.REPLACE and (classify(n) is FileClass.OFFER or n == ASKED_WITHOUT_BACKUP)
    ):
        path = persona_dir / name
        if name.endswith(".db"):
            databases.append(name)
            continue
        try:
            why = _restore(persona_dir, path, classify(name), wait=True)
        except Exception as exc:  # one file must not hold the other answers, or be asked about for ever
            logger.error("the replacement of %s failed", path, exc_info=without_messages())
            why = _not_replaced(system_error(exc, path))
        if why is not None:
            _could_not(persona_dir, name, f"{path}: {why}")
            failed.add(name)
        _record_answer(persona_dir, question_notice.REPLACE, name, "yes")
    stop = _note_databases(persona_dir, databases, failed)
    try:
        for path, _request in waiting:
            delete_file(path)
    finally:  # the note is written: an answer that cannot be deleted must not keep the app from stopping
        if stop and not at_start:
            from brain.bridge import stop_everything

            stop_everything.stop_for_damage(persona_dir, stop, "replace offer")  # does not return when this is the bridge
    return failed


def _answer_settings(persona_dir: Path, answer: str) -> bool:
    """The answer to the settings file's own question (6.5, 10.1), given in ``persona_dir``, which keeps the damaged file and
    is told what was done; False when a yes could not settle it. Rows for a file of no persona go to the app log (6.2)."""
    try:
        if not tunables.question_open():
            return True
        logger.warning("the user answered %s about %s", answer, tunables.FILE_NAME)
        if answer == "no":
            tunables.refuse_question()
            return True
        # a start's look runs before the bridge imports them, and the repair judges lines and types by the registered names
        from brain.bridge.server import _import_setting_modules

        _import_setting_modules()
        settled, words = tunables.repair_on_yes(persona_dir)
    except Exception as exc:  # the other answers and the look go on
        logger.error("the answer about %s could not be carried out", tunables.FILE_NAME, exc_info=without_messages())
        why = system_error(exc, get_home() / tunables.FILE_NAME)
        settled, words = False, (
            f"Your settings file could not be repaired: {why}.{tunables.by_hand_words()} The app will ask again the next "
            "time it starts."
        )
    try:
        if not settled:
            # Accepted edge (#838 6.5, P4): a yes that met only a passing fault (a busy lock, a write that failed) is a "no" too,
            # so the question comes back at the next start.
            tunables.refuse_question()
            _could_not(persona_dir, tunables.FILE_NAME, words)
        elif words:
            # Accepted edge (#838 B38): stopped between the repair above and this notice, the notice is lost; the log row
            # and the kept copy tell of it.
            question_notice.add_info(persona_dir, tunables.FILE_NAME, words, repaired=True)
    except (OSError, ValueError) as exc:  # json-io: ok -- #838 spec 6.5: the repair stands, the app log says what happened
        logger.warning("could not tell the user about %s: %s (%s)", tunables.FILE_NAME, words, exc)
    return settled


def _gave_owner_access(path: Path) -> bool:
    """``file_ops.give_owner_access`` on a file that does not read, with its log line (#838 B110)."""
    if not give_owner_access(path):
        return False
    logger.warning("%s could not be read, so its owner was given the right to read and write it", path)
    return True


def _note_databases(persona_dir: Path, names: list[str], failed: set[str]) -> list[str]:
    """Write the damage note for the databases a yes was given for; the databases it names (empty: none). One that reads again is
    left, one with no valid copy could not be settled. The note is the durable record of the yes: once it is written the entries
    go, before the app is stopped."""
    wanted: dict[str, list[str]] = {}
    for name in names:
        path = persona_dir / name
        fault = read_fault(path)
        if fault is not None and _gave_owner_access(path):  # before the copy is put in (#838 B110)
            fault = read_fault(path)
        if fault is None:
            question_notice.forget(path, persona_dir)
        elif _database_copies_ok(persona_dir, damage_note.databases_to_note(name)):
            wanted[name] = damage_note.databases_to_note(name)
        else:
            _could_not(
                persona_dir,
                name,
                f"{path}: This file cannot be read and no usable backup can be put in its place, so nothing was changed. "
                "Check the disk and the folder's permissions. If that does not help, report it on the project's GitHub page.",
            )
            failed.add(name)
        _record_answer(persona_dir, question_notice.REPLACE, name, "yes")
    noted = sorted({database for group in wanted.values() for database in group})
    if not noted:
        return []
    try:
        if not damage_note.write_note_once(persona_dir, noted, "replace offer"):
            # a note was there already: only the databases it names are repaired by it
            covered = set(damage_note.noted_databases(persona_dir))
            for name in [n for n, group in wanted.items() if not set(group) <= covered]:
                _could_not(
                    persona_dir,
                    name,
                    f"{persona_dir / name}: Another database is being repaired, so this one was left as it is. The app will "
                    "ask again the next time it starts.",
                )
                failed.add(name)
                del wanted[name]
            noted = sorted({database for group in wanted.values() for database in group})
    except (OSError, ValueError) as exc:
        for name in wanted:
            _could_not(
                persona_dir,
                name,
                f"{persona_dir / name}: The repair could not be started: {system_error(exc)}. Free up disk space or check the "
                "folder's permissions. If the file still cannot be read, the app will ask again the next time it starts.",
            )
            failed.add(name)
        return []
    for database in noted:
        question_notice.forget(persona_dir / database, persona_dir)
    return noted


def _could_not(persona_dir: Path, name: str, why: str) -> None:
    """A yes that could not settle its file counts as "no", and an information entry says what failed and why."""

    def change(data: dict) -> None:
        if name in data["files"]:
            data["files"][name]["state"] = question_notice.NO

    question_notice.update(persona_dir, change)
    question_notice.add_info(persona_dir, name, why)


def _record_answer(persona_dir: Path, question: str, name: str, answer: str) -> None:
    question_notice.record(persona_dir, question, name, "answered", f"you answered {answer}")


def _offer_failed(persona_dir: Path, question: str, name: str, exc: Exception) -> str:
    """The box for a yes to an offer that could not be carried out. An add-back is listed under a kept-aside folder, and no
    file stands in front of it or of a new key."""
    # here, not at the top, as for the offers: the engine loads modules that import this one
    from brain.recovery.engine import PartlyAddedBack

    if isinstance(exc, PartlyAddedBack):
        return str(exc)
    error = system_error(exc, persona_dir / name)
    if question == question_notice.ADD_BACK:
        return (
            f"Your yes to adding memories back could not be carried out: {error}. The app will ask again the next time it "
            "starts."
        )
    if question == question_notice.NEW_KEY:
        return f"Your yes to making a new key could not be carried out: {error}. The app will ask again the next time it starts."
    return (
        f"{persona_dir / name}: Your yes could not be carried out: {error}. If the file still cannot be read, the app will ask "
        "again the next time it starts."
    )


def _not_replaced(error: object) -> str:
    return f"The file could not be replaced: {error}. If it still cannot be read, the app will ask again the next time it starts."


def _backup_line(persona_dir: Path, name: str) -> str:
    """The line of ``name`` in the window's list: its path and from when the backup is that a yes puts in its place, and a
    newer one that cannot be used. "" when the backup has no date to name (a zip member), or cannot be looked at."""
    path = persona_dir / name
    try:
        if name.endswith(".db"):
            record = read_json(
                persona_dir / dev_constants.DB_PAIR_RECORD_FILENAME,
                default=dict,
                recover=Recovery.HEAL,
                expect=dict,
                persona_dir=persona_dir,
            )
            entry = record.get(name)
            if isinstance(entry, dict) and entry.get("copied_at"):
                return f"{path}. Backup from {local_display(str(entry['copied_at']))}."
            copy = stat_path(database_copy_path(path))
            return "" if copy is None else f"{path}. Backup from {_time_of(copy.mtime_ns)}."
        chain = [path.with_name(f"{path.name}.bak{i}") for i in range(1, dev_constants.BACKUP_COPIES + 1)]
        chain.append(persona_dir / dev_constants.BACKUPS_DIRNAME / name)
        newer = ""
        for copy in chain:
            found = stat_path(copy)
            if found is None:
                continue
            if _valid(path, read_bytes_stat(copy)[0]):
                return f"{path}. Backup from {_time_of(found.mtime_ns)}.{newer}"
            newer = newer or f" The newer one from {_time_of(found.mtime_ns)} cannot be used."
    except (OSError, ValueError) as exc:  # json-io: ok -- #838 spec 6.5: the box then names the file alone
        logger.warning("the backup of %s cannot be looked at for its date (%s)", path, exc)
    return ""


def _time_of(mtime_ns: int) -> str:
    return local_display(iso_utc(datetime.fromtimestamp(mtime_ns / 1e9, UTC)))


def _set_question(persona_dir: Path, name: str, askable: bool) -> None:
    """Make the listed file a question (``askable``) or take the question back; a "no" stays."""
    made: list[str] = []
    line = _backup_line(persona_dir, name) if askable else ""

    def change(data: dict) -> None:
        entry = data["files"].get(name)
        if entry is None or entry.get("state") == question_notice.NO:
            return
        state = question_notice.ASK if askable else question_notice.FOUND_ONCE
        if askable and entry.get("state") != state:
            made.append(name)
        entry["state"] = state
        if line:
            entry["why"] = line

    question_notice.update(persona_dir, change)
    if made:
        question_notice.record(persona_dir, question_notice.REPLACE, name, "offered", "you were asked to replace it")


def _has_backup(persona_dir: Path, path: Path, relative: str) -> bool | None:
    """Whether a valid backup is there; None when that cannot be told (a backup that cannot be read)."""
    if path.name.endswith(".db"):
        return _database_copies_ok(persona_dir, damage_note.databases_to_note(relative))
    try:
        return _newest_valid_backup(persona_dir, path) is not None
    except OSError as exc:
        _report(persona_dir, path, exc)
        return None


def _database_copies_ok(persona_dir: Path, names: list[str]) -> bool:
    """Whether each of ``names`` has a verified copy a restore could go back to (spec 6.5, 8.3): it passes the integrity check
    and holds its table, and for the pair the pair record's size and counter match both copies. The replace offer asks, so does the mend of a
    short index of the live pair (8.7), and the hourly job before it removes an older copy for want of room (#838 B99). The
    copies are opened read-only and immutable, which needs no room on the disk. Accepted edge (P4): a copy whose only fault is a short index counts as none here,
    although the repair, which mends its temp, could use it (a disk that damaged the copy after it was checked)."""
    record: dict = {}
    try:
        if len(names) > 1:
            record = read_json(
                persona_dir / dev_constants.DB_PAIR_RECORD_FILENAME,
                default=dict,
                recover=Recovery.HEAL,
                expect=dict,
                persona_dir=persona_dir,
            )
        for name in names:
            copy = database_copy_path(persona_dir / name)
            found = stat_path(copy)
            if found is None:
                return False
            # the plain check: the copy passed the full one when it was taken, and this look must need no room (#838 B100)
            if not copy_holds_its_table(copy, name, "&immutable=1", full=False):
                logger.warning("a copy of %s cannot be used (%s is damaged or does not hold its table)", names, name)
                return False
            if len(names) > 1:
                entry = record.get(name)
                if not isinstance(entry, dict) or (entry.get("size"), entry.get("counter")) != (found.size, stored_counter(copy, "&immutable=1")):
                    return False
    except (*DATABASE_FAULTS, OSError, BrainIntegrityError) as exc:  # json-io: ok -- #838 spec 6.5: no usable copy, so no question
        logger.warning("a copy of %s cannot be used (%s)", names, exc)
        return False
    return True


def _handle(persona_dir: Path, path: Path, at_start: bool) -> bool:
    """Apply the rule to one noted path; True when it is a data-loss file that still cannot be read."""
    # here, not at the top: judge_lora reads its files through this module
    from brain.memory import judge_lora

    # the judge's entry, as it is spelled (a linked folder resolves elsewhere), and ahead of the reads below: the fault may lie
    # on the checkpoint while the pointer reads
    if path == judge_lora.pointer_file(judge_lora.champion_dir(persona_dir)):
        if not at_start:  # the look at a start marks nothing, and reads no checkpoint
            judge_lora.second_look(persona_dir)
        return False
    home = linked = False
    try:
        relative = relative_to_persona(persona_dir, path).as_posix()
    except ValueError:
        # Through a folder linked elsewhere: classed as spelled, never changed (so a rebuildable file there is left too).
        if path.is_relative_to(persona_dir):
            relative, linked = path.relative_to(persona_dir).as_posix(), True
        else:
            try:
                relative = relative_to_persona(get_home(), path).as_posix()
            except ValueError:
                return False  # another persona folder's, or outside every known root
            home = True
    file_class = classify(relative, home=home)
    if home and file_class is None:
        return False  # one this pass does not know: left noted
    # A database the damage note names is the repair's, not a question (B29).
    if not home and relative.endswith(".db"):
        try:
            noted = damage_note.note_exists(persona_dir)
        except OSError:  # it cannot be told (8.5): the database is looked at as any other
            noted = False
        if noted and relative in (damage_note.noted_databases(persona_dir) or [relative]):
            question_notice.forget(path, persona_dir)
            return False
    if not path.is_symlink():
        fault = read_fault(path)
        if fault is None:
            question_notice.forget(path, persona_dir)
            return False
    else:
        fault = OSError(f"{path} is a link; it is not followed or replaced")  # reported, never touched
        if path.exists() and read_fault(path) is None:
            question_notice.forget(path, persona_dir)
            return False
    if not home and (file_class is FileClass.OFFER or relative == ASKED_WITHOUT_BACKUP):
        # offered: asked when there is a valid backup to put over it; the soul list: asked when there is none
        wanted = file_class is FileClass.OFFER
        askable = not linked and not is_link(path) and _has_backup(persona_dir, path, relative) is wanted
        _set_question(persona_dir, relative, askable)
    if file_class in (None, FileClass.LEAVE, FileClass.OFFER) or path.is_symlink() or linked:
        _report(persona_dir, path, fault)
        return file_class is FileClass.OFFER
    if at_start:
        return False
    if file_class is FileClass.RESET:
        _reset(path)
    else:
        _restore(persona_dir, path, file_class)
    return False


def _database_fault(path: Path) -> OSError | None:
    """:func:`read_fault` of a database, through SQLite's own read-only connection: closing a plain handle on a database this
    process has open would drop SQLite's locks on it. The errors counted are ``integrity_retry``'s I/O ones; any other means
    the bytes were read, and damage is not this pass's."""
    try:
        with closing(open_copy_source(path)) as conn:
            conn.execute("PRAGMA quick_check").fetchall()
    except sqlite3.OperationalError as exc:
        if not is_lock_error(exc) and any(marker in str(exc).lower() for marker in TRANSIENT_INTEGRITY_ERROR_SUBSTRINGS):
            return OSError(str(exc))
    except DATABASE_FAULTS:
        return None
    return None


def read_fault(path: Path) -> OSError | None:
    """One read of the whole file: None when it reads, or it is gone or not a file; else the error."""
    try:
        found = stat_path(path)
        if found is None or not found.is_file:
            return None
        if path.name.endswith(".db"):
            # an empty one has nothing to read, and a connect would delete a -wal beside it (#838 build answer B14)
            return _database_fault(path) if found.size else None
        with open_read(path) as stream:
            while stream.read(1 << 20):
                pass
    except FileNotFoundError:
        return None
    except OSError as exc:
        return exc
    return None


def database_is_held(path: Path, exc: BaseException) -> bool:
    """Whether ``exc``, met on the database ``path``, says that another program holds it. Windows gives a held file to SQLite
    as "cannot open" or a disk error, so for those the file is read plainly and asked about."""
    if isinstance(exc, OSError):
        return held_or_full(path, exc)
    cause = exc.__cause__ if isinstance(exc, BrainIntegrityError) else exc
    if cause is None:
        return False
    if is_lock_error(cause):
        return True
    code = getattr(cause, "sqlite_errorcode", None)
    if not isinstance(code, int) or code & 0xFF not in (sqlite3.SQLITE_CANTOPEN, sqlite3.SQLITE_IOERR):
        return False
    fault = read_fault(path)
    if fault is not None and held_or_full(path, fault):
        return True
    if os.name != "nt":
        return False  # a plain handle, closed, would drop this process's POSIX locks (`_database_fault`)
    # `read_fault` asks a database through SQLite, whose error does not say that the file is held: on Windows open it plainly.
    # The open alone, with no read: a failing disk's read error can look like a held file there (`held_or_full`), and a damaged
    # database taken for held is never restored. A program that locks only a byte range is not told as holding it.
    try:
        with open_read(path):
            pass
    except OSError as plain:
        return held_or_full(path, plain)
    return False


def _report(persona_dir: Path, path: Path, exc: BaseException) -> None:
    """One throttled alarm-log row for a persona's file (6.1); the app log for a file of no persona."""
    try:
        if not path.is_relative_to(persona_dir):
            relative_to_persona(persona_dir, path)
    except ValueError:
        warn_throttled(logger, f"unreadable:{path}", "%s cannot be read (%s)", path, exc, exc_info=False)
        return
    report_io_fault(persona_dir, path, exc)


def _newest_valid_backup(persona_dir: Path, path: Path) -> tuple[bytes, AnomalyAction, int] | None:
    """(bytes, the action that names the copy, its mode) of the newest copy of ``path`` that reads and passes its kind's check:
    ``.bak1``.. then the daily copy (7.7), then for a conversation file or an upload its member of the backup zip (7.8, 7.9).
    None when there is none. A copy that is there and cannot be read RAISES: an older copy must not stand in for it, and the file
    must not be taken for one with no backup."""
    chain: list[tuple[Path, AnomalyAction]] = [
        (path.with_name(f"{path.name}.bak{i}"), f"restored_from_bak{i}")  # type: ignore[misc]
        for i in range(1, dev_constants.BACKUP_COPIES + 1)
    ]
    try:
        relative: Path | None = relative_to_persona(persona_dir, path)
    except ValueError:
        relative = None  # a file of no persona (the home's ``tunables.toml``) has no daily copy
    else:
        chain.append((persona_dir / dev_constants.BACKUPS_DIRNAME / relative, "restored_from_copy"))
    if path.suffix == ".key":  # the link key: its second copy is the only one (9.3)
        chain = [(link_identity.sibling_path(path), "restored_from_copy")]
    for copy, action in chain:
        found = stat_path(copy)
        if found is None:
            continue
        data, _sig = read_bytes_stat(copy)
        if _valid(path, data):
            return data, action, found.mode
    # only a file directly in such a folder is in its zip (not the poison folder below the conversations)
    zip_name = None if relative is None or len(relative.parts) != 2 else _ZIPS.get(relative.parts[0])
    if zip_name is None:
        return None
    data = read_member(
        persona_dir / dev_constants.BACKUPS_DIRNAME / zip_name, relative.as_posix(), check=lambda member: _valid(path, member)
    )
    found = stat_path(path)
    return None if data is None or found is None else (data, "restored_from_copy", found.mode)


#: The backup zip that holds the copies of the files of a folder (7.8, 7.9).
_ZIPS = {
    "active_conversations": dev_constants.CONVERSATIONS_BACKUP_ZIP,
    "archived_conversations": dev_constants.CONVERSATIONS_BACKUP_ZIP,
    "images": dev_constants.UPLOADS_BACKUP_ZIP,
    "files": dev_constants.UPLOADS_BACKUP_ZIP,
}


def _valid(path: Path, data: bytes) -> bool:
    """Whether ``data`` is a valid copy of the file ``path`` (spec 2.2). An empty copy, or a kind with no check here, is not."""
    if not data:
        return False
    name = path.name
    if _ZIPS.get(path.parent.name) == dev_constants.UPLOADS_BACKUP_ZIP:  # an upload is named by its content
        return hashlib.sha256(data).hexdigest() == name_sha(path)
    try:
        if name.endswith(".key"):
            link_identity.check_key(data)
            return link_identity.matches_record(path, data)  # 32 bytes of the right length may still be another key
        if name.endswith(".md"):
            return "\x00" not in data.decode("utf-8")
        if name.endswith(".gz"):
            data, name = gzip.decompress(data), name[: -len(".gz")]
        if name.endswith(".jsonl"):
            lines = data.decode("utf-8-sig", "surrogateescape").split("\n")
            return all(classify_line(line).kind is None for line in lines)
        if name.endswith(".json"):
            parse_json_bytes(data)
            return True
        if name.endswith(".toml"):
            return toml_io.result_from_bytes(data, Path(name)).outcome == "ok"
    except (BadContentError, OSError, EOFError, zlib.error, UnicodeDecodeError):
        return False
    return False


def _restore(persona_dir: Path, path: Path, file_class: FileClass, *, wait: bool = False) -> str | None:
    """RESTORE, CLASS_C, REBUILD, and on a yes OFFER and the soul list. Under the locks the file's writers take (``<name>.lock``
    for an appender, then ``<name>.heal.lock`` for a whole-file save). Without ``wait`` a busy file is left for the next pass; with
    it (a yes) the locks are waited for a bounded time (a stuck holder must not hang a start) and ``LockTimeoutError`` is raised. The file is read
    once more inside the locks, and its stat key is checked again just before anything changes. The reason when nothing could be
    put over it."""
    heal = path.with_name(path.name + ".heal")
    if wait:
        bound = dev_constants.SETTINGS_FILE_LOCK_WAIT_S  # the bound a bridge start already waits for a settings lock
        with locked_within(path, bound), locked_within(heal, bound):
            done = _replace(persona_dir, path, file_class, yes=True)
    else:
        with file_lock(path, blocking=False) as appends:
            if not appends:
                return None
            with file_lock(heal, blocking=False) as saves:
                if not saves:
                    return None
                done = _replace(persona_dir, path, file_class)
    if done == _CHANGED:
        return (
            "The file changed while the app was replacing it, so the app left it as it is. If it still cannot be read, the app "
            "will ask again the next time it starts."
        )
    if done is None:
        return None
    # Outside the locks: the alarm log may be the very file, and its append takes that lock.
    action, kept, fault = done
    if action is None:
        _report(persona_dir, path, fault)
        return _not_replaced(system_error(fault, path))
    question_notice.forget(path, persona_dir)
    report_anomaly(
        persona_dir,
        BrainAnomaly(
            timestamp=datetime.now(UTC),
            file=path.name,
            kind="io_fault",
            action=action,
            quarantine_path=relative_to_persona(persona_dir, kept).as_posix(),
            likely_cause="unknown",
            detail=str(system_error(fault, path)),
        ),
    )
    return None


_CHANGED = "changed"


def _replace(
    persona_dir: Path, path: Path, file_class: FileClass, *, yes: bool = False
) -> tuple[AnomalyAction | None, Path, OSError] | str | None:
    """The change itself, locks held. None: the file reads again, so nothing is done. ``_CHANGED``: it changed meanwhile, so
    nothing is done. A None action: nothing could be put over it, the live file is as it was."""
    before = stat_path(path)
    fault = read_fault(path)
    if fault is not None and _gave_owner_access(path):
        before, fault = stat_path(path), read_fault(path)  # ``before.mode`` is what a put-over may carry
    if before is None or fault is None:
        question_notice.forget(path, persona_dir)
        return None
    asked = path.name == ASKED_WITHOUT_BACKUP
    if asked and is_link(path):  # it may have become a link after a yes was given: nothing is changed through a link
        return None, path, OSError(f"{path} is a link; it is not followed or replaced")
    kept, replaced = None, False
    try:
        backup = _newest_valid_backup(persona_dir, path)
        if backup is None and path == persona_dir / BACKFILL_STATE:
            backup = _backfill_done(persona_dir, before.mode)
        if backup is None and (file_class is FileClass.OFFER or (asked and not yes)):
            return None, path, fault
        stamp = _filename_safe_timestamp(datetime.now(UTC))
        if _changed(path, before.key):
            return _CHANGED
        record = path.parent == persona_dir and any(fnmatchcase(path.name, pattern) for pattern in RECORD_FILES)
        if backup is None:
            return "reset_to_default", move_aside(path, persona_dir, stamp, flat=record), fault
        data, action, mode = backup
        kept = link_aside(path, persona_dir, stamp, flat=record)  # the unreadable bytes stay, the live path is never absent
        if _changed(path, before.key):
            return _CHANGED
        if path.name == VOCABULARY_FILENAME:
            # An older copy may lack names her memories use: the next store-carrying load heals again. Cleared BEFORE the
            # copy goes over the file, so a kill between the two cannot leave the older file behind a set marker.
            vocab_heal_marker.clear(path)
        if path.suffix == ".key":
            link_identity.write_key(path, data)  # the key's own write order, under the lock held here (6.5 item 6)
        else:
            save_bytes_atomic(path, data, mode=mode)
        replaced = True
    except OSError as exc:
        return None, path, exc
    finally:
        if kept is not None and not replaced:
            delete_file(kept)  # nothing was put over the file: a kept name per failed pass would only pile up
    return action, kept, fault


def _backfill_done(persona_dir: Path, mode: int) -> tuple[bytes, AnomalyAction, int] | None:
    """What takes the place of an unreadable backfill state with no valid backup (B73): a state that says "done", so that a new
    pass does not count what was learned a second time. None when nothing was learned yet: then the file is moved aside like any
    other and the backfill starts anew.

    While the learned patterns cannot be read either it cannot be told: the read raises, so the state stays where it is until a
    later pass, by which the patterns have been restored or moved aside.

    Accepted edges (#838 B73, P4): an unfinished pass is not gone on with, and a supplementary pass for newer categories does not
    run."""
    # at the call: it imports json_io, which imports this module
    from brain.attunement import backfill

    data = backfill.done_state_if_learned(persona_dir)
    return None if data is None else (data, "reset_to_default", mode)


def _changed(path: Path, key: tuple[int, int, int]) -> bool:
    found = stat_path(path)
    return found is None or found.key != key


def _reset(path: Path) -> None:
    """A file of no persona: removed under its writers' lock, so the next read takes its default. No copy is kept (5.1)."""
    with file_lock(path, blocking=False) as held:
        if not held or read_fault(path) is None:
            return
        delete_file(path)
    logger.warning("%s could not be read and was reset to its default", path)
    question_notice.forget(path)


def queue_leftovers(live: Path) -> list[Path]:
    """The files moved into ``damaged_files/`` from the queue file ``live``, oldest date first. Only ``damaged_files/`` itself
    is listed. When it cannot be, one alarm row names it and the error is raised: read as empty, it could hide half of a pair.
    A repair's lock (``.lock``) and a save's temp file (``.new``) beside a set-aside file are not listed.
    Accepted edge (#838 2.3, P4): such a lock stays in ``damaged_files/`` when its file is deleted; lock files are never deleted.

    Accepted edge (#838 2.3, P4): while ``damaged_files/`` cannot be listed, every gate run and outreach review stops and tries
    again next time (the two small jobs that run with the review stand still with it). No memory is lost; no message is
    reviewed or sent, and once 6 wait, new ones of some kinds are refused, as always at 6. The app makes this folder itself,
    and no such case has been reported. The pass 2 drain goes on with its queue instead (B72)."""
    folder = live.parent / dev_constants.DAMAGED_FILES_DIRNAME
    with reporting_io_fault(live.parent, folder):
        names = list_dir(folder)
    found = [
        (queued[1], folder / name)
        for name in names
        if (queued := queue_file_of(name)) and queued[0] == live.name and not queued[1].endswith((".lock", ".new"))
    ]
    return [path for _date, path in sorted(found)]


def move_queue_aside(persona_dir: Path, files: Sequence[Path]) -> bool:
    """Move queue files that belong together into ``damaged_files/``, under one date, when any of them cannot be read (2.3).
    The caller holds the queue's lock. True: nothing unreadable is left under a live name. False: a move failed (reported), and
    the ones already moved are moved back where that works."""
    faults = {path: fault for path in files if (fault := read_fault(path)) is not None}
    if not faults:
        return True
    if any(is_link(path) for path in files):  # B33: a move would turn the user's link into a plain file
        for path, fault in faults.items():
            report_io_fault(persona_dir, path, fault)
        return False
    stamp = _filename_safe_timestamp(datetime.now(UTC))
    moved: list[tuple[Path, Path]] = []
    for path in files:
        if stat_path(path) is None:
            continue
        try:
            aside = move_aside(path, persona_dir, stamp, flat=True)
        except OSError as exc:
            report_io_fault(persona_dir, path, exc)
            for live, gone in moved:
                with contextlib.suppress(OSError):
                    replace_file(gone, live)  # atomic-write: ok -- the rename undone
            return False
        moved.append((path, aside))
    for path, aside in moved:
        if path in faults:
            report_io_fault(persona_dir, aside, faults[path])
    return True
