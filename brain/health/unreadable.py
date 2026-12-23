"""A saved file whose bytes cannot be read (#838 spec 2.3, 2.4): the one list of what each file is, and the rule.

An I/O fault is not damage: no read moves, resets or overwrites anything. The reads note the path (``utils.unreadable_marks``) and
:func:`run_unreadable_pass`, part of the maintenance job, reads it once more. Only if it still cannot be read does the file's class
decide:

* ``OFFER``: losing it is losing data. The app never puts anything over it; the path is returned for the replace offer (6.5).
* ``RESTORE`` and ``CLASS_C``: the newest valid backup is put over it without asking; with none it is reported and left.
* ``REBUILD``: the newest valid backup, else it is moved aside, so that the next read finds it missing and takes its default or
  rebuilds it.
* ``RESET`` (files of no persona, in the app's home): removed, no copy kept, app log only.
* ``LEAVE``: the engine's own files (its owner repairs them) and the live process records.

The two queues (the pending queue's three files and the outreach queue) are the one exception to "at the maintenance pass": the
write or the gate run that meets the fault moves the file straight into ``damaged_files/``, under its own name with the date
behind it (:func:`move_queue_aside`), and goes on with a fresh one. The queue's own code takes it in from there once it reads;
one that still cannot be read after 14 days is deleted by the clean-up (owner S159).

A path in no list is left as it is and reported. The lists are 2.4's placements; ``CLASS_C`` is apart from ``RESTORE`` only because
2.4 places them differently. Patterns are relative to the persona folder (to the home for ``HOME_FILES``), ``*`` within one name.

Accepted edge (#838 2.3, P4): a backup is checked by its file kind (JSON parses, every JSON line is an object, a gzip stream
decompresses, TOML parses), not by the loader's own validator; a backup of the wrong shape is judged by the next read's heal.
"""

from __future__ import annotations

import contextlib
import enum
import gzip
import logging
import sqlite3
import zlib
from collections.abc import Sequence
from contextlib import closing
from datetime import UTC, datetime
from fnmatch import fnmatchcase
from pathlib import Path

from brain import dev_constants
from brain.emotion.vocabulary import VOCABULARY_FILENAME
from brain.health.anomaly import AnomalyAction, BrainAnomaly
from brain.health.integrity_retry import TRANSIENT_INTEGRITY_ERROR_SUBSTRINGS
from brain.health.json_io import BadContentError, parse_json_bytes
from brain.health.jsonl_reader import classify_line
from brain.health.report import report_anomaly, report_io_fault, reporting_io_fault
from brain.paths import get_home
from brain.utils import toml_io, unreadable_marks
from brain.utils.atomic_write import save_bytes_atomic
from brain.utils.damaged_files import link_aside, move_aside, queue_file_of, relative_to_persona
from brain.utils.file_lock import file_lock
from brain.utils.file_ops import (
    delete_file,
    list_dir,
    open_read,
    read_bytes_stat,
    replace_file,
    stat_path,
)
from brain.utils.log_throttle import warn_throttled
from brain.utils.sqlite_open import open_copy_source
from brain.utils.time import _filename_safe_timestamp
from brain.works.location import WORKS_DB_FILENAME

logger = logging.getLogger(__name__)


class FileClass(enum.Enum):
    OFFER = "offer"
    RESTORE = "restore"
    CLASS_C = "class_c"
    REBUILD = "rebuild"
    RESET = "reset"
    LEAVE = "leave"


#: The first pattern that matches wins. A database in ``REBUILDABLE_DATABASES`` (``damage_note``, the one list) is rebuilt, not
#: offered (2.3, S79): its put-back needs the database swap and is its own step (15, row 37), so until then it is on no list here
#: and is reported and left. Every other database is ``OFFER``.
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
            "forgotten_memories.jsonl",
            "soul_audit.jsonl",
            "soul_audit.*.jsonl.gz",
            "soul_candidates.jsonl",
            "initiate_audit.jsonl",
            "initiate_audit.*.jsonl.gz",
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
            "attunement/backfill_state.json",
            "attunement/current_read.json",
            "pass2_queue.json",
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
            "embedding_backfill_cursor.json",
            "draft_space_review_cursor.json",
            "soul_review_state.json",
            "stream_timeouts.jsonl",
            "tool_invocations.log.jsonl",
            "chat_usage.jsonl",
            "cache_debug.jsonl",
            "extractor_errors.jsonl",
            "attunement_errors.jsonl",
            "attunement_rejections.jsonl",
            "gate_rejections.jsonl",
            "reflex_audit.jsonl",
            "write_audit.jsonl",
            "file_access.jsonl",
            "notes_audit.jsonl",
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

HOME_FILES: tuple[tuple[FileClass, tuple[str, ...]], ...] = (
    (FileClass.OFFER, ("tunables.toml", "tunables.json", "app_config.json")),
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


def run_unreadable_pass(persona_dir: Path) -> list[Path]:
    """Read each noted file of ``persona_dir`` (and of the home) once more and apply its class (2.3) to the ones that still cannot
    be read; the data-loss files among them are returned, for the replace offer to take up. One file's failure never stops the rest.
    """
    persona_dir = Path(persona_dir)
    offers: list[Path] = []
    for path in unreadable_marks.noted():
        try:
            if _handle(persona_dir, path):
                offers.append(path)
        except Exception as exc:  # one file must not stop the pass for the others
            logger.exception("unreadable pass: %s", path)
            _report(persona_dir, path, exc)
    return offers


def _handle(persona_dir: Path, path: Path) -> bool:
    """Apply the rule to one noted path; True when it is a data-loss file that still cannot be read."""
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
        return False  # another persona's file, or one this pass does not know: left noted for its own pass
    if not path.is_symlink():
        fault = read_fault(path)
        if fault is None:
            unreadable_marks.forget(path)
            return False
    else:
        fault = OSError(f"{path} is a link; it is not followed or replaced")  # reported, never touched
        if path.exists() and read_fault(path) is None:
            unreadable_marks.forget(path)
            return False
    if file_class in (None, FileClass.LEAVE, FileClass.OFFER) or path.is_symlink() or linked:
        _report(persona_dir, path, fault)
        return file_class is FileClass.OFFER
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
        if any(marker in str(exc).lower() for marker in TRANSIENT_INTEGRITY_ERROR_SUBSTRINGS):
            return OSError(str(exc))
    except sqlite3.DatabaseError:
        return None
    return None


def read_fault(path: Path) -> OSError | None:
    """One read of the whole file: None when it reads, or it is gone or not a file; else the error."""
    try:
        found = stat_path(path)
        if found is None or not found.is_file:
            return None
        if path.name.endswith(".db"):
            return _database_fault(path)
        with open_read(path) as stream:
            while stream.read(1 << 20):
                pass
    except FileNotFoundError:
        return None
    except OSError as exc:
        return exc
    return None


def _report(persona_dir: Path, path: Path, exc: BaseException) -> None:
    """One throttled alarm-log row for a persona's file (6.1); the app log for a file of no persona. The path stays noted."""
    try:
        if not path.is_relative_to(persona_dir):
            relative_to_persona(persona_dir, path)
    except ValueError:
        warn_throttled(logger, f"unreadable:{path}", "%s cannot be read (%s)", path, exc, exc_info=False)
        return
    report_io_fault(persona_dir, path, exc)


def _newest_valid_backup(persona_dir: Path, path: Path) -> tuple[bytes, AnomalyAction, int] | None:
    """(bytes, the action that names the copy, its mode) of the newest copy of ``path`` that reads and passes its kind's check:
    ``.bak1``.. then the daily copy (7.7). None when there is none. A copy that is there and cannot be read RAISES: an older copy
    must not stand in for it, and the file must not be taken for one with no backup."""
    chain: list[tuple[Path, AnomalyAction]] = [
        (path.with_name(f"{path.name}.bak{i}"), f"restored_from_bak{i}")  # type: ignore[misc]
        for i in range(1, dev_constants.BACKUP_COPIES + 1)
    ]
    try:
        daily = persona_dir / dev_constants.BACKUPS_DIRNAME / relative_to_persona(persona_dir, path)
    except ValueError:
        pass  # a file of no persona (the home's ``tunables.toml``) has no daily copy
    else:
        chain.append((daily, "restored_from_copy"))
    for copy, action in chain:
        found = stat_path(copy)
        if found is None:
            continue
        data, _sig = read_bytes_stat(copy)
        if _valid(path.name, data):
            return data, action, found.mode
    return None


def _valid(name: str, data: bytes) -> bool:
    """Whether ``data`` is a valid copy of the file ``name`` (spec 2.2). An empty copy, or a kind with no check here, is not."""
    if not data:
        return False
    try:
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
    except (BadContentError, OSError, EOFError, zlib.error):
        return False
    return False


def _restore(persona_dir: Path, path: Path, file_class: FileClass) -> None:
    """RESTORE, CLASS_C and REBUILD. Under the locks the file's writers take (``<name>.lock`` for an appender, then
    ``<name>.heal.lock`` for a whole-file save), without waiting: a busy file is left for the next pass. The file is read once more
    inside the locks, and its stat key is checked again just before anything changes."""
    with file_lock(path, blocking=False) as appends:
        if not appends:
            return
        with file_lock(path.with_name(path.name + ".heal"), blocking=False) as saves:
            if not saves:
                return
            done = _replace(persona_dir, path, file_class)
    if done is None:
        return
    # Outside the locks: the alarm log may be the very file, and its append takes that lock.
    action, kept, fault = done
    if action is None:
        _report(persona_dir, path, fault)
        return
    unreadable_marks.forget(path)
    report_anomaly(
        persona_dir,
        BrainAnomaly(
            timestamp=datetime.now(UTC),
            file=path.name,
            kind="io_fault",
            action=action,
            quarantine_path=relative_to_persona(persona_dir, kept).as_posix(),
            likely_cause="unknown",
            detail=str(fault),
        ),
    )


def _replace(persona_dir: Path, path: Path, file_class: FileClass) -> tuple[AnomalyAction | None, Path, OSError] | None:
    """The change itself, locks held. None: the file reads again, or changed, so nothing is done. A None action: nothing could be
    put over it, the live file is as it was."""
    before = stat_path(path)
    fault = read_fault(path)
    if before is None or fault is None:
        unreadable_marks.forget(path)
        return None
    kept, replaced = None, False
    try:
        backup = _newest_valid_backup(persona_dir, path)
        if backup is None and file_class is not FileClass.REBUILD:
            return None, path, fault
        stamp = _filename_safe_timestamp(datetime.now(UTC))
        if _changed(path, before.key):
            return None
        if backup is None:
            return "reset_to_default", move_aside(path, persona_dir, stamp), fault
        data, action, mode = backup
        kept = link_aside(path, persona_dir, stamp)  # the unreadable bytes stay, and the live path is never absent
        if _changed(path, before.key):
            return None
        save_bytes_atomic(path, data, mode=mode)
        replaced = True
    except OSError as exc:
        return None, path, exc
    finally:
        if kept is not None and not replaced:
            delete_file(kept)  # nothing was put over the file: a kept name per failed pass would only pile up
    return action, kept, fault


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
    unreadable_marks.forget(path)


def queue_leftovers(live: Path) -> list[Path]:
    """The files moved into ``damaged_files/`` from the queue file ``live``, oldest date first. Only ``damaged_files/`` itself
    is listed. When it cannot be, one alarm row names it and the error is raised: read as empty, it could hide half of a pair.

    Accepted edge (#838 2.3, P4): while ``damaged_files/`` cannot be listed, every gate run and outreach review stops and tries
    again next time (the two small jobs that run with the review stand still with it). No memory is lost; no message is
    reviewed or sent, and once 6 wait, new ones of some kinds are refused, as always at 6. The app makes this folder itself,
    and no such case has been reported."""
    folder = live.parent / dev_constants.DAMAGED_FILES_DIRNAME
    with reporting_io_fault(live.parent, folder):
        names = list_dir(folder)
    found = [(queued[1], folder / name) for name in names if (queued := queue_file_of(name)) and queued[0] == live.name]
    return [path for _date, path in sorted(found)]


def move_queue_aside(persona_dir: Path, files: Sequence[Path]) -> bool:
    """Move queue files that belong together into ``damaged_files/``, under one date, when any of them cannot be read (2.3).
    The caller holds the queue's lock. True: nothing unreadable is left under a live name. False: a move failed (reported), and
    the ones already moved are moved back where that works."""
    faults = {path: fault for path in files if (fault := read_fault(path)) is not None}
    if not faults:
        return True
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
