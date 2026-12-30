"""brain.forgetting — composite salience + state machine + graveyard.

Spec: the 2026-05-18 forgetting design, never committed and lost (#797).
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any

from brain import dev_constants
from brain.bridge import job_progress
from brain.felt_time.lived_age import IntensityDrivers
from brain.felt_time.state import load_or_recover as load_felt_time
from brain.forgetting import graveyard, policy, salience, tombstone
from brain.forgetting.policy import Transition
from brain.health.entries import Members
from brain.health.json_io import Recovery, read_json, read_json_result, read_json_walk, write_json
from brain.memory.hebbian import HebbianMatrix
from brain.memory.pending import PendingQueue
from brain.memory.store import MemoryStore, _row_to_memory

log = logging.getLogger(__name__)

FORGETTING_STATE_FILENAME = "forgetting_state.json"


def _check_counter(value: object) -> None:
    if not isinstance(value, (int, float)):
        raise TypeError("a counter is a number")
    int(value)  # NaN and Infinity do not convert


# One entry per memory id (#838 3.13, 3.16): a damaged counter costs only itself.
_ENTRIES = Members(_check_counter)


def _load_forgetting_state(persona_dir: Path) -> dict[str, int]:
    """Read consecutive_low_passes counters keyed by memory_id. A damaged file keeps its good counters and takes a damaged one
    from a backup. One that cannot be read raises ``OSError``: the pass waits and nothing is saved over it (#838 B72)."""
    data = read_json(
        persona_dir / FORGETTING_STATE_FILENAME,
        default=dict,
        recover=Recovery.CONTENT,
        entries=_ENTRIES,
        persona_dir=persona_dir,
    )
    return {k: int(v) for k, v in data.items()}


def _persist_forgetting_state(persona_dir: Path, counters: dict[str, int]) -> None:
    """Atomic save with .bak rotation via json_io.write_json."""
    write_json(persona_dir / FORGETTING_STATE_FILENAME, counters, backups=3, persona_dir=persona_dir)


class SoulExemptionsUnavailableError(RuntimeError):
    """The soul-linked memory ids could not be read (#392).

    Raised instead of returning an empty set: an empty set means "nothing is exempt", and acting on
    that guess can hard-delete a memory the soul depends on. Callers stop before any irreversible step.
    """


def _load_soul_linked_ids(persona_dir: Path, *, caller: str = "forgetting") -> tuple[set[str], set[str]]:
    """Returns (crystallised_ids, under_review_ids), each extended with the consolidation merge targets
    of its ids (#430). ``caller`` prefixes the warnings: the dedup sweep and the narrative pass pass
    their own names.

    Three legs are read: crystallised ids, under-review ids and the merge-target map. Fails CLOSED
    (#392): if any leg cannot be read this raises ``SoulExemptionsUnavailableError`` and the caller
    skips its pass. A failed read is not "nothing is exempt", and fading or losing memories on
    that guess cannot be undone. All three legs are always attempted and each failure is logged with its
    traceback, so one look at the log shows everything that failed. (Before #392 this fell back to an
    empty set and the pass ran anyway.)
    """
    failed: list[str] = []
    crystallised: set[str] = set()
    under_review: set[str] = set()
    try:
        from brain.soul.candidates import list_crystallised_memory_ids

        crystallised = set(list_crystallised_memory_ids(persona_dir))
    except Exception:
        log.warning("%s: could not load soul-crystallised memory ids", caller, exc_info=True)
        failed.append("soul-crystallised memory ids")
    try:
        from brain.soul.candidates import list_under_review_memory_ids

        under_review = set(list_under_review_memory_ids(persona_dir))
    except Exception:
        log.warning("%s: could not load under-review soul candidate ids", caller, exc_info=True)
        failed.append("under-review soul candidate ids")
    merge_targets: dict[str, set[str]] = {}
    try:
        from brain.soul.candidates import merge_target_map

        merge_targets = merge_target_map(persona_dir)
    except Exception:
        log.warning("%s: could not load consolidation merge targets", caller, exc_info=True)
        failed.append("consolidation merge targets")
    if failed:
        raise SoulExemptionsUnavailableError("could not read " + " and ".join(failed))
    # #430: a soul-linked id the gate merged away lives on in its merge target(s); protect those too.
    for ids in (crystallised, under_review):
        ids.update(*(merge_targets[i] for i in list(ids) if i in merge_targets))
    return crystallised, under_review


def _load_migration_grace(persona_dir: Path) -> tuple[datetime | None, float]:
    """Return (migrated_at_utc, lived_age_hours_at_migration) from source-manifest.json.
    (None, 0.0) when no manifest or fields absent — i.e. no grace (back-compat).

    On an I/O fault (also in the repair of a damaged record) the newest valid backup serves this pass; nothing is written to the
    record and the pass is never skipped. With no backup (the usual state after a first import) it runs without the grace and
    imported memories are forgotten as any others, which can end in deletion; so also for a linked record that stays unreadable,
    and for a fault that would have passed within the same maintenance run. A backup holds an earlier state of the record, so its
    grace may be over. Accepted (#838 B79)."""
    path = persona_dir / "source-manifest.json"
    read = read_json_result(path, default=dict, expect=dict, persona_dir=persona_dir)
    data = read.data
    if read.kind == "io":
        data = read_json_walk(path, expect=dict).data or {}
    raw = data.get("migrated_at_utc") or data.get("generated_at_utc")
    mig: datetime | None = None
    if isinstance(raw, str):
        try:
            mig = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        except ValueError:
            mig = None
    lived = data.get("lived_age_hours_at_migration", 0.0)
    try:
        lived = float(lived)
    except (TypeError, ValueError):
        lived = 0.0
    return mig, lived


_FORGETTING_PROGRESS_JOB = "forgetting"

# [#838 B9 Q1, issue 885] A clean finish does not clear forgetting's job_progress file, it replaces the cursor with this record in one
# atomic write, so a kill leaves either the cursor or the record and never neither. The maintenance job skips forgetting while the
# record is there and clears it when the job returns COMPLETED; without it a stop or kill after forgetting finished made the next run a
# second full pass minutes later, and each pass counts toward deleting a fading memory. The record has no `last_id`, so the cursor read
# in `run_pass` sees no cursor. These three functions are the only code that knows its shape.
_COMPLETED_RECORD = {"completed": True}


def completion_recorded(persona_dir: Path) -> bool:
    """True when forgetting's progress file holds the completion record (exactly ``{"completed": true}``).

    A cursor, a record that also holds a ``last_id``, a corrupt file and a missing file are all "not recorded": a file that cannot be
    read cannot say whether forgetting finished, and the cursor file already fails toward redoing (``load_progress``).
    """
    record = job_progress.load_progress(persona_dir, _FORGETTING_PROGRESS_JOB)
    return record.keys() == _COMPLETED_RECORD.keys() and record["completed"] is True


def record_completion(persona_dir: Path) -> None:
    """Write the completion record in place of the cursor: one atomic write (``job_progress.save_progress``, fail-soft, no fsync).

    A failed write leaves the cursor at the last memory, which the next pass resumes after, finds nothing left to walk, and records
    again: no memory is counted twice. No fsync: power loss is covered no better than the cursor was. A database restore leaves a record
    from before it, honoured once: forgetting is delayed by up to one cycle and nothing is lost.
    """
    job_progress.save_progress(persona_dir, _FORGETTING_PROGRESS_JOB, dict(_COMPLETED_RECORD))


def clear_completion_record(persona_dir: Path) -> None:
    """Remove the completion record; a cursor is never removed. Called when the maintenance job returns COMPLETED.

    Accepted edge: a record that can never be removed (an unlink that keeps failing) skips forgetting at every later run, with the
    warning below as the only sign; nothing is lost, forgetting is delayed.
    """
    if completion_recorded(persona_dir):
        job_progress.clear_progress(persona_dir, _FORGETTING_PROGRESS_JOB)
        if completion_recorded(persona_dir):
            # clear_progress ignores an OSError: a record that cannot be removed would skip forgetting at every later run.
            log.warning("forgetting: could not remove the completion record; forgetting is skipped until it is gone")


def run_pass(
    persona_dir: Path,
    *,
    event_bus: Any,
    intensity_drivers: IntensityDrivers | None = None,
    should_pause: Callable[[], bool] | None = None,
    progress_out: dict[str, bool] | None = None,
) -> dict[str, int]:
    """Run one forgetting pass over all active+fading memories.

    Returns an aggregate summary dict with counts; also publishes a
    `forgetting_pass` event_bus event with the same payload.

    ``should_pause`` (ram-spike-fix INC-10, S14/S32/S41/S65): checked after
    each memory. The S32 table's item unit is "one memory"; this pass
    previously had no per-item resume point at all (counters were only
    persisted at pass end) — resume is now a NEW ``forgetting_progress.json``
    cursor (``brain.bridge.job_progress``, C31), a keyset position over
    memories ordered by ``id`` (the same collation SQLite already sorts
    strings by, so a Python string comparison on the resumed slice matches
    the SQL ``ORDER BY``). ``counters`` (consecutive-low-passes) are now
    ALSO persisted after every memory, not only at pass end, so a pause or a
    crash mid-pass never loses or re-applies a counter update. On a clean
    finish the cursor is replaced by the completion record (``record_completion``;
    a stale cursor would otherwise cause the NEXT pass to wrongly skip the
    memories before it); a pass started while the record is there reads it as no
    cursor and walks every memory.
    """
    start = time.monotonic()
    counters = _load_forgetting_state(persona_dir)
    felt_state, _recovered = load_felt_time(persona_dir)
    summary: dict[str, int] = {"faded": 0, "unfaded": 0, "lost": 0, "exempt": 0, "total": 0}
    try:
        crystallised_ids, under_review_ids = _load_soul_linked_ids(persona_dir)
        # A shown memory is exempt until its step has reset its date (#1065). Accepted (P4): a showing made while this pass runs
        # is not seen by it, and a shown memory that is already fading stays so for the 30 days after the reset.
        crystallised_ids |= PendingQueue(persona_dir).waiting_showings()
    except (SoulExemptionsUnavailableError, OSError) as exc:
        # Fail closed (#392): without the exemption sets the pass cannot tell which memories the soul
        # depends on, and losing one is irreversible. Change nothing; the next pass tries again.
        log.warning("forgetting: %s; skipping this pass so no memory is changed on a guess", exc)
        summary["exemptions_unavailable"] = 1
        summary["duration_ms"] = int((time.monotonic() - start) * 1000)
        event_bus.publish({"type": "forgetting_pass", **summary})
        return summary
    soul_linked = crystallised_ids | under_review_ids
    migrated_at_utc, lived_at_migration = _load_migration_grace(persona_dir)

    db_path = persona_dir / "memories.db"
    if not db_path.exists():
        summary["duration_ms"] = int((time.monotonic() - start) * 1000)
        event_bus.publish({"type": "forgetting_pass", **summary})
        return summary

    store = MemoryStore(db_path)
    hebbian_path = persona_dir / "hebbian.db"
    hebbian = (
        HebbianMatrix(str(hebbian_path)) if hebbian_path.exists() else HebbianMatrix(":memory:")
    )

    try:
        # Walk active + fading memories, ordered by id (INC-10: a stable,
        # deterministic order the resume cursor below can key off).
        # Use a direct SELECT (not store.get) so the forgetting pass does NOT
        # bump recall_count — the pass is an internal evaluation, not a user
        # recall. Bumping via store.get would inflate recall salience and prevent
        # the consecutive-low-passes counter from accumulating correctly.
        rows = store._conn.execute(
            "SELECT * FROM memories WHERE state IN ('active', 'fading') ORDER BY id"
        ).fetchall()
        memories = [_row_to_memory(r) for r in rows]
        summary["total"] = len(memories)

        resume_cursor = job_progress.load_progress(persona_dir, _FORGETTING_PROGRESS_JOB)
        # The completion record carries no `last_id`: it reads as no cursor (#838 B9 Q1).
        last_id = resume_cursor.get("last_id") if isinstance(resume_cursor, dict) else None
        if isinstance(last_id, str):
            # Stage-6 red-team MAJOR, fixed: the cursor's anchor row may no
            # longer be IN `memories` on resume -- a LOSE transition
            # hard-deletes the row (store.hard_delete, below), so an exact
            # `m.id == last_id` search would never match and resume_idx
            # would silently stay 0, reprocessing the WHOLE backlog. Since
            # `memories` is a deterministic `ORDER BY id` scan, the correct
            # resume point is keyset-style: the first row whose id sorts
            # AFTER last_id — this is correct whether or not that exact row
            # still exists (deleted, or merely absent for any other reason).
            resume_idx = len(memories)
            for i, m in enumerate(memories):
                if m.id > last_id:
                    resume_idx = i
                    break
            memories = memories[resume_idx:]

        # One engine for the whole pass (None for an in-memory store: stored values).
        emotion_engine = store.emotion_engine()

        graveyard_held: dict[str, str] | None = None  # read on the first loss, not before

        for memory in memories:
            memory_id = memory.id
            if policy.is_exempt(
                memory,
                soul_crystallised_ids=crystallised_ids,
                under_review_ids=under_review_ids,
                now_lived_age_hours=felt_state.lived_age_hours,
            ):
                summary["exempt"] += 1
                continue

            if policy.is_within_import_grace(
                memory,
                migrated_at_utc=migrated_at_utc,
                lived_age_hours_at_migration=lived_at_migration,
                current_lived_age_hours=felt_state.lived_age_hours,
            ):
                summary["exempt"] += 1
                continue

            s = salience.score(
                memory,
                store=store,
                hebbian=hebbian,
                felt_time_state=felt_state,
                soul_linked_ids=soul_linked,
                emotion_engine=emotion_engine,
            )
            prev_low = counters.get(memory_id, 0)
            # Update consecutive_low_passes for this pass.
            if s < dev_constants.LOST_THRESHOLD:
                next_low = prev_low + 1
            else:
                next_low = 0
            nw = intensity_drivers.narrative_weight if intensity_drivers else 0.0
            transition = policy.next_state(
                memory,
                salience=s,
                consecutive_low_passes=next_low,
                narrative_weight=nw,
            )
            if transition == Transition.FADE:
                summary_text = tombstone.summarise(memory.content)
                store.fade(memory_id, summary=summary_text)
                summary["faded"] += 1
            elif transition == Transition.UNFADE:
                store.unfade(memory_id)
                summary["unfaded"] += 1
                next_low = 0  # reset on unfade
            elif transition == Transition.LOSE:
                inputs = salience.compute_inputs(
                    memory,
                    store=store,
                    hebbian=hebbian,
                    felt_time_state=felt_state,
                    soul_linked_ids=soul_linked,
                    emotion_engine=emotion_engine,
                )
                neighbors_at_drop = hebbian.neighbors(memory_id)
                # Graveyard write BEFORE hard_delete (spec §4 order), now also
                # tombstoning the link structure so recovery can rebuild it.
                # The last text the graveyard holds for each id is read once per pass, on the first loss (#838 8.13, P10): a
                # memory that returned after a restore gets a new line only if its text differs, and the delete below happens
                # either way.
                if graveyard_held is None:
                    graveyard_held = graveyard.held_ids(persona_dir)
                graveyard.append(
                    persona_dir,
                    memory=memory,
                    salience_at_drop=s,
                    inputs=inputs,
                    lived_age_hours=felt_state.lived_age_hours,
                    reason=f"salience<{dev_constants.LOST_THRESHOLD} for {next_low} consecutive passes",
                    hebbian_neighbors=neighbors_at_drop,
                    held=graveyard_held,
                )
                store.hard_delete(memory_id)
                # Remove orphaned edges BEFORE grief so a grief failure can
                # never strand a dangling edge.
                hebbian.remove_memory(memory_id)
                summary["lost"] += 1
                try:
                    from brain import grief

                    grief.handle_drop(memory=memory, persona_dir=persona_dir, store=store)
                except Exception:
                    log.exception(
                        "grief.handle_drop failed inside forgetting pass for memory_id=%s",
                        memory_id,
                    )
                next_low = 0  # cleared; row gone

            if next_low > 0:
                counters[memory_id] = next_low
            else:
                counters.pop(memory_id, None)

            # INC-10 (S14/S32/S41/S65): persist progress after EVERY memory —
            # counters used to be saved only at pass end (module docstring's
            # own note) — so a between-items pause or a crash mid-pass loses
            # nothing and never re-applies a counter update on resume.
            # Stage-6 red-team MINOR, addressed: these are two separate
            # atomic writes, not one atomic pair — a crash in the narrow
            # window between them is possible. Cursor is saved FIRST so that
            # window's failure mode is "this item's counter update is lost"
            # (self-healing: consecutive_low_passes just takes one extra
            # pass to reach LOST_THRESHOLD, a soft heuristic already
            # tolerant of resets), never "double-applied" (which the
            # opposite order would risk: an already-saved cursor is what a
            # resume trusts to skip the item, so counters must not be
            # written to look "not yet done" behind a cursor that already
            # says it's done).
            job_progress.save_progress(
                persona_dir, _FORGETTING_PROGRESS_JOB, {"last_id": memory_id}
            )
            _persist_forgetting_state(persona_dir, counters)
            if should_pause is not None and memory is not memories[-1] and should_pause():
                log.info("forgetting pass: pausing between memories for chat (INC-10)")
                summary["duration_ms"] = int((time.monotonic() - start) * 1000)
                event_bus.publish({"type": "forgetting_pass", **summary})
                if progress_out is not None:
                    progress_out["paused"] = True
                return summary
    finally:
        store.close()
        hebbian.close()

    # A clean finish replaces the cursor with the completion record (one write, and the last one): a stale cursor would wrongly make
    # the NEXT pass skip memories that precede it, and a clear would leave nothing to say this cycle's pass is done (#838 B9 Q1).
    _persist_forgetting_state(persona_dir, counters)
    record_completion(persona_dir)
    summary["duration_ms"] = int((time.monotonic() - start) * 1000)
    event_bus.publish({"type": "forgetting_pass", **summary})
    return summary


__all__ = ["run_pass", "completion_recorded", "record_completion", "clear_completion_record", "SoulExemptionsUnavailableError", "graveyard", "policy", "salience", "tombstone"]
