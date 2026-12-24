"""Persisted FIFO queue for pass-2 extraction work.

ram-spike-fix INC-8 (S64, S76-S80): the queue used to be purely in-memory
(un-drained items were lost on restart). It is now persisted to
``<persona_dir>/pass2_queue.json`` as a list of JSON-serializable records
(``{"id", "kind", ...}``); an item is removed from that file only AFTER it
has been processed (S64 — "removed only after it is processed"). This makes
delivery **at-least-once, not exactly-once** (S76, owner-accepted): if the
process dies in the split second between an item's effects running and its
removal being persisted, that item runs again on restart. See the
``PASS2-AT-LEAST-ONCE`` comments at the pop-after-process step below and at
the three repeat-sensitive call sites (extractor.py, attunement/budget.py,
attunement/store.py) — and GitHub #240 (emotion-system untangle) for the
durable fix. No per-item idempotency mechanism is built (S76 dissolves the
round-3/round-4 red-team findings against the prior per-store-marker design
by not building it, per the owner's direct ruling).

Two DIFFERENT locks, both the existing ``brain.utils.file_lock.file_lock``
primitive applied to different sidecar paths:

* ``pass2_queue.json.lock`` (blocking) — guards every read-modify-write of
  the queue FILE itself: each ``enqueue()`` append and each drained item's
  pop-after-process. Held briefly per operation, never across a dispatched
  item's own run (which can take up to ~137s, 2-plan.md §4.1) — that would
  block a concurrent enqueue for the whole item. A drainer always re-reads
  the file fresh under this lock before removing an item BY ID, so an
  enqueue landing mid-drain from another thread or process is never lost
  (C31b).
* ``pass2_drain.lock`` (non-blocking, S77) — guards which PROCESS may be
  actively draining at all: ``drain_all_locked()`` takes it for the whole
  drain; a process that can't acquire it returns 0 immediately and leaves
  the queue completely untouched (no peek, no read) rather than racing a
  concurrent drainer.

Public surface
--------------
new_record_id() -> str
    A fresh record id (uuid4 hex) for callers building a queue record.
enqueue(record, *, persona_dir)
    Append a serializable record; persist; drop-oldest + WARN at
    ``_MAX_QUEUE``. Nothing is started: the queue is drained by its callers
    below (ram-spike-fix INC-9 removed the daemon worker thread).
queue_length(persona_dir) -> int
    Items currently saved in the queue (the bridge's "start pass 2's thread?"
    probe after a reply and at start, and the thread's "work left?" check).
wait_until_drained(persona_dir, timeout_s) -> bool
    Block until the saved queue is empty, a stop was requested, or the timeout passed
    (the heartbeat's energy step waits for pass 2's thread this way, #650 S131).
drain_all_locked(persona_dir, *, should_pause=None, on_progress=None,
                 time_budget_s=None) -> int
    Take ``pass2_drain.lock`` (non-blocking); drain queued items serially,
    peek -> dispatch -> pop-and-persist, until the queue is empty or
    ``should_pause``/``time_budget_s`` says stop (checked AFTER every item,
    including the first — never before/during one). Returns the count run.
    Two callers in this codebase: pass 2's own short-lived thread
    (``drain_in_own_thread``, below; one per reply that queued work, with
    ``should_pause`` = "a stop was requested or a reply is in flight") and
    ``nell chat --no-bridge``'s exit drain (cli.py, S78/S80: no
    ``should_pause`` at all, a bounded ``time_budget_s`` instead).
drain_in_own_thread(persona_dir) -> None
    The thread body: wait for no reply in flight, take the background slot
    (waiting for its release when another job holds it), drain, end.
drain_pending(persona_dir, max_items=None) -> int
    Synchronous drain (test helper / on-demand): thin wrapper that calls
    ``drain_all_locked`` with a ``should_pause`` that stops after
    ``max_items`` (if given).
reset(persona_dir=None) -> None
    Test helper: clear test side effects, and if ``persona_dir`` is given,
    empty its persisted queue.
"""
from __future__ import annotations

import logging
import threading
import time
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

from brain.health.entries import Items
from brain.health.json_io import JsonRead, read_json_result, write_json
from brain.utils.file_lock import file_lock
from brain.utils.log_throttle import count_throttled

log = logging.getLogger(__name__)

_MAX_QUEUE: int = 200

_lock = threading.Lock()

# Test-only: an in-memory side-effect registry keyed by record id, NOT
# persisted and NOT used by production code. Low-level tests that only care
# about the queue MECHANISM (FIFO order, overflow, throttle-yield, error
# isolation) can enqueue a lightweight `kind="test_probe"` record and
# register a plain callable for it here instead of building a full
# "monologue"/"attunement" record — production records are always
# JSON-serializable data, never callables, since the queue must survive a
# process restart (S64); this registry exists so unit tests can still drive
# the mechanism directly without also exercising real extraction machinery.
_test_side_effects: dict[str, Callable[[], None]] = {}


def register_test_side_effect(record_id: str, fn: Callable[[], None]) -> None:
    """Test-only: associate ``fn`` with ``record_id`` for a ``"test_probe"``
    kind record (see ``_test_side_effects`` above)."""
    _test_side_effects[record_id] = fn


def new_record_id() -> str:
    """A fresh record id for a caller building a queue record."""
    return uuid.uuid4().hex


def _queue_path(persona_dir: Path) -> Path:
    return Path(persona_dir) / "pass2_queue.json"


def _check_record(record: dict) -> None:
    """What the drain uses of a record: a text ``id`` and ``kind``."""
    for name in ("id", "kind"):
        if not isinstance(record[name], str):
            raise TypeError(f"{name} is a text")


# One entry per record, named by its id (#838 3.13, 3.16). No backup chain, so a damaged record is left out.
_ENTRIES = Items(_check_record, name=lambda record: record["id"])


def _read_queue_unlocked(persona_dir: Path) -> JsonRead:
    """Read the queue file. Missing or unreadable -> empty list (fail toward no
    backlog rather than wedging a drainer on a bad file); a damaged one is repaired, and counted (#501): records can be left out."""
    read = read_json_result(_queue_path(persona_dir), default=list, entries=_ENTRIES, persona_dir=persona_dir)
    if read.outcome in ("restored", "reset"):
        count_throttled(
            log, "pass2_queue:damaged_file", logging.WARNING,
            "pass2_queue: the saved queue was damaged and was repaired; any item no copy held is lost",
        )
    return read


def _load_queue_unlocked(persona_dir: Path) -> list[dict[str, Any]]:
    return _read_queue_unlocked(persona_dir).data


def _save_queue_unlocked(persona_dir: Path, items: list[dict[str, Any]]) -> None:
    """Atomic temp+replace write (never a torn read of a partial file).

    The file keeps no backup copy, by the owner's choice (#838 spec 7.2): ``enqueue`` saves through this and runs on the reply
    path (inside the tool loop), and a backup would copy the whole file and fsync the copy on every save.
    """
    write_json(_queue_path(persona_dir), items, indent=None, fsync=False)


def _replace_queue_unlocked(persona_dir: Path, read: JsonRead, items: list[dict[str, Any]]) -> None:
    """Save ``items`` over the file ``read`` came from. If that file could not be read, its items are lost now that it is
    replaced, and only now (#501): a read alone, or a save that fails, leaves them where they are."""
    _save_queue_unlocked(persona_dir, items)
    if read.outcome == "defaulted":
        count_throttled(
            log, "pass2_queue:damaged_file", logging.WARNING,
            "pass2_queue: the saved queue could not be read and was replaced; its items are lost",
        )


def enqueue(record: dict[str, Any], *, persona_dir: Path) -> None:
    """Append a serializable pass-2 work record and persist it.

    ``record`` must be JSON-serializable and carry ``"id"`` (see
    ``new_record_id()``) and ``"kind"`` (``"monologue"`` or ``"attunement"``
    today — see ``_dispatch``). Overflow: at ``_MAX_QUEUE`` items, drop the
    OLDEST and log a WARNING (memory-safety backstop, unchanged from before
    this revision — applied to the persisted list now instead of an
    in-memory deque).
    """
    persona_dir = Path(persona_dir)
    with _lock, file_lock(_queue_path(persona_dir)):
        read = _read_queue_unlocked(persona_dir)
        items = read.data
        full = len(items) >= _MAX_QUEUE
        if full:
            dropped = items.pop(0)
            log.warning(
                "pass2_queue overflow (cap=%d); dropped oldest (id=%s, kind=%s)",
                _MAX_QUEUE,
                dropped.get("id"),
                dropped.get("kind"),
            )
        items.append(record)
        _replace_queue_unlocked(persona_dir, read, items)
        if full:  # #501: dropped only once the shorter queue is saved
            count_throttled(log, "pass2_queue:full", logging.DEBUG, "pass2_queue: dropped an item, the queue is full")


def _peek_head_locked(persona_dir: Path) -> dict[str, Any] | None:
    """Fresh read of the queue file; return the head item or None if empty."""
    with _lock, file_lock(_queue_path(persona_dir)):
        items = _load_queue_unlocked(persona_dir)
    return items[0] if items else None


def _pop_by_id_locked(persona_dir: Path, item_id: str) -> None:
    """Remove the item with this id from a FRESH read of the queue file,
    then persist — never from a stale snapshot (C31b): a concurrent enqueue
    landing between the peek and this pop is preserved because this removal
    keys on id, not position, against whatever the file holds right now."""
    with _lock, file_lock(_queue_path(persona_dir)):
        read = _read_queue_unlocked(persona_dir)
        items = [it for it in read.data if it.get("id") != item_id]
        _replace_queue_unlocked(persona_dir, read, items)


def _queue_len_locked(persona_dir: Path) -> int:
    with _lock, file_lock(_queue_path(persona_dir)):
        return len(_load_queue_unlocked(persona_dir))


def queue_length(persona_dir: Path) -> int:
    """Number of items currently saved in the queue (fresh read under the
    queue-file lock). The probe that decides whether pass 2's own thread
    is started, and that thread's own "work left?" check."""
    return _queue_len_locked(Path(persona_dir))


def wait_until_drained(persona_dir: Path, timeout_s: float) -> bool:
    """Block until the saved queue is empty, a stop was requested, or `timeout_s` seconds have passed. True when the queue is
    empty, False on a stop or the timeout. Meant for the heartbeat's energy step, on the supervisor thread (never the reply
    path): it waits for pass 2's own thread to finish the drain a reply started (#650 S131).

    The wait is the existing background-slot release notification (`cli_throttle.wait_for_background_release`): pass 2's thread
    holds a slot for the whole drain and pops each item before it lets go, so the release after the last item is the wake that
    matters; the notification also fires for other jobs' releases, so the queue is read again after each wake (one iteration per
    notification, no polling interval). The release count is read BEFORE the queue length, so a release between the two is seen
    by the wait and not lost. The queue length is a fresh read under the queue-file lock (`queue_length`), held only briefly by
    `enqueue` and the drain's pop, so this thread now shares that lock with them. A non-empty queue with no live pass-2 thread
    (an item refused after an expired login, a turn that failed after queuing work, a thread that ended on an error or on
    another process's drain lock) is not told apart from one being drained: the wait then runs to the timeout. The full
    account is in the comment at the call in `supervisor._heartbeat_and_felt_time`."""
    from brain.bridge import cli_throttle

    persona_dir = Path(persona_dir)
    deadline = time.monotonic() + timeout_s
    while True:
        seen = cli_throttle.background_release_count()
        if queue_length(persona_dir) == 0:
            return True
        if cli_throttle.shutdown_requested():
            return False
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return False
        cli_throttle.wait_for_background_release(seen, remaining)


def _dispatch(record: dict[str, Any], *, persona_dir: Path) -> None:
    """Map a record's "kind" to today's two run bodies — UNCHANGED bodies
    and signatures (S76): no ``item_id`` kwarg added anywhere.

    Deferred import: ``tool_loop`` imports this module at top level (it
    calls ``enqueue``), so importing ``tool_loop`` back at THIS module's
    top level would be circular. Importing here, inside the function, is
    safe because by the time any record is dispatched ``tool_loop`` has
    already finished loading.
    """
    from brain.bridge.cli_throttle import ThrottleDeferred
    from brain.chat import tool_loop

    kind = record.get("kind")
    if kind == "monologue":
        try:
            tool_loop.run_pass2_monologue(
                monologue_text=record["monologue_text"],
                visible_reply=record["visible_reply"],
                recent_user_msgs=tuple(record.get("recent_user_msgs", ())),
                persona_dir=persona_dir,
            )
        except ThrottleDeferred:
            raise  # #456/#473: "not now": stop the drain before the pop; the record stays at the head
        except Exception:  # noqa: BLE001 — an item failure must not kill the drain
            log.error(
                "pass2_queue item failed (id=%s, kind=monologue); continuing",
                record.get("id"),
                exc_info=True,
            )
    elif kind == "attunement":
        from brain.attunement.store import BufferTurn

        try:
            buffer_slice = [
                BufferTurn(id=bt["id"], content=bt["content"])
                for bt in record.get("buffer_slice", ())
            ]
            tool_loop._run_attunement_pass2(
                persona_dir,
                record["turn_id"],
                record["user_message"],
                record["reply_text"],
                buffer_slice,
            )
        except ThrottleDeferred:
            raise  # #456/#473: as above
        except Exception:  # noqa: BLE001 — an item failure must not kill the drain
            log.error(
                "pass2_queue item failed (id=%s, kind=attunement); continuing",
                record.get("id"),
                exc_info=True,
            )
    elif kind == "test_probe":
        fn = _test_side_effects.pop(record.get("id"), None)
        if fn is not None:
            try:
                fn()
            except Exception:  # noqa: BLE001 — an item failure must not kill the drain
                log.error(
                    "pass2_queue item failed (id=%s, kind=test_probe); continuing",
                    record.get("id"),
                    exc_info=True,
                )
    else:
        log.error(
            "pass2_queue: unknown record kind %r (id=%s); dropping",
            kind,
            record.get("id"),
        )


def drain_all_locked(
    persona_dir: Path,
    *,
    should_pause: Callable[[], bool] | None = None,
    on_progress: Callable[[int, int], None] | None = None,
    time_budget_s: float | None = None,
) -> int:
    """Drain the persisted queue for ``persona_dir``; return the count run.

    Cross-process drain exclusivity (S77): takes ``pass2_drain.lock``
    (non-blocking). If another process already holds it, returns 0
    immediately — the queue is left completely untouched, not merely
    unmodified (no peek happens at all).

    Loop shape: for each queued item, dispatch it, THEN pop-and-persist its
    removal (S64), THEN check ``on_progress``/``should_pause``/
    ``time_budget_s`` — all checked AFTER every item including the first,
    never before or during one (round-6 wording fix). A single item whose
    own duration exceeds the entire ``time_budget_s`` still runs to
    completion before the budget is ever seen as exceeded — the real
    worst-case bound is ``time_budget_s`` + one item's duration, not
    ``time_budget_s`` alone (round-7 minor).
    """
    persona_dir = Path(persona_dir)
    with file_lock(persona_dir / "pass2_drain", blocking=False) as acquired:
        if not acquired:
            return 0  # another process is already draining (S77) — leave the queue alone
        start = time.monotonic()
        done = 0
        total = _queue_len_locked(persona_dir)
        while True:
            item = _peek_head_locked(persona_dir)
            if item is None:
                break
            # A refusal from the item ("not now", #456/#473) propagates out of _dispatch before the pop below,
            # so the item stays at the head of the saved queue for a later drain.
            _dispatch(item, persona_dir=persona_dir)
            # PASS2-AT-LEAST-ONCE: if the process dies between _dispatch()
            # returning (the item's effects already applied) and this
            # removal being persisted, this item re-runs on restart (one
            # extra emotion nudge / budget count / pattern-evidence
            # increment, at most). Owner-accepted 2026-09-26: "the odds of
            # it happening are tiny, the consequence if it happens are
            # small." See #240 (emotion-system untangle) for the durable
            # fix.
            _pop_by_id_locked(persona_dir, item["id"])
            done += 1
            if on_progress is not None:
                on_progress(done, total)
            if should_pause is not None and should_pause():
                break
            if time_budget_s is not None and (time.monotonic() - start) > time_budget_s:
                break
        return done


def drain_in_own_thread(persona_dir: Path) -> None:
    """The body of pass 2's own short-lived thread (one per reply that queued work; the bridge starts it, see
    ``server._start_pass2_drain_after_reply``). Runs on that thread, never the supervisor's.

    Waits for no reply in flight (the app's existing wait), takes the background slot (when another job holds it, waits for
    its release on a notification, no polling), drains the queue with the same step as ever, and ends. Between items it
    checks only a reply or a stop (``reply_gate_open``), never the heartbeat. A reply that stops the drain with work left
    makes it wait again; it ends when the queue is empty, a stop was requested, another process holds the drain lock
    (``drain_all_locked`` returned 0), the reply gate cannot answer (fails closed: no spinning on it), or an item raised
    a refusal (``ThrottleDeferred``: expired login, stopping): that item stays at the head of the saved queue and waits for
    the next reply's thread or the next start (there is no retry trigger by design).

    Edge (L2 item 32): an item queued in the instant before an earlier thread lets go of the drain lock gets a ``drained == 0``
    from its own thread. The earlier thread looks at the queue length again after its drain returns, so it takes that item;
    what remains is another process's enqueue after that look, picked up by the next reply's thread or the next start.

    As in ``drain_all_locked``, the reply gate is looked at after an item, so a reply that starts after the slot was taken
    still lets the first item run.

    Failures: any other exception is logged and ends the thread; the queue stays saved (an item is popped only after it ran).
    """
    from brain.bridge import background_jobs, cli_throttle

    persona_dir = Path(persona_dir)
    refused_with_free_slot = False
    try:
        while not cli_throttle.shutdown_requested():
            # Replies admitted before a stop run to completion, so a thread parked here ends when that reply ends.
            cli_throttle.wait_for_no_reply_in_flight()
            with cli_throttle.background_slot(lull_required=False) as slot:
                if slot:
                    with background_jobs.running("pass2"):
                        drained = drain_all_locked(
                            persona_dir, should_pause=lambda: not cli_throttle.reply_gate_open()
                        )
                    log.info("pass-2 thread: drained=%d", drained)
                    if drained == 0 or _queue_len_locked(persona_dir) == 0:
                        return
                    refused_with_free_slot = False
                    continue
            if cli_throttle.reply_in_flight():
                continue  # a reply started between the wait and the slot: wait for it
            if cli_throttle.wait_for_background_slot():
                refused_with_free_slot = False
            elif refused_with_free_slot:
                return  # refused twice in a row with a free slot and no reply: the gate fails closed; do not spin
            else:
                refused_with_free_slot = True  # the slot was released just after the refusal: try once more
    except cli_throttle.ThrottleDeferred as exc:
        # Accepted edge (principles P4; #650 / draft PR #655, commit note on the bug round step 6 commit): after a
        # refusal such as an expired login, this thread ends and the refused item waits at the head of the saved queue for
        # the next reply's thread or the next start. Nothing retries it in between, by design: a retry trigger would be a
        # new mechanism. Rare (a login that expired while work was queued) and nothing is lost, the item stays saved.
        log.info("pass-2 thread ended: %s; the queue stays saved", exc)
    except Exception:  # noqa: BLE001 - the thread must not die loudly; the queue stays saved
        log.exception("pass-2 thread failed; the queue stays saved")


def drain_pending(persona_dir: Path, max_items: int | None = None) -> int:
    """Synchronous drain (test helper / on-demand): drains up to
    ``max_items`` (or the whole queue) via ``drain_all_locked``."""
    if max_items is None:
        return drain_all_locked(persona_dir)
    remaining = max_items

    def _stop_after_max() -> bool:
        nonlocal remaining
        remaining -= 1
        return remaining <= 0

    return drain_all_locked(persona_dir, should_pause=_stop_after_max)


def reset(persona_dir: Path | None = None) -> None:
    """Test helper: clear test side effects; if ``persona_dir`` is given,
    empty its persisted queue file too."""
    _test_side_effects.clear()
    if persona_dir is not None:
        persona_dir = Path(persona_dir)
        with _lock, file_lock(_queue_path(persona_dir)):
            _save_queue_unlocked(persona_dir, [])


def _queue_size(persona_dir: Path) -> int:
    """Test helper: current number of items in the persisted queue."""
    return _queue_len_locked(Path(persona_dir))
