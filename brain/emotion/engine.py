"""The emotion engine's interface and its drain (Engine 0 #575, hooks Engine 3 #578, drain and shadow engine Engine 4 #579).

Every public call exists with its final signature, so the code that calls the engine can be written and tested before the
engine behind every call exists.

Real now:
- `half_life`, the lookup of an emotion's half-life in days (her vocabulary through `vocabulary_access.lookup`, then
  `dev_constants.EMOTION_HALF_LIFE_DAYS`, then `EMOTION_DEFAULT_HALF_LIFE_DAYS`), and `is_live()`, which is True once the
  state holds `switch_over_at` (nothing writes it until the switch-over; there is no switch file: "switched" is read off the
  state, `engine_files.switch_over_state`). A state that exists but cannot be read is not switched (owner 2026-11-05); only a
  `switch_over_at` that was seen is remembered.
- The four hooks. A memory's own emotions (`on_memory_committed`, `on_emotions_assigned`, and the start-only date event
  that the commit hook makes for a row that counts for nothing) are APPLIED to the state under the engine's lock when the
  memory is written (`_apply_direct`, or once per `batch()` block). A showing (`on_memory_shown`) and a chat change
  (`fold_change`) are APPENDED to the queue (`state/emotion_pending.jsonl`), and `note_active` folds them later. A hook never
  raises into the write that called it. Everything an event needs is worked out before the lock is taken, and nothing inside
  the lock hold touches a model.
- `note_active(now)`, the drain and the day close, and the one apply step both it and the direct apply run (`_run_apply`):
  load the state, recovery first when it came from a backup copy (`engine_rebuild.catch_up`), fold the events in time order
  with the days closing, prune, save once. The drain consumes the queue by position (`EngineState.queue_line`), then empties
  the queue file; it never deletes it.
- `read()` and `status()`: the readings and whether the state is current. Reads never write and never take the lock.
- `batch()`: a bulk writer's block; the events of its hooks apply once, when the outermost block ends.

Shadow mode (the phase before the switch-over, the state of every persona until its first start under Engine 6): the engine
writes a shadow `state/`, nothing reads it, `faded_value` returns the stored value, no change-log line is written and nothing
rebuilds.

The switch-over and the live engine (Engine 6, #584):
- `ensure_ready()` (the module function `ensure_engine_ready(persona_dir)` calls it): at a persona's first start it runs the
  one-time x10 fix of small feelings (`nudge_scale_fix`: database rows and queued `making` candidates), then rebuilds the state from the last 30 days under the engine lock
  (`engine_rebuild.rebuild`, whose one verified state write records `switch_over_at` as the switch-over's last step). A state
  that exists but cannot be read is decided from the database's own record of the x10 fix (owner S79, Planning B31 SW4): the
  same two steps run, and the first rebuild writes a fresh state in place of the unreadable one (owner S88: it is simply
  replaced; the normal backup rotation moves the old file into `.bak1`). A start is skipped with one warning, and retried at
  the next start, when `memories.db` cannot be read either, or when the rebuild's own state write fails with an I/O error on
  such a state. Any other failure raises `EngineStartupError`. It runs in the rebuild process (`nell supervisor rebuild`,
  `cli._supervisor_rebuild_handler`, S107): the bridge and the commands no longer call it, their starter runs the child first
  (`daemon.run_rebuild_step`, `daemon._rebuild_under_lock`). An engine lock held by another process (a rebuild, a hook, a drain)
  is waited for, one `EMOTION_LOCK_WAIT_S` step after another, until it comes: there is no stop check and no limit (S101, "the
  startup waits until the rebuild is finished"); only `recovery_rebuild` (the supervisor job) waits one step and raises.
- `faded_value(memory, emotion)` fades the stored value by the memory's age, counted from its creation or from the switch-over
  time when that is later (before the switch it does not fade), and holds the result to 0-10 (a stored negative reads as 0).
  It raises `KeyError`, naming the memory id and the emotion, when the memory has no such emotion: "absent" is for the caller
  to decide, never a 0.0.
- `memory_feelings(memory)` is the one read of a memory's feelings, peak and score (`engine_utils.memory_feelings` with this
  engine's half-lives, switch time and clock). Its fade is the same one copy `faded_value` uses.
- `needs_recovery()` and `recovery_rebuild()`: a live persona whose state is missing or unreadable is rebuilt from its rows.
- `fold_change` also writes a change-log line once the persona is live (after the queue append succeeded) and returns a
  `HookOutcome`: whether the change reached the queue, and the failure class when it did not.

Callers use the receiver form `engine.engine_for(persona_dir).<call>` and import the module
(`from brain.emotion import engine`), not its names, so one patch reaches every call site.
"""

from __future__ import annotations

import functools
import logging
import threading
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple, NoReturn

from brain import dev_constants
from brain.emotion import (
    engine_files,
    engine_rebuild,
    nudge_scale_fix,
    persona_loader,
    vocabulary,
    vocabulary_file,
)
from brain.emotion.engine_files import VocabularyHalfLives
from brain.emotion.engine_utils import (
    EngineState,
    Event,
    MemoryFeelings,
    close_days,
    counted_kind,
    day_of,
    faded_emotion,
    feels_high_from,
    fold_event,
    fold_guarded,
    half_life_of,
    larger_rowid,
    memory_feelings,
    resolve_emotions,
    rewind_due,
    rewind_future_day,
    shift_for,
    source_modifier,
)
from brain.health.anomaly import BrainIntegrityError
from brain.health.json_io import MAYBE_NEWER
from brain.utils import file_ops
from brain.utils.file_lock import LockTimeoutError
from brain.utils.log_throttle import count_throttled, warn_throttled
from brain.utils.time import lenient_utc

if TYPE_CHECKING:
    from brain.memory.store import Memory

logger = logging.getLogger(__name__)

_UNSET = object()  # no clean drain yet: the early-out may not fire

# The `what` of an `EngineStartupError` raised when the engine lock does not come: a `recovery_rebuild` (its one wait, the
# supervisor job) or a lock file that cannot be opened. The start-up rebuilds wait for the lock instead (`wait_for_lock`).
ENGINE_LOCK_STEP = "the engine lock"

# The short plain reasons the rebuild notice shows for each way a start-up step fails (Hana's 11-18b point 2; placeholders on the
# owner's wording list, one each; the window puts one after "could not be brought up to date: "). The raw error is only in the log
# line each failing site already writes, never in the notice.
_REASON_INTEGRITY = "the memory database failed its check"
_REASON_X10 = "rescaling the saved feelings failed"
_REASON_FIRST_REBUILD = "rebuilding the saved feelings failed"
_REASON_ROLL_FORWARD = "bringing the saved feelings up to date failed"  # a switched persona gets no notice, so this is never shown
_REASON_LOCK = "the saved feelings could not be opened for the update"
_REASON_UNREADABLE = "the saved feelings and the memory database could not be read"
_REASON_UNWRITABLE = "the rebuilt feelings could not be written to disk"


class Reading(NamedTuple):
    """One feeling as `read()` reports it: the short and long averages, their difference, and the shift."""

    short: float
    long: float
    difference: float
    shift: int


def short_values(readings: Mapping[str, Reading]) -> dict[str, float]:
    """The short average of each present feeling, by name: the map every reader of "how she feels now" works from.

    A new dict each call, in the readings' order. Callers write `engine.short_values(engine.engine_for(persona_dir).read())`
    so a patch of `engine_for` still reaches them.
    """
    return {name: reading.short for name, reading in readings.items()}


class EngineStatus(NamedTuple):
    caught_up: bool
    reset_at: datetime | None


class EngineStartupError(Exception):
    """The engine could not be made ready. `what` names the step that failed, `cause` why."""

    def __init__(self, what: str, cause: object) -> None:
        super().__init__(what, cause)
        self.what = what
        self.cause = cause

    def __str__(self) -> str:
        return f"{self.what}: {self.cause}"


def _utcnow() -> datetime:
    return datetime.now(UTC)


@dataclass(frozen=True)
class HookOutcome:
    """What `fold_change` (and the guard after a swallowed failure) tells its caller about one change.

    `queued` is True only when the change reached the queue (the append that makes it reach her emotions). When it is
    False, `failure` says why, and only then: it is `LockTimeoutError` (the engine lock wait ran out), `OSError` (the
    engine's folder or a file refused us, or the queue append returned False) or `Exception` (a bug in the hook). `failure`
    None with `queued` False is a change dropped whole because none of its names was kept by the name check (a name the gate
    refuses, or a new name with no bridge to add it); nothing failed.

    `failure` is the class that picks the caller's reason row. `error` and `file` are the detail for the caller's log line,
    and only ever accompany a `failure`: `error` is the exception the guard swallowed (its class, text, filename and
    traceback); `file` is the file a queue append that RETURNED False was appending to (the append swallows its own error
    and says only "False"; the cause is in the engine's own log line, which can be throttled). Neither takes part in
    equality, so two outcomes are equal when `queued` and `failure` are.
    """

    queued: bool
    failure: type[BaseException] | None = None
    error: BaseException | None = field(default=None, compare=False)
    file: Path | None = field(default=None, compare=False)


def _never_raises(hook: Callable[..., Any]) -> Callable[..., Any]:
    """Make a hook unable to raise into the write that called it (E6.9): the one guard of all four hooks.

    Three outcomes. A `LockTimeoutError` is the engine lock not coming within its wait (a drain, a rebuild or a wedged
    holder has it): the event is not recorded or applied, one throttled line says so. Any other `OSError` is the engine's
    folder or the lock's file refusing us (a read-only or full disk, a share that went away). It stays true for every write
    until the cause is fixed, so it is logged once per interval, without a traceback (`count_throttled`). Anything else is a
    bug in the hook: one error line with the traceback, every time.

    The guard returns what the hook returned, and after a swallowed failure a `HookOutcome(False, <the class of the
    outcome above>, <the exception>)`: `LockTimeoutError`, `OSError` or `Exception`. Only `fold_change` has a caller that reads it
    (`reconcile_self_read`); the other three hooks and the extractor's call ignore it.
    """

    @functools.wraps(hook)
    def guarded(self: EmotionEngine, *args: object, **kwargs: object) -> Any:
        try:
            return hook(self, *args, **kwargs)
        except LockTimeoutError as exc:
            # Before `except OSError`: `LockTimeoutError` IS an `OSError` (a `TimeoutError`), and a lock wait that ran out is
            # not a disk fault. Its own throttle key, so neither line hides the other.
            count_throttled(
                logger,
                f"engine:lock_wait:{self.persona_dir}",
                logging.ERROR,
                "emotion engine: %s gave up on the engine lock (%s); its event was not recorded or applied",
                hook.__name__,
                exc,
            )
            return HookOutcome(False, LockTimeoutError, exc)
        except OSError as exc:
            count_throttled(
                logger,
                f"engine:hook:{self.persona_dir}",
                logging.ERROR,
                "emotion engine: %s could not record its event (%s: %s)",
                hook.__name__,
                type(exc).__name__,
                exc,
            )
            return HookOutcome(False, OSError, exc)
        except Exception as exc:
            logger.error("emotion engine: %s failed; its event is lost", hook.__name__, exc_info=True)
            return HookOutcome(False, Exception, exc)

    return guarded


class EmotionEngine:
    """The engine for one persona directory. Get it through `engine_for(persona_dir)`."""

    def __init__(self, persona_dir: Path, *, now: Callable[[], datetime] = _utcnow) -> None:
        self.persona_dir = Path(persona_dir)
        self._now = now
        self._vocabulary = VocabularyHalfLives(self.persona_dir)
        # The parsed state, kept by the state file's stat key (RD6): the hooks read the stored `persona_start_at` through it
        # without a lock. Owned here; `read()` and `status()` and the drain's early-out read the state through this same cache.
        self._state_cache = engine_files.StateCache(self.persona_dir)
        # The switch-over time of a persona whose state was SEEN holding `switch_over_at`, kept for the life of the instance; None
        # until then. The instance is live exactly when this is set. Not switched and unreadable answers are never kept.
        self._switch_over_at: datetime | None = None
        # Per-instance state of the apply step, all of it in memory (a second process has its own):
        self._catch_up_failed = False  # set by a failed recovery or an unreadable live state; cleared by a state load or write
        self._failure_logged_days: dict[str, str | None] = {}  # failure kind -> the local day it was last logged for (once per active day, per kind)
        self._last_queue_key: object = _UNSET  # the queue file's stat key as this instance's last clean drain left it
        self._warned_names: set[str] = set()  # unregistered emotion names `read()` already named, once per name
        self._refresh_logged: set[str] = set()  # distinct refresh failures `read()` already logged
        self._batch = threading.local()  # `events` is a list while this thread is inside `batch()`, else absent or None

    # --- hooks the memory store and the extractor call ------------------------------------------------
    #
    # A hook never raises (`_never_raises`). Its steps: the cheap `counted_kind` test first; everything the event needs is
    # worked out BEFORE the lock is taken (the row, the trust lookup, the half-lives, the faded values). A memory's own
    # emotions (commit, assigned, the start-only date event) are then applied directly (`_apply`); a showing and a change are
    # appended to the queue (`_queue`) under the lock. Nothing inside the lock hold except the catch-up of a recovery touches
    # `memories.db`, and nothing touches a model.

    @_never_raises
    def on_memory_committed(self, memory: Memory) -> None:
        kind = counted_kind(memory)
        if kind is None:
            self._apply_start_if_needed(memory.created_at)
            return
        emotions = self._resolved_faded(memory, check_names=False)  # the store checked the row before writing it
        if not emotions:  # nothing to fold, but the row's date still reaches the persona's start (B02.6)
            self._apply_start_if_needed(memory.created_at)
            return
        self._apply(
            Event(
                kind="commit",
                at=memory.created_at,
                memory_id=memory.id,
                emotions=emotions,
                modifier=self._modifier(memory, kind),
                climax=self._stored_climax(memory),
                rowid=memory.rowid,
            )
        )

    @_never_raises
    def on_emotions_assigned(self, memory: Memory) -> None:
        kind = counted_kind(memory)
        if kind is None:
            return
        emotions = self._resolved_faded(memory, check_names=False)  # the store checked the emotions before writing them
        if not emotions:
            return
        self._apply(
            Event(
                kind="assigned",
                at=memory.created_at,
                memory_id=memory.id,
                emotions=emotions,
                modifier=self._modifier(memory, kind),
                rowid=memory.rowid,
            )
        )

    @_never_raises
    def fold_change(self, emotions: Mapping[str, float], at: datetime | None, source: str) -> HookOutcome:
        """Queue a signed chat change and say whether it reached the queue (`HookOutcome`); never raises (`_never_raises`).

        Names go through `vocabulary_access.names_used`: in the bridge a name she does not have is added as a placeholder entry and
        folded; with no bridge (a command process) it is dropped. A change left with no name is dropped whole: `HookOutcome(False)`, nothing failed. A queue append
        that returned False is `HookOutcome(False, OSError, file=<the queue file>)` (the append logged why). A failure the
        guard swallows is its outcome, carrying the exception itself. The kindled-facing tool (`reconcile_self_read`) reads this; the extractor's call ignores it.
        """
        amounts = resolve_emotions(emotions, signed=True, check=self.persona_dir)
        if not amounts:  # an empty change folds nothing
            return HookOutcome(False)
        queued = self._queue(Event(kind="change", at=at if at is not None else self._now(), emotions=amounts, source=source))
        if queued:
            return HookOutcome(True)
        return HookOutcome(False, OSError, file=engine_files.queue_path(self.persona_dir))

    @_never_raises
    def on_memory_shown(self, memory: Memory, at: datetime | None) -> None:
        kind = counted_kind(memory)
        if kind is None:
            return
        emotions = self._resolved_faded(memory)
        if not emotions:
            return
        self._queue(
            Event(
                kind="showing",
                at=at if at is not None else self._now(),
                memory_id=memory.id,
                emotions=emotions,
                modifier=self._modifier(memory, kind),
            )
        )

    def _resolved_faded(self, memory: Memory, *, check_names: bool = True) -> dict[str, float]:
        """The memory's emotions as the engine folds them: faded, names canonical, each held to 0-10, bad values dropped.

        A name whose faded value cannot be worked out is left out with a log line, so one bad name does not stop the others.
        The memory is read, never changed. This is `memory_feelings(memory, check_names=check_names).feelings`, as a copy.
        `check_names=False` is for a row the store has just checked, and for a stored row replayed under the lock (spec section 7:
        an unknown name on a stored memory is kept, and no call to the bridge is made under the lock).
        """
        return dict(self.memory_feelings(memory, check_names=check_names).feelings)

    @staticmethod
    def _stored_climax(memory: Memory) -> float:
        """The memory's STORED climax value (the climax test is on the stored value, the fold uses the faded one), 0.0 if none."""
        stored = {name: value for name, value in memory._stored_emotions.items() if isinstance(name, str) and vocabulary.canonical_name(name) == "climax"}
        return resolve_emotions(stored, check="tidy").get("climax", 0.0)  # `climax` is a framework name: nothing to ask

    def _modifier(self, memory: Memory, kind: str, *, trust_memo: dict[str, float] | None = None) -> float:
        """The source modifier: trust is asked for a peer memory that names its peer, and is 0.0 otherwise.

        `trust_memo` is the memo of one catch-up or rebuild (`_replay_modifier_with_memo`: a peer is asked once per call); a
        hook passes none and asks once per event.
        """
        trust = 0.0
        peer_id = memory.metadata.get("peer_id")
        if kind == "peer" and isinstance(peer_id, str) and peer_id:
            trust = self._trust_in(peer_id, trust_memo)
        return source_modifier(memory, trust)

    def _trust_in(self, peer_id: str, memo: dict[str, float] | None) -> float:
        """How far the persona trusts `peer_id`, the one place that calls `engine_files.peer_trust`.

        The kindled-link accessor answers 0.0 for no database, no row, a database error or an unreadable row. Any read fault in it,
        a permission fault on its database path included, is answered 0.0 there, so this guard is a second safety net:
        anything else it raises becomes 0.0 here, the lowest weight, with a throttled warning: a raise would drop a hook's
        event (`_never_raises`), fail a catch-up, or, inside a rebuild's replay, skip the peer's row for good (a first rebuild
        cannot repair that later).
        """
        if memo is not None and peer_id in memo:
            return memo[peer_id]
        try:
            trust = engine_files.peer_trust(self.persona_dir, peer_id)
        except Exception as exc:  # noqa: BLE001 - the floor weight instead of a lost event or a skipped row; logged below
            warn_throttled(
                logger,
                f"engine:peer_trust:{self.persona_dir}:{type(exc).__name__}",
                "emotion engine: the trust in a peer could not be read (%s: %s); the lowest weight is used for it",
                type(exc).__name__,
                exc,
            )
            trust = 0.0
        if memo is not None:
            memo[peer_id] = trust
        return trust

    def _start_needed(self, created_at: datetime) -> bool:
        """True when the persona's stored start date is missing, unreadable (a state that cannot be read reads as none) or later than this row's date.

        Read through the cache with no lock. The check only says "not needed" from a stored start that is already at or
        before the row's date, and the fold keeps the earliest date it has seen (a min-fold, `fold_event`), so a state
        replaced meanwhile cannot make that verdict wrong.
        A backup copy of the state is older, so its start is never earlier than the main file's: it can only add a duplicate
        start event, which the drain's min-fold makes harmless.
        """
        created = lenient_utc(created_at)
        if created is None:
            return False
        state = self._state_cache.get().state
        return state is None or state.persona_start_at is None or created < state.persona_start_at

    def _apply_start_if_needed(self, created_at: datetime) -> None:
        """Apply the start-only event when the stored start date is missing or later than the row's.

        The start-only event is a memory's own date event: a direct apply, like a commit (design 2.8, Hooks step 3, of `docs/source-spec/2026-10-28-emotion-rework-ThinkerOfThoughts-half-design.md`). It carries no memory id,
        so recovery never skips it; its min-fold is idempotent.
        """
        if self._start_needed(created_at):
            self._apply(Event(kind="start", at=created_at))

    def _queue(self, event: Event) -> bool:
        """Append `event` (a showing or a chat change) to the queue, holding the engine's lock for the append only. True if it was queued.

        Accepted edge (E2, R12, owner 2026-10-21: "treat it as a fairly minor edge case, noted in code"): an entry can be lost
        (a failed append, a hook that raised, a lock wait that timed out, a crash between the commit and this append, a line
        damaged by an unclean stop). `state_lock` is the bounded acquisition: a hook's caller does not wait for ever, and the
        guard (`_never_raises`) handles its `LockTimeoutError`. It is not recovered. A lost entry is a minor edge while
        appends succeed; a fault that persists loses every entry for as long as it lasts, and the log line is then the only
        signal. `append_event` logs a failed append and returns False; that result is returned here, and `fold_change` passes
        it on to its caller (a chat change that was not queued is reported, not folded).

        A chat change of a LIVE persona also goes to the change log, inside the same lock hold, AFTER the queue append
        succeeded: a rebuild replays it from there, because the queue is emptied at a rebuild. The queue comes first so a
        change that did not reach the queue leaves nothing in either file, and the caller's retry cannot leave a second copy.
        Accepted edges that remain (E7.18, `engine_rebuild.py`, and design 2.10: "the change still folds through the queue, so
        only a later rebuild loses it"): the change-log append failing alone, or a crash between the two appends, leaves the
        change folding live with no change-log line. A failure of the change-log step is logged and never turns a queued
        change into a reported loss.
        """
        with engine_files.state_lock(self.persona_dir):
            to_log = event.kind == "change" and self.is_live()
            queued = engine_files.append_event(self.persona_dir, event)
            if queued and to_log:
                try:
                    engine_files.append_change(self.persona_dir, event)
                except Exception:  # noqa: BLE001  the change is queued: report that, and say here what was lost
                    logger.error("emotion engine: the change log line of a queued change was not written", exc_info=True)
            return queued

    # --- the direct apply and the batch scope --------------------------------------------------------

    def _apply(self, event: Event) -> None:
        """Apply a memory's own event now, or, inside this thread's `batch()` block, collect it for the block's end."""
        pending = getattr(self._batch, "events", None)
        if pending is not None:
            pending.append(event)
            return
        self._apply_direct([event])

    def _apply_direct(self, events: list[Event]) -> None:
        """The direct apply (design 2.8, Hooks step 3, and "A failed direct apply", of `docs/source-spec/2026-10-28-emotion-rework-ThinkerOfThoughts-half-design.md`): under the engine lock, the drain's own apply step on `events` (no queue write).

        Never raises: the memory is already saved (R8) and a failure here only costs its emotions. The clock is read once,
        inside the lock.

        Accepted edges (design section 6), the code comments the design asks for here:
        - S42 (E6.14 case 1): a writer that committed its memory and then waited at the lock while a recovery ran, and that
          recovery counted that memory, applies it again: in that overlap one memory's emotions count twice (one extra entry in
          the short and long averages). No stored catch-up range is added.
        - F-DA: a failed direct apply while the state is still readable (a failed save, a crash between the memory's commit and
          this apply, a lock wait that timed out, which includes a wait behind a recovery, a batch lost in a crash) leaves the
          memory saved and nothing applies its event again: one memory's emotions are missing from the short and long averages
          until the next rebuild folds its row. Not recovered, not retried, no issue.
        - A commit event that the recovery's catch-up already counts gets no climax reset: a replay gives none (E4.2, E5.19),
          so the first write to meet a corrupted state, if its memory has stored climax 7 or more, is folded without one and
          its own apply is skipped (`_run_apply`, the skip of `skip_ids`).
        - A day can close while a queued event dated in it still waits (E5.13): the apply closes days up to now.
        """
        try:
            with engine_files.state_lock(self.persona_dir):
                self._run_apply(events, drain=False, now=self._now())
        except LockTimeoutError as exc:
            count_throttled(
                logger,
                f"engine:apply_lock:{self.persona_dir}",
                logging.ERROR,
                "emotion engine: a memory's emotions were not applied, the engine lock did not come (%s); the memory is saved",
                exc,
            )
        except OSError as exc:
            count_throttled(
                logger,
                f"engine:apply_os:{self.persona_dir}",
                logging.ERROR,
                "emotion engine: a memory's emotions were not applied (%s: %s); the memory is saved",
                type(exc).__name__,
                exc,
            )
        except Exception as exc:
            warn_throttled(
                logger,
                f"engine:apply:{self.persona_dir}:{type(exc).__name__}",
                "emotion engine: a memory's emotions were not applied, an unexpected %s; the memory is saved",
                type(exc).__name__,
            )

    @contextmanager
    def batch(self) -> Iterator[None]:
        """A bulk writer wraps its loop in this block: its hooks' events apply ONCE, when the outermost block ends.

        Inside the block, on this thread, the commit, assigned and start-only hooks add their event to a list and apply
        nothing; the outermost block's end (normal or by an exception, which goes on out unchanged) runs one direct apply on
        the whole list: one lock hold, the events in time order with the days closing, one save. Nested blocks join the
        outermost. A hook on another thread, or outside a block, applies directly. A crash inside a block loses the block's
        events from the engine until a rebuild (accepted edge F-DA).
        """
        local = self._batch
        depth = getattr(local, "depth", 0)
        if depth == 0:
            local.events = []
        local.depth = depth + 1
        try:
            yield
        finally:
            local.depth -= 1
            if local.depth == 0:
                collected, local.events = local.events, None
                if collected:
                    self._apply_direct(collected)

    # --- the one apply step (the drain and the direct apply) -----------------------------------------

    def _mark_failed(self, why: str, now: datetime, *, exc: BaseException | None = None, kind: str = "apply") -> None:
        """A live persona's state cannot be used: set the catch-up-failed flag (it empties `read()`), log once per active day.

        Nothing is written, the queue and its position are kept, and a memory stays saved. The retry is the next call: a failed
        live catch-up reruns on every tick with the lock held (the cost named in design 2.8, "Recovery first"). The once-a-day
        throttle is per `kind`: the apply step's report ("the state is missing") and the recovery job's report (why the rebuild
        failed) are different lines, and one must not hide the other.
        """
        self._catch_up_failed = True
        try:
            day = day_of(now)
        except (OverflowError, OSError, ValueError):
            day = None
        if day is None or self._failure_logged_days.get(kind) != day:
            self._failure_logged_days[kind] = day
            logger.error(
                "emotion engine: %s; nothing is applied until a state write succeeds, the queue and its position are kept",
                why,
                exc_info=exc,
            )

    def _replay_emotions(self, memory: Memory) -> Mapping[str, float]:
        """What the catch-up folds for a stored row: its faded emotions when it counts, nothing when it does not."""
        return self._resolved_faded(memory, check_names=False) if counted_kind(memory) is not None else {}

    def _replay_modifier_with_memo(self) -> Callable[[Memory], float]:
        """The `modifier_of` of ONE catch-up or rebuild: a peer's trust is asked once, the memo is a dict of this call.

        Each call of a catch-up or a rebuild makes its own (they run under the engine lock, and a kindled-link read per peer row
        is a database open under that lock); the dict is dropped with the closure when the call ends, success or failure. It is
        not kept on the instance, so a later call asks again.
        """
        trust_memo: dict[str, float] = {}

        def modifier_of(memory: Memory) -> float:
            kind = counted_kind(memory)
            return self._modifier(memory, kind, trust_memo=trust_memo) if kind is not None else 1.0

        return modifier_of

    def _fold_events(self, state: EngineState, events: list[Event], now: datetime, skip_ids: frozenset[str]) -> list[Event]:
        """Fold `events` in time order, each with the days closing first; the events that folded (empty: none did).

        A commit or assigned event of a memory the recovery already counted (`skip_ids`), or already folded in this same
        apply (E6.7: two events for one id in a batch), folds once at most; a showing is never skipped, and a start-only
        event has no memory id, so it is never skipped (its min-fold is idempotent). An event that raises is put back and
        skipped (`fold_guarded`), and the others still fold.
        """
        applied: list[Event] = []
        folded_ids: set[str] = set()
        for event in sorted(events, key=lambda e: e.at):
            memory_id = event.memory_id if event.kind in ("commit", "assigned") else None
            if memory_id is not None and (memory_id in skip_ids or memory_id in folded_ids):
                continue

            def step(event: Event = event) -> None:
                close_days(state, min(event.at, now))
                fold_event(state, event, now)

            if fold_guarded(state, step, f"{event.kind} event at {event.at}", key=f"engine:fold:{self.persona_dir}"):
                applied.append(event)
                if memory_id is not None:
                    folded_ids.add(memory_id)
        return applied

    def _run_apply(self, events: list[Event], *, drain: bool, now: datetime) -> None:
        """The one apply step of the drain and the direct apply. The caller holds the engine lock (it is not re-entrant).

        Steps (spec 3.1 S4): (2) read the state, recovery first when it came from a backup copy, then (for the drain) read the
        queue by position; (3-5) fold the events in time order with `close_days` before each and once at `now`, prune the
        change-log files and the repeat list. `rows_through` rises to the highest rowid among the events that folded (an event
        with no row leaves it; the rowid comes from the original event, because the queue form has none); (6) one `save_state`,
        with the queue position, when anything was read, folded or
        closed, when a catch-up ran, or (the drain) when the stored position is above 0 over a queue with no lines (a stale
        position, saved as 0); (7) the drain then empties the queue file and saves position 0. Before step (3) the drain keeps the
        damaged queue lines the read returned aside (`engine_files.keep_queue_damaged_aside`, #838 4.6); a direct apply never does. A state that exists but cannot be
        read, or a backup whose catch-up failed, is never replaced here: a persona this instance has seen switched over is marked
        failed and left to the recovery job, and any other persona's pass is skipped with its queue kept (`_skip_unreadable_pass`;
        Planning B31 SW4), the first rebuild at the next start deciding from the database's x10 record. A direct apply passes `events` (its own, with
        `drain=False`) and writes no queue and reads none except the catch-up's one read. `now` is held to the loaded
        `saved_at` for the whole step, so a clock read before a wait for the lock cannot rewind the state, and `saved_at`
        never moves backwards (a clock set back does not drag it back, by design), with one exception: a clock set forward
        and then corrected (#660). The step first runs `rewind_future_day` with a clock read under the lock; when it changes the
        state, the step runs at that clock (so `saved_at` comes back), the rewind counts as no day close (it prunes nothing),
        and the state is saved.
        """
        persona = self.persona_dir
        when = lenient_utc(now)
        if when is None:
            raise ValueError(f"now is not a usable time: {now!r}")
        now = when
        if drain:
            self._last_queue_key = _UNSET  # set again only by a drain that ends clean
        loaded = engine_files.read_state(persona)
        state = loaded.state
        skip_ids: frozenset[str] = frozenset()
        queue_read: engine_files.QueueRead | None = None
        caught_up = False
        copy_saved_at = state.saved_at if state is not None else None  # as loaded, for the report of a catch-up
        rewound = False
        pre_day = state.active_day if state is not None else None  # the active day as it stood BEFORE this step's own closes
        if state is None:
            if self._switched(loaded):
                self._mark_failed(f"the emotion state is {loaded.problem}", now)
                return
            # A persona this instance has not seen switched over starts from an empty state when there is no state file (E6.17);
            # that is nothing to save by itself. A state that exists but cannot be read is NEVER replaced here (Planning B31
            # SW4, owner S79): the pass is skipped and the queue and its position are kept, so nothing is lost and nothing is
            # started empty. The first rebuild at the next start decides from the database's x10 record, writes a readable
            # state in place of the unreadable one (`engine_rebuild.rebuild`). A direct apply has no queue: its event is
            # dropped, and the row it came from is folded by that rebuild.
            if loaded.problem == "unreadable":
                self._skip_unreadable_pass()
                return
            state = EngineState()
        else:
            # A clock set forward and then corrected left the open day and `saved_at` in the future: bring them back, from a
            # clock read here, under the lock (#660). Otherwise `now` is held to `saved_at` as before.
            clock = lenient_utc(self._now()) or now
            clock = max(now, clock)
            rewound = rewind_future_day(state, clock)
            if rewound:
                now = clock
                pre_day = state.active_day  # a rewind is not a day close: it prunes no change-log file
            elif state.saved_at is not None:
                now = max(now, state.saved_at)
            if loaded.source == "main":
                self._catch_up_failed = False  # a readable main state ends a failure (a state repaired outside the engine)
            else:
                if state.switch_over_at is None and self._switch_over_at is not None:
                    # Edge (b) of `engine_files.switch_over_state`, narrowed (Planning B28 Q18): this process has SEEN the
                    # persona switched over and the copy it fell back to predates the switch-over. Put the known value back
                    # so the save below (through `save_state`) does not un-switch the persona for the next start.
                    logger.warning(
                        "emotion engine: the backup copy of the emotion state has no switch_over_at; the %s this process has seen is put back into it before it is saved",
                        self._switch_over_at.isoformat(),
                    )
                    state.switch_over_at = self._switch_over_at
                # Recovery first (sfa S40). Known risk (RD7): the walk skips a main file with an I/O fault that outlasts the
                # shared read's own retries, and loads `.bak1`. That runs this recovery, which gives a close approximation of the
                # state, not the state: a longer hold or a real disk error can replace a good main with a replayed one.
                try:
                    queue_read = engine_files.read_queue(persona, from_line=0)
                    skip_ids = engine_rebuild.catch_up(
                        persona,
                        state,
                        now,
                        queued=queue_read.events,
                        emotions_of=self._replay_emotions,
                        modifier_of=self._replay_modifier_with_memo(),
                    )
                    caught_up = True
                except Exception as exc:  # noqa: BLE001 - every failure of the catch-up is the failed-catch-up path
                    if self._switched(loaded):
                        self._mark_failed(f"the catch-up of the backup state failed ({type(exc).__name__}: {exc})", now, exc=exc)
                        return
                    # The same rule as for an unreadable state (Planning B31 SW4): never start empty over a backup. The pass is
                    # skipped, the queue and its position are kept, and the first rebuild at the next start rebuilds the state.
                    self._skip_unreadable_pass(f"the catch-up of the backup state failed ({type(exc).__name__}: {exc})")
                    return
        if drain:
            if queue_read is None:
                queue_read = engine_files.read_queue(persona, from_line=state.queue_line)
            # Spec 4.6: the drain, and only the drain, keeps a damaged queue line's bytes aside, under the lock it holds, before it
            # folds, saves or empties anything. The catch-up above has finished (a fault here is not a failed catch-up, so no
            # `_mark_failed` and no recovery rebuild that would empty the queue); a fault is an `OSError` that `note_active`
            # logs and keeps the queue and its position for, and the next drain retries. Edges E1, E2, E5, E6, E9 and E11 are
            # named in `keep_queue_damaged_aside`.
            engine_files.keep_queue_damaged_aside(persona, queue_read)
            effective_from = 0 if (caught_up or state.queue_line > queue_read.end_line) else state.queue_line
            lines_read = queue_read.end_line > effective_from
            to_fold = list(queue_read.events)
        else:
            lines_read = False
            to_fold = []
            for event in events:
                try:  # the check every queued line already passed: UTC time, a day `day_of` can convert, a held modifier
                    # The queue form carries no rowid, so the copy that is folded gets its original's (HR1 of #633).
                    to_fold.append(replace(engine_files.event_from_json(engine_files.event_to_json(event)), rowid=event.rowid))
                except (ValueError, OverflowError, OSError, TypeError) as exc:
                    logger.warning("emotion engine: a %s event was dropped (%s: %s)", event.kind, type(exc).__name__, exc)
        applied = self._fold_events(state, to_fold, now, skip_ids)
        fold_guarded(state, lambda: close_days(state, now), "the day close", key=f"engine:close:{persona}")
        window = timedelta(hours=dev_constants.EMOTION_REPEAT_WINDOW_H)
        for memory_id in [m for m, entry in state.repeats.items() if entry.first_at + window <= now]:
            del state.repeats[memory_id]
        day_closed = pre_day is not None and state.active_day != pre_day
        if day_closed:
            engine_files.prune_changes(persona, pre_day)
        # A stored position over an empty queue is stale (the queue was emptied and the save of position 0 did not follow):
        # save it as 0 so the next reply's lines are not skipped (the maintainer's narrowing of S22, see `_empty_and_remember`).
        stale_position = drain and queue_read.end_line == 0 and state.queue_line > 0  # type: ignore[union-attr]
        if not (lines_read or day_closed or caught_up or rewound or stale_position or (not drain and applied)):
            if drain and queue_read is not None and queue_read.end_line > 0:
                self._empty_and_remember(state)  # a retry of an emptying that failed before
            elif drain:
                self._remember_queue_key()
            return
        state.saved_at = now
        for event in applied:  # the rows the folded events came from; an event with no row (rowid None) leaves it as it is
            state.rows_through = larger_rowid(state.rows_through, event.rowid)
        if caught_up:
            state.reset_at = now
        if drain:
            state.queue_line = queue_read.end_line  # type: ignore[union-attr]
        repaired = (
            f"{loaded.source} saved {copy_saved_at.isoformat()} and the memories since; {MAYBE_NEWER}"  # type: ignore[union-attr]
            if caught_up
            else None
        )
        engine_files.save_state(persona, state, repaired=repaired)
        self._catch_up_failed = False
        if drain:
            if queue_read.end_line > 0:  # type: ignore[union-attr]
                self._empty_and_remember(state)
            else:
                self._remember_queue_key()

    def _skip_unreadable_pass(self, why: str | None = None) -> None:
        """A pass of a persona not seen switched over, skipped because its state cannot be used: log (throttled), change nothing.

        Nothing is written and the queue and its position are kept; `_last_queue_key` stays unset, so the next drain tries again.
        """
        count_throttled(
            logger,
            f"engine:skip_unreadable:{self.persona_dir}",
            logging.WARNING,
            "emotion engine: %s; this pass is skipped and the queue is kept until the first rebuild at the next start writes a readable state",
            why or f"the emotion state {engine_files.state_path(self.persona_dir)} exists but cannot be read",
        )

    def _empty_and_remember(self, state: EngineState) -> None:
        """Drain step 7: empty the queue file, and on success save position 0; remember the queue's key when all went clean.

        If the emptying fails the position stays at the end of the queue, so the next drain reads only lines after it
        (nothing is applied twice) and retries the emptying without a new save; the key is then left unset so the early-out
        does not hide the retry.

        Accepted edge S22 (design section 6; owner 2026-11-03 "That's a very narrow edge, note it in a comment but otherwise
        accepted."): a crash between the emptying and the save of position 0 leaves the stored position past the end of the
        emptied queue. If the next reply's queued lines outgrow it before the next drain, those lines are skipped. A failed
        second save leaves the same state on disk and is read as the same edge. Also knowingly accepted: a crash can leave a
        torn last line, which the emptying discards (an R12 loss; the reader does not log a torn tail).

        Narrowed (the maintainer's suggestion on the review of this slice, 2026-11-05): a
        drain that reads no lines (`end_line` 0) while the stored position is above 0 saves the position as 0 (`_run_apply`), so
        a drain clears a stale position over an empty queue (the start-up drain, or the retry after a failed second save). What
        stays accepted is the window before that drain: lines queued in it that outgrow the stale position are still skipped.
        """
        persona = self.persona_dir
        if not engine_files.empty_queue(persona):
            return
        state.queue_line = 0
        engine_files.save_state(persona, state)
        self._remember_queue_key()

    def _remember_queue_key(self) -> None:
        """Keep the queue file's stat key, taken NOW (after any emptying: the emptied file is a new file with a new key)."""
        try:
            stat = file_ops.stat_path(engine_files.queue_path(self.persona_dir))
        except OSError:
            self._last_queue_key = _UNSET
            return
        self._last_queue_key = None if stat is None else stat.key

    def _can_skip(self, now: datetime) -> bool:
        """The drain's early-out (1): no lock and no write when nothing can have changed since this instance's last clean drain.

        Needs a clean drain behind it (`_last_queue_key` set), the queue file's stat key unchanged since, the failed flag
        clear, a state loaded from the main file (a backup is never skipped past), an open day, and `now` still on that day.
        A stat error means cannot skip.
        """
        if self._last_queue_key is _UNSET or self._catch_up_failed:
            return False
        try:
            stat = file_ops.stat_path(engine_files.queue_path(self.persona_dir))
        except OSError:
            return False
        if (None if stat is None else stat.key) != self._last_queue_key:
            return False
        loaded = self._state_cache.get()
        state = loaded.state
        if state is None or loaded.source != "main" or state.active_day is None:
            return False
        # A due rewind of a corrected clock (#660) is decided under the lock, so it is never skipped here.
        return day_of(now) <= state.active_day and not rewind_due(state, now)

    # --- reads: change nothing, take no lock ---------------------------------------------------------

    def read(self) -> dict[str, Reading]:
        """Each present emotion's `Reading(short, long, difference, shift)`; `{}` when nothing can be read.

        Present: its long average has weight. Only names in the vocabulary registry appear (an unregistered name is logged
        once per name per engine instance; the stored state keeps it, and registering it later makes it appear). `difference`
        is `short - long`. The shift is worked out from the snapshot and the start gate once per state load and kept with the
        cached state. Empty while the state is missing or unreadable, while a catch-up failed (the flag), and when the read
        itself fails. A state loaded from a backup copy is read as it is (its values are older). Never writes, never recovers,
        never takes the lock.
        """
        try:
            self._refresh_vocabulary()
            if self._catch_up_failed:
                return {}
            loaded = self._state_cache.get()
            state = loaded.state
            if state is None:
                return {}
            shifts = loaded.shifts
            if shifts is None:
                shifts = shift_for({name: e.snapshot for name, e in state.emotions.items()}, state.persona_start_at)
                self._state_cache.store_shifts(loaded, shifts)
            readings: dict[str, Reading] = {}
            for name, emotion in state.emotions.items():
                if emotion.long.weight <= 0.0:
                    continue
                if vocabulary.get(name) is None:
                    if name not in self._warned_names:
                        self._warned_names.add(name)
                        logger.warning("emotion engine: read() left out %r, which is not in the vocabulary registry", name)
                    continue
                short, long = emotion.short.avg, emotion.long.avg
                readings[name] = Reading(short, long, short - long, shifts.get(name, 0))
            return readings
        except Exception:
            warn_throttled(logger, f"engine:read:{self.persona_dir}", "emotion engine: read() failed; nothing is returned")
            return {}

    def _refresh_vocabulary(self) -> None:
        """Ask the persona loader to re-read the vocabulary file if another process changed it, so a word registered there is seen.

        Its own `try`: a refresh that raises, takes another argument list, or does not exist yet is logged (once per distinct
        failure) and `read()` goes on with the registry as it is, never with `{}`.
        """
        refresh = getattr(persona_loader, "refresh_if_changed", None)
        if refresh is None:
            return
        try:
            refresh(vocabulary_file.vocabulary_path(self.persona_dir))
        except Exception as exc:
            failure = f"{type(exc).__name__}: {exc}"
            if failure not in self._refresh_logged:
                self._refresh_logged.add(failure)
                logger.warning("emotion engine: the vocabulary refresh failed (%s); read() goes on with the registry as it is", failure, exc_info=True)

    def status(self) -> EngineStatus:
        """`EngineStatus(caught_up, reset_at)`: False while the state is a backup copy or a catch-up failed, `reset_at` from the state.

        A missing state is `(True, None)` (there is nothing to catch up); an unreadable one, or any failure of this call, is
        `(False, None)`. Changes nothing.
        """
        try:
            loaded = self._state_cache.get()
            state = loaded.state
            reset_at = state.reset_at if state is not None else None
            if self._catch_up_failed:
                return EngineStatus(False, reset_at)
            if state is None:
                return EngineStatus(loaded.problem == "missing", None)
            return EngineStatus(loaded.caught_up, reset_at)
        except Exception:
            return EngineStatus(False, None)

    def _switched(self, loaded: engine_files.LoadedState | None = None) -> bool:
        """True when the persona is switched over: a state this instance loaded or `loaded` holds `switch_over_at`.

        Only a `switch_over_at` that was actually SEEN is remembered for the life of the instance; a not-switched answer and an
        unreadable state are asked again each time, so the switch-over is seen without a restart and one unreadable moment
        cannot make a persona look switched or not for good. With no `loaded` given, the answer comes from the engine's own
        loaded state (the `StateCache`: kept while the state file's stat key is unchanged), and the file is read only when
        there is none or the key moved; a caller that has just read the state passes it in and nothing is read again.
        """
        if self._switch_over_at is not None:
            return True
        if loaded is None:
            loaded = self._state_cache.get()
        if engine_files.switch_over_state(loaded) is True:
            self._switch_over_at = loaded.switched_at if loaded.state is None else loaded.state.switch_over_at
            return True
        return False

    def is_live(self) -> bool:
        """True when the state holds `switch_over_at` (the main file or a backup copy). Not switched, no state, and a state that exists but cannot be read answer False, and only a seen value is cached.

        Owner 2026-11-05: "Fail safe, not fail broken everything. If the system can't tell if its switched, assume its not."
        """
        return self._switched()

    def faded_value(self, memory: Memory, emotion: str) -> float:
        """The memory's stored value for `emotion`, faded by its age once the persona is live.

        The fade is `engine_utils.faded_emotion` (the one copy, also used by `memory_feelings`): live, with the emotion's
        half-life (`half_life`), the memory's importance and the floor of the emotion, at an age counted from the memory's
        creation or from the switch-over time when that is later. Before the switch, and when the state cannot be read, the
        stored value is not faded. The result is held to 0-10 through `resolve_emotions`, so a stored negative reads as 0 and a
        value that step drops reads as 0.0. It works from the memory it is given and this instance's own switch time and
        half-life lookup, and reads no store, so it also serves a row that `hard_delete` has already removed. Raises
        `KeyError` naming the memory id and the emotion when the memory has no such emotion: "absent" is for the caller to decide.
        """
        switched = self._switch_over_at if self.is_live() else None  # set by `is_live`
        value = faded_emotion(memory, emotion, self._half_lives_for(memory), switched, self._now())
        return resolve_emotions({emotion: value}, check=self.persona_dir).get(vocabulary.canonical_name(emotion), 0.0)

    def memory_feelings(self, memory: Memory, *, check_names: bool = True) -> MemoryFeelings:
        """The one read of a memory's feelings, peak and score, with this engine's half-lives, switch time and clock.

        `engine_utils.memory_feelings` with `half_life`, the switch-over time this instance has seen (None before the switch
        and when the state cannot be read: nothing fades) and the clock as it is now. The feelings are worked out on first
        access, at the time read here. The memory is read, never changed, and no store is read.

        The names of the memory are checked against her vocabulary (`resolve_emotions`, one lookup for the whole memory) unless
        `check_names` is False (see `_resolved_faded`).
        """
        switched = self._switch_over_at if self.is_live() else None  # set by `is_live`
        check = self.persona_dir if check_names else "tidy"
        return memory_feelings(memory, self._half_lives_for(memory), switched, self._now(), check)

    def feels_high(self, name: str) -> bool:
        """Whether the feeling `name` is high now: the one predicate the readers that used to fire on a fixed level call.

        The rule is `engine_utils.feels_high_from` (never below an absolute floor; above it, the shift reads stronger, or the
        short average is in the upper half of the feeling's own 30-day range). This gathers its inputs: the feeling's `Reading`
        from `read()` and its snapshot from the state cache `read()` takes the shift from. A name `read()` does not return is
        not high, and nothing stored is read or written beyond that cache. A snapshot that cannot be read is an empty one, so
        only the shift part applies (the floor still comes first). It raises only if `read()` does, and `read()` never raises
        (it answers `{}` for any failure), so this never raises.
        """
        reading = self.read().get(name)
        if reading is None:
            return False
        try:
            state = self._state_cache.get().state
            emotion = None if state is None else state.emotions.get(name)
            snapshot = [] if emotion is None else emotion.snapshot
        except Exception:
            warn_throttled(
                logger,
                f"engine:feels_high:{self.persona_dir}",
                "emotion engine: feels_high could not read the snapshot; only the shift part applies",
            )
            snapshot = []
        return feels_high_from(reading.short, reading.shift, snapshot)

    # --- the real lookup ---------------------------------------------------------------------------

    def half_life(self, emotion: str) -> float:
        """The emotion's half-life in days.

        The name is made canonical first (`vocabulary.canonical_name`), because her vocabulary is matched
        by the tidied name. Order: her vocabulary, through the lookup (`engine_files.VocabularyHalfLives`: a persona entry
        with a numeric half-life; a null entry is "never fades" and the lookup goes on; a framework name has none), then
        `dev_constants.EMOTION_HALF_LIFE_DAYS`, then `dev_constants.EMOTION_DEFAULT_HALF_LIFE_DAYS`.
        """
        name = vocabulary.canonical_name(emotion)
        return self._half_life_of(name, self._vocabulary.get_many([name]).get(name))

    @staticmethod
    def _half_life_of(name: str, persona: float | None) -> float:
        """The order of `half_life` once her vocabulary has answered: that number, else the table, else the default."""
        return half_life_of(name, persona)

    def _half_lives_for(self, memory: Memory) -> Callable[[str], float]:
        """The half-life lookup for ONE memory's feelings: her vocabulary is asked once, for every name the memory holds.

        The first call asks (one lookup for the whole memory, never one per name: spec section 5); a memory whose names are all
        framework names, or whose feelings are never read, asks nothing. The answer is not kept past this memory.
        """
        persona: dict[str, float] | None = None

        def half_life(emotion: str) -> float:
            nonlocal persona
            if persona is None:
                persona = self._vocabulary.get_many(memory._stored_emotions)
            name = vocabulary.canonical_name(emotion)
            return self._half_life_of(name, persona.get(name))

        return half_life

    # --- the daily pass and recovery ---------------------------------------------------------------

    def note_active(self, now: datetime) -> None:
        """The drain and the day close (spec 3.1 S4): fold the queued events, close the days, save the position. Never raises.

        Early-out with no lock and no write when nothing can have changed (`_can_skip`). Otherwise, under the engine lock,
        the one apply step (`_run_apply`). A failure is logged and the queue and its position are kept, so the next drain
        retries: a lock wait that ran out, an I/O fault, a bug.
        """
        try:
            when = lenient_utc(now)
            if when is None:
                logger.error("emotion engine: note_active was given %r, which is not a time; nothing was done", now)
                return
            day_of(when)  # a time `day_of` cannot convert would fail every drain
            if self._can_skip(when):
                return
            with engine_files.state_lock(self.persona_dir):
                self._run_apply([], drain=True, now=when)
        except LockTimeoutError as exc:
            count_throttled(
                logger,
                f"engine:drain_lock:{self.persona_dir}",
                logging.ERROR,
                "emotion engine: the drain gave up on the engine lock (%s); the queue is kept and the next drain retries",
                exc,
            )
        except OSError as exc:
            count_throttled(
                logger,
                f"engine:drain_os:{self.persona_dir}",
                logging.ERROR,
                "emotion engine: the drain failed (%s: %s); the queue and its position are kept and the next drain retries",
                type(exc).__name__,
                exc,
            )
        except Exception as exc:
            warn_throttled(
                logger,
                f"engine:drain:{self.persona_dir}:{type(exc).__name__}",
                "emotion engine: the drain failed, an unexpected %s; the queue and its position are kept",
                type(exc).__name__,
            )

    # --- the switch-over and the recovery rebuild (Engine 6, #584) ---------------------------------

    def ensure_ready(self) -> None:
        """Make the engine ready to run: the persona's first start does its one-time switch-over here.

        Only the rebuild process calls it (`nell supervisor rebuild`, S107), so step 3 waits for an engine lock another process
        holds (a rebuild a dropped start left running, a hook, a drain) until the lock comes, one `EMOTION_LOCK_WAIT_S` step
        after another, with no stop check and no limit (S101). See `_locked_rebuild`.

        There is no switch file: "switched" is the state holding `switch_over_at` (`engine_files.switch_over_state`).

        1. The state is read (through `_switched`, cached when seen): it holds `switch_over_at`, the persona is switched. It
        gets the start check for a roll-forward (`_roll_forward`: one stat and, when `memories.db` exists, one open and one
        rowid-range read; no transaction and no lock unless rows newer than the last save are found, and then the recovery-mode
        rebuild runs under the lock with the first rebuild's lock wait and progress record), and returns. A missing state file means not switched: go on. A state that exists but cannot be read, with no time position in any copy that says it was switched (#838 3.8), cannot say whether the
        persona was switched; the decision comes from the database's own record of the x10 fix (Planning B31 SW4, owner S79):
        it goes on exactly like a missing one, nothing is written for it yet, nothing is cached.
        2. The x10 fix of small feelings (`nudge_scale_fix`), outside the lock: the rows of `memories.db`, then the `making`
        candidates still waiting in the pending queue. Each step reads the progress number itself, so a finished or started step
        is skipped and an unstarted step runs. When the state is unreadable and `memories.db` fails its integrity check too,
        this start is skipped with one warning and nothing is written except the rebuild notice (below). The step shows a progress record while it runs
        (`engine_files.EngineProgress`, phase "rescaling", no count; see `nudge_scale_fix`).
        3. The engine lock, taken once, the state read again under it (a second process that waited runs nothing), then
        `engine_rebuild.rebuild` in first mode with the lock held; its one verified state write records `switch_over_at` (now) and
        is the switch-over's last step. First mode, not recovery mode: a recovery copies `switch_over_at` from a loaded state, and
        an unreadable state has none to load. The rebuild's state write replaces the unreadable state like any other (owner S88,
        Planning B36 RD2: "the state file should just get replaced with a new one with anything needed reconstructed"): its normal
        backup rotation moves the unreadable main file into `.bak1`, the old copies age out over the next saves, and nothing moves
        or deletes them. If that write fails with an I/O error (`RebuildStateWriteError`: a directory or an unreadable file at the
        state path, a directory at `.bak3`) on a state this call found unreadable, the start is skipped with one warning naming
        the file and the error, and retried at the next start (the fail-safe S61 rules out stopping start-up at every start; this
        skip is derived from it, not stated by it); the persona stays not live until the fault is cleared. Any other rebuild
        write failure raises. The clock is read once inside the hold. From the first try of the lock on it shows a progress
        record (phase "rebuilding"): with no count while it waits for the lock, written before each wait step, and with the
        memories done of the total while the rebuild runs (`_locked_rebuild`).

        Accepted edges (Planning B25 SW2, B31 SW4): see `engine_files.switch_over_state` (every copy of the state lost or
        unreadable, or the live state corrupted while `.bak1` is still the pre-switch state: the persona reads as not switched
        and this runs again at the next start, recording a later switch-over time; the x10 fix does not multiply anything on that
        re-run, because its progress note in `memories.db` (`PRAGMA user_version`) says it is done).

        Any other failure (the x10 error or its integrity check on a state that is not unreadable, a lock file that cannot be
        opened, a failed rebuild check or write) is
        logged and raised as `EngineStartupError(what, cause)`; a failure stops start-up and the next start runs it again (every
        step is idempotent: the x10 fix's progress note in `memories.db`, the empty-state rebuild, the `switch_over_at` that only
        the one verified write records).

        The rebuild notice (Hana's 11-18 review of #633, point 5; owner S112). The rebuild process exits 1 on a failure and 0 on a
        skip, and the start goes on with the saved state either way, so the window would show nothing. Each way the switch-over does
        not complete (the two skips above, and every failure through `_start_failed`) therefore calls
        `engine_files.settle_rebuild_notice` with a one-line reason, which writes `rebuild_notice.json` while the persona is not
        switched over. A switched persona (a failed roll-forward) gets none and any old one is deleted; a completed switch-over
        clears it when the rebuild process's handler (`cli._supervisor_rebuild_handler`) calls the writer with no reason after this
        method returns. The errors themselves are logged as before.
        """
        loaded = self._state_cache.get()
        if self._switched(loaded):
            self._roll_forward(loaded)
            return
        try:
            nudge_scale_fix.scale_up_small_feelings(self.persona_dir)
        except BrainIntegrityError as exc:
            if loaded.problem == "unreadable":
                # Planning B31 SW4: with the state unreadable the database's own record is the only thing that can say what the
                # switch-over did, and it cannot be read either: skip this start (nothing is written but the rebuild notice), retry at the next (S61).
                # Accepted edge (P4): a persona that switched while `memories.db` was ABSENT (nowhere to record the x10) and
                # later loses its whole state file is rebuilt as never switched, with a later `switch_over_at`.
                logger.warning(
                    "emotion engine: the emotion state %s cannot be read and memories.db fails its integrity check (%s), so what "
                    "the switch-over already did cannot be told: this start skips the switch-over and writes only the rebuild "
                    "notice, and the next start tries again",
                    engine_files.state_path(self.persona_dir),
                    exc,
                )
                # The one file this skip writes: the rebuild notice (Hana's point 5), since the persona stays not switched over.
                engine_files.settle_rebuild_notice(self.persona_dir, _REASON_UNREADABLE)
                return
            self._start_failed("the memories.db integrity check", exc, _REASON_INTEGRITY)
        except Exception as exc:  # noqa: BLE001 - every failure of the x10 fix stops start-up, named
            self._start_failed("the x10 fix of small feelings", exc, _REASON_X10)
        self._locked_rebuild(
            "first", self._first_rebuild_needed, found_unreadable=loaded.problem == "unreadable", wait_for_lock=True
        )

    def _roll_forward(self, loaded: engine_files.LoadedState) -> None:
        """The start check of a switched persona (HR1 of #633, owner S99, S103): rows newer than the last save mean a roll-forward.

        A persona rolled back to an older brain after the switch-over and then rolled forward again has rows the engine never
        saw. `engine_rebuild.rolled_forward` decides (see there); when it says yes, the existing `_locked_rebuild` runs in its
        "recovery" mode (the 30-day window, faded values, `switch_over_at` carried, so the fade clock is not restarted) with
        the first rebuild's lock wait and progress record (`roll_forward=True`, `wait_for_lock=True`: the record shows while it
        waits for the lock, written before each wait step, and while the rebuild runs), and `_roll_forward_needed` as its
        re-check under the lock. No catch-up step and no new mode.

        A failure of the check's read, and an error of the rebuild's own work (`RebuildCheckError`, `RebuildStateWriteError`,
        `OSError`), is logged through `_roll_forward_failed` and start-up goes on with the loaded state, which is readable (S61:
        no stop at every start for a fault on a working state); the next start tries again. The check reads every kind of
        failure that way on purpose (HR1b (a)): it is logged with its type and reason, never silent.

        Accepted edges (P4; R2's one issue is the one HR5b (c) names, widened to these; each is also a commit-log note and a
        bullet of the as-built "Accepted edges"):
        (i) The rebuild's existing losses, now on a roll-forward: history and snapshot older than the 30-day window, and queued
        chat changes with no change-log line (E7.18); the queue is emptied before the verified write, so a roll-forward whose
        write fails loses that start's queued changes too. This is the regular rebuild S103 asks for.
        (ii) Stored feelings the older brain's heartbeat lowered are faded again, so those rows read lower until they age out
        (TRIO HR1-E).
        (iii) Old-scale small values the older brain wrote are not multiplied again (S77; the x10 fix's progress is 2).
        (iv) A rowid is reused when the newest row is deleted (no AUTOINCREMENT) and a repair or restore can renumber rows, so a
        row then written at or below `rows_through` is missed (TRIO HR1-D).
        (v) A state whose `rows_through` is None (an older file, or a first rebuild with an empty window) skips the check until
        the first commit writes it; a roll-back in that gap is missed.
        (vi) An engine save made before this check runs (a command-line command that writes memories without
        `_engine_ready_or_refuse`) moves `saved_at` and `rows_through` past the roll-forward rows: S99's accepted class. So do
        the `fold=False` writers (the migrator, cli.py; recovery/engine.py; emergence_kit.py; consolidation.py's own write),
        which are written so that they are not folded and whose `created_at` is their own older time; a failed direct apply
        (the next rebuild folds it, as today); and a batch where one event folds and another's fold raises (only the folded
        row's rowid counts; the failed one is that same S99 case).
        (vii) A failed check or rebuild followed by a direct apply before the next start moves `rows_through` past the
        roll-forward rows, so they are not folded by the start check; a later rebuild inside the 30-day window folds them.
        A database removed between the check and the rebuild reaches `CatchUpError`, which stops start-up like any failure that
        is not one of the three above (a narrow race).
        """
        try:
            if not engine_rebuild.rolled_forward(self.persona_dir, loaded, self._now()):
                return
        except Exception as exc:  # noqa: BLE001 - HR1b (a): a failure of the check's read goes on, logged with its reason
            self._roll_forward_failed(exc)
            return
        self._locked_rebuild("recovery", self._roll_forward_needed, roll_forward=True, wait_for_lock=True)

    def _roll_forward_needed(self) -> bool:
        """Under the lock: the start check again on a fresh read of the state (another process may have applied the rows while this one waited)."""
        try:
            return engine_rebuild.rolled_forward(self.persona_dir, engine_files.read_state(self.persona_dir), self._now())
        except Exception as exc:  # noqa: BLE001 - HR1b (a): as the check before the lock
            self._roll_forward_failed(exc)
            return False

    def _roll_forward_failed(self, exc: BaseException) -> None:
        """One throttled line for a roll-forward check or rebuild that failed: what, why, and that the next start tries again."""
        warn_throttled(
            logger,
            f"engine:roll-forward:{self.persona_dir}:{type(exc).__name__}",
            "emotion engine: the roll-forward check or rebuild failed (%s: %s); start-up goes on with the loaded state and the "
            "next start tries again",
            type(exc).__name__,
            exc,
        )

    def _first_rebuild_needed(self) -> bool:
        """Under the lock: False when the state now holds `switch_over_at` (another process switched over while this one waited). A state that exists but cannot be read is not switched: the rebuild runs."""
        return not self._switched(engine_files.read_state(self.persona_dir))

    def _start_failed(self, what: str, cause: BaseException, reason: str) -> NoReturn:
        """Log a failed start-up step with its traceback, record why in the rebuild notice, and raise `EngineStartupError(what, cause)`.

        `reason` is the short plain reason the notice gets (one of the `_REASON_*` constants); the exception itself (`what`, type
        and text) is only in the log line below and in the raised error, never in the notice (Hana's 11-18b point 2).

        The notice (`engine_files.settle_rebuild_notice`, Hana's point 5) is written before the raise, so the window can say the
        switch-over did not complete when the start goes on with the saved state. It is written only while the persona is not
        switched over: a switched persona's failed roll-forward comes through here too and gets none (it stays logged).
        """
        logger.error("emotion engine: %s failed (%s: %s); start-up stops", what, type(cause).__name__, cause, exc_info=cause)
        engine_files.settle_rebuild_notice(self.persona_dir, reason)
        raise EngineStartupError(what, cause) from cause

    def _locked_rebuild(
        self,
        mode: str,
        needed: Callable[[], bool],
        *,
        found_unreadable: bool = False,
        roll_forward: bool = False,
        wait_for_lock: bool = False,
    ) -> None:
        """Take the engine lock ONCE, ask `needed()` under it, and rebuild in `mode` ("first" or "recovery") if it says so.

        The one place that holds the lock for a rebuild, so "lock taken once" is true by construction. `needed` runs with the
        lock held (a re-check: another process may have done the work while this one waited). The clock is read inside the
        hold, once, and is the clock `faded_value` uses. The peer-trust memo is made for this call (`_replay_modifier_with_memo`)
        and dropped when the call ends, success or failure. A failure (a failed rebuild, or a lock that did not come within its
        wait when `wait_for_lock` is False) is logged and raised as `EngineStartupError` (through `_start_failed`, which also records
        the rebuild notice while the persona is not switched over; the supervisor job's recovery rebuild raises directly and records none).

        `wait_for_lock` (True from `ensure_ready` and `_roll_forward`, the rebuild process's steps) turns a lock that did not
        come into a wait: the lock is tried again, one `EMOTION_LOCK_WAIT_S` step after another, each logged through
        `warn_throttled`, until it comes. There is no stop check and no limit (S101: "the startup waits until the rebuild is
        finished"). Only a lock that did not come is waited for, never a `LockTimeoutError` raised inside `needed()` or the
        rebuild. The default False (`recovery_rebuild`, the supervisor job) keeps the one wait and the failure.

        One exception to that: `found_unreadable` is True when `ensure_ready` found the state unreadable. Then, in first mode
        only, a `RebuildStateWriteError` (the rebuild's own state write failed with an `OSError`) skips the switch-over for this
        start: one warning names the state file and the error, the rebuild notice records why (`settle_rebuild_notice`; the
        persona is not switched over, so the window can show it), start-up goes on, and the next start tries again (the persona
        stays not live until the fault is cleared). Derived from S61's fail-safe (an I/O fault: skip and retry); the rejected
        alternative is to let the `OSError` stop start-up at every start, which S61 rules out. Accepted edges (P4, owner S88): the
        rebuild empties the queue before its state write, so each skipped start loses that start's queued changes (the E7.18
        class); recovery mode is unchanged: it never skips, the supervisor's recovery job logs once per active day and retries
        at the next idle pass.

        A FIRST rebuild also writes the progress record (`engine_files.EngineProgress`, "rebuilding"), in two places. While it
        WAITS for the lock (`wait_for_lock`), one record is written with no count at the top of every pass of the wait loop,
        before the lock is tried, so a write another live process's record refused, or a record that vanished (the x10 step's
        removal on a first switch-over), is written again at the next wait step; it is removed when the function exits, by any
        path (a retry is not an exit). Inside the lock hold a record is written with no count, with the total once the window is
        read, then on each whole-number percentage of the rows folded, and removed before the lock hold ends, success or failure.
        A write or removal that fails is logged and never fails the rebuild. The recovery rebuild of the supervisor job writes
        none (it runs after start-up, and its `wait_for_lock` is False).

        `roll_forward` (only `_roll_forward`, with `mode` "recovery"; anything else is a ValueError) is the start-up's rebuild of
        a roll-forward: a start-up step, so it gets what the first rebuild gets (the progress record, and `_start_failed` for a
        failure that is not one of the next sentence, not the supervisor job's silent raise). An error of the rebuild's own work
        (`RebuildCheckError`, `RebuildStateWriteError`, `OSError`, which includes a `LockTimeoutError` raised inside it) while
        the lock is held is logged by `_roll_forward_failed` and start-up goes on (HR1b (a)). A lock that does not come behaves
        as for the first rebuild.
        """
        if roll_forward and mode != "recovery":
            raise ValueError(f"roll_forward is a recovery-mode rebuild, found mode {mode!r}")
        modifier_of = self._replay_modifier_with_memo()
        # The record of the WAIT (Hana's 11-18 review of #633, point 1; Planning's HRV answer). On a first switch-over the x10 step
        # replaces the rebuild child's "rebuilding" record (same pid) and removes it, and the in-lock record below is written only
        # once the lock comes, so a rebuild that waits for the lock would show nothing and the app's 60 s start drop could fire.
        # So one record is written at the top of each pass, before the lock is tried (a write refused because another live
        # process's record is there is tried again at each wait step, and a record that vanished is written again), and removed
        # when the function exits by any path (a retry `continue` is not an exit). The write, its retry and its removal are in
        # this one function, which owns the wait. Only a rebuild that waits and that shows its progress has one: the supervisor
        # job's recovery rebuild (`wait_for_lock` False) writes none. A first or roll-forward start whose `needed()` turns out
        # False (another process switched over) shows this record for that moment and removes it: accepted (P4), harmless.
        wait_progress = (
            engine_files.EngineProgress(self.persona_dir, "rebuilding") if wait_for_lock and (mode == "first" or roll_forward) else None
        )
        try:
            while True:
                if wait_progress is not None:
                    wait_progress.write()
                held = False
                try:
                    with engine_files.state_lock(self.persona_dir):
                        held = True
                        if not needed():
                            return
                        now = self._now()
                        # The first rebuild shows its progress (HR5 of #633, owner S102): a record beside the bridge's files that
                        # the status reads. Written inside the lock hold too, with the counts, and removed before it ends, success
                        # or failure (the wait's record above is removed when the function exits). The supervisor's recovery job
                        # runs after start-up: no record. A roll-forward's rebuild is a start-up step like the first one and shows
                        # it (HR1 (1) of #633).
                        progress = (
                            engine_files.EngineProgress(self.persona_dir, "rebuilding") if mode == "first" or roll_forward else None
                        )
                        try:
                            if progress is not None:
                                progress.write()
                            engine_rebuild.rebuild(
                                self.persona_dir,
                                mode,
                                now,
                                faded_emotions_of=self._replay_emotions,
                                modifier_of=modifier_of,
                                switch_over_at=self._switch_over_at,  # a recovery carries it when no readable copy of the state does
                                on_progress=None if progress is None else progress.report,
                            )
                        finally:
                            if progress is not None:
                                progress.remove()
                        if mode == "first":
                            # The verified write recorded it: this instance has now seen the persona switched over (as `is_live`
                            # would on its next call), so a state lost later in this process is a recovery, not an unknown.
                            self._switch_over_at = lenient_utc(now)
                    return
                except Exception as exc:  # noqa: BLE001 - every failure is named and raised as the start-up error
                    if wait_for_lock and not held and isinstance(exc, LockTimeoutError):
                        # Hana's review of #633, point 5 (owner S101: "The startup waits until the rebuild is finished"): another
                        # process holds the lock, most likely a rebuild a dropped start left running, which runs as long as it
                        # runs. Wait one more step (`state_lock` bounds each at `EMOTION_LOCK_WAIT_S`); this runs only in the
                        # rebuild process, whose starter ended the bridge and the commands first, so there is no stop to check and
                        # no limit. Only a lock that did not come is waited for (`held` is False): a `LockTimeoutError` raised
                        # inside `needed()` or the rebuild is a failure of that step and is never retried. When the lock comes,
                        # `needed()` decides under it: the holder finished the switch-over (nothing to do), or failed and this
                        # start runs the rebuild.
                        # Accepted edge (P4, R2, B47b HR5 (7) as narrowed by B55 HS8 and B57 HSC (4)): a lock held by something
                        # that is not a rebuild (a hung hook or drain, or an MCP server run by hand outside the product; a reading
                        # of well under 1 in 10,000 starts, not measured). The rebuild child shows its "rebuilding" record, also on
                        # a first switch-over (the record of the wait is written before each wait step, and again at the next step
                        # if it was removed or refused meanwhile), and the start waits for ever: no stop check, no limit (S101).
                        warn_throttled(
                            logger,
                            f"engine:lock-wait:{self.persona_dir}",
                            "emotion engine: the engine lock of %s is held by another process (a rebuild, a hook or a drain), so "
                            "start-up waits for it",
                            self.persona_dir,
                            exc_info=False,
                        )
                        continue
                    if isinstance(exc, engine_rebuild.RebuildStateWriteError) and mode == "first" and found_unreadable:
                        logger.warning(
                            "emotion engine: the rebuilt state could not be written to %s (%s: %s), so this start skips the "
                            "switch-over and the next start tries again",
                            exc.path,
                            type(exc.cause).__name__,
                            exc.cause,
                        )
                        engine_files.settle_rebuild_notice(self.persona_dir, _REASON_UNWRITABLE)
                        return
                    if roll_forward and held and isinstance(exc, engine_rebuild.RebuildCheckError | engine_rebuild.RebuildStateWriteError | OSError):
                        self._roll_forward_failed(exc)
                        return
                    what = ("the roll-forward rebuild" if roll_forward else f"the {mode} rebuild") if held else ENGINE_LOCK_STEP
                    if not held:
                        plain = _REASON_LOCK
                    else:
                        plain = _REASON_ROLL_FORWARD if roll_forward else _REASON_FIRST_REBUILD
                    if mode == "recovery" and not roll_forward:
                        # Not a start-up: the recovery job (`recovery_job_run`) logs the failure once per active day, so a rebuild
                        # that keeps failing does not write an error line, with a traceback, on every quiet pass.
                        raise EngineStartupError(what, exc) from exc
                    self._start_failed(what, exc, plain)
        finally:
            if wait_progress is not None:
                wait_progress.remove()

    def needs_recovery(self) -> bool:
        """True when a live persona's state cannot be used: missing or unreadable (through the cache), or the catch-up-failed flag is set.

        Live means this instance has SEEN `switch_over_at` (`is_live`): a persona that is not switched yet answers False, and so
        does a persona whose state is missing or unreadable in an instance that never saw it (the state held the only record of
        the switch-over, so that persona reads as not switched and the first rebuild runs again at the next start: accepted edge
        (a) of `engine_files.switch_over_state`). A state that came from a backup copy is read and healed by the drain's own
        catch-up, not by this. A stat and a cached read per call; takes no lock.
        """
        if not self.is_live():
            return False
        return self._catch_up_failed or self._state_cache.get().state is None

    def recovery_rebuild(self) -> None:
        """Rebuild a live persona's state from its rows, under the engine lock taken once; raises `EngineStartupError` on a failure.

        A persona that is not live has nothing to recover: this returns before the lock is taken (an instance keeps the
        `switch_over_at` it has seen, so that check needs no re-check, and the rebuild carries that value into the state it writes
        when no readable copy of the old state holds one). Under the lock it re-checks that recovery is still needed: it is not
        when a fresh read finds a readable state from the main file (another process repaired the file, the failed flag is
        cleared, nothing is written: a rebuild from empty would drop that state's snapshot and shift history). Needed means a
        fresh read has no state, or only a backup copy. The queue and the state are left as the rebuild leaves them.
        """
        if not self.is_live():
            return

        def still_needed() -> bool:
            loaded = engine_files.read_state(self.persona_dir)
            if loaded.state is not None and loaded.source == "main":
                self._catch_up_failed = False
                return False
            return True

        self._locked_rebuild("recovery", still_needed)
        self._catch_up_failed = False


# One engine per resolved persona directory. Any other code that touches `_engines` (a test fixture that
# resets the registry) must hold `_engines_lock`. The lock is not reentrant, so no constructor may call
# `engine_for`, and it is never taken while an engine's own lock is held.
_engines: dict[Path, EmotionEngine] = {}
_engines_lock = threading.Lock()


def engine_for(persona_dir: Path) -> EmotionEngine:
    """The one engine for this persona directory; two threads' first calls cannot build two."""
    key = Path(persona_dir).resolve()
    with _engines_lock:
        engine = _engines.get(key)
        if engine is None:
            engine = _engines[key] = EmotionEngine(key)
        return engine


def ensure_engine_ready(persona_dir: Path) -> None:
    """Make the engine ready to run: `engine_for(persona_dir).ensure_ready()`, so a test stub that patches `engine_for` gets the call.

    Raises `EngineStartupError(what, cause)` when the switch-over fails; a failure stops start-up. The one caller in the product
    is the rebuild process (`nell supervisor rebuild`); a lock held by another process is waited for until it comes (see
    `ensure_ready`).
    """
    engine_for(persona_dir).ensure_ready()


def start_rebuild_needed(persona_dir: Path) -> bool:
    """Whether a start must run the rebuild process first (S107, HS2 of #633): the persona is not switched over, or a roll-forward is due.

    True when the engine is not live (`is_live`: not switched, no state, an unreadable state; lock-free), otherwise
    `engine_rebuild.rolled_forward` on a fresh read of the state at the engine's own clock. It takes no lock and writes nothing.
    It repeats the two checks `ensure_ready` makes (its switched test and `_roll_forward`); `ensure_ready`'s own branch stays and
    `test_start_rebuild_needed.py` keeps the two in step. `ensure_ready` decides from the engine's state cache and this reads the
    file, as `_roll_forward_needed` does under the lock: in a starter or a fresh child the two cannot differ.

    A failed read of the roll-forward check raises (`engine_rebuild.rolled_forward`'s own contract); the caller logs it.
    The rebuild itself runs in `nell supervisor rebuild` (`cli._supervisor_rebuild_handler`), which calls `ensure_engine_ready`.
    """
    instance = engine_for(persona_dir)
    if not instance.is_live():
        return True
    return engine_rebuild.rolled_forward(persona_dir, engine_files.read_state(persona_dir), instance._now())


def recovery_job_run(persona_dir: Path) -> bool:
    """The body of the supervisor's `emotion_recovery_rebuild` job: `engine_for(persona_dir).recovery_rebuild()`, never raising.

    True when the rebuild finished or was no longer needed (another process repaired the state first). False when it failed:
    the failure is logged once per active day through `_mark_failed` (with its traceback; its own throttle key, so the drain's
    line about the same state does not hide it), which also keeps the failed flag set, so `needs_recovery()` stays True and
    the next quiet pass tries again, with the lock held for a rebuild's length (the cost named in design 3.0). The job maps True to `JobOutcome.COMPLETED` and False to `JobOutcome.SKIPPED`; this returns a
    Boolean because `JobOutcome` lives in `brain.bridge`, which imports the provider stack.
    """
    instance = engine_for(persona_dir)
    try:
        instance.recovery_rebuild()
    except Exception as exc:  # noqa: BLE001 - a background job never raises into the supervisor; the failure is logged below and the job retries
        instance._mark_failed("the recovery rebuild failed", instance._now(), exc=exc, kind="recovery")
        return False
    return True
