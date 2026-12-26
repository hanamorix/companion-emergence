"""reconcile_self_read — the self-authored reconcile tool (self-model §3, §6).

When the companion notices her *declared* and *derived* emotional reads have
diverged (the ambient gap block), this is how she acts on it — by her own
choice, never anyone else's insistence.

Actions:
  accept / revise  — fold a self-authored emotion delta for one channel into the
                     emotion engine as a signed change (bounded [-1, 1] + clamped,
                     no memory row is written). The gap is marked ``acknowledged``
                     and the channel gets a cooldown (R-B2 anti-oscillation). A
                     non-zero change's channel is checked against her vocabulary
                     first (#816): in the bridge a channel she does not have is
                     added as a placeholder entry and folded; a name the gate
                     refuses, or one no bridge can add, returns an error and
                     changes nothing (no acknowledged status, no cooldown).
                     A channel that leaves her vocabulary after that check
                     and before the fold is checked again by the fold: with a
                     bridge it is added again and folded; when nothing can add
                     it back, the call returns an error too, and the gap is
                     put back as it was (#875).
                     Accepted limit (#875): the check adds the placeholder
                     before the wait for the state lock, so a wait that gives
                     up leaves the placeholder with nothing folded. It is the
                     entry the fold would have added, and a retry uses it.
                     Asking without adding would need a new bridge call (a
                     lookup can't say whether the bridge could add the name),
                     adding under the lock would hold it for a bridge call,
                     and removing the entry afterwards could take away a name
                     another writer has begun to use.
  dismiss          — let the gap pass; mark it ``dismissed`` + channel cooldown.
  name             — name an *unnamed pressure*. This NEVER mints her literal
                     ``name`` word as an entry. It runs the existing guarded
                     crystalliser path (``crystallize_vocabulary`` → growth
                     scheduler), which only grows ``emotion_vocabulary.json`` from
                     real memory evidence with a proper half-life + description
                     and dedups against existing channels (R-A). That path is not
                     the only way a name enters her vocabulary: in the bridge,
                     ``fold_change`` and ``MemoryStore.checked`` go through
                     ``vocabulary_access.names_used``, which adds a tidied
                     unregistered name as a placeholder entry.
"""
from __future__ import annotations

import logging
import re
import sqlite3
from collections.abc import Callable
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any

from brain import dev_constants
from brain.bridge.cli_throttle import ShutdownDeferred
from brain.bridge.provider_auth import ProviderAuthDeferred
from brain.emotion.vocabulary import VOCABULARY_FILENAME
from brain.health.json_io import Recovery, read_json
from brain.self_model.gap import Gap
from brain.self_model.state import (
    STATE_FILENAME as SELF_MODEL_STATE_FILENAME,
)
from brain.self_model.state import SelfModelState, load_or_recover, locked, save
from brain.utils.file_lock import LockTimeoutError

if TYPE_CHECKING:
    from brain.emotion.engine import HookOutcome

logger = logging.getLogger(__name__)

# Channel cooldown after a reconcile, expressed in cadence ticks. The self-model
# reflection cadence runs on a 6-hour base interval (brain/self_model/cadence.py),
# so 4 ticks ≈ 24h of "don't re-surface this channel" — long enough to let the
# acknowledged gap settle before a new one can re-open on the same channel (R-B2).
_RECONCILE_COOLDOWN_TICKS = 4
_TICK_HOURS = 6.0

# Self-authored deltas are bounded like the extractor's: small, [-1, 1].
_DELTA_BOUND = 1.0


# The tool results for a step that failed after the gap state was saved: the stem, then one plain reason from the table below.
# Each says that the step did not finish and why. The reason for a lock that stayed busy also says what became of the change
# and what follows if she leaves it: for the change step, the gap's acknowledged status and the channel's 24 hour cooldown;
# for the naming step, that the part saved before the step stays saved. The raw error goes to the log, never into the result.
_NAMING_UNFINISHED = "the naming step did not finish this time"
_CHANGE_UNFINISHED = "the step that applies your change to your emotions did not finish this time"
# Added when the change was dropped and the gap could not be put back to how it was (#956; the owner approved the wording).
_GAP_NOT_REOPENED = "The gap itself could not be reopened, so it still counts as acknowledged."

# The tool results for an accept or revise whose channel is not one of her emotion names and cannot become one (#816). The
# channel is checked before the gap is touched, so nothing is changed: the gap stays open and the channel gets no cooldown.
# `_NAME_REFUSED`: the name gate refuses it (empty once tidied, or too long). `_NAME_MISSING`: it passes the gate, but no
# bridge could add it (a process with no bridge reads her vocabulary read-only).
_NAME_REFUSED = (
    "'{channel}' can't be used as an emotion name, so nothing was changed and the gap stays as it was. "
    "To give a feeling a new word, use the 'name' action."
)
_NAME_MISSING = (
    "'{channel}' is not in your list of emotion names and can't be added right now, so nothing was changed and the gap "
    "stays as it was. Make the same call again later, or use the 'name' action to give the feeling a word."
)

# The text of a lock that stayed busy (#803 m5; the owner approved the wording). The file and the wait come from the error's
# own message (brain/utils/file_lock.py: "could not lock <path> within <n> s"); a file the table does not name, or a message
# that does not parse, gets the generic wording.
_LOCK_MESSAGE = re.compile(r"could not lock (?P<path>.+) within (?P<rest>.*)", re.DOTALL)
_LOCK_SECONDS = re.compile(r"(?P<seconds>[0-9]+(?:\.[0-9]+)?) s")
# The files each text names (by file name, read from the constants that own the names, at call time): the rest of the files, and
# a message that does not parse, are "a file this ... needed".
def _reason_files() -> dict[str, str]:
    state_name = dev_constants.EMOTION_STATE_FILENAME
    return {
        state_name: f"the file that holds the current state of your emotions ({state_name})",
        VOCABULARY_FILENAME: f"the file that holds your list of emotion names ({VOCABULARY_FILENAME})",
    }


def _busy_files() -> dict[str, str]:
    return {SELF_MODEL_STATE_FILENAME: f"the file that holds your self-model state ({SELF_MODEL_STATE_FILENAME})"}


_LOCK_STEP_RETRY = "Make the same call again in this reply, which usually works because the other use is short. "
_LOCK_CHANGE_TAIL = (
    "If it fails again, leave it: this gap is already marked as acknowledged, and the same channel will not come up in a new "
    "gap for about 24 hours."
)
_LOCK_NAMING_TAIL = (
    "Make the same call again in this reply. If it fails again, leave it: the part that was saved before this step stays saved."
)
_LOCK_BUSY_TAIL = "If it fails again, leave it: nothing was changed, so the gap stays as it was."


def _parse_lock_timeout(error: BaseException | None) -> tuple[str | None, str | None]:
    """(file name, seconds as written) read from a `LockTimeoutError`'s message; None for a part that cannot be read."""
    if not isinstance(error, LockTimeoutError):
        return None, None
    found = _LOCK_MESSAGE.fullmatch(str(error))
    if found is None:
        return None, None
    name = re.split(r"[\\/]", found.group("path").strip())[-1]
    seconds = _LOCK_SECONDS.fullmatch(found.group("rest"))
    return name or None, seconds.group("seconds") if seconds else None


def _lock_wait_phrase(seconds: str | None, who: str) -> str:
    return f"the whole {seconds} seconds {who} waited" if seconds else f"the whole time {who} waited"


def _lock_timeout_reason(stem: str, error: BaseException | None) -> str:
    """The reason for a lock that stayed busy during the step `stem` names: the file and the wait named when the error says them."""
    name, seconds = _parse_lock_timeout(error)
    file = _reason_files().get(name or "", "a file this step needed")
    if stem == _NAMING_UNFINISHED:
        return (
            f"another part of the app was using {file} for {_lock_wait_phrase(seconds, 'this step')}, so it stopped there. "
            f"{_LOCK_NAMING_TAIL}"
        )
    return (
        f"another part of the app was using {file} for {_lock_wait_phrase(seconds, 'this call')}, so your change was not "
        f"applied. {_LOCK_STEP_RETRY}{_LOCK_CHANGE_TAIL}"
    )


def _busy_text(error: BaseException | None) -> str:
    """The text for a state lock that stayed busy: nothing was changed; the file and the wait named when the error says them."""
    name, seconds = _parse_lock_timeout(error)
    file = _busy_files().get(name or "", "a file this call needed")
    return (
        f"another part of the app was using {file} for {_lock_wait_phrase(seconds, 'this call')}, so nothing was changed. "
        f"{_LOCK_STEP_RETRY}{_LOCK_BUSY_TAIL}"
    )


# The one reason table, keyed by the class of the error caught (never by a guess at which step raised it), most specific class
# first: `ShutdownDeferred` and `ProviderAuthDeferred` are `ThrottleDeferred`s, and `LockTimeoutError` is an `OSError`. A row
# is the reason text, or, for a lock timeout, the function of the stem and the error that builds it. A plain `ThrottleDeferred`
# has no row: nothing on the accept, revise or name path raises one (`provider.generate` raises only the two subclasses), so it
# would get the unexpected-error row.
_REASONS: tuple[tuple[type[BaseException], str | Callable[[str, BaseException | None], str]], ...] = (
    (ShutdownDeferred, "the app is shutting down."),
    (ProviderAuthDeferred, "background work needs the login renewed."),
    (LockTimeoutError, _lock_timeout_reason),
    (sqlite3.Error, "your memory database could not be opened or read."),
    (OSError, "something could not be read or saved."),
)
_REASON_UNEXPECTED = "an unexpected error happened."


def _reason_for(error: type[BaseException], stem: str, exc: BaseException | None = None) -> str:
    """The plain reason for an error class: the first row of `_REASONS` it belongs to, else the unexpected-error row.

    `stem` and `exc` (the exception itself, when there is one) let the lock-timeout row name the file and the wait.
    """
    for cls, reason in _REASONS:
        if issubclass(error, cls):
            return reason(stem, exc) if callable(reason) else reason
    return _REASON_UNEXPECTED


def _step_failed(
    stem: str,
    step: str,
    *,
    exc: BaseException | None = None,
    outcome: HookOutcome | None = None,
) -> dict[str, Any]:
    """The error result for a step that failed: `stem` and the reason for the error's class; the detail goes to the log only.

    The exception is passed on to the reason so that a lock timeout can name the file and the wait from its message.

    `exc` is an exception the step raised. `outcome` is the `HookOutcome` `fold_change` returns when the engine swallowed a
    failure: its `failure` class (`LockTimeoutError`, `OSError` for a failed write or a failed queue append, or `Exception`
    for a bug) picks the reason row, and the log line carries the detail: the swallowed exception when there is one (class,
    text, file when it names one, traceback), or, for a queue append that returned False, a plain statement of that and the
    queue file. The engine's own line for the same failure can be throttled, so this line says it in full.
    """
    if outcome is not None and exc is None:
        exc = outcome.error
    # The row is chosen by the class the caller passed (the exception's own class, or the outcome's `failure` class), exactly
    # as before; the swallowed exception's own class goes to the log line only.
    if outcome is not None:
        error_class: type[BaseException] = outcome.failure if outcome.failure is not None else Exception
    else:
        error_class = type(exc) if exc is not None else Exception
    if exc is not None:
        file = getattr(exc, "filename", None)
        logger.warning(
            "reconcile_self_read: the %s step failed (file: %s): %s: %s",
            step,
            file if file else "none named",
            type(exc).__name__,
            exc,
            exc_info=(type(exc), exc, exc.__traceback__),
        )
    else:
        logger.warning(
            "reconcile_self_read: the %s step failed (file: %s): the engine's append to its queue returned False, so the change was not queued",
            step,
            outcome.file if outcome is not None and outcome.file else "none named",
        )
    return {"error": f"{stem}: {_reason_for(error_class, stem, exc)}"}


def _utcnow() -> datetime:
    return datetime.now(UTC)


def _iso(ts: datetime) -> str:
    return ts.isoformat().replace("+00:00", "Z")


def _cooldown_until(now: datetime) -> str:
    return _iso(now + timedelta(hours=_TICK_HOURS * _RECONCILE_COOLDOWN_TICKS))


def _clamp_delta(delta: float) -> float:
    """Bound a self-authored delta to [-1, 1]."""
    try:
        d = float(delta)
    except (TypeError, ValueError):
        return 0.0
    return max(-_DELTA_BOUND, min(_DELTA_BOUND, d))


def is_channel_in_cooldown(gap, channel: str, *, now: datetime | None = None) -> bool:
    """True iff ``channel`` is under a reconcile cooldown on ``gap`` (R-B2).

    The cooldown timestamp is an ISO-8601 UTC expiry; the channel is in cooldown
    until that instant passes. Malformed/absent entries → not in cooldown
    (fail-open: never silently suppress a real gap).
    """
    if gap is None:
        return False
    now = now or _utcnow()
    raw = (gap.channel_cooldowns or {}).get(channel)
    if not raw:
        return False
    try:
        expiry = datetime.fromisoformat(str(raw).replace("Z", "+00:00"))
    except ValueError:
        return False
    if expiry.tzinfo is None:
        expiry = expiry.replace(tzinfo=UTC)
    # An end two cooldowns away was written while the clock ran ahead, and holds nothing back (#1002).
    return now < expiry < now + 2 * timedelta(hours=_TICK_HOURS * _RECONCILE_COOLDOWN_TICKS)


def _write_self_authored_delta(persona_dir: Path, channel: str, delta: float) -> HookOutcome:
    """Fold a self-authored revision into the emotion engine as a signed change; no row is written.

    The delta is clamped to [-1, 1]; the signed change is the delta times 10, capped at ``extractor._MAX_DELTA_INTENSITY``
    (``signed_change_values``), so one reconcile can't peg a channel any more than one chat-turn extraction can. The channel
    is checked against her vocabulary by the engine's fold (``fold_change``) through ``vocabulary_access.names_used``: in the
    bridge a channel she does not have is added as a placeholder entry and folded; with no bridge (a command process) it is
    dropped.

    Returns the engine's outcome (`HookOutcome`): ``queued`` True only when the change reached the engine's queue;
    ``HookOutcome(False)`` when the channel is dropped by that check or the delta was effectively zero (the caller checks the
    channel before the gap is touched, ``_dropped_channel_reason``, so a drop here means her vocabulary changed in between, and
    the caller then puts the gap back and reports the drop, #875); and
    ``failure`` set when the engine swallowed a failure (``fold_change`` never raises). It can still RAISE from the
    vocabulary check (``vocabulary_access.names_used``) or ``engine_for``; the caller catches that.
    """
    from brain.chat.extractor import signed_change_values
    from brain.emotion import engine, vocabulary_access

    changes = signed_change_values({channel: _clamp_delta(delta)})
    if not changes:
        return engine.HookOutcome(False)
    if vocabulary_access.names_used(persona_dir, [channel])[channel] is None:
        return engine.HookOutcome(False)
    return engine.engine_for(persona_dir).fold_change(changes, None, "self_model_reconcile")


def _dropped_channel_reason(persona_dir: Path, channel: str, delta: float) -> str | None:
    """The tool result's text when a non-zero change on `channel` would be dropped for its name (#816), else None.

    The same check the fold makes (``vocabulary_access.names_used``), run before the gap is touched: in the bridge a channel she
    does not have is added as a placeholder entry here, so the fold then finds it in place. A zero change is never checked: it
    folds nothing, and checking it would add a placeholder for a change that never happens. It can RAISE from the vocabulary
    check; the caller catches that.
    """
    from brain.chat.extractor import signed_change_values
    from brain.emotion import vocabulary_access

    if not signed_change_values({channel: _clamp_delta(delta)}):
        return None
    if vocabulary_access.names_used(persona_dir, [channel])[channel] is not None:
        return None
    return _dropped_channel_text(channel)


def _dropped_channel_text(channel: str) -> str:
    """The tool result's text for a channel her vocabulary does not hold: the gate refuses the name, or nothing could add it."""
    from brain.emotion import vocabulary

    template = _NAME_REFUSED if vocabulary.gate_name(channel) is None else _NAME_MISSING
    return template.format(channel=channel)


def _propose_vocabulary_candidate(persona_dir: Path) -> dict[str, Any]:
    """Run the guarded vocabulary-crystalliser path for a named unnamed pressure.

    R-A: this NEVER mints her literal ``name`` word. It runs ``crystallize_vocabulary`` (deterministic, evidence-
    grounded, a half-life that is the mean of its parents', real description, deduped against existing
    channels) through the growth scheduler's guarded append path. If no memory
    evidence supports a new emotional configuration, nothing is added.

    Returns a small status dict for the tool result.
    """
    from brain.growth.scheduler import run_growth_tick
    from brain.memory.store import MemoryStore

    store = MemoryStore(persona_dir / "memories.db")
    try:
        result = run_growth_tick(persona_dir, store, _utcnow())
    finally:
        store.close()
    return {
        "emotions_added": result.emotions_added,
        "proposals_seen": result.proposals_seen,
    }


def reconcile_self_read(
    *,
    persona_dir: Path,
    action: str,
    channel: str | None = None,
    delta: float | None = None,
    name: str | None = None,
    **_unused: Any,
) -> dict[str, Any]:
    """Self-authored reconciliation of the current gap. See module docstring.

    Always fail-soft: a malformed call, an accept/revise channel her vocabulary cannot hold (checked before the state change,
    #816, so nothing is changed; or gone by the fold with nothing to add it back, #875, so the gap is put back when it can be),
    a state lock that never came, and a step after the state change that failed (the growth tick for ``name`` raised; the fold of the delta for accept/revise raised, or the engine swallowed a
    failure and the change did not reach its queue) each return an ``{"error": ...}`` dict, with a plain reason for the
    class of the error, rather than raising into the chat turn. A change already saved stays saved and the audit counter
    is not incremented for a call that returned an error. ``delta_written`` is True only when the change reached the queue.
    """
    from brain.chat.extractor import signed_change_values
    from brain.self_model.resolve import increment_reconciles

    now = _utcnow()

    if action in ("accept", "revise"):
        if not channel:
            return {"error": f"{action} requires a 'channel'"}

        before: Gap | None = None  # the gap as it was, and as this call saved it: what an undo needs (#875)
        acknowledged: Gap | None = None

        def acknowledge(gap: Gap) -> None:
            nonlocal before, acknowledged
            before, acknowledged = replace(gap), gap
            gap.status = "acknowledged"
            gap.channel_cooldowns = {**(gap.channel_cooldowns or {}), channel: _cooldown_until(now)}
            gap.last_seen_ts = _iso(now)

        # The channel is checked before the gap is touched (#816): a channel her vocabulary cannot hold would fold nothing, so
        # the call says so and changes nothing (no acknowledged status, no cooldown, no count).
        try:
            dropped = _dropped_channel_reason(persona_dir, channel, delta if delta is not None else 0.0)
        except LockTimeoutError as exc:
            # Nothing has been changed yet, so the busy text (not the change step's, which says the gap is acknowledged).
            logger.warning("reconcile_self_read: the channel check: %s; nothing was changed", exc)
            return {"error": _busy_text(exc)}
        except Exception as exc:  # noqa: BLE001  the tool result says the step did not finish and why; the cause goes to the log
            return _step_failed(_CHANGE_UNFINISHED, "change", exc=exc)
        if dropped is not None:
            return {"error": dropped}
        # The state change comes before the fold: if its lock wait gives up, nothing has been written yet, so the same call can
        # simply be made again (the delta written first would be written twice).
        busy = _change_current_gap(persona_dir, acknowledge)
        if busy is not None:
            return busy
        try:
            outcome = _write_self_authored_delta(persona_dir, channel, delta if delta is not None else 0.0)
        except Exception as exc:  # noqa: BLE001  the tool result says the step did not finish and why; the cause goes to the log
            return _step_failed(_CHANGE_UNFINISHED, "change", exc=exc)
        if outcome.failure is not None:
            # The engine swallowed a failure: the change did not reach the queue, so no success is reported. The gap is already
            # acknowledged with its channel cooldown (the state change came first, as RC18 left it), and the kindled can make
            # the call again straight away: a retry is not refused, and with nothing queued it cannot write the change twice.
            return _step_failed(_CHANGE_UNFINISHED, "change", outcome=outcome)
        if not outcome.queued and signed_change_values({channel: _clamp_delta(delta if delta is not None else 0.0)}):
            # Her vocabulary lost the channel between the check and the fold, and nothing could add it back at the fold (a
            # bridge would have), so a real change was dropped (#875): put the gap back and say so, with no count. A zero change
            # folds nothing by design and stays ok below.
            if before is not None and acknowledged is not None:
                kept = _undo_acknowledgement(persona_dir, before, acknowledged)
                if kept is not None:
                    return kept
            return {"error": _dropped_channel_text(channel)}
        # Dead-loop observability (R-E4): record a successful reconcile so the
        # "surfaces-but-never-reconciles" ratio is visible without LLM spend.
        increment_reconciles(persona_dir)
        return {"ok": True, "action": action, "channel": channel, "delta_written": outcome.queued}

    if action == "dismiss":

        def dismiss(gap: Gap) -> None:
            gap.status = "dismissed"
            if channel:
                gap.channel_cooldowns = {
                    **(gap.channel_cooldowns or {}),
                    channel: _cooldown_until(now),
                }
            gap.last_seen_ts = _iso(now)

        busy = _change_current_gap(persona_dir, dismiss)
        if busy is not None:
            return busy
        increment_reconciles(persona_dir)
        return {"ok": True, "action": "dismiss", "channel": channel}

    if action == "name":
        if not name or not str(name).strip():
            return {"error": "name requires a non-empty 'name'"}

        def note_named(gap: Gap) -> None:
            # ``name`` resolves *unnamed pressure*. Only mark the gap acknowledged
            # if it actually carried unnamed pressure — a pure channel divergence
            # is not what ``name`` addressed, so leave its status untouched.
            if gap.unnamed_pressure > 0.0:
                gap.status = "acknowledged"
            gap.last_seen_ts = _iso(now)

        # State change first, as for accept/revise: a lock timeout leaves nothing done.
        busy = _change_current_gap(persona_dir, note_named)
        if busy is not None:
            return busy
        try:
            candidate = _propose_vocabulary_candidate(persona_dir)
        except Exception as exc:  # noqa: BLE001  the tool result says the step did not finish; the cause goes to the log
            # The state change above stays saved, and so does any name the tick added before it raised; the counter is skipped.
            return _step_failed(_NAMING_UNFINISHED, "naming", exc=exc)
        increment_reconciles(persona_dir)
        return {"ok": True, "action": "name", "name": name, **candidate}

    return {"error": f"unknown action: {action!r}"}


def _change_current_gap(persona_dir: Path, change: Callable[[Gap], None]) -> dict[str, Any] | None:
    """Load, change and save the current gap under the state lock (#558); no current gap → nothing to do.

    The memory write or growth tick that goes with a reconcile runs after this, outside the lock, so the lock covers
    only the state file's own load → change → save, and a supervisor tick saving at the same moment is never lost or
    clobbered. The wait for the lock is bounded: when another writer keeps it for the whole wait, nothing is changed
    and the error result for the tool is returned (None on success).
    """
    try:
        with locked(persona_dir):
            state, _recovered = load_or_recover(persona_dir)
            if state.current_gap is None:
                return None
            change(state.current_gap)
            save(persona_dir, SelfModelState(current_gap=state.current_gap, gap_history=state.gap_history))
    except LockTimeoutError as exc:
        logger.warning("reconcile_self_read: %s; nothing was changed", exc)
        return {"error": _busy_text(exc)}
    return None


def _undo_acknowledgement(persona_dir: Path, before: Gap, acknowledged: Gap) -> dict[str, Any] | None:
    """Put the current gap back to `before` under the state lock, after a change that was dropped (#875); None when done.

    Only while the current gap is still exactly the one this call saved (`acknowledged`): a gap another writer replaced or
    changed since is theirs and stays. When the gap can't be put back, the error result for the tool is returned instead, one
    that doesn't say nothing was changed. A lock wait that gives up leaves the gap acknowledged with its cooldown, which is
    what the last part of the change step's lock text says (its first part gives the busy file as the reason the change was
    not applied, though the channel was dropped first). Accepted, very rare: two overlapping calls on one channel that are
    both dropped, or a tick that replaces the gap in between, can leave the channel in cooldown with nothing folded.
    """
    try:
        with locked(persona_dir):
            # Raises when the file cannot be read; load_or_recover gives an empty state then, as if the gap had changed.
            read_json(persona_dir / SELF_MODEL_STATE_FILENAME, default=lambda: None, recover=Recovery.CONTENT)
            state, _recovered = load_or_recover(persona_dir)
            if state.current_gap == acknowledged:
                save(persona_dir, SelfModelState(current_gap=before, gap_history=state.gap_history))
                return None
    except LockTimeoutError as exc:  # its text says already that the gap is marked as acknowledged
        return _step_failed(_CHANGE_UNFINISHED, "change", exc=exc)
    except Exception as exc:  # noqa: BLE001  the tool result says the step did not finish and why; the cause goes to the log
        failed = _step_failed(_CHANGE_UNFINISHED, "change", exc=exc)
        return {"error": f"{failed['error']} {_GAP_NOT_REOPENED}"} if before.status == "open" else failed
    logger.warning("reconcile_self_read: the change was dropped and the gap has changed since; it was not put back")
    return {"error": f"{_CHANGE_UNFINISHED}: {_REASON_UNEXPECTED}"}
