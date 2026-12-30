"""Warn about a fail-soft failure without flooding the log (#367).

Readers that substitute a safe default on error (a recovery flag, a presence
signal, a pending-write record) run on every poll or tick. Logging each failure
at WARNING floods the runtime log; logging at DEBUG hides it, since the runtime
handler is INFO. ``warn_throttled`` warns with the active traceback at most
once per key per ``INTERVAL_S`` and logs at DEBUG in between, so a persistent
failure is reported a few times a day and a later re-break warns again. ``due_throttled`` is the same interval for a
caller that needs the yes or no (whether to write a report row) instead of a log line.
"""

from __future__ import annotations

import logging
import sys
import threading
import time
import traceback

INTERVAL_S = 6 * 3600.0

# Interval table shared by both functions; each namespaces its keys ("warn:" /
# "count:") so the same caller key cannot throttle the other function's line
# (#368). Guarded by test_warn_and_count_do_not_cross_throttle_on_the_same_key.
_last: dict[str, float] = {}
_counts: dict[str, int] = {}
_lock = threading.Lock()


class PrivateMessageError(Exception):
    """Never raised: stands in a log record for an exception whose message is private, and prints as its shortened trace."""

    def __str__(self) -> str:
        return f"\n{self.args[0]}"


def _trace_without_messages(exc: BaseException | None) -> str:
    """The traceback of ``exc`` and of what led to it, oldest first: places, types and error numbers only, no message and no
    notes."""
    parts: list[str] = []
    seen: set[int] = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        frames = "".join(traceback.format_tb(exc.__traceback__))
        name = type(exc).__name__
        if (errno := getattr(exc, "errno", None)) is not None:
            name += f", errno {errno}"
        elif code := getattr(exc, "sqlite_errorname", None):
            name += f", {code}"
        parts.append(f"Traceback (most recent call last):\n{frames}{name}")
        exc = exc.__cause__ or (None if exc.__suppress_context__ else exc.__context__)
    return "\n\nwhich led to:\n\n".join(reversed(parts))


def without_messages() -> PrivateMessageError:
    """The ``exc_info`` of a log line about the exception being handled, where it or one that led to it can quote private
    text (#428, #1049): the traceback says where it failed, with each type and error number, and no message."""
    return PrivateMessageError(_trace_without_messages(sys.exception()))


def _due(key: str, interval_s: float) -> bool:
    """True (and restart the interval) if ``key`` has not logged loudly within ``interval_s``.
    Caller holds ``_lock``."""
    now = time.monotonic()
    last = _last.get(key)
    if last is None or now - last >= interval_s:
        _last[key] = now
        return True
    return False


def due_throttled(key: str) -> bool:
    """True (and restart the interval) if ``key`` has not been due within ``INTERVAL_S``; the callable form of ``_due`` for a
    caller that decides whether to act at all, not only how loudly to log (#838: a repeating failure is one alarm-log row per
    file per interval, ``brain.health.report``).

    Takes the lock itself. Its keys are their own namespace ("due:"), as the warn and count keys are, so a key used here never
    throttles a log line and a log line never throttles it."""
    with _lock:
        return _due("due:" + key, INTERVAL_S)


def warn_throttled(
    logger: logging.Logger, key: str, msg: str, *args: object, exc_info: bool = True, exc_message: bool = True
) -> None:
    """Log ``msg % args`` (with the active exception unless ``exc_info=False``):
    WARNING if ``key`` has not warned in the last ``INTERVAL_S``, DEBUG otherwise.

    ``exc_message=False`` is for reads of private text (#428): the traceback is :func:`without_messages`. SQLite quotes
    the text of a row that is not UTF-8 in its error."""
    with _lock:
        warn = _due("warn:" + key, INTERVAL_S)
    # Handed over as the record's exception, so a terminal that shows only the message (#611) stays at one line.
    exc = without_messages() if exc_info and not exc_message else exc_info
    (logger.warning if warn else logger.debug)(msg, *args, exc_info=exc)


def count_throttled(
    logger: logging.Logger,
    key: str,
    level: int,
    msg: str,
    *args: object,
    interval_s: float = INTERVAL_S,
) -> int:
    """Count one firing of a cap or gate under ``key`` (#368) and log ``msg % args``
    with the running count: at ``level`` if ``key`` has not logged at that level in
    the last ``interval_s``, DEBUG otherwise. Returns the count since process start.

    For events that are expected, not failures, so there is no traceback. Counts are
    in-process only and reset on restart; firings after the last loud line show
    only at DEBUG until the next interval.

    ``key`` starts with ``<area>:<site>``, two fixed names: ``/health`` shows that
    part (``counts_since_start``), so no path, name or other text of the persona may
    be in it. Anything after a second colon (a path that gives each file its own
    interval) stays in this process."""
    with _lock:
        n = _counts[key] = _counts.get(key, 0) + 1
        loud = _due("count:" + key, interval_s)
    logger.log(level if loud else logging.DEBUG, msg + " (%d since start)", *args, n)
    return n


def counts_since_start() -> dict[str, int]:
    """How often each ``count_throttled`` site has fired in this process, summed per
    ``<area>:<site>`` (the rest of a key can hold a path or an emotion's name).

    Reader: ``/health``'s ``cap_counts_since_start`` (#501). The counts are kept in
    memory only and start at 0 with every process, by decision: ``uptime_s`` in the
    same answer is the time they cover."""
    with _lock:
        counts = dict(_counts)
    out: dict[str, int] = {}
    for key, n in counts.items():
        site = ":".join(key.split(":", 2)[:2])
        out[site] = out.get(site, 0) + n
    return out
