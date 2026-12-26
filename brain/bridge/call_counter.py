"""A count of every background model call, by the job that made it (#799 step 1).

Spec: ``docs/source-spec/2026-11-28-799-background-call-counter-spec.md``. Each provider's ``generate()`` calls
:func:`count_model_start` the moment it starts the model. The count goes into one file per data home,
``<KINDLED_HOME>/usage/background_calls.json``, per local day: a count for each (persona, label, model) and 24 hourly
totals. Operator tooling, not an organ (spec S33).
"""

from __future__ import annotations

import logging
import sys
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

from brain import dev_constants
from brain.health.entries import Members, Parts
from brain.health.json_io import DryRunReads, Recovery, read_json, write_json
from brain.paths import get_home
from brain.utils.file_lock import locked_within
from brain.utils.log_throttle import count_throttled

logger = logging.getLogger(__name__)

FILENAME = "background_calls.json"
UNKNOWN = "unknown"
OUTSIDE = "outside brain"
_HOURS = 24
# Modules whose frames are never the label: the providers, the tier helper and this module (spec S25, S36).
_SKIP_MODULES = frozenset({"brain.bridge.provider", "brain.bridge.model_tier", __name__})
_PASS_THROUGH = frozenset({"generate", "complete"})


def counts_path() -> Path:
    """The data home's counts file (spec S20)."""
    return get_home() / "usage" / FILENAME


def _now() -> datetime:
    """Local time, aware. A module function so tests can pin the clock."""
    return datetime.now().astimezone()


def _check_day(entry: Any) -> None:
    """Raise ValueError unless ``entry`` holds one day's shape. Only the keys read here are checked: any other key, at any
    level, is ignored and kept, so an older brain never heals away a newer brain's fields (I5, spec S34, S36)."""
    if not isinstance(entry, dict):
        raise ValueError("a day is not an object")
    counts = entry.get("counts", {})
    if not isinstance(counts, dict):
        raise ValueError("counts is not an object")
    for persona, labels in counts.items():
        if not isinstance(labels, dict):
            raise ValueError(f"persona {persona!r} is not an object")
        for label, models in labels.items():
            if not isinstance(models, dict) or not all(type(n) is int and n >= 0 for n in models.values()):
                raise ValueError(f"label {label!r} is not a map of counts")
    hours = entry.get("hours", [0] * _HOURS)
    if not (isinstance(hours, list) and len(hours) == _HOURS and all(type(n) is int and n >= 0 for n in hours)):
        raise ValueError("hours is not 24 counts")


def _is_day(key: str) -> bool:
    """A member of ``days`` this module wrote; any other is carried and never judged (#838 3.13)."""
    try:
        date.fromisoformat(key)
    except ValueError:
        return False
    return True


# The entries of the counts file (#838 3.13, 3.16): each day, named by its date. A file that belongs to no persona.
_ENTRIES = Parts({"days": Members(_check_day, keyok=_is_day, always=False)})


def _is_provider_method(frame: Any) -> bool:
    """A ``generate`` / ``complete`` frame of a provider-like object: its ``self``'s class has a callable ``generate``
    (the class attribute, so no instance ``__getattr__`` or property runs). Covers the chat server's proxy (spec S31)."""
    if frame.f_code.co_name not in _PASS_THROUGH:
        return False
    owner = frame.f_locals.get("self")
    return owner is not None and callable(getattr(type(owner), "generate", None))


def _caller_label() -> str:
    """The first brain frame outside the providers, as ``<module minus brain.>.<qualified function>`` (spec S17, S25).

    A module is read from ``f_globals["__name__"]``, never from a file path (Windows separators, the overlay layout).
    Any error here labels the call ``unknown``, so the count still happens."""
    try:
        frame: Any = sys._getframe(2)  # 0 = here, 1 = count_model_start, 2 = its caller
        while frame is not None:
            module = frame.f_globals.get("__name__", "")
            if module.startswith("brain.") and module not in _SKIP_MODULES and not _is_provider_method(frame):
                return f"{module[len('brain.'):]}.{frame.f_code.co_qualname}"
            frame = frame.f_back
        return OUTSIDE
    except Exception:  # noqa: BLE001 - a label problem must not cost the count
        return UNKNOWN


def _increment(data: dict, *, now: datetime, persona: str, label: str, model: str) -> None:
    """Add one count to ``data`` in place (unknown keys survive) and drop days past the keep window."""
    entry = data.setdefault("days", {}).setdefault(now.date().isoformat(), {})
    models = entry.setdefault("counts", {}).setdefault(persona, {}).setdefault(label, {})
    models[model] = models.get(model, 0) + 1
    hours = entry.setdefault("hours", [0] * _HOURS)
    hours[now.hour] += 1
    oldest = now.date() - timedelta(days=dev_constants.BACKGROUND_CALLS_KEEP_DAYS - 1)  # today and the 29 before it
    for day in [d for d in data["days"] if _older(d, oldest)]:
        del data["days"][day]


def _older(day: str, oldest: date) -> bool:
    try:
        return date.fromisoformat(day) < oldest
    except ValueError:
        return False  # not a day key this module wrote: kept, as every unknown key is


def _write(path: Path, data: dict) -> None:
    """The write seam (no backups, no fsync: a counter needs neither)."""
    write_json(path, data, fsync=False)


def count_model_start(model: str, persona_dir: Path | str | None, dry_reads: DryRunReads | None = None) -> None:
    """Count one background model start. Never raises: any error, a lock wait that runs out included, is logged at most
    once an hour and the call goes ahead uncounted (spec S22, S30).

    ``dry_reads`` is a ``--dry-run`` command's collector (a dry run that calls the model, soul review): the counts file is first
    read without repair; a damaged one is recorded in the collector (the command names it and offers to repair it) and this call
    goes uncounted, so the count does not write over it (#838 B11 Q4). A readable file is counted as every call is."""
    try:
        now = _now()
        persona = Path(persona_dir).name if persona_dir is not None else UNKNOWN  # a str folder counts too
        label = _caller_label()
        path = counts_path()
        if dry_reads is not None:
            read_json(path, default=dict, entries=_ENTRIES, recover=Recovery.HEAL, dry_reads=dry_reads)
            if any(found.path == path for found in dry_reads.damaged):
                return
        path.parent.mkdir(parents=True, exist_ok=True)
        with locked_within(path, dev_constants.BACKGROUND_CALLS_LOCK_WAIT_S):
            data = read_json(path, default=dict, entries=_ENTRIES, recover=Recovery.HEAL)
            _increment(data, now=now, persona=persona, label=label, model=str(model))
            _write(path, data)
    except Exception as exc:  # noqa: BLE001 - counting must never fail a model call
        count_throttled(
            logger,
            "call_counter",
            logging.WARNING,
            "background-call counter: a call went uncounted (%s: %s)",
            type(exc).__name__,
            exc,
            interval_s=3600,
        )


def read_counts() -> dict:
    """The counts file for readers (`nell usage`, `/health`): no counter lock; a damaged file is repaired, one that cannot
    be read reads as no data."""
    try:
        return read_json(counts_path(), default=dict, entries=_ENTRIES, recover=Recovery.DEFAULT)
    except Exception:  # noqa: BLE001 - a reader shows nothing rather than failing
        return {}


def today_total(now: datetime | None = None) -> int:
    """Today's home-wide count (``/health`` ``background_calls_today``); 0 when there is no file or it cannot be read."""
    try:
        day = (now or _now()).date().isoformat()
        return sum(read_counts().get("days", {}).get(day, {}).get("hours", []))
    except Exception:  # noqa: BLE001 - /health must never fail on the counter
        return 0
