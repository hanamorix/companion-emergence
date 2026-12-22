"""Daily Haiku-call budget tracker for the attunement subsystem.

Per autonomous-behaviour recipe item 2 + 3: hard cap, cap-hit → defer
without failing the reply path.
"""
from __future__ import annotations

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

from brain import dev_constants
from brain.health.json_io import Recovery, read_json, write_json
from brain.utils.file_lock import file_lock

log = logging.getLogger(__name__)

_BUDGET_FILE = "daily_budget.json"


def _budget_path(persona_dir: Path) -> Path:
    return persona_dir / "attunement" / _BUDGET_FILE


def _today_local_str(now: datetime) -> str:
    """Local-date string (user-local midnight is the reset boundary)."""
    return now.astimezone().strftime("%Y-%m-%d")


def _load(persona_dir: Path) -> dict:
    """Return the parsed budget state dict; {} is "no record yet".

    A damaged file is restored from the previous save (or a legacy .tmp sibling); with no good copy it is read as
    empty, the work runs, and a fresh count is saved (#838 3.4). An unreadable file raises ``OSError``.
    """
    path = _budget_path(persona_dir)
    # Accepted (#838 3.4): on the day of damage the cap can be used up to twice. A deleted file is a fresh count
    # even when a backup exists (a missing file is not damage, #838 2.2).
    return read_json(
        path,
        default=dict,
        recover=Recovery.HEAL,
        expect=dict,
        fallbacks=(path.with_suffix(".tmp"),),
        persona_dir=persona_dir,
    )


def _save(persona_dir: Path, state: dict) -> None:
    write_json(_budget_path(persona_dir), state, backups=1, indent=None, fsync=False, persona_dir=persona_dir)


@contextmanager
def lock(persona_dir: Path) -> Iterator[None]:
    """Hold the budget across one model call, from the read-only check (``get_remaining``) to the charge
    (``consume_call``) after a call that was not refused (#473, D24): no other caller, in this process or another,
    can check and charge in between, so the day's cap cannot be overshot. Not re-entrant: take it once, and call
    ``get_remaining`` / ``consume_call`` inside it."""
    with file_lock(_budget_path(persona_dir)):
        yield


def get_remaining(
    persona_dir: Path, *, now: datetime, cap: int | None = None
) -> int:
    if cap is None:
        cap = dev_constants.ATTUNEMENT_DAILY_BUDGET_DEFAULT
    state = _load(persona_dir)
    today = _today_local_str(now)
    if state.get("date") != today:
        return cap
    return max(0, cap - int(state.get("count", 0)))


def consume_call(
    persona_dir: Path, *, now: datetime, cap: int | None = None
) -> bool:
    """Return True if call permitted (and decrements counter); False if cap reached."""
    if cap is None:
        cap = dev_constants.ATTUNEMENT_DAILY_BUDGET_DEFAULT
    # PASS2-AT-LEAST-ONCE: a pass-2 crash/restart repeat (see
    # pass2_queue.py's drain_all_locked pop-after-process step) can call
    # this twice for one logical item, consuming one extra daily-budget
    # count. Owner-accepted 2026-09-26: "the odds of it happening are tiny,
    # the consequence if it happens are small." See #240 (emotion-system
    # untangle) for the durable fix.
    state = _load(persona_dir)
    today = _today_local_str(now)
    if state.get("date") != today:
        state = {"date": today, "count": 0}
    if int(state.get("count", 0)) >= cap:
        return False
    state["count"] = int(state.get("count", 0)) + 1
    _save(persona_dir, state)
    return True
