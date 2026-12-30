"""The one-time updates of a kindled's folder, and the step that runs the due ones (#594).

Every new one-time update goes in ``UPDATES`` as (None, function), not in a new separate check; the job on main puts the
number in. The function takes the persona folder and raises when it failed (logging alone counts as done). It must be
safe to stop halfway, to run any number of times, on a folder later updates have converted, and while another command
uses the folder. Where it replaces stored data, it checks the new copy is complete and correct before the old one goes.

A failed update stops the ones after it, unless it raises ``IndependentUpdateError``, which only an update that converts
nothing may raise: the later ones then run, the number is not recorded, and all due updates run again. A later update
that rewrites parse_failures.jsonl keeps the rows of notes still to be written (#1058).
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path

from brain.build_identity import read_main_number
from brain.notes.recover import recover_lost_notes
from brain.persona_config import PersonaConfig
from brain.update_errors import IndependentUpdateError
from brain.utils.file_ops import stat_path
from brain.utils.log_throttle import warn_throttled

logger = logging.getLogger(__name__)

# Read at import (brain.cli imports this early, before any lock wait): number and list from the same copy of the files.
APP_NUMBER = read_main_number(Path(__file__).parent)

_NOT_FINISHED = "the one-time updates of %s did not finish (%s); its number was not recorded"

# A long update inside a brain start must record progress as the feelings rebuild does, or the desktop app gives the
# start up (see _stop_for_rebuild in brain/bridge/daemon.py).
# Accepted limit: one number for the whole folder misses a single file that comes back older (backup, repair, older app).
# The first update that converts a file must handle that.
UPDATES: list[tuple[int | None, Callable[[Path], None]]] = [
    (None, recover_lost_notes),
]


def _due(folder_number: int) -> list[Callable[[Path], None]]:
    return [update for number, update in UPDATES if number is None or number > folder_number]


def step_needed(persona_dir: Path) -> bool:
    """An update due, or another number to record? Raises when the folder's entry cannot be read."""
    if APP_NUMBER is None:
        return False
    folder_number = PersonaConfig.load(persona_dir / "persona_config.json", persona_dir=persona_dir).last_main_number
    return bool(_due(folder_number)) or folder_number != APP_NUMBER


def run_due_updates(persona_dir: Path) -> None:
    """Run the due updates, then record this app's number, even one lower than the folder's. Never raises."""
    if APP_NUMBER is None:
        return
    path = persona_dir / "persona_config.json"
    owed = blocked = False
    try:
        folder_number = PersonaConfig.load(path, persona_dir=persona_dir).last_main_number
        from brain.cli import _run_model_migration  # in the function: brain.cli imports this module

        # Before any save: a save gives the file a new modified time, which the decision may go by.
        owed = _run_model_migration()
        if owed:
            raise RuntimeError("the model migration's decision is still owed")
        for update in _due(folder_number):
            try:
                update(persona_dir)
            except IndependentUpdateError as exc:
                blocked = True
                key = f"folder_updates:{persona_dir}:{update.__name__}"
                warn_throttled(logger, key, _NOT_FINISHED, persona_dir, exc, exc_message=False)
        if not blocked and stat_path(path) is not None:
            config = PersonaConfig.load(path, persona_dir=persona_dir)  # read again: an update may have changed it
            if config.last_main_number != APP_NUMBER:
                config.last_main_number = APP_NUMBER
                config.save(path, persona_dir=persona_dir)
    except Exception as exc:  # noqa: BLE001 - a failed update, read or write must never stop a start or a command
        why = "the model migration's decision is still owed" if owed else f"{type(exc).__name__}, errno {getattr(exc.__cause__ or exc, 'errno', None)}"
        warn_throttled(logger, f"folder_updates:{persona_dir}", _NOT_FINISHED, persona_dir, why, exc_message=False)
