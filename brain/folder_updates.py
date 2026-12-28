"""The one-time updates of a kindled's folder, and the step that runs the due ones (#594).

Every new one-time update goes in ``UPDATES``; no new separate check is added. A line of the list holds the update's
number and its function. A pull request writes None as the number; the job on main puts the number in.

The function takes the persona folder, returns normally when done and raises when it failed: one that only logs its
failure counts as done. It must be safe to stop halfway,
safe to run any number of times (an unnumbered one runs every time the step does), safe on a folder that later updates
have already converted, and safe while another command is using the folder (the step ends no running command). Where
it replaces stored data, it checks that the new copy is complete and correct before the old one goes.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path

from brain.build_identity import read_main_number
from brain.persona_config import PersonaConfig
from brain.utils.file_ops import stat_path

logger = logging.getLogger(__name__)

# Read at import, so the number and the list come from the same copy of the files.
APP_NUMBER = read_main_number(Path(__file__).parent)

# A long update inside a brain start must record progress as the feelings rebuild does, or the desktop app gives the
# start up (see _stop_for_rebuild in brain/bridge/daemon.py).
# Accepted limit: the number covers the whole folder, so it does not show a single file that comes back in an older form
# (a backup, a repair, an older app that left the number as it was). The list is empty, so no update can be missed yet;
# the first update added must handle that.
UPDATES: list[tuple[int | None, Callable[[Path], None]]] = []


def _due(folder_number: int) -> list[Callable[[Path], None]]:
    return [update for number, update in UPDATES if number is None or number > folder_number]


def step_needed(persona_dir: Path) -> bool:
    """Would ``run_due_updates`` have anything to do: an update due, or another number to record? Raises when the folder's
    entry cannot be read."""
    if APP_NUMBER is None:
        return False
    folder_number = PersonaConfig.load(persona_dir / "persona_config.json").last_main_number
    return bool(_due(folder_number)) or folder_number != APP_NUMBER


def run_due_updates(persona_dir: Path) -> None:
    """Run the updates due for ``persona_dir``, then record this app's number there. Never raises on a failure.

    Due: the number is None or above the folder's. The record is written only when all of them succeeded, the config
    file exists and its number differs; a lower number is written too (an older version writes its own).
    """
    if APP_NUMBER is None:
        return
    path = persona_dir / "persona_config.json"
    try:
        folder_number = PersonaConfig.load(path).last_main_number
        from brain.cli import _run_model_migration  # in the function: brain.cli imports this module

        # Before any save: a save gives the file a new modified time, which the decision may go by.
        if _run_model_migration():
            raise RuntimeError("the model migration's decision is still owed")
        for update in _due(folder_number):
            update(persona_dir)
        if stat_path(path) is not None:
            config = PersonaConfig.load(path)  # read again: an update may have changed it
            if config.last_main_number != APP_NUMBER:
                config.last_main_number = APP_NUMBER
                config.save(path)
    except Exception:  # noqa: BLE001 - a failed update, read or write must never stop a start or a command
        logger.exception(
            "the one-time updates of %s did not finish; its number was not recorded", persona_dir
        )
