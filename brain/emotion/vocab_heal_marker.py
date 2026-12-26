"""The memory heal's one-time marker (#784 A4 item 2).

The loader's memory heal (`persona_loader._heal_referenced_but_unregistered`) scans every active memory for a feeling name her
vocabulary lacks. Since #803 every memory write checks its names, so a new orphan name appears only where a file that was reset,
rebuilt, repaired or replaced lost names, or where memories are restored with their names unchecked (`nell recover`, the
add-back). So the heal runs once, writes this marker, and later loads skip it. Each of those deletes the marker, so the next
store-carrying load heals again.

The marker lives in `<persona>/cadence/vocab_heal_final.json`: `{"healed_at": <iso>, "healed": <n>}`. A marker that cannot be read
counts as absent (the heal runs again, which costs only a scan). Unknown fields are ignored, so an older brain can read a newer one.
"""

from __future__ import annotations

import logging
from datetime import UTC, datetime
from pathlib import Path

from brain.health.json_io import read_json, write_json
from brain.paths import cadence_state_path
from brain.utils.file_ops import delete_file

logger = logging.getLogger(__name__)

MARKER_FILENAME = "vocab_heal_final.json"


def marker_path(vocab_path: Path) -> Path:
    """The marker beside the vocabulary file at `vocab_path` (its persona folder)."""
    return cadence_state_path(Path(vocab_path).parent, MARKER_FILENAME)


def is_healed(vocab_path: Path, *, persona_dir: Path | None = None) -> bool:
    """Whether the final heal already ran for this vocabulary file. An unreadable or malformed marker counts as absent."""
    # Accepted (#838 B72, P4): a read that fails runs the heal once more; not saving the mark would repeat it with the fault.
    data = read_json(marker_path(vocab_path), default=dict, expect=dict, persona_dir=persona_dir)
    return isinstance(data.get("healed_at"), str)


def mark_healed(vocab_path: Path, healed: int) -> None:
    """Record that the final heal ran. Best effort: a marker that cannot be written only means the next load heals again."""
    marker = marker_path(vocab_path)  # the marker, not her vocabulary file (the writers ratchet looks for "vocab" in a write's arguments)
    write_json(
        marker,
        {"healed_at": datetime.now(UTC).isoformat(), "healed": healed},
        indent=None,
        fsync=False,
        on_error="log",
    )


def clear(vocab_path: Path) -> None:
    """Delete the marker after a rebuild or repair of the file, so the next store-carrying load heals again."""
    marker = marker_path(vocab_path)
    try:
        delete_file(marker)
    except OSError as exc:
        logger.warning("could not delete the vocabulary heal marker %s: %s", marker, exc)
