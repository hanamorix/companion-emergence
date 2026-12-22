"""The files whose bytes a read in this process could not get (#838 spec 2.3): the reads add, the maintenance pass takes.

Where a read meets an I/O fault (permission denied, a sharing violation, a disk read error) it calls :func:`note`; what happens to
the file is ``brain.health.unreadable``'s, at the next maintenance pass and never inside the read.

Accepted edge (#838 2.3, P4): the set is this process's own, so a fault met only by a short-lived command is reported but acted on
only when the bridge's own read of that file meets it.

No ``brain`` imports: any reader can call this.
"""

from __future__ import annotations

import threading
from pathlib import Path

_noted: set[Path] = set()
_lock = threading.Lock()


def note(path: Path | str) -> None:
    """Remember that ``path`` could not be read."""
    with _lock:
        _noted.add(Path(path))


def noted() -> list[Path]:
    """The noted paths, sorted."""
    with _lock:
        return sorted(_noted)


def forget(path: Path) -> None:
    """Drop ``path``: it reads again, is gone, or has been dealt with."""
    with _lock:
        _noted.discard(path)
