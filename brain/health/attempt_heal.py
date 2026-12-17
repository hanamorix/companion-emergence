"""The legacy JSON save wrapper, kept for the held felt-time files (#838 spec 3.11).

The plain-text heal that lived here (``attempt_heal_text``) is gone: ``brain.health.json_io.read_text_result`` is the one text read.
The atomic writers (the .bak rotation, the unique temp, the retried replace) live in ``brain.utils.atomic_write``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from brain.utils.atomic_write import save_with_backup_text


def save_with_backup(path: Path, data: Any, backup_count: int = 3) -> None:
    """Atomic JSON save with .bak rotation. Delegates to save_with_backup_text."""
    save_with_backup_text(path, json.dumps(data, indent=2) + "\n", backup_count=backup_count)
