"""Where a repair keeps a damaged file aside, and which folders of a persona folder the file walks skip (#838, spec 5.1, 5.4).

One function builds the path of a kept-aside file: ``<persona>/damaged_files/<stamp>/<the file's path relative to the
persona folder>``. The names of the folders that hold copies that look live (a kept-aside database set, a plain ``.jsonl``
copy, a backup) are constants in ``brain.dev_constants`` (``DAMAGED_FILES_DIRNAME``, ``RECOVER_BACKUP_PREFIX``,
``BACKUPS_DIRNAME``), and ``is_skipped_dir_name`` is the one list the JSONL pass and the database walk read.

Accepted edge (#838 5.1, P4): ``is_skipped_dir_name`` compares names folded to lower case on every filesystem, not only on
case-insensitive ones, so a folder named ``Backups`` is skipped on a case-sensitive filesystem too. The persona folder holds
no folder of that name that the walks should read.
"""

from __future__ import annotations

from pathlib import Path

from brain import dev_constants
from brain.utils.time import parse_filename_safe_timestamp


def kept_aside_path(persona_dir: Path, path: Path, stamp: str, attempt: int = 0) -> Path:
    """The place ``path`` is kept aside at: ``persona_dir/damaged_files/<stamp>/<path relative to persona_dir>``.

    Makes the folders down to the file's parent and nothing else; the file itself is the caller's to link, copy or move.
    ``attempt`` > 0 appends ``-<attempt>`` to the file name, for a caller that loops on ``FileExistsError`` because the name
    is taken (a path function cannot reserve a name). ``stamp`` must be a ``_filename_safe_timestamp`` stamp. Raises
    ``ValueError``, creating nothing, for a stamp that is not one, a negative ``attempt``, a ``path`` that is the persona
    folder or ends in ``.`` or ``..``, or a path that is not inside the persona folder once the folders are resolved
    (``Path.relative_to``, case-sensitive: a persona folder and a file spelled in different case on a case-insensitive
    volume are refused; callers derive both from one persona folder, so they agree).

    The persona folder is expected to exist. Which root a caller uses when it has no persona folder is the caller's.
    """
    parse_filename_safe_timestamp(stamp)
    if attempt < 0:
        raise ValueError(f"attempt must not be negative: {attempt}")
    if path.name in ("", ".", ".."):
        raise ValueError(f"{path} is not a file inside {persona_dir}")
    try:
        relative = (path.parent.resolve() / path.name).relative_to(persona_dir.resolve())
    except ValueError:
        raise ValueError(f"{path} is not inside {persona_dir}") from None
    if relative == Path("."):
        raise ValueError(f"{path} is the persona folder {persona_dir}, not a file inside it")
    destination = persona_dir / dev_constants.DAMAGED_FILES_DIRNAME / stamp / relative
    if attempt:
        destination = destination.with_name(f"{destination.name}-{attempt}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    return destination


def is_skipped_dir_name(name: str) -> bool:
    """Whether a child of the persona folder with this name is one the JSONL pass and the database walk skip.

    ``damaged_files`` and ``backups`` by exact name, ``recover-backup-<ts>`` by prefix, all compared folded to lower case.
    Names only: the caller applies it to the persona folder's own children.
    """
    folded = name.casefold()
    return folded in (dev_constants.DAMAGED_FILES_DIRNAME, dev_constants.BACKUPS_DIRNAME) or folded.startswith(
        dev_constants.RECOVER_BACKUP_PREFIX
    )
