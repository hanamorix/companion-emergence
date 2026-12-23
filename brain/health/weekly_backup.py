"""The weekly backup step (#838 spec 7.8, 7.9): the conversations that have ended move into ``backups/conversations.zip``, and
every upload not yet in ``backups/uploads.zip`` is added to it.

A conversation has ended when it has no buffer (a weekly or stale-resume rollover, a session close). This sweep is the only
thing that moves a copy into the zip. It refreshes the copies with the daily step first, because a rollover and a close write
the last turns and the stats row just before the buffer goes, and a member is never replaced. A conversation the step could not
settle keeps its loose copies.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from functools import partial
from pathlib import Path

from brain import dev_constants
from brain.health.backup_zip import add_to_zip, member_names
from brain.health.blob_repair import BlobState, move_damaged_blob_aside, name_sha, read_blob_bytes
from brain.health.daily_copy import ACTIVE_FOLDER, ARCHIVE_FOLDER, run_conversation_copies
from brain.health.report import report_io_fault
from brain.images import image_blob_sha
from brain.ingest.buffer import conversation_file_session
from brain.utils.file_ops import delete_file, list_dir, read_bytes_stat, stat_path

logger = logging.getLogger(__name__)


def run_weekly_backups(persona_dir: Path, should_stop: Callable[[], bool] | None = None) -> None:
    """Both halves; one that fails is reported or logged and does not stop the other. ``should_stop`` ends either half between
    two files: its zip keeps what was added, and the next run adds the rest, seen from the members' names.

    Accepted edge (P4): a computer switched off, or an app killed, in the middle of a run loses that run's work, because
    nothing is published before the end or a stop. If every run ended that way, there would never be a backup of the uploads.
    The uploads themselves are not touched."""
    backups = persona_dir / dev_constants.BACKUPS_DIRNAME
    for step, zip_name in (
        (_sweep_conversations, dev_constants.CONVERSATIONS_BACKUP_ZIP),
        (_back_up_uploads, dev_constants.UPLOADS_BACKUP_ZIP),
    ):
        try:
            step(persona_dir, backups / zip_name, should_stop=should_stop)
        except OSError as exc:
            logger.warning("weekly backup: %s left as it was: %s", zip_name, exc, exc_info=True)
            report_io_fault(persona_dir, backups / zip_name, exc)
        except Exception:  # noqa: BLE001 - one half never stops the other
            logger.exception("weekly backup: %s failed", zip_name)


def _ended_copies(persona_dir: Path) -> dict[str, list[str]]:
    """The loose copies of the conversations with no buffer: ``{sid: [paths relative to the persona folder]}``."""
    found: dict[str, list[str]] = {}
    for folder in (ARCHIVE_FOLDER, ACTIVE_FOLDER):
        for name in sorted(list_dir(persona_dir / dev_constants.BACKUPS_DIRNAME / folder)):
            parsed = conversation_file_session(name)
            if parsed is None or stat_path(persona_dir / ACTIVE_FOLDER / f"{parsed[0]}.jsonl") is not None:
                continue
            found.setdefault(parsed[0], []).append(f"{folder}/{name}")
    return found


def _sweep_conversations(persona_dir: Path, zip_path: Path, *, should_stop: Callable[[], bool] | None) -> None:
    ended = set(_ended_copies(persona_dir))
    if not ended:
        return
    result = run_conversation_copies(persona_dir, only=ended, should_stop=should_stop)
    unsettled = result.held.keys() | result.stale  # a copy that was not written is older than its file
    # Listed again: the refresh may have made a copy, and a put-back may have brought a buffer back.
    names = [name for sid, names in _ended_copies(persona_dir).items() if sid in ended - unsettled for name in names]
    copies = persona_dir / dev_constants.BACKUPS_DIRNAME
    held = add_to_zip(zip_path, ((name, partial(_bytes_of, persona_dir, copies / name)) for name in names), should_stop=should_stop)
    for name, same in held.items():  # the zip that holds them is published
        if same:
            delete_file(copies / name)
        else:
            report_io_fault(persona_dir, copies / name, OSError(f"{zip_path.name} already holds a different {name}; both are kept"))


def _bytes_of(persona_dir: Path, path: Path) -> bytes | None:
    """The bytes of one loose copy; one that cannot be read is reported and stays, and the other copies are still added."""
    try:
        return read_bytes_stat(path)[0]
    except OSError as exc:
        report_io_fault(persona_dir, path, exc)
        return None


def _uploads(persona_dir: Path) -> list[str]:
    """Every stored upload, as its path relative to the persona folder."""
    images = [f"images/{name}" for name in list_dir(persona_dir / "images") if image_blob_sha(name) is not None]
    files = [f"files/{name}" for name in list_dir(persona_dir / "files") if name_sha(Path(name)) == name]
    return sorted(images + files)


def _upload_bytes(persona_dir: Path, path: Path) -> bytes | None:
    """The bytes of one upload when they hash to its name. A damaged one is moved aside (9.2) and one that cannot be read is
    reported; neither is added."""
    try:
        data, checked = read_blob_bytes(path)
    except FileNotFoundError:
        return None
    except OSError as exc:
        report_io_fault(persona_dir, path, exc)
        return None
    if checked.state is not BlobState.OK:
        move_damaged_blob_aside(persona_dir, path, checked)
        return None
    return data


def _back_up_uploads(persona_dir: Path, zip_path: Path, *, should_stop: Callable[[], bool] | None) -> None:
    held = member_names(zip_path)  # names are content hashes: a member is never compared again
    new = [name for name in _uploads(persona_dir) if name not in held]
    add_to_zip(zip_path, ((name, partial(_upload_bytes, persona_dir, persona_dir / name)) for name in new), should_stop=should_stop)
