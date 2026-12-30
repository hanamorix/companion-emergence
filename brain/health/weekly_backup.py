"""The weekly backup step (#838 spec 7.8, 7.9): the conversations that have ended move into ``backups/conversations.zip``, every
upload not yet in ``backups/uploads.zip`` is added to it, and one that it holds and the disk lacks is put back.

A conversation has ended when it has no buffer (a weekly or stale-resume rollover, a session close). This sweep is the only
thing that moves a copy into the zip. It refreshes the copies with the daily step first, because a rollover and a close write
the last turns and the stats row just before the buffer goes, and a member is never replaced. A conversation the step could not
settle keeps its loose copies.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from datetime import UTC, datetime
from functools import partial
from pathlib import Path

from brain import dev_constants
from brain.health import question_notice
from brain.health.anomaly import BrainAnomaly
from brain.health.backup_zip import (
    Rebuilt,
    add_to_zip,
    held_or_full,
    member_names,
    own_name,
    rebuild_zip,
    take_over_staged,
)
from brain.health.blob_repair import (
    BlobState,
    check_blob,
    move_damaged_blob_aside,
    name_sha,
    put_back_missing_upload,
    read_blob_bytes,
)
from brain.health.daily_copy import ACTIVE_FOLDER, ARCHIVE_FOLDER, run_conversation_copies
from brain.health.json_io import split_jsonl
from brain.health.report import report_anomaly, report_io_fault
from brain.health.unreadable import read_fault
from brain.images import compute_sha, image_blob_sha, media_type_to_ext, sniff_media_type
from brain.ingest.buffer import conversation_file_session
from brain.utils.damaged_files import link_aside, move_aside
from brain.utils.file_ops import delete_file, list_dir, read_bytes_stat, stat_path
from brain.utils.log_throttle import without_messages
from brain.utils.time import _filename_safe_timestamp

logger = logging.getLogger(__name__)


def run_weekly_backups(persona_dir: Path, should_stop: Callable[[], bool] | None = None) -> None:
    """Both halves; one that fails is reported or logged and does not stop the other. ``should_stop`` ends either half between
    two files: its zip keeps what was added, and the next run adds the rest, seen from the members' names.

    A zip found damaged is made new (``backup_zip.rebuild_zip``, #838 7.8). Accepted edge (P4): only a run that adds something
    tests the old members, so a damaged one is found at the next run that adds.

    Accepted edge (P4): a computer switched off, or an app killed, in the middle of a run loses that run's work, because
    nothing is published before the end or a stop. If every run ended that way, there would never be a backup of the uploads.
    The uploads themselves are not touched."""
    backups = persona_dir / dev_constants.BACKUPS_DIRNAME
    for step, zip_name in (
        (_sweep_conversations, dev_constants.CONVERSATIONS_BACKUP_ZIP),
        (_back_up_uploads, dev_constants.UPLOADS_BACKUP_ZIP),
    ):
        try:
            # Asked before the step: its own readers note a fault too.
            unread_before = _unread_at_a_weekly_run(persona_dir, backups / zip_name)
            take_over_staged(backups / zip_name)
            step(persona_dir, backups / zip_name, unread_before=unread_before, should_stop=should_stop)
        except OSError as exc:
            logger.warning("weekly backup: %s left as it was: %s", zip_name, exc, exc_info=without_messages())
            report_io_fault(persona_dir, backups / zip_name, exc)
        except Exception:  # noqa: BLE001 - one half never stops the other
            logger.error("weekly backup: %s failed", zip_name, exc_info=without_messages())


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


def _listed_as(persona_dir: Path, zip_path: Path) -> str:
    return zip_path.relative_to(persona_dir).as_posix()


def _unread_at_a_weekly_run(persona_dir: Path, zip_path: Path) -> bool:
    """Whether an earlier weekly run could not read the zip and the fault has not passed since: the question notice's "found
    once" entry of the file, marked by that run (the daily step and a put-back note it too; they are not a weekly run)."""
    try:
        entry = question_notice.read(persona_dir)["files"].get(_listed_as(persona_dir, zip_path), {})
    except (OSError, ValueError) as exc:  # an unreadable notice counts as no first time
        logger.warning("weekly backup: the question notice of %s cannot be read (%s)", persona_dir, exc)
        return False
    return entry.get("weekly") is True


def _mark_unread(persona_dir: Path, zip_path: Path) -> None:
    name = _listed_as(persona_dir, zip_path)
    question_notice.note(zip_path, persona_dir)

    def change(data: dict) -> None:
        if name in data["files"]:
            data["files"][name]["weekly"] = True

    question_notice.update(persona_dir, change)


def _conversation_name(data: bytes, listed: str | None, header: str | None) -> str | None:
    """The first of the list's and the header's name that this zip is given to a conversation member found again, a name of its
    own of this text (``own_name``) included; None when neither is."""
    own = own_name("", data)
    for name in (listed, header):
        folder, _, file = (name or "").partition("/")
        while file.endswith(own):
            file = file.removesuffix(own)
        if folder in (ACTIVE_FOLDER, ARCHIVE_FOLDER) and conversation_file_session(file) is not None:
            return name
    return None


def _upload_sha(name: str) -> str | None:
    """The hash that a member's name carries, when it is a name the app gives an upload."""
    folder, _, file = name.partition("/")
    if folder == "images":
        return image_blob_sha(file)
    return file if folder == "files" and name_sha(Path(file)) == file else None


def _upload_name(data: bytes, listed: str | None, header: str | None) -> str:
    """The name of an upload found again: its content's. The list's or the header's gives its folder and ending when it carries
    that hash; else an image that is known by its first bytes goes to ``images/``, anything else to ``files/``."""
    sha = compute_sha(data)
    for name in (listed, header):
        if name is not None and _upload_sha(name) == sha:
            return name
    media_type = sniff_media_type(data)
    return f"files/{sha}" if media_type is None else f"images/{sha}.{media_type_to_ext(media_type)}"


def _add_or_rebuild(
    persona_dir: Path,
    zip_path: Path,
    add: Callable[[], dict[str, bool]],
    every: Callable[[], list[str]],
    folder: Path,
    read: Callable[[Path, Path], bytes | None],
    name_of: Callable[[bytes, str | None, str | None], str | None],
    *,
    unread_before: bool,
    should_stop: Callable[[], bool] | None,
) -> dict[str, bool]:
    """``add()``; when it fails on a damaged zip, or on one that could not be read at the last weekly run either, the zip is
    made new from what it still gives and from every file of ``every()`` (under ``folder``, read by ``read``)."""
    try:
        return add()
    except OSError as exc:
        # Only the rename that puts the finished zip in place names two files. No damage was found up to then: a failed rename is
        # no reason to make the zip new, and the next run tries what failed.
        if exc.filename2 is not None:
            raise
        found = stat_path(zip_path)
        if found is None or not found.is_file:
            raise
        fault = read_fault(zip_path)
        if fault is not None:
            if held_or_full(zip_path, fault):
                raise fault from None
            if not unread_before:  # tried again at the next weekly run
                _mark_unread(persona_dir, zip_path)
                raise fault from None
        names = every()

        def new_bytes(old: set[str]) -> int:
            sizes = (stat_path(folder / name) for name in names if name not in old)
            return sum(one.size for one in sizes if one is not None)

        rebuilt = rebuild_zip(
            zip_path,
            ((name, partial(read, persona_dir, folder / name)) for name in names),
            new_bytes=new_bytes,
            before_swap=partial(_set_aside, persona_dir, zip_path),
            name_of=name_of,
            any_fault_is_damage=fault is not None,
            should_stop=should_stop,
        )
        if rebuilt is None:  # the zip is sound: the failure was another one
            raise
        if rebuilt.published:  # a stopped run leaves the mark with the zip it left
            question_notice.forget(zip_path, persona_dir)
        return rebuilt.held


def _set_aside(persona_dir: Path, zip_path: Path, rebuilt: Rebuilt) -> Path:
    """Keep the damaged zip in ``damaged_files/`` for its 14 days and write the row that names what the new one lacks; the kept
    path. Called just before the new zip takes the place, so the names are logged whatever stops the run after it.

    Accepted edge (P4): where there is neither a hard link nor a readable copy the zip is moved, and a kill between that move
    and the row leaves the names unsaid (the next run puts the new zip in its place; the old one is kept)."""
    stamp = _filename_safe_timestamp(datetime.now(UTC))
    try:
        try:
            kept = link_aside(zip_path, persona_dir, stamp)
        except OSError as exc:
            if held_or_full(zip_path, exc):
                raise
            kept = move_aside(zip_path, persona_dir, stamp)  # no hard link, and a zip that cannot be read cannot be copied
    except OSError as exc:  # the row is under the zip's name; the fault may be of the folder it was to go into
        raise OSError(f"the damaged zip could not be kept in {dev_constants.DAMAGED_FILES_DIRNAME}/: {exc}") from exc
    lost = [name for name, size in rebuilt.lost.items() if name not in rebuilt.held and not _intact(persona_dir, name, size)]
    detail = "the zip was damaged and is being made new"
    if rebuilt.list_damaged:
        detail += "; its list of members was damaged"
    if rebuilt.came_back:
        detail += f"; members read again by their list entry or header: {rebuilt.came_back}"
    detail += f"; lost from the backup: {', '.join(lost)}" if lost else "; no member that could be named is lost"
    # An upload is named by its content, so only a conversation's name can be in doubt.
    by_header = [name for name in rebuilt.header_only if _upload_sha(name) is None]
    if by_header:
        detail += f"; under a name that only the header gives: {', '.join(by_header)}"
    for name, kept_under in rebuilt.claimed_twice:
        detail += f"; more than one file claimed the name {name}; each is kept under a name of its own: {', '.join(kept_under)}"
    for listed, header, stored in rebuilt.renamed:
        detail += f"; the list names it {listed} and the header names it {header}; it is kept under neither, as {stored}"
    if rebuilt.folders:
        detail += f"; entries that look like folders were not taken over: {', '.join(rebuilt.folders)}"
    if rebuilt.list_partial:
        detail += "; the list could not be read whole, so others can be missing that cannot be named"
    logger.warning("weekly backup: %s: %s", zip_path, detail)
    report_anomaly(
        persona_dir,
        BrainAnomaly(
            timestamp=datetime.now(UTC),
            file=zip_path.name,
            kind="io_fault",
            action="kept_aside",
            quarantine_path=kept.relative_to(persona_dir).as_posix(),
            likely_cause="disk",
            detail=detail,
        ),
    )
    return kept


def _intact(persona_dir: Path, name: str, size: int) -> bool:
    """Whether what the member ``name`` of ``size`` bytes held is still on the disk: an upload under its own hash, or a
    conversation file (live or its loose copy) at least as long whose every line reads."""
    if name.startswith(("images/", "files/")):
        try:
            return check_blob(persona_dir / name).state is BlobState.OK
        except ValueError:  # a member of a damaged zip under a name that is no upload's
            return False
    for path in (persona_dir / name, persona_dir / dev_constants.BACKUPS_DIRNAME / name):
        try:
            raw = read_bytes_stat(path)[0]
        except OSError:
            continue
        if len(raw) >= size and all(record is not None for _line, record in split_jsonl(raw, path)):
            return True
    return False


def _sweep_conversations(persona_dir: Path, zip_path: Path, *, unread_before: bool, should_stop: Callable[[], bool] | None) -> None:
    ended = set(_ended_copies(persona_dir))
    if not ended:
        return
    result = run_conversation_copies(persona_dir, only=ended, should_stop=should_stop)
    unsettled = result.held.keys() | result.stale  # a copy that was not written is older than its file
    # Listed again: the refresh may have made a copy, and a put-back may have brought a buffer back.
    names = [name for sid, names in _ended_copies(persona_dir).items() if sid in ended - unsettled for name in names]
    copies = persona_dir / dev_constants.BACKUPS_DIRNAME
    sources = ((name, partial(_bytes_of, persona_dir, copies / name)) for name in names)
    held = _add_or_rebuild(
        persona_dir,
        zip_path,
        partial(add_to_zip, zip_path, sources, should_stop=should_stop),
        lambda: names,
        copies,
        _bytes_of,
        _conversation_name,
        unread_before=unread_before,
        should_stop=should_stop,
    )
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
    names = (f"{folder}/{file}" for folder in ("images", "files") for file in list_dir(persona_dir / folder))
    return sorted(name for name in names if _upload_sha(name) is not None)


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


def _back_up_uploads(persona_dir: Path, zip_path: Path, *, unread_before: bool, should_stop: Callable[[], bool] | None) -> None:
    def add() -> dict[str, bool]:
        held = member_names(zip_path)  # names are content hashes: a member is never compared again
        new = [name for name in _uploads(persona_dir) if name not in held]
        sources = ((name, partial(_upload_bytes, persona_dir, persona_dir / name)) for name in new)
        return add_to_zip(zip_path, sources, should_stop=should_stop)

    _add_or_rebuild(
        persona_dir,
        zip_path,
        add,
        partial(_uploads, persona_dir),
        persona_dir,
        _upload_bytes,
        _upload_name,
        unread_before=unread_before,
        should_stop=should_stop,
    )
    # An upload that the zip holds and the disk lacks is put back, at every run: the put-back that is tried when a damaged file
    # is moved aside can come before there is a good zip.
    stop = should_stop or (lambda: False)
    if stop():
        return
    for name in sorted(member_names(zip_path)):
        if stop():
            return
        if _upload_sha(name) is not None:
            put_back_missing_upload(persona_dir, persona_dir / name)
