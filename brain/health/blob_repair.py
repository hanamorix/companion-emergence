"""Damaged stored blobs: the check, the move aside and the report (#838 spec 9.2, A-29).

A stored blob is content-addressed: ``images/<sha256>.<ext>`` and ``files/<sha256>`` are named by the sha256 of their bytes
(``brain.images``, ``brain.file_store``). It is damaged when the sha256 of its bytes no longer equals its name. One comparison,
:func:`_judge`, decides it for every reader: :func:`check_blob` (streams a file), :func:`read_blob_bytes` (the bytes a caller needs),
and :class:`CheckedReader` (the stream the ``read_file`` tool already reads).

A damaged blob is MOVED aside, not linked: renamed into ``damaged_files/<stamp>/<path relative to the persona folder>`` with the
shared mover (``damaged_files.move_aside``), so its live path is empty and a later read finds a missing file and does not rehash it;
one ``blob_mismatch`` / ``blob_moved_aside`` row is written (spec 6.1, not throttled). Then the member of ``backups/uploads.zip``
with that path, when there is one and it hashes to the name, is written back (``blob_put_back``, spec 9.2); with no such member
the blob counts as missing until the same content is stored again or a weekly run finds it in the zip
(``put_back_missing_upload``, spec 7.9). The root decision (spec 5.1, build answer B3 Q3)
runs first: only a persona folder that holds the blob keeps anything aside; any other outcome leaves the blob where it is and
unreadable to the caller, reported in the app's log only. A blob that cannot be read, or cannot be moved, is an I/O fault: one
throttled ``io_fault`` row per file, and the live file is left as it was.

No chain is made for a blob (a file written once never forms one).

Accepted edges (#838 9.2, P4):

- [#838 s17 E1] The stat key of the bytes judged damaged is compared with the live file's just before the rename, so a good copy a
  writer stored since the check is not moved; a replace inside the gap between that stat and the rename still moves the new file,
  which then counts as missing until the same content is stored again (9.2's own result for a crash between the move and the rewrite).
  When the re-check finds the blob good, a saver writes the same bytes over it once more, and the ``read_file`` refusal still says
  "set aside": both harmless and rare.
- [#838 s17 E2] Every save of content that is already stored (an upload of the same image twice, ``read_file`` of a file outside the
  store) now reads and hashes the existing blob once: the spec's check of an existing target (9.2).
- [#838 s17 E4] A blob the ``read_file`` tool recognises by identity (a ``files/`` folder that is a symlink out of the persona folder,
  a persona folder spelled in another case on a case-insensitive volume) but the root decision does not is refused and left where it is.
- [#838 s17 E5] A rename that fails leaves the empty ``damaged_files/<stamp>/`` folders the path function made; the reaper deletes
  them with the stamp folder. (Readers of one persona folder take turns, E6, so none loses a rename to another.)
- [CI fix 49887770788 E6] The stat, the re-check and the rename of a damaged blob run under one lock per persona folder
  (``dev_constants.DAMAGED_BLOB_MOVE_LOCK_NAME``, the shared ``file_lock``, across threads and processes): on Windows two renames of one
  path that overlap can BOTH succeed (the second renames the file the first already moved), which wrote two rows for one move. A reader
  that waited finds the live path gone and writes nothing. Accepted: (a) the lock is per persona folder, so two damaged blobs are moved
  one after the other; (b) its ``.lock`` sidecar stays in the persona folder, as every ``file_lock`` sidecar does; (c) the wait has no
  timeout: the held region can include a re-read of a blob of any size and ``replace_file``'s retry of up to 1.4 s, so no bound can be
  derived, and the Windows blocking acquire swallows every ``OSError`` and retries, so a lock held for good would hang the waiting
  thread instead of faulting; (d) a lock that cannot be created or opened (the persona folder is not writable) is an ``io_fault`` row
  and the blob stays where it is, so a damaged blob that cannot be locked is never moved and a re-upload of the same content does not
  replace it; the ``io_fault`` row of an unreadable re-check is written inside the lock (the alarm log's lock is a leaf: nothing that
  holds it takes this one); (e) the Windows cause is reasoned from the code and the OS semantics, and is confirmed only by CI.
"""

from __future__ import annotations

import enum
import hashlib
import io
import logging
import re
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import BinaryIO, NamedTuple

from brain import dev_constants
from brain.health.anomaly import AnomalyAction, BrainAnomaly
from brain.health.backup_zip import read_member
from brain.health.json_io import system_error
from brain.health.report import report_anomaly, report_io_fault
from brain.utils.atomic_write import save_blob_once
from brain.utils.damaged_files import (
    KeepAside,
    keep_aside_decision,
    move_aside,
    relative_to_persona,
)
from brain.utils.file_lock import file_lock
from brain.utils.file_ops import handle_key, open_read, read_bytes_stat, stat_path
from brain.utils.log_throttle import warn_throttled
from brain.utils.time import _filename_safe_timestamp

logger = logging.getLogger(__name__)

_NAME = re.compile(r"([0-9a-f]{64})(?:\.[A-Za-z0-9]+)?")


class BlobState(enum.Enum):
    OK = "ok"  # the bytes hash to the name
    MISSING = "missing"  # no such file
    MISMATCH = "mismatch"  # the bytes do not hash to the name: damaged
    UNREADABLE = "unreadable"  # the bytes could not be read (an I/O fault, not damage)


class BlobCheck(NamedTuple):
    """The verdict on one blob. ``key`` is ``file_ops.stat_key`` of the bytes judged (None unless bytes were read); ``error`` the
    ``OSError`` of an UNREADABLE blob."""

    state: BlobState
    error: OSError | None = None
    key: tuple[int, int, int] | None = None


class BlobDamagedError(Exception):
    """A :class:`CheckedReader` reached the end of a stored blob whose bytes do not hash to its name."""

    def __init__(self, checked: BlobCheck) -> None:
        super().__init__("the stored file is damaged: its contents do not match its name")
        self.checked = checked


def name_sha(path: Path) -> str | None:
    """The 64 hex digits a blob's file name carries (``<64hex>`` or ``<64hex>.<ext>``), else None."""
    match = _NAME.fullmatch(path.name)
    return None if match is None else match.group(1)


def _judge(path: Path, digest: str, key: tuple[int, int, int] | None) -> BlobCheck:
    """THE comparison: the sha256 hex ``digest`` of a blob's bytes against the name. OK or MISMATCH; ``ValueError`` for a name no blob has."""
    expected = name_sha(path)
    if expected is None:
        raise ValueError(f"{path.name} is not a blob name (<64 hex>[.<ext>])")
    return BlobCheck(BlobState.OK if digest == expected else BlobState.MISMATCH, None, key)


def check_blob(path: Path) -> BlobCheck:
    """Stream ``path`` and judge it: OK, MISMATCH, MISSING, or UNREADABLE (any ``OSError``, also one in the middle of the read)."""
    if name_sha(path) is None:
        raise ValueError(f"{path.name} is not a blob name (<64 hex>[.<ext>])")
    try:
        with open_read(path) as fh:
            key = handle_key(fh)
            digest = hashlib.file_digest(fh, "sha256").hexdigest()
    except FileNotFoundError:
        return BlobCheck(BlobState.MISSING)
    except OSError as exc:
        return BlobCheck(BlobState.UNREADABLE, exc)
    return _judge(path, digest, key)


def read_blob_bytes(path: Path) -> tuple[bytes, BlobCheck]:
    """The bytes of ``path`` and their verdict (OK or MISMATCH), for a caller that needs the bytes. ``FileNotFoundError`` for a missing
    file and the ``OSError`` of an unreadable one are raised: the caller reports and refuses."""
    data, key = read_bytes_stat(path)
    return data, _judge(path, hashlib.sha256(data).hexdigest(), key)


class CheckedReader:
    """A binary handle that hashes what is read through it and judges the stored blob at the end of the stream.

    ``read(n)`` returns what the wrapped handle returns; the first empty result for ``n != 0`` (or a read of the rest) decides the hash and
    raises :class:`BlobDamagedError` on a mismatch. A caller that stops before the end because the content is not text (it fails to
    decode) calls :meth:`finish` to read the rest and decide anyway. Built with no ``expected`` sha it is a plain pass-through. Leaving the
    ``with`` closes the handle and never judges. This is the new read ``brain.file_store.open_stored_file`` hands the ``read_file`` tool: the
    tool's own loop reads the file once, so the check costs no extra read (spec 9.2, 16).
    """

    def __init__(self, fh: BinaryIO, path: Path, expected: str | None) -> None:
        self._fh = fh
        self._path = path
        self._hash = None if expected is None else hashlib.sha256()
        self._key = None if expected is None else handle_key(fh)
        self._verdict: BlobCheck | None = None

    def __enter__(self) -> CheckedReader:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self._fh.close()

    def checked(self) -> BlobCheck | None:
        """The verdict once the end of the stream was reached, else None."""
        return self._verdict

    def read(self, n: int = -1) -> bytes:
        chunk = self._fh.read(n)
        if self._hash is not None and self._verdict is None:
            self._hash.update(chunk)
            if n is None or n < 0 or (not chunk and n != 0):
                self._decide()
        elif self._verdict is not None:
            self._raise_if_damaged()
        return chunk

    def finish(self) -> None:
        """Read the rest of the stream and decide, once; later calls repeat the verdict. Raises :class:`BlobDamagedError` on a mismatch."""
        if self._hash is None:
            return
        while self._verdict is None:
            self.read(io.DEFAULT_BUFFER_SIZE)
        self._raise_if_damaged()

    def _decide(self) -> None:
        assert self._hash is not None
        self._verdict = _judge(self._path, self._hash.hexdigest(), self._key)
        self._raise_if_damaged()

    def _raise_if_damaged(self) -> None:
        if self._verdict is not None and self._verdict.state is BlobState.MISMATCH:
            raise BlobDamagedError(self._verdict)


def move_damaged_blob_aside(persona_dir: Path, path: Path, checked: BlobCheck, why: list[str] | None = None) -> bool:
    """Keep the damaged blob ``path`` (judged ``checked``) aside for the persona folder ``persona_dir``, then put it back from the
    uploads zip when that holds it; True when its live path no longer holds the damaged bytes (moved, put back, already gone, or
    replaced by a copy that now checks out).

    Order: the root decision (``keep_aside_decision``) first: any outcome but ``PERSONA`` moves nothing, logs once in the app's log
    and returns False. If the live file's stat key is no longer the one judged (a writer stored the content since), it is checked
    again and moved only if it is still damaged. The move is ``damaged_files.move_aside``; one ``blob_mismatch`` row records it. The
    stat, the re-check and the move run under the persona folder's blob-move lock (E6 in the module docstring), so a reader that
    waited for it finds the live path gone. An ``OSError`` (a path past the Windows limit, 5.6; a lock that cannot be opened) writes a
    throttled ``io_fault`` row, leaves the live file as it was and returns False; another reader having moved it first is True with
    no row. Never raises.

    ``why``, when given, gets the reason of a False, in the words a text can show.
    """
    if keep_aside_decision(path, persona_dir) is not KeepAside.PERSONA:
        if why is not None:
            why.append("it is not inside your own folder")
        warn_throttled(
            logger,
            f"blob:not-kept:{path}",
            "damaged stored file %s is not inside the persona folder %s; left where it is",
            path,
            persona_dir,
            exc_info=False,
        )
        return False
    try:
        with file_lock(persona_dir / dev_constants.DAMAGED_BLOB_MOVE_LOCK_NAME):
            current = stat_path(path)
            if current is None:
                return True
            if checked.key is not None and current.key != checked.key:
                checked = check_blob(path)
                if checked.state in (BlobState.OK, BlobState.MISSING):
                    return True
                if checked.state is BlobState.UNREADABLE:
                    assert checked.error is not None
                    report_io_fault(persona_dir, path, checked.error)
                    if why is not None:
                        why.append(str(system_error(checked.error, path)))
                    return False
            stamp = _filename_safe_timestamp(datetime.now(UTC))
            kept = move_aside(path, persona_dir, stamp)
            put_back = _put_back_from_zip(persona_dir, path)
    except FileNotFoundError:
        return True
    except OSError as exc:
        report_io_fault(persona_dir, path, exc)
        if why is not None:
            why.append(str(system_error(exc, path)))
        return False
    kept_as = kept.relative_to(persona_dir).as_posix()
    _report_mismatch(persona_dir, path, "blob_moved_aside", kept_as, "the stored file is damaged: its contents do not match its name")
    if put_back:
        _report_mismatch(persona_dir, path, "blob_put_back", kept_as, "the damaged stored file was replaced with the copy from the uploads backup")
    return True


def put_back_missing_upload(persona_dir: Path, path: Path) -> None:
    """For the weekly run (#838 7.9, B67): an upload that the uploads zip names and the disk lacks is written back from it, with
    its row. A zip or a write that fails is reported and the upload stays missing until the next run.

    Accepted edge (P4): an upload that a person deleted by hand comes back. The app itself never deletes one."""
    try:
        if stat_path(path) is not None:
            return
    except OSError as exc:
        report_io_fault(persona_dir, path, exc)
        return
    if _put_back_from_zip(persona_dir, path):
        detail = "the stored file was missing and was put back from the uploads backup"
        _report_mismatch(persona_dir, path, "blob_put_back", None, detail)


def _report_mismatch(persona_dir: Path, path: Path, action: AnomalyAction, kept_as: str | None, detail: str) -> None:
    report_anomaly(
        persona_dir,
        BrainAnomaly(
            timestamp=datetime.now(UTC),
            file=path.name,
            kind="blob_mismatch",
            action=action,
            quarantine_path=kept_as,
            likely_cause="unknown",
            detail=detail,
        ),
    )


def _put_back_from_zip(persona_dir: Path, path: Path) -> bool:
    """Write the blob ``path`` (missing, or just moved aside) back from ``backups/uploads.zip``; True when its member hashed to
    the name and is written. A zip or a write that fails is an ``io_fault`` row, and the blob stays missing."""
    zip_path = persona_dir / dev_constants.BACKUPS_DIRNAME / dev_constants.UPLOADS_BACKUP_ZIP
    try:
        data = read_member(
            zip_path,
            relative_to_persona(persona_dir, path).as_posix(),
            check=lambda member: hashlib.sha256(member).hexdigest() == name_sha(path),
        )
        if data is None:
            return False
        save_blob_once(path, data, on_existing=lambda _target: True)  # a writer stored this content since the move: left
    except OSError as exc:
        report_io_fault(persona_dir, zip_path, exc)
        return False
    return True


def existing_blob_ok(persona_dir: Path, target: Path) -> bool:
    """What ``save_blob_once`` asks about a target that exists: True to leave it (it checks out, or it could not be read or moved: the
    fault is reported and nothing is written over it), False to write (it was damaged and is now aside, or it vanished)."""
    checked = check_blob(target)
    if checked.state is BlobState.OK:
        return True
    if checked.state is BlobState.MISSING:
        return False
    if checked.state is BlobState.UNREADABLE:
        assert checked.error is not None
        report_io_fault(persona_dir, target, checked.error)
        return True
    return not move_damaged_blob_aside(persona_dir, target, checked)


def save_blob_checked(persona_dir: Path, target: Path, data: bytes) -> None:
    """``save_blob_once`` with the existing-target check of 9.2: the one wrapper ``brain.images`` and ``brain.file_store`` call."""
    save_blob_once(target, data, on_existing=partial(existing_blob_ok, persona_dir))
