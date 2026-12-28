"""The shared atomic writers: one home for every state-file write (#465 C2).

A write is a unique per-save temp in the target's directory, flushed and fsynced, then published with one atomic
``os.replace`` that retries a transient Windows ``PermissionError``; the directory is fsynced after, and the save's own
temp is removed if the save fails. This module holds the text writer with its optional ``.bak`` chain
(:func:`save_with_backup_text`, which ``brain.health.json_io`` writes through), the bytes variant
(:func:`save_bytes_atomic`), the one directory fsync (:func:`fsync_dir`) and the content-addressed blob writer shared by
images and file_store (:func:`save_blob_once`), and the checked backup copy of a file the app does not write whole
(:func:`copy_checked`). The healing readers are in ``brain.health.json_io``.

A save with a backup chain checks the current file before it rotates it (#838 7.1): a damaged one is set aside under the
persona folder's ``damaged_files/`` and does not become ``.bak1``. The text writer judges by the file's kind; a bytes caller
passes its own judge. The parse-only tests of a damaged file (:func:`parse_json_bytes`, :func:`decode_text`) live here, and
``json_io``'s readers use the same two.

Exclusive-create cases (the machine id, model blobs) and plain moves of finished files do not belong here; they carry an
``# atomic-write: ok -- <why>`` marker that ``tests/unit/test_no_hand_rolled_atomic_write.py`` requires.

At module level this module imports only the standard library, ``brain.dev_constants``, and the ``brain.utils`` modules
``file_ops``, ``damaged_files`` and ``time``, never ``brain.health``: it sits below it, so every module may call it without
an import cycle. The save check imports from ``brain.health`` inside the function that needs it.
"""

from __future__ import annotations

import contextlib
import glob
import io
import json
import logging
import os
import re
import secrets
import shutil
import stat
import threading
from collections.abc import Callable, Iterator
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import Any, Literal

from brain import dev_constants
from brain.utils.damaged_files import KeepAside, keep_aside_decision, move_aside
from brain.utils.file_ops import open_read, read_bytes_stat, replace_file, retry_transient
from brain.utils.log_throttle import without_messages
from brain.utils.time import _filename_safe_timestamp

logger = logging.getLogger(__name__)

# JSONDecodeError is a ValueError, and so is the error for an integer of more than 4300 digits (the interpreter's limit).
JSON_PARSE_ERRORS = (ValueError, RecursionError)
_BOM = b"\xef\xbb\xbf"

#: What a saved file holds, for the check before the rotation.
FileContent = Literal["json", "jsonl", "text"]


class BadContentError(Exception):
    """The bytes of a file are not usable. ``kind`` is empty, malformed, encoding, shape or schema; ``cause`` says why."""

    def __init__(self, kind: str, cause: BaseException) -> None:
        super().__init__(kind)
        self.kind = kind
        self.cause = cause


def parse_json_bytes(raw: bytes, **hooks: Callable[..., Any]) -> Any:
    """The value of a JSON file's bytes (UTF-8, a BOM allowed); :class:`BadContentError` (encoding, empty, malformed).
    ``hooks`` are ``json.loads``'s (``object_pairs_hook``, ``parse_float``, ``parse_constant``)."""
    if raw.startswith(_BOM):
        raw = raw[len(_BOM) :]
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise BadContentError("encoding", exc) from exc
    try:
        return json.loads(text, **hooks)
    except JSON_PARSE_ERRORS as exc:
        raise BadContentError("empty" if not text.strip() else "malformed", exc) from exc


def decode_text(raw: bytes, encoding: str = "utf-8") -> str:
    """The text of a text file's bytes: decodable and with no NUL; else :class:`BadContentError` (encoding, malformed)."""
    try:
        text = raw.decode(encoding)
    except UnicodeDecodeError as exc:
        raise BadContentError("encoding", exc) from exc
    if "\x00" in text:
        raise BadContentError("malformed", ValueError("NUL byte in a text file"))
    return text


def _damage_of(snapshot: Path, content: FileContent, encoding: str) -> BadContentError | None:
    """Why ``snapshot`` is a damaged file of this kind, or None. Parse-only: a reader's stricter rules (shape, schema) are not
    asked. An empty JSON file is damaged; an empty text or JSON-lines file is not (only its reader knows its default)."""
    raw = read_bytes_stat(snapshot)[0]
    try:
        if content == "json":
            parse_json_bytes(raw)
        elif content == "text":
            decode_text(raw, encoding)
        else:
            # here, not at the top: this module never imports brain.health at import time
            from brain.health.jsonl_reader import first_damaged_line

            line = first_damaged_line(raw)
            if line is not None:
                return BadContentError("encoding" if line.kind == "utf8" else "malformed", line.exc)
    except BadContentError as bad:
        return bad
    return None


def _set_damaged_aside(
    path: Path,
    snapshot: Path,
    *,
    judge: Callable[[Path], BadContentError | None],
    persona_dir: Path | None,
    keep_no_copy: Callable[[], bool] | None,
) -> tuple[bool, Callable[[], None] | None]:
    """Judge the current file of ``path`` by ``snapshot``, the copy of it that would become ``.bak1`` (#838 7.1).
    ``judge(snapshot)`` says why the copy is damaged, or None.

    Returns (set aside, report). A damaged one is moved under ``persona_dir``'s ``damaged_files/`` when that folder holds
    ``path``, so the kept bytes are the judged bytes and the caller must not rotate. Otherwise (no folder, a folder that does
    not hold the file, ``keep_no_copy()`` true, or a healthy file) the caller rotates. ``report`` is what to call after the
    publish for a damaged file. Never raises: a check or a set-aside that fails is logged and the save goes on, rotating.

    [#838 s4a E1] A publish that fails after the set-aside leaves the damaged file in place with a kept copy and no report; the
    next save judges it again, keeps another copy and reports. (A yearly archive is instead read as damaged by the next merge,
    which repairs it.)
    """
    try:
        bad = judge(snapshot)
        if bad is None:
            return False, None
        from brain.health.json_io import report_damaged_at_save

        kept = None
        if keep_no_copy is None or not keep_no_copy():
            if keep_aside_decision(path, persona_dir) is KeepAside.PERSONA:
                stamp = _filename_safe_timestamp(datetime.now(UTC))
                kept = move_aside(path, persona_dir, stamp, source=snapshot)
    except Exception:  # a save never fails because of the check
        logger.warning("%s: the current file could not be checked or set aside; saving as usual", path, exc_info=without_messages())
        return False, None
    return kept is not None, partial(report_damaged_at_save, path, bad, persona_dir, kept)


def _copy_for_backup(src: Path, dst: Path, should_stop: Callable[[], bool] | None = None) -> bool:
    """Copy ``src`` to ``dst`` (a temp name) for the backup chain; True if a copy was made.

    With ``should_stop`` the copy is made in pieces and it is asked between two of them; a stop removes ``dst`` (False).

    The live file is copied, never renamed, so the live path is never absent
    (#387). The copy keeps the source's mode (it may hold a token) from the
    moment it is created, and its mtime, as the old rename did; the data is
    fsynced so a backup is as durable as the file it replaces. Each retry
    attempt starts from a fresh temp, so a half-made copy cannot make the next
    attempt fail with something other than PermissionError. A source that has
    vanished means there is nothing to back up. Any other failure removes the
    partial temp and re-raises; the caller has not rotated anything yet.
    """

    def attempt() -> bool:
        dst.unlink(missing_ok=True)
        try:
            src_file = open_read(src)
        except FileNotFoundError:
            return False
        stopped = False
        with src_file:
            mode = stat.S_IMODE(os.fstat(src_file.fileno()).st_mode)
            flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_BINARY", 0)
            with os.fdopen(os.open(dst, flags, mode), "wb") as out:
                if should_stop is None:
                    shutil.copyfileobj(src_file, out)
                else:
                    piece = src_file.read(io.DEFAULT_BUFFER_SIZE)
                    while piece and not stopped:
                        out.write(piece)
                        piece = src_file.read(io.DEFAULT_BUFFER_SIZE)
                        stopped = bool(piece) and should_stop()
                if not stopped:
                    out.flush()
                    os.fsync(out.fileno())
        if stopped:
            dst.unlink(missing_ok=True)  # after both handles are closed (Windows)
            return False
        shutil.copystat(src, dst)
        return True

    try:
        return retry_transient(attempt)
    except Exception:
        try:
            dst.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def copy_synced(src: Path, dst: Path, *, should_stop: Callable[[], bool] | None = None) -> bool:
    """Copy ``src`` to ``dst`` (the caller's own temp name), fsynced, for a caller that goes on to change the copy and publish it:
    the backup chain's copy (:func:`_copy_for_backup`), which says what it keeps and returns, and what ``should_stop`` does."""
    return _copy_for_backup(src, dst, should_stop)


def copy_checked(src: Path, dst: Path, valid: Callable[[Path], bool], *, data: bytes | None = None) -> bool:
    """Put a copy of ``src`` at ``dst`` (the one backup copy of a file another program or a person writes, #838 7.6).

    The copy is made by the chain's own copy step into this save's temp, and replaces ``dst`` only when ``valid(temp)``, so the
    last good copy is never replaced by a poorer one. False, with ``dst`` as it was, when the copy is not valid or the source
    vanished; a copy or replace that fails raises.

    ``data``, when given, is what the copy holds in place of ``src``'s bytes (a copy that leaves a wrong value out).
    """
    with _temp_scope(dst) as (new_path, _bak1_new):
        try:
            if data is not None:
                _write_temp_file(new_path, data, mode=None, fsync=True)
            elif not _copy_for_backup(src, new_path):
                return False
            if not valid(new_path):
                return False
            replace_file(new_path, dst)
            fsync_dir(dst.parent)
            return True
        finally:
            with contextlib.suppress(OSError):
                new_path.unlink(missing_ok=True)


def fsync_file(path: Path) -> None:
    """fsync a finished file written by a writer that does not fsync itself (a zip), before it is published by rename."""
    with open(path, "rb+") as fh:
        os.fsync(fh.fileno())


@contextlib.contextmanager
def flushing_handle(path: Path) -> Iterator[Callable[[], None]]:
    """A function that flushes the data of a file another writer is filling, through one handle held open meanwhile. The
    handle must close after that writer's: on POSIX, closing any handle of a file drops the process's locks on it."""
    with open(path, "rb+") as fh:  # writable: Windows flushes no read-only handle
        yield partial(getattr(os, "fdatasync", os.fsync), fh.fileno())  # Windows and macOS have no fdatasync


# Per-writer temp files (#389). Two savers of one path used to share one
# ``<name>.new`` and one ``<name>.bak1.new``, so one could unlink or replace the
# other's in-flight temp and the loser raised FileNotFoundError. Every save now
# names its own temps ``<name>.t<pid>-<random>.new`` (and
# ``...bak1.new`` for the backup copy). Leftovers of a killed save are found by
# that pattern and removed without touching a temp another writer is still
# using: a temp registered in this process as in flight (keyed by its unique
# file name, so the spelling of the path does not matter) is never removed;
# one from this process that is not registered, or from a dead process, is
# stale; one owned by another live process is left.
_INFLIGHT: set[str] = set()
_INFLIGHT_LOCK = threading.Lock()


def _owner_alive(pid: int, digest: str | None = None) -> bool:
    # Lazy import: the bridge sits above this module (its state_file imports health, which imports this module), so
    # a module-level import would be a cycle. The bridge's pid check has the Windows-safe branch; a raw
    # os.kill(pid, 0) must not be used (on Windows signal 0 is a real Ctrl+C). A temp named with its writer's identity
    # digest (#472) is judged by that identity, so a reused pid does not keep a dead writer's temp; an older name,
    # by its pid only.
    try:
        if digest:
            from brain import process_identity as pi

            tok = pi.token_of(pid)
            if tok == pi.UNKNOWN:
                return True
            return tok != pi.GONE and pi.token_digest(tok) == digest
        from brain.bridge.state_file import pid_is_alive

        return pid_is_alive(pid)
    except Exception:  # housekeeping must never fail a save: unknown means alive, leave it
        return True


def _remove_stale_temps(path: Path) -> None:
    """Remove leftover save temps of ``path``; never another writer's live temp."""
    for legacy in (path.name + ".new", path.name + ".bak1.new"):  # pre-#389 fixed names
        with contextlib.suppress(OSError):
            path.with_name(legacy).unlink(missing_ok=True)
    pattern = re.compile(rf"^{re.escape(path.name)}\.t(\d+)-(?:k([0-9a-f]{{12}})-)?[0-9a-f]+\.(?:bak1\.)?new$")
    try:
        found = list(path.parent.glob(f"{glob.escape(path.name)}.t*-*.new"))
    except OSError:
        return
    for temp in found:
        m = pattern.match(temp.name)
        if m is None:
            continue
        pid = int(m.group(1))
        from brain import process_identity

        if not process_identity.is_pid_number(pid):
            # #755: no save writes a pid no process can have, so this is not a leftover of ours: leave it. (Before,
            # the liveness check raised on it and the except in _owner_alive kept it; it now reads such a pid as dead.)
            continue
        with _INFLIGHT_LOCK:
            if temp.name in _INFLIGHT:
                continue
        if pid == os.getpid() or not _owner_alive(pid, m.group(2)):
            with contextlib.suppress(OSError):
                temp.unlink(missing_ok=True)


@contextlib.contextmanager
def _temp_scope(path: Path) -> Iterator[tuple[Path, Path]]:
    """This save's own temp paths, registered as in flight; stale ones swept first.

    On an Exception, a KeyboardInterrupt or a SystemExit (everything a LIVE process can observe) the save's own temps
    are removed. A kill runs no code, so a BaseException that models one (``SimulatedCrash`` in the kill-simulation
    tests) is deliberately NOT caught: its leftovers stay and the next save sweeps them (#389). The registration is
    always dropped."""
    from brain import process_identity

    own = process_identity.own_token()
    # #472: the writer's identity digest in the name ("-k<digest>-"), so a reused pid cannot keep a dead writer's temp;
    # older versions' sweep regex does not match this shape and leaves it alone.
    ident = f"k{process_identity.token_digest(own)}-" if own else ""
    tag = f"t{os.getpid()}-{ident}{secrets.token_hex(6)}"
    new_path = path.with_name(f"{path.name}.{tag}.new")
    bak1_new = path.with_name(f"{path.name}.{tag}.bak1.new")
    with _INFLIGHT_LOCK:
        _INFLIGHT.update((new_path.name, bak1_new.name))
    try:
        _remove_stale_temps(path)
        yield new_path, bak1_new
    except (Exception, KeyboardInterrupt, SystemExit):
        for temp in (new_path, bak1_new):
            with contextlib.suppress(OSError):
                temp.unlink(missing_ok=True)
        raise
    finally:
        with _INFLIGHT_LOCK:
            _INFLIGHT.difference_update((new_path.name, bak1_new.name))


def _save_payload(
    path: Path,
    write_temp: Callable[[Path], None],
    *,
    fsync: bool,
    keep_backups: bool = False,
    backup_count: int | None = None,
    backup_mode: int | None = None,
    check: Callable[[Path, Path], tuple[bool, Callable[[], None] | None]] | None = None,
) -> None:
    """The one save engine under the text and bytes writers.

    ``write_temp(new_path)`` creates the save's own temp with the payload, flushed and (when ``fsync``) fsynced; it
    is the only part that differs between text and bytes (and it applies the file's own ``mode``). Everything else is
    shared: the per-save temp scope, the retried replace that publishes the temp and the directory fsync. The backup
    chain is optional and the same for text and bytes: with ``keep_backups`` the live file is copied and ``.bak1`` ..
    ``.bak{backup_count}`` are rotated before the publish, and ``backup_mode`` (when given) is set on every rotated
    backup (a token file's backups must never be wider than the file). ``backup_count=None`` is the chain length,
    ``dev_constants.BACKUP_COPIES``, read when the save runs (a default frozen at definition time would be a second
    spelling of it, #838 spec 3.11); an explicit count, 0 included, is used as given.

    ``check(path, snapshot)`` judges the copy of the current file before anything rotates (:func:`_set_damaged_aside`); when
    it has set that copy aside, nothing rotates, and its report runs after the publish.
    """
    count = dev_constants.BACKUP_COPIES if backup_count is None else backup_count
    bak1 = path.with_name(f"{path.name}.bak1")
    with _temp_scope(path) as (new_path, bak1_new):
        write_temp(new_path)

        # The slow, failure-prone copy happens before anything is rotated: if it
        # fails (disk full) the live file and the whole chain are untouched.
        backed_up = _copy_for_backup(path, bak1_new) if keep_backups else False
        set_aside, report = check(path, bak1_new) if check is not None and backed_up else (False, None)

        # Rotate: drop oldest first, then walk down toward live. A step whose
        # source another saver just moved is skipped, not an error.
        # [#838 E5] The rotation runs before the publish below, so a publish that still fails after its retries leaves the
        # chain shifted with `.bak1` a copy of the live file that stayed in place; repeated failures fill the chain with
        # copies of it. Accepted: it is how the text chain has always behaved, and the new chains inherit it.
        if keep_backups and not set_aside:
            path.with_name(f"{path.name}.bak{count}").unlink(missing_ok=True)
            for i in range(count - 1, 0, -1):
                src = path.with_name(f"{path.name}.bak{i}")
                dst = path.with_name(f"{path.name}.bak{i + 1}")
                if src.exists():
                    try:
                        replace_file(src, dst)
                    except FileNotFoundError:
                        pass
        if backed_up and not set_aside:
            replace_file(bak1_new, bak1)

        replace_file(new_path, path)
        if report is not None:
            try:
                report()
            except Exception:  # the save is done; a report must never fail it
                logger.warning("%s: the damaged file found before this save could not be reported", path, exc_info=without_messages())

        if backup_mode is not None and keep_backups:
            for i in range(1, max(count, 1) + 1):
                try:
                    os.chmod(path.with_name(f"{path.name}.bak{i}"), backup_mode)
                except OSError:
                    pass

        # M-9: fsync the parent directory so the rename is durable, not just
        # atomic. POSIX guarantees os.replace's atomicity but not that the
        # directory entry has flushed to disk. On power loss between the
        # replace and the dir-block flush, the file may revert to the prior
        # name; the .bak rotation already preserves data, but durability
        # of the rename itself matters for the chain to behave correctly.
        if fsync:
            fsync_dir(path.parent)


def fsync_dir(directory: Path) -> None:
    """fsync a directory so a newly created or renamed entry is durable (M-9, C11).

    POSIX only: Windows has no ``O_DIRECTORY`` and raises, so it is skipped there. Best effort: a directory that
    cannot be opened or synced is ignored, because durability of the rename is a bonus on top of its atomicity and
    must never fail a save. The one directory fsync in the app; ``ingest.buffer`` and the writers below call it.
    """
    if os.name != "posix":
        return
    try:
        dir_fd = os.open(str(directory), os.O_DIRECTORY)
    except OSError:
        return
    try:
        os.fsync(dir_fd)
    except OSError:
        pass
    finally:
        os.close(dir_fd)


def _write_temp_file(
    new_path: Path,
    payload: str | bytes,
    *,
    mode: int | None,
    fsync: bool,
    encoding: str | None = None,
    newline: str | None = None,
) -> None:
    """Create the save's own temp with ``payload``, flushed and (when ``fsync``) fsynced, so the data is on disk before
    the replace that publishes it. The one temp-open under the text and the bytes writer.

    A ``str`` payload is written in text mode with ``encoding`` and ``newline`` (the same open as ``Path.write_text``,
    so the bytes written per platform are unchanged); ``bytes`` are written as they are. With ``mode`` the temp is
    created exclusively with that mode at ``os.open`` time (a secret is never wider than ``mode`` even for an instant,
    subject to the umask).
    """
    open_mode = "w" if isinstance(payload, str) else "wb"
    text_options = {"encoding": encoding, "newline": newline} if isinstance(payload, str) else {}
    if mode is None:
        new_file = new_path.open(open_mode, **text_options)
    else:
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0)
        new_file = os.fdopen(os.open(new_path, flags, mode), open_mode, **text_options)
    with new_file as f:
        f.write(payload)
        f.flush()
        if fsync:
            os.fsync(f.fileno())


def save_with_backup_text(
    path: Path,
    text: str,
    backup_count: int | None = None,
    *,
    keep_backups: bool = True,
    mode: int | None = None,
    fsync: bool = True,
    newline: str | None = None,
    encoding: str = "utf-8",
    persona_dir: Path | str | None = None,
    content: FileContent | None = None,
    keep_no_copy: Callable[[], bool] | None = None,
) -> None:
    """Atomic raw-text save with .bak rotation.

    The live path always holds a complete file (#387): the new text is written
    and fsynced to a per-save temp (<path>.t<id>.new), the live file is COPIED
    (not renamed) to a second per-save temp (<path>.t<id>.bak1.new), the chain
    is rotated <path>.bak1 → ... → <path>.bak{N} (oldest dropped), the backup
    temp becomes <path>.bak1, and only then does one atomic replace put the new
    temp at <path>. A kill at any point leaves the old or the new file complete
    at <path>. Temps are named per save so concurrent savers of one path never
    share one (#389); leftovers of a killed save are removed by pattern at the
    start of the next save, never another writer's in-flight temp.

    The text variant — for callers whose payload is already a string and
    should not be JSON-encoded (markdown bodies, voice.md, work files).
    For JSON dicts, use ``brain.health.json_io.write_json``, which comes here after encoding.

    Keyword-only additions for brain.health.json_io (every default reproduces
    the behaviour above byte for byte): ``keep_backups=False`` makes no backup
    copy and leaves any existing chain alone (``backup_count=0`` keeps its old
    meaning of one backup); ``mode`` creates the new file with that mode and
    sets it on every rotated backup (a token file must never be wider, even for
    an instant); ``fsync=False`` skips the new file's fsync and the directory
    fsync (the backup copy is still fsynced); ``newline`` is passed to the
    temp file's open (``"\n"`` gives the same bytes on every platform);
    ``encoding`` is the text encoding (default utf-8; the Windows task XML is UTF-16).
    ``backup_count=None`` is the chain length, ``dev_constants.BACKUP_COPIES``, read when the save runs.

    With a chain, the current file is checked before it is rotated (#838 7.1): ``content`` says what it holds (None: by the
    suffix, ``.json``, ``.jsonl``, else text). A damaged one is set aside under ``persona_dir``'s ``damaged_files/`` and the
    chain is left as it is; when ``persona_dir`` is None or does not hold ``path`` it rotates into ``.bak1`` and the damage is
    logged. ``keep_no_copy`` is asked only for a damaged file: True means keep nothing aside and rotate (the emotion state
    with no usable copy, S78).
    """
    write_temp = partial(_write_temp_file, payload=text, mode=mode, fsync=fsync, encoding=encoding, newline=newline)
    if content is None:
        content = {".json": "json", ".jsonl": "jsonl"}.get(path.suffix, "text")
    check = partial(
        _set_damaged_aside,
        judge=partial(_damage_of, content=content, encoding=encoding),
        persona_dir=None if persona_dir is None else Path(persona_dir),
        keep_no_copy=keep_no_copy,
    )
    _save_payload(
        path,
        write_temp,
        fsync=fsync,
        keep_backups=keep_backups,
        backup_count=backup_count,
        backup_mode=mode,
        check=check,
    )


def save_bytes_atomic(
    path: Path,
    data: bytes,
    *,
    mode: int | None = None,
    fsync: bool = True,
    keep_backups: bool = False,
    backup_count: int | None = None,
    backup_mode: int | None = None,
    persona_dir: Path | str | None = None,
    damage_of: Callable[[Path], BadContentError | None] | None = None,
) -> None:
    """Atomic raw-bytes save: the bytes variant of :func:`save_with_backup_text`.

    A unique per-save temp in ``path``'s directory is written (created with ``mode`` when given, so a secret is never
    wider than ``mode`` even for an instant, subject to the umask), flushed and, when ``fsync``, fsynced; one retried
    atomic replace publishes it and the directory is fsynced. A failure leaves ``path`` as it was (absent stays absent)
    and removes the save's own temp. For binary payloads: the identity key, uploaded blobs, a copied legacy file, a gzip
    archive.

    The backup chain is the text writer's, through the same engine (#838 spec 7.3): ``keep_backups=True`` rotates
    ``<path>.bak1`` .. ``.bak{backup_count}`` (``None`` is ``dev_constants.BACKUP_COPIES``) and ``backup_mode`` is set on
    each backup; with the defaults no backup is made and an existing chain is left alone. [#838 E1] A chain save takes no
    ``<name>.heal.lock``: that lock belongs to ``brain.health.json_io``, which sits above this module; a caller that needs
    it holds it around the call.

    With a chain and ``damage_of``, the current file is checked before it is rotated (#838 7.1): ``damage_of(copy)`` says why
    the copy of it is damaged, or None (only the caller knows the kind of its bytes). A damaged one is set aside under
    ``persona_dir``'s ``damaged_files/`` and the chain is left as it is; when ``persona_dir`` is None or does not hold ``path``
    it rotates into ``.bak1`` and the damage is logged. Without ``damage_of`` there is no check.
    """
    write_temp = partial(_write_temp_file, payload=data, mode=mode, fsync=fsync)
    check = None
    if damage_of is not None:
        check = partial(
            _set_damaged_aside,
            judge=damage_of,
            persona_dir=None if persona_dir is None else Path(persona_dir),
            keep_no_copy=None,
        )
    _save_payload(
        path,
        write_temp,
        fsync=fsync,
        keep_backups=keep_backups,
        backup_count=backup_count,
        backup_mode=backup_mode,
        check=check,
    )


def save_blob_once(target: Path, data: bytes, *, on_existing: Callable[[Path], bool]) -> None:
    """Write a content-addressed blob once: the one writer shared by ``brain.images`` and ``brain.file_store``.

    The name is the content's hash, so a target that already exists is expected to hold these bytes: ``on_existing(target)``
    says whether it does. True: nothing is written (dedup by name). False: the target is not what its name says (it was damaged and
    has been moved aside, #838 9.2) or is gone, and the bytes are written. The check is a callable, required, because the
    damage handling (the move aside, the report) lives in ``brain.health``, which sits above this module and is never imported
    here; the two callers pass ``brain.health.blob_repair.existing_blob_ok`` through ``save_blob_checked``. Otherwise the bytes are
    saved atomically; if that fails but the target now exists, a concurrent writer of the same content won the race (identical
    concurrent uploads end with one complete file and no error, b557882d) and this is success; any other failure is re-raised
    with no temp left behind.
    """
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and on_existing(target):
        return
    try:
        save_bytes_atomic(target, data)
    except OSError:
        if target.exists():
            return
        raise
