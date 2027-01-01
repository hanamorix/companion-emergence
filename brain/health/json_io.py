"""The one reader and writer for every JSON and JSONL file in brain/ (#438, #436, #434).

Why one module: the app read and wrote its JSON files in dozens of places, each with its
own idea of which errors fall back (invalid UTF-8 escaped eight readers' fallbacks, #436),
what to log, how to replace a file atomically, and what to do with a torn JSONL tail (#434).
Everything file-I/O specific lives here; what a default value *means* ("no data yet" versus
"deny") stays at the call site.

Reading a whole file::

    read_json(path, default=dict)                              # repaired when damaged; the default when it cannot be read
    read_json(path, recover=Recovery.RAISE)                    # fail closed: JsonFileError
    read_json_result(path, default=f, recover=Recovery.HEAL)   # keep the damaged bytes aside + restore + anomaly
    read_json_walk(path, expect=dict, validate=check)          # read-only: path, then .bak1-.bak3; says which copy won
    read_json(path, default=dict, recover=Recovery.RESTORE)    # restore from a good backup, else raise
    read_json_result(path, default=f, recover=..., dry_reads=r)  # a --dry-run command's read: the same read, nothing written
                                                               # (a damaged file: the walk); r (DryRunReads) collects the
                                                               # damaged and unreadable files (#838 S99)

Recovery policies: on bad content every policy but two heals. HEAL restores the freshest valid backup (or a valid
``fallbacks`` sibling) and resets to ``default()`` when nothing is valid; DEFAULT and CONTENT heal the same way and differ from
it only in a file that cannot be read (DEFAULT returns ``default()``, CONTENT raises) and in a missing one. RAISE raises
:class:`JsonFileError` and leaves the file, for a caller that repairs it itself; RESTORE restores and otherwise raises, leaving
the corrupt file exactly where it is (for a file whose default would mean "deny"). A file that merely cannot be *read* (kind
``io``) is never kept aside by any policy. A heal keeps the damaged bytes (and the corrupt backups it walks past) under
``damaged_files/<stamp>/`` of the persona folder it is given (``persona_dir=`` of ``read_json`` and ``read_json_result``; #838 5.1) and
writes a row of that folder's alarm log (``brain.health.report``, spec 6.1); it keeps nothing and writes no row when it is given none.
Every repair, a heal of damage and the restore of a missing file alike, first applies 5.1's root order: a file under neither the persona
folder nor the data home is not repaired (``JsonFileError`` kind ``io``, the file left as it is).

Reading a whole text file (``voice.md`` and the other plain-text files the app saves)::

    read_text_result(path, default=lambda: "...")              # the same heal, for text: NUL, bad UTF-8, empty are damage;
                                                               # newlines read back as "\\n" (CRLF and lone CR), as read_text did
    read_text_result(path, default=f, reset=False)             # no valid copy: leave the file, return the default in memory

The heal is one function for every kind of file: it takes the kind's check (what a valid copy is), the kind's reset text and the
kind's install (``_Kind``); whole-file JSON and plain text are the two kinds so far (#838 spec 3.1, 3.10).

Writing: :func:`write_json` (atomic, optional ``.bak`` chain, optional verify-after-write),
:func:`append_jsonl` (one write, torn-tail safe), :func:`write_jsonl`. A save with a chain checks the current file before it
rotates it and sets a damaged one aside under the folder given as ``persona_dir=``, so a chained save passes it (#838 7.1). Reading JSONL:
:func:`iter_jsonl`, :func:`read_jsonl`, :func:`read_jsonl_tail`, :func:`iter_jsonl_reversed` (rows from the last line back,
for a reader that wants the newest matching row and stops there), :func:`parse_jsonl`. A reader that must not lose a damaged
line because its caller rewrites the file uses :func:`read_keeping_damaged`, which keeps each damaged line aside under
``damaged_files/<stamp>/`` of the persona folder first (:func:`keep_lines_aside`, #838 spec 4.1). A plain read only skips a damaged
line (the warning is throttled, once per file per 6 hours); the JSONL pass (``health/jsonl_nul_repair``, #838 4.4) moves such lines
out of the files at each maintenance run, with the same step.

Output is always UTF-8 and pure ASCII (``ensure_ascii``): a torn write cannot cut a
multi-byte character (#433), a raw U+2028 cannot split a line for a ``splitlines()`` reader,
and a lone surrogate cannot make a persistence write raise. One constant, ``_ENSURE_ASCII``.

Locks: appends use ``file_lock(path)`` (the shared ``<name>.lock`` sidecar). The heal and any
save of a file with a backup chain use their own sidecar ``<name>.heal.lock``: ``<name>.lock``
is held for a bridge's whole life (``bridge.json.lock``) and for a whole heartbeat tick
(``heartbeat_state.json.lock``), so taking it here would block or deadlock.

This module is now the only whole-file heal, JSON and text (the legacy ``attempt_heal`` JSON heal with its fifteen callers and the
text heal ``attempt_heal_text`` are gone); beside it, :func:`read_json_walk` is the one READ-ONLY walk of a file and its backups,
for a reader that must not heal. ``jsonl_reader`` owns the line parser this module imports. ``Recovery.CONTENT`` is for a
caller that lets an I/O fault propagate.
"""

from __future__ import annotations

import base64
import enum
import gzip
import io
import json
import logging
import os
import threading
import time
import zlib
from collections import deque
from collections.abc import Callable, Generator, Iterable, Iterator, Sequence
from contextlib import AbstractContextManager, ExitStack, contextmanager, nullcontext
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from functools import partial
from itertools import islice
from pathlib import Path
from typing import Any, Literal, NamedTuple, NoReturn

from brain import dev_constants
from brain.health import entries as entry_repair
from brain.health import question_notice
from brain.health.anomaly import BrainAnomaly
from brain.health.jsonl_reader import (
    JsonlLineError,
    _parse_lines,
    classify_line,
)
from brain.utils.atomic_write import (
    BadContentError,
    FileContent,
    decode_text,
    parse_json_bytes,
    save_bytes_atomic,
    save_with_backup_text,
)
from brain.utils.damaged_files import (
    KeepAside,
    keep_aside_decision,
    kept_aside_path,
    link_aside,
    move_aside,
)
from brain.utils.file_lock import file_lock
from brain.utils.file_ops import (
    delete_file,
    give_owner_access,
    make_private,
    open_read,
    read_bytes_stat,
    replace_file,
    retry_transient,
    stat_path,
)
from brain.utils.log_throttle import warn_throttled, without_messages
from brain.utils.time import _filename_safe_timestamp, iso_utc

logger = logging.getLogger(__name__)

_ENSURE_ASCII = True
_BOM = b"\xef\xbb\xbf"
_TAIL_CHUNK = 8192
_PREVIEW = 201  # characters of exception text / line preview in a log message
_DETAIL = 500  # anomaly detail cap

# Test seams and switches. Nothing in brain/ reads them but this module; tests patch them to
# inject an interleaving or to run a guard switched off (the failing baseline).
_HEAL_REVALIDATE = True
_SAVE_TAKES_HEAL_LOCK = True


def _seam(name: str, path: Path) -> None:
    """Called at named points inside the heal and the append; the default does nothing."""


_NO_DEFAULT: Any = object()


def _as_path(path: Path | str) -> Path:
    """``path`` as a Path without constructing one when it already is (a test that patches ``os.name`` to simulate
    Windows makes ``Path(x)`` pick WindowsPath, which cannot be instantiated on POSIX)."""
    return path if isinstance(path, Path) else Path(path)

Nonfinite = Literal["raise", "null"]


def _null_nonfinite(obj: Any, default: Callable[[Any], Any] | None, seen: frozenset[int] = frozenset()) -> Any:
    """Copy ``obj`` with every NaN/Infinity replaced by None, walking dicts, lists and tuples (never text).

    A value ``json`` cannot encode goes through ``default`` first and its result is walked too, so a hook
    that returns a dict holding a NaN is covered. A cycle raises ValueError like ``json.dumps`` does.
    """
    if isinstance(obj, float):
        return obj if obj - obj == 0.0 else None
    if obj is None or isinstance(obj, (str, int)):
        return obj
    if id(obj) in seen:
        raise ValueError("Circular reference detected")
    seen = seen | {id(obj)}
    if isinstance(obj, dict):
        return {k: _null_nonfinite(v, default, seen) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_null_nonfinite(v, default, seen) for v in obj]
    if default is not None:
        return _null_nonfinite(default(obj), default, seen)
    return obj  # json.dumps raises its own TypeError for it


def _dumps(
    data: Any,
    *,
    indent: int | None,
    sort_keys: bool,
    encode_default: Callable[[Any], Any] | None,
    nonfinite: Nonfinite,
) -> str:
    """The one encoder call: strict JSON, ASCII. ``nonfinite="null"`` retries a failed strict encode with NaN/Infinity as null."""
    kwargs = {
        "indent": indent,
        "sort_keys": sort_keys,
        "ensure_ascii": _ENSURE_ASCII,
        "allow_nan": False,
        "default": encode_default,
    }
    try:
        return json.dumps(data, **kwargs)
    except ValueError:
        if nonfinite != "null":
            raise
        return json.dumps(_null_nonfinite(data, encode_default), **kwargs)


def json_bytes(data: Any, *, sort_keys: bool = False) -> bytes:
    """The bytes ``write_json`` writes for ``data``, for a caller that puts them over a file itself."""
    text = _dumps(data, indent=2, sort_keys=sort_keys, encode_default=None, nonfinite="raise")
    return (text + "\n").encode("utf-8")


class Recovery(enum.Enum):
    DEFAULT = "default"
    # CONTENT: bad content is healed as under DEFAULT, but an I/O fault raises JsonFileError(kind="io") exactly as
    # RAISE does. For a caller that lets OSError propagate.
    CONTENT = "content"
    RAISE = "raise"
    RESTORE = "restore"
    HEAL = "heal"


class JsonFileError(OSError, ValueError):
    """A JSON file could not be used. ``kind`` is one of missing, io, empty, malformed, encoding,
    shape, schema, line.

    An OSError *and* a ValueError so a legacy ``except (OSError, ValueError)`` still catches it.

    ``row_written``: this module writes the fault's alarm-log row (as ``JsonRead.anomaly`` says it, see ``_write_row``), so a
    caller that writes its own rows leaves it out (B5Q3). False where no row is written, as for a refused repair.
    """

    def __init__(
        self, path: Path | str, kind: str, detail: str = "", line: int | None = None, *, row_written: bool = False
    ) -> None:
        message = f"{path}: {kind}"
        if detail:
            message += f": {detail}"
        if line is not None:
            message += f" (line {line})"
        super().__init__(message)
        self.path = _as_path(path)
        self.kind = kind
        self.detail = detail
        self.line = line
        self.row_written = row_written

    def __str__(self) -> str:
        return str(self.args[0])

    def __reduce__(self):
        return (_rebuild_error, (type(self), str(self.path), self.kind, self.detail, self.line))


class JsonFileNotFound(JsonFileError, FileNotFoundError):  # noqa: N818 - named for what it is
    """kind == "missing", also a FileNotFoundError for callers that let that escape before."""


def _rebuild_error(cls, path, kind, detail, line):
    return cls(path, kind, detail, line)


@dataclass(frozen=True)
class JsonRead:
    data: Any
    outcome: Literal["ok", "missing", "defaulted", "restored", "reset"]
    kind: str | None = None
    anomaly: BrainAnomaly | None = None
    # The stat key (inode, mtime ns, size) of the bytes the "ok" read parsed, taken from the same open handle (`read_bytes_stat`),
    # so a change between the read and a later stat is never missed. None for every other outcome.
    sig: tuple[int, int, int] | None = None


# --------------------------------------------------------------------------------------------------
# Evidence
# --------------------------------------------------------------------------------------------------


def _short(exc: object) -> str:
    return str(exc)[:_PREVIEW]


def _report(path: Path, kind: str, exc: object, action: str) -> None:
    """One WARNING per (path, kind) per throttle interval (#429's helper), DEBUG between; with traceback.

    Here and in the lock warnings below the traceback shows no messages (#1049): the caller may be handling another error,
    whose message can quote private text. This error's own message is in the line."""
    warn_throttled(
        logger,
        f"json_io:{path}:{kind}",
        "json file %s unusable (%s: %s); %s",
        path,
        kind,
        _short(exc),
        action,
        exc_info=isinstance(exc, BaseException),
        exc_message=False,
    )


def _row_root(path: Path, persona_dir: Path | None) -> Path | None:
    """The persona folder whose alarm log a repair or failure of ``path`` is written to: ``persona_dir`` when it holds the file,
    else None (spec 6.2: a file that belongs to no persona is reported in the app's log only)."""
    if persona_dir is None:
        return None
    return persona_dir if keep_aside_decision(path, persona_dir) is KeepAside.PERSONA else None


def _write_row(root: Path | None, anomaly: BrainAnomaly, *, failure_of: Path | None = None) -> bool:
    """Write ``anomaly`` as a row of ``root``'s alarm log (spec 6.1); nothing when ``root`` is None. A repair passes no
    ``failure_of``; a failure passes its file's path and is throttled per kind and file. Never raises (the report function logs).

    Returns whether the anomaly's row is this module's: written now, or (a failure) left out because it was written inside the
    throttle interval. The ``JsonRead.anomaly`` handed back says so in ``row_written``, and a caller that writes its own rows
    leaves those out (B5Q3). A repair whose append failed returns False, so the caller's row still records it. Accepted edge
    (#838 P4): a failure whose append failed returns True too."""
    if root is None:
        return False
    # report imports this module at module level: this function-level import is the one cycle break, taken at the first row
    from brain.health.report import report_anomaly

    written = report_anomaly(root, anomaly, failure_of=failure_of)
    return written or failure_of is not None


def _io_fault(path: Path, exc: BaseException, root: Path | None) -> JsonFileError:
    """Report ``path`` as a file that could not be read (a throttled alarm-log row when ``root`` holds it) and return the
    ``JsonFileError`` the caller raises (or ignores, under ``Recovery.DEFAULT``)."""
    question_notice.note(path, root)
    _write_row(
        root,
        BrainAnomaly(
            timestamp=datetime.now(UTC),
            file=path.name,
            kind="io_fault",
            action="alarmed_unrecoverable",
            quarantine_path=None,
            likely_cause="unknown",
            # The bare name says which file it is only for one that lies in the folder itself.
            detail=_short_detail(system_error(exc, path) if path.parent == root else exc),
        ),
        failure_of=path,
    )
    return JsonFileError(path, "io", _short(exc), row_written=root is not None)


# --------------------------------------------------------------------------------------------------
# Whole-file read
# --------------------------------------------------------------------------------------------------


def _check(
    raw: bytes,
    expect: type | tuple[type, ...] | None,
    validate: Callable[[Any], None] | None,
) -> Any:
    data = parse_json_bytes(raw)
    if expect is not None and not isinstance(data, expect):
        raise BadContentError("shape", TypeError(f"expected {expect}, got {type(data).__name__}"))
    if validate is not None:
        try:
            validate(data)
        except (ValueError, TypeError) as exc:  # a validator rejects with these; anything else is its bug and propagates
            raise BadContentError("schema", exc) from exc
    return data


def _translate_newlines(text: str) -> str:
    """``text`` with every CRLF and every lone CR as ``\\n``: what the universal-newline decode of ``Path.read_text`` returned (and
    only those two forms: U+2028, U+0085 and the other separators stay). The one place the text read does it (#838 B7, TXT)."""
    return text.replace("\r\n", "\n").replace("\r", "\n")


def check_text(raw: bytes, default: Callable[[], str], validate: Callable[[str], object] | None = None) -> str:
    """The text of a valid plain-text copy (#838 spec 2.2): UTF-8, no NUL byte, and not empty unless the reader's default is
    empty. Whitespace-only counts as empty. The damage is judged on the bytes' own text; the text returned has its newlines
    translated as ``read_text`` did (CRLF and a lone CR read back as ``\\n``, B7 TXT), which changes no verdict (CR and LF are
    both whitespace and neither is NUL). No BOM is stripped (a U+FEFF stays in the text, as ``read_text`` kept it); ``default``
    is called only for a blank file, never on a healthy read. ``validate`` is the reader's own check of that text: a
    ``ValueError`` makes the copy a damaged one (kind ``schema``)."""
    text = decode_text(raw)
    if not text.strip() and default().strip():
        raise BadContentError("empty", ValueError("empty text file"))
    text = _translate_newlines(text)
    if validate is not None:
        try:
            validate(text)
        except ValueError as exc:
            raise BadContentError("schema", exc) from exc
    return text


def _raw_text(raw: bytes, data: Any) -> str:
    """The text a valid fallback is installed as, for a kind that installs the decoded bytes themselves (whole-file JSON): the
    bytes decoded as UTF-8 with a BOM stripped, newlines untouched."""
    return raw.decode("utf-8-sig")


class _Kind(NamedTuple):
    """What the heal needs to know about one kind of file (#838 spec 3.1; the kind table of the 16 note): which bytes are a valid
    copy, how the default is written when nothing is valid, how a copy is put in place, whether the file may be reset, and the
    text a valid fallback is installed as (``fallback_text(raw, data)``: JSON installs the decoded bytes; plain text installs the
    text its check returned, so the installed file reads back as this read did, B7 TXT).

    Whole-file JSON, plain text and the private key (:func:`read_key`, #838 9.3) are the three kinds. ``check`` and ``install``
    take what the kind holds: text, or the key's bytes."""

    check: Callable[[bytes], Any]  # the parsed value of a valid copy; raises BadContentError
    encode: Callable[[Any], str]  # a default value as the text a reset writes
    install: Callable[[Path, Any], None]  # put this content over the file atomically, no chain (a reset or an installed fallback)
    reset: bool = True  # False: with no valid copy the file is left as it is and the default is used in memory
    fallback_text: Callable[[bytes, Any], Any] = _raw_text  # what a valid fallback is installed as: (its bytes, what check returned)
    # the declared entries (or blocks of text) of a file that is repaired entry by entry (#838 3.13, 3.10)
    shape: entry_repair.Shape | entry_repair.Blocks | None = None
    # the key (9.3): a fallback is its second copy and stays; no ``.bakN`` is read; a replaced copy is always kept aside, so a
    # file that could not be kept is not repaired; the rows are the key's own
    private_key: bool = False


def _json_kind(
    expect: type | tuple[type, ...] | None,
    validate: Callable[[Any], None] | None,
    shape: entry_repair.Shape | None = None,
    path: Path | None = None,
) -> _Kind:
    """Whole-file JSON; with ``shape`` (declared entries, ``path`` then given) the check is the entries' own, and ``expect`` and
    ``validate`` are not asked."""

    def newest_backup() -> bytes | None:
        try:
            return read_bytes_stat(_backups(path)[0])[0]
        except OSError:
            return None

    def check(raw: bytes) -> Any:
        if shape is not None:
            return entry_repair.check(raw, shape, newest_backup)
        return _check(raw, expect, validate)

    def encode(data: Any) -> str:
        return _dumps(data, indent=2, sort_keys=False, encode_default=None, nonfinite="raise") + "\n"

    def install(path: Path, text: str) -> None:
        save_with_backup_text(path, text, keep_backups=False, newline="\n")

    return _Kind(check, encode, install, shape=shape)


def _text_kind(
    default: Callable[[], str],
    reset: bool,
    shape: entry_repair.Blocks | None = None,
    validate: Callable[[str], object] | None = None,
) -> _Kind:
    def check(raw: bytes) -> str:
        return check_text(raw, default, validate)

    def install(path: Path, text: str) -> None:
        # the platform's text mode (newline=None), as the plain-text default write has always been; the JSON kind writes "\n"
        save_with_backup_text(path, text, keep_backups=False)

    def fallback_text(raw: bytes, data: str) -> str:
        # the translated text the check returned (a BOM stays, as a healthy read returns it), not the raw bytes: a CRLF fallback
        # put through the platform-mode install above would otherwise get its CR doubled on Windows
        return data

    return _Kind(check, str, install, reset, fallback_text, shape)


def _backups(path: Path) -> tuple[Path, ...]:
    """The backup copies of ``path``, ``.bak1`` (newest) to ``.bak<BACKUP_COPIES>``: the one place their names are built (#838
    spec 3.11; ``_check_fallbacks`` keeps its own wider list of names a fallback may not be)."""
    return tuple(path.with_name(f"{path.name}.bak{i}") for i in range(1, dev_constants.BACKUP_COPIES + 1))


def read_key(path: Path, *, check: Callable[[bytes], bytes], fallback: Path, persona_dir: Path) -> bytes:
    """The bytes of a private-key file, repaired by the one heal (#838 9.3): ``check`` says which bytes may stand (raising
    ``BadContentError``), and ``fallback`` is the key's other copy. A file that does not pass is kept aside, owner-only, and
    replaced by the other copy; a missing one is restored from it; the other copy stays. Raises ``JsonFileNotFound`` for a
    missing file with nothing to restore from, and ``JsonFileError`` for one that cannot be read, cannot be kept aside or has
    no usable other copy (the file is then left as it is). No key bytes are logged or written to a row."""
    _check_fallbacks(path, (fallback,))

    def install(target: Path, raw: bytes) -> None:
        save_bytes_atomic(target, raw, mode=0o600)
        make_private(target)

    def no_key() -> NoReturn:
        raise JsonFileNotFound(path, "missing")

    kind = _Kind(check, str, install, reset=False, fallback_text=lambda raw, _data: raw, private_key=True)
    return _read(path, no_key, Recovery.RESTORE, kind, (fallback,), waited=False, persona_dir=persona_dir).data


def read_json(
    path: Path,
    *,
    default: Callable[[], Any] = _NO_DEFAULT,
    recover: Recovery = Recovery.DEFAULT,
    expect: type | tuple[type, ...] | None = None,
    validate: Callable[[Any], None] | None = None,
    fallbacks: Iterable[Path] = (),
    persona_dir: Path | str | None = None,
    dry_reads: DryRunReads | None = None,
    entries: entry_repair.Shape | None = None,
) -> Any:
    """The data of ``path``; see :func:`read_json_result` for the arguments."""
    return read_json_result(
        path,
        default=default,
        recover=recover,
        expect=expect,
        validate=validate,
        fallbacks=fallbacks,
        persona_dir=persona_dir,
        dry_reads=dry_reads,
        entries=entries,
    ).data


def read_json_result(
    path: Path,
    *,
    default: Callable[[], Any] = _NO_DEFAULT,
    recover: Recovery = Recovery.DEFAULT,
    expect: type | tuple[type, ...] | None = None,
    validate: Callable[[Any], None] | None = None,
    fallbacks: Iterable[Path] = (),
    persona_dir: Path | str | None = None,
    dry_reads: DryRunReads | None = None,
    entries: entry_repair.Shape | None = None,
) -> JsonRead:
    """Read a whole JSON file under a recovery policy and say what happened.

    ``entries`` declares the file's entries (``brain.health.entries``, #838 3.13): where they sit, what names one, its check and the
    parts the app always writes. A file read with it counts as damaged when any entry or part is, and its heal keeps the good
    entries, takes a damaged one from the newest backup that has it, and leaves it out only when none does; the whole file is
    restored or reset only when nothing in it can be read. ``expect`` and ``validate`` are not asked then. Every reader of such a
    file passes the same declaration (a reader without it that met the damage first would put back a whole backup).

    ``dry_reads`` is the per-call read-only argument of a ``--dry-run`` command (#838 S99): with it nothing is written or kept
    aside. A file that is not damaged reads as it does without: the same value, the same error (a ``RESTORE`` gives what it would
    put back and does not write it). A damaged one, whatever ``recover`` says, is read by :func:`read_json_walk`'s walk (the first
    valid backup, or the entry merge, else ``default()``). A damaged or unreadable file is recorded in the collector for the
    command's report; the yes-repair of a damaged one is this read under ``Recovery.HEAL`` with the collector's persona folder. A
    caller that repairs passes none.

    ``default`` is a zero-argument factory (called per use). It is required for every policy but RAISE, under which it
    applies only to a missing file; a reset writes it, so it has the file's own shape. ``expect`` is a type (or tuple) the
    top-level value must be; ``validate`` raises to reject. ``fallbacks`` (not under RAISE) are
    sibling files tried in preference to the backup chain when they are valid and not older than
    the freshest valid backup. A fallback is *removed* when installed (left if the delete keeps failing), so it must be a throwaway
    sibling (a stray ``.tmp``); one that resolves to the live file or a backup is a ValueError.

    ``persona_dir`` is the persona folder that holds the file (#838 spec 5.1, 6.2). With it, a heal keeps the damaged bytes under
    ``<persona_dir>/damaged_files/<stamp>/`` and a repair or a file that cannot be fixed is also a row of
    ``<persona_dir>/heartbeats.log.jsonl`` (``brain.health.report``); the returned ``JsonRead.anomaly`` is the same anomaly, so a site
    that passes it must not report that one itself. Without it nothing is kept aside and no row is written; the app's log says what
    happened. A file the folder does not hold is a file of no persona: no copy kept, no row. Every repair, with or without the
    folder, refuses a file under neither the folder nor the data home (``JsonFileError`` kind ``io``, the file left as it is, the
    app's log only): a heal of a DAMAGED file, and ``Recovery.RESTORE`` of an absent file that has a backup or fallback to put back
    (build answer B5Q1; an absent file with nothing to restore from is no repair, so no check is made).
    """
    path = _as_path(path)
    fallbacks = tuple(_as_path(f) for f in fallbacks)
    if recover is not Recovery.RAISE and default is _NO_DEFAULT:
        raise TypeError(f"read_json: recover={recover.name} needs a default factory")
    _check_fallbacks(path, fallbacks)
    kind = _json_kind(expect, validate, entries, path)
    dry = None
    if dry_reads is not None:
        repair = partial(
            read_json_result,
            path,
            default=default,
            recover=Recovery.HEAL,
            expect=expect,
            validate=validate,
            fallbacks=fallbacks,
            persona_dir=dry_reads.persona_dir,
            entries=entries,
        )
        dry = _Dry(dry_reads, repair)
    with quiet_reads(dry_reads):
        return _read(
            path,
            default,
            recover,
            kind,
            fallbacks,
            waited=False,
            persona_dir=None if persona_dir is None else _as_path(persona_dir),
            dry=dry,
        )


def read_text_result(
    path: Path | str,
    *,
    default: Callable[[], str],
    reset: bool = True,
    persona_dir: Path | str | None = None,
    dry_reads: DryRunReads | None = None,
    entries: entry_repair.Blocks | None = None,
    validate: Callable[[str], object] | None = None,
) -> JsonRead:
    """Read a whole plain-text file the app saves and heal it as :func:`read_json_result` heals JSON (``Recovery.HEAL``; #838 spec
    3.10). The one text read; ``JsonRead.data`` is the text. With ``dry_reads`` (a ``--dry-run`` command's collector, as for
    :func:`read_json_result`) it writes nothing, not even the default of a missing file, which it returns.

    Newlines: the text read translates them on read as ``Path.read_text`` did, so a CRLF or a lone CR reads back as ``\\n`` (B7 TXT;
    the damage check below runs on the bytes). The ``default()`` is translated the same way on every path (written, reset, or
    returned in memory with ``reset=False``), so the first and later loads of a default agree. A healthy read rewrites nothing
    (the file keeps its bytes), and a restored ``.bakN`` is renamed into place with its own bytes (CRLF stays in the file; the
    text returned is translated). The writers keep the platform text mode (7.4); a valid fallback (reachable only
    through ``_read``) is installed as the translated text in that mode, so a CRLF fallback ends as a platform-newline file and
    a BOM at its start stays, as a read returns it.

    Damaged: not valid UTF-8, holds a NUL byte, empty (whitespace only) where ``default()`` is not empty, or refused by
    ``validate`` (:func:`check_text`), which judges the backups too. A damaged file is
    healed by the one heal: the newest valid ``.bak1``..``.bak3``, else, with ``reset=True``, ``default()`` written over it (outcome
    ``restored`` / ``reset``). With ``reset=False`` (``voice.md``) and no valid copy the file is left as it is, nothing is written
    over it, the result is ``default()`` in memory with outcome ``defaulted`` and an ``alarmed_unrecoverable`` anomaly (the offer to
    salvage it is ``load_voice``'s, 6.5). A missing file is written with ``default()`` (no chain, no lock, as the plain-text default
    write has always been; a missing file with backups is NOT restored) and returned with outcome ``missing``. At a link whose
    target is gone nothing is written (B75).

    ``entries`` declares the blocks of a file that is repaired block by block (``brain.health.entries.Blocks``, #838 3.10): the good
    blocks are kept, a damaged one comes from the backups, and it is left out when none has it.

    ``persona_dir`` is as for :func:`read_json_result`. Accepted edges (#838 P4, R2): a blank backup is a valid copy for a reader whose default is empty, so it is chosen
    ahead of a real older one (brain code writes ``voicecraft.md`` only on a yes to its salvage, and keeps no chain for it); a competing writer that leaves bad
    content while a restore runs raises ``JsonFileError`` (the JSON heal's edge, ``_after_change``), which ``load_voice`` does not
    catch; the root order refuses a damaged file under neither root with ``JsonFileError`` kind ``io`` (production personas sit
    under the data home).
    """
    path = _as_path(path)

    def translated_default() -> str:
        return _translate_newlines(default())

    # the kind only asks whether the default is blank, which the translation cannot change
    kind = _text_kind(default, reset, entries, validate)
    dry = None
    if dry_reads is not None:
        repair = partial(
            read_text_result, path, default=default, reset=reset, persona_dir=dry_reads.persona_dir, entries=entries,
            validate=validate,
        )
        dry = _Dry(dry_reads, repair)
    with quiet_reads(dry_reads):
        res = _read(
            path, translated_default, Recovery.HEAL, kind, (), waited=False,
            persona_dir=None if persona_dir is None else _as_path(persona_dir), dry=dry,
        )
    # Not over a link whose target is gone (B75), whichever text file it is: the default stays in memory.
    if res.outcome == "missing" and dry is None and not question_notice.link_gone(path, persona_dir):
        # Unlocked and unchained on purpose (#511): a concurrent writer of real content between the read and this write can lose to
        # the default, as it could before; the shared atomic writer leaves the path absent or whole, never short.
        kind.install(path, res.data)
    return res


class _Dry(NamedTuple):
    """What a ``--dry-run`` command's read carries (#838 S99): its collector and what a yes does for this file."""

    reads: DryRunReads
    repair: Callable[[], Any]


def _read(
    path, default, recover, kind: _Kind, fallbacks, waited: bool, *, persona_dir: Path | None = None, dry: _Dry | None = None
) -> JsonRead:
    """``persona_dir`` is the persona folder a heal keeps the damaged bytes under (``damaged_files/<stamp>/``) and reports to the
    alarm log of; the public reads pass it through (#838 5.1, 6.2). None keeps nothing aside and writes no row. ``kind`` is the
    kind of file (``_json_kind`` or ``_text_kind``): what a valid copy is and how a default is written. ``dry`` makes it a dry
    run's read: the same read, which writes nothing, and for a damaged file the walk instead of the repair."""
    try:
        raw, sig = read_bytes_stat(path)
    except FileNotFoundError:
        return _missing(path, default, recover, kind, fallbacks, waited, persona_dir=persona_dir, dry=dry)
    except OSError as exc:
        fault = _io_fault(path, exc, _row_root(path, persona_dir))
        if recover is Recovery.DEFAULT:
            _report(path, "io", exc, "using the default")
            return JsonRead(default(), "defaulted", "io")
        raise fault from exc
    try:
        return JsonRead(kind.check(raw), "ok", sig=sig)
    except BadContentError as bad:
        if dry is not None:
            return _read_damaged_dry(path, default, kind, dry, heals=recover in (Recovery.HEAL, Recovery.RESTORE))
        if recover is Recovery.RAISE:
            raise JsonFileError(path, bad.kind, _short(bad.cause)) from bad.cause
        try:
            return _heal(path, bad, sig, default, recover, kind, fallbacks, persona_dir=persona_dir)
        except JsonFileError as exc:
            # DEFAULT keeps its handling of an I/O fault (spec 3.3) when the repair itself meets one: the default, tried again at
            # the next read. 5.1's refusal has no OSError behind it and is raised.
            # Accepted edge (P4): a writer that leaves bad content, or removes the file, while the repair runs raises, as for HEAL.
            if recover is Recovery.DEFAULT and isinstance(exc.__cause__, OSError):
                return JsonRead(default(), "defaulted", "io")
            raise


def _missing(
    path, default, recover, kind: _Kind, fallbacks, waited: bool, *, persona_dir: Path | None = None, dry: _Dry | None = None
) -> JsonRead:
    """The file is not there. For RESTORE and HEAL that may be a heal in progress, not an absence.

    A module heal never makes the path absent (it keeps a hard link), but a crash or a hand delete can. If the heal sidecar
    exists, wait for a heal in progress to finish and look again. Under RESTORE a valid backup is then restored instead of
    returning ``default()``: a fail-closed policy must never answer "no data yet" while a good copy exists. HEAL treats a deleted
    file as a reset, not a corruption.

    The restore asks 5.1's root order (``_restore_missing``): a missing file under neither root that has a copy to restore from is
    refused, not restored. Accepted edge (#838 5.1, P4): the wait below for a heal in progress takes a ``.heal.lock`` that already
    exists, before that check; it installs and creates nothing, and the check still runs before any install. Moving the check ahead
    of the wait would put it before the no-backup exit, which stays first (B5Q1).
    """
    if recover in (Recovery.RESTORE, Recovery.HEAL):
        if not waited and os.path.lexists(path.with_name(path.name + ".heal.lock")):
            with _heal_guard(path):
                pass
            return _read(path, default, recover, kind, fallbacks, waited=True, persona_dir=persona_dir, dry=dry)
        if recover is Recovery.RESTORE:
            restored = _restore_missing(path, default, recover, kind, fallbacks, persona_dir=persona_dir, dry=dry)
            if restored is not None:
                return restored
    if default is _NO_DEFAULT:
        raise JsonFileNotFound(path, "missing") from None
    return JsonRead(default(), "missing")


def _check_fallbacks(path: Path, fallbacks: tuple[Path, ...]) -> None:
    if not fallbacks:
        return
    forbidden = {path.resolve()} | {
        path.with_name(f"{path.name}.bak{i}").resolve() for i in (1, 2, 3, 4, 5, 6)
    }
    for f in fallbacks:
        if f.resolve() in forbidden:
            raise ValueError(
                f"fallback {f} is the live file or one of its backups; a fallback is removed when installed"
            )


# --------------------------------------------------------------------------------------------------
# Locks
# --------------------------------------------------------------------------------------------------


@contextmanager
def _heal_guard(path: Path) -> Iterator[bool]:
    """Hold ``<name>.heal.lock`` (never ``<name>.lock``); yields whether the lock is actually held.

    Only *acquiring* the lock is guarded: a filesystem that refuses flock degrades to unlocked with
    a warning, but an exception raised by the body propagates once and the body is never re-run.
    """
    stack = ExitStack()
    locked = False
    target = path.with_name(path.name + ".heal")
    try:
        stack.enter_context(file_lock(target))
        locked = True
    except OSError as exc:
        warn_throttled(
            logger,
            f"json_io:{path}:lock",
            "could not take the lock for %s (%s); continuing without it",
            path,
            _short(exc),
            exc_message=False,
        )
    with stack:
        yield locked


# --------------------------------------------------------------------------------------------------
# Heal / restore
# --------------------------------------------------------------------------------------------------


class _ChangedError(Exception):
    """Internal: a destructive step's precondition no longer holds (someone else acted)."""


def _expect_unchanged(path: Path, sig: tuple[int, int, int]) -> None:
    if not _HEAL_REVALIDATE:
        return
    st = stat_path(path)
    if st is None:
        raise _ChangedError(f"{path} vanished")
    if st.key != sig:
        raise _ChangedError(f"{path} changed")


def _expect_absent(path: Path) -> None:
    if _HEAL_REVALIDATE and os.path.lexists(path):
        raise _ChangedError(f"{path} appeared")


def _after_change(path: Path, kind: _Kind, original: BadContentError, keep_root: Path | None = None) -> JsonRead:
    """A competing actor touched the file while we healed: report what is there now, destroy nothing.

    Accepted edge (#838 6.1, P4): a file that vanished, or that someone else changed to bad content, raises without an alarm-log row
    (another actor acted; nothing is unreadable); a read that fails here is an I/O fault and is reported."""
    try:
        raw, _sig = read_bytes_stat(path)
    except FileNotFoundError:
        raise JsonFileError(path, original.kind, "file vanished during the heal") from None
    except OSError as exc:
        raise _io_fault(path, exc, keep_root) from exc
    try:
        return JsonRead(kind.check(raw), "ok")
    except BadContentError as bad:
        raise JsonFileError(path, bad.kind, _short(bad.cause)) from bad.cause


def _mtime(path: Path) -> float:
    return path.stat().st_mtime


def _valid(path: Path, kind: _Kind) -> tuple[bool, bool, tuple[int, int, int] | None]:
    """(readable, valid, signature) for a candidate file."""
    try:
        raw, sig = read_bytes_stat(path)
    except OSError:
        return False, False, None
    try:
        kind.check(raw)
    except BadContentError:
        return True, False, sig
    return True, True, sig


def _refuse_not_repaired(
    path: Path, state: str, where: str = "inside neither the persona folder nor the data home"
) -> NoReturn:
    """5.1's refusal, for a damaged file and for a missing one with a copy to restore from, and for a file with damaged lines that
    the persona folder passed does not hold (``where`` then says so): the file is left as it is, the app's log says so (throttled
    per file), and the caller gets ``JsonFileError`` kind ``io``. No alarm-log row (spec 6.2, B3Q3: a file that belongs to no
    persona is reported in the log)."""
    warn_throttled(
        logger,
        f"json_io:{path}:not_repaired",
        "%s is %s but %s: not repaired, left as it is",
        path,
        state,
        where,
        exc_info=False,
    )
    raise JsonFileError(path, "io", f"{where}: not repaired")


def _heal(
    path: Path,
    bad: BadContentError,
    sig: tuple[int, int, int],
    default: Callable[[], Any],
    recover: Recovery,
    kind: _Kind,
    fallbacks: tuple[Path, ...],
    *,
    persona_dir: Path | None = None,
) -> JsonRead:
    _seam("before_heal", path)
    # Spec 5.1's root order (B4Q1), decided for EVERY heal before the lock is taken so a refused file gets no sidecar: the persona
    # folder passed holds the file (kept aside under it); else the file is under the data home (no persona, nothing kept aside, the
    # heal still restores or resets); else it is under neither root and is not repaired, whether or not a persona folder was passed.
    # A site that passes no persona folder (a file of no persona) keeps no damaged copy.
    keep_root: Path | None = None
    decision = keep_aside_decision(path, persona_dir)
    if decision is KeepAside.NOT_REPAIRED:
        _refuse_not_repaired(path, "damaged")
    if decision is KeepAside.NONE and kind.private_key:  # a key folder that leads out of the persona folder
        _refuse_not_repaired(path, "damaged", "outside the persona folder, where the replaced copy could not be kept")
    if decision is KeepAside.PERSONA:
        keep_root = persona_dir
    with _heal_guard(path):
        # Re-validate under the lock: another healer, or a writer, may have fixed the file since we judged it.
        if _HEAL_REVALIDATE:
            try:
                raw, sig = read_bytes_stat(path)
            except FileNotFoundError:
                # It vanished between our first read and the lock (a manual delete, a crash). HEAL treats it as a reset (the
                # default; a text read writes it); RESTORE must not say "no data yet" while a good copy exists.
                if recover is Recovery.RESTORE:
                    restored, retry = _restore_missing_locked(path, kind, fallbacks, keep_root)
                    if restored is not None:
                        return restored
                    if retry:
                        return _after_change(path, kind, bad, keep_root)
                return JsonRead(default(), "missing")
            except OSError as exc:
                raise _io_fault(path, exc, keep_root) from exc
            try:
                return JsonRead(kind.check(raw), "ok")
            except BadContentError as still_bad:
                bad = still_bad
        try:
            return _heal_locked(path, bad, sig, default, recover, kind, fallbacks, keep_root)
        except _ChangedError:
            return _after_change(path, kind, bad, keep_root)


def _pick(path: Path, kind: _Kind, fallbacks: tuple[Path, ...]):
    """Read-only walk: (chosen backup, chosen fallback, corrupt backups walked past with their signatures)."""
    walked: list[tuple[Path, tuple[int, int, int]]] = []
    chosen_bak: tuple[int, Path] | None = None
    for i, bak in enumerate(() if kind.private_key else _backups(path), 1):
        if not bak.exists():
            continue
        readable, ok, bsig = _valid(bak, kind)
        if ok:
            chosen_bak = (i, bak)
            break
        if readable and bsig is not None:
            walked.append((bak, bsig))
    chosen_fallback: Path | None = None
    bak_mtime = _mtime(chosen_bak[1]) if chosen_bak else None
    for fb in fallbacks:
        if not fb.exists():
            continue
        _readable, ok, _fsig = _valid(fb, kind)
        if ok and (bak_mtime is None or _mtime(fb) >= bak_mtime):
            chosen_fallback = fb
            break
    return chosen_bak, chosen_fallback, walked


@dataclass(frozen=True)
class JsonWalk:
    """What :func:`read_json_walk` found: the parsed value of the first valid copy and which copy it was.

    ``source`` is ``"main"``, ``"bak1"``, ``"bak2"``, ``"bak3"``, ``"merged"`` (a file with declared entries whose main did not
    serve, put together from what reads) or None (no copy was valid). ``problem`` is None when a copy
    was valid, ``"missing"`` when none of the four files exists, ``"unreadable"`` when at least one exists and none is
    valid. ``signature`` is the ``(inode, mtime_ns, size)`` that ``file_ops.read_bytes_stat`` took with ``fstat`` on the
    descriptor it read, so it describes the bytes in ``data``, not a later ``stat`` that may describe a newer file; None when
    no copy was valid.
    """

    data: Any
    source: Literal["main", "bak1", "bak2", "bak3", "merged"] | None
    problem: Literal["missing", "unreadable"] | None
    signature: tuple[int, int, int] | None
    # What the main file itself was: "ok" (it served), "missing", "unreadable" (it exists and could not be read), "damaged"
    # (its bytes were read and the kind's check rejected them). A dry run reports the last two (#838 B11 Q2).
    main: Literal["ok", "missing", "unreadable", "damaged"] = "ok"


def read_copies(path: Path) -> list[tuple[str, bytes]]:
    """``(label, bytes)`` of ``path`` ("main") and then of ``.bak1``..``.bak3``, newest first, those that can be read.
    Read-only. For the reader that puts a file together from its copies itself: the emotion state's recovery rebuild
    (#838 3.8)."""
    path = _as_path(path)
    out: list[tuple[str, bytes]] = []
    for label, candidate in (("main", path), *((bak.name.rsplit(".", 1)[1], bak) for bak in _backups(path))):
        try:
            out.append((label, read_bytes_stat(candidate)[0]))
        except FileNotFoundError:
            continue
        except OSError as exc:
            _report(candidate, "io", exc, "trying the next copy")
    return out


def report_owner_repair(path: Path, persona_dir: Path, detail: str, *, left_out: bool, keep_copy: bool) -> None:
    """For a damaged file whose own owner writes the repaired content (the emotion state): with ``keep_copy``, keep the damaged
    main whole in ``damaged_files/<stamp>/``; write the repair's row, saying ``detail``. Call it before the write. Raises
    ``OSError`` when the copy cannot be kept."""
    now = datetime.now(UTC)
    kept = link_aside(path, persona_dir, _filename_safe_timestamp(now)).relative_to(persona_dir).as_posix() if keep_copy else None
    anomaly = BrainAnomaly(
        timestamp=now,
        file=path.name,
        kind="schema_mismatch",
        action="entries_left_out" if left_out else "entries_put_back",
        quarantine_path=kept,
        likely_cause=_classify_cause(path),  # type: ignore[arg-type]
        detail=detail,
    )
    logger.warning("%s: damaged; %s%s", path, detail, "" if kept is None else f"; kept aside as {kept}")
    _write_row(persona_dir, anomaly)


def read_json_walk(
    path: Path,
    *,
    expect: type | tuple[type, ...] | None = None,
    validate: Callable[[Any], None] | None = None,
    entries: entry_repair.Shape | None = None,
) -> JsonWalk:
    """Read ``path``, then ``path.bak1``..``.bak3``, READ-ONLY: the first copy that parses and passes ``expect`` and
    ``validate`` wins. With ``entries`` (the file's declared entries, as for :func:`read_json_result`) a main that did not serve
    is merged in memory with its backups as the repair merges them, newest first.

    The sanctioned read-only walk beside the heal path (:func:`_pick` serves the heal and rewrites the file; this does
    not). Nothing is healed, quarantined, rotated or rewritten and no lock of the file is taken; the one write is the question
    notice, when the main file cannot be read. For a reader
    that must never touch a file another part owns, or that wants to know WHICH copy it got (a backup is older than the main
    file and its caller may need to catch it up). A copy that cannot be used (bad content, or an I/O fault such as a
    directory in place of the file) is skipped and reported through the throttled :func:`_report`; an absent copy is
    silent. A ``validate`` that raises anything but ValueError/TypeError is the validator's bug and propagates, as in
    :func:`read_json`.
    """
    path = _as_path(path)
    return _walk(path, _json_kind(expect, validate, entries, path))


def _walk(path: Path, kind: _Kind) -> JsonWalk:
    """The read-only walk of ``path`` and its backups under ``kind``'s check, then the entry merge for a kind with declared
    entries whose main did not serve (:func:`read_json_walk` is this for whole-file JSON; the dry-run read of a damaged file is
    this for every kind). Also says what the main file was (``JsonWalk.main``)."""
    walk = _walk_copies(path, kind)
    if kind.shape is None or walk.main == "ok":
        return walk
    live = None
    if walk.main == "damaged":
        try:
            live = read_bytes_stat(path)[0]
        except OSError as exc:  # it was read a moment ago; the backups serve
            _report(path, "io", exc, "read-only walk: merging the backups")
    merged = entry_repair.repair(live, _backup_bytes(path), kind.shape)
    if merged is None:
        return walk
    return replace(walk, data=merged.data, source="merged", problem=None, signature=None)


def _walk_copies(path: Path, kind: _Kind) -> JsonWalk:
    """:func:`_walk`'s first half: the first copy that is valid whole."""
    found = False
    main: Literal["ok", "missing", "unreadable", "damaged"] = "missing"
    copies = (("main", path), *((bak.name.rsplit(".", 1)[1], bak) for bak in _backups(path)))  # the label is the name's own suffix
    for source, candidate in copies:
        try:
            raw, sig = read_bytes_stat(candidate)
        except FileNotFoundError:
            continue
        except OSError as exc:
            found = True
            if source == "main":
                main = "unreadable"
                question_notice.note(candidate)  # read once more by a later look (spec 2.3)
            _report(candidate, "io", exc, "read-only walk: trying the next copy")
            continue
        found = True
        try:
            data = kind.check(raw)
        except BadContentError as bad:
            if source == "main":
                main = "damaged"
            _report(candidate, bad.kind, bad.cause, "read-only walk: trying the next copy")
            continue
        return JsonWalk(data, source, None, sig, "ok" if source == "main" else main)
    return JsonWalk(None, None, "unreadable" if found else "missing", None, main)


# The states of a :class:`DamagedRead` that are a database's, whose open was refused.
DATABASE_STATES = ("lost_changes", "damaged_database")


@dataclass(frozen=True)
class DamagedRead:
    """One file a dry run's read found damaged or could not read (#838 S99, B11 Q2), or one database a dry run's open found
    damaged (build answer B41).

    ``state`` is ``"damaged"`` (the main's bytes were read and its kind's check rejected them), ``"unreadable"`` (an I/O fault),
    ``"lost_changes"`` (a database behind its change log or its copy, #838 spec 8.6; its repair runs the stop) or
    ``"damaged_database"`` (spec 3.6; its repair is the same open outside a dry run, which returns False when it was refused).
    ``copy`` is the copy the walk read instead (``"bak1"``..), ``"merged"`` for a file with declared entries whose good entries
    were put together with the backups', or None when no copy stood in (none was valid, or the file is not a damaged one).
    ``repair`` is what a yes does: the repairing read of that file, as its own reader makes it, or None when nothing a yes can do
    (an unreadable main). ``heals`` says the repair is the file's own HEAL or RESTORE read (a reader's CONTENT or DEFAULT read is
    recorded too, but a later HEAL read of the same file replaces it, so a yes resets to the loader's own default, never a
    raw-keys default)."""

    path: Path
    state: Literal["damaged", "unreadable", "lost_changes", "damaged_database"]
    copy: str | None
    repair: Callable[[], Any] | None
    heals: bool = True


class DryRunReads:
    """What the reads of one dry run found damaged or could not read, collected for the report and the offer at the command's end.

    The per-call read-only argument of #838 S99: a read given this writes nothing and records here every damaged file (read by the
    walk, :func:`_walk`) and every unreadable one. A collector, not state shared with any writer: one per
    command run, written by that run's reads, read by the offer after they end. Its lock guards ``record`` and the hand-over of
    the repairs; the repairs themselves run outside it."""

    def __init__(self, persona_dir: Path | str) -> None:
        self.persona_dir = _as_path(persona_dir)
        self._lock = threading.Lock()
        self._found: dict[Path, DamagedRead] = {}
        self._notes: list[str] = []

    def note(self, text: str) -> None:
        """A line the command's output carries at its end beside the damaged files (what a dry run skipped, and why)."""
        with self._lock:
            if text not in self._notes:
                self._notes.append(text)

    @property
    def notes(self) -> tuple[str, ...]:
        with self._lock:
            return tuple(self._notes)

    @classmethod
    def of(cls, dry_run: bool, given: DryRunReads | None, persona_dir: Path | str) -> DryRunReads | None:
        """The collector a dry run reads with: the one handed in, else a fresh one; None for a run that repairs."""
        if not dry_run:
            return None
        return given if given is not None else cls(persona_dir)

    @property
    def damaged(self) -> tuple[DamagedRead, ...]:
        with self._lock:
            return tuple(self._found.values())

    def unreadable(self, path: Path) -> None:
        """A file whose bytes this run could not read: named in the report; a yes can do nothing for it."""
        self.record(_as_path(path), "unreadable", None, None, heals=False)

    def record(
        self,
        path: Path,
        state: Literal["damaged", "unreadable", "lost_changes", "damaged_database"],
        copy: str | None,
        repair: Callable[[], Any] | None,
        *,
        heals: bool = True,
    ) -> None:
        with self._lock:
            old = self._found.get(path)
            if old is None or (heals and not old.heals):
                self._found[path] = DamagedRead(path, state, copy, repair, heals)

    def use_repair(self, path: Path, repair: Callable[[], Any]) -> None:
        """Replace what a yes does for ``path`` (the file's own accessor: the vocabulary's ``repair``), when it was recorded."""
        with self._lock:
            old = self._found.get(path)
            if old is not None and old.repair is not None:
                self._found[path] = DamagedRead(path, old.state, old.copy, repair, True)

    def repair(self) -> list[tuple[DamagedRead, Any]]:
        """Run each recorded repair once and clear the record: ``(what was found, the repairing read's result or the OSError it
        raised)``. A file with no repair (unreadable) is skipped, and stays out of the result."""
        with self._lock:
            taken = list(self._found.values())
            self._found.clear()
        out: list[tuple[DamagedRead, Any]] = []
        for found in taken:
            if found.repair is None:
                continue
            try:
                out.append((found, found.repair()))
            except OSError as exc:
                out.append((found, exc))
        return out


def dry_kwargs(reads: DryRunReads | None) -> dict[str, DryRunReads]:
    """``{"dry_reads": reads}`` for a dry run, ``{}`` for a run that repairs: a call site passes ``**dry_kwargs(reads)`` so a real
    run's call is the call it always was (no new argument for a loader or a test's stand-in to meet)."""
    return {} if reads is None else {"dry_reads": reads}


def quiet_reads(reads: DryRunReads | None) -> AbstractContextManager[None]:
    """For a dry run's reads: inside the block no alarm-log row and no question notice is written, and every file that cannot
    be read goes to ``reads``. Nothing with None (a run that repairs)."""
    return nullcontext() if reads is None else question_notice.muted(reads.unreadable)


def _read_damaged_dry(path: Path, default: Callable[[], Any], kind: _Kind, dry: _Dry, *, heals: bool) -> JsonRead:
    """A dry run's read of a damaged file (#838 3.6): the walk's answer, nothing kept aside, rotated or rewritten; the file is
    recorded with the copy that was read."""
    walk = _walk(path, kind)
    dry.reads.record(path, "damaged", walk.source, dry.repair, heals=heals)
    if walk.source is None:
        return JsonRead(default(), "defaulted", "malformed")
    return JsonRead(walk.data, "ok")


def _install(path: Path, chosen_bak, chosen_fallback, kind: _Kind, detail: str, *, write: bool = True):
    """Put the chosen candidate at ``path`` with one atomic replace; returns (data, action, detail). ``write`` False (a dry
    run): nothing is put or deleted, the data is what would be."""
    try:
        if chosen_fallback is not None:
            raw, _sig = read_bytes_stat(chosen_fallback)
            data = kind.check(raw)
            if write:
                kind.install(path, kind.fallback_text(raw, data))
            try:
                if write and not kind.private_key:  # the key's other copy stays
                    delete_file(chosen_fallback)
            except OSError as exc:
                # The restore is already in place; the used fallback is only an unused sidecar. Keep the restore.
                logger.warning(
                    "restored %s from fallback %s but could not delete the fallback (errno %s); leaving it",
                    path.name, chosen_fallback.name, exc.errno,
                )
            return (
                data,
                "key_restored" if kind.private_key else "restored_from_bak1",
                f"{detail} | restored from fallback {chosen_fallback.name}"[:_DETAIL],
            )
        index, bak = chosen_bak
        raw, _sig = read_bytes_stat(bak)
        data = kind.check(raw)
        if write:
            replace_file(bak, path)  # atomic-write: ok -- restores a finished backup file over the live one, a rename of a finished file (the heal), not a write
        return data, f"restored_from_bak{index}", detail
    except (FileNotFoundError, BadContentError):
        # the candidate was rotated away or rewritten (a save that took no heal sidecar): someone else acted
        raise _ChangedError("candidate vanished or changed") from None


def _quarantine_copy(path: Path, persona_dir: Path, stamp: str) -> Path:
    """Keep the corrupt bytes at ``kept_aside_path(persona_dir, path, stamp)`` (``damaged_files/<stamp>/<relative path>``)
    WITHOUT moving the live file; a taken name gets ``-<n>``.

    A hard link (a copy where links are unsupported): the live path is never absent during a heal, so a
    reader that arrives mid-heal sees either the corrupt file (and waits on the heal lock) or the restored
    one, never "missing", and a failed install leaves the live file where the next read will heal it again.
    The caller has run ``keep_aside_decision`` and got ``PERSONA``. The link is ``damaged_files.link_aside``, the one linker; a file
    that is gone by then is a ``_ChangedError``, the heal's word for "someone else acted".
    """
    try:
        return link_aside(path, persona_dir, stamp)
    except FileNotFoundError:
        raise _ChangedError(f"{path} vanished") from None


def _move_aside(path: Path, persona_dir: Path, stamp: str) -> Path:
    """Move a corrupt backup into the kept-aside folder with the shared mover (``damaged_files.move_aside``); a backup that is
    gone by then is a ``_ChangedError``, the heal's word for "someone else acted". The heal lock is held, so the destination
    (a fresh name inside the heal's own stamp folder) does not race another heal."""
    try:
        return move_aside(path, persona_dir, stamp)
    except FileNotFoundError:
        raise _ChangedError(f"{path} vanished") from None


def anomaly_kind_for(read_kind: str) -> str:
    """The anomaly kind a bad read kind is reported as: empty, malformed and encoding are json_parse_error; shape and schema are
    schema_mismatch. The one mapping, used by the heal and by a caller that reports damage without healing it."""
    return "json_parse_error" if read_kind in ("encoding", "empty", "malformed") else "schema_mismatch"


def _backup_bytes(path: Path) -> dict[int, bytes]:
    """The bytes of each backup of ``path`` that can be read, by its number (1 is the newest)."""
    out: dict[int, bytes] = {}
    for n, bak in enumerate(_backups(path), 1):
        try:
            out[n] = read_bytes_stat(bak)[0]
        except FileNotFoundError:
            continue
        except OSError as exc:
            _report(bak, "io", exc, "trying the next backup")
    return out


def _damaged_backups(
    path: Path, consulted: set[int], shape: entry_repair.Shape | entry_repair.Blocks
) -> list[tuple[Path, tuple[int, int, int]]]:
    """The backups an entry repair read that hold a damaged place of their own: moved aside once the merged file is in place, as
    the whole-file heal moves the corrupt backups it walks past."""
    out: list[tuple[Path, tuple[int, int, int]]] = []
    for n in sorted(consulted):
        bak = _backups(path)[n - 1]
        try:
            raw, sig = read_bytes_stat(bak)
        except OSError:
            continue
        if entry_repair.damaged(raw, shape):
            out.append((bak, sig))
    return out


def _saved_at(bak: Path) -> str:
    """When the content of a backup was saved (its modified time, 16 S123 note 6)."""
    try:
        st = stat_path(bak)
    except OSError:
        st = None
    return "at an unknown time" if st is None else iso_utc(datetime.fromtimestamp(st.key[1] / 1e9, UTC))


_NOT_KNOWN = "what stood in the damaged part is not known"
MAYBE_NEWER = "something newer than that backup may be missing"


def _whole_note(chosen_bak: tuple[int, Path] | None) -> str:
    """The report's sentence for a file with declared entries of which nothing read: restored whole, or reset."""
    if chosen_bak is None:
        return _NOT_KNOWN
    return f"nothing in the file reads; bak{chosen_bak[0]} saved {_saved_at(chosen_bak[1])} restored whole; {MAYBE_NEWER}"


def _entries_detail(path: Path, merged: entry_repair.Repair, cause: str) -> str:
    """What the row of an entry repair says (#838 6.1): what was put back, from which backup and when it was made, what was not,
    and whether something may be missing. Not cut: the row is where the lost entries are named."""
    # no backup is named where nothing was put back and settings took their standard value (#838 B109)
    used = sorted({n for _, n in merged.put_back}) or ([] if merged.backup is None or merged.standard else [merged.backup])
    said = [cause]
    if used:
        said.append("backups: " + ", ".join(f"bak{n} saved {_saved_at(_backups(path)[n - 1])}" for n in used))
    if merged.put_back:
        said.append("put back: " + ", ".join(f"{name} (bak{n})" for name, n in merged.put_back))
    else:
        said.append("nothing put back")
    if merged.standard:
        said.append("set to the standard value: " + ", ".join(merged.standard))
    if merged.left_out:
        said.append("not put back: " + ", ".join(merged.left_out))
    if merged.maybe_missing:
        said.append(_NOT_KNOWN if merged.backup is None else MAYBE_NEWER)
    return " | ".join(said)


def _heal_locked(path, bad, sig, default, recover, kind: _Kind, fallbacks, keep_root: Path | None = None) -> JsonRead:
    """Heal under the lock. ``keep_root`` is the persona folder the damaged bytes and the corrupt backups are kept under
    (``keep_aside_decision`` said ``PERSONA``); None keeps nothing aside and moves no backup (#838 5.1). ``kind`` says what a valid
    copy is and how a reset is written."""
    now = datetime.now(UTC)
    stamp = _filename_safe_timestamp(now)
    likely_cause = _classify_cause(path)
    anomaly_kind = "key_invalid" if kind.private_key else anomaly_kind_for(bad.kind)
    detail = _short_detail(bad.cause)
    merged: entry_repair.Repair | None = None
    merged_text = ""
    if kind.shape is not None:
        try:
            raw, now_sig = read_bytes_stat(path)
        except FileNotFoundError:
            raise _ChangedError(f"{path} vanished") from None
        except OSError as exc:
            raise _io_fault(path, exc, keep_root) from exc
        if now_sig != sig:
            raise _ChangedError(f"{path} changed")
        merged = entry_repair.repair(raw, _backup_bytes(path), kind.shape)
    if merged is None:
        chosen_bak, chosen_fallback, walked_corrupt = _pick(path, kind, fallbacks)
        nothing_valid = chosen_bak is None and chosen_fallback is None
        if kind.shape is not None:
            # nothing of the live file reads, so it did not parse: what the whole-file path says of it (#838 6.1)
            detail = f"{detail} | {_whole_note(chosen_bak)}"
    else:
        chosen_bak, chosen_fallback, nothing_valid = None, None, False
        walked_corrupt = _damaged_backups(path, merged.consulted, kind.shape)
        try:  # the merged file passes the file's whole check before anything is replaced (#838 3.15)
            merged_text = kind.encode(merged.data)
            merged_data = kind.check(merged_text.encode("utf-8"))
        except (BadContentError, ValueError, TypeError) as exc:  # a fault in the code: nothing is written
            failed = BrainAnomaly(
                timestamp=now,
                file=path.name,
                kind=anomaly_kind,  # type: ignore[arg-type]
                action="alarmed_unrecoverable",
                quarantine_path=None,
                likely_cause=likely_cause,  # type: ignore[arg-type]
                detail=_short_detail(f"the merged entries fail the file's check: {exc}"),
            )
            logger.error("%s: %s", path, failed.detail)
            written = _write_row(keep_root, failed, failure_of=path)
            raise JsonFileError(path, bad.kind, failed.detail, row_written=written) from exc
    if nothing_valid and (recover is Recovery.RESTORE or not kind.reset):
        # No valid copy and the file may not be reset: the live file stays where it is, nothing is written over it or kept aside.
        # The failure is an alarm-log row (throttled per kind and file, spec 6.1).
        unrecoverable = BrainAnomaly(
            timestamp=now,
            file=path.name,
            kind=anomaly_kind,  # type: ignore[arg-type]
            action="alarmed_unrecoverable",
            quarantine_path=None,
            likely_cause=likely_cause,  # type: ignore[arg-type]
            detail=detail,
        )
        unrecoverable = replace(unrecoverable, row_written=_write_row(keep_root, unrecoverable, failure_of=path))
        if recover is Recovery.RESTORE:
            raise JsonFileError(path, bad.kind, _short(bad.cause), row_written=unrecoverable.row_written) from bad.cause
        # A kind that is never reset (voice.md, voicecraft.md, spec 3.10): the default is used in memory, the file is left as
        # it is, and what the user is told or offered is the caller's (6.5). The app's log says so even where no row is written (spec 6.2: a site that
        # passes no persona folder has the log only). This is a producer of outcome "defaulted", with an I/O fault under DEFAULT.
        warn_throttled(
            logger,
            f"json_io:{path}:left_as_is",
            "%s: %s (%s); no valid copy, left as it is, the default is used in memory",
            path,
            bad.kind,
            detail,
            exc_info=False,
        )
        return JsonRead(default(), "defaulted", bad.kind, unrecoverable)  # type: ignore[arg-type]

    reset_data = reset_text = None
    if nothing_valid:
        # Build and strictly encode the default BEFORE anything is quarantined or written: a default holding a NaN
        # (or a factory that raises) leaves the directory exactly as it was. (A factory that raises, and a default holding a NaN,
        # are bugs of the caller: they propagate as they did before and write no alarm-log row; accepted edge, #838 6.1, P4.)
        reset_data = default()
        reset_text = kind.encode(reset_data)

    _expect_unchanged(path, sig)
    _seam("before_quarantine", path)
    _expect_unchanged(path, sig)
    quarantine: Path | None = None
    if keep_root is not None:
        try:
            quarantine = _quarantine_copy(path, keep_root, stamp)
        except (OSError, ValueError) as exc:  # a ValueError cannot follow the decision; it is reported, never escapes
            raise _io_fault(path, exc, keep_root) from exc
    _seam("inside_heal", path)
    # From here to the replace the live path still holds the corrupt file: a failure leaves it for the next heal.
    try:
        _seam("before_install", path)
        _expect_unchanged(path, sig)
        if merged is not None:
            data = merged_data
            kind.install(path, merged_text)  # no rotation of the backups
            action = "entries_left_out" if merged.left_out or (merged.maybe_missing and not merged.put_back) else "entries_put_back"
            outcome, detail_out = "restored", _entries_detail(path, merged, detail)
        elif nothing_valid:
            data = reset_data
            kind.install(path, reset_text)
            action, outcome, detail_out = "reset_to_default", "reset", detail
        else:
            data, action, detail_out = _install(path, chosen_bak, chosen_fallback, kind, detail)
            outcome = "restored"
    except OSError as exc:
        raise _io_fault(path, exc, keep_root) from exc
    # corrupt backups last, best effort, each only if it is unchanged, and only when a persona folder holds them (with none
    # they stay where they are): moved into the kept-aside folder by one atomic rename, so whatever sits at the backup's name
    # at that moment (a writer may rotate a new backup in without the heal lock) is kept whole, never deleted.
    for corrupt, csig in walked_corrupt if keep_root is not None else ():
        try:
            _seam("before_quarantine_backup", corrupt)
            _expect_unchanged(corrupt, csig)
            _move_aside(corrupt, keep_root, stamp)
        except _ChangedError:
            logger.warning("backup %s changed during the heal; left alone", corrupt)
        except (OSError, ValueError):
            # Accepted edge (#838 6.1, P4): the repair itself is done and its row is written below; a corrupt backup that stays where it
            # is gets this warning only, no I/O-fault row.
            logger.warning("could not move corrupt backup %s aside", corrupt, exc_info=without_messages())
    kept_as = None if quarantine is None else quarantine.relative_to(keep_root).as_posix()
    anomaly = BrainAnomaly(
        timestamp=now,
        file=path.name,
        kind=anomaly_kind,  # type: ignore[arg-type]
        action=action,  # type: ignore[arg-type]
        quarantine_path=kept_as,
        likely_cause=likely_cause,  # type: ignore[arg-type]
        detail=detail_out,
    )
    # With no persona folder this line is the whole report (6.2), so it says what 6.1 asks of a row.
    said = detail_out if keep_root is None else detail
    logger.warning(
        "%s: %s (%s); %s%s", path, bad.kind, said, action, "" if kept_as is None else f", kept aside as {kept_as}"
    )
    # One alarm-log row per repair, after the repair is done (spec 6.1); not throttled. Appended inside the heal lock: the append takes
    # only the log's own lock, and nothing that holds that lock takes a heal lock, so the order is one way.
    anomaly = replace(anomaly, row_written=_write_row(keep_root, anomaly))
    if kind.shape is not None and keep_root is not None:
        question_notice.tell_repaired(keep_root, path, merged, quarantine)
    return JsonRead(data, outcome, bad.kind, anomaly)  # type: ignore[arg-type]


def _restore_missing(
    path, default, recover, kind: _Kind, fallbacks, *, persona_dir: Path | None = None, dry: _Dry | None = None
) -> JsonRead | None:
    """RESTORE only: the file is absent; install a valid backup or fallback if there is one (for a file with declared entries,
    the merge of its backups when the newest readable one is damaged), else None. A dry run takes no lock and installs
    nothing: it gets what would be put back. So does any read at a link whose target is gone (B75): nothing is written over the
    link, and the private key counts as one that is there and cannot be read (``JsonFileError`` kind ``io``).

    Nothing is damaged here, so nothing is kept aside; the restore is still a repair, so 5.1's root order runs once, after the
    no-backup exit and before the heal lock and any install (B5Q1): a file under neither the persona folder nor the data home is
    refused (``JsonFileError`` kind ``io``, the file left missing, the backup untouched, as for a damaged file). ``persona_dir``,
    when it holds the file, makes the restore a row of that persona's alarm log, and is passed on to the re-read."""
    linked = question_notice.link_gone(path, persona_dir)
    if linked and kind.private_key:
        raise _io_fault(path, OSError("a link to a place that is not there"), _row_root(path, persona_dir))
    write = dry is None and not linked  # the heal lock makes a sidecar, so it is taken only to write
    candidates = [*(() if kind.private_key else _backups(path)), *fallbacks]
    if not any(c.exists() for c in candidates):
        return None  # nothing to restore from; do not create a sidecar (or directories) for a first run
    decision = keep_aside_decision(path, persona_dir)
    if decision is KeepAside.NOT_REPAIRED:
        _refuse_not_repaired(path, "missing, with a copy to restore from,")
    root = persona_dir if decision is KeepAside.PERSONA else None
    with _heal_guard(path) if write else nullcontext():
        result, retry = _restore_missing_locked(path, kind, fallbacks, root, write=write)
    if retry:  # outside the lock: the normal read path may need it
        return _read(path, default, recover, kind, fallbacks, waited=True, persona_dir=persona_dir, dry=dry)
    return result


def _restore_missing_locked(
    path, kind: _Kind, fallbacks, keep_root: Path | None = None, *, write: bool = True
) -> tuple[JsonRead | None, bool]:
    """With the heal sidecar held: (restored result or None, whether to read again). Never takes the lock. ``keep_root`` is the
    persona folder whose alarm log gets the row of the restore (None: no row). ``write`` False (a dry run or a link whose target
    is gone, no lock held): nothing is written, the result is what a restore would give."""
    if write and os.path.lexists(path):  # without a write a link is no file put back: looking again would not end
        return None, True  # someone put it back while we waited for the lock
    chosen_bak, chosen_fallback, _walked = _pick(path, kind, fallbacks)
    # A file with declared entries whose newest readable backup is itself damaged is merged from the backups, as for a live file
    # of which nothing reads (#838 3.15): None when that backup is healthy, and it is then installed whole.
    merged = None if kind.shape is None else entry_repair.repair(None, _backup_bytes(path), kind.shape)
    if merged is None and chosen_bak is None and chosen_fallback is None:
        return None, False
    try:
        if write:
            _expect_absent(path)
        if merged is None:
            data, action, detail = _install(path, chosen_bak, chosen_fallback, kind, "live file missing", write=write)
        else:
            try:  # the merged file passes the file's whole check before it is written (#838 3.15)
                text = kind.encode(merged.data)
                data = kind.check(text.encode("utf-8"))
            except (BadContentError, ValueError, TypeError) as exc:  # a fault in the code: nothing is written
                logger.error("%s: the merged entries fail the file's check: %s", path, _short_detail(exc))
                raise JsonFileError(path, "schema", _short(exc)) from exc
            if write:
                kind.install(path, text)
            action = "entries_left_out" if merged.left_out else "entries_put_back"
            detail = _entries_detail(path, merged, "live file missing")
    except _ChangedError:
        return None, True
    except OSError as exc:
        raise _io_fault(path, exc, keep_root) from exc
    if not write:
        return JsonRead(data, "restored", "missing"), False
    anomaly = BrainAnomaly(
        timestamp=datetime.now(UTC),
        file=path.name,
        kind="key_invalid" if kind.private_key else "json_parse_error",
        action=action,  # type: ignore[arg-type]
        quarantine_path=None,
        likely_cause="unknown",
        detail=detail,
    )
    logger.warning("%s was missing; %s", path, action)
    anomaly = replace(anomaly, row_written=_write_row(keep_root, anomaly))
    return JsonRead(data, "restored", "missing", anomaly), False


def _short_detail(exc: object) -> str:
    return str(exc)[:_DETAIL]


def system_error(exc: object, named: Path | str | None = None) -> object:
    """A system error without its file's name, for a row or words that name the file themselves: Python's text quotes the name, with
    its backslashes doubled on Windows. With ``named``, only an error about that one file loses the name; one about another file (a
    backup, a temp, a rename's two) keeps it, so the row or words still say which file failed. Anything else comes back as it is."""
    if not isinstance(exc, OSError) or exc.filename is None:
        return exc
    if named is not None and (exc.filename2 is not None or str(exc.filename) != str(named)):
        return exc
    return OSError(exc.errno, exc.strerror, None, getattr(exc, "winerror", None))


def report_damaged_at_save(path: Path, bad: BadContentError, persona_dir: Path | None, kept: Path | None) -> None:
    """Report a damaged current file that the shared save found before it rotated it (#838 7.1): the app-log warning and,
    when the file was set aside (``kept``), one row of the persona's alarm log. Called after the save published."""
    kept_as = None if kept is None else kept.relative_to(persona_dir).as_posix()
    _report(
        path,
        bad.kind,
        bad.cause,
        "the save rotated it into the first backup" if kept_as is None else f"kept aside as {kept_as} before the save",
    )
    if kept is None:
        return
    _write_row(
        persona_dir,
        BrainAnomaly(
            timestamp=datetime.now(UTC),
            file=path.name,
            kind=anomaly_kind_for(bad.kind),  # type: ignore[arg-type]
            action="kept_aside",
            quarantine_path=kept_as,
            likely_cause=_classify_cause(kept),  # type: ignore[arg-type]
            detail=_short_detail(bad.cause),
        ),
    )


def _classify_cause(path: Path) -> str:
    """Heuristic: hand-edit vs disk vs unknown.

    user_edit: mtime within 60s, size < 100KB, content starts with { or [.
    Otherwise unknown. (No specific disk-error heuristic in v1.)
    """
    try:
        st = path.stat()
        if time.time() - st.st_mtime < 60 and st.st_size < 100_000:
            head = path.read_bytes()[:1]
            if head and head[:1] in (b"{", b"["):
                return "user_edit"
    except OSError:
        pass
    return "unknown"


# --------------------------------------------------------------------------------------------------
# Whole-file write
# --------------------------------------------------------------------------------------------------


def write_json(
    path: Path,
    data: Any,
    *,
    backups: int = 0,
    indent: int | None = 2,
    sort_keys: bool = False,
    encode_default: Callable[[Any], Any] | None = None,
    fsync: bool = True,
    mode: int | None = None,
    verify: bool = False,
    if_missing: bool = False,
    on_error: Literal["raise", "log"] = "raise",
    nonfinite: Nonfinite = "raise",
    persona_dir: Path | str | None = None,
    keep_no_copy: Callable[[], bool] | None = None,
) -> bool:
    """Atomically write ``data`` as JSON. True if written, False if skipped or (``on_error="log"``) failed.

    Serialization happens first and strictly (no NaN, no silent ``str()``), so a payload that cannot be
    encoded touches nothing. ``backups=N`` keeps ``.bak1..N`` (0 keeps none); a file with a backup chain
    is saved under the heal sidecar so a save cannot land inside a heal. ``mode`` is applied when the new
    file is created and to every backup. ``verify=True`` re-reads the result and restores ``.bak1`` if it
    is not what was written (never raises). ``if_missing=True`` creates the file only if it does not exist
    (False if it does). ``on_error="log"`` turns an ``OSError`` into a throttled warning and False.
    ``nonfinite="null"`` writes NaN/Infinity as null instead of raising (for a best-effort writer whose
    payload can carry a computed float); the default raises ValueError before anything is touched.
    ``persona_dir`` and ``keep_no_copy`` go to the check of the current file before the rotation
    (``atomic_write.save_with_backup_text``, #838 7.1): pass the persona folder for every file that keeps a chain.
    """
    text = (
        _dumps(
            data, indent=indent, sort_keys=sort_keys, encode_default=encode_default, nonfinite=nonfinite
        )
        + "\n"
    )
    return _save_text(
        _as_path(path), text, backups, fsync, mode, verify, if_missing, on_error, "json", persona_dir, keep_no_copy
    )


def _save_text(
    path: Path,
    text: str,
    backups: int,
    fsync: bool,
    mode: int | None,
    verify: bool,
    if_missing: bool,
    on_error: str,
    content: FileContent,
    persona_dir: Path | str | None,
    keep_no_copy: Callable[[], bool] | None = None,
) -> bool:
    guarded = (backups > 0 or if_missing) and _SAVE_TAKES_HEAL_LOCK
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with _heal_guard(path) if guarded else nullcontext(False):
            if if_missing and os.path.lexists(path):
                return False
            save_with_backup_text(
                path,
                text,
                max(backups, 1),
                keep_backups=backups > 0,
                mode=mode,
                fsync=fsync,
                newline="\n",
                persona_dir=persona_dir,
                content=content,
                keep_no_copy=keep_no_copy,
            )
            if not verify:
                return True
            # Verify under the same lock as the save: no module writer can land between them.
            try:
                st = stat_path(path)
                after = st.key if st is not None else None
            except OSError:
                after = None
            _seam("after_save", path)
            return _verify(path, text, backups > 0, after)
    except OSError as exc:
        if on_error == "raise":
            raise
        _report(path, "write", exc, "write skipped")
        return False


def _verify(path: Path, text: str, has_backups: bool, after_save) -> bool:
    """Did our write land intact? Restore ``.bak1`` only if the file is damaged in place or unreadable.

    A different file that replaced ours after the save (a new signature: another saver that takes no heal
    sidecar) is a newer save, not damage: it is left alone and the write counts as done.
    """
    expected = text.encode("utf-8")
    try:
        if path.read_bytes() == expected:
            return True
        try:
            st = stat_path(path)
            now = st.key if st is not None else None
        except OSError:
            now = None
        if after_save is not None and now is not None and now != after_save:
            logger.warning("%s was replaced after it was saved; leaving the newer file alone", path)
            return True
        problem = "content differs from what was written"
    except OSError as exc:
        problem = f"unreadable ({_short(exc)})"
    logger.error("verify-after-write failed for %s: %s", path, problem)
    bak1 = _backups(path)[0]
    if has_backups and bak1.exists():
        try:
            save_with_backup_text(
                path, bak1.read_bytes().decode("utf-8"), keep_backups=False, newline="\n"
            )
            logger.error("restored %s from %s", path, bak1.name)
        except (OSError, UnicodeDecodeError) as exc:  # no traceback: see _report (#1049)
            logger.error("could not restore %s from %s (%s)", path, bak1.name, _short(exc))
    return False


# --------------------------------------------------------------------------------------------------
# JSONL
# --------------------------------------------------------------------------------------------------

_JSONL_IO_ERRORS = (OSError, EOFError, gzip.BadGzipFile, zlib.error)


def encode_jsonl(
    records: dict | Iterable[dict],
    *,
    encode_default: Callable[[Any], Any] | None = None,
    nonfinite: Nonfinite = "raise",
) -> bytes:
    """The one JSONL encoder: one ASCII line per dict, ``\\n`` terminated. Raises before anything is written.

    A record that is not a dict is a TypeError, a NaN a ValueError, an unencodable value a TypeError
    (unless ``encode_default`` handles it). ``nonfinite="null"`` writes NaN/Infinity as null instead.
    """
    rows = [records] if isinstance(records, dict) else list(records)
    out = []
    for rec in rows:
        if not isinstance(rec, dict):
            raise TypeError(f"a JSONL record must be a dict, got {type(rec).__name__}")
        out.append(
            _dumps(rec, indent=None, sort_keys=False, encode_default=encode_default, nonfinite=nonfinite)
            + "\n"
        )
    return "".join(out).encode("ascii" if _ENSURE_ASCII else "utf-8")


def _check_jsonl_recover(recover: Recovery) -> None:
    if recover not in (Recovery.DEFAULT, Recovery.RAISE):
        raise ValueError(f"JSONL reads take Recovery.DEFAULT or Recovery.RAISE, not {recover!r}")


def parse_jsonl(
    data: bytes | str, *, source: Path | str = "<memory>", strict: bool = False
) -> Iterator[dict]:
    """Parse JSONL text or bytes already read: the one place bad lines are skipped (or, strict, raised); a line the JSON parser cannot load stops the read."""
    raw = data.encode("utf-8", "surrogateescape") if isinstance(data, str) else data
    src = _as_path(source)
    try:
        yield from _stream(io.BytesIO(raw), src, strict)
    except _StrictLineError as exc:
        raise JsonFileError(exc.path, "line", exc.reason, exc.line) from exc


def _stream(binary, source: Path, strict: bool, window: bool = False) -> Iterator[dict]:
    wrapper = io.TextIOWrapper(binary, encoding="utf-8-sig", errors="surrogateescape", newline="\n")
    try:
        yield from _parse_lines(wrapper, source, strict=strict, window=window)
    except JsonlLineError as exc:
        raise _StrictLineError(source, exc.reason, exc.line) from exc
    finally:
        wrapper.detach()


class _StrictLineError(Exception):
    """Internal carrier so a strict-line failure is not mistaken for an I/O failure by the readers' handlers."""

    def __init__(self, path: Path, reason: str, line: int) -> None:
        super().__init__(reason)
        self.path, self.reason, self.line = path, reason, line


def iter_jsonl(
    path: Path, *, strict: bool = False, recover: Recovery = Recovery.DEFAULT, persona_dir: Path | str | None = None
) -> Iterator[dict]:
    """Yield the dict records of a JSONL file (``.gz`` by suffix), skipping bad lines with a warning.

    A missing file yields nothing. ``strict=True`` raises ``JsonFileError(kind="line")`` on the first bad
    line (after yielding the good ones before it); a line the JSON parser cannot load (an integer past the digit limit, nesting too deep) stops the read with ``UnloadableJsonlLineError`` (#646) in either mode. An I/O failure (including a truncated gz) ends the
    iteration with a throttled warning (DEFAULT) or raises ``JsonFileError(kind="io")`` (RAISE).

    ``persona_dir`` is the persona folder that holds the file: an I/O failure is then also a row of its alarm log (spec 6.1,
    3.12). Without it, or for the alarm log itself, no row is written. The same holds for the other JSONL readers that take it.
    """
    path = _as_path(path)
    _check_jsonl_recover(recover)
    try:
        opener = gzip.open(path, "rb") if path.suffix == ".gz" else open(path, "rb")
    except FileNotFoundError:
        return
    except _JSONL_IO_ERRORS as exc:
        yield from _io_stop(path, exc, recover, persona_dir)
        return
    try:
        with opener as fh:
            yield from _stream(fh, path, strict)
    except _StrictLineError as exc:
        raise JsonFileError(exc.path, "line", exc.reason, exc.line) from exc
    except _JSONL_IO_ERRORS as exc:
        yield from _io_stop(path, exc, recover, persona_dir)


def _jsonl_row_root(path: Path, exc: BaseException, persona_dir: Path | str | None) -> Path | None:
    """:func:`_row_root` for a JSONL read that stopped, with two exceptions that write no row: a gzip stream that does not
    decompress is damage, not an I/O fault (spec 2.2), and the alarm log itself (and its rotated copies) is read by code that
    holds its lock, which the row's append takes again."""
    if persona_dir is None or isinstance(exc, (gzip.BadGzipFile, EOFError, zlib.error)):
        return None
    if path.name.startswith(dev_constants.HEARTBEAT_LOG_NAME.removesuffix("jsonl")):
        return None
    return _row_root(path, _as_path(persona_dir))


def _io_stop(path: Path, exc: BaseException, recover: Recovery, persona_dir: Path | str | None = None) -> Iterator[dict]:
    # also notes the path, which a later look reads once more (spec 2.3; a damaged gzip stream reads and is dropped)
    fault = _io_fault(path, exc, _jsonl_row_root(path, exc, persona_dir))
    if recover is Recovery.RAISE:
        raise fault from exc
    _report(path, "io", exc, "stopped reading; returning what was read")
    return
    yield  # pragma: no cover - makes this a generator


def read_jsonl(
    path: Path, *, strict: bool = False, recover: Recovery = Recovery.DEFAULT, persona_dir: Path | str | None = None
) -> list[dict]:
    return list(iter_jsonl(path, strict=strict, recover=recover, persona_dir=persona_dir))


def iter_jsonl_raw(
    path: Path,
    *,
    strict: bool = False,
    recover: Recovery = Recovery.DEFAULT,
    bad_lines: bool = False,
    gzip_stream: bool | None = None,
    persona_dir: Path | str | None = None,
) -> Iterator[tuple[str, dict | None]]:
    """Like :func:`iter_jsonl` but yields ``(line_text, record)``: the line without its terminator, exactly as read.

    ``gzip_stream`` decides whether the file is a gzip stream: None (the default) by the ``.gz`` suffix as everywhere in this module,
    True or False for a file whose name does not say (a ``<archive>.jsonl.gz.bak1`` backup copy is gzip, #838 9.1).

    For a caller that re-writes the lines it read and must not re-serialise them (log rotation) or that must
    still see a line it cannot parse (``recall_diagnostics._prune`` removes it). Blank lines are never yielded.
    With ``bad_lines=True`` a line that cannot be used (malformed, invalid UTF-8, not an object) is yielded as
    ``(text, None)`` after its usual warning (at most once per file per 6 hours, #838 4.3); otherwise it is only skipped. ``strict`` and ``recover`` behave
    as in :func:`iter_jsonl`, except for a line the JSON parser cannot load: this reader skips it (strict: ``JsonFileError``).
    """
    path = _as_path(path)
    _check_jsonl_recover(recover)
    is_gzip = path.suffix == ".gz" if gzip_stream is None else gzip_stream
    try:
        opener = gzip.open(path, "rb") if is_gzip else open(path, "rb")
    except FileNotFoundError:
        return
    except _JSONL_IO_ERRORS as exc:
        yield from _io_stop(path, exc, recover, persona_dir)  # type: ignore[misc]
        return
    try:
        with opener as fh:
            yield from _stream_raw(fh, path, strict, bad_lines)
    except _StrictLineError as exc:
        raise JsonFileError(exc.path, "line", exc.reason, exc.line) from exc
    except _JSONL_IO_ERRORS as exc:
        yield from _io_stop(path, exc, recover, persona_dir)  # type: ignore[misc]


def _stream_raw(
    binary, source: Path, strict: bool, bad_lines: bool, *, start_line: int | None = None
) -> Iterator[tuple[Any, Any]]:
    """The one loop that streams a JSONL file line by line, for :func:`iter_jsonl_raw` and :func:`read_jsonl_from`.

    Default mode yields ``(line_text, record)`` as :func:`iter_jsonl_raw` documents. With ``start_line`` (the positions mode of
    :func:`read_jsonl_from`) it yields ``(line_number, verdict)`` for every complete line: ``verdict`` is None for a line at or
    before ``start_line`` (skipped without being parsed), else the line's :func:`classify_line` verdict, whose ``kind`` and
    ``data`` are both None for a blank line, so a blank line is counted. A last line with no newline yet (torn) ends the stream
    uncounted. Nothing is logged and ``strict`` does not apply in this mode: the caller decides what a bad line is worth.
    """
    wrapper = io.TextIOWrapper(binary, encoding="utf-8-sig", errors="surrogateescape", newline="\n")
    try:
        for line_index, raw in enumerate(wrapper, start=1):
            if start_line is not None:
                if not raw.endswith("\n"):
                    return
                yield line_index, (None if line_index <= start_line else classify_line(raw))
                continue
            verdict = classify_line(raw)
            if verdict.kind is None:
                if verdict.data is not None:
                    yield verdict.text, verdict.data
                continue
            reason = verdict.reason or ""
            if strict:
                raise _StrictLineError(source, reason, line_index)
            shown = (
                verdict.text.encode("utf-8", "surrogateescape").decode("utf-8", "replace")
                if verdict.kind == "utf8"
                else verdict.text
            )
            # [#838 s14 E8] at most once per file per 6 hours (spec 4.3), under the key `_parse_lines` shares, so one file warns once
            # however it is read; the pass moves the line aside at the next maintenance run.
            warn_throttled(
                logger,
                f"jsonl:{source}:bad_line",
                "skipping malformed jsonl line %d in %s: %s | content: %r",
                line_index, source, reason, shown[:_PREVIEW],
                exc_info=False,
            )
            if bad_lines:
                yield verdict.text, None
    finally:
        if not binary.closed:  # an abandoned iterator can be closed after the caller's `with` closed the file
            wrapper.detach()


def split_jsonl(raw: bytes, source: Path) -> list[tuple[str, dict | None]]:
    """``(line_text, record)`` for every line of JSONL bytes already in hand, as ``iter_jsonl_raw(bad_lines=True)`` yields a file's
    (a bad line, a line the parser cannot load included, has record None; blank lines are left out). ``source`` names the file in
    the bad-line warning."""
    return list(_stream_raw(io.BytesIO(raw), source, False, True))


def _damaged_lines_name(path: Path) -> str:
    """The name of a log's kept-aside lines file (spec 4.1): ``<stem>.damaged.jsonl`` for ``<stem>.jsonl``, and
    ``<file>.damaged.jsonl`` for a rotated ``<stem>.jsonl.N`` (so ``x.jsonl.2`` gives ``x.jsonl.2.damaged.jsonl``)."""
    name = path.name
    stem = name[: -len(".jsonl")] if name.endswith(".jsonl") else name
    return f"{stem}.damaged.jsonl"


def keep_lines_aside(
    path: Path | str,
    persona_dir: Path | str,
    lines: Sequence[tuple[int, str]],
    *,
    damaged_name: str | None = None,
) -> None:
    """Keep the damaged lines of the JSONL file ``path`` aside, before the caller changes anything (#838 spec 4.1, step 1).

    ``lines`` are ``(position, text)`` pairs as the caller counted them (``text`` as ``iter_jsonl_raw(bad_lines=True)`` yields it,
    so its bytes are ``text.encode("utf-8", "surrogateescape")``); nothing is done for none. Each line becomes one record of the #470
    shape (``kept_at``, ``from`` = the file's name, ``line``, ``raw``, ``raw_b64``) appended, in one call and under one stamp, to ONE
    file in ``<persona_dir>/damaged_files/<stamp>/<the file's folder relative to the persona folder>/<name>``, where ``<name>`` is
    ``damaged_name`` or, by default, ``<stem>.damaged.jsonl`` (``<file>.damaged.jsonl`` for a rotated ``<stem>.jsonl.N``).

    Order (spec 5.1, build answer B3Q3): ``keep_aside_decision`` first; a path is asked for only on ``PERSONA``. A file the persona
    folder does not hold cannot be kept aside, so the call raises ``JsonFileError`` kind ``io`` through the
    heal's own refusal, ``_refuse_not_repaired`` (one app-log warning, no row), before it makes a folder. A failure to make the folders or to append
    raises ``JsonFileError`` kind ``io`` (an ``OSError``) with one throttled failure row of the persona's alarm log (6.1), and the
    caller, which has changed nothing yet, stops. On success one repair row (kind ``json_parse_error``, action ``kept_aside``) is
    written, never raising into the keep-aside. The rewrite of the file from its good lines (4.1, step 2) is the caller's.

    Accepted edges, each also in the commit message:
    - [#838 s13 E1] a crash or a failed write between this append and the caller's next write leaves the damaged line in its file,
      and the next call keeps it aside again, into the file of its own stamp folder: one more folder, file, lock sidecar and row per
      tick until the fault clears (an accepted duplicate, 4.1; the alarm fires at six rows, the reaper deletes the folders at 14 days).
    - [#838 s13 E2] the alarm counts a keep-aside through ONE row per call, not one stamp per line, and through the source file's
      own name and kind ``json_parse_error``, not ``damaged_queue_lines`` (6.3): six torn lines in one claim are one row.
    - [#838 s13 E3] the repair row and the failure row never undo or block the keep-aside; the row's append is inside the caller's
      lock and can wait on a rotation of the alarm log, which holds that log's lock.
    - [#838 s13 E4] a file the persona folder does not hold is refused, fail closed, because a line step has no restore or reset to
      fall back on (B3Q3's builder note leaves what a caller does to the builder). No caller reaches it today; a persona folder
      spelled in another case on a case-insensitive volume would answer ``NONE`` (5.1's accepted persona-side edge) and a caller
      would then raise where the old code kept the line.
    - [#838 s13 E5] the stamp folder is per call, so a claim that finds damage in both its files makes two folders.
    - [#838 s13 E7] an acknowledgement of the source file silences it for the whole alarm window: the alarm skips an acknowledged
      file, where its check of the old root file counted only the stamps after the acknowledgement (6.3 makes the rows the count).
    - [#838 s13 E8] the lines sit in a stamp folder that the 14-day reaper deletes whole (5.3); the old root file kept them forever.
    - [#838 s13 E9] the kept-aside file's ``.lock`` sidecar sits beside it in the stamp folder.
    """
    if not lines:
        return
    path = _as_path(path)
    persona_dir = _as_path(persona_dir)
    decision = keep_aside_decision(path, persona_dir)
    if decision is KeepAside.NOT_REPAIRED:
        _refuse_not_repaired(path, "a file with damaged lines")
    if decision is KeepAside.NONE:  # under the data home but not in the persona folder passed: the same refusal, said so
        _refuse_not_repaired(path, "a file with damaged lines", "not inside the persona folder it was given")
    now = datetime.now(UTC)
    stamp = _filename_safe_timestamp(now)
    try:
        # one `try` for the records, the folders and the append: a folder that cannot be made is an I/O fault with a row too, and a
        # ValueError (a text that cannot be encoded, a path the decision should have refused) is reported, never escapes
        records = []
        for position, text in lines:
            raw = text.encode("utf-8", "surrogateescape")
            records.append(
                {
                    "kept_at": now.isoformat(),
                    "from": path.name,
                    "line": position,
                    "raw": raw.decode("utf-8", "replace"),
                    "raw_b64": base64.b64encode(raw).decode("ascii"),
                }
            )
        target = kept_aside_path(persona_dir, path.with_name(damaged_name or _damaged_lines_name(path)), stamp)
        append_jsonl(target, records, nonfinite="null")
    except (OSError, ValueError) as exc:
        raise _io_fault(path, exc, persona_dir) from exc
    kept_as = target.relative_to(persona_dir).as_posix()
    positions = ", ".join(str(position) for position, _ in lines)
    _write_row(
        persona_dir,
        BrainAnomaly(
            timestamp=now,
            file=path.name,
            kind="json_parse_error",
            action="kept_aside",
            quarantine_path=kept_as,
            likely_cause="unknown",
            detail=_short_detail(
                f"{len(lines)} damaged {'line' if len(lines) == 1 else 'lines'} kept aside (positions {positions})"
            ),
        ),
    )
    logger.warning("%s: %d damaged line(s) kept aside in %s (positions %s)", path, len(lines), kept_as, positions)


def read_keeping_damaged(
    path: Path | str, persona_dir: Path | str, *, damaged_name: str | None = None
) -> tuple[list[dict], bool]:
    """Read a queue-shaped JSONL file; an I/O fault raises. A damaged line is KEPT ASIDE, not skipped (#470, moved here by #838 4.1).

    A plain read skips a damaged line, and a caller that then rewrites the file without it would lose the line, the only copy of a
    claimed entry. Here each damaged line is kept aside with :func:`keep_lines_aside` (its raw bytes base64-encoded, plus the file it
    came from, its position among the non-blank lines and a time) BEFORE this returns, so before the caller changes anything; if
    that fails the read raises and nothing has changed. Returns the good entries and whether any line was damaged: a file whose
    only content was damaged lines must still be emptied by the caller once they are kept aside, or every tick would keep the same
    lines aside again. A clean or missing file keeps nothing aside and makes no folder and no row. ``damaged_name`` is
    :func:`keep_lines_aside`'s. The caller's rewrite (the pending queue's own, the JSONL pass's under #838 4.1 step 2) is not here.
    """
    path = _as_path(path)
    entries: list[dict] = []
    damaged: list[tuple[int, str]] = []
    lines = iter_jsonl_raw(path, recover=Recovery.RAISE, bad_lines=True, persona_dir=persona_dir)
    for position, (text, record) in enumerate(lines, start=1):
        if record is None:
            damaged.append((position, text))
        else:
            entries.append(record)
    keep_lines_aside(path, persona_dir, damaged, damaged_name=damaged_name)
    return entries, bool(damaged)


class JsonlRecord(NamedTuple):
    """One complete line of a JSONL file as :func:`read_jsonl_from` read it.

    ``line`` is the 1-based line number. A usable line has ``data`` (the object) and no ``reason``; a bad line has no
    ``data`` and a ``reason`` (``malformed JSON (...)``, ``not a JSON object (...)`` or ``invalid UTF-8 (...)``) that carries
    none of the line's content. ``text`` is the content, set for a bad line only (None for a usable one), as
    :func:`iter_jsonl_raw` yields a bad line: ``text.encode("utf-8", "surrogateescape")`` is the line's bytes, which a caller
    that keeps the line aside (:func:`keep_lines_aside`) needs and the reason must not carry.
    """

    line: int
    data: dict | None
    reason: str | None
    text: str | None = None


class JsonlRead(NamedTuple):
    """What :func:`read_jsonl_from` found: the records after the start line, and ``end_line``, the number of complete lines."""

    records: list[JsonlRecord]
    end_line: int


def read_jsonl_from(path: Path | str, start_line: int = 0) -> JsonlRead:
    """Read a JSONL file from a line position: skip the first ``start_line`` complete lines, return the rest.

    A caller that has consumed a file up to line N passes ``start_line=N`` and gets the lines after it, each with its
    1-based line number, a bad line (malformed JSON, not an object, invalid UTF-8, a NUL or zero-filled line) as a record with
    no ``data`` and a ``reason``, and ``end_line``: the number of complete lines in the file, the position to pass next time.
    A blank line counts as a line and gives no record. A last line with no newline yet (a torn write) is not returned and not
    counted, so it is read whole once it is complete; if a crash left it torn and the next ``append_jsonl`` wrote a newline
    before its own record, it is then a complete, bad line. A missing file gives no records and ``end_line`` 0; a
    ``start_line`` past the end gives no records and the true ``end_line``. Nothing is logged: the caller decides what a bad
    line is worth. The file is streamed line by line (a ``.gz`` file is not decompressed): the lines skipped and the file itself cost no memory beyond the longest line (the returned records grow with the lines after
    ``start_line``), and the read is one pass over the file, so a log that is drained after each read holds only the lines since the last drain. It is opened through
    ``file_ops.open_read`` (a Windows sharing violation is retried briefly); any other ``OSError`` is raised.
    """
    if start_line < 0:
        raise ValueError(f"start_line must not be negative, got {start_line}")
    try:
        fh = open_read(path)
    except FileNotFoundError:
        return JsonlRead([], 0)
    records: list[JsonlRecord] = []
    end_line = 0
    with fh:
        for number, verdict in _stream_raw(fh, _as_path(path), False, False, start_line=start_line):
            end_line = number
            if verdict is None:
                continue
            if verdict.kind is not None:
                records.append(JsonlRecord(number, None, verdict.reason, verdict.text))
            elif verdict.data is not None:
                records.append(JsonlRecord(number, verdict.data, None))
    return JsonlRead(records, end_line)


def read_jsonl_tail(
    path: Path, n: int, *, strict: bool = False, recover: Recovery = Recovery.DEFAULT, persona_dir: Path | str | None = None
) -> list[dict]:
    """The records on the last ``n`` non-blank lines, read backwards in byte chunks (bounded I/O).

    Blank lines do not count toward ``n``. The window is cut on a newline *byte* before any decoding, so a
    multi-byte character split by a chunk boundary costs only the dropped partial first line, and a bad
    byte is skipped with a warning (or, ``strict=True``, raises) rather than turned into U+FFFD. The scan is
    linear in the bytes read, even for one very long line.

    A ``.gz`` path cannot be read backwards: it is streamed through :func:`iter_jsonl` and the last ``n``
    *records* (after bad lines are skipped) are returned.

    A plain file is parsed as a window of the last lines. A line the JSON parser cannot load then stops the read with an
    ``UnloadableJsonlLineError`` whose ``line`` is None (a file line would need a count of the whole file, which this reader
    exists to avoid) and whose ``reason`` names the line's position in the window. A strict-mode ``JsonFileError(kind="line")``
    carries that window position as its ``line``.
    """
    path = _as_path(path)
    _check_jsonl_recover(recover)
    if n <= 0:
        return []
    if path.suffix == ".gz":
        return list(deque(iter_jsonl(path, strict=strict, recover=recover, persona_dir=persona_dir), maxlen=n))
    try:
        lines = _tail_lines(path, n)
    except FileNotFoundError:
        return []
    except _JSONL_IO_ERRORS as exc:
        fault = _io_fault(path, exc, _jsonl_row_root(path, exc, persona_dir))
        if recover is Recovery.RAISE:
            raise fault from exc
        _report(path, "io", exc, "returning no records")
        return []
    try:
        return list(_stream(io.BytesIO(b"\n".join(lines)), path, strict, window=True))
    except _StrictLineError as exc:
        raise JsonFileError(exc.path, "line", exc.reason, exc.line) from exc


def _lines_backwards(f) -> Iterator[bytes]:
    """The non-blank lines of an open binary file as bytes (CR stripped), last line first: the one chunked backward loop.

    Reads ``_TAIL_CHUNK``-byte chunks from the end and yields each line as soon as its start is in hand, so a caller that
    stops early reads no further back. Each byte is looked at once (a line longer than a chunk is not re-scanned). The
    first line of the file has its byte-order mark removed."""
    remaining = f.seek(0, os.SEEK_END)
    head: deque[bytes] = deque()  # pieces of the partial line at the left edge of what has been read
    while remaining > 0:
        size = min(_TAIL_CHUNK, remaining)
        remaining -= size
        f.seek(remaining)
        chunk = f.read(size)
        if b"\n" not in chunk:
            head.appendleft(chunk)  # the partial line extends further left; do not re-scan it
            continue
        parts = chunk.split(b"\n")
        tail_line = parts[-1] + b"".join(head)  # the newline before it makes it complete
        head = deque([parts[0]])
        for line in [tail_line, *parts[-2:0:-1]]:  # rightmost complete line first
            if line.strip():
                yield line.rstrip(b"\r")
    first = b"".join(head)  # the first line of the file
    if first.startswith(_BOM):
        first = first[len(_BOM) :]
    if first.strip():
        yield first.rstrip(b"\r")


def _tail_lines(path: Path, n: int) -> list[bytes]:
    """The last ``n`` non-blank lines as bytes (CR stripped), in file order."""
    with open(path, "rb") as f:
        return list(islice(_lines_backwards(f), n))[::-1]


def iter_jsonl_reversed(path: Path | str, *, persona_dir: Path | str | None = None) -> Generator[dict, None, None]:
    """Yield the dict records of a ``.jsonl`` file from its last line back to its first, reading only as far back as the caller goes.

    For a reader that wants the newest row of some kind and stops there (``buffer.last_user_turn_ts``): the file is read in
    ``_TAIL_CHUNK``-byte chunks from its end, and stopping the iteration (or ``close()``) closes the file. Each line is judged by
    :func:`classify_line` like every other JSONL reader. A bad line (invalid UTF-8, malformed JSON, a line the parser cannot load,
    not an object) is SKIPPED and the read goes on backwards, with one throttled warning per file (logger of this module) that names
    the file and the line's position counted in non-blank lines from the end. Skipping is for read-only callers: the readers that
    stop at an unloadable line (:func:`iter_jsonl`, :func:`read_jsonl_tail`) do it so a caller that rewrites or deletes what it
    read does not lose data (#646). A missing file yields nothing; an I/O error warns (throttled) and yields nothing, as
    :func:`iter_jsonl` does. A ``.gz`` path raises ``ValueError`` (a compressed file cannot be read backwards), at the call.
    """
    path = _as_path(path)
    if path.suffix == ".gz":
        raise ValueError(f"iter_jsonl_reversed cannot read a compressed file backwards: {path}")
    return _reversed_rows(path, persona_dir)


def _reversed_rows(path: Path, persona_dir: Path | str | None) -> Generator[dict, None, None]:
    try:
        with open(path, "rb") as fh:
            for position, raw in enumerate(_lines_backwards(fh), start=1):
                verdict = classify_line(raw.decode("utf-8", "surrogateescape"))
                if verdict.kind is not None:
                    warn_throttled(
                        logger,
                        f"json_io:{path}:reversed_line",
                        "skipping bad jsonl line %d from the end in %s: %s",
                        position, path, verdict.reason or "",
                        exc_info=False,
                    )
                elif verdict.data is not None:
                    yield verdict.data
    except FileNotFoundError:
        return
    except _JSONL_IO_ERRORS as exc:
        yield from _io_stop(path, exc, Recovery.DEFAULT, persona_dir)


def _payload(records, nonfinite: Nonfinite = "raise") -> bytes:
    """Encoded records: pass ``encode_jsonl`` output through (it must end a line), encode anything else."""
    if isinstance(records, (bytes, bytearray)):
        payload = bytes(records)
        if payload and not payload.endswith(b"\n"):
            raise ValueError(
                "encoded JSONL bytes must end with a newline (a half line would fuse with the next record)"
            )
        return payload
    return encode_jsonl(records, nonfinite=nonfinite)


def _tail_is_torn(fh) -> bool:
    fh.seek(0, os.SEEK_END)
    size = fh.tell()
    if size == 0:
        return False
    fh.seek(size - 1)
    return fh.read(1) != b"\n"


def append_jsonl(
    path: Path,
    records: dict | Iterable[dict] | bytes,
    *,
    lock: Literal["block", "try", "held"] = "block",
    fsync: bool = True,
    on_error: Literal["raise", "log"] = "raise",
    nonfinite: Nonfinite = "raise",
) -> int | None:
    """Append dict records as JSONL in ONE write; return the record bytes written, or None if nothing was.

    ``records`` is a dict, an iterable of dicts, or the bytes ``encode_jsonl`` returned. Everything is encoded
    before the file is touched. Under the lock, if the file is non-empty and does not end in a newline (a torn
    tail, #434) the same write begins with a newline, so only the torn record is lost. ``lock``: "block" waits
    for ``file_lock(path)``; "try" returns None if it is busy; "held" takes no lock (the caller holds it). Under
    "block" a filesystem that refuses the lock degrades to unlocked with a warning. Under "try" it cannot:
    ``file_lock(blocking=False)`` reports every flock error as busy, so a refusing filesystem reads as busy
    and the record is not written (the caller, like the recall path, buffers on None). ``on_error="log"`` turns
    an OSError into a throttled warning and None. ``nonfinite`` applies only when ``records`` are dicts;
    pre-encoded bytes are written as given (encode them with ``encode_jsonl(..., nonfinite=...)``).

    An unclean machine stop can leave a just-appended record as NUL bytes (#618), so appends are fsynced unless
    the caller passes ``fsync=False`` with a ``# fsync off:`` comment giving the reason.
    """
    payload = _payload(records, nonfinite)
    return _append_payload(_as_path(path), payload, lock=lock, fsync=fsync, on_error=on_error)


def append_text(
    path: Path,
    text: str,
    *,
    lock: Literal["block", "try", "held"] = "block",
    fsync: bool = True,
    on_error: Literal["raise", "log"] = "raise",
) -> int | None:
    """Append ``text`` (encoded as UTF-8) to a text file in ONE write; return the bytes written, or None if nothing was.

    The text counterpart of :func:`append_jsonl`, for append-only files that are not JSONL (the CLI crash log) (#781).
    Same lock, torn-tail newline, fsync and ``on_error`` rules: an unclean machine stop can
    leave a just-appended block as NUL bytes (#618), so appends are fsynced unless the caller passes ``fsync=False``
    with a ``# fsync off:`` comment giving the reason.
    """
    return _append_payload(_as_path(path), text.encode("utf-8"), lock=lock, fsync=fsync, on_error=on_error)


def _append_payload(
    path: Path,
    payload: bytes,
    *,
    lock: Literal["block", "try", "held"],
    fsync: bool,
    on_error: Literal["raise", "log"],
) -> int | None:
    """The one append path behind :func:`append_jsonl` and :func:`append_text` (lock, torn tail, fsync, errors)."""
    if lock not in ("block", "try", "held"):
        raise ValueError(f"lock must be 'block', 'try' or 'held', not {lock!r}")
    if not payload:
        return 0
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        stack = ExitStack()
        acquired = True
        if lock != "held":
            try:
                acquired = stack.enter_context(file_lock(path, blocking=(lock == "block")))
            except OSError as exc:
                warn_throttled(
                    logger,
                    f"json_io:{path}:lock",
                    "could not take the lock for %s (%s); continuing without it",
                    path,
                    _short(exc),
                    exc_message=False,
                )
                acquired = True
        with stack:
            if not acquired:
                return None
            opened = partial(
                retry_transient,
                lambda: open(path, "ab+"),  # append: ok -- the shared append accessor itself (#781)
                windows_only=True,
            )
            try:
                fh = opened()
            except PermissionError:
                # Still dropped (#1022): another account's log, a Windows access list, a lock on macOS, a full or
                # read-only disk, a log held past the retries, and without a file lock the slower of two appends.
                if not give_owner_access(path):
                    raise
                logger.warning("%s could not be opened for appending, so its owner was given the right to write it", path)
                fh = opened()
            with fh:
                prefix = b""
                if _tail_is_torn(fh):
                    prefix = b"\n"
                    logger.warning(
                        "%s ended in a torn record (no newline); starting a new line before appending",
                        path,
                    )
                _seam("between_check_and_write", path)
                fh.write(prefix + payload)
                fh.flush()
                if fsync:
                    os.fsync(fh.fileno())
    except OSError as exc:
        if on_error == "raise":
            raise
        _report(path, "append", exc, "record dropped")
        return None
    return len(payload)


def write_jsonl(
    path: Path,
    records: dict | Iterable[dict] | bytes,
    *,
    backups: int = 0,
    fsync: bool = True,
    mode: int | None = None,
    on_error: Literal["raise", "log"] = "raise",
    nonfinite: Nonfinite = "raise",
    persona_dir: Path | str | None = None,
) -> bool:
    """Atomically replace a JSONL file with ``records`` (same writer as :func:`write_json`; ``persona_dir`` as there)."""
    payload = _payload(records, nonfinite)
    return _save_text(
        _as_path(path), payload.decode("utf-8"), backups, fsync, mode, False, False, on_error, "jsonl", persona_dir
    )


def write_jsonl_bytes(path: Path, data: bytes, *, fsync: bool = True, mode: int | None = None) -> None:
    """Atomically replace a JSONL file with ``data``, written exactly as given: bytes that need not be valid UTF-8.

    For a caller that rewrites a file's lines as :func:`iter_jsonl_raw` read them (a line it could not parse, kept in place):
    that text re-encoded with ``"utf-8", "surrogateescape"`` is the original bytes, which :func:`write_jsonl` would refuse
    (it decodes its payload as UTF-8). ``data`` must end with a newline (a half line would fuse with the next record). The
    replace is atomic and, with ``fsync``, durable; a failure raises ``OSError`` and leaves the file as it was. No backup chain.
    Data that does not end with a newline raises ``ValueError`` before anything is written. ``mode`` is the permission bits the
    new file is created with (a caller replacing a file keeps the old file's bits by passing them); None leaves the default.
    """
    save_bytes_atomic(_as_path(path), _payload(data), fsync=fsync, mode=mode)


def rewrite_jsonl_lines(path: Path | str, lines: Iterable[str]) -> bool:
    """Replace a JSONL file with ``lines`` (text as :func:`iter_jsonl_raw` yields it), each followed by a newline; True if written.

    The one rewrite of a log from the lines a caller kept (#838 4.1 step 2: the JSONL pass, and the emotion engine's change-log
    repair, 4.6): ``text.encode("utf-8", "surrogateescape")`` is the original bytes, so a line the caller could not parse is
    written back as it was. The file keeps its permission bits. A file that is gone gives False and is NOT created (a deleted
    file is not brought back by a repair); no lines give an empty file. A line that holds a newline raises ``ValueError`` before
    anything is written (it would split into two lines). A failed write raises ``OSError`` and leaves the file as it was
    (:func:`write_jsonl_bytes`). The caller holds whatever lock keeps writers of the file out for the whole of its read and
    this rewrite.
    """
    path = _as_path(path)
    data = jsonl_lines_bytes(lines)
    st = stat_path(path)
    if st is None:
        return False
    write_jsonl_bytes(path, data, mode=st.mode)
    return True


def jsonl_lines_bytes(lines: Iterable[str]) -> bytes:
    """``lines`` (text as :func:`iter_jsonl_raw` yields it) as the bytes of a JSONL file, each followed by a newline:
    ``encode("utf-8", "surrogateescape")`` gives back the original bytes. A line that holds a newline raises ``ValueError``."""
    body = []
    for line in lines:
        if "\n" in line:
            raise ValueError("a line to write holds a newline")
        body.append(line + "\n")
    return "".join(body).encode("utf-8", "surrogateescape")
