"""Ops-tier tunables: the install's settings file, ``$KINDLED_HOME/tunables.toml``.

Spec: the 2026-07-04 ops-tunables design (reshaped in #529), never committed and lost (#797).

Call sites register their key at import time and read at call time:

    _MY_TIMEOUT: float = tunables.register("area.my_timeout_seconds", 60.0, description="Seconds to wait for it.")
    ...
    timeout = tunables.get_tunable("area.my_timeout_seconds", _MY_TIMEOUT)

The file holds ONE flat entry per registered setting, its value pre-filled with the shipped default and the default shown as a
comment above it (the setting's one-line description, then ``# default: <value>``). It is the single source: reads and
writes go to the value. A person edits the value by hand; the app edits it in place (``set_values``) and never touches a
comment, a blank line, an entry it does not know or the file's line endings. All TOML reading and writing goes through
``brain.utils.toml_io``.

At every bridge boot ``sync_file`` adds the entries a new version registered and moves a value that still equals the
RECORDED default (the comment above it) onto the new default, because the user never changed it. A value the user changed
is left alone. Each bridge start also keeps one copy, ``tunables.toml.bak1``, of a file that parses (#838 7.6); a value of the
wrong type is not copied over a good one. Because a
setting equal to the shipped default follows later default changes, nobody can pin the current
default by typing it (owner-decided, E7). Entries this process does not register are never removed (a module that registers
lazily, or only in another entry point, would lose its user's value); only an explicit retired-key rule deletes.

An unreadable file (syntax error, duplicate key, not UTF-8), or one with no settings in it while the startup copy has some
or is there and cannot be read (``_read_file``), is LEFT ALONE: no writer, no pass and no migration changes it; only
``repair_from_copy``, which the user's yes runs, does. The reader uses every setting it can still read, takes a damaged one from
the startup copy, else from its default, and a notice (``tunables.notice.json``) names the failing line and column so the user
can fix that line. A value of the wrong type is taken from the copy or the default in the same way, in a file that parses too,
and has its own notice (#838 10.1). The notice of a file that cannot be read or is damaged also holds the state of
the window's question whether to repair it (``"state"``, the question notice's own states; #838 6.5). Ops tier ONLY.
Physiology (forgetting, emotion, salience, cadences) is fenced by the user-surface principle and must not gain keys here, with
ONE named exception: ``chat.idle_lull_seconds`` (below, ``CHAT_IDLE_LULL_SECONDS``),
the single ops-timing key that gates every background/cadence caller via
``is_chat_idle`` (brain/bridge/cli_throttle.py). No other ops-timing key
may be registered here (S51/I7/C27).
Fail-open throughout: this module never raises into a turn.
"""

from __future__ import annotations

import logging
import math
import threading
from collections.abc import Callable
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from brain import dev_constants, paths
from brain.health import question_notice
from brain.health.json_io import read_json, write_json
from brain.utils import toml_io
from brain.utils.atomic_write import copy_checked
from brain.utils.damaged_files import link_aside, until_words
from brain.utils.file_lock import LockTimeoutError, file_lock, locked_within
from brain.utils.file_ops import delete_file, is_link, stat_path
from brain.utils.log_throttle import warn_throttled, without_messages
from brain.utils.time import _filename_safe_timestamp

logger = logging.getLogger(__name__)

FILE_NAME = "tunables.toml"  # also what the window's answer file names it (#838 6.5)
_NOTICE_FILE_NAME = "tunables.notice.json"
_NO_SETTINGS = "the file has no settings in it"  # the window's notice tells this case by it (tunablesNotice.ts)

_lock = threading.Lock()
_registry: dict[str, Any] = {}
_descriptions: dict[str, str] = {}
#: (the file's readable settings, the startup copy's, whether the file is damaged)
_values_cache: tuple[dict[str, Any], dict[str, Any], bool] = ({}, {}, False)
# What the cached values were read from: (st_mtime_ns, st_size, st_ino) of the file and of its startup copy, and how many
# settings are registered (which lines of a damaged file count depends on the names). Writes replace a file by rename, so the
# inode changes on every write and two writes inside one coarse timestamp tick are still told apart.
_cache_sig: tuple[Any, ...] | None = None
_io_noted_sig: tuple[int, int, int] | None = None
_logged_sig: tuple[int, int, int] | None = None
_warned_keys: set[str] = set()

# Test seam: called inside the locked window of a read-modify-write accessor, just before it writes. Tests inject the
# competing write here (deterministic interleaving). None in production.
_LOCKED_WINDOW_HOOK: Callable[[], None] | None = None

_HEADER = (
    "# Settings for this install. Safe to edit by hand.\n"
    '# The comments above each setting say what it does and show its shipped default ("# default: ...").'
    " Change the value to change the setting.\n"
    "# A setting you have not changed follows the shipped default when a new version changes it; a setting you have changed\n"
    "# is left alone. Keep one setting per line, outside any [section]. Comments you add are kept: put them above a setting's\n"
    "# description or after its value.\n"
    '# Do not edit the description and "# default:" lines above each setting: the app keeps them up to date, and the\n'
    '# "# default:" line is how a setting you changed is told from one you did not.\n'
)
_DEFAULT_PREFIX = "default:"


class TunablesWriteError(OSError):
    """``tunables.toml`` could not be changed: unreadable, an entry the editor will not touch, unwritable, or the lock wait expired.

    Nothing was written. The text names the file and, for a file that does not parse, the failing line and column. A writer
    never repairs or resets the file: the user's text is never lost to a settings write.
    """


def _file_path() -> Path:
    return paths.get_home() / FILE_NAME


def register(key: str, default: Any, description: str = "") -> Any:
    """Record (key, default) and its one-line description in the registry; return default unchanged.

    The description is what a person reads above the setting in ``tunables.toml``. It lives in a parallel dict so the
    ``_registry`` key -> default shape stays as it was.
    """
    with _lock:
        _registry[key] = default
        if description:
            _descriptions[key] = description
    return default


# The ONE ops-timing key this module's docstring fence allows (S47/S51/S68/C27):
# the chat-idle lull duration. Read in exactly one place —
# brain/bridge/cli_throttle.py's private `_lull_seconds()`, called only from
# `is_chat_idle` (C4(b)) — never re-exported or read elsewhere.
CHAT_IDLE_LULL_SECONDS: float = register(
    "chat.idle_lull_seconds", 600.0,
    description="Seconds of quiet after your last message before the kindled starts background work.",
)


def _resolve(values: dict[str, Any], copy: dict[str, Any], damaged: bool, key: str, default: Any) -> tuple[Any, str]:
    """The one rule for what a setting reads as: ``(value, "file" | "copy" | "default")`` (#838 10.1).

    The file's value when it is of the right type. A damaged setting (one with a wrong value, or one a file that does not
    parse no longer gives) takes the startup copy's, else the default; one that a parsing file does not have is its default.
    """
    if key in values and _type_ok(default, values[key]):
        return values[key], "file"
    if (key in values or damaged) and key in copy and _type_ok(default, copy[key]):
        return copy[key], "copy"
    return default, "default"


def get_tunable(key: str, default: Any) -> Any:
    """Return the setting in use for *key*: the file's value, or what :func:`_resolve` gives in its place."""
    with _lock:
        _registry.setdefault(key, default)
        values, copy, damaged = _load_values_locked()
    value, source = _resolve(values, copy, damaged, key, default)
    if key in values and source != "file":
        _warn_key(key, default, values[key], source)
    if source == "default":
        return default
    if isinstance(default, float) and isinstance(value, int):
        return float(value)
    if isinstance(default, tuple) and isinstance(value, list):
        return tuple(value)  # TOML has arrays, not tuples: an untouched key reads as the code default's own type
    return value


def positive_or_default(key: str, value: Any, default: Any, largest: float | None = None) -> Any:
    """Return *value* (what ``get_tunable`` returned for *key*) when it is an int or a float that is finite and above 0, else *default*.

    For a setting that is a duration or a size cap: ``get_tunable`` checks the type only, so a hand-edited ``0``, a
    negative number, ``nan`` or ``inf`` reaches the code (a loop that never waits, an upload cap that refuses everything).
    *largest*, when a reader has one, is the biggest value it can use (inclusive, for example the longest wait the platform
    allows); a value above it is rejected the same way, not clamped. Without it any finite number above 0 is kept, so a reader
    whose consumer has a limit passes it. A rejected value (a bool or a non-number too, for a direct caller) is logged once
    per key and value, naming both and the limit.
    *default* is the setting's registered default, which the caller passes the same way it passes it to ``get_tunable``.
    Only the readers that need it call this; ``register`` takes no bounds.
    """
    if (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and value > 0
        and (not isinstance(value, float) or math.isfinite(value))
        and (largest is None or value <= largest)
    ):
        return value
    try:
        shown = repr(value)
    except Exception:  # an object whose repr raises, or an int too long to print: reading a setting never raises
        shown = f"<{type(value).__name__}>"
    seen = f"{key}={shown}:not-positive-finite"
    with _lock:
        first = seen not in _warned_keys
        _warned_keys.add(seen)
    if first:
        logger.warning(
            "tunables: value %r=%s is not a finite number above 0%s; using the default %r",
            key, shown, "" if largest is None else f" and at most {largest!r}", default,
        )
    return default


def get_raw(key: str) -> Any:
    """The raw value for *key* exactly as the file holds it (any type), or None when the file has none.

    No type guard and no default: for a caller that must tell the user what text is in the file (a model setting that
    fails its grammar). From a file that does not parse, a setting that no longer reads is the startup copy's.
    """
    with _lock:
        values, copy, damaged = _load_values_locked()
    return values[key] if key in values else copy.get(key) if damaged else None


def reading() -> dict[str, tuple[Any, str]]:
    """Every registered setting as ``(value in use, "file" | "copy" | "default")``."""
    with _lock:
        values, copy, damaged = _load_values_locked()
        registry = dict(_registry)
    return {key: _resolve(values, copy, damaged, key, default) for key, default in registry.items()}


def registered_keys() -> frozenset[str]:
    """The keys registered in THIS process so far (a CLI process knows only the modules it imported; the bridge imports all)."""
    with _lock:
        return frozenset(_registry)


def _type_ok(default: Any, value: Any) -> bool:
    # bool is an int subclass — check it first and strictly, both directions.
    if isinstance(default, bool):
        return isinstance(value, bool)
    if isinstance(value, bool):
        return False
    if isinstance(default, float):
        return isinstance(value, (int, float))
    if isinstance(default, int):
        return isinstance(value, int)
    if isinstance(default, str):
        return isinstance(value, str)
    if isinstance(default, (list, tuple)):
        return isinstance(value, (list, tuple))
    return True


def _warn_key(key: str, default: Any, value: Any, source: str) -> None:
    with _lock:
        if key in _warned_keys:
            return
        _warned_keys.add(key)
    logger.warning(
        "tunables: value %r=%r has wrong type (expected %s); ignored, the %s is used",
        key, value, type(default).__name__, "start-up copy's value" if source == "copy" else "default",
    )


def _is_table(data: dict[str, Any], name: str) -> bool:
    """Is the setting ``name`` a table in the parsed file (``"a.b" = {}``, ``{z=1}``, a ``[a.b]`` header)?"""
    if isinstance(data.get(name), dict):
        return True
    node: Any = data
    for part in name.split("."):
        if not isinstance(node, dict) or part not in node:
            return False
        node = node[part]
    return isinstance(node, dict)


def _file_values(data: dict[str, Any], registry: dict[str, Any]) -> dict[str, Any]:
    """A parsed file's values as dotted keys, a registered name that is a table among them as ``{}`` (a wrong value)."""
    values = toml_io.flatten_toml(data)
    values.update({name: {} for name in registry if name not in values and _is_table(data, name)})
    return values


def _wrong(values: dict[str, Any], registry: dict[str, Any]) -> list[str]:
    return sorted(name for name, default in registry.items() if name in values and not _type_ok(default, values[name]))


def _copy_path(path: Path) -> Path:
    return path.with_name(f"{path.name}.bak1")


def _copy_values(path: Path) -> dict[str, Any]:
    """The startup copy's values, none when there is no copy that reads."""
    return toml_io.flatten_toml(toml_io.read_toml_result(_copy_path(path)).data)


def _read_file(path: Path) -> toml_io.TomlRead:
    """The settings file as read. One that gives no setting, while its startup copy gives one or is there and cannot be read,
    counts as "damaged": it is not filled and not copied over the copy (#838 B112)."""
    res = toml_io.read_toml_result(path)
    if res.outcome not in ("ok", "empty") or toml_io.flatten_toml(res.data):
        return res
    copy = toml_io.read_toml_result(_copy_path(path))
    if copy.outcome == "io" or toml_io.flatten_toml(copy.data):
        return replace(res, outcome="damaged", kind="damaged", reason=_NO_SETTINGS)
    return res


def _settings_of(path: Path, res: toml_io.TomlRead, registry: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any], bool]:
    """``(the settings the file gives, the startup copy's, whether the file is damaged)``."""
    copy = _copy_values(path)
    if res.outcome == "damaged":
        return toml_io.read_lines(res.raw, registry, set(copy)), copy, True
    return _file_values(res.data, registry), copy, False


def _unreadable_text(path: Path, res: toml_io.TomlRead) -> str:
    """Plain words for a file that could not be read: the file, the line and column, the reason, and that it was left alone."""
    if res.reason == _NO_SETTINGS:
        return f"{path} has no settings in it; it was left as it is"
    if res.line is not None:
        where = f"line {res.line}" + (f", column {res.column}" if res.column is not None else "")
        return f"{path} could not be read at {where} ({res.reason}); it was left as it is"
    return f"{path} could not be read ({res.reason}); it was left as it is"


def _stat_sig(path: Path) -> tuple[int, int, int] | None:
    try:
        found = stat_path(path)
    except OSError:
        return None
    return None if found is None else found.key


def _load_values_locked() -> tuple[dict[str, Any], dict[str, Any], bool]:
    """``_settings_of`` the file, read again only when it or its startup copy changes (mtime_ns, size or inode)."""
    global _values_cache, _cache_sig, _io_noted_sig, _logged_sig
    path = _file_path()
    file_sig = _stat_sig(path)
    if file_sig is None:
        _values_cache, _cache_sig = ({}, {}, False), None
        return _values_cache
    sig = (file_sig, _stat_sig(_copy_path(path)), len(_registry))
    if sig == _cache_sig:
        return _values_cache
    # A malformed file gives the settings that still read: the module logs it, fail-open by design. It, and a wrong value, are
    # also persisted as a notice (once per file change), so a hand edit that breaks the file while the bridge runs is not
    # silently ignored until the next restart (#462). The runtime never repairs or rewrites the file.
    res = _read_file(path)
    if res.outcome == "io":
        # A read that failed on the filesystem (for example a Windows replace in flight) says nothing about the content:
        # keep the previous values in force and do NOT cache the failure, so the next call reads the file again.
        if _io_noted_sig != file_sig:
            _io_noted_sig = file_sig
            _note_problem(path, res, dict(_registry))
        return _values_cache
    if res.outcome == "damaged" and _logged_sig != file_sig:
        _logged_sig = file_sig
        _log_unreadable(path, res)
    _note_problem(path, res, dict(_registry))
    _values_cache, _cache_sig = _settings_of(path, res, _registry), sig  # cache a CONTENT failure too, until a file changes
    if res.reason == _NO_SETTINGS and not _values_cache[1]:
        _cache_sig = None  # the copy could not be read, and a change of its permissions would not change the signature
    return _values_cache


def file_mtime() -> float | None:
    """The settings file's modification time (epoch seconds), or None when it does not exist."""
    try:
        return _file_path().stat().st_mtime
    except OSError:
        return None


def _reset_values_cache() -> None:
    """Forget the cached values and the per-file-change log flags but keep the registry and ``_warned_keys`` (only ``_reset_for_tests`` clears those)."""
    global _values_cache, _cache_sig, _io_noted_sig, _logged_sig
    with _lock:
        _values_cache, _cache_sig, _io_noted_sig, _logged_sig = ({}, {}, False), None, None, None


def _reset_for_tests() -> None:
    with _lock:
        _registry.clear()
        _descriptions.clear()
        _warned_keys.clear()
    _reset_values_cache()


def _notice_path() -> Path:
    return _file_path().with_name(_NOTICE_FILE_NAME)


def _write_marker(record: dict[str, Any]) -> None:
    """Persist the notice beside tunables.toml, best effort: a failure is logged and NEVER stops the boot pass."""
    path = _notice_path()
    outcome = record.pop("outcome", "")  # how the caller's read went: the file is not read again for it
    try:
        with file_lock(path):
            if record["kind"] == "unreadable":  # a rewrite keeps where the question stands (#838 6.5)
                previous = _read_marker()
                was = previous.get("state") if previous is not None and previous["kind"] == "unreadable" else None
                record = {**record, "state": _question_state(was, outcome)}
            write_json(path, record, indent=2, fsync=False, nonfinite="null")
    except OSError:  # json-io: ok -- #838 6.5: the notice is not written and the app log says so; a later read tries again
        # the filesystem (a lock or a write): telling the user must never break bridge startup
        logger.warning(
            "tunables: could not write the notice file %s; the app will not be told about the unreadable tunables.toml",
            path, exc_info=True,
        )


def _log_unreadable(path: Path, res: toml_io.TomlRead) -> None:
    where = ""
    if res.line is not None:
        where = f" at line {res.line}" + (f", column {res.column}" if res.column is not None else "")
    used = (
        "; the settings that can still be read are in use, the others come from the start-up copy or are the defaults"
        if res.outcome == "damaged"
        else ""
    )
    logger.warning("tunables: %s could not be read%s (%s)%s; the file was left as it is", path, where, res.reason, used)


def _problem(path: Path, res: toml_io.TomlRead, registry: dict[str, Any]) -> dict[str, Any] | None:
    """What the notice says about the file as read: it cannot be read, or it holds values of the wrong type; else None."""
    values, copy, damaged = _settings_of(path, res, registry)
    if res.outcome == "ok":
        wrong = _wrong(values, registry)
        if not wrong:
            return None
        record: dict[str, Any] = {"kind": "wrong_type", "settings": wrong}
    elif res.outcome in ("damaged", "io"):
        record = {"kind": "unreadable", "line": res.line, "column": res.column, "reason": res.reason}
    else:
        return None
    record["from_copy"] = sorted(
        name for name, default in registry.items() if _resolve(values, copy, damaged, name, default)[1] == "copy"
    )
    return record


def _note_problem(path: Path, res: toml_io.TomlRead, registry: dict[str, Any]) -> None:
    """Persist the file's notice for every bridge, once per file change (best effort); one with nothing left to say goes,
    so that the window, which reads the notice and not the file, stops asking. A dry run writes nothing (#838 3.6)."""
    if question_notice.dry_running():
        return
    try:
        record = _problem(path, res, registry)
        if record is None:
            _drop_inactive_marker()
            return
        record["mtime_ns"] = path.stat().st_mtime_ns
        marker = _read_marker()
        if marker is not None and all(marker.get(key) == value for key, value in record.items()):
            return  # already recorded for this very file state
        _write_marker({**record, "at": datetime.now(UTC).isoformat(), "outcome": res.outcome})
    except (OSError, RecursionError):  # RecursionError: tables nested too deep to walk
        logger.warning("tunables: could not record the notice about %s", path, exc_info=without_messages())


def _read_marker() -> dict[str, Any] | None:
    marker = read_json(_notice_path(), default=dict, expect=dict)
    if not isinstance(marker.get("kind"), str):
        return None
    return marker


def _still_wrong(marker: dict[str, Any]) -> list[str]:
    """The settings of a ``wrong_type`` marker that the file still holds a wrong value for."""
    res = _read_file(_file_path())
    if res.outcome != "ok":
        return []
    # A copy taken without _lock: a caller may hold the notice file's lock, and _lock's holder waits for that one.
    registry = dict(_registry)
    values = _file_values(res.data, registry)
    wrong = _wrong(values, registry)
    # A name this process has not registered (a command line process knows few) cannot be judged, so it is not dropped.
    return [name for name in marker.get("settings", []) if name in wrong or (name not in registry and name in values)]


def _marker_is_active(marker: dict[str, Any]) -> bool:
    """Is the user still unaware of / not done with what the marker says?

    The ``unreadable`` and ``wrong_type`` kinds are acted on. A ``wrong_type`` notice lasts while the file holds one of its
    values. An ``unreadable`` one ends as soon as ``_read_file`` finds the file fine: a content failure
    ends when the file is fixed, and a transient I/O failure (a Windows replace in flight, a momentary permission problem)
    ends at the next successful read even though the file's mtime never changed, because it said nothing about the content.
    A marker written by an older version (kinds ``reset`` and ``restored``, which described a JSON file the app no longer
    reads) is inactive and is removed at boot.
    """
    if marker["kind"] == "wrong_type":
        return bool(_still_wrong(marker))
    if marker["kind"] != "unreadable":
        return False
    path = _file_path()
    try:
        path.stat()
    except OSError:
        return True
    return _read_file(path).outcome not in ("ok", "empty")


def current_notice() -> dict[str, Any] | None:
    """The persisted notice about tunables.toml, or None. Never records anything and never raises (a damaged notice file is
    repaired, like any read).

    Called on every `/persona/state` poll by every bridge, so a fact recorded by whichever process found the file
    unreadable reaches the user whichever persona they are looking at. ``line`` and ``column`` are None when the parser gave none.
    ``settings`` are those that hold a wrong value (kind ``wrong_type``); ``from_copy`` those taken from the startup copy.
    """
    try:
        marker = _read_marker()
        if marker is None or not _marker_is_active(marker):
            return None
        settings = _still_wrong(marker) if marker["kind"] == "wrong_type" else []
        from_copy = marker.get("from_copy", [])
        return {
            "kind": marker["kind"],
            "line": marker.get("line"),
            "column": marker.get("column"),
            "reason": marker.get("reason"),
            "settings": settings,
            "from_copy": [name for name in from_copy if name in settings] if settings else from_copy,
        }
    except Exception:  # noqa: BLE001 — the state endpoint must never fail on this
        warn_throttled(logger, "tunables:notice", "tunables: could not read the notice file; reporting none", exc_info=True)
        return None


def _drop_inactive_marker() -> None:
    """Delete the marker once it is inactive. Re-evaluated under the marker lock so a newer marker is never deleted."""
    try:
        marker = _read_marker()
        if marker is None or _marker_is_active(marker):
            return
        with file_lock(_notice_path()):
            marker = _read_marker()
            if marker is not None and not _marker_is_active(marker):
                _notice_path().unlink(missing_ok=True)
    except Exception:  # noqa: BLE001 — housekeeping must never break bridge startup
        logger.warning("tunables: could not clear the notice file", exc_info=True)


# ---------------------------------------------------------------------------------------------------------------
# The settings file's own question (#838 6.5): may a damaged file be repaired from the start-up copy?
# ---------------------------------------------------------------------------------------------------------------


def _question_state(was: str | None, outcome: str) -> str:
    """Where the question stands for a file that reads as ``outcome``, ``was`` being where it stood. A "no" stays. It is asked
    when a yes has something to do (the start-up copy reads; a file that cannot be read is no link), at once for a damaged
    file, and for one that cannot be read at the look after the first failed read."""
    if was == question_notice.NO:
        return question_notice.NO
    path = _file_path()
    askable = toml_io.read_toml_result(_copy_path(path)).outcome == "ok" and not (outcome == "io" and is_link(path))
    if askable and (outcome == "damaged" or was == question_notice.ASK):
        return question_notice.ASK
    return question_notice.FOUND_ONCE


def _unreadable_marker() -> dict[str, Any] | None:
    marker = _read_marker()
    return marker if marker is not None and marker["kind"] == "unreadable" else None


def look_at_question(*, at_start: bool) -> None:
    """One look of a bridge: the notice of a problem that is gone, or of a file that is gone, leaves; one that stays is asked
    about (the second look), a "no" only again at a start (``at_start``)."""
    _drop_inactive_marker()
    if _unreadable_marker() is None:
        return
    with file_lock(_notice_path()):
        marker = _unreadable_marker()
        if marker is None or (marker.get("state") == question_notice.NO and not at_start):
            return
        outcome = _read_file(_file_path()).outcome
        if outcome == "missing":
            delete_file(_notice_path())
        elif outcome in ("damaged", "io"):
            state = _question_state(question_notice.ASK, outcome)
            if state != marker.get("state"):
                write_json(_notice_path(), {**marker, "state": state}, indent=2, fsync=False, nonfinite="null")


def question_open() -> bool:
    """Is the window asking about the settings file?"""
    marker = _unreadable_marker()
    return marker is not None and marker.get("state") == question_notice.ASK


def refuse_question() -> None:
    """A "no": the question is not asked again before the next start. The notice and its line stay."""
    with file_lock(_notice_path()):
        marker = _unreadable_marker()
        if marker is not None:
            write_json(_notice_path(), {**marker, "state": question_notice.NO}, indent=2, fsync=False, nonfinite="null")


def by_hand_words() -> str:
    """The sentence a message after a yes that did not work carries; none for a file with no settings in it (#838 B112)."""
    return "" if _read_file(_file_path()).reason == _NO_SETTINGS else " You can correct it by hand."


def repair_on_yes(persona_dir: Path) -> tuple[bool, str]:
    """A yes: run the repair. ``(settled, the words for the user)``; no words when the file reads again and is left alone."""
    report = repair_from_copy(persona_dir)
    if report["refused"] is not None:
        where = f" (the damage is at line {report['line']})" if report["line"] else ""
        by_hand = by_hand_words()
        again = "The app will ask again the next time it starts."
        if report.get("unexpected"):
            return False, f"Your settings file could not be repaired: {report['refused']}.{by_hand} {again}"
        words = f"The app could not repair your settings file{where}: {report['refused']}. The file was not changed.{by_hand}"
        if report["refused"] == "the repaired text did not read back correctly":
            words += f" {again}"
        return False, words
    if not report["changed"]:
        _drop_inactive_marker()
        return True, ""
    return True, _repair_words(report)


def _repair_words(report: dict[str, Any]) -> str:
    """What the repair did: each setting put back with its value, what became a comment, and the kept copy."""
    if report.get("whole"):
        said = ["the whole file was replaced by the last good copy"]
    else:
        said = [
            f"{name} is now {toml_io.dumps_value(value)} ({source})"
            for key, source in (("from_copy", "from the last good copy"), ("default", "the standard value"))
            for name, value in report.get(key, {}).items()
        ]
        said += [f"{name}: the other spelling of this name in the file is now used" for name in report.get("took_over", [])]
        if report.get("left_out"):
            said.append(f"left out: {', '.join(report['left_out'])}")
        if report.get("commented"):
            said.append(f"these lines were switched off: {', '.join(map(str, report['commented']))}")
    return (
        f"{_file_path()}: Your settings file was repaired: {'; '.join(said)}. Check these settings. The damaged file is kept "
        f"at {report['kept']}{until_words(report['kept'])}, then deleted."
    )


# ---------------------------------------------------------------------------------------------------------------
# The file's layout, the boot pass and the writer
# ---------------------------------------------------------------------------------------------------------------


def _equal(a: Any, b: Any) -> bool:
    """Typed equality with numeric leniency: ``600`` equals ``600.0``; a bool equals only a bool; a tuple equals a list elementwise."""
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return a == b or (isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b))
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_equal(x, y) for x, y in zip(a, b, strict=True))
    return type(a) is type(b) and a == b


def _default_comment(default: Any) -> str:
    return f"# {_DEFAULT_PREFIX} {toml_io.dumps_value(default)}"


def _description_lines(key: str, descriptions: dict[str, str]) -> list[str]:
    text = " ".join(descriptions.get(key, "").split())
    return [f"# {text}"] if text else []


def _recorded_default(run: list[str]) -> tuple[int | None, bool, Any]:
    """``(index of the "# default:" line in the comment run or None, whether its value parsed, the value)``."""
    for i in range(len(run) - 1, -1, -1):
        body = run[i].lstrip()[1:].strip()
        if body.startswith(_DEFAULT_PREFIX):
            text = body[len(_DEFAULT_PREFIX) :].strip()
            try:
                return i, True, toml_io.parse_toml("x = " + text)["x"]
            except toml_io.TomlFileError:
                return i, False, None
    return None, False, None


def _fresh_document() -> toml_io.TomlDocument:
    return toml_io.TomlDocument.from_bytes(_HEADER.encode("utf-8"))


def _registry_snapshot() -> tuple[dict[str, Any], dict[str, str]]:
    with _lock:
        return dict(_registry), dict(_descriptions)


def _looks_like_description(line: str) -> bool:
    """Could this comment line be a setting description the app wrote? One sentence: starts with a capital, ends with a period,
    at most 100 characters (the rules every registered description follows)."""
    body = line.lstrip()[1:].strip()
    return 0 < len(body) <= 100 and body[0].isupper() and body.endswith(".")


def _place_description(key: str, run: list[str], index: int | None, wanted: str) -> None:
    """Make ``wanted`` (the full comment line, ``# <text>``) the description directly above the entry's ``# default:`` line, in ``run`` (the comment lines above the
    entry, edited in place), without ever replacing a line the user wrote.

    Every entry carries its description directly above the default line, so the line there is the app's. The app replaces it
    only when it can tell it from a user's note: the line looks like a description and the line above it does not. In any
    other case the new description is inserted just above the default line and the existing lines stay. Comments the user
    typed above an entry, or between its description and its default, are therefore never the line that goes. An entry with
    no default line gets the description and then the default, so a note typed above it ends up above the description.
    """
    if any(line.strip() == wanted for line in run):
        return  # already there
    text = wanted
    if index is None:  # the default comment was just appended last: the description goes directly before it
        run.insert(len(run) - 1, text)
        return
    slot = index - 1
    if slot >= 0 and _looks_like_description(run[slot]) and not (slot >= 1 and _looks_like_description(run[slot - 1])):
        logger.info("tunables: %s: the description %r is replaced by the registered one", key, run[slot].lstrip()[1:].strip())
        run[slot] = text
    else:
        run.insert(index, text)


def _apply_sync(doc: toml_io.TomlDocument, registry: dict[str, Any], descriptions: dict[str, str]) -> dict[str, Any]:
    """Apply the boot-pass rules to ``doc`` in memory; return the values the pass intends to have changed or added.

    For each registered key, with ``D_new`` the code default, ``V`` the file's value and ``D_old`` the default recorded in the
    comment above it: an absent key is inserted with ``V := D_new``; ``V`` equal to ``D_old`` while ``D_new`` differs takes
    ``D_new`` (the user never touched it); a ``V`` that differs from ``D_old`` is kept, even a bad-typed one; a missing or
    unparsable ``D_old`` keeps ``V``. The recorded default is refreshed to ``D_new`` whenever it differs, and the registered
    description is kept directly above it (``_place_description``: written on the first pass, refreshed when it changes, never
    over a line the user wrote). Nothing else in the document changes, and an entry the editor cannot place (several lines,
    two spellings) is skipped with a log.
    """
    intended: dict[str, Any] = {}
    for key in sorted(registry):
        default = registry[key]
        try:
            comment = _default_comment(default)
        except toml_io.TomlFileError as exc:
            logger.warning("tunables: %s: the default cannot be written to the file (%s); skipped", key, exc.reason)
            continue
        state = doc.state(key)
        if state == "absent":
            if _is_table(toml_io.parse_toml(doc.text()), key):  # a wrong value: a second entry would repeat the key
                logger.warning("tunables: %s is a table in tunables.toml, so the boot pass leaves it as it is", key)
                continue
            doc.insert(key, default, [*_description_lines(key, descriptions), comment])
            intended[key] = default
            continue
        if state != "single":
            logger.warning(
                "tunables: %s is %s in tunables.toml, so the boot pass leaves it as it is",
                key, "written in two spellings" if state == "ambiguous" else "spread over several lines or in an inline table",
            )
            continue
        current = doc.values()[key]
        run = doc.comment_above(key)
        index, known, old_default = _recorded_default(run)
        if known and _equal(current, old_default) and not _equal(old_default, default):
            doc.set_value(key, default)
            intended[key] = default
        new_run = list(run)
        if not known or not _equal(old_default, default):
            if index is None:
                new_run.append(comment)
            else:
                new_run[index] = comment
        wanted = _description_lines(key, descriptions)
        if wanted:
            _place_description(key, new_run, index, wanted[0])
        if new_run != run:
            doc.set_comment_above(key, new_run)
    return intended


def _copy_at_startup(path: Path, res: toml_io.TomlRead, registry: dict[str, Any]) -> None:
    """Keep the file's one start-up copy, ``tunables.toml.bak1`` (#838 7.6), up to date with ``res``, the file as just read ``ok``.

    A value of the wrong type is not copied: the copy keeps the one it had, else the default, and is not renewed at all when
    that entry cannot be changed in place. Only a copy that reads back ``ok`` and holds a setting replaces the last one, and an
    unchanged file makes no new one. The caller holds the settings lock. A failure is logged and keeps the old copy.
    """
    # Known and accepted: a repair from this copy gives a damaged setting as it was at the last start; hand edits made to it
    # after that start are lost from the file, though not from the kept damaged file.
    copy = _copy_path(path)
    try:
        data = None
        wrong = _wrong(_file_values(res.data, registry), registry)
        if wrong:
            doc = toml_io.TomlDocument.from_bytes(res.raw, path)
            stuck = [name for name in wrong if doc.state(name) != "single"]
            if stuck:
                logger.warning("tunables: the start-up copy of %s is not renewed while %s is wrong", path, ", ".join(stuck))
                return
            before = _copy_values(path)
            for name in wrong:
                doc.set_value(name, _resolve({}, before, True, name, registry[name])[0])
            data = doc.to_bytes()
        if toml_io.read_toml_result(copy).raw == (res.raw if data is None else data):
            return
        if not copy_checked(path, copy, _reads_ok, data=data):
            logger.warning("tunables: the copy of %s did not read back; the earlier start-up copy stays", path)
    except OSError:  # json-io: ok -- #838 7.6: a copy that cannot be made keeps the earlier one, logged
        logger.warning("tunables: could not copy %s to %s; the earlier start-up copy stays", path, copy, exc_info=without_messages())


def _reads_ok(path: Path) -> bool:
    """A hand edit saved while the copy was made can leave it unparseable, or with no setting in it (#838 B112)."""
    res = toml_io.read_toml_result(path)
    return res.outcome == "ok" and bool(toml_io.flatten_toml(res.data))


def sync_file(*, startup_copy: bool = False) -> None:
    """The boot pass: create ``tunables.toml`` with every registered key, add new keys, move untouched values onto new defaults.

    Called at bridge boot and by ``brain.cli``. Fail-open: any error is logged and swallowed, boot must not break. The whole
    read-modify-write runs under the file's cross-process lock (the same one ``set_values`` takes), waiting at most
    ``dev_constants.SETTINGS_FILE_LOCK_WAIT_S``; if another process holds it that long the pass is skipped with a log line
    (nothing is written) and happens at the next start.

    A file that already holds exactly the result is not rewritten, so its mtime stays put: the rejected-model fallback
    (``brain.bridge.model_tier``) trusts a rejection record only while it is newer than this file, and a rewrite at every
    boot would un-trust every other running bridge's records each time one more bridge started.

    A damaged file (one that does not parse, or has no settings in it while the startup copy has some or is there and cannot
    be read) is NEVER repaired, reset or set aside (owner ruling E9): the pass records the ``unreadable`` notice (with the
    failing line and column for one that does not parse, AFTER the lock is released) and returns.

    ``startup_copy`` is the bridge's start: a file that reads ``ok`` is first copied to ``tunables.toml.bak1``, as it was found
    (:func:`_copy_at_startup`). The legacy-JSON fold, which also runs this pass, does not pass it.
    """
    path = _file_path()
    registry, descriptions = _registry_snapshot()
    try:
        with locked_within(path, dev_constants.SETTINGS_FILE_LOCK_WAIT_S):
            res = _read_file(path)
            if startup_copy and res.outcome == "ok":
                _copy_at_startup(path, res, registry)
            if res.outcome not in ("damaged", "io"):
                fresh = res.outcome != "ok"
                # A link whose target is gone is left as it is and the defaults are used (B75). The folds of old settings
                # wait there too (``set_values``, B84).
                if fresh and (not registry or question_notice.link_gone(path, None)):
                    return
                doc = _fresh_document() if fresh else toml_io.TomlDocument.from_bytes(res.raw, path)
                expected = {} if fresh else dict(doc.values())
                expected.update(_apply_sync(doc, registry, descriptions))
                if not fresh and doc.to_bytes() == res.raw:
                    logger.debug("tunables: %s already holds the current defaults; not rewritten", path)
                elif not doc.verify(expected):
                    logger.error("tunables: the boot pass would not read back as intended; %s was not changed", path)
                else:
                    if _LOCKED_WINDOW_HOOK is not None:
                        _LOCKED_WINDOW_HOOK()
                    # Known and accepted: a hand edit saved in an editor at the same instant this write replaces the
                    # file can lose that one edit (an editor does not take the settings lock). The file is never
                    # corrupted. The same holds for the write in set_values.
                    toml_io.write_toml_text(path, doc.to_bytes())
                    _reset_values_cache()
    except LockTimeoutError:  # json-io: ok -- 10.1 (settings reader: the file is left as it is, S8 names the line, S50 offers the copy)
        logger.warning(
            "tunables: another process held the lock on %s for %.1f s, so the settings file was not synced "
            "(it is synced at the next start)",
            path, dev_constants.SETTINGS_FILE_LOCK_WAIT_S,
        )
        return
    except Exception:  # noqa: BLE001 — never break bridge startup  # json-io: ok -- 10.1 (settings reader: left as it is)
        logger.exception("tunables: sync_file failed (ignored)")
        return
    if res.outcome in ("damaged", "io"):
        _log_unreadable(path, res)
    _note_problem(path, res, registry)
    _drop_inactive_marker()


def _default_lines_from_copy(data: bytes, copy: bytes, names: list[str]) -> bytes:
    """Put the copy's own ``# default:`` line over each value taken from it: that line is the app's, and without it a setting the
    user never changed would no longer follow a new default."""
    doc, cdoc = toml_io.TomlDocument.from_bytes(data), toml_io.TomlDocument.from_bytes(copy)
    doc.use_common_line_end()  # an added line takes the ending most lines have, as repair_toml's inserts do
    for name in names:
        theirs = cdoc.comment_above(name)
        found = _recorded_default(theirs)[0]
        if found is None or doc.state(name) != "single":
            continue
        run = doc.comment_above(name)
        index = _recorded_default(run)[0]
        if index is None:
            run.append(theirs[found])
        else:
            run[index] = theirs[found]
        doc.set_comment_above(name, run)
    return doc.to_bytes()


def repair_from_copy(persona_dir: Path) -> dict[str, Any]:
    """The repair of ``tunables.toml`` that the user's yes runs, never anything else (#838 10.1, 6.5).

    From the file as it is at that moment, under its lock. A file that does not parse: only its damaged settings are changed,
    by name, from the startup copy (``toml_io.repair_toml``). A file that cannot be read at all, or has no settings in it: the
    whole copy. The damaged file is kept first, whole, under ``persona_dir``'s ``damaged_files/``. A file that ``_read_file``
    finds fine, or one with no copy to take from, is not touched. The report is ``repair_toml``'s with ``changed``, ``line``, ``column`` (of the damage) and ``kept``.
    """
    path = _file_path()
    registry, descriptions = _registry_snapshot()
    report: dict[str, Any] = {"changed": False, "refused": None, "line": None, "column": None, "kept": None}

    def comments(name: str, _cdoc: toml_io.TomlDocument | None) -> list[str]:
        if name not in registry:
            return []
        return [*_description_lines(name, descriptions), _default_comment(registry[name])]

    try:
        with locked_within(path, dev_constants.SETTINGS_FILE_LOCK_WAIT_S):
            res = _read_file(path)
            if res.outcome not in ("damaged", "io"):
                return report
            report.update(line=res.line, column=res.column)
            copy = toml_io.read_toml_result(_copy_path(path))
            if copy.outcome != "ok":
                report["refused"] = "there is no saved copy to repair it from"
            elif res.outcome == "io" and is_link(path):
                report["refused"] = "the file is a link to another file, and the app does not write old settings over that file"
            elif res.outcome == "io":
                data = copy.raw
                report.update(whole=True, from_copy=toml_io.flatten_toml(copy.data))
            else:
                data, found = toml_io.repair_toml(
                    res.raw, copy.raw, registry, comments,
                    lambda name, value: name not in registry or _type_ok(registry[name], value),
                )
                report.update(found)
                if data is not None and not found["whole"]:
                    data = _default_lines_from_copy(data, copy.raw, list(found["from_copy"]))
            if report["refused"] is None:
                taken = datetime.fromtimestamp(stat_path(_copy_path(path)).mtime_ns / 1e9, UTC).isoformat()
                kept = link_aside(
                    persona_dir / FILE_NAME, persona_dir, _filename_safe_timestamp(datetime.now(UTC)),
                    source=toml_io.write_target(path),
                )
                try:
                    toml_io.write_toml_text(path, data)
                except OSError:
                    delete_file(kept)  # the file was not changed, so there is nothing to keep
                    raise
                report.update(changed=True, kept=str(kept))
    except (OSError, LockTimeoutError) as exc:  # json-io: ok -- #838 10.1: the file is not changed and the report says why
        report.update(refused=str(exc), unexpected=True)
    if report["changed"]:
        logger.warning(
            "tunables: %s was repaired from the start-up copy of %s: from the copy %r, now the default %r, left out %r, "
            "lines made comments %r; the damaged file is kept at %s",
            path, taken, report["from_copy"], report.get("default", {}), report.get("left_out", []),
            report.get("commented", []), report["kept"],
        )
        _reset_values_cache()
        _drop_inactive_marker()
    else:
        logger.warning("tunables: %s was not repaired: %s", path, report["refused"])
    return report


def set_values(updates: dict[str, Any], *, only_if_default: bool = False) -> dict[str, Any]:
    """Change the named settings in ``tunables.toml`` IN PLACE and return the ones actually written (key -> value).

    A value of ``None`` resets the setting to its registered default (the entry stays; an unregistered key raises
    ``ValueError``). A value equal to the current one writes nothing, and a call that writes nothing does not touch the file
    (no lock churn beyond the read, no mtime change, a missing file is not created). With ``only_if_default=True`` a key is
    written only while its current value still equals its registered default (an absent key counts as the default), so a
    value the user already changed is left alone.

    Under ONE cross-process lock (taken with a bounded wait, never re-entrant: nothing may call this while holding the
    tunables lock) it re-reads the file, edits only the value text of each named entry (every other byte stays), inserts an
    entry that is missing, creates the file with the ``sync_file`` content when it is absent, or zero bytes with no copy that
    holds settings, checks that the
    result reads back as intended, writes it atomically and durably (fsynced) and resets this process's cache.

    Raises ``TunablesWriteError`` and writes nothing when the file does not parse (the text names the line and column; it is
    never repaired here) or counts as damaged for giving no setting (``_read_file``), an entry cannot be edited in place (two
    spellings, several lines), the file cannot be written, or
    the lock wait expired; with ``only_if_default``, also when there is something to write and the file is a link whose target
    is gone.
    """
    registry, descriptions = _registry_snapshot()
    for key, value in updates.items():
        if value is None and key not in registry:
            raise ValueError(f"{key} is not a registered setting, so there is no default to reset it to")
        try:
            toml_io.dumps_value(registry[key] if value is None else value)  # a value the file cannot hold fails here, before any lock
        except toml_io.TomlFileError as exc:
            raise TunablesWriteError(f"{key}: the value cannot be written to the settings file ({exc.reason or exc}); nothing was written") from exc
    path = _file_path()
    try:
        with locked_within(path, dev_constants.SETTINGS_FILE_LOCK_WAIT_S):
            res = _read_file(path)
            if res.outcome in ("damaged", "io"):
                raise TunablesWriteError(_unreadable_text(path, res))
            if res.outcome == "ok":
                doc = toml_io.TomlDocument.from_bytes(res.raw, path)
            else:
                doc = _fresh_document()
                _apply_sync(doc, registry, descriptions)
            current = doc.values()
            expected = dict(current)
            written: dict[str, Any] = {}
            for key, value in updates.items():
                target = registry[key] if value is None else value
                if only_if_default:
                    if key in registry:
                        if key in current and not _equal(current[key], registry[key]):
                            continue
                    elif key in current:
                        continue
                if key in current:
                    if toml_io.same_value(current[key], target):
                        continue
                    doc.set_value(key, target)
                else:
                    if key in registry and _equal(registry[key], target):
                        continue  # absent means "the default": nothing to write
                    comments = [*_description_lines(key, descriptions), _default_comment(registry[key])] if key in registry else []
                    doc.insert(key, target, comments)
                expected[key] = target
                written[key] = target
            if not written:
                return {}
            # The two folds of old settings (the only callers with ``only_if_default``) wait at a link whose target is gone,
            # and keep their old files; the defaults apply meanwhile (#838 B84). Accepted edges (P4): a setting or a model
            # that the user sets to its default while a fold waits is read as never chosen, and the old value is written over
            # it; with several personas that hold different models, a later start can pick another one than the first would.
            if only_if_default and question_notice.link_gone(path, None):
                raise TunablesWriteError(f"{path} is a link to a place that is not there; nothing was written")
            if _LOCKED_WINDOW_HOOK is not None:
                _LOCKED_WINDOW_HOOK()
            if not doc.verify(expected):
                raise TunablesWriteError(f"the change to {path} would not read back as intended; nothing was written")
            # A hand edit saved in an editor at the same instant can be lost (see the note in sync_file); never corrupted.
            toml_io.write_toml_text(path, doc.to_bytes())
    except LockTimeoutError as exc:
        raise TunablesWriteError(
            f"could not lock {path} within {dev_constants.SETTINGS_FILE_LOCK_WAIT_S:g} s (another process holds it); "
            "nothing was written"
        ) from exc
    except TunablesWriteError:
        raise
    except toml_io.TomlFileError as exc:
        raise TunablesWriteError(f"{path} was not changed: {exc.reason or exc}") from exc
    except OSError as exc:
        raise TunablesWriteError(f"could not write {path}: {exc}") from exc
    _reset_values_cache()
    return written
