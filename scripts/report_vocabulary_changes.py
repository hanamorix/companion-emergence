"""# Safety tier: 3

Report what loading would change in a persona's emotion vocabulary file, without changing it.

Run it on your own machine, on your own persona. The file is private: the output goes to this terminal only, nothing is sent
anywhere, and a finding shared in an issue is shared by shape only (`--shapes-only` prints counts and shapes that are safe to
paste). Never paste the default output.

Usage:
    uv run python scripts/report_vocabulary_changes.py <path to emotion_vocabulary.json> [--shapes-only] [--live]

A path under the brain's home directory (a real persona) needs `--live`; a copy kept elsewhere does not.

What it does. It copies the file into a fresh temporary directory, with what the load reads beside it (the `.bak1` to `.bak3`
backups, the repair's state file, the memory heal's marker, `state/emotion_state.json` and `memories.db`), and runs the app's
own steps on the copy, in the app's order: the bridge's owner load, the check of the names in the saved emotion state, the
placeholder and twin repair, then the next explicit load. It compares the file before and after and removes the copy. It also
counts unusual values in the file as written: loading does not rewrite such a value, though the entry holding it can still be
dropped (a core feeling, a twin). Nothing in the original folder is written. No model is called (the repair runs with no
provider, so descriptions the model would write are only counted) and no network is used.

`memories.db` is used only when it can be read and its `-wal` file is absent or empty: close the app first, or the names the
load would add from memories are not reported. A backup, state file or database without read permission is left out, and the
report says so.

Ctrl-C, SIGTERM and SIGHUP remove the copy before the script stops. SIGQUIT (Ctrl-\\) and SIGKILL (or a forced kill on
Windows) leave it: delete the `report-vocabulary-*` folder in your temporary directory by hand. It holds private data.

Cost: a few seconds, mostly copying `memories.db`. No LLM quota.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import shutil
import signal
import sys
import tempfile
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from brain.emotion import engine_files, engine_utils, vocab_heal_marker, vocabulary, vocabulary_file
from brain.emotion.engine_files import VocabularyHalfLives
from brain.emotion.engine_state_names import run_state_names_pass
from brain.emotion.persona_loader import load_persona_vocabulary_with_anomaly
from brain.health import vocab_repair
from brain.health.json_io import JsonFileError, Recovery
from brain.health.reconstruct import PLACEHOLDER_DESCRIPTION
from brain.memory.store import MemoryStore
from brain.paths import get_home

PROG = "report_vocabulary_changes"
_MISSING = object()
_KNOWN_FIELDS = ("name", "description", "category", "decay_half_life_days", "intensity_clamp")
_CATEGORIES = ("core", "complex", "nell_specific", "persona_extension", "body")
# The shapes (`_shape`) each field ordinarily has; a null half-life means "never fades".
_ORDINARY = {
    "description": ("text", "placeholder"),
    "category": _CATEGORIES,
    "decay_half_life_days": ("number", "null"),
    "intensity_clamp": ("number",),
}


class _Capture(logging.Handler):
    """Keep what the app's code logs: its warnings can hold names and values, so they never reach the terminal by themselves."""

    def __init__(self) -> None:
        super().__init__(logging.WARNING)
        self.lines: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.lines.append(record.getMessage())


# ------------------------------------------------------------------------------------------------
# The copy, and the app's steps run on it
# ------------------------------------------------------------------------------------------------


def _copy_inputs(source: Path, scratch: Path) -> tuple[str, list[str]]:
    """Copy what the load reads into the folder `scratch` (reads only on the original). Returns why memories.db is left out, or
    "", and the other files left out as unreadable (by their name in the folder, never a path). The vocabulary file itself
    unreadable is an error."""
    target = vocabulary_file.vocabulary_path(scratch)
    state = engine_files.state_path(scratch)
    pairs = []
    for original, copy in ((source, target), (source.parent / state.relative_to(scratch), state)):
        pairs.append((original, copy))
        pairs += [(original.with_name(f"{original.name}.bak{i}"), copy.with_name(f"{copy.name}.bak{i}")) for i in (1, 2, 3)]
    for relative in (
        Path(vocab_repair._STATE_FILE),  # noqa: SLF001
        Path(vocab_heal_marker.MARKER_FILENAME),
        Path("cadence") / vocab_heal_marker.MARKER_FILENAME,
    ):
        pairs.append((source.parent / relative, scratch / relative))

    db = source.parent / "memories.db"
    wal = source.parent / "memories.db-wal"
    skipped = ""
    if not db.is_file():
        skipped = "there is none beside the file"
    elif wal.is_file() and wal.stat().st_size > 0:
        skipped = "its -wal file has content; close the app and run again"
    else:
        pairs.append((db, scratch / db.name))

    unreadable: list[str] = []
    for original, copy in pairs:
        try:
            if original.is_file():
                copy.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(original, copy)  # streamed: memories.db can be large
        except PermissionError as exc:
            if original == source:
                raise
            if original == db:
                skipped = f"it could not be read ({type(exc).__name__})"
            else:
                unreadable.append(copy.relative_to(scratch).as_posix())
    if not skipped:
        try:  # opened as the bridge opens it, and scanned as the memory heal scans it
            store = MemoryStore(scratch / db.name, integrity_check=False)
            try:
                store.list_active(limit=None)
            finally:
                store.close()
        except Exception as exc:  # noqa: BLE001 - the rest of the report does not need the memories
            skipped = f"it could not be read ({type(exc).__name__})"
    return skipped, unreadable


def _raw(path: Path) -> dict | None:
    """The file as written, entries unchecked (a reader that refuses a bad entry would hide it from the comparison), or None."""
    try:
        data = json.loads(path.read_bytes().decode("utf-8-sig"))
    except (OSError, ValueError, RecursionError):
        return None
    return data if isinstance(data, dict) and isinstance(data.get("emotions"), list) else None


def _damage(path: Path) -> str:
    """The kind of damage the app's own read finds, or "" (never repairs)."""
    try:
        vocabulary_file.read(path, recover=Recovery.RAISE)
    except JsonFileError as exc:
        return exc.kind
    return ""


def _half_lives(data: dict, keys: set[str]) -> dict[str, float]:
    """The half-life the engine would use for each of `keys` when her vocabulary is `data`."""
    skipped = [entry for entry, _reason, _detail in skipped_entries(data["emotions"])]
    # only the entries the loader registers: after #881 the registry step raises on any other
    vocabulary_file.reload_entries({**data, "emotions": [e for e in data["emotions"] if not any(e is x for x in skipped)]})
    out: dict[str, float] = {}
    for key in keys:
        entry = vocabulary.get(key)
        own = None if entry is None else VocabularyHalfLives._usable(key, entry.decay_half_life_days)  # noqa: SLF001
        out[key] = engine_utils.half_life_of(key, own)
    return out


def _run_load_and_repair(path: Path, *, with_memories: bool) -> tuple[str, list[str]]:
    """The app's writing steps on the copy at `path`; returns (what was done to a damaged file, steps that stopped)."""
    persona_dir = path.parent
    store = MemoryStore(persona_dir / "memories.db", integrity_check=False) if with_memories else None
    stopped: list[str] = []
    repaired_as = ""
    was_owner = vocabulary.is_bridge_owner()
    vocabulary.set_bridge_owner(True)
    try:
        _count, anomaly = load_persona_vocabulary_with_anomaly(path, store=store)
        if anomaly is not None:
            repaired_as = anomaly.action
        # The bridge's next step (a name only the saved emotion state holds is added), skipped as it skips it after a reset.
        if anomaly is None or anomaly.action != "reset_to_default":
            run_state_names_pass(persona_dir)
        try:
            if vocab_repair.should_run_vocab_repair(persona_dir):
                # provider=None: no model call, and the store is only read by that step
                vocab_repair.run_vocab_repair(persona_dir, store=store, provider=None)
        except Exception as exc:  # noqa: BLE001 - reported, and the comparison still says what did change
            stopped.append(f"the repair stopped: {type(exc).__name__}")
        load_persona_vocabulary_with_anomaly(path, store=store)  # the supervisor's next explicit load
    finally:
        vocabulary.set_bridge_owner(was_owner)
        vocabulary.clear_file_copy()
        if store is not None:
            store.close()
    return repaired_as, stopped


# ------------------------------------------------------------------------------------------------
# The comparison
# ------------------------------------------------------------------------------------------------


def _same(a: Any, b: Any) -> bool:
    return json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)  # NaN compares equal to itself as text


def _key(entry: Any) -> str | None:
    if isinstance(entry, dict) and "name" in entry:
        return vocabulary.canonical_name(str(entry["name"])) or None
    return None


def compare(before: list, after: list) -> tuple[list[tuple[dict, dict]], list[tuple[Any, Any]], list]:
    """(changed (before, after) pairs, dropped (entry, the kept entry of the same name or None), added entries)."""
    left = list(before)
    new: list = []
    for entry in after:
        match = next((i for i, old in enumerate(left) if _same(old, entry)), None)
        if match is None:
            new.append(entry)
        else:
            del left[match]
    changed: list[tuple[dict, dict]] = []
    added: list = []
    for entry in new:
        twins = [i for i, old in enumerate(left) if _key(entry) is not None and _key(old) == _key(entry)]
        if not twins:
            added.append(entry)
            continue
        # a merge keeps one twin and renames it: pair with the one that shares the most fields
        best = max(twins, key=lambda i: sum(k in entry and _same(v, entry[k]) for k, v in left[i].items()))
        changed.append((left.pop(best), entry))
    kept = {_key(e): e for e in after if _key(e) is not None}
    return changed, [(e, kept.get(_key(e))) for e in left], added


def skipped_entries(entries: list) -> list[tuple[Any, str, str]]:
    """(entry, reason safe to paste, detail) for every entry the loader does not register, in the loader's order of checks."""
    out: list[tuple[Any, str, str]] = []
    seen: set[str] = set()
    for entry in entries:
        try:
            emotion = vocabulary_file._entry_to_emotion(entry)  # noqa: SLF001
        except vocabulary_file._ENTRY_ERRORS as exc:  # noqa: SLF001
            if not isinstance(entry, dict):
                reason = "not an object"
            elif missing := [f for f in _KNOWN_FIELDS[:4] if f not in entry]:
                reason = f"missing required field {', '.join(missing)}"
            else:
                reason = f"a value that cannot be used ({type(exc).__name__})"
            out.append((entry, reason, str(exc)))
            continue
        key = vocabulary.gate_name(emotion.name)
        if key is None:
            out.append((entry, "a name that is empty once tidied, or too long", ""))
        elif vocabulary.is_baseline(key):
            out.append((entry, "a core feeling (the framework's own definition is used)", ""))
        elif key in seen:
            out.append((entry, "repeats an earlier name (the first wins)", ""))
        else:
            seen.add(key)
    return out


# ------------------------------------------------------------------------------------------------
# The two ways of printing
# ------------------------------------------------------------------------------------------------


def _shown(value: Any) -> str:
    return "(absent)" if value is _MISSING else json.dumps(value, ensure_ascii=False)


def _shape(field: str, value: Any) -> str:
    """What kind of value this is, saying nothing about its content."""
    if value is _MISSING:
        return "absent"
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int | float):
        try:
            number = float(value)
        except OverflowError:
            return "number too large"
        if not math.isfinite(number):
            return "NaN or infinity"
        return "number" if number > 0 else "number, 0 or below"
    if isinstance(value, str):
        if value == PLACEHOLDER_DESCRIPTION:
            return "placeholder"
        if field == "category" and value in _CATEGORIES:
            return value
        return "text" if value.strip() else "blank text"
    return "list" if isinstance(value, list) else "object"


def _entry_shape(entry: Any) -> str:
    if not isinstance(entry, dict):
        return f"not an object ({_shape('', entry)})"
    parts = [f"{f}={_shape(f, entry[f])}" for f in _KNOWN_FIELDS if f in entry]
    if others := len([k for k in entry if k not in _KNOWN_FIELDS]):
        parts.append(f"{others} other field(s)")
    return ", ".join(parts)


def _counted(lines: list[str]) -> list[str]:
    return [f"- {n} x {line}" for line, n in sorted(Counter(lines).items())]


def _label(entry: Any) -> str:
    return str(entry["name"]) if isinstance(entry, dict) and "name" in entry else _shown(entry)


def _field_changes(old: dict, new: dict, *, shapes: bool) -> str:
    out = []
    for field in dict.fromkeys([*old, *new]):
        a, b = old.get(field, _MISSING), new.get(field, _MISSING)
        if a is not _MISSING and b is not _MISSING and _same(a, b):
            continue
        if shapes:
            name = field if field in _KNOWN_FIELDS else "other field"
            out.append(f"{name}: {_shape(field, a)} -> {_shape(field, b)}")
        else:
            out.append(f"{field}: {_shown(a)} -> {_shown(b)}")
    return "; ".join(out)


def unusual_values(entries: list) -> list[tuple[Any, str, Any]]:
    """(entry, field, value) for every value of a shape the field does not ordinarily have."""
    return [
        (entry, field, entry[field])
        for entry in entries
        if isinstance(entry, dict)
        for field, ordinary in _ORDINARY.items()
        if field in entry and _shape(field, entry[field]) not in ordinary
    ]


def report(
    before: list, after: list, halves: list[tuple[str, float, float]], skipped_from: list, *, shapes: bool
) -> list[str]:
    changed, dropped, added = compare(before, after)
    skipped = skipped_entries(skipped_from)
    out = ["", f"## Entries changed: {len(changed)}"]
    if shapes:
        out += _counted([_field_changes(a, b, shapes=True) for a, b in changed])
    else:
        out += [f"- {_label(a)}: {_field_changes(a, b, shapes=False)}" for a, b in changed]

    out += ["", f"## Entries dropped or merged: {len(dropped)}"]
    rows = []
    for entry, kept in dropped:
        fate = "dropped" if kept is None else "merged into" if shapes else f"merged into {_shown(kept['name'])}"
        if shapes:
            rows.append(f"{fate + (' a twin' if kept is not None else '')}: {_entry_shape(entry)}")
        else:
            rows.append(f"- {_label(entry)}: {fate}; it was {_shown(entry)}")
    out += _counted(rows) if shapes else rows

    out += ["", f"## Entries added: {len(added)}"]
    out += _counted([_entry_shape(e) for e in added]) if shapes else [f"- {_label(e)}: {_shown(e)}" for e in added]

    out += ["", f"## Engine half-life changes: {len(halves)}"]
    if shapes:
        out.append(f"- {sum(b > a for _k, a, b in halves)} longer, {sum(b < a for _k, a, b in halves)} shorter")
    else:
        out += [f"- {key}: {a} -> {b} days" for key, a, b in halves]

    out += ["", f"## Entries the loader skips: {len(skipped)}"]
    if shapes:
        out += _counted([f"{reason}: {_entry_shape(entry)}" for entry, reason, _detail in skipped])
    else:
        out += [f"- {_label(e)}: {reason}{f' ({detail})' if detail else ''}" for e, reason, detail in skipped]

    unusual = unusual_values(before)
    out += ["", f"## Unusual values in the file: {len(unusual)}"]
    if shapes:
        out += _counted([f"{field}: {_shape(field, value)}" for _entry, field, value in unusual])
    else:
        out += [f"- {_label(e)}: {field}: {_shown(value)}" for e, field, value in unusual]

    placeholders = [e for e in after if isinstance(e, dict) and e.get("description") == PLACEHOLDER_DESCRIPTION]
    out += [
        "",
        f"## Model step: {len(placeholders)} entries still carry the placeholder description",
        "The running app asks the model to describe these, sending each name with a few memory excerpts. It is not run here.",
    ]
    if not shapes:
        out += [f"- {_label(e)}" for e in placeholders]
    return out


# ------------------------------------------------------------------------------------------------
# The run
# ------------------------------------------------------------------------------------------------


_STOPS = [s for s in (signal.SIGINT, signal.SIGTERM, getattr(signal, "SIGHUP", None)) if s is not None]  # Windows has no SIGHUP


def _ignore_stops() -> None:
    for signum in _STOPS:
        signal.signal(signum, signal.SIG_IGN)


@contextmanager
def _stops_as_exit() -> Iterator[None]:
    """A request to stop (Ctrl-C, SIGTERM; SIGHUP where there is one) exits through the `finally` blocks, so the copy is
    removed; after the first, further ones are ignored until the handlers are restored."""

    def stop(signum: int, _frame: object) -> None:
        _ignore_stops()
        if signum == signal.SIGINT:
            raise KeyboardInterrupt
        raise SystemExit(128 + signum)

    previous = {s: signal.signal(s, stop) for s in _STOPS}
    try:
        yield
    finally:
        for signum, handler in previous.items():
            signal.signal(signum, handler)


@_stops_as_exit()
def run(source: Path, *, shapes: bool) -> list[str]:
    scratch = Path(tempfile.mkdtemp(prefix="report-vocabulary-"))
    logger = logging.getLogger("brain")
    capture = _Capture()
    propagate = logger.propagate
    logger.addHandler(capture)
    logger.propagate = False
    # The copy gets its own data home, so whatever the app's code writes (backups, a damaged file kept aside) stays in it.
    home = os.environ.get("KINDLED_HOME")
    os.environ["KINDLED_HOME"] = str(scratch)
    try:
        persona_dir = scratch / "personas" / "copy"
        persona_dir.mkdir(parents=True)
        no_memories, unreadable = _copy_inputs(source, persona_dir)
        path = vocabulary_file.vocabulary_path(persona_dir)
        data, damage = _raw(path), _damage(path)
        before = [] if data is None else data["emotions"]
        repaired_as, stopped = _run_load_and_repair(path, with_memories=not no_memories)
        final = _raw(path)

        out = ["# What loading would change in this vocabulary file (nothing was written to it)"]
        if not shapes:
            out.append(f"file: {source}")
        out.append(f"memories.db: {f'not checked, {no_memories}' if no_memories else 'checked (a copy)'}")
        out += [f"could not read {name}: left out" for name in unreadable]
        if damage:
            out.append(f"the file is damaged ({damage}); loading would do: {repaired_as or 'nothing'}.")
        if data is None:
            out.append("it holds no readable entry list, so every entry after loading is listed as added.")
        if final is None:
            out.append("the file still holds no readable entry list after loading; nothing to compare.")
            return out
        after = final["emotions"]
        try:
            json.dumps(final, allow_nan=False)
        except ValueError:  # the app's writer refuses these, so every change to this file fails
            stopped.append("the file holds NaN or infinity, which the app cannot write back: no change to it can be saved")
        if vocabulary_file.owner_file_needs_cleanup(final):
            stopped.append("a core entry or a twin is still in the file: the change could not be written")

        keys = {k for k in map(_key, [*before, *after]) if k is not None and not vocabulary.is_baseline(k)}
        halves: list[tuple[str, float, float]] = []
        if data is not None:  # a damaged file has no "before" the engine could have used
            vocabulary_file.reload_entries(vocabulary_file.default_vocabulary())
            old, new = _half_lives(data, keys), _half_lives(final, keys)
            halves = [(k, old[k], new[k]) for k in sorted(keys) if old[k] != new[k]]

        # entries the loader would pass over: of the file as written, or of its repaired form when that holds no list
        out += report(before, after, halves, after if data is None else before, shapes=shapes)
        out += ["", f"## Problems: {len(stopped)}", *[f"- {s}" for s in stopped]]
        if shapes:
            out.append(f"The app's code logged {len(capture.lines)} warning(s); run without --shapes-only to read them.")
        else:
            out += ["", "## Warnings the app's code logged", *[f"- {line}" for line in capture.lines]]
        return out
    finally:
        try:
            _ignore_stops()  # first: a stop further down would skip removing the copy
        finally:  # a stop that came in before that ignores the next ones itself, so nothing interrupts this part
            if home is None:
                del os.environ["KINDLED_HOME"]
            else:
                os.environ["KINDLED_HOME"] = home
            vocabulary_file.reload_entries(vocabulary_file.default_vocabulary())
            logger.removeHandler(capture)
            logger.propagate = propagate
            try:
                shutil.rmtree(scratch)
            except OSError as exc:
                where = "a report-vocabulary-* folder in your temporary directory" if shapes else f"{scratch}: {exc}"
                print(f"{PROG}: remove the private copy by hand, {where}", file=sys.stderr)


class _Parser(argparse.ArgumentParser):
    def error(self, message: str) -> None:
        # argparse's own message repeats what was typed, which can be a private path
        self.exit(2, f"{PROG}: bad arguments; put quotes around a path that has spaces\n")


def main(argv: list[str] | None = None) -> int:
    parser = _Parser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("file", help="path to an emotion_vocabulary.json")
    parser.add_argument("--shapes-only", action="store_true", help="print only counts and shapes, safe to paste in an issue")
    parser.add_argument("--live", action="store_true", help="allow a file under the brain's home directory (still read only)")
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="backslashreplace")  # a cp1252 console cannot print every name

    try:
        source = Path(args.file).expanduser().resolve()
        if not source.is_file():
            print(f"{PROG}: not a file: {'(path withheld)' if args.shapes_only else source}", file=sys.stderr)
            return 1
        if not args.live and get_home() in source.parents:
            print(f"{PROG}: this file is a live persona's (under the brain's home directory); pass --live", file=sys.stderr)
            return 1
        lines = run(source, shapes=args.shapes_only)
    except KeyboardInterrupt:  # its traceback would carry whatever error was being handled, values included
        print(f"{PROG}: stopped", file=sys.stderr)
        return 130
    except Exception as exc:  # noqa: BLE001 - a traceback could print the file's contents
        print(f"{PROG}: FAILED: {type(exc).__name__}" + ("" if args.shapes_only else f": {exc}"), file=sys.stderr)
        return 1
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
