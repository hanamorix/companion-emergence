"""The window's questions about damaged files: the notice file and the request files (#838 spec 2.3, 6.5, build answer B29).

**The notice**, ``questions.json``, lies in the persona folder, and a second one of the same shape in the app's home for the
files of no persona::

    {"files": {"<path inside that folder, with />": {"question": "replace", "state": "found_once" | "ask" | "no"}},
     "info": [{"question": "replace", "file": "<path>", "why": "<text>", "at": "<time>"}],
     "looked_at": "<time>"}

A read that could not get a file's bytes calls :func:`note`, which adds it as ``found_once``. The bridge's looks
(``brain.health.unreadable``) make it ``ask``, the only state the window asks about. A "no" makes it ``no`` until the next
start. The tuned judge's one entry (``brain.memory.judge_lora``) is never asked about: the looks make it ``lasting`` instead
(a damaged checkpoint at once), and the next judge step rebuilds (#838 B45, B51). ``info`` entries tell the user what a yes could not do or did, which settings of
theirs a repair changed, that a saved file is a link whose target is gone (B75: it goes by itself; its ``files`` entry,
``linked``, only remembers a Close), that a database older than the app's records was replaced (``brain.bridge.db_repair``; its entry also
carries the damage note's ``found_at``), and which chat model a start applied (``brain.model_migration``); they stay until
closed.
``looked_at`` is left by a start command for the bridge it starts, so that the two make one look.

Besides ``replace`` there are three offers, each put at ``ask`` by the code that finds the problem (:func:`offer`), with the
window's words in ``why``: ``voice`` (``voice.md`` and ``voicecraft.md``), ``add_back`` (under the kept-aside folder of a
restore) and ``new_key`` (the link key). The looks drop an offer whose problem is gone.

A fourth question, ``salvage``, is not listed here: its words are in the damage note, the window writes its answer as a request
like any other, and the repair process reads it (``brain.bridge.db_repair``).

Accepted edge (#838 6.5, P4): a Close names the file, so it drops every entry of that file, also one that arrived between
the press and the carry-out.

**The requests**, ``question_request*.json`` in the persona folder, one file per button press, written by the window (to a
temporary name, then renamed) and deleted here once carried out::

    {"question": "replace", "answer": "yes" | "no" | "close", "files": ["<path inside the persona folder>", ...]}

``question`` is that of the entry the press answers. Names sort in the order of the presses
(``question_request_<milliseconds since 1970, 13 digits>.json``); for one file the last "yes" or "no" wins. "close" drops the
``info`` entries of the files it names. A request for an unknown question is left in place.

Several processes write the notice, so each change is a read, change and write under the notice's own lock, held for nothing
else.
"""

from __future__ import annotations

import contextlib
import dataclasses
import json
import logging
import os
from collections.abc import Callable, Iterator
from contextvars import ContextVar
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from brain import dev_constants
from brain.files.path_identity import real_path
from brain.paths import get_home, kindled_name
from brain.utils.damaged_files import relative_to_persona, until_words
from brain.utils.file_lock import file_lock
from brain.utils.file_ops import delete_file, is_dangling_link, list_dir
from brain.utils.log_throttle import warn_throttled, without_messages
from brain.utils.time import iso_utc

logger = logging.getLogger(__name__)

#: The persona's files whose settings the user makes: a repair of one is told (#838 6.5, decided by file).
USER_SETTINGS_FILES = ("persona_config.json", "heartbeat_config.json", "gate_thresholds.json")
#: Fields of their loaded form that are no setting the user makes.
_NOT_THE_USERS = frozenset({"last_opened_at", "last_main_number", "legacy_model_settings", "extra"})

FOUND_ONCE = "found_once"
ASK = "ask"
NO = "no"
LASTING = "lasting"
REPLACE = "replace"
VOICE = "voice"
ADD_BACK = "add_back"
NEW_KEY = "new_key"
#: Not a question: an entry under ``files`` that only remembers the Close of the notice about a link whose target is gone
#: (:func:`tell_while_linked`, B75).
LINKED = "linked"
#: The salvage of a damaged database (8.11) is asked in the damage note, not here, and the repair process reads its answers.
SALVAGE = "salvage"
#: The alarm-log kind of each question's rows; the actions are ``<question>_offered`` and ``<question>_answered``.
_ROW_KINDS = {REPLACE: "io_fault", VOICE: "json_parse_error", ADD_BACK: "io_fault", NEW_KEY: "key_invalid"}
QUESTIONS = (*_ROW_KINDS, SALVAGE)

#: None outside a muted block; else what :func:`note` hands each path to instead of writing it.
_muted: ContextVar[Callable[[Path], object] | None] = ContextVar("question_notice_muted", default=None)


def _unheard(path: Path) -> None:
    """A muted block that nobody listens to."""


@contextlib.contextmanager
def muted(met: Callable[[Path], object] | None = None) -> Iterator[None]:
    """No :func:`note` writes inside this block. A dry run passes ``met`` (#838 S99): it gets every path :func:`note` is called
    with, so the run can name each file it could not read, and no alarm-log row is written either (:func:`dry_running`). A
    block without ``met`` inside one with it keeps the outer ``met``."""
    token = _muted.set(met or _muted.get() or _unheard)
    try:
        yield
    finally:
        _muted.reset(token)


def dry_running() -> bool:
    """Inside a dry run's block: nothing is written, the alarm log included."""
    return _muted.get() not in (None, _unheard)


def notice_path(folder: Path) -> Path:
    return folder / dev_constants.QUESTION_NOTICE_FILENAME


def read(folder: Path) -> dict[str, Any]:
    """The notice of ``folder`` with ``files`` and ``info`` always there. A missing or damaged notice reads as empty (a damaged
    one is healed by the read); ``OSError`` or ``ValueError`` when it cannot be read."""
    from brain.health.json_io import Recovery, read_json

    persona_dir = None if folder == get_home() else folder  # the home's own notice belongs to no persona (spec 6.2)
    data = read_json(notice_path(folder), default=dict, recover=Recovery.HEAL, expect=dict, persona_dir=persona_dir)
    files = data.get("files")
    info = data.get("info")
    data["files"] = {
        name: entry for name, entry in (files.items() if isinstance(files, dict) else ()) if isinstance(entry, dict)
    }
    data["info"] = [entry for entry in info if isinstance(entry, dict)] if isinstance(info, list) else []
    return data


def update(folder: Path, change: Callable[[dict[str, Any]], object]) -> None:
    """Apply ``change`` to the notice of ``folder`` under its lock and write it if that changed anything."""
    from brain.health.json_io import write_json

    path = notice_path(folder)
    with file_lock(path):
        data = read(folder)
        before = repr(data)
        change(data)
        if repr(data) != before:
            write_json(path, data)


def record(persona_dir: Path, question: str, name: str, verb: str, detail: str) -> None:
    """The alarm-log row of a question (#838 6.5): ``verb`` is ``offered`` or ``answered``. An add-back is listed under the
    kept-aside folder of a restore, so its row names the database whose memories are offered."""
    from brain.health.anomaly import BrainAnomaly
    from brain.health.report import report_anomaly

    report_anomaly(
        persona_dir,
        BrainAnomaly(
            timestamp=datetime.now(UTC),
            file="memories.db" if question == ADD_BACK else name.rsplit("/", 1)[-1],
            kind=_ROW_KINDS[question],  # type: ignore[arg-type]
            action=f"{question}_{verb}",  # type: ignore[arg-type]
            quarantine_path=None,
            likely_cause="unknown",
            detail=detail,
        ),
    )


def offer(persona_dir: Path, question: str, name: str, why: str, **extra: object) -> None:
    """Ask ``why`` about ``name``: a new entry at ``ask``, with its row. A file already listed is left as it is, and a dry run
    writes nothing. ``OSError`` or ``ValueError`` when the notice cannot be read or written."""
    if _muted.get() is not None:
        return
    made: list[str] = []

    def change(data: dict[str, Any]) -> None:
        if name not in data["files"]:
            data["files"][name] = {"question": question, "state": ASK, "why": why, **extra}
            made.append(name)

    update(persona_dir, change)
    if made:
        record(persona_dir, question, name, "offered", "you were asked")


def add_info(folder: Path, name: str, why: str, *, repaired: bool = False, found_at: object = None) -> None:
    """Tell the user ``why`` about the file ``name``, until they close it. A change already made (``repaired``: what a repair
    changed, or a chat model applied) is kept beside the entries already there; anything else takes the place of the file's
    earlier entry of its own kind. ``found_at`` is the damage note's, for a notice that is to be written once per damage: with
    an entry of the file that carries it already there, nothing is added."""
    entry: dict[str, Any] = {"question": REPLACE, "file": name, "why": why, "at": iso_utc(datetime.now(UTC))}
    if repaired:
        entry["repaired"] = True
    if found_at is not None:
        entry["found_at"] = found_at

    def change(data: dict[str, Any]) -> None:
        if found_at is not None and any(e.get("file") == name and e.get("found_at") == found_at for e in data["info"]):
            return
        if not repaired:
            data["info"] = [other for other in data["info"] if other.get("file") != name or other.get("repaired")]
        data["info"].append(entry)

    update(folder, change)


def _settings_in_use(persona_dir: Path, path: Path) -> dict[str, Any]:
    """The user's settings of one of ``USER_SETTINGS_FILES`` as its own loader reads them. The read is a dry one: this runs
    inside the file's heal, so it must not heal."""
    from brain.health.json_io import DryRunReads

    dry_reads = DryRunReads(persona_dir)
    if path.name == "gate_thresholds.json":
        from brain.initiate.new_sources import load_gate_thresholds

        config = load_gate_thresholds(persona_dir, dry_reads=dry_reads)
    else:
        if path.name == "persona_config.json":
            from brain.persona_config import PersonaConfig as Config
        else:
            from brain.engines.heartbeat import HeartbeatConfig as Config
        config = Config.load(path, persona_dir=persona_dir, dry_reads=dry_reads)
    return {f.name: getattr(config, f.name) for f in dataclasses.fields(config) if f.name not in _NOT_THE_USERS}


def tell_repaired(persona_dir: Path, path: Path, merged: Any, kept: Path | None, *, said: str = "") -> None:
    """After a repair of ``path``: when it is a file of the user's settings, say which now have another value, which were
    missing and went back to their standard value (#838 B109), and where the damaged file is kept. ``merged`` is the entry repair's ``Repair``, None when nothing in the file read (restored whole or
    reset): then, as when the lost settings' names cannot be read, only the file and the kept copy are named. A repair that
    changed nothing of the user's says nothing. A file with no declared settings (``d_mode.json``) is told when its reader
    gives the words, ``said``, which are the whole box but for the kept copy. Never raises: the repair stands.

    Accepted edge (#838 B38): stopped between a repair and its notice, the notice is lost; the log row and the kept copy
    tell of it."""
    if path.name not in USER_SETTINGS_FILES and not said:
        return
    try:
        why = said
        damage = True
        if not why:
            changed = removed = ""
            if merged is not None:
                in_use = _settings_in_use(persona_dir, path)
                touched = dict.fromkeys([*(name for name, _backup in merged.put_back), *merged.left_out])
                shown = {name: json.dumps(in_use[name], default=str) for name in touched if name in in_use}  # json-io: ok -- words, no file
                changed = "; ".join(f"{name} is now {value}" for name, value in shown.items())
                removed = ", ".join(name for name in merged.standard if name not in _NOT_THE_USERS)
                damage = bool(changed or (merged.maybe_missing and not touched))
                if not (damage or removed):
                    return
            why = f"{path}:"
            if damage:
                why += " This settings file was damaged and the app repaired it."
                if changed:
                    why += f" These settings changed: {changed}. Check them, and set them again if you want something else."
                else:
                    why += " Some settings may have been lost, and the app cannot tell which. Check your settings."
            if removed:
                why += (
                    f" These settings were missing and went back to their standard value: {removed}. Set them again if you "
                    "want something else."
                )
        if kept is not None:
            copy = "The damaged file" if damage else "A copy of the file as it was"
            why += f" {copy} is kept at {kept}{until_words(kept)}, then deleted."
        add_info(persona_dir, path.name, why, repaired=True)
    except Exception:  # noqa: BLE001 - telling must not undo a repair
        logger.warning("could not tell the user about the repair of %s", path, exc_info=without_messages())


def link_gone(path: Path, persona_dir: Path | str | None) -> bool:
    """Whether ``path`` is a link whose target is gone, so that the caller writes nothing there (#838 B75): the app's log says
    so, and for the files below the window of ``persona_dir`` does too, until the target is back or the link is gone.

    Accepted edges (#838 B75, P4): the app's own state files (heartbeat state, emotion state, one-time markers, counters,
    cursors) are not held back, so a save of one can still put a plain file in such a link's place (issue 972); a later save
    of the user's own change, or of new text, does so for every file, and the notice then goes."""
    if not is_dangling_link(path):
        return False
    # here, not at the top: that package loads modules that import this one
    from brain.emotion.vocabulary import VOCABULARY_FILENAME

    words = "%s is a link to a place that is not there; nothing is written"
    warn_throttled(logger, f"link_gone:{path}", words, path, exc_info=False)
    told = ("voice.md", "tunables.toml", "persona_config.json", "creative_dna.json", VOCABULARY_FILENAME, "identity_ed25519.key")
    if persona_dir is not None and path.name in told:
        try:
            found = _located(path, Path(persona_dir))
            if found is not None:
                tell_while_linked(Path(persona_dir), found[1], True)
        except (OSError, ValueError) as exc:  # json-io: ok -- #838 spec 6.5: the next read that meets the link tells again
            logger.warning("could not tell the user about %s (%s)", path, exc)
    return True


def _link_words(persona_dir: Path, name: str) -> str:
    """The notice about ``name``, a link whose target is gone: the settings file lies in the app's home, every other one in the
    persona folder."""
    # here, not at the top: that package loads modules that import this one
    from brain.emotion.vocabulary import VOCABULARY_FILENAME

    path = (get_home() if name == "tunables.toml" else persona_dir) / name
    target = real_path(path) or os.readlink(path)
    gone = (
        f"is a link to {target}, and there is nothing at that place. It may have been moved or renamed, or be on a drive that "
        "is not connected."
    )
    if name.endswith(".key"):
        return (
            f"{path}, the key that pairs this kindled with others, {gone} Pairing is off and nothing was written. Bring "
            f"{target} back, or remove the link. If you remove it, the app puts back its second copy of the key if it can. If "
            "it cannot, it may ask about a new key or make one, and everyone paired would have to pair again."
        )
    kindled = kindled_name(persona_dir)
    used = {
        "voice.md": f"{kindled} uses the starter voice",
        "creative_dna.json": "the app uses the standard creative style",
        VOCABULARY_FILENAME: f"the app builds the emotion list from {kindled}'s memories",
    }.get(name, "the app uses the standard settings")
    return (
        f"{path} {gone} The app is not using the file and has written nothing there. Meanwhile {used}. Bring {target} back, or "
        "remove the link. If the app saves a change to this file first, a normal file takes the place of the link, and "
        f"{target} is no longer read."
    )


def tell_while_linked(persona_dir: Path, name: str, stands: bool) -> None:
    """Keep the information notice about ``name``, a link whose target is gone, while ``stands``: shown until the user closes
    it, then not again before the next start (the entry's "no" becomes "ask" there). Else both entries go. It takes the place
    of any other entry of ``name``: there is nothing to ask about a file that is not there. A dry run writes nothing."""
    if _muted.get() or (not stands and name not in read(persona_dir)["files"]):
        return
    why = _link_words(persona_dir, name) if stands else ""

    def change(data: dict[str, Any]) -> None:
        entry = data["files"].get(name)
        others = [other for other in data["info"] if other.get("file") != name or other.get("repaired")]
        if not stands:
            if entry is not None and entry.get("question") == LINKED:
                del data["files"][name]
                data["info"] = others
            return
        if entry is None or entry.get("question") != LINKED:
            entry = data["files"][name] = {"question": LINKED, "state": ASK}
        if entry["state"] == ASK and not any(e.get("file") == name and e.get("why") == why for e in data["info"]):
            data["info"] = [*others, {"question": REPLACE, "file": name, "why": why, "at": iso_utc(datetime.now(UTC))}]

    update(persona_dir, change)


def _located(path: Path, persona_dir: Path | None) -> tuple[Path, str] | None:
    """(the folder whose notice lists ``path``, the name it is listed under): the persona folder that holds it, else the app's
    home; None outside both. By the path as spelled where a linked folder leads elsewhere."""
    folders = [] if persona_dir is None else [Path(persona_dir)]
    home = get_home()
    personas = home / "personas"
    if path.is_relative_to(personas) and len(parts := path.relative_to(personas).parts) > 1:
        folders.append(personas / parts[0])
    folders.append(home)
    for folder in folders:
        if path.is_relative_to(folder):
            return folder, path.relative_to(folder).as_posix()
        with contextlib.suppress(ValueError):
            return folder, relative_to_persona(folder, path).as_posix()
    return None


def _ours(name: str) -> bool:
    return name == dev_constants.QUESTION_NOTICE_FILENAME or name.startswith(dev_constants.QUESTION_REQUEST_PREFIX)


def note(path: Path | str, persona_dir: Path | None = None) -> None:
    """Remember that ``path`` could not be read: ``found_once``, unless it is listed already. Never raises.

    Accepted edge (#838 2.3, P4): when the notice cannot be written (a full disk), the fault is only logged, and the next read
    that meets it tries again. Inside :func:`muted` nothing is written: the path goes to the block's ``met``."""
    path = Path(path)
    met = _muted.get()
    if met is not None:
        met(path)
        return
    if _ours(path.name) or os.path.isdir(path):  # a folder is no saved file
        return
    try:
        found = _located(path, persona_dir)
        if found is None:
            return
        folder, name = found
        if name in read(folder)["files"]:  # a finder that meets a listed file changes nothing, and takes no lock
            return
        update(folder, lambda data: data["files"].setdefault(name, {"question": REPLACE, "state": FOUND_ONCE}))
    except (OSError, ValueError) as exc:  # json-io: ok -- #838 spec 6.5: the fault being noted is reported by its reader
        logger.warning("could not note that %s cannot be read (%s)", path, exc)


def forget(path: Path, persona_dir: Path | None = None) -> None:
    """Take ``path`` out of its notice: it reads again, is gone, or has been dealt with."""
    found = _located(Path(path), persona_dir)
    if found is not None:
        folder, name = found
        update(folder, lambda data: data["files"].pop(name, None))


def noted(persona_dir: Path) -> list[Path]:
    """The files listed to be replaced in the persona's notice and in the home's, sorted; the offers are not among them. A
    notice that cannot be read is logged and lists nothing, so that the other one is still looked at."""
    found: list[Path] = []
    for folder in {Path(persona_dir), get_home()}:
        try:
            files = read(folder)["files"]
            found.extend(folder / name for name, entry in files.items() if entry.get("question", REPLACE) == REPLACE)
        except (OSError, ValueError) as exc:  # json-io: ok -- #838 spec 6.5: an unreadable notice is read again at the next look
            logger.warning("the question notice of %s cannot be read (%s)", folder, exc)
    return sorted(found)


def requests(persona_dir: Path) -> list[tuple[Path, dict[str, Any]]]:
    """The waiting requests of the questions this code carries out, oldest first. A request that is not one (not an object, an
    unknown answer, no list of files) is deleted; one that cannot be read, or asks about something else, is left."""
    from brain.health.json_io import JsonFileError, Recovery, read_json

    found: list[tuple[Path, dict[str, Any]]] = []
    for name in sorted(list_dir(persona_dir)):
        if not (name.startswith(dev_constants.QUESTION_REQUEST_PREFIX) and name.endswith(".json")):
            continue
        path = persona_dir / name
        try:
            data = read_json(path, default=dict, recover=Recovery.RAISE, expect=dict, persona_dir=persona_dir)  # json-io: ok -- #838 spec 6.5: a request
        except JsonFileError as exc:  # json-io: ok -- #838 spec 6.5: a damaged answer is deleted, an unreadable one waits
            if exc.kind != "io":
                logger.warning("a damaged answer %s is deleted (%s)", path, exc)
                delete_file(path)
            continue
        if not data or data.get("question") not in QUESTIONS:
            continue
        files = data.get("files")
        if data.get("answer") not in ("yes", "no", "close") or not isinstance(files, list):
            logger.warning("an answer %s that names no answer or no files is deleted", path)
            delete_file(path)
            continue
        found.append((path, data))
    return found
