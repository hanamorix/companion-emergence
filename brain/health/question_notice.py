"""The window's questions about damaged files: the notice file and the request files (#838 spec 2.3, 6.5, build answer B29).

**The notice**, ``questions.json``, lies in the persona folder, and a second one of the same shape in the app's home for the
files of no persona::

    {"files": {"<path inside that folder, with />": {"question": "replace", "state": "found_once" | "ask" | "no"}},
     "info": [{"question": "replace", "file": "<path>", "why": "<text>", "at": "<time>"}],
     "looked_at": "<time>"}

A read that could not get a file's bytes calls :func:`note`, which adds it as ``found_once``. The bridge's looks
(``brain.health.unreadable``) make it ``ask``, the only state the window asks about. A "no" makes it ``no`` until the next
start. ``info`` entries tell the user what a yes could not do and stay until closed. ``looked_at`` is left by a start command
for the bridge it starts, so that the two make one look.

**The requests**, ``question_request*.json`` in the persona folder, one file per button press, written by the window (to a
temporary name, then renamed) and deleted here once carried out::

    {"question": "replace", "answer": "yes" | "no" | "close", "files": ["<path inside the persona folder>", ...]}

Names sort in the order of the presses (``question_request_<milliseconds since 1970, 13 digits>.json``); for one file the last
"yes" or "no" wins. "close" drops the ``info`` entries of the files it names. A request for another question is left in place.

Several processes write the notice, so each change is a read, change and write under the notice's own lock, held for nothing
else.
"""

from __future__ import annotations

import contextlib
import logging
import os
from collections.abc import Callable, Iterator
from contextvars import ContextVar
from pathlib import Path
from typing import Any

from brain import dev_constants
from brain.paths import get_home
from brain.utils.damaged_files import relative_to_persona
from brain.utils.file_lock import file_lock
from brain.utils.file_ops import delete_file, list_dir

logger = logging.getLogger(__name__)

FOUND_ONCE = "found_once"
ASK = "ask"
NO = "no"
REPLACE = "replace"

_muted: ContextVar[bool] = ContextVar("question_notice_muted", default=False)


@contextlib.contextmanager
def muted() -> Iterator[None]:
    """No :func:`note` writes inside this block: a dry run writes nothing (#838 S99)."""
    token = _muted.set(True)
    try:
        yield
    finally:
        _muted.reset(token)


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
    that meets it tries again."""
    path = Path(path)
    if _muted.get() or _ours(path.name) or os.path.isdir(path):  # a folder is no saved file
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
    """The files listed in the persona's notice and in the home's, sorted. A notice that cannot be read is logged and lists
    nothing, so that the other one is still looked at."""
    found: list[Path] = []
    for folder in {Path(persona_dir), get_home()}:
        try:
            found.extend(folder / name for name in read(folder)["files"])
        except (OSError, ValueError) as exc:  # json-io: ok -- #838 spec 6.5: an unreadable notice is read again at the next look
            logger.warning("the question notice of %s cannot be read (%s)", folder, exc)
    return sorted(found)


def requests(persona_dir: Path) -> list[tuple[Path, dict[str, Any]]]:
    """The waiting requests of the question this code carries out, oldest first. A request that is not one (not an object, an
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
        if not data or data.get("question") != REPLACE:
            continue
        files = data.get("files")
        if data.get("answer") not in ("yes", "no", "close") or not isinstance(files, list):
            logger.warning("an answer %s that names no answer or no files is deleted", path)
            delete_file(path)
            continue
        found.append((path, data))
    return found
