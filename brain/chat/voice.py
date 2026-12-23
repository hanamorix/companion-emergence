"""voice.md loader: the persona's authored identity document, read through the shared text read.

voice.md is a plain-text Markdown file, not JSON. ``json_io.read_text_result`` heals it the way ``json_io``'s HEAL recovery heals JSON
(a newest valid ``.bak`` is restored), with one difference: a damaged ``voice.md`` with no valid backup is left exactly as it is
and the starter template is used in memory (#838 spec 3.10), because the file is the persona's own writing and the offer to
salvage it is the user's.

OG reference: NellBrain stored voice via Modelfile SYSTEM block (frozen
into model weights by regenerate_modelfile.py). In companion-emergence
we keep it editable and hot-loadable per turn — the brain's voice can
evolve without a model rebuild.
"""

from __future__ import annotations

import logging
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from brain import dev_constants, prompt_strings
from brain.health import question_notice
from brain.health.anomaly import BrainAnomaly
from brain.health.json_io import read_text_result
from brain.utils.atomic_write import save_with_backup_text
from brain.utils.damaged_files import KeepAside, keep_aside_decision, link_aside, until_words
from brain.utils.file_lock import locked_within
from brain.utils.file_ops import is_link, read_bytes_stat, stat_path
from brain.utils.time import _filename_safe_timestamp, iso_utc

logger = logging.getLogger(__name__)

# Text externalized to prompt_strings.toml [chat.voice] (issue #129 stage 1).
DEFAULT_VOICE_TEMPLATE = prompt_strings.register("chat.voice.default_template")

_NAME = "voice.md"
#: What a salvage removes: NUL bytes, and the bytes that are not UTF-8 (as ``surrogateescape`` decodes them, one each).
_UNREADABLE = re.compile("[\x00\udc80-\udcff]+")
_GAP = "!~~~!"


def salvage(raw: bytes) -> tuple[str | None, int, int]:
    """(the text with the unreadable bytes removed and ``!~~~!`` at each gap, the bytes removed, the gaps). The text is None
    when nothing but white space is left without them (#838 3.10, S77)."""
    text = raw.decode("utf-8", "surrogateescape")
    runs = _UNREADABLE.findall(text)
    kept = _UNREADABLE.sub(_GAP, text) if _UNREADABLE.sub("", text).strip() else None
    return kept, sum(len(run) for run in runs), len(runs)


def load_voice(persona_dir: Path) -> tuple[str, BrainAnomaly | None]:
    """Load voice.md as plain text through the shared text read.

    voice.md is treated as an atomic-rewrite identity file:
      - Missing → write + return DEFAULT_VOICE_TEMPLATE (no anomaly)
      - Damaged (NUL byte, bad UTF-8, empty) → restore the freshest valid .bak
      - Damaged with no valid backup → the file is left as it is; the template is returned
        (anomaly ``alarmed_unrecoverable``) and the window is asked about a salvage

    A restore from a backup is told to the user in the window (#838 6.5).

    Returns (voice_md_content_as_string, anomaly_or_None).
    """
    path = persona_dir / _NAME
    res = read_text_result(path, default=lambda: _default(persona_dir), reset=False, persona_dir=persona_dir)
    if res.anomaly is not None:
        _tell_the_user(persona_dir, res.anomaly)
    return res.data, res.anomaly


def _default(persona_dir: Path) -> str:
    return DEFAULT_VOICE_TEMPLATE.format(persona_name=persona_dir.name)


def _tell_the_user(persona_dir: Path, anomaly: BrainAnomaly) -> None:
    """The window's side of a damaged ``voice.md``: the salvage offer, or the news that a backup was put back. Never raises:
    this runs inside the reply's read."""
    path = persona_dir / _NAME
    try:
        if anomaly.action == "alarmed_unrecoverable":
            if _NAME not in question_notice.read(persona_dir)["files"] and (why := _offer_words(persona_dir)):
                question_notice.offer(persona_dir, question_notice.VOICE, _NAME, why)
        elif anomaly.action.startswith("restored_from_bak"):
            found = stat_path(path)  # a restored backup keeps its own modified time
            when = "" if found is None else f" of {iso_utc(datetime.fromtimestamp(found.mtime_ns / 1e9, UTC))}"
            why = f"it was damaged and put back from its backup{when}"  # wording: owner, end of build
            if anomaly.quarantine_path is not None:
                kept = persona_dir / anomaly.quarantine_path
                why += f"; the damaged file is kept at {kept}{until_words(kept)}"  # wording: owner, end of build
            question_notice.add_info(persona_dir, _NAME, why, repaired=True)
    except (OSError, ValueError) as exc:  # json-io: ok -- #838 spec 6.5: the read has its own row; the next read asks again
        logger.warning("could not tell the user about %s (%s)", path, exc)


def _offer_words(persona_dir: Path) -> str | None:
    """What the window asks about ``voice.md``; None when the file is missing or not damaged, and for a linked one, which is
    never changed (#838 B33). ``OSError`` when it cannot be read."""
    path = persona_dir / _NAME
    if is_link(path) or keep_aside_decision(path, persona_dir) is not KeepAside.PERSONA:
        return None
    try:
        text, removed, gaps = salvage(read_bytes_stat(path)[0])
    except FileNotFoundError:
        return None
    if text is None:
        # wording: owner, end of build
        return (
            "voice.md is damaged and nothing readable is left in it. Replace it with the starter voice? The damaged file is "
            f"kept for {dev_constants.DAMAGED_FILES_MAX_AGE_DAYS} days."
        )
    if not removed:
        return None
    return (  # wording: owner, end of build
        f"voice.md is damaged. A salvage removes {removed} bytes in {gaps} places and marks each {_GAP}. Salvage it? "
        f"The damaged file is kept for {dev_constants.DAMAGED_FILES_MAX_AGE_DAYS} days."
    )


def look_offer(persona_dir: Path, _name: str, _entry: dict[str, Any]) -> str | None:
    try:
        return _offer_words(persona_dir)
    except OSError:  # json-io: ok -- #838 spec 6.5: it is another problem now, which the next read notes for the replace offer
        return None


def accept_offer(persona_dir: Path, _name: str) -> str:
    """A yes: keep the damaged file aside and write the salvaged text, or the starter voice when nothing was left. Under the
    locks of the file's heal; the live path is never absent, so no read writes a default in between. A file that is no longer
    damaged is left alone.

    Accepted edge (#838 6.5, P4): stopped between the write and the information entry, the run that starts over finds a good
    file and says nothing: the two paths are then told nowhere (the kept copy is under ``damaged_files/``)."""
    path = persona_dir / _NAME
    bound = dev_constants.SETTINGS_FILE_LOCK_WAIT_S
    with locked_within(path, bound), locked_within(path.with_name(_NAME + ".heal"), bound):
        if _offer_words(persona_dir) is None:
            return ""
        text, _removed, _gaps = salvage(read_bytes_stat(path)[0])
        kept = link_aside(path, persona_dir, _filename_safe_timestamp(datetime.now(UTC)))
        # keep_backups=False: the chain holds only damaged copies, or nothing, and the damaged file is kept above
        if text is None:
            save_with_backup_text(path, _default(persona_dir), keep_backups=False)
        else:
            save_with_backup_text(path, text, keep_backups=False, newline="")  # the line ends stay as they were
    done = "the starter voice was written to" if text is None else "the salvaged voice is in"  # wording: owner, end of build
    return f"{done} {path}; the damaged file is kept at {kept}{until_words(kept)}"  # wording: owner, end of build


def read_own_voice(persona_dir: Path) -> str:
    """voice.md's text as the persona's own, for a caller that edits it or derives something from it.

    "" when there is no file (nothing is written), and when the file is damaged with no valid copy: the starter template
    ``load_voice`` returns then is not the persona's voice, so it must not be stored or sent as if it were.
    """
    if not (persona_dir / "voice.md").exists():
        return ""
    text, anomaly = load_voice(persona_dir)
    if anomaly is not None and anomaly.action == "alarmed_unrecoverable":
        return ""
    return text
