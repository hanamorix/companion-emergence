"""Draft space — between-session scratch for failed-to-promote events.

Single file per persona: <persona_dir>/draft_space.md, timestamped
markdown blocks that are only ever added. No audit, no acknowledgement, no
decision tick. One cheap LLM call per fragment with deterministic
template fallback.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from brain import prompt_strings
from brain.health import entries
from brain.health.json_io import read_json, read_text_result, write_json
from brain.health.report import reporting_io_fault
from brain.utils.atomic_write import save_with_backup_text
from brain.utils.file_lock import file_lock
from brain.utils.file_ops import stat_path

logger = logging.getLogger(__name__)

_HEADER_PATTERN = re.compile(r"^## (\d{4}-\d{2}-\d{2} \d{2}:\d{2}) \((\w+)\)$")

#: The blocks of draft_space.md, for its repair (#838 3.10): one per fragment heading (``_HEADER_PATTERN``, any character of it
#: possibly damaged) and one per demoted candidate, which has no heading. Accepted edges (#838 N32, N34, P4): without a backup that
#: has them, both blocks at a start too damaged to be certain are left out, and so is a block whose very next byte is damaged.
_BLOCKS = entries.Blocks(
    (
        entries.Start(
            re.compile(
                entries.loose("## ")
                + entries.LOOSE_DIGIT * 4
                + entries.loose("-")
                + entries.LOOSE_DIGIT * 2
                + entries.loose("-")
                + entries.LOOSE_DIGIT * 2
                + entries.loose(" ")
                + entries.LOOSE_DIGIT * 2
                + entries.loose(":")
                + entries.LOOSE_DIGIT * 2
                + entries.loose(" (")
                + rf"[\w{entries.DAMAGE}]+"
                + entries.loose(")")
                + rf"(?=\n|{entries.DAMAGE}|$)"
            ),
            sign="##",
            witness=r"\d",
            whole=r"\d{4}-\d{2}-\d{2}",
        ),
        entries.Start(
            re.compile(entries.loose("---\ndemoted_by: ")), sign="---", witness="[a-z]", whole="demoted_by:"
        ),
    )
)

# Text externalized to prompt_strings.toml [initiate.draft] (issue #129 stage 2a).
_DRAFT_FRAGMENT_PROMPT_SEGMENTS = prompt_strings.register_segments(
    "initiate.draft.draft_fragment_prompt_segments"
)
_DRAFT_FRAGMENT_FALLBACK_SEGMENTS = prompt_strings.register_segments(
    "initiate.draft.draft_fragment_fallback_segments"
)


def read_draft_space(persona_dir: Path) -> str:
    """The text of draft_space.md, a damaged one repaired block by block first; ``""`` when there is none (and none is written)."""
    path = persona_dir / "draft_space.md"
    with reporting_io_fault(persona_dir, path):
        if stat_path(path) is None:
            return ""
    return read_text_result(path, default=str, persona_dir=persona_dir, entries=_BLOCKS).data


def add_draft_block(persona_dir: Path, block: str, *, unless: str | None = None) -> None:
    """Add ``block`` to draft_space.md, unless the file already holds ``unless``. An ``OSError`` goes to the caller, which logs it
    and drops the block."""
    path = persona_dir / "draft_space.md"
    # Read, add one block, replace: under the file's lock, so two appenders cannot drop a block (#838 7.5). The file's lock is
    # taken first (it makes the folder); a read that finds damage takes the heal's lock inside it. [#838 7.5, P4] On a
    # filesystem that refuses locks a fragment that comes from no queue is not written unlocked: on Linux and macOS it is
    # dropped with a line in the log, on Windows the write waits for the lock for ever (issue 902). A demoted
    # candidate does not get here on such a filesystem: the review stops at its first queue lock, before it takes one out.
    # Accepted edge (P4): a demoted draft that cannot be written after its candidate is out of the queue (a full disk, a
    # missing right) is lost with a line in the log. The order stays, out of the queue first (B24).
    with file_lock(path):
        existing = read_draft_space(persona_dir)
        if unless is not None and unless in existing:
            return
        # The writer keeps the chain, the file as it was before this block. [#838 7.5, P4, R2] A damaged last block is therefore
        # the one that can be lost; the damaged file is kept aside for 14 days.
        save_with_backup_text(path, existing + block, newline="\n", persona_dir=persona_dir)


def append_draft_fragment(
    persona_dir: Path,
    *,
    timestamp: str,
    source: str,
    body: str,
) -> None:
    """Append a draft fragment to draft_space.md. Idempotent on (date_time, source)."""
    try:
        dt = datetime.fromisoformat(timestamp)
    except ValueError:
        dt = datetime.now(UTC)  # not local time: a naive stamp means UTC in this repo (#485)
    header = f"## {dt.strftime('%Y-%m-%d %H:%M')} ({source})"

    block = f"\n\n{header}\n\n{body}\n"
    try:
        add_draft_block(persona_dir, block, unless=header)
    except OSError as exc:
        logger.warning("draft fragment append failed for %s: %s", persona_dir / "draft_space.md", exc)


def compose_draft_fragment(
    provider: Any,
    *,
    source: str,
    source_id: str,
    linked_memory_excerpts: list[str],
    user_name: str = "my user",
    companion_name: str,
) -> str:
    """Compose a paragraph-sized fragment via one cheap LLM call.

    Falls back to a deterministic template if the LLM call raises.
    """
    excerpts_block = "\n".join(f"- {e}" for e in linked_memory_excerpts[:5])
    pseg = _DRAFT_FRAGMENT_PROMPT_SEGMENTS
    prompt = (
        pseg[0] + companion_name
        + pseg[1] + user_name
        + pseg[2] + source
        + pseg[3] + source_id
        + pseg[4] + excerpts_block
        + pseg[5]
    )
    try:
        return provider.complete(prompt).strip()
    except Exception as exc:
        logger.warning("draft composition failed, using template: %s", exc)
        fseg = _DRAFT_FRAGMENT_FALLBACK_SEGMENTS
        return fseg[0] + source + fseg[1] + source_id + fseg[2]


@dataclass(frozen=True)
class DraftFragment:
    """One parsed draft-space entry."""

    ts: str   # "YYYY-MM-DD HH:MM" — as written in the header
    source: str
    body: str


def read_drafts_since(persona_dir: Path, last_seen_iso: str) -> list[DraftFragment]:
    """Return all fragments whose header timestamp is strictly after *last_seen_iso*.

    - Missing file → ``[]``.
    - Malformed cutoff → treat as ``datetime.min`` (surface all).
    - Tz-aware cutoff is coerced to naive so the comparison never raises.
    - Multi-line bodies are captured in full (the rest of the header's block, stripped
      of leading/trailing blank lines). Blocks start where ``_BLOCKS`` says, so a
      demoted candidate's block, which has no header, is no part of the fragment
      before it.
    """
    # Parse the cutoff datetime.
    try:
        cutoff = datetime.fromisoformat(last_seen_iso)
    except (ValueError, TypeError):
        cutoff = datetime.min
    if cutoff.tzinfo is not None:
        cutoff = cutoff.replace(tzinfo=None)

    fragments: list[DraftFragment] = []
    for block in entries.split_blocks(read_draft_space(persona_dir), _BLOCKS):
        header, _, body = block.partition("\n")
        m = _HEADER_PATTERN.match(header)
        if m is None:
            continue
        try:
            hdr_dt = datetime.strptime(m.group(1), "%Y-%m-%d %H:%M")
        except ValueError:
            continue
        if hdr_dt > cutoff:
            fragments.append(DraftFragment(ts=m.group(1), source=m.group(2), body=body.strip()))
    return fragments


_DRAFT_CURSOR_FILE = "draft_space_review_cursor.json"


def load_draft_review_cursor(persona_dir: Path) -> str:
    """Return the ISO timestamp of the last draft reviewed by the soul-review tick.

    Returns empty string if the cursor file does not exist or is unreadable.
    """
    # Accepted (#838 B72, P4): a read that fails starts the cursor anew; not saving would stop it with the fault.
    data = read_json(persona_dir / _DRAFT_CURSOR_FILE, default=dict, expect=dict, persona_dir=persona_dir)
    return str(data.get("last_seen", ""))


def save_draft_review_cursor(persona_dir: Path, iso: str) -> None:
    """Persist *iso* as the last-seen timestamp for the soul-review draft cursor."""
    write_json(
        persona_dir / _DRAFT_CURSOR_FILE, {"last_seen": iso}, indent=None, fsync=False, on_error="log"
    )


def has_new_drafts_since(persona_dir: Path, last_seen_iso: str) -> bool:
    """Return True if draft_space.md has been modified after last_seen_iso."""
    path = persona_dir / "draft_space.md"
    if not path.exists():
        return False
    try:
        last_seen_dt = datetime.fromisoformat(last_seen_iso)
    except ValueError:
        return True  # if last_seen is malformed, surface drafts conservatively
    mtime_dt = datetime.fromtimestamp(path.stat().st_mtime, tz=last_seen_dt.tzinfo)
    return mtime_dt > last_seen_dt
