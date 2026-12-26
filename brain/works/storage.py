"""brain.works.storage — markdown file I/O for one work.

Stores each work as `persona/<name>/data/works/<id>.md` with YAML
frontmatter mirroring the SQLite row, so the file is self-describing
if extracted from the index.

Atomic writes via brain.utils.atomic_write.save_with_backup_text. ID
is validated at read time to defend against path traversal even though
make_work_id guarantees hex-only by construction.
"""

from __future__ import annotations

import logging
import re
from datetime import UTC, datetime
from pathlib import Path

from brain import dev_constants
from brain.health.anomaly import BrainAnomaly, BrainIntegrityError
from brain.health.integrity_retry import DATABASE_FAULTS
from brain.health.json_io import check_text, read_text_result
from brain.health.report import report_anomaly
from brain.utils.atomic_write import BadContentError, save_with_backup_text
from brain.utils.damaged_files import KeepAside, keep_aside_decision, link_aside, move_aside
from brain.utils.file_ops import stat_path
from brain.utils.time import _filename_safe_timestamp
from brain.works import Work
from brain.works.location import WORKS_DB_FILENAME, works_db_path
from brain.works.store import WorksStore

logger = logging.getLogger(__name__)

_ID_REGEX = re.compile(r"^[0-9a-f]{12}$")
_BACKUP_COUNT = 3


def _works_dir(persona_dir: Path) -> Path:
    return persona_dir / "data" / "works"


def _work_path(persona_dir: Path, work_id: str) -> Path:
    if not _ID_REGEX.fullmatch(work_id):
        raise ValueError(f"invalid work id {work_id!r} — must be 12 lowercase hex chars")
    return _works_dir(persona_dir) / f"{work_id}.md"


def _serialize_yaml_value(value: object) -> str:
    """Conservatively-quoting YAML serializer for the frontmatter we use.

    Audit 2026-05-07 P3-6: titles or summaries with newlines, ``---``,
    colons, leading dashes, brackets, or YAML-reserved scalars
    (``true``/``false``/``null``/``yes``/``no``/numeric-looking strings)
    used to corrupt the frontmatter or change its meaning. Now any
    string with such risky content gets emitted as a double-quoted
    scalar with proper escaping; multi-line strings use the literal
    block scalar form ``|`` so newlines round-trip cleanly.

    None becomes empty string so the key has no value (no literal "None").
    """
    if value is None:
        return ""
    if not isinstance(value, str):
        return str(value)

    # Multi-line → literal block scalar with two-space indent. The
    # parser side reads YAML naively (line-by-line key:value), but
    # any consumer using a real YAML parser (downstream tooling)
    # gets correct multi-line round-trip.
    if "\n" in value:
        indented = "\n".join(f"  {line}" for line in value.split("\n"))
        return f"|-\n{indented}"

    # Quote when the value would otherwise mis-parse as something
    # other than a plain string.
    risky = (
        not value
        or value[0] in "[](){}#&*!|>%@`,?-"
        or ":" in value
        or "---" in value
        or value.lower() in {"true", "false", "yes", "no", "null", "~"}
        or value.lstrip("-+").replace(".", "", 1).isdigit()
    )
    if risky:
        # Double-quoted scalar with backslash escaping.
        escaped = value.replace("\\", "\\\\").replace('"', '\\"')
        return f'"{escaped}"'
    return value


def _page_text(work: Work, content: str) -> str:
    """The whole text of a work's page: the frontmatter, a blank line, the content."""
    fm_lines = [
        "---",
        f"id: {_serialize_yaml_value(work.id)}",
        f"title: {_serialize_yaml_value(work.title)}",
        f"type: {_serialize_yaml_value(work.type)}",
        f"created_at: {work.created_at.isoformat()}",
        f"session_id: {_serialize_yaml_value(work.session_id)}",
        f"word_count: {work.word_count}",
        f"summary: {_serialize_yaml_value(work.summary)}",
        "---",
        "",
        content,
    ]
    return "\n".join(fm_lines)


def write_markdown(persona_dir: Path, work: Work, *, content: str, keep_backups: bool = True) -> Path:
    """Write a work as <persona_dir>/data/works/<id>.md with frontmatter.

    Returns the absolute path written. Creates the works/ subdir if missing.
    Atomic with a backup chain (``save_with_backup_text``) —
    concurrent writes won't tear and the prior version is preserved as .bak1.
    ``keep_backups=False`` leaves the chain alone: the page replaced is a damaged one.
    """
    dest = _work_path(persona_dir, work.id)
    dest.parent.mkdir(parents=True, exist_ok=True)
    save_with_backup_text(
        dest, _page_text(work, content), backup_count=_BACKUP_COUNT, keep_backups=keep_backups, persona_dir=persona_dir
    )
    return dest


def read_markdown(persona_dir: Path, work_id: str) -> tuple[Work, str]:
    """Read a work's frontmatter + content. Raises FileNotFoundError if missing.

    Returns (Work, content). Frontmatter parsing is permissive: keys with
    empty values become None; word_count is coerced to int.

    A damaged page (an empty one too, and one whose header cannot be read) comes
    back from its newest valid backup (#838 3.10). With none it is written anew
    from the works database (:func:`_write_anew`), and ValueError says when that
    cannot be done.
    """
    path = _work_path(persona_dir, work_id)
    if not path.exists():
        raise FileNotFoundError(f"work not found: {path}")
    # the default is not blank so that an empty page counts as damaged; it is never written over a page (reset=False), and the
    # exists() check above keeps a missing page from being written. Accepted: a page goes between only when another read moves a
    # damaged one aside just then (`_write_anew`, nothing saved for it, which the tools do not reach: they ask for the row first)
    res = read_text_result(path, default=_no_page, reset=False, persona_dir=persona_dir, validate=_parse_markdown)
    if res.outcome == "defaulted":
        return _write_anew(persona_dir, work_id, path, res.kind)
    return _parse_markdown(res.data)


def _no_page() -> str:
    return "?"


def _write_anew(persona_dir: Path, work_id: str, path: Path, kind: str | None) -> tuple[Work, str]:
    """A damaged page with no valid backup (#838 3.10, B73): write it from the works database, which holds the header's fields
    and the full text. The damaged page is kept in ``damaged_files/`` and never becomes a backup. With nothing saved for it,
    damaged bytes are moved there and a page that still reads as text (``kind`` ``schema``) stays. While the database cannot be
    asked the page stays. ValueError in every case but the first; the next read tries again.

    The page stays where it is until the new one replaces it, so a stop in between leaves it for the next read. Accepted (#838
    P4): the read's "no valid copy" row goes before the row of this repair; a write that fails leaves one more kept copy at
    every read."""
    db = works_db_path(persona_dir)
    try:
        if stat_path(db) is None:  # opening would make an empty one, which holds nothing
            raise FileNotFoundError(f"no works database at {db}")
        saved = WorksStore(db).saved_page(work_id)
        # an older database that could not be merged yet may hold the work: nothing found then is no answer
        unmerged = saved is None and stat_path(persona_dir / "data" / WORKS_DB_FILENAME) is not None
    except (*DATABASE_FAULTS, OSError, BrainIntegrityError, ValueError) as exc:
        raise ValueError(
            f"your saved page is damaged, and the works database cannot be read. The page is left as it is: {path}"
        ) from exc
    if unmerged:
        raise ValueError(
            "your saved page is damaged, and your older works database is not merged yet, so the page cannot be written "
            f"again. It is left as it is: {path}"
        )
    if keep_aside_decision(path, persona_dir) is not KeepAside.PERSONA:
        raise ValueError(f"your saved page is damaged and is outside your own folder. It is left as it is: {path}")
    now = datetime.now(UTC)
    stamp = _filename_safe_timestamp(now)
    if saved is not None:
        work, content = saved
        # What a refusal here leaves broken is issue 988.
        try:  # the read's own check: a saved text that would read as damaged again is not written, or every read would
            page = check_text(_page_text(work, content).encode("utf-8"), _no_page, _parse_markdown)
        except (BadContentError, ValueError) as exc:
            raise ValueError(
                f"your saved page is damaged, and the saved text does not make a good page. It is left as it is: {path}"
            ) from exc
        kept = link_aside(path, persona_dir, stamp).relative_to(persona_dir).as_posix()
        write_markdown(persona_dir, work, content=content, keep_backups=False)
        detail = f"the works page was damaged and was written again from the works database; the damaged one is kept at {kept}"
    elif kind != "schema":
        kept = move_aside(path, persona_dir, stamp).relative_to(persona_dir).as_posix()
        days = dev_constants.DAMAGED_FILES_MAX_AGE_DAYS
        detail = f"{path} is damaged and there is nothing to write it anew from; it was moved to {kept} and is kept for {days} days"
    else:
        raise ValueError(
            f"the top part of your saved page is damaged, and the works database holds nothing for it. It is left as it is: {path}"
        )
    logger.warning("%s: %s", path, detail)
    report_anomaly(
        persona_dir,
        BrainAnomaly(
            timestamp=now,
            file=path.name,
            kind="schema_mismatch" if kind == "schema" else "json_parse_error",
            action="kept_aside",
            quarantine_path=kept,
            likely_cause="unknown",
            detail=detail,
        ),
    )
    if saved is None:
        raise ValueError(
            f"your saved page is damaged, and the works database holds nothing for it. The damaged page was moved to "
            f"{persona_dir / kept} and is kept for {dev_constants.DAMAGED_FILES_MAX_AGE_DAYS} days."
        )
    return _parse_markdown(page)


def _parse_markdown(text: str) -> tuple[Work, str]:
    """Split a markdown-with-frontmatter string into (Work, content)."""
    if not text.startswith("---\n"):
        raise ValueError("missing frontmatter opening delimiter")
    rest = text[4:]
    end = rest.find("\n---\n")
    if end < 0:
        raise ValueError("missing frontmatter closing delimiter")
    fm_block = rest[:end]
    content = rest[end + 5 :]
    # Strip a single leading blank line between frontmatter and content
    if content.startswith("\n"):
        content = content[1:]

    fields: dict[str, str | None] = {}
    fm_lines = fm_block.split("\n")
    i = 0
    while i < len(fm_lines):
        line = fm_lines[i]
        if ":" not in line:
            i += 1
            continue
        key, _, raw_value = line.partition(":")
        key = key.strip()
        value = raw_value.strip()

        # Audit 2026-05-07 P3-6: handle the new YAML serializer's
        # block scalar (|-) and double-quoted strings.
        if value == "|-":
            # Literal block scalar — collect indented continuation
            # lines until we hit a non-indented line.
            block_lines: list[str] = []
            i += 1
            while i < len(fm_lines):
                nxt = fm_lines[i]
                if nxt.startswith("  "):
                    block_lines.append(nxt[2:])
                    i += 1
                else:
                    break
            fields[key] = "\n".join(block_lines) if block_lines else None
            continue
        if len(value) >= 2 and value[0] == '"' and value[-1] == '"':
            # Double-quoted scalar — unescape \" and \\.
            value = value[1:-1].replace('\\"', '"').replace("\\\\", "\\")
        fields[key] = value if value else None
        i += 1

    required = {"id", "title", "type", "created_at", "word_count"}
    missing = required - {k for k, v in fields.items() if v is not None}
    if missing:
        raise ValueError(f"frontmatter missing required keys: {sorted(missing)}")

    word_count_raw = fields["word_count"]
    assert word_count_raw is not None  # required check above
    work = Work.from_dict(
        {
            "id": fields["id"],
            "title": fields["title"],
            "type": fields["type"],
            "created_at": fields["created_at"],
            "session_id": fields.get("session_id"),
            "word_count": int(word_count_raw),
            "summary": fields.get("summary"),
        }
    )
    return work, content
