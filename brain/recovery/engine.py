"""Recovery engine."""
from __future__ import annotations

import logging
import shutil
import sqlite3
import time
from collections.abc import Callable, Iterator
from contextlib import closing, nullcontext
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, NamedTuple

from brain import dev_constants
from brain.emotion import vocab_heal_marker
from brain.emotion.vocabulary import VOCABULARY_FILENAME
from brain.emotion.vocabulary_file import vocabulary_path
from brain.forgetting import graveyard
from brain.health import damage_note, question_notice
from brain.health.integrity_retry import DATABASE_FAULTS
from brain.health.json_io import DryRunReads, Recovery, read_json, write_json
from brain.memory.hebbian import HebbianMatrix
from brain.memory.store import Memory, MemoryStore, _coerce_utc
from brain.paths import kindled_name
from brain.recovery.report import RecoveryReport
from brain.recovery.source_reader import _memory_of, read_source_edges, read_source_memories
from brain.utils.damaged_files import UNTIL_DAY_PATTERN, kept_until, until_day, until_words
from brain.utils.file_ops import stat_path
from brain.utils.log_throttle import without_messages
from brain.utils.sqlite_open import (
    PAIR_DATABASES,
    DatabaseFile,
    RowTally,
    copy_database,
    database_file_state,
    decoded_text,
    look_before_connect,
    open_copy_source,
    remove_database_files,
    untouched_uri_options,
)
from brain.utils.time import local_display, parse_filename_safe_timestamp

logger = logging.getLogger(__name__)


@dataclass
class RestorePlan:
    mode: str = "source"
    missing: dict[str, Memory] = field(default_factory=dict)
    unfade: dict[str, str] = field(default_factory=dict)
    missing_summaries: dict[str, Memory] = field(default_factory=dict)
    source_edges: list = field(default_factory=list)
    graveyard_neighbors: dict = field(default_factory=dict)
    skipped_no_timestamp: int = 0
    accessed: dict = field(default_factory=dict)  # the source's last access of each row read, as stored
    unmade: bool = False  # a row read from the source that the copy lacks makes no memory (set by a comparison)


def _build_restore_plan(
    persona_dir: Path,
    *,
    source_dir: Path | None,
    dry_reads: DryRunReads | None = None,
    read_only: bool = False,
    unread: list[str] | None = None,
    tally: RowTally | None = None,
    restored: tuple[Path, Path | None] | None = None,
) -> RestorePlan:
    """``dry_reads`` is a dry run's collector; ``read_only`` (the wizard's preflight) writes no alarm-log row, as a dry run
    does not either. ``unread`` (a damaged ``source_dir``) is the source readers', and so is ``tally``, which is left with the
    rows of the memories this plan adds, and of those left out that the persona does not have.

    ``restored`` (the comparison before a restore, B65; with ``source_dir`` and ``unread``): the (memories, links) files that
    stand for the persona's, the finished copies; ``source_dir`` then holds the damaged files in place and nothing of the
    persona's own databases is opened. ``missing`` leaves out what does not count (deleted, or held under another id), and
    ``source_edges`` is only the links the copy lacks whose two memories are in the copy or in ``missing``; with no links file
    (the links are not to be counted) it is empty."""
    read_only = read_only or dry_reads is not None
    if restored is None:
        store = MemoryStore(persona_dir / "memories.db", dry_reads=dry_reads)
        try:
            rows = store._conn.execute("SELECT id, state FROM memories").fetchall()
        finally:
            store.close()
    else:
        rows = _finished_rows(restored[0], "SELECT id, state, created_at, content FROM memories")
    current_ids = {r["id"] for r in rows}
    faded_ids = {r["id"] for r in rows if r["state"] == "fading"}
    if source_dir is None:
        plan = RestorePlan(mode="graveyard")
        store = MemoryStore(persona_dir / "memories.db", dry_reads=dry_reads)
        try:
            rows = store._conn.execute("SELECT id FROM memories").fetchall()
        finally:
            store.close()
        current_ids = {r["id"] for r in rows}
        for entry in graveyard.read_all(persona_dir, read_only=read_only):
            mid = entry.get("memory_id")
            if not mid or mid in current_ids:
                continue
            created_raw = entry.get("created_at_iso")
            if not created_raw:
                plan.skipped_no_timestamp += 1
                continue
            try:
                created = datetime.fromisoformat(created_raw.replace("Z", "+00:00"))
            except (ValueError, AttributeError, TypeError):
                plan.skipped_no_timestamp += 1
                continue
            plan.missing_summaries[mid] = Memory.from_stored_row(
                id=mid,
                content=entry.get("summary") or "",
                memory_type=entry.get("memory_type") or "conversation",
                domain=entry.get("domain") or "us",
                created_at=created,
                emotions=dict(entry.get("emotion_at_ingest") or {}),
            )
            plan.graveyard_neighbors[mid] = [
                (nid, float(w)) for nid, w in (entry.get("hebbian_neighbors") or [])
            ]
        return plan
    plan = RestorePlan(mode="source")
    comparing = restored is not None
    if not comparing:
        plan.source_edges = read_source_edges(source_dir, unread=unread)
    memories = read_source_memories(
        source_dir, unread=unread, tally=tally, accessed=plan.accessed, comparing=comparing
    )
    for mid, mem in memories.items():
        if mid not in current_ids:
            plan.missing[mid] = mem
        elif mid in faded_ids:
            # never a summary over a full text: a faded source memory has its full text in the snapshot, or not at all
            full = mem.content_snapshot if mem.state == "fading" else mem.content
            if full:
                plan.unfade[mid] = full
    if tally is not None:
        tally.replaced[:] = [row for row in tally.replaced if row[1] in plan.missing]
        tally.left_out[:] = [row for row in tally.left_out if row[1] not in current_ids]
    if comparing:
        plan.unmade = any(mid not in current_ids and mid not in memories for mid in plan.accessed)
        _leave_out_twins(plan, rows)
        _leave_out_deleted(persona_dir, plan)
        if restored[1] is not None:
            present = {tuple(r) for r in _finished_rows(restored[1], "SELECT memory_a, memory_b FROM hebbian_edges")}
            valid = current_ids | plan.missing.keys()
            plan.source_edges = [
                (a, b, w)
                for a, b, w in read_source_edges(source_dir, unread=unread, comparing=True)
                if (a, b) not in present and a != b and a in valid and b in valid
            ]
    return plan


def _finished_rows(path: Path, query: str) -> list[sqlite3.Row]:
    """The rows of a finished copy, read so that no file is left beside it: the swap refuses then."""
    with closing(open_copy_source(path, untouched_uri_options(path))) as conn:
        conn.row_factory = sqlite3.Row
        conn.text_factory = decoded_text
        return conn.execute(query).fetchall()


def not_deleted(persona_dir: Path, rows: list[dict], base: Path) -> set[str]:
    """The ids of the memory ``rows`` that neither of the add-back's two checks leaves out of the database ``base``: forgotten or
    merged by the app's lists (`_leave_out_deleted`), or held under another id (`_leave_out_twins`). For the rows the salvage
    asks about (#838 B87Q)."""
    plan = RestorePlan()
    for row in rows:
        # that reader takes no memory with an empty text, which a row may have: its own text is put back for the checks
        memory = _memory_of({**row, "content": row["content"] or "-"})
        if memory is not None:
            memory.content = row["content"]
            plan.missing[memory.id] = memory
            plan.accessed[memory.id] = row.get("last_accessed_at")
    _leave_out_deleted(persona_dir, plan)
    _leave_out_twins(plan, _finished_rows(base, "SELECT created_at, content FROM memories"))
    return set(plan.missing)


def _leave_out_twins(plan: RestorePlan, rows: list[sqlite3.Row], tally: RowTally | None = None) -> None:
    """A memory that ``rows`` (the copy's, or at a yes those the database holds by then) hold with the same time and text under
    another id does not count: the fault changed its id."""
    wanted = {mem.content for mem in plan.missing.values()}
    held = set()
    for row in rows:
        if row["content"] in wanted:
            try:
                held.add((_coerce_utc(row["created_at"]), row["content"]))
            except (ValueError, TypeError):
                pass
    plan.missing = {mid: m for mid, m in plan.missing.items() if (m.created_at, m.content) not in held}
    if tally is not None:
        tally.replaced[:] = [row for row in tally.replaced if row[1] in plan.missing]


def _leave_out_deleted(persona_dir: Path, plan: RestorePlan, tally: RowTally | None = None) -> None:
    """Take out of ``plan.missing`` what the app's own records show as deleted (B65): a line in the list of forgotten memories,
    or in the dedup sweep's archive, later than the memory's last access in the damaged file. One that came back since was
    accessed later: every way back under the old id sets the last access. So an empty one, of a memory never recalled, counts as
    deleted with any line. A date that cannot be read, on either side, counts as not deleted; so does a list that cannot be
    read.

    Accepted edge (P4): a memory forgotten a second time with the same text gets no second line in the list
    (`graveyard.append`), so it is dated by the first, and is then offered."""
    from brain.engines.dedup_sweep import removed_lines  # loads the consolidation engine

    deleted: dict[str, datetime] = {}

    def forgotten() -> Iterator[tuple[object, object]]:
        for entry in graveyard.read_all(persona_dir):
            yield entry.get("memory_id"), entry.get("forgotten_at_iso")

    for lines in (forgotten(), removed_lines(persona_dir)):
        try:
            for mid, when in lines:
                if isinstance(mid, str) and mid in plan.missing:
                    try:
                        at = _coerce_utc(when)
                    except (ValueError, TypeError):
                        continue
                    deleted[mid] = max(at, deleted.get(mid, at))
        except Exception:  # noqa: BLE001 - a list that cannot be read counts as empty
            logger.warning("a list of deleted memories of %s cannot be read", persona_dir.name, exc_info=without_messages())

    def is_deleted(mid: str) -> bool:
        if mid not in deleted:
            return False
        accessed = plan.accessed.get(mid)
        if accessed is None or accessed == "":
            return True
        try:
            return deleted[mid] > _coerce_utc(accessed)
        except (ValueError, TypeError):
            return False

    gone = {mid for mid in plan.missing if is_deleted(mid)}
    plan.missing = {mid: m for mid, m in plan.missing.items() if mid not in gone}
    if tally is not None:
        tally.replaced[:] = [row for row in tally.replaced if row[1] not in gone]


class Found(NamedTuple):
    """What only the damaged file in place holds (B65). ``unsure``: it cannot be told whether unrecorded changes are lost."""

    memories: int
    links: int
    unsure: bool


def compare_with_copy(persona_dir: Path, memories: Path, links: Path | None, source: Path | None = None) -> Found:
    """Compare the damaged pair in place with the finished copies ``memories`` and ``links`` (None: the links in place do not
    pass the repair's look and are not counted), by the add-back's own comparison. The files are only read; nothing is raised.
    With ``source`` (a salvage's hourly copies, B94) the folder ``source`` is compared instead of the pair in place, and
    ``links`` None means that there are no links to compare, so nothing is unsure for it.

    What it cannot find, lost when no record holds it (accepted, S15, S26; P4): a change of a memory that both files hold, a
    deletion, a change of a link's weight, the links of a damaged ``hebbian.db``, the tuning results in other tables of
    ``memories.db``, and what stood only in a part that cannot be read. The reading gives up at the first fault that is not the
    file's; nothing more is done for a failing disk (S173)."""
    unread: list[str] = []
    try:
        plan = _build_restore_plan(
            persona_dir,
            source_dir=source or persona_dir,
            read_only=True,
            unread=unread,
            restored=(memories, links),
        )
    except Exception:  # noqa: BLE001 - a comparison that fails never stops the repair
        logger.warning("repair: %s could not be compared with its copy", persona_dir.name, exc_info=without_messages())
        return Found(0, 0, True)
    if unread:
        logger.warning("repair: comparing %s, %d part(s) could not be read: %s", persona_dir.name, len(unread), unread[:5])
    return Found(len(plan.missing), len(plan.source_edges), bool(unread) or plan.unmade or (source is None and links is None))


def _repair_edges(persona_dir: Path, plan: RestorePlan) -> tuple[int, int]:
    """Restore recoverable edges, then prune any edge still dangling.

    Returns (edges_repaired, edges_pruned_unrecoverable). Runs AFTER memory
    restores so endpoints exist; the final prune is the only place we delete
    dangling edges, and only once restoration can no longer save them.
    """
    store = MemoryStore(persona_dir / "memories.db")
    try:
        valid = {r["id"] for r in store._conn.execute("SELECT id FROM memories")}
    finally:
        store.close()

    hebbian = HebbianMatrix(persona_dir / "hebbian.db")
    repaired = 0
    pruned = 0
    try:
        if plan.mode == "source":
            repaired = sum(1 for _ in _link(hebbian, plan, valid))
        else:
            for mid, neighbours in plan.graveyard_neighbors.items():
                if mid not in valid:
                    continue
                for nid, w in neighbours:
                    if nid in valid and hebbian.ensure_edge(mid, nid, w):
                        repaired += 1

        rows = hebbian._conn.execute(
            "SELECT DISTINCT memory_a FROM hebbian_edges "
            "UNION SELECT DISTINCT memory_b FROM hebbian_edges"
        ).fetchall()
        referenced = {r[0] for r in rows}
        for mid in referenced - valid:
            pruned += hebbian.remove_memory(mid)
    finally:
        hebbian.close()
    return repaired, pruned


def _link(hebbian: HebbianMatrix, plan: RestorePlan, valid: set[str]) -> Iterator[tuple[str, str]]:
    """Make each of the source's links whose two memories are in ``valid`` and that is not there yet, giving each as it is
    made: a caller that collects them knows what was written before a later write failed."""
    for a, b, w in plan.source_edges:
        if a in valid and b in valid and hebbian.ensure_edge(a, b, w):
            yield a, b


def _memory_ids(store: MemoryStore) -> set[str]:
    return {r["id"] for r in store._conn.execute("SELECT id FROM memories")}


def _take_out_unused_links(persona_dir: Path, store: MemoryStore, made: list[tuple[str, str]]) -> None:
    """Take out of the links that a yes wrote those of a memory that did not get in (B95, S27). Never raises, so that a fault
    that ended the yes stands.

    Accepted edge (P4): when this fails, or the process is killed, such links stay with no memory, which loses nothing: a killed
    yes is carried out again at the next start and adds the memory under them; a memory the store refuses is never added."""
    if not made:  # nothing to take out, and no warning about links where the fault came before any was made
        return
    try:
        ids = _memory_ids(store)
        unused = [pair for pair in made if not ids.issuperset(pair)]
        if unused:
            with closing(HebbianMatrix(persona_dir / "hebbian.db")) as hebbian:
                for a, b in unused:  # the first failure ends it: each write can wait long for a held file
                    hebbian.remove_edge(a, b)
    except Exception as exc:  # noqa: BLE001  # json-io: ok -- #838 8.7 step 3 [B95]: the links stay, which loses nothing
        logger.warning("add-back: links of memories that were not added could not be taken out (%s)", exc)


def _create_missing(store: MemoryStore, plan: RestorePlan, unread: list[str] | None = None) -> dict[str, int]:
    """``unread`` (a damaged source): a memory the store refuses is left out and noted there, the others are still made."""
    counts = {"restored_full": 0, "restored_summary": 0}
    now = datetime.now(UTC)
    for count, memories in (("restored_full", plan.missing), ("restored_summary", plan.missing_summaries)):
        for mem in memories.values():
            mem.last_accessed_at = now
            try:
                # a restore keeps the names it had: it must not lose a feeling
                store.create(mem, fold=False, check_names=False)
            except (ValueError, TypeError, OverflowError) as exc:
                if unread is None:
                    raise
                unread.append(str(exc))
                continue
            counts[count] += 1
    return counts


# ---------------------------------------------------------------------------------------------------------------
# The add-back offer of a restore (#838 spec 6.5, 8.7 step 3): when the replay could not run, or when the damaged file holds
# what the replayed copy lacks
# ---------------------------------------------------------------------------------------------------------------


class AddBack(NamedTuple):
    """The question of an add-back, as the repair holds it until it is written."""

    name: str  # its entry in the notice: a kept folder, persona-relative
    why: str
    found_at: str | None
    compared: bool  # made from a comparison (after a full replay, or of an unused copy): its yes leaves out what was deleted
    folders: frozenset[str]  # every kept-aside folder of this finding, persona-relative
    unused: bool = False  # of a salvage's hourly copies (B94, issue 1022): its words replace those of a question that stands


def add_back_offer(
    persona_dir: Path,
    name: str,
    folders: frozenset[str],
    copied: str,
    lost: str | None,
    *,
    unused: bool = False,
    by_record: bool = True,
    replayed: bool = False,
) -> AddBack:
    """The offer to add the memories of the damaged ``memories.db`` back, made before the repair moves it, so its words hold
    before and after the swap. ``folders`` are the kept-aside folders, ``name`` one of them, ``copied`` the copy's time,
    ``lost`` why the logged changes cannot be redone; None when they were, and the comparison found what only the damaged file
    holds. With ``unused`` the offer is of what only a salvage's unused hourly copy holds, made at ``copied`` (``lost`` None,
    #838 8.11, B94), or, ``replayed``, of both copies with the logged changes on them (issue 1022). The day in the words is set
    where they are written (`_with_day`)."""
    try:
        note = damage_note.read_note(persona_dir)
    except (OSError, ValueError):  # json-io: ok -- #838 spec 8.5: then this is taken for new damage
        note = {}
    found_at = note.get("found_at")
    kindled = kindled_name(persona_dir)
    if unused:
        dated = f" of {copied}" if by_record else f", dated {copied} by the file itself"
        if replayed:
            opening = (
                f"Some of {kindled}'s memories, or links between them, are missing after the repair. The hourly backup{dated}"
                f"{'' if by_record else ','} and the changes recorded after it still hold them."
            )
        else:
            opening = (
                f"The repair of {kindled}'s memories did not use the hourly copy{dated}. That copy, or the old file that is "
                "replaced, holds memories or links between memories that the repaired database does not have."
            )
        why = (
            f"{opening} Add them back? Memories that were deleted on purpose may come back, except those the app recorded as "
            "forgotten or merged. Some may be older than what you have now, or carry damage that the app cannot detect. "
            "If you say no, the app will ask again the next time it starts, until the copy is deleted on "
            f"{until_words(name).removeprefix(' until ')}."
        )
        return AddBack(name, why, found_at, lost is None, folders, unused)
    db = persona_dir / "memories.db"
    if note.get("older") in PAIR_DATABASES:
        state = "had lost saved changes"
    elif any(database_file_state(persona_dir / member) is not DatabaseFile.PRESENT for member in PAIR_DATABASES):
        state = "were missing or empty"
    else:
        state = "were damaged"
    opening = (
        f"{kindled}'s memories, or the links between them ({db}), {state}. The memory database is put back from the hourly "
        f"copy of {local_display(copied)}"
    )
    paths = ", ".join(str(persona_dir / folder / "memories.db") for folder in sorted(folders))
    one = len(folders) == 1
    if one:
        kept = f"That file is kept{until_words(name)}, and this question goes away with it."
    else:
        kept = f"Those files are kept at least{until_words(name)}. This question goes away when they are deleted."
    files = "file" if one else "files"
    if lost is None:
        what = (
            f"{opening}, with the changes recorded after that. The file that is replaced also holds memories, or links between "
            f"memories, that the repaired database does not have.\nAdd back memories and links from the damaged or older "
            f"{files} ({paths})? Only those that are then missing are added."
        )
    else:
        what = (
            f"{opening}. The newest changes could not be redone ({lost}), so what was saved after that time may be missing.\n"
            f"Add back memories from the damaged or older {files} ({paths})? Only memories that are then missing are added."
        )
    why = (
        f"{what} An added memory can carry damage that the app cannot detect. {kept} If you say no, the app will ask again "
        "the next time it starts."
    )
    return AddBack(name, why, found_at, lost is None, folders, unused)


def _made(folder: str) -> datetime:
    """When the kept-aside folder ``folder`` was made, by its name; the earliest time there is for a name that is no stamp."""
    try:
        return parse_filename_safe_timestamp(Path(folder).name)
    except ValueError:
        return datetime.min.replace(tzinfo=UTC)


def _with_day(persona_dir: Path, why: str, folders: list[str] | frozenset[str]) -> str:
    """``why`` with the day on which the first of ``folders`` that holds a ``memories.db`` goes (`kept_until`, by the folder's
    date as it is now); of all of them while none holds one yet."""
    days = []
    for folder in [f for f in folders if stat_path(persona_dir / f / "memories.db") is not None] or folders:
        try:
            days.append(kept_until(Path(folder).name, folder=persona_dir / folder))
        except ValueError:
            continue
    return UNTIL_DAY_PATTERN.sub(until_day(min(days)).removeprefix(" until "), why) if days else why


def _question_of(files: dict[str, Any], found_at: str | None, name: str) -> str | None:
    """The entry of the add-back question of one finding: by the finding's time, else by ``name``, this repair's own."""
    for other, entry in files.items():
        if entry.get("question") == question_notice.ADD_BACK and (
            other == name or (found_at is not None and entry.get("found_at") == found_at)
        ):
            return other
    return None


def has_add_back(persona_dir: Path, found_at: object) -> bool:
    """Whether the question of the finding of ``found_at`` is in the notice. A notice that cannot be read holds none."""
    if not isinstance(found_at, str):
        return False
    try:
        return _question_of(question_notice.read(persona_dir)["files"], found_at, "") is not None
    except (OSError, ValueError):  # json-io: ok -- #838 spec 8.7: a fault of the notice never holds up the repair
        return False


def write_add_back(persona_dir: Path, offer: AddBack) -> None:
    """Write ``offer`` into the question notice: one question for one finding (#838 8.7, build answer B66). The one that is
    there takes the folders as well, keeps its answer, and takes the words and the kind of an offer after a log that could not
    be replayed, or of an unused copy (B94). ``OSError`` or ``ValueError`` when the notice cannot be read or written."""
    missing: list[bool] = []

    def change(data: dict[str, Any]) -> None:
        name = _question_of(data["files"], offer.found_at, offer.name)
        if name is None:
            missing.append(True)
            return
        entry = data["files"][name]
        if offer.unused or not offer.compared:
            entry["why"] = offer.why
            entry.pop("compared", None)
            if offer.compared:
                entry["compared"] = "yes"
        entry["folders"] = sorted({*(entry.get("folders") or [name]), *offer.folders})
        entry["why"] = _with_day(persona_dir, str(entry.get("why")), entry["folders"])

    question_notice.update(persona_dir, change)
    if missing:
        question_notice.offer(
            persona_dir,
            question_notice.ADD_BACK,
            offer.name,
            _with_day(persona_dir, offer.why, offer.folders),
            found_at=offer.found_at,
            folders=sorted(offer.folders),
            **({"compared": "yes"} if offer.compared else {}),  # which of the two kinds a yes answers
        )


def redate_add_backs(persona_dir: Path) -> None:
    """Write the day anew into each waiting add-back question, after a repair has moved the dates of the kept folders."""

    def change(data: dict[str, Any]) -> None:
        for name, entry in data["files"].items():
            if entry.get("question") == question_notice.ADD_BACK:
                entry["why"] = _with_day(persona_dir, str(entry.get("why")), entry.get("folders") or [name])

    question_notice.update(persona_dir, change)


def look_add_back(persona_dir: Path, name: str, entry: dict[str, Any]) -> str | None:
    """The offer stands while one of its kept folders holds a ``memories.db`` (spec 5.3 deletes them after their time)."""
    for folder in entry.get("folders") or [name]:
        if stat_path(persona_dir / folder / "memories.db") is not None:
            return str(entry.get("why"))
    return None


def _readings(persona_dir: Path, folders: list[str], db: str) -> list[tuple[list[tuple[Path, bool]], tuple[Path, bool] | None]]:
    """What a yes reads of ``db`` in ``folders``, one item for each different file (the same size and time is one file, also
    where the disk has no hard links), that of the newest folder first: the readings to make, each (folder, ``alone``: without
    the ``-wal`` beside it), and one to make when none of them worked.

    The file alone is an older state of what it holds with its ``-wal``, so where one of the folders that hold it has a ``-wal``
    with something in it, those are read, newest first; read by itself it would bring back what was deleted in that ``-wal``,
    and an older text. The file alone is read as well when it was written to after the ``-wal`` was set aside, and then first,
    else only when the reading with the ``-wal`` did not work."""
    same: dict[tuple[int, int], list[Path]] = {}
    for folder in sorted(folders, key=_made, reverse=True):
        found = stat_path(persona_dir / folder / db)
        if found is not None:
            same.setdefault((found.size, found.mtime_ns), []).append(persona_dir / folder)
    readings = []
    for (_size, written), group in same.items():
        logged = [f for f in group if (wal := stat_path(f / f"{db}-wal")) is not None and wal.size]
        if not logged:
            readings.append(([(group[0], False)], None))
            continue
        with_wal = [(f, False) for f in logged]
        if written > int(_made(logged[0].name).timestamp() * 1e9):
            readings.append(([(logged[0], True), *with_wal], None))
        else:
            readings.append((with_wal, (logged[0], True)))
    return readings


class PartlyAddedBack(sqlite3.DatabaseError):
    """A yes to adding memories back that could not be carried out in full: the text is the whole box for it."""


class _HeldFileError(Exception):
    """Another program holds a kept file just now: nothing more of that database is read, so that no older text is added."""


def _read_kept(
    persona_dir: Path,
    folders: list[str],
    db: str,
    reader: Callable[[Path, bool, Callable[[BaseException], bool]], bool],
    unread: list[str],
) -> tuple[bool, str | None]:
    """Run ``reader(folder, alone, held)`` over `_readings`; it only reads, keeps what it read, and gives whether the file gave
    something or had no fault. Nothing is written here: a fault of the database in place is no fault of the kept file. A file
    that can never be read is noted in ``unread`` and does not hold the others. Returns whether every different file was read,
    and the fault of a file that another program holds."""
    # inside: that module loads the offers, which load this one
    from brain.health.unreadable import database_is_held

    def read(folder: Path, alone: bool) -> bool:
        file = folder / db
        wal = file.with_name(f"{db}-wal")

        def held(exc: BaseException) -> bool:
            return database_is_held(file, exc) or database_is_held(wal, exc)

        try:
            return reader(folder, alone, held)
        except DATABASE_FAULTS as exc:
            if held(exc):
                raise _HeldFileError(str(exc)) from exc
            unread.append(str(exc))
            return False

    every = True
    for readings, otherwise in _readings(persona_dir, folders, db):
        worked = False
        try:
            for folder, alone in readings:
                worked |= read(folder, alone)
            if not worked and otherwise is not None:
                worked = read(*otherwise)
        except _HeldFileError as exc:
            return False, str(exc)
        every &= worked
    return every, None


def add_back(persona_dir: Path, name: str) -> str:
    """A yes: add the memories of the kept-aside databases that the restored one lacks and the links between memories that
    exist, from every folder the question names (`_readings`), each adding only what is still missing by then. All kept files are
    read first, then the links are written, for the memories that are there and those about to be added, and then the memories
    (B95): a forgetting pass judges a memory by its links too, so none is in without them. Nothing held is changed or un-faded,
    and nothing is pruned. A yes to the offer of a comparison also leaves out the memories that count as deleted (B65,
    `_leave_out_deleted`) and one that the database holds by then with the same time and text under another id (B77). Raises, so
    that the question stays, when a ``memories.db`` could not be read or a file is held just now. A held or failing
    ``hebbian.db``, kept or live, ends it before a memory is in; links that it wrote for a memory that did not get in are taken
    out (`_take_out_unused_links`).

    Accepted edges (P4): after a replay that could not run, a memory forgotten since the restore comes back, because the kept
    file still holds it (#838 6.5, S26, B47 Q4); the owner chose "Add only" knowing that, and it can fade again; a memory whose
    id the fault changed is then added under the changed one, so it is there twice until the dedup sweep merges it. The links
    are added whether or not the comparison counted them, so a link that had weakened away can come back and weakens again: one
    from an older or damaged ``hebbian.db``, or from an ordinary one when the link has weakened away in the file in place
    between the repair and the yes (B77).

    No forgetting pass runs while this runs: in the bridge it runs on the supervisor's one thread, which also runs that pass,
    and a start's look runs under the start lock before that thread exists.

    Accepted edge (P4): a live ``hebbian.db`` that cannot be written holds the memories back, as a ``memories.db`` that cannot
    be written does; if every yes fails until the kept folder goes, they are never added. It takes a fault of 14 days that each
    start tells the user of, and the other order trades it for a deletion without a word (B95).

    Accepted edge (P4, issue 1022): what is read from all kept folders is held at once, about 40 MB more for each further folder
    of 15,000 memories. On a computer that runs out of memory there, the system can end the app; links already written can then
    be left without their memory, and the next start carries the yes out again, which can end it again."""
    entry =question_notice.read(persona_dir)["files"].get(name, {})
    if look_add_back(persona_dir, name, entry) is None:
        return ""
    folders = entry.get("folders") or [name]
    compared = entry.get("compared") is not None
    unread: list[str] = []
    tally = RowTally.new()
    added = 0
    memories_read: list[tuple[dict[str, Memory], dict, RowTally]] = []
    links_read: list[list[tuple[str, str, float]]] = []

    def read_memories(folder: Path, alone: bool, held: Callable[[BaseException], bool]) -> bool:
        accessed: dict = {}
        rows = RowTally.new()
        faults = len(unread)
        found = read_source_memories(folder, unread=unread, tally=rows, accessed=accessed, alone=alone, held=held)
        memories_read.append((found, accessed, rows))
        return bool(found) or len(unread) == faults

    def read_links(folder: Path, alone: bool, held: Callable[[BaseException], bool]) -> bool:
        faults = len(unread)
        edges = read_source_edges(folder, unread=unread, alone=alone, held=held)  # which raises only for a held file
        links_read.append(edges)
        return bool(edges) or len(unread) == faults

    def lacking(store: MemoryStore, found: dict[str, Memory], accessed: dict, rows: RowTally) -> RestorePlan:
        there = store._conn.execute("SELECT id, created_at, content FROM memories").fetchall()
        ids = {r["id"] for r in there}
        plan = RestorePlan(missing={k: v for k, v in found.items() if k not in ids}, accessed=accessed)
        rows.replaced[:] = [row for row in rows.replaced if row[1] in plan.missing]
        if compared:
            _leave_out_deleted(persona_dir, plan, rows)
            _leave_out_twins(plan, there, rows)
        return plan

    every, held_fault = _read_kept(persona_dir, folders, "memories.db", read_memories, unread)
    # a hebbian.db that can never be read does not keep the question; a held one does, and no memory goes in before its links
    links_held = _read_kept(persona_dir, folders, "hebbian.db", read_links, unread)[1]
    if links_held is not None:
        held_fault = links_held
        memories_read.clear()
    made: list[tuple[str, str]] = []
    store = MemoryStore(persona_dir / "memories.db")
    try:
        coming = _memory_ids(store).union(*(lacking(store, *read).missing for read in memories_read))
        with closing(HebbianMatrix(persona_dir / "hebbian.db")) as hebbian:
            for edges in links_read:
                for pair in _link(hebbian, RestorePlan(source_edges=edges), coming):
                    made.append(pair)
        for found, accessed, rows in memories_read:
            added += sum(_create_missing(store, lacking(store, found, accessed, rows), unread).values())
            tally.replaced.extend(rows.replaced)
            tally.left_out.extend(rows.left_out)
        valid = _memory_ids(store)
    finally:
        _take_out_unused_links(persona_dir, store, made)
        store.close()
        vocab_heal_marker.clear(vocabulary_path(persona_dir))  # as after `nell recover`: their names are unchecked
    linked = sum(1 for pair in made if valid.issuperset(pair))
    # a mended memory that the store did not take was not added: it was left out; one left out of one folder can have come from
    # another
    tally.left_out.extend(row for row in tally.replaced if row[1] not in valid)
    tally.left_out[:] = [row for row in dict.fromkeys(tally.left_out) if row[1] not in valid]
    tally.replaced[:] = [row for row in dict.fromkeys(tally.replaced) if row[1] in valid]
    parts = []
    if added:
        parts.append("1 memory" if added == 1 else f"{added} memories")
    if compared and linked:  # links alone can be what was offered
        one = "1 link between memories" if linked == 1 else f"{linked} links between memories"
        parts.append(one)
    if parts:
        verb = "was" if len(parts) == 1 and (added or linked) == 1 else "were"
        counted = f"{' and '.join(parts)} {verb} added back."
    else:
        counted = "Nothing was added back."
    if unread:
        logger.warning("add-back of %s: %d part(s) could not be read: %s", persona_dir.name, len(unread), unread[:5])
    mended = []
    if tally.replaced:
        noun = "memory" if len(tally.replaced) == 1 else "memories"
        mended.append(f"In {len(tally.replaced)} {noun} a damaged value was replaced.")
    if tally.left_out:
        noun = "memory" if len(tally.left_out) == 1 else "memories"
        mended.append(f"{len(tally.left_out)} {noun} could be read but not added.")
    if not every or held_fault is not None:
        fault = held_fault or unread[0]
        raise PartlyAddedBack(
            " ".join(
                [
                    "Your yes to adding memories back could not be fully carried out, because some of the kept files could "
                    "not be read or are in use.",
                    counted,
                    *mended,
                    f"The problem: {fault}. The app will ask again the next time it starts.",
                ]
            )
        )
    said = [counted]
    if unread:
        said.append("Some of what the app kept could not be read or added, so some memories or links may still be missing.")
    return " ".join(said + mended)


def _apply_memory_restores(persona_dir: Path, plan: RestorePlan) -> dict[str, int]:
    store = MemoryStore(persona_dir / "memories.db")
    try:
        counts = {**_create_missing(store, plan), "unfaded": 0}
        for mid, original in plan.unfade.items():
            store.update(mid, content=original)
            store.set_active_clear_snapshot(mid)
            counts["unfaded"] += 1
    finally:
        store.close()
        # Memories are made with their names unchecked, also by a run that failed part-way: the next store-carrying load adds
        # back what her vocabulary lacks. Accepted edge (P4): a run that is killed leaves the marker until it is run again.
        vocab_heal_marker.clear(vocabulary_path(persona_dir))
    return counts


def run_recovery(
    persona_dir: Path,
    *,
    source_dir: Path | None,
    dry_run: bool = False,
    dry_reads: DryRunReads | None = None,
) -> RecoveryReport:
    """Backup → restore → repair → grace-refresh → report. ``dry_reads``: a ``--dry-run`` command's collector."""
    started = time.monotonic()
    if source_dir is not None and source_dir.resolve() == persona_dir.resolve():
        raise ValueError("--from must not be the persona being recovered")
    with question_notice.muted() if dry_run else nullcontext():  # a dry run notes no unreadable file either
        plan = _build_restore_plan(persona_dir, source_dir=source_dir, dry_reads=DryRunReads.of(dry_run, dry_reads, persona_dir))
    if dry_run:
        return RecoveryReport(
            persona=persona_dir.name, mode=plan.mode,
            source_dir=str(source_dir) if source_dir else None,
            memories_restored_full=len(plan.missing),
            memories_restored_summary=len(plan.missing_summaries),
            memories_unfaded=len(plan.unfade),
            memories_skipped_no_timestamp=plan.skipped_no_timestamp,
            edges_repaired=0, edges_pruned_unrecoverable=0,
            backup_path=None, elapsed_seconds=time.monotonic() - started, dry_run=True,
        )
    # The manifest is read BEFORE anything is changed (#461): it feeds a rewrite below, so a read it could not do must not look
    # like an empty manifest. HEAL restores a valid backup or resets the file (the damaged copy is kept aside under damaged_files/)
    # and an I/O fault raises, here, before the backup and the restores. Absent is a normal first write.
    p_manifest = persona_dir / "source-manifest.json"
    mdata: dict = read_json(p_manifest, default=dict, recover=Recovery.HEAL, expect=dict, persona_dir=persona_dir)
    # backup
    ts = datetime.now(UTC).strftime("%Y%m%dT%H%M%S")
    backup_dir = persona_dir / f"{dev_constants.RECOVER_BACKUP_PREFIX}{ts}"
    backup_dir.mkdir(parents=True, exist_ok=True)
    # Her vocabulary file is grown state, not derivable from memories.db
    # alone — back it up alongside the dbs so recover never silently drops a
    # persona's learned vocabulary (the warmth/crystallization bug).
    # The databases with the shared copy, which holds the write-ahead log's rows too, and with no integrity check: the copy
    # records each file as it is (#838 spec 8.10). One that cannot be copied stops the recovery with nothing restored.
    for name in (*PAIR_DATABASES, VOCABULARY_FILENAME):
        src_file = persona_dir / name
        if name == VOCABULARY_FILENAME:  # not a database: a byte copy
            if src_file.is_file():
                shutil.copy2(src_file, backup_dir / name)
            continue
        if not look_before_connect(src_file, "recover"):
            continue
        remove_database_files(backup_dir / name)  # a recovery in the same second reuses the folder
        try:
            with closing(open_copy_source(src_file)) as source:
                copy_database(source, backup_dir / name)
        except DATABASE_FAULTS as exc:
            raise sqlite3.DatabaseError(f"{src_file} could not be copied: {exc}. Nothing was restored.") from exc
    backup = str(backup_dir)
    # This open checks the links' integrity: a damaged hebbian.db stops the recovery before anything is applied, not half way
    # through. (memories.db was opened and checked by the plan.)
    HebbianMatrix(persona_dir / "hebbian.db").close()

    counts = _apply_memory_restores(persona_dir, plan)
    repaired, pruned = _repair_edges(persona_dir, plan)

    # grace-refresh
    from brain.felt_time.state import load_or_recover
    state, _ = load_or_recover(persona_dir)
    now_iso = datetime.now(UTC).isoformat().replace("+00:00", "Z")
    mdata["migrated_at_utc"] = now_iso
    mdata["lived_age_hours_at_migration"] = float(state.lived_age_hours)
    mdata["recovered_at"] = now_iso
    # The import record keeps the chain its fourth writer (migrator/report.py) keeps (#838 spec 7.2): `.bak1` holds the
    # record from before this recovery. [#838 E4] A restore from it returns the earlier `migrated_at_utc` and
    # `lived_age_hours_at_migration`, which ends the grace this write just refreshed; the spec accepts that cost (7.2).
    write_json(
        p_manifest, mdata, indent=2, fsync=False, backups=dev_constants.BACKUP_COPIES, persona_dir=persona_dir
    )

    return RecoveryReport(
        persona=persona_dir.name, mode=plan.mode,
        source_dir=str(source_dir) if source_dir else None,
        memories_restored_full=counts["restored_full"],
        memories_restored_summary=counts["restored_summary"],
        memories_unfaded=counts["unfaded"],
        memories_skipped_no_timestamp=plan.skipped_no_timestamp,
        edges_repaired=repaired, edges_pruned_unrecoverable=pruned,
        backup_path=backup, elapsed_seconds=time.monotonic() - started, dry_run=False,
    )


def preflight_recovery(persona_dir: Path, *, source_dir: Path | None) -> dict:
    """Pure read — what recovery WOULD do. Used by the wizard preflight."""
    with question_notice.muted():
        plan = _build_restore_plan(persona_dir, source_dir=source_dir, read_only=True)
    return {
        "mode": plan.mode,
        "missing": len(plan.missing) + len(plan.missing_summaries),
        "unfade": len(plan.unfade),
    }
