"""The repair process of a damaged database (#838 spec 8.5, 8.7): what ``nell supervisor repair`` runs. A rebuildable
database has no repair process: the bridge's maintenance pass calls :func:`put_back_rebuildable`, which uses the same swap.

In order: wait until nothing uses the databases (no command's run record, a free start lock), asking the bridge for its hard
exit and ending every command with a run record, the finder and its parents included, for as long as it waits; take the start
lock without waiting and hold it to the end; let this process open past the damage note; look whether what the note names is
still damaged, and remove the note with nothing changed when none of it is; restore each database that is from its verified
hourly copy, through temp files, keeping the damaged set in ``damaged_files/``; remove the note LAST; release
the lock and start the bridge. The memories and hebbian databases are restored together, whichever of the two is damaged, and the
changes logged after the copy are replayed onto the temp files (`sqlite_open.replay_change_log`). After a full replay the
damaged pair in place is compared with the finished copies (`recovery.compare_with_copy`, B65): what only the damaged file
holds, whatever left it out of the log, is told and offered back, at every attempt anew. When the replay cannot run in
full the window is asked, before any file is moved, whether the newer memories may be added back, the copies go back as they
are, the loss is reported, and the pair's logs are moved aside, so that the next open makes new ones that agree with the
restored counters. One damage has one question, which names every folder kept for it (`_HeldOffer`, build answer B66); a
further attempt whose files are already kept keeps none again (`_KeptAside`), and before the note goes the dates of the kept
folders move forward by the time the app was off (`_count_the_days`).

Before the first file of a database is moved the note says that the repair has begun on it (build answer B55): a repair that
finds this makes no look for it and starts over, because what lies in place can by then be a mixture, or the repair's own
copy, that passes every test. A database that is back, with all the steps after its swap done, leaves a note that stays. When the note
names one as older than the app's own records of it, the window is also told so and how to go back. While the note
exists every other open is refused, so an app never starts on a half-restored pair; a killed repair leaves the note, and the
next open that finds no repair running spawns a new one, which starts over. When what the look passes is gone, or holds no
entries, a row names it, the window is told (for one that is gone, and for a ``memories.db`` without a memory), and a ``-wal``
left beside a gone file is kept aside (build answer B61).

A database with no verified copy is salvaged (spec 8.11): what can be read of it, or of its hourly copy when nothing can, is
rebuilt in temp files, the note asks the user, and the repair waits, the start lock held, until the window's yes. A "no" leaves
the question there. Where the damaged pair has rows that look like memories or links and that no index confirms, a second
question after that yes offers them; its no goes on without them (B87Q). After the yes, what only the pair's copies with the
logged changes on them hold, or else a sound copy that the salvage did not use, is offered back by the add-back question (B94,
issue 1022). Then the damaged files and the copies are kept aside, the salvaged ones swapped in, the pair's logs moved aside and
the pair record written from the files in place.

Nothing is swapped before every temp file of a group has passed its checks. A failed attempt keeps the app stopped, sets the
note's state to "failed" and is tried again at ``dev_constants.DATABASE_REPAIR_RETRY_*_S``, with no cap. Before anything of a
database is changed, the repair asks whether all that it will move aside can be moved; behind a folder that is a link leading
outside the persona folder it cannot, and then nothing of that database changes. With such a folder, or a database nothing can
be read of, the note says "cannot be read or fixed" and the repair ends (the next start or first open tries again); no new
empty database takes the place of such a one. A ``hebbian.db`` that is gone is not one of them (build answer B53).

The temp files (``<name>.restore.tmp``) are made by the attempt and consumed by its renames. No failure removes them (only a
folder in the way of a change log does, before anything is swapped): a temp that is left says that its group's swap is not known
to be complete, which is how a note that can no longer be read is rebuilt. A copy is changed by no step but the salvage's
swap, which moves it away.

Accepted edges (#838 step 24, P4):
- a repair killed after the note is removed and before the bridge is up leaves the app stopped until it is started again;
- a second repair process spawned while the first was still waiting keeps waiting until the note is gone;
- a group whose restore was killed, or whose note could not be written, after its last step and before it left the note is
  restored once more by the next repair process, and keeps another set of files;
- a salvage killed between the swap and the removal of the note is done once more, from what it put there, and asks again;
- each start or first open of a database that stays unreadable is a full repair attempt (S81);
- ``hebbian.db`` gone with its copy, and with neither a change log nor a pair record, is made new without a word of links:
  nothing says that there ever were any (S120);
- nothing looks at the damaged files again between their reading and the yes, however long that takes: every open is refused
  by the note, and what another program put there meanwhile is kept aside with them;
- a salvaged database with text that was not UTF-8 holds replacement characters there;
- a repair that replayed nothing, killed after both renames and before the logs are kept aside, together with a note that no
  longer parses, leaves the old logs, and the next open finds the database behind its log and repairs it once more;
- a process whose run record could not be written is neither ended nor waited for (S39).

Accepted edges of ending the commands (build answer B35, P4):
- a chat in the terminal loses the reply under way, the message it answers and the figures it keeps only in memory (the turns
  before are saved), and a command can end before it has said why;
- a command or a bridge that cannot be ended, or that cannot be told for certain (no token, an unreadable record, a command this
  repair runs under), is waited for, the app off, and logged once;
- a bridge that a recorded command started and still runs under it (a terminal chat's) ends with that command's process tree,
  which can be before it takes its hard exit.

Accepted edges of a link (build answer B35, P4; the app makes none):
- a database in a folder that links outside the persona folder gets no hourly copy and no repair until the folder is back;
- when ``damaged_files/`` itself is a link to another disk, a repair that has side files or a change log to move fails and is
  tried again;
- a single database FILE that is a link is repaired: the damaged content is kept aside, the link becomes a plain file and the
  outside file is left as it was (the exception to S177: the app cannot run without the database). A linked member of the pair
  is restored like that when the other member is the damaged one.

Accepted edge of the restart (build answer B35, P4): a stop the user gives while no bridge runs is not seen by the retries, so
the app can still come up by itself.
"""

from __future__ import annotations

import errno
import logging
import shutil
import sqlite3
import time
from argparse import Namespace
from collections.abc import Callable
from contextlib import closing, suppress
from datetime import UTC, datetime, timedelta
from functools import partial
from pathlib import Path
from typing import NamedTuple

from brain import dev_constants
from brain.bridge import daemon, shutdown, state_file, stop_everything
from brain.health import damage_note, integrity_retry, question_notice
from brain.health.anomaly import AnomalyAction, BrainAnomaly, BrainIntegrityError
from brain.health.db_copy import record_entry
from brain.health.json_io import JsonFileError, Recovery, read_json, write_json
from brain.health.report import report_anomaly, report_io_fault
from brain.health.unreadable import database_is_held
from brain.kindled_link.store import KindledLinkStore
from brain.memory.hebbian import HebbianMatrix
from brain.memory.store import MemoryStore
from brain.paths import kindled_name
from brain.persona_config import PersonaConfig
from brain.recovery import engine as recovery
from brain.utils.atomic_write import copy_synced, fsync_dir
from brain.utils.damaged_files import (
    KeepAside,
    folder_date,
    keep_aside_decision,
    link_aside,
    move_aside,
    stamp_folders,
    until_words,
)
from brain.utils.file_lock import file_lock
from brain.utils.file_ops import (
    PathStat,
    delete_file,
    delete_tree,
    is_writable,
    make_dirs,
    replace_file,
    same_bytes,
    same_file,
    set_mtime_ns,
    stat_path,
)
from brain.utils.log_throttle import without_messages
from brain.utils.sqlite_open import (
    _CONTENT_FAULTS,
    PAIR_DATABASES,
    DatabaseFile,
    OpenProfile,
    ReplayImpossibleError,
    RowTally,
    Unconfirmed,
    _about_the_data,
    _change_log_path,
    check_database_file,
    choose_unconfirmed,
    copy_database,
    copy_holds_its_table,
    database_copy_path,
    database_file_state,
    database_holds_no_table,
    database_older_copy_path,
    end_put_back_refusal,
    is_not_the_files_fault,
    keep_existing_links,
    look_again_at_unread,
    look_before_connect,
    lost_changes,
    mark_repair_process,
    may_pass,
    mended_words,
    move_database_aside,
    open_copy_source,
    open_store_connection,
    put_unconfirmed,
    readable_counter,
    remove_database_files,
    replay_change_log,
    row_counts,
    salvage_database,
    set_change_log_aside,
    stored_counter,
    strict_wal_profile,
    untouched_uri_options,
)
from brain.utils.time import (
    _filename_safe_timestamp,
    iso_utc,
    lenient_utc,
    local_display,
    parse_filename_safe_timestamp,
)

logger = logging.getLogger(__name__)

_TEMP_SUFFIX = ".restore.tmp"  # ends in neither .db nor .db.bak1, so the walk of the databases skips it
_LINK_DATABASE = "kindled_link/kindled_link.db"
_LINKS_HELD = "; every link in it that could send is paused before it is put in place"  # the row's words (#838 B103)


class _NoVerifiedCopyError(Exception):
    """A group has no copy that can be restored: nothing of it is swapped."""


class _FolderInTheWayError(Exception):
    """A change log that would have to be moved aside is behind a folder that is a link; the error is that folder."""


def _note_there(persona_dir: Path, *, if_unseen: bool) -> bool:
    """``damage_note.note_exists``, with what it counts as here when it cannot be told (spec 8.5). A repair that already runs
    waits and tries on (True); the retry of the app's start goes on too (False)."""
    try:
        return damage_note.note_exists(persona_dir)
    except OSError:
        return if_unseen


def run_repair(persona_dir: Path, *, sleep: Callable[[float], None] = time.sleep) -> None:
    """Repair what the damage note of ``persona_dir`` names and start the app again. Returns at once when there is no note."""
    fd = _wait_for_the_databases(persona_dir, sleep)
    if fd is None:
        return
    offer = _HeldOffer(persona_dir, sleep)
    try:
        mark_repair_process()  # before the note is read, so that no note keeps the repair's own opens out
        repaired = _repair(persona_dir, offer)
    finally:
        daemon.release_lock(persona_dir, fd)
    if repaired:
        _start_the_app(persona_dir, offer.sleep)
    offer.finish()


def _sides(db: Path) -> list[str]:
    """The suffixes of the side files beside ``db`` that hold something of it: a ``-wal`` or ``-journal`` with bytes."""
    return [
        suffix
        for suffix in ("-wal", "-journal")
        if (side := stat_path(db.with_name(db.name + suffix))) is not None and side.size
    ]


def _moved_sides(persona_dir: Path, db: Path) -> tuple[Path | None, list[str]]:
    """The kept copy of ``db`` beside which lie the ``-wal`` or ``-journal`` that a salvage reads with it, moved there by a swap
    that then failed or was killed (spec 8.7, B83), and the kept folders (persona-relative) with one that is not read. It is
    looked up on the disk, so that a new process finds it too.

    A kept copy's side files are read only where the file in place is certainly the one kept there: a hard link, not written
    since the time in the folder's name (which is taken before anything is moved into it; the folder's own time moves at a
    reading), else a copy with the same bytes. A side file beside ``db`` with bytes in it comes first (`salvage_database`).
    Not read and named: every other, of a copy so proven or of a folder that is not older than the finding.

    Accepted edges (P4):
    - (issue 1022) with a hard link, the two clocks can disagree. A later write by another program that carries a time before the folder's
      name (a clock set back, a network disk whose clock is behind) is taken for none, and a file whose last write carries a
      later time than the name (the disk's clock ahead) is not proven: its ``-wal`` is not read and the folder is named;
    - a damage note made anew has a later time, so an unproven folder from before it is not named;
    - after a kill at or after the first rename, a database whose new file is in place is named although that file holds what
      was read;
    - a kept copy that cannot be read for the comparison fails the attempt, as other disk faults do."""
    live = stat_path(db)
    if live is None:
        return None, []
    since = lenient_utc(damage_note.noted_field(persona_dir, "found_at"))
    chosen = None
    to_name: list[tuple[Path, str]] = []
    for made, folder in sorted(stamp_folders(persona_dir), reverse=True):  # the newest first
        kept = folder / db.relative_to(persona_dir)
        if stat_path(kept) is None or not _sides(kept):
            continue
        proven = live.mtime_ns / 1e9 <= made.timestamp() if same_file(db, kept) else same_bytes(db, kept)
        if proven and chosen is None:
            chosen = kept
        if proven or since is None or made >= since:
            to_name.append((kept, f"{dev_constants.DAMAGED_FILES_DIRNAME}/{folder.name}"))
    beside_live = _sides(db)
    unread = []
    for kept, folder_name in to_name:
        for suffix in _sides(kept):
            read = db if suffix in beside_live else chosen
            there = None if read is None else read.with_name(read.name + suffix)
            if there is None or stat_path(there) is None or not same_bytes(there, kept.with_name(kept.name + suffix)):
                unread.append(folder_name)
                break
    return chosen, unread


class _KeptAside:
    """What one repair process, or the bridge in its put-backs, has kept aside, or has put in place itself, so that a further
    attempt copies no unchanged kept file again, except into a new set (spec 8.5, 8.7, build answers B66, B83, B96): a repair
    that fails for days keeps one set, also at a ``-wal`` that cannot be moved, and what is kept only later goes beside the
    kept copy it belongs to (:meth:`folder`)."""

    def __init__(self) -> None:
        # (database or hourly copy, the key of the file that was in place) -> where it is kept, with the size and time of the
        # kept file as it was made (a disk can keep coarser times); for a file that was put there, whether the change log was
        # replayed into it
        self._known: dict[tuple[Path, tuple[int, int, int]], tuple[Path, int, int] | bool] = {}
        self.last: dict[Path, Path] = {}  # database or hourly copy -> where its file was last kept
        self.folders: set[str] = set()  # the folders of damaged_files/ filled by this process, persona-relative

    def kept(self, path: Path, key: tuple[int, int, int], where: Path) -> None:
        made = stat_path(where)
        self._known[path, key] = (where, made.size, made.mtime_ns)
        self.last[path] = where

    def put(self, db: Path, key: tuple[int, int, int], replayed: bool) -> None:
        self._known[db, key] = replayed

    def forget_put(self, databases: list[Path], *, replayed_only: bool = False) -> None:
        """A file put at one of ``databases`` (``replayed_only``: one with the change log in it) is kept like any other."""
        self._known = {
            (path, key): known
            for (path, key), known in self._known.items()
            if path not in databases or not isinstance(known, bool) or (replayed_only and not known)
        }

    def holds(self, path: Path, live: PathStat, dated: Path | None = None) -> bool:
        """Whether the file ``live`` at ``path`` has a kept copy (under ``dated``, when given) that is as it was made."""
        known = self._known.get((path, live.key))
        if not isinstance(known, tuple) or (dated is not None and not known[0].is_relative_to(dated)):
            return False
        there = stat_path(known[0])
        return there is not None and (there.size, there.mtime_ns) == known[1:]

    def keep_copy(self, persona_dir: Path, copy: Path, stamp: str) -> None:
        """Keep ``copy``, a database's copy, in the dated folder ``stamp``, unless it is kept there already."""
        live = stat_path(copy)
        if live is not None and self.holds(copy, live, persona_dir / dev_constants.DAMAGED_FILES_DIRNAME / stamp):
            return
        where = link_aside(copy, persona_dir, stamp)
        self.kept(copy, live.key, where)

    def folder(self, persona_dir: Path, databases: list[Path]) -> str | None:
        """The stamp of the dated folder that a further attempt on ``databases`` adds to: the one of their kept copy, else of
        a kept hourly copy. None, for a new set, when there is none, or when the folder has a file of a name that would have
        to go there: a ``-wal`` or ``-journal`` joins a kept database only while the file in place is that very file."""
        paths = [*databases, *(database_copy_path(db) for db in databases)]
        home = next((self.last[path] for path in paths if path in self.last), None)
        if home is None:
            return None
        root = persona_dir / dev_constants.DAMAGED_FILES_DIRNAME
        dated = root / home.relative_to(root).parts[0]
        for db in databases:
            live = stat_path(db)
            sides = _sides(db)
            if live is not None and not self.holds(db, live, dated):
                names = ["", "-wal", "-journal"]  # the file goes there, so nothing of an older one may be beside it
            elif live is not None:
                names = sides
            else:
                names = ["", *sides] if sides else []
            kept = dated / db.relative_to(persona_dir)
            if any(stat_path(kept.with_name(kept.name + suffix)) is not None for suffix in names):
                return None
        return dated.name

    def already(self, databases: list[Path]) -> bool:
        """Whether every file in place is one that is kept, and still lies where it was kept, or that was put there, unchanged
        (the same file, size and time) with nothing in a ``-wal`` or a ``-journal``."""
        for db in databases:
            if _sides(db):
                return False
            live = stat_path(db)
            if live is None:
                continue
            if not isinstance(self._known.get((db, live.key)), bool) and not self.holds(db, live):
                return False
        return True


class _HeldOffer:
    """The add-back question of one repair process (spec 8.7, build answers B52, B66, B94): one for the damage, naming every
    folder kept for it, written before the pair's files are moved, and when it cannot be written kept here and tried again at the
    repair's delays until it is written or the kept folders are gone. It holds up nothing: the repair goes on, and waits for it
    alone only after the app is started, with no start lock and no run record. :meth:`sleep` is the sleep of every wait of the
    repair, so that the write is tried also while the app does not start or a salvage waits; the delays are counted from the
    seconds slept.

    Accepted edges (#838 8.7, P4; build answer B66):
    - when the process ends before the write (the computer switched off), the question is lost; the damaged file stays its
      14 days;
    - a damage note that could not be read and was made anew counts as a new finding, so a second question can stand beside
      the first;
    - what the comparison cannot see is put over by a repair that is begun again;
    - each new process keeps a set again;
    - a repair killed after a ``-wal`` was moved and before the copy is in place, with an older version then writing on into
      the damaged file, leaves a ``-wal`` older than the file it is read with: both are read, and links that had weakened
      away, and an older text, can come back;
    - where the disk has no hard links and the repair was killed between the copy of ``memories.db`` and the move of its
      ``-wal``, with an older version then writing that ``-wal`` into the file, the first copy is read by itself. A yes of a
      comparison leaves out what was deleted, by the records that forgetting and the dedup sweep write before they delete.
      After a replay that could not run such a memory can come back (S26): one forgotten after the hourly copy, and one
      deleted in that ``-wal`` when the first copy's time was not set (cut off, or killed before its time was copied). As
      elsewhere, a memory forgotten a second time with the same text, and one in a list of deleted memories that cannot be
      read, are not left out;
    - when one attempt could not replay the log and a later one could, the words say more than was lost, and a deleted memory
      can come back with the yes, as after any replay that could not run (S26)."""

    def __init__(self, persona_dir: Path, sleep: Callable[[float], None]) -> None:
        self._persona_dir = persona_dir
        self._sleep = sleep
        self.aside = _KeptAside()
        self._found: recovery.Found | None = None  # of the comparisons so far, for the row
        self._held: recovery.AddBack | None = None
        self._name: str | None = None  # of this process's question
        self._lost: str | None = None  # the words of an attempt that could not replay, which stay
        self._seen = False  # a kept memories.db has been there: gone now means gone for good
        self._left = 0.0  # seconds still to sleep before the next try
        self._failures = 0
        self._copy_folder: str | None = None  # the folder made for an unused copy (`from_copy`)
        self._told: set[tuple[str, str]] = set()  # the rows `_cannot_tell` has written: (database, reason)

    def _cannot_tell(self, name: str, why: str) -> None:
        """The row of a salvage whose unused hourly copy of ``name`` cannot be read or compared (build answer B94), written
        once for each database and reason in this process (B99): a swap that keeps failing comes here at every attempt."""
        detail = f"the hourly copy is kept aside, but the app cannot tell what it holds: {why}"
        if (name, why) not in self._told and _report(self._persona_dir, name, "kept_aside", detail):
            self._told.add((name, why))

    def from_copy(self, found: dict[str, Path], stamp: str) -> None:
        """After a pair salvage's yes and before its swap: offer to add back what only a sound hourly copy that the salvage did
        not use holds (spec 8.11, build answer B94). The add-back reads a folder under the databases' own names: each sound copy
        is linked into it, a ``memories.db`` without one is a copy of the salvaged temp (so that no memory counts as new and
        the links of the ``hebbian.db`` copy are still compared) and a ``hebbian.db`` without one is the file in place with its
        ``-wal`` (the salvage had to drop its links to memories that only the copy holds). One folder and one question for the
        damage. Nothing here stops the salvage: a copy that cannot be read or compared gets a row that says so, and the swap
        keeps the copy.

        First, also when the salvage used a copy, both copies are tried with the logged changes on them (`_replayed`), which
        hold the newest memories too; what is said above of a sound copy is for when that cannot be done. Not covered (accepted,
        P4; issue 1022): two or more changes missing in a row between the copy and the log, as after an older backup was put
        back; a damaged log; a missing or damaged copy of either database; a restore. A repair killed in the replay can leave a
        half-made folder that a later run names in a row or in its question; nothing is added from it without a yes.

        What stays (accepted, P4; issue 989): a memory deleted with no line in the app's lists, and a link that had weakened
        away, can come back; a memory left out as a twin takes its links with it; with a copy of both, a newer link to a
        copy-only memory that only the damaged ``hebbian.db`` holds is not brought; an older ``memories.db`` that nothing can
        find as older gets no salvage and so no question. A repair begun again by a new process makes a second folder for the
        same question (B66: each new process keeps a set again)."""
        if self._copy_folder is not None and stat_path(self._persona_dir / self._copy_folder / "memories.db") is not None:
            return
        # the swap's own folder holds the damaged files under these names: a moment before it, also with a coarse clock
        own = _filename_safe_timestamp(parse_filename_safe_timestamp(stamp) - timedelta(microseconds=1))
        folder = f"{dev_constants.DAMAGED_FILES_DIRNAME}/{own}"
        databases = [self._persona_dir / name for name in PAIR_DATABASES]
        about = PAIR_DATABASES[0]  # the database that a fault's row names
        try:
            sound: list[Path] = []
            unused: list[Path] = []
            for db in databases:
                copy = database_copy_path(db)
                if stat_path(copy) is None:
                    continue
                about = db.name
                temp = found.get(db.name)
                used = temp is not None and temp.parent.name == "copy"  # the salvage offered its reading of the copy
                if copy_holds_its_table(copy, db.name):
                    sound.append(db)
                    if not used:
                        unused.append(db)
                elif not used:
                    self._cannot_tell(db.name, "it is damaged or does not hold its table")
            about = PAIR_DATABASES[0]
            replayed = self._replayed(databases, sound, own)
            if not (unused or replayed):
                return
            for db in () if replayed else databases:
                if db in sound:
                    link_aside(db, self._persona_dir, own, source=database_copy_path(db))
                elif db.name == PAIR_DATABASES[0]:  # a file of its own: the temp becomes the live file
                    link_aside(db, self._persona_dir, own, source=found[db.name], link=False)
                elif stat_path(db) is not None:
                    link_aside(db, self._persona_dir, own)
                    # an earlier attempt, also of another process, may have moved the ``-wal``
                    at = db if "-wal" in _sides(db) else _moved_sides(self._persona_dir, db)[0]
                    if at is not None and stat_path(wal := at.with_name(at.name + "-wal")) is not None:
                        link_aside(db.with_name(db.name + "-wal"), self._persona_dir, own, source=wal)
            new = recovery.compare_with_copy(
                self._persona_dir, found[PAIR_DATABASES[0]], found.get(PAIR_DATABASES[1]), self._persona_dir / folder
            )
            if not (new.memories or new.links):
                delete_tree(self._persona_dir / folder)
                if new.unsure:
                    self._cannot_tell(about, "it could not be compared")
                return
            first = (sound if replayed else unused)[0]
            made, by_record = _copy_time(self._persona_dir, first.name, database_copy_path(first))
            folders = {folder} | set(self._held.folders if self._held is not None else ())
            self._name = self._name or folder
            self._held = recovery.add_back_offer(
                self._persona_dir, self._name, frozenset(folders), made, None,
                unused=True, by_record=by_record, replayed=replayed,
            )  # fmt: skip
            self._copy_folder = folder
            self.aside.folders.add(folder)  # for `_count_the_days`
            self._seen = False
            self._write()
        except (*integrity_retry.DATABASE_FAULTS, OSError, BrainIntegrityError) as exc:  # json-io: ok -- #838 B94: no question
            logger.warning("repair: what only the hourly copy holds could not be looked for (%s)", exc)
            with suppress(OSError):
                delete_tree(self._persona_dir / folder)
            # the fault's text can name this attempt's folder, which would make every attempt's reason a new one
            self._cannot_tell(about, str(exc).replace(own, "(this attempt)"))

    def _replayed(self, databases: list[Path], sound: list[Path], own: str) -> bool:
        """Copy both hourly copies into the offer's folder and replay the change logs onto them. False, with nothing left there,
        when that cannot be done."""
        if sound != databases or not _logs_there(databases):
            return False
        try:
            temps = [link_aside(db, self._persona_dir, own, source=database_copy_path(db), link=False) for db in databases]
            refused = _replay(databases, temps)
        except Exception as exc:  # noqa: BLE001 - also one out of memory never stops the salvage
            refused = str(exc) or type(exc).__name__
        if refused is None:
            return True
        logger.warning("repair: the logged changes could not be put on the hourly copies (%s)", refused)
        delete_tree(self._persona_dir / dev_constants.DAMAGED_FILES_DIRNAME / own)
        return False

    def compare(self, temps: list[Path], begun: bool) -> recovery.Found:
        """What only the damaged pair in place holds, against the replayed ``temps`` (B65), before anything is moved: at every
        attempt (B66), so that what an older version of the app wrote meanwhile, or a file mended by hand holds, is found. Not
        again where the files in place are the ones this process has kept or put there. For the row the numbers of the attempts
        are taken together: the larger of each, and unsure when one was. ``begun`` (the note said so before the first
        comparison of this process): then "nothing" is not told as sure, because the repair's own copy can be in place.

        A ``memories.db`` in place whose counter is behind the replayed one does not show all it held: SQLite drops a damaged
        ``-wal`` from the fault on without a word. Then it cannot be told either (an older file put back by hand reads the same).

        Accepted edges (P4): a part of the ``-wal`` that held only writes with no record moves no counter and is not noticed, so
        the row counts nothing of it (B77); a process killed after it had found something, before its rows, leaves a new one,
        which says that it cannot be told when it finds nothing itself."""
        earlier = self._found
        if earlier is not None and self.aside.already([self._persona_dir / name for name in PAIR_DATABASES]):
            return earlier
        links = temps[1] if _passes_the_look(self._persona_dir / PAIR_DATABASES[1]) else None
        there = _counter_left_as_it_is(self._persona_dir / PAIR_DATABASES[0])
        finished = _counter_left_as_it_is(temps[0])
        found = recovery.compare_with_copy(self._persona_dir, temps[0], links)
        behind = there is not None and finished is not None and there < finished
        if behind or (earlier is None and begun and not (found.memories or found.links)):
            found = found._replace(unsure=True)
        if earlier is not None:
            found = recovery.Found(
                max(found.memories, earlier.memories), max(found.links, earlier.links), found.unsure or earlier.unsure
            )
        self._found = found
        return found

    def make(self, stamp: str, copied: str, lost: str | None, found: recovery.Found | None = None) -> None:
        """Before the first file of the pair is moved, at every attempt: write the question when there is a reason (``lost``,
        see `recovery.add_back_offer`, or memories or links ``found``), and add the folder that this attempt writes to when it is
        there already. None when there was no damaged ``memories.db``, or an empty one."""
        reason = lost is not None or (found is not None and bool(found.memories or found.links))
        if not reason and not self._asked():
            return
        try:
            live = stat_path(self._persona_dir / "memories.db")
            if live is None or live.size == 0:
                return
        except OSError:  # it cannot be looked at: offered, and the look drops an offer with nothing kept
            pass
        folders = self._kept_folders()
        if not self.aside.already([self._persona_dir / name for name in PAIR_DATABASES]):
            folders.add(f"{dev_constants.DAMAGED_FILES_DIRNAME}/{stamp}")
            # The add-back takes a damaged value from the copy this restore uses (spec 8.11): kept beside the damaged file it
            # is that one also after the next hourly copying. Accepted edge (P4): when it cannot be kept, the add-back has no
            # copy.
            try:
                self.aside.keep_copy(self._persona_dir, database_copy_path(self._persona_dir / "memories.db"), stamp)
            except OSError as exc:
                logger.warning("repair: the copy could not be kept beside the damaged database (%s)", exc)
        if not folders:
            return
        self._name = self._name or min(folders)
        offer = recovery.add_back_offer(self._persona_dir, self._name, frozenset(folders), copied, lost)
        if lost is not None:
            self._lost = offer.why
        elif self._lost is not None:
            offer = offer._replace(why=self._lost, compared=False)
        self._held = offer
        self._seen = False  # its own folder is not made yet: that does not count as gone
        self._write()

    def _asked(self) -> bool:
        """Whether the question of this finding is there: this process's own, or one in the notice."""
        if self._name is not None:
            return True
        return recovery.has_add_back(self._persona_dir, damage_note.noted_field(self._persona_dir, "found_at"))

    def _kept_folders(self) -> set[str]:
        """The folders kept for this finding that hold a ``memories.db``: those this process filled, those of a question still
        held, and every dated one not older than the finding (an earlier process's, also one kept before there was a
        question)."""
        folders = set(self.aside.folders) | (set(self._held.folders) if self._held is not None else set())
        since = lenient_utc(damage_note.noted_field(self._persona_dir, "found_at"))
        kept = {f for f in folders if stat_path(self._persona_dir / f / "memories.db") is not None}
        if since is not None:
            try:
                kept.update(
                    f"{dev_constants.DAMAGED_FILES_DIRNAME}/{folder.name}"
                    for made, folder in stamp_folders(self._persona_dir)
                    if made >= since and stat_path(folder / "memories.db") is not None
                )
            except OSError as exc:  # the question then names what this process knows of
                logger.warning("repair: the kept files of %s cannot be looked through (%s)", self._persona_dir.name, exc)
        return kept

    def _kept_is_there(self) -> bool:
        return any(stat_path(self._persona_dir / f / "memories.db") is not None for f in self._held.folders)

    def _write(self) -> None:
        try:
            if self._kept_is_there():
                self._seen = True
            elif self._seen:
                self._held = None
                return
            recovery.write_add_back(self._persona_dir, self._held)
        except (OSError, ValueError) as exc:  # json-io: ok -- #838 spec 8.7: one throttled row, tried again
            logger.warning("repair: the offer to add memories back could not be written (%s); trying again", exc)
            report_io_fault(self._persona_dir, question_notice.notice_path(self._persona_dir), exc, look_again=False)
            self._left = _delay(self._failures)
            self._failures += 1
        else:
            self._held = None

    def sleep(self, seconds: float) -> None:
        while self._held is not None and self._left <= seconds:
            if self._left > 0:
                self._sleep(self._left)
                seconds -= self._left
            self._write()
        if seconds > 0:
            self._sleep(seconds)
            self._left -= seconds

    def finish(self) -> None:
        """The repair has ended: wait for the offer alone. A kept folder that is not there now will not be made any more."""
        while self._held is not None:
            try:
                if not self._kept_is_there():
                    return
            except OSError:  # it cannot be told: still waited for
                pass
            self._sleep(max(self._left, 0.0))
            self._write()


def _wait_for_the_databases(persona_dir: Path, sleep: Callable[[float], None]) -> int | None:
    """End what uses the databases until no command's run record is left and the start lock is free, then take it; None when the
    note is gone or the lock was taken by another meanwhile."""
    told: set[object] = set()  # what has been logged, so that a long wait says each thing once
    said = False  # that the note says "waiting"
    while _note_there(persona_dir, if_unseen=True):
        said = said or _say_waiting(persona_dir)
        if not stop_everything.end_for_repair(persona_dir, told):
            holder = daemon.lock_holder(persona_dir)
            if holder is None:
                try:
                    return daemon.acquire_lock(persona_dir)  # taken without waiting: a repair that cannot take it ends (8.7 (a))
                except OSError as exc:  # the lock file cannot be opened: as held, and looked at again
                    # not put in the note: a write without the start lock can overwrite the state of a repair that runs
                    if ("lock error", str(exc)) not in told:
                        told.add(("lock error", str(exc)))
                        logger.warning("repair: could not take the start lock of %s (%s); waiting", persona_dir.name, exc)
            elif ("lock", holder) not in told:
                told.add(("lock", holder))
                logger.warning("repair: process %s holds the start lock of %s; waiting", holder, persona_dir.name)
        sleep(shutdown.POLL_S)
    logger.info("repair: %s has no damage note; nothing to do", persona_dir.name)
    return None


def _say_waiting(persona_dir: Path) -> bool:
    """Set the note's state to "waiting", under the start lock: what an earlier, killed repair left there does not stay up, and
    the state of a repair that runs, which holds that lock for as long as it does, is never written over (spec 8.5). False when
    the lock was not to be had; the wait's own take of it says why."""
    try:
        fd = daemon.acquire_lock(persona_dir)
    except OSError:
        return False
    if fd is None:
        return False
    try:
        damage_note.set_state(persona_dir, "waiting")
    finally:
        daemon.release_lock(persona_dir, fd)
    return True


def _delays() -> tuple[float, ...]:
    return (
        dev_constants.DATABASE_REPAIR_RETRY_1_S,
        dev_constants.DATABASE_REPAIR_RETRY_2_S,
        dev_constants.DATABASE_REPAIR_RETRY_3_S,
        dev_constants.DATABASE_REPAIR_RETRY_4_S,
    )


def _delay(failures: int) -> float:
    delays = _delays()
    return delays[min(failures, len(delays) - 1)]


def _repair(persona_dir: Path, offer: _HeldOffer) -> bool:
    """Restore and remove the note; True when the app is to be started. Failed attempts are retried here, the lock held."""
    failures = 0
    restored: set[str] = set()  # the databases already put back, which a retry leaves as they are
    while _note_there(persona_dir, if_unseen=True):
        try:
            return _attempt(persona_dir, offer, restored)
        except Exception as exc:  # noqa: BLE001 - whatever failed, the app stays stopped and the repair tries again
            logger.error("repair of %s failed", persona_dir.name, exc_info=without_messages())
            damage_note.set_failed(persona_dir, exc)
            note = dev_constants.DAMAGE_NOTE_FILENAME
            detail = f"the repair failed: {str(exc) or type(exc).__name__}"
            _report(persona_dir, note, "repair_retried", detail, failed=True)
            offer.sleep(_delay(failures))
            failures += 1
    return False


def _attempt(persona_dir: Path, offer: _HeldOffer, restored: set[str]) -> bool:
    """One repair: from the copies, and for a database with no verified copy by the salvage, which waits for the user. False
    leaves the note: a database that cannot be read or fixed or has a folder in the way, or the note went away meanwhile. A
    group in ``restored`` is done; one is added to it once its restore has returned.

    Before anything is changed, each group of which no file has been moved is looked at (build answer B55): what passes is
    left alone and leaves the note, and when all of it passes the note goes and the app starts. A database that passes but is
    gone, or holds no entries, is named in a row, and the window is told of it (:func:`_tell_of_no_entries`)."""
    names = _noted(persona_dir)
    groups = []
    if any(name in PAIR_DATABASES for name in names):
        groups.append(list(PAIR_DATABASES))
    groups += [[name] for name in names if name not in PAIR_DATABASES]
    if groups:
        damage_note.set_state(persona_dir, "restoring")
    begun = damage_note.begun_of(damage_note.read_note(persona_dir)) if groups else set()
    sound = [
        group
        for group in groups
        if not restored.issuperset(group) and not begun.intersection(group) and not _still_damaged(persona_dir, group)
    ]
    if sound:
        for name in (name for group in sound for name in group):
            remove_database_files(_temp(persona_dir / name))  # left, it would read as a half-made swap
    # before anything leaves the note: a kindled must not start without its memories in silence (build answer B61)
    no_entries = _tell_of_no_entries(persona_dir, [name for group in sound for name in group])
    if sound and len(sound) == len(groups):
        _nothing_found(persona_dir, no_entries, offer.aside)
        return True
    for group in sound:
        logger.warning("repair: the damage of %s of %s was not found again", ", ".join(group), persona_dir.name)
        _leave_the_note(persona_dir, group)
    _report_no_entries(persona_dir, no_entries)
    # Its own folder for each attempt: a second memories.db in one folder would never be read. Dated after the look above,
    # whose index mend writes the file in place (`_moved_sides`).
    stamp = _filename_safe_timestamp(datetime.now(UTC))
    without_copy, in_the_way = [], set()
    unreadable: list[str] = []
    for group in groups:
        if restored.issuperset(group) or group in sound:
            continue
        # A folder where a database belongs: no restore or salvage gets past it, and it is not the app's to move. Nothing of
        # the group is changed, and the next start looks again.
        if folders := [name for name in group if _is_folder(persona_dir / name)]:
            unreadable += folders
            for name in folders:
                detail = "not repaired: a folder is where the database file belongs"
                _report(persona_dir, name, "alarmed_unrecoverable", detail, failed=True)
            continue
        # before anything of the group is changed
        folder = _folder_in_the_way(persona_dir, [persona_dir / name for name in group])
        if folder is None:
            try:
                older = damage_note.noted_field(persona_dir, "older")
                _restore(persona_dir, group, stamp, older=older, offer=offer)
                restored.update(group)
                _leave_the_note(persona_dir, group)
            except _FolderInTheWayError as exc:  # a change log that would have to be moved
                folder = str(exc)
            except _NoVerifiedCopyError as exc:
                without_copy.append(group)
                logger.error("repair: there is no verified copy of %s of %s: %s", ", ".join(group), persona_dir.name, exc)
                for name in group:
                    detail = f"there is no good backup to restore from: {exc}"
                    _report(persona_dir, name, "alarmed_unrecoverable", detail, failed=True)
        if folder is not None:
            _left_for_a_folder(persona_dir, group, folder, in_the_way)
    said: list[str] = []
    if without_copy:
        salvage = _salvage(persona_dir, without_copy, in_the_way, unreadable, restored, offer)
        if salvage is None:
            return False
        unreadable, said = salvage
    if in_the_way or unreadable:  # the user has to act: this state says so
        damage_note.set_cannot_fix(persona_dir, sorted(in_the_way), unreadable, said)
        return False
    for folder in {persona_dir, *((persona_dir / name).parent for name in names)}:
        fsync_dir(folder)  # the renames are on the disk before the note that guards them goes
    _count_the_days(persona_dir, offer.aside)
    damage_note.remove_note(persona_dir)  # last: until here every other open is refused
    return True


def _count_the_days(persona_dir: Path, aside: _KeptAside) -> None:
    """Before the note goes: the time for which the repair kept the app off does not count against what is kept (spec 8.7,
    build answer B66). The date of each dated folder of ``damaged_files/`` moves forward by the time since the damage was
    found, never past now, so the folders of this damage are kept their 14 days from here and those of an earlier one get back
    what they lost. With no time of the finding that can be read, only this process's own folders, to now. The waiting
    add-back questions then say the new day.

    Accepted edge (P4): a folder whose date cannot be set keeps the earlier day and gets a row; the clean-up can then take it
    sooner than the 14 days after the repair."""
    since = lenient_utc(damage_note.noted_field(persona_dir, "found_at"))
    now = datetime.now(UTC)
    try:
        folders = stamp_folders(persona_dir)
    except OSError as exc:
        report_io_fault(persona_dir, persona_dir / dev_constants.DAMAGED_FILES_DIRNAME, exc)
        folders = []
    for _made, folder in folders:
        if since is None and f"{dev_constants.DAMAGED_FILES_DIRNAME}/{folder.name}" not in aside.folders:
            continue
        try:
            date = folder_date(folder.name, folder)
            moved = now if since is None else min(date + (now - since), now)
            if moved > date:
                set_mtime_ns(folder, int(moved.timestamp() * 1e9))
        except (OSError, OverflowError) as exc:
            logger.warning("repair: the date of %s could not be set (%s)", folder, exc)
            report_io_fault(persona_dir, folder, exc)
    try:
        recovery.redate_add_backs(persona_dir)
    except (OSError, ValueError) as exc:  # json-io: ok -- #838 spec 8.7: the older day stands, the folder is kept longer
        logger.warning("repair: the day could not be written into the questions of %s (%s)", persona_dir.name, exc)


def _still_damaged(persona_dir: Path, group: list[str]) -> bool:
    """Whether what the note names is still damaged, by the finders' own tests and with nothing changed but the mend of an
    index that they make (spec 8.5, build answer B55): missing or empty with a copy there, the integrity check, and the
    counter against the change log and the pair record. A database that cannot be read does not pass. One that another program
    holds, or a fault that may pass (`may_pass`), raises: a failed attempt, so that it is looked at again, with the note kept.
    A page that the check could not read may pass too: the check is made once more at once, and the database does not pass
    when that fails as well. For the pair the note's ``older`` then says what the look found.

    Accepted edges (#838 B105, P4): an error that the check meets every time while the read of the whole database succeeds, a
    disk that stays full or read-only, or memory that never suffices, keeps the repair trying: the app stays stopped and no
    replacement is offered; nothing is lost. A fault that hits the look and the read after it alike (a dropped network disk)
    still replaces the file, the old one kept."""
    damaged = False
    compared, lost = set(), []
    for name in group:  # both members of a pair are looked at
        db = persona_dir / name
        if _is_folder(db):  # never sound, also where a folder reports no size and so reads as no database yet
            damaged = True
            continue
        try:
            # behind a folder that links outside the persona folder not even an index is mended
            leave = keep_aside_decision(db, persona_dir) is not KeepAside.PERSONA
            if look_again_at_unread(partial(_fails_check, db, leave=leave)):
                damaged = True
                continue
        except (OSError, BrainIntegrityError, *integrity_retry.DATABASE_FAULTS) as exc:
            if database_is_held(db, exc) or may_pass(db, exc):
                raise
            damaged = True
            continue
        try:
            # an ``OSError`` (the pair record) is a failed attempt; so is a passing fault at the log, which would else count
            # as no log, and the database as sound
            finding = lost_changes(db, lambda path, fault: database_is_held(path, fault) or may_pass(path, fault))
        except integrity_retry.DATABASE_FAULTS as exc:
            if database_is_held(db, exc) or may_pass(db, exc):
                raise
            damaged = True
            continue
        compared.add(name)
        if finding is not None:
            lost.append(name)
    if group == list(PAIR_DATABASES):
        # what an open would hand over as older; a name that could not be compared keeps the finder's word
        older = damage_note.noted_field(persona_dir, "older")
        if older not in lost and (older is None or older in compared):
            damage_note.set_older(persona_dir, lost[0] if lost else None)
    return damaged or bool(lost)


def _nothing_found(persona_dir: Path, no_entries: dict[str, str], aside: _KeptAside) -> None:
    """Every database the note names passed the look: the note goes, with what a salvage had left for its question, and
    nothing is restored (build answer B55). The row names each database of ``no_entries``; with none, the note."""
    delete_tree(persona_dir / dev_constants.SALVAGE_DIRNAME)
    for path, _ in _salvage_answers(persona_dir):
        delete_file(path)
    _count_the_days(persona_dir, aside)
    damage_note.remove_note(persona_dir)
    if no_entries:
        _report_no_entries(persona_dir, no_entries)
    else:
        detail = "the damage was not found again: nothing was restored"
        _report(persona_dir, dev_constants.DAMAGE_NOTE_FILENAME, "damage_not_found", detail)


def _report_no_entries(persona_dir: Path, no_entries: dict[str, str]) -> None:
    for name, what in no_entries.items():
        detail = f"the damage was not found again: nothing was restored; {what}"
        _report(persona_dir, name, "damage_not_found", detail)


def _tell_of_no_entries(persona_dir: Path, names: list[str]) -> dict[str, str]:
    """For the databases of ``names``, which are not repaired: which are gone or hold no entries, as name to the row's words
    (build answer B61). The window is told of each that is gone, and of a ``memories.db`` without a memory, faded ones counted.
    A ``-wal`` left beside a file that is gone is kept aside first, by the look every open makes; a look that fails fails the
    attempt.

    Accepted edges (P4):
    - another database that is there, sound and empty, is an ordinary state for a kindled that never used it: the row says so,
      the window nothing, also when it is a file of no bytes whose ``-wal`` was kept aside;
    - behind a folder that links outside the persona folder nothing is moved (spec 8.7): a ``-wal`` there stays, the notice
      says nothing of it, and that database's next open meets it as before.

    Not covered by B61: a sound, empty ``memories.db`` beside an hourly copy that holds memories, with neither the change log
    nor the pair record left to compare them, passes like any other; the notice does not name that copy, and the next hourly
    copying writes over it."""
    no_entries = {}
    for name in names:
        db = persona_dir / name
        memories = name == PAIR_DATABASES[0]
        if database_file_state(db) is DatabaseFile.PRESENT:
            rows = row_counts(db)
            if rows.get("memories") if memories else any(rows.values()):
                continue
        elif keep_aside_decision(db, persona_dir) is KeepAside.PERSONA:
            look_before_connect(db, "repair")
        missing = stat_path(db) is None
        if missing or memories:
            _tell_of_no_file(persona_dir, name, missing)
        no_entries[name] = "the file is gone" if missing else "the file holds no entries"
    return no_entries


def _tell_of_no_file(persona_dir: Path, name: str, missing: bool) -> None:
    """The window's information notice of a database that is gone, or of a ``memories.db`` that holds no memory, with the way to
    put an old file back (build answer B61). It carries the note's time, so a repair that is killed before the note goes writes
    no second one. A notice that cannot be written is logged: the start goes on. With a note that names no database, the words
    say that the record of damage could not be read (build answer B81).

    The words for ``memories.db`` meet those of the older-file notice (:func:`_tell_of_older`): an old file that is older than
    the app's records of the new one is replaced again, as that notice says."""
    db = persona_dir / name
    memories = name == PAIR_DATABASES[0]
    found_at = damage_note.noted_field(persona_dir, "found_at")
    kindled = kindled_name(persona_dir)
    unread = not damage_note.noted_databases(persona_dir)
    record_lost = "The app's record of damage could not be read, so it cannot tell what was damaged."
    stop = (
        f"Quit the app and stop {kindled}'s background service (in a terminal: nell supervisor stop --persona "
        f"{persona_dir.name})."
    )
    put = "Put the old file in its place"
    wal = _kept_wal(persona_dir, name)
    day = "" if wal is None else until_words(wal).removeprefix(" until ")
    if memories:
        if unread:
            opening = f"{record_lost} This is about {kindled}'s memory database ({db})."
        else:
            opening = f"On {local_display(str(found_at))} {kindled}'s memory database ({db}) was marked as needing repair."
        if missing:
            now = f"There is no file there now. The app makes a new, empty one, so {kindled} starts without memories."
        else:
            now = f"The file there now holds no memories, so {kindled} starts without them."
        also = ""
        if wal is not None:
            also = f"\nAlso copy {wal} beside it, with the name memories.db-wal. Without it the newest memories of the old "
            also += "file are missing."
            if day:
                also += f" Do this before {day}. After that day the file is deleted."
        why = "\n".join(
            [
                f"{opening} {now}",
                f"If {kindled} never had a memory, you do not need to do anything.",
                "If it had memories and you did not move the file, report this on the project's GitHub page.",
                f"If you moved the old file away and want it back, do this before you talk to {kindled} again:",
                "1. Copy the old file, and any files you moved with it whose names begin with memories.db-. Keep the copies "
                "somewhere else.",
                f"2. {stop}",
                f"3. Move the new memories.db out of {db.parent}, together with the files beside it whose names begin with "
                "memories.db-",
                f"4. {put}, with the name memories.db. Put the files you moved with it beside it.{also}",
                "5. Start the app.",
                "The app then uses the old file or repairs it. It may instead put its own copy of the empty database back and "
                "ask whether to add the old memories. Say Yes to get them. If it does not ask and the old memories are not "
                "there, it could not read the old file. Your copy from step 1 is then what you have.",
            ]
        )
    else:
        also = ""
        if wal is not None:
            also = f"\nAlso copy {wal} beside it, with the name {db.name}-wal. Without it the newest entries of the old file "
            also += "are missing."
            if day:
                also += f" Do this before {day}. After that day the file may be deleted."
        lines = [record_lost] if unread else []
        lines += [
            f"There is no file {db} now. The app makes a new, empty one.",
            "If you moved the old file away and want it back, do this as soon as you can:",
            f"1. Copy the old file, and any files you moved with it whose names begin with {db.name}-. Keep the copies "
            "somewhere else.",
            f"2. {stop}",
            f"3. Move the new file out, together with the files beside it whose names begin with {db.name}-",
            f"4. {put}, under the same name. Put the files you moved with it beside it.{also}",
            "5. Start the app.",
            "Once the app has made its own copy of the new file, it may put that copy in place of your old one. A file that is "
            f"replaced like that is kept for {dev_constants.DAMAGED_FILES_MAX_AGE_DAYS} days and then deleted.",
        ]
        why = "\n".join(lines)
    try:
        question_notice.add_info(persona_dir, name, why, repaired=True, found_at=found_at)
    except (OSError, ValueError) as exc:  # json-io: ok -- #838 spec 6.5: the notice does not hold up the start
        logger.warning("could not tell the user that %s of %s holds no entries (%s)", name, persona_dir.name, exc)


def _kept_wal(persona_dir: Path, name: str) -> Path | None:
    """The newest ``-wal`` of the database ``name`` that was kept aside since the note was written: by this repair, or by one that
    was killed before its notice (build answer B61). None when there is none, or the kept files cannot be looked through."""
    since = lenient_utc(damage_note.noted_field(persona_dir, "found_at"))
    found = []
    try:
        for made, folder in stamp_folders(persona_dir):
            wal = folder / f"{name}-wal"
            if (since is None or made >= since) and stat_path(wal) is not None:
                found.append((made, wal))
    except OSError as exc:  # the notice then does without the sentence about it
        logger.warning("repair: the kept files of %s cannot be looked through (%s)", persona_dir.name, exc)
    return max(found)[1] if found else None


def _leave_the_note(persona_dir: Path, group: list[str]) -> None:
    """Take a group that is done, or that was not found damaged, out of a note that stays for another one, at once, so that a
    finished repair is never done again. An older question about one of them shows again; a yes to it finds the file reading.
    The last one stays until the note itself goes."""
    names = set(damage_note.noted_databases(persona_dir))
    if not names - set(group):
        return
    for folder in {persona_dir, *((persona_dir / name).parent for name in group)}:
        fsync_dir(folder)  # the renames are on the disk before the note stops guarding them
    damage_note.drop_databases(persona_dir, group)


def _left_for_a_folder(persona_dir: Path, group: list[str], folder: str, in_the_way: set[str]) -> None:
    """A group of which something would have to be moved aside from behind the linked ``folder``: nothing of it is changed."""
    in_the_way.add(folder)
    logger.error("repair: %s of %s is left as it is: %s is a link", ", ".join(group), persona_dir.name, folder)
    for name in group:
        detail = f"not repaired: the folder {folder} is a link to a place outside the kindled's folder"
        _report(persona_dir, name, "alarmed_unrecoverable", detail, failed=True)


# --- The salvage of a database with no verified copy (#838 spec 8.11) -------------------------------------------------


def _salvage(
    persona_dir: Path,
    groups: list[list[str]],
    in_the_way: set[str],
    unreadable: list[str],
    restored: set[str],
    offer: _HeldOffer,
) -> tuple[list[str], list[str]] | None:
    """Rebuild what can be read of ``groups`` in temp files, ask the user, and on a yes swap them in; rows that no index
    confirms as memories or links are asked about in a second question (#838 B87Q). Returns the databases
    nothing can be read of (``unreadable``, to which they are added) and what is said of their readings (SQLite's program did
    not finish); None when the note went away while the user was asked. Nothing of a database changes before the yes. A repair
    killed here starts over: the temp folder is made anew.

    A group is one unit: with one member nothing can be read of, none of it is swapped. A ``hebbian.db`` that is gone is not
    such a one (build answer B53): the pair is offered without links, and the next open makes the file new."""
    work = persona_dir / dev_constants.SALVAGE_DIRNAME
    delete_tree(work)
    try:
        # (group, temp by name, the question's sentences on what was read, its added paragraphs)
        ready: list[tuple[list[str], dict[str, Path], list[str], list[str]]] = []
        links_gone = False
        unfinished: list[str] = []  # of every reading, for the question
        of_the_unreadable: list[str] = []
        second: tuple[str, bool, dict[str, Path], _WithOffered] | None = None  # of the pair (#838 B87Q)
        for group in groups:
            databases = [persona_dir / name for name in group]
            pair = group == list(PAIR_DATABASES)
            logs = _logs_there(databases) if pair else []
            folder = _folder_in_the_way(persona_dir, logs)
            if folder is not None:  # found before anything is asked
                _left_for_a_folder(persona_dir, group, folder, in_the_way)
                continue
            if logs and not is_writable(logs[0].parent):
                raise _cannot_move_logs(logs[0].parent)
            _check_room(persona_dir, databases)
            found: dict[str, Path] = {}
            said: list[str] = []
            paragraphs: list[str] = []
            lost: list[str] = []
            stopped: list[str] = []
            offered: dict[str, tuple[Path, list[Unconfirmed]]] = {}
            for name, db in zip(group, databases, strict=True):
                workdir = work / name  # a folder per database: two can share a file name
                beside, unread = _moved_sides(persona_dir, db)
                if unread:
                    if len(unread) == 1:
                        detail = (
                            f"an unsaved-changes file that was moved away from beside this database is kept in {unread[0]} and "
                            "was not read with it, so what only it holds may be missing. The app reads one only when it can "
                            "tell that it belongs to the file now in place"
                        )
                    else:
                        detail = (
                            f"unsaved-changes files that were moved away from beside this database are kept in "
                            f"{', '.join(unread)} and were not read with it, so what only they hold may be missing"
                        )
                    _report(persona_dir, name, "kept_aside", detail)
                temp, words, added = _read_member(persona_dir, name, workdir, stopped, beside, offered)
                paragraphs += added
                if temp is not None:
                    found[name] = temp
                elif name == PAIR_DATABASES[1] and (
                    database_file_state(db) is not DatabaseFile.PRESENT or database_holds_no_table(db, workdir, beside)
                ):
                    # gone: with neither a change log nor a pair record nothing says that there ever were links (S120)
                    if logs or stat_path(persona_dir / dev_constants.DB_PAIR_RECORD_FILENAME) is not None:
                        links_gone = True
                        paragraphs.append(
                            f"The links between memories (hebbian.db) are gone. {_links_backup(persona_dir)} If you say yes, "
                            "they start anew."
                        )
                else:
                    lost.append(name)
                said += words
            unfinished += stopped
            more = None
            if offered and not lost:  # only the pair's databases have rows that are offered
                memories = PAIR_DATABASES[0]
                try:
                    more = _with_unconfirmed(persona_dir, found, offered)
                except (*_CONTENT_FAULTS, BrainIntegrityError) as exc:
                    # the offer is left out, and the salvage goes on without it; a disk or lock fault fails the attempt
                    if not _about_the_data(exc):
                        raise
                    logger.warning("salvage: the rows that nothing confirms cannot be prepared (%s)", exc)
                    detail = "the entries the app is unsure of could not be prepared, so you are not asked about them"
                    _report(persona_dir, memories, "kept_aside", detail)
                # a damaged file that counted only for its offered rows gives nothing when all of those are left out
                if (
                    memories in offered
                    and offered[memories][0] == found[memories]
                    and not row_counts((found if more is None else more.found)[memories])["memories"]
                ):
                    lost.append(memories)
            if lost:
                unreadable += lost
                of_the_unreadable += stopped
                for name in lost:
                    detail = "the database is damaged and there is nothing in it that can be put back"
                    # no throttle: the row above, of the missing copy, has this file's place, and no timer repeats this one
                    _report(persona_dir, name, "database_unfixable", detail)
                continue
            if pair and PAIR_DATABASES[1] in found:
                keep_existing_links(*(found[name] for name in group))
                check_database_file(found[PAIR_DATABASES[1]], caller="salvage")
            if more is not None and more.memories + more.links:
                paragraphs.append(_after_a_yes(found, more))
                second = (*_second_question(persona_dir, found, more), found, more)
            ready.append((group, found, said, paragraphs))
        if not ready:
            return unreadable, of_the_unreadable
        asked = [name for _, found, _, _ in ready for name in found]
        alone = (
            links_gone
            and len(ready) == 1
            and not (unreadable or in_the_way)
            and _passes_the_look(persona_dir / PAIR_DATABASES[0])
        )
        if alone:
            words = _links_gone_alone(persona_dir, ready[0][1])
        else:
            words = _findings(persona_dir, ready, unreadable, unfinished, in_the_way)
        if _ask_to_salvage(persona_dir, asked, words, offer.sleep) is None:
            return None
        if second is not None:
            words, no_goes_on, found, more = second
            answer = _ask_to_salvage(persona_dir, list(PAIR_DATABASES), words, offer.sleep, no_goes_on=no_goes_on)
            if answer is None:
                return None
            if answer == "yes":
                found.update(more.found)
        # The kept files are dated from the swap, not from the start of a repair that may have waited for days: the 14 days
        # they are kept (spec 5.3) go by the folder's name.
        stamp = _filename_safe_timestamp(datetime.now(UTC))
        for _, found, _, _ in ready:  # before the first swap: a failure swaps nothing
            if _LINK_DATABASE in found:
                _hold_links(found[_LINK_DATABASE])
        for group, found, _, _ in ready:
            damage_note.set_begun(persona_dir, group)
            if group == list(PAIR_DATABASES):
                offer.from_copy(found, stamp)
            _swap_salvaged(persona_dir, group, found, stamp, offer.aside)
            if _LINK_DATABASE in found:
                _tell_of_links(persona_dir)
            restored.update(group)  # done: a retry of a later step does not salvage it again
            _leave_the_note(persona_dir, group)
        for path, _ in _salvage_answers(persona_dir):
            delete_file(path)
        return unreadable, of_the_unreadable
    finally:
        try:
            delete_tree(work)
        except OSError as exc:  # left for the next salvage, which begins by removing it: it undoes nothing that was done
            logger.warning("salvage: could not remove %s (%s)", work, exc)


class _WithOffered(NamedTuple):
    """What a yes to the second question puts in place (#838 B87Q)."""

    found: dict[str, Path]  # the databases with the offered rows in
    memories: int  # that the offer adds
    links: int
    confirmed_links: int  # that need no offer and stay with the offered memories in


def _with_unconfirmed(
    persona_dir: Path, found: dict[str, Path], offered: dict[str, tuple[Path, list[Unconfirmed]]]
) -> _WithOffered:
    """Make beside the pair ``found``, whose links are not yet held to its memories, what a yes to the offered rows gives.
    ``offered``: by database, the file that SQLite's program's reading made and its rows that can be offered. Forgotten and
    merged memories are left out, and links go in only between memories that are there."""
    memories, hebbian = PAIR_DATABASES
    made = {name: temp.with_name("offered") for name, temp in found.items()}
    for name, temp in found.items():
        copy_synced(temp, made[name])
    added = -row_counts(made[memories])["memories"]
    if memories in offered:
        source, rows = offered[memories]
        chosen = choose_unconfirmed(rows, made[memories], "memories")
        kept = recovery.not_deleted(persona_dir, [copies[0].row for copies in chosen], made[memories])
        chosen = [copies for copies in chosen if copies[0].row["id"] in kept]
        put_unconfirmed(source, chosen, made[memories], "memories", made_from=source == found[memories])
    added += row_counts(made[memories])["memories"]
    confirmed = links = 0
    if hebbian in found:
        keep_existing_links(made[memories], made[hebbian])
        confirmed = row_counts(made[hebbian]).get("hebbian_edges", 0)
        if hebbian in offered:
            source, rows = offered[hebbian]
            chosen = choose_unconfirmed(rows, made[hebbian], "hebbian_edges")
            put_unconfirmed(source, chosen, made[hebbian], "hebbian_edges", made_from=source == found[hebbian])
            keep_existing_links(made[memories], made[hebbian])
        links = row_counts(made[hebbian]).get("hebbian_edges", 0) - confirmed
    for temp in made.values():
        check_database_file(temp, caller="salvage")
    return _WithOffered(made, added, links, confirmed)


def _number(count: int, one: str, many: str) -> str:
    return f"{count} {one if count == 1 else many}"


def _cut_links(found: dict[str, Path], more: _WithOffered) -> int:
    """How many links go with the offered rows: what a yes puts in beyond the confirmed ones that a no puts in too."""
    hebbian = PAIR_DATABASES[1]
    return more.confirmed_links - (row_counts(found[hebbian]).get("hebbian_edges", 0) if hebbian in found else 0)


def _after_a_yes(found: dict[str, Path], more: _WithOffered) -> str:
    """What the first question says of the second one (B87Q)."""
    total = more.memories + more.links
    if total == 1:
        said = "If you say yes, the app then asks about 1 more entry that looks like a memory or a link."
    else:
        said = f"If you say yes, the app then asks about {total} more entries that look like memories or links."
    cut = _cut_links(found, more)
    if cut:
        those = "that entry" if total == 1 else "those entries"
        links = "link between memories belongs" if cut == 1 else "links between memories belong"
        said += f" {cut} more {links} to {those}."
    return said


def _second_question(persona_dir: Path, found: dict[str, Path], more: _WithOffered) -> tuple[str, bool]:
    """The words of the second question, and whether its no goes on: not when no memory would go in without the offered rows.
    ``found`` is what a no puts in place."""
    memories = PAIR_DATABASES[0]
    goes_on = bool(row_counts(found[memories])["memories"])
    cut = _cut_links(found, more)
    held = []
    if more.memories:
        held.append(_number(more.memories, "entry that looks like a memory", "entries that look like memories"))
    if more.links:
        alone = _number(more.links, "entry that looks like a link between memories", "entries that look like links between memories")
        together = f"{more.links} that look like links between memories"
        held.append(together if more.memories and more.links > 1 else alone)
    one = more.memories + more.links == 1
    it, them = ("it", "it") if one else ("them", "them")
    belong = ""
    if cut:
        belongs = f"1 link that belongs to {it}" if cut == 1 else f"{cut} links that belong to {them}"
        belong = f", together with {belongs}"
    if one:
        unsure = (
            "The app cannot be sure it is right. It may be one that was forgotten or deleted on purpose, or an old copy, "
            "and the app cannot tell which. Put it back?"
        )
        yes, left = "If you say yes, it is put back", "If you say no, it is left out"
    else:
        unsure = (
            "The app cannot be sure they are right. Some may be ones that were forgotten or deleted on purpose, or old "
            "copies, and the app cannot tell which. Put them back?"
        )
        yes, left = "If you say yes, they are put back", "If you say no, they are left out"
    if goes_on:
        no = f"{left}{belong}, and the repair goes on."
    else:
        no = "If you say no, nothing is changed and the app stays stopped. This question stays here."
    words = (
        f"{kindled_name(persona_dir)}'s memories, or the links between them, are damaged. The damaged files hold "
        f"{' and '.join(held)}. {unsure} {yes}{belong}. {no}"
    )
    return words, goes_on


def _cannot_move_logs(folder: Path) -> PermissionError:
    return PermissionError(
        errno.EACCES, f"the change records in {folder} cannot be moved aside, because the app may not write there", str(folder)
    )


def _check_room(persona_dir: Path, databases: list[Path]) -> None:
    """``OSError`` unless there is room to read every file of ``databases`` and their copies: each keeps its result, and one
    reading at a time has its working files besides (``dev_constants.SALVAGE_FILES_AT_ONCE``).

    Accepted edges (P4, issue 1022): without hard links the copies kept aside are not counted. Not all the room is counted
    for a yes to the second question without hard links, or for a database repaired on its own, with or without them. If the
    disk fills, the repair fails, nothing is lost, and it is tried again. The two copies of the add-back offer
    (`_HeldOffer._replayed`), kept up to 14 days, are not counted either: with no room for them there is no such offer, and a
    swap that is tried again beside them can be refused here until there is room; nothing is lost."""
    sizes = [
        sum(  # with the side files, which are copied with their database
            found.size
            for suffix in ("", *dev_constants.DATABASE_SIDECAR_SUFFIXES)
            if (found := stat_path(source.with_name(source.name + suffix))) is not None
        )
        for db in databases
        for source in (db, database_copy_path(db))
    ]
    for index, db in enumerate(databases):
        if moved := _moved_sides(persona_dir, db)[0]:  # the salvage copies these too (`_fresh_copy`)
            extra = [suffix for suffix in _sides(moved) if suffix not in _sides(db)]
            sizes[2 * index] += sum(stat_path(moved.with_name(moved.name + suffix)).size for suffix in extra)
    if [db.name for db in databases] == list(PAIR_DATABASES):
        # what a yes to the second question puts in place is made beside the first result, from the file or from its copy (B87Q)
        sizes += [max(live, copy) for live, copy in zip(sizes[::2], sizes[1::2], strict=True)]
    free = shutil.disk_usage(persona_dir).free
    if free < sum(sizes) + (dev_constants.SALVAGE_FILES_AT_ONCE - 1) * max(sizes):
        raise OSError(errno.ENOSPC, "not enough free space for the recovery", str(persona_dir))


def _read_member(
    persona_dir: Path,
    name: str,
    workdir: Path,
    stopped: list[str],
    beside: Path | None,
    offered: dict[str, tuple[Path, list[Unconfirmed]]],
) -> tuple[Path | None, list[str], list[str]]:
    """What can be read of one database, as a temp file (None when nothing can), and the question's sentences about it: what
    was lost of the reading, and the added paragraphs about its copy.
    ``stopped`` gets one sentence for each reading in which SQLite's program did not finish (build answer B58), ``offered``
    the database's reading and its rows that can be offered, when there are any (B87Q); a memories database of which only
    those could be read gives way to its copy. Its
    hourly copy, verified or not, is read too wherever there is one: it is offered when nothing can be read of the database
    itself (spec 8.11; build answers B14, B53), and else named, because a yes keeps it aside and the next hourly copying would
    have written over it. Neither is chosen by its numbers, because more rows do not mean the better file; what only a
    sound copy holds is offered after the yes (`_HeldOffer.from_copy`, B94).

    Accepted edges (P4): a copy that cannot be read for a held file or a failing disk fails the attempt, although the
    database itself was read; a link database read beside an older copy of the memories loses the links to newer ones."""
    db = persona_dir / name
    copy = database_copy_path(db)
    needs = "memories" if name == PAIR_DATABASES[0] else None
    temp, in_part, words = None, [], []
    paragraphs: list[str] = []
    state = database_file_state(db)
    kept_in = persona_dir / dev_constants.DAMAGED_FILES_DIRNAME
    kept_days = dev_constants.DAMAGED_FILES_MAX_AGE_DAYS
    tally, of_copy_tally = RowTally.new(), RowTally.new()  # of the reading that is offered, and of the copy's
    rows: list[Unconfirmed] = []
    if state is DatabaseFile.PRESENT:
        make_dirs(workdir / "live")
        temp = _salvage_one(db, workdir / "live", name, needs, in_part, stopped, tally, beside, rows)
    if rows:
        offered[name] = (temp, rows)
    if stat_path(copy) is not None:
        make_dirs(workdir / "copy")
        copy_in_part: list[str] = []
        of_copy = _salvage_one(
            copy, workdir / "copy", name, needs, copy_in_part, stopped, of_copy_tally, of_copy=True
        )
        made, by_record = _copy_time(persona_dir, name, of_copy)
        if rows and needs and of_copy is not None and not row_counts(temp).get(needs):
            temp = None  # nothing of it is confirmed: the copy is the base, and the rows are asked about beside it
        if temp is None and of_copy is not None:
            temp, in_part, tally = of_copy, copy_in_part, of_copy_tally
            if stat_path(db) is None:
                said = f"{name} is missing."
            elif state is not DatabaseFile.PRESENT:
                said = f"{db} is empty."
            else:
                said = f"The app cannot use anything from the damaged {name}."
            if by_record:
                offered_from = f"What is offered here comes from its hourly copy of {made}."
                lacking = "Everything saved after that is missing."
            else:
                offered_from = f"What is offered here comes from its hourly copy. The date on that file is {made}."
                lacking = "What was saved after the copy was made is missing."
            paragraphs.append(
                f"{said} {offered_from} The app cannot use that copy for a normal repair. {lacking} The copy is kept in "
                f"{kept_in} for {kept_days} days."
            )
            if name == PAIR_DATABASES[0]:
                paragraphs.append("Memories that were forgotten or merged after that copy was made can come back.")
        else:
            if by_record:
                there = f"There is also an hourly copy of {name} from {made}. The app cannot use it for a normal repair."
            else:
                there = (
                    f"There is also an hourly copy of {name}. The app cannot use it for a normal repair. The date on that "
                    f"file is {made}."
                )
            held = (
                "How much can be read from it cannot be counted." if of_copy is None else _readable_from(name, of_copy)
            )
            paragraphs.append(f"{there} {held} If you say yes, it is kept in {kept_in} for {kept_days} days.")
    if temp is not None and in_part:
        words.append(f"More may be missing from {name} than is counted here.")
    mended = mended_words(name, tally) if temp is not None else None
    if mended is not None:
        words.insert(0, mended)
    return temp, words, paragraphs


def _salvage_one(
    source: Path,
    workdir: Path,
    what: str,
    needs: str | None,
    in_part: list[str],
    stopped: list[str],
    tally: RowTally,
    beside: Path | None = None,
    offer: list[Unconfirmed] | None = None,
    *,
    of_copy: bool = False,
) -> Path | None:
    """`salvage_database`, with the sentence about a program that did not finish reading the database ``what``, or with
    ``of_copy`` its hourly copy."""
    why: list[str] = []
    temp = salvage_database(
        source, workdir, needs=needs, in_part=in_part, stopped=why, tally=tally, beside=beside, offer=offer
    )
    if of_copy:
        read, rest = f"the hourly copy of {what}", "The copy may hold more than could be read."
    else:
        read, rest = what, "The damaged file may hold more than could be read."
    stopped.extend(f"The database recovery program did not finish on {read} ({reason}). {rest}" for reason in why)
    return temp


def _copy_time(persona_dir: Path, name: str, of_copy: Path | None) -> tuple[str, bool]:
    """When the copy of ``name`` was made, as local time, and whether that is the pair record's time: its entry is this copy's
    by size and counter (read from ``of_copy``, what was read of it). Else it is the date the file itself carries, which a
    text names as that (spec 8.3, 8.11)."""
    copy = stat_path(database_copy_path(persona_dir / name))
    counter = None if of_copy is None else readable_counter(of_copy)
    if name in PAIR_DATABASES and counter is not None:
        path = persona_dir / dev_constants.DB_PAIR_RECORD_FILENAME
        entry = read_json(path, default=dict, recover=Recovery.HEAL, expect=dict, persona_dir=persona_dir).get(name)
        if isinstance(entry, dict) and (entry.get("size"), entry.get("counter")) == (copy.size, counter):
            return local_display(str(entry.get("copied_at"))), True
    own = iso_utc(datetime.fromtimestamp(copy.mtime_ns / 1e9, UTC))
    return local_display(own), False


def _readable_from(name: str, temp: Path) -> str:
    """How much can be read from an hourly copy that is not used."""
    rows = row_counts(temp)
    if name == PAIR_DATABASES[0]:
        count = _number(rows.get("memories", 0), "memory", "memories")
    elif name == PAIR_DATABASES[1]:
        count = _number(rows.get("hebbian_edges", 0), "link", "links")
    else:
        count = _number(sum(rows.values()), "entry", "entries")
    return f"{count} can be read from it."


def _counted(name: str, temp: Path) -> str:
    """How much a reading holds, as the question says it: of the pair the memories and the links, else each table's rows."""
    rows = row_counts(temp)
    if name == PAIR_DATABASES[0]:
        return f"{rows.get('memories', 0)} memories"
    if name == PAIR_DATABASES[1]:
        return f"{rows.get('hebbian_edges', 0)} links between them"
    return f"{name}: " + (", ".join(f"{table} {count}" for table, count in rows.items()) or "no tables with rows")


def _links_backup(persona_dir: Path) -> str:
    """What the question says of the copy of the links that are gone."""
    hebbian = PAIR_DATABASES[1]
    if stat_path(database_copy_path(persona_dir / hebbian)) is None:
        return "There is no backup."
    return f"Their last backup is from {_copy_time(persona_dir, hebbian, None)[0]}."


def _links_gone_alone(persona_dir: Path, found: dict[str, Path]) -> str:
    """The whole question when only the links between memories are gone and the memories are sound."""
    memories = PAIR_DATABASES[0]
    held = _number(row_counts(found[memories]).get("memories", 0), "memory", "memories")
    return (
        f"The links between memories (hebbian.db) are gone and there is no backup of them that the app can use for a normal "
        f"repair. {_links_backup(persona_dir)} {kindled_name(persona_dir)}'s memories can still be read: {held}. Start again "
        "with these memories and no links? If you say no, nothing is changed and the app stays stopped. This question stays "
        "here."
    )


def _findings(
    persona_dir: Path,
    ready: list[tuple[list[str], dict[str, Path], list[str], list[str]]],
    unreadable: list[str],
    unfinished: list[str],
    in_the_way: set[str],
) -> str:
    """The question's words: what can be read of each database, what cannot be fixed, and what a yes does."""
    noted = set(damage_note.noted_databases(persona_dir))
    damaged_lines, absent, counts = [], False, []
    for group, found, _, _ in ready:
        for name in group:
            db = persona_dir / name
            if database_file_state(db) is not DatabaseFile.PRESENT:
                absent = absent or name in found  # gone links have their own paragraph
            elif name in noted and not _passes_the_look(db):
                none = "" if stat_path(database_copy_path(db)) is not None else " There is no backup."
                damaged_lines.append(f"Damaged file: {db}.{none}")
        if group == list(PAIR_DATABASES):
            pair = [_counted(name, found[name]) for name in group if name in found]
            counts.append(" and ".join(pair))
        else:
            counts += [_counted(name, temp) for name, temp in found.items()]
    readable = f"This can still be read: {'; '.join(counts)}."
    lack = "that the app can use for a normal repair"
    if absent:
        words = [f"A database cannot be used and there is no backup of it {lack}. {readable}", *damaged_lines]
    else:
        words = [f"A database is damaged and there is no backup of it {lack}.", *damaged_lines, readable]
    words += [sentence for _, _, said, _ in ready for sentence in said]
    words += unfinished
    words += [paragraph for _, _, _, paragraphs in ready for paragraph in paragraphs]
    if unreadable:
        words.append(damage_note.unreadable_words(unreadable))
    if in_the_way:
        words.append(damage_note.folder_words(persona_dir, sorted(in_the_way)))
    if unreadable or in_the_way:
        words.append(damage_note.help_words(bool(in_the_way)))
        words.append("Even if you say yes, the app stays stopped until that is solved.")
    words.append(
        "The makers of the database software (SQLite) say recovered data cannot be fully trusted. Entries may be changed or "
        "no longer fit together. Deleted entries may come back."
    )
    if absent:
        words.append("Use what can be read in its place? The rest will be missing.")
    else:
        words.append(
            "Use what can be read in place of the damaged database? The rest will be missing. The damaged file is kept in "
            f"{persona_dir / dev_constants.DAMAGED_FILES_DIRNAME} for {dev_constants.DAMAGED_FILES_MAX_AGE_DAYS} days and "
            "then deleted."
        )
    words.append("If you say no, nothing is changed and the app stays stopped. This question stays here.")
    return "\n".join(words)


def _salvage_answers(persona_dir: Path) -> list[tuple[Path, str]]:
    """The window's waiting answers to the salvage question, oldest first."""
    return [
        (path, request["answer"])
        for path, request in question_notice.requests(persona_dir)
        if request["question"] == question_notice.SALVAGE
    ]


def _ask_to_salvage(
    persona_dir: Path, names: list[str], words: str, sleep: Callable[[float], None], *, no_goes_on: bool = False
) -> str | None:
    """Ask the question and wait for the answer, "yes" or, with ``no_goes_on`` (the second question, #838 B87Q), "no"; None
    when the note went away. Any other "no" is taken and the question stays: there is no other state, and nothing tries again
    by a timer (spec 8.11 step 5)."""
    new = damage_note.noted_field(persona_dir, "words") != words
    damage_note.ask_salvage(persona_dir, words)
    if new:  # an answer that waits from before was given to other words; one given to these words is carried out
        for path, _ in _salvage_answers(persona_dir):
            delete_file(path)
        for name in names:
            _report(persona_dir, name, "salvage_offered", words)
    while _note_there(persona_dir, if_unseen=True):
        answers = _salvage_answers(persona_dir)
        answer = answers[-1][1] if answers else None  # the last press counts
        if answer == "yes" or (answer == "no" and no_goes_on):
            for name in names if answer == "yes" else ():
                detail = "you agreed to use what can be read in place of the damaged database"
                if name == _LINK_DATABASE:
                    detail += _LINKS_HELD
                _report(persona_dir, name, "salvage_agreed", detail)
            damage_note.set_state(persona_dir, "restoring")  # the answer is taken (spec 8.5)
            return answer
        for path, _ in answers:
            logger.warning("the user did not agree to the salvage of %s; it can still be agreed to", persona_dir.name)
            delete_file(path)
        sleep(shutdown.POLL_S)
    return None


def _swap_salvaged(
    persona_dir: Path, group: list[str], found: dict[str, Path], stamp: str, aside: _KeptAside
) -> None:
    """Swap the salvaged databases of one group in (spec 8.11 step 6). Every hourly copy of the group is kept aside too, read
    or not (build answers B14, B53), and every older copy, neither read nor deleted (build answer B92), and so is what lies at a ``hebbian.db`` that is gone, which the next open makes new. A
    further attempt adds to the folder of an earlier one (``aside``, build answer B83). No log is replayed: the pair's logs
    are moved aside, to be made anew, and the pair record says what is there now."""
    databases = [persona_dir / name for name in group]
    aside.forget_put(databases)  # what a salvage puts in place cannot be made again: a later attempt keeps it
    stamp = aside.folder(persona_dir, databases) or stamp
    aside.folders.add(f"{dev_constants.DAMAGED_FILES_DIRNAME}/{stamp}")  # for `_count_the_days`
    copies = [copy for db in databases if stat_path(copy := database_copy_path(db)) is not None]
    older = [copy for db in databases if stat_path(copy := database_older_copy_path(db)) is not None]
    for copy in copies + older:  # before the swap: a repair killed after it finds the copy kept
        aside.keep_copy(persona_dir, copy, stamp)
    for name in group:
        if name not in found:
            db = persona_dir / name
            move_database_aside(db, persona_dir, replacement_follows=False, stamp=stamp)
            for suffix in ("", *dev_constants.DATABASE_SIDECAR_SUFFIXES):
                if stat_path(db.with_name(db.name + suffix)) is not None:
                    raise OSError(f"the file {db.name}{suffix} could not be moved out of the way")
    _swap(persona_dir, list(found), list(found.values()), stamp, aside)
    for copy in copies:  # before the record, which must not match a copy that stays
        delete_file(copy)
    for name in group:  # the temps of a restore that was tried first: left, they would read as a half-made swap
        remove_database_files(_temp(persona_dir / name))
    if group != list(PAIR_DATABASES):
        return
    logs = _logs_there(databases)
    if logs:
        # Accepted edge (#838, P4): a folder a person put where a change log or a ``-wal`` file belongs is moved aside with the
        # old files and deleted with them after 14 days; nothing in the app makes one.
        for db in databases:
            set_change_log_aside(db, persona_dir, stamp)
        fsync_dir(logs[0].parent)
        # Accepted edge (#838, P4): a repair killed between the move and here writes no such row.
        kept = persona_dir / dev_constants.DAMAGED_FILES_DIRNAME / stamp
        detail = (
            f"the change log was set aside and is kept at {kept} until "
            f"{until_words(f'{dev_constants.DAMAGED_FILES_DIRNAME}/{stamp}/x').removeprefix(' until ')}; the repair did not "
            "put it into the databases, so some of the newest memories or links may be only in it"
        )
        _report(persona_dir, PAIR_DATABASES[0], "kept_aside", detail)
    now = iso_utc(datetime.now(UTC))
    record = {name: record_entry(persona_dir / name, now) for name in found} if len(found) == len(group) else {}
    write_json(persona_dir / dev_constants.DB_PAIR_RECORD_FILENAME, record)


def _noted(persona_dir: Path) -> list[str]:
    """The databases to repair. A note that reads but does not say which is rebuilt by testing them all (spec 8.5); an
    ``OSError`` on reading it is a failed attempt, the note left.

    Such a note is first made anew with no database in it, so that it carries the time of this repair; then, when the pair is
    not repaired, its two files are looked at as :func:`_tell_of_no_entries` does, so that a repair that finds nothing does not
    end without a word of a lost ``memories.db`` (build answer B81).

    Accepted edges (P4):
    - another database that is gone, with nothing that shows it, is named nowhere and goes with no word;
    - a repair stopped between the look and the note's removal writes the look's rows again, the notice not;
    - on a full disk the note cannot be made anew, so the app stays off until there is room;
    - a note that read but named nothing loses the time it had, so the kept folders' days move by this repair's time only;
    - the pair is not compared with its change log here: an emptied ``memories.db`` whose log is there is told of, and the
      next open finds it behind the log and restores it, the notice then out of date."""
    try:
        named = damage_note.read_note(persona_dir).get("databases", [])
        names = [name for name in named if name in damage_note.STOPPING_DATABASES]
    except JsonFileError as exc:  # json-io: ok -- #838 spec 8.5: an unparseable note is rebuilt below
        if exc.kind == "io":  # a disk fault says nothing about what the note names
            raise
        names = []
    except TypeError:  # "databases" is not a list
        names = []
    if names:
        return names
    # a note that a repair has already made anew keeps its time: the notice is then written once
    if damage_note.noted_field(persona_dir, "finder") != "repair":
        with file_lock(damage_note.note_path(persona_dir)):
            damage_note.write_note(persona_dir, [], "repair", state="restoring")
    failed = [name for name in sorted(damage_note.STOPPING_DATABASES) if _is_broken(persona_dir / name)]
    if any(name in PAIR_DATABASES for name in failed):
        failed = list(PAIR_DATABASES) + [name for name in failed if name not in PAIR_DATABASES]
    else:  # before the note names anything, so that a look that fails is made again
        _report_no_entries(persona_dir, _tell_of_no_entries(persona_dir, list(PAIR_DATABASES)))
    if failed:
        # A temp beside a database says that its swap may be half made, which no look can tell: it counts as begun.
        # Accepted edges (#838 B55, P4; two faults at once): a salvage's half-made swap leaves no such temp, and a note made
        # anew has a new time, so an offer of the repair that was killed can stand beside the new one.
        begun = [name for name in failed if stat_path(_temp(persona_dir / name)) is not None]
        with file_lock(damage_note.note_path(persona_dir)):
            damage_note.write_note(persona_dir, failed, "repair", state="restoring", begun=begun)
    return failed


def _is_broken(db: Path) -> bool:
    """True when ``db`` is emptied, damaged, or was left half swapped (its temp file is there). A check that could not be made
    raises: the note is then kept and the attempt tried again."""
    return stat_path(_temp(db)) is not None or _fails_check(db)


def _fails_check(db: Path, *, leave: bool = False) -> bool:
    """True when ``db`` is emptied or damaged; a check that could not be made raises. ``leave``: nothing beside or in the file
    is written, an index mend included."""
    state = database_file_state(db)
    if state is not DatabaseFile.PRESENT:
        return state is DatabaseFile.EMPTIED
    try:
        try:
            if leave:
                check_database_file(db, caller="repair", read_only=True, uri_options=untouched_uri_options(db))
            else:
                check_database_file(db, caller="repair", read_only=True, mends=db)
        except (BrainIntegrityError, sqlite3.OperationalError) as exc:
            cause = exc.__cause__ if isinstance(exc, BrainIntegrityError) else exc
            if getattr(cause, "sqlite_errorcode", None) != sqlite3.SQLITE_READONLY_ROLLBACK:
                raise
            check_database_file(db, caller="repair", mends=db)  # a left journal is rolled back, as at a finder's own open
    except BrainIntegrityError as exc:
        if not integrity_retry.is_damage(exc):
            raise
        return True
    return False


def _temp(db: Path) -> Path:
    return db.with_name(db.name + _TEMP_SUFFIX)


def _is_folder(path: Path) -> bool:
    try:
        found = stat_path(path)
    except OSError:  # json-io: ok -- #838: what cannot be looked at goes the way of a database that cannot be read
        return False
    return found is not None and found.is_dir


def _folder_in_the_way(persona_dir: Path, paths: list[Path]) -> str | None:
    """The folder (persona-relative) that keeps one of ``paths``, which this repair will move aside, from being kept aside, or
    None (spec 8.7, 5.1). Asked of each database (its side files share its folder) and of each change log that is to be moved."""
    for path in paths:
        if keep_aside_decision(path, persona_dir) is not KeepAside.PERSONA:
            return path.parent.relative_to(persona_dir).as_posix()
    return None


def _restore(
    persona_dir: Path,
    names: list[str],
    stamp: str,
    action: AnomalyAction | None = None,
    *,
    older: object = None,
    offer: _HeldOffer | None = None,
    aside: _KeptAside | None = None,
) -> None:
    """Restore one group (the pair, or one database) from its verified copy: temps, checks, then the swap. ``action``
    replaces the action of the rows. The row of the database named ``older`` also says that it was older than the app's own
    records of it and where that file is kept (spec 8.6), as the note records it before anything is swapped, and the window is
    told the same with the way back (:func:`_tell_of_older`). ``offer`` is given by the repair process alone: the note then
    says before the first move that the repair has begun on these files, and the add-back question is written before it too,
    with the comparison made of the files that lie in place at this attempt. A put-back writes no note; it gives ``aside``,
    the bridge's record.

    The databases without a change log say in their row what is not in the copy and where the damaged file is kept. As a
    rule that is about an hour of writes; after a step back to an older version, which makes no copies, it can be all that was
    written there until the first copy after the return (accepted, S15; B65, P4).

    Accepted edge of "begun" (build answers B55, B66; P4): a repair that was stopped, or failed, after it had begun makes no
    look and puts the copy over what lies in place, also over a file that was mended by hand meanwhile or that an older version
    of the app wrote to. For the pair what the comparison finds there is offered back; what it cannot see, and what was written
    into one of the other four, stays only in the kept file.

    Accepted edge (P4): the put-back of a rebuildable database does not ask :func:`_folder_in_the_way` first; behind a folder
    that links out of the persona folder it fails and is tried again at the next maintenance pass, the app on."""
    databases = [persona_dir / name for name in names]
    temps, record = _verified_temps(persona_dir, databases)
    pair = names == list(PAIR_DATABASES)
    lost = _replay(databases, temps) if pair else None  # why the logged changes could not be replayed
    if lost is not None and not record:  # copies go back unreplayed only under a record that matches both (B93)
        for temp in temps:
            remove_database_files(temp)
        raise _NoVerifiedCopyError(
            f"the record that pairs the two backups is lost, and the changes cannot be redone: {lost}"
        )
    if offer is not None:
        aside = offer.aside
    aside = aside or _KeptAside()
    if lost is not None:  # what an earlier attempt's replay put in place cannot be made again now (B83)
        aside.forget_put(databases, replayed_only=True)
    logs: list[Path] = []  # to be moved aside below
    if lost is not None:
        temps, record = _verified_temps(persona_dir, databases)  # the copies as they are: nothing half replayed
        logs = _logs_there(databases)
        folder = _folder_in_the_way(persona_dir, logs)
        if folder is not None:
            for temp in temps:  # nothing of the group is swapped
                remove_database_files(temp)
            raise _FolderInTheWayError(folder)
        if logs and not is_writable(logs[0].parent):  # found now, so that no attempt swaps and then cannot move them
            raise _cannot_move_logs(logs[0].parent)
    # The pair's copy time is the record's (spec 8.3); with a lost record, and for another database, the copy file's own time.
    times = {
        name: record.get(name, {}).get("copied_at")
        or iso_utc(datetime.fromtimestamp(stat_path(database_copy_path(db)).mtime_ns / 1e9, UTC))
        for name, db in zip(names, databases, strict=True)
    }
    found = None
    links = _hold_links(temps[0]) if names == [_LINK_DATABASE] else None  # before anything is moved: a failure swaps nothing
    stamp = aside.folder(persona_dir, databases) or stamp
    if offer is not None:
        if pair and lost is None:
            begun = damage_note.begun_of(damage_note.read_note(persona_dir))
            found = offer.compare(temps, bool(begun.intersection(names)))
        damage_note.set_begun(persona_dir, names)  # nothing is moved when this cannot be written
        if pair:
            offer.make(stamp, times["memories.db"], lost, found)
    _swap(persona_dir, names, temps, stamp, aside, older, replayed=pair and lost is None)
    for name, db in zip(names, databases, strict=True):
        copied = times[name]
        usual: AnomalyAction = "database_restored" if lost is None else "restored_without_replay"
        detail = f"restored from the backup of {copied}"
        if name == older:
            where = damage_note.noted_field(persona_dir, "older_kept") or dev_constants.DAMAGED_FILES_DIRNAME
            replayed = ", with the changes recorded after it" if pair and lost is None else ""
            detail = (
                f"the database was older than the app's own records of it; the older file is kept at {where}; "
                f"{detail}{replayed}"
            )
        if lost is not None:
            detail += f"; the changes made after it could not be redone: {lost}"
        elif pair and name != older:  # the older row has said it
            detail += "; the changes recorded after it were made again"
        if found is not None:
            detail += _found_words(found)
        if not pair and action is None:  # one of those without a change log
            detail += "; what was written after that time is not in it"
            where_kept = aside.last.get(db)  # that of an earlier attempt, when this one kept nothing
            if where_kept is not None and stat_path(where_kept) is not None:
                kept = where_kept.relative_to(persona_dir).as_posix()
                detail += f"; the damaged file is kept at {kept}{until_words(kept)}"
        if links is not None:
            detail += _LINKS_HELD
        _report(persona_dir, name, action or usual, detail)
        if links is not None:
            _tell_of_links(persona_dir, links, copied)
        if name == older:
            _tell_of_older(persona_dir, name, where, copied, lost)  # before the logs go and before the note does
    if lost is not None:
        # The old log's numbers would be ahead of the restored counter, which the next open would call damage (spec 8.7): the log
        # is made anew, after the loss is reported and before the note goes.
        # Accepted edge (P4): a repair killed between the swap and here runs again from the copy. What showed the loss can be
        # gone then (the damaged file's counter): the recorded changes are replayed, and only the offer, made before the
        # swap, still tells of it.
        if logs:
            for db in databases:
                set_change_log_aside(db, persona_dir, stamp)
            fsync_dir(logs[0].parent)


def _passes_the_look(db: Path) -> bool:
    """Whether ``db`` passes the repair's look with nothing mended: present and sound, and not behind its change log or its
    copy. One that cannot be looked at does not pass. The comparison counts links only from a ``hebbian.db`` that passes: a link
    that weakened away is not in it any more, while an older or damaged file can still show it (B65)."""
    try:
        return not _fails_check(db, leave=True) and lost_changes(db, database_is_held) is None
    except Exception as exc:  # noqa: BLE001 - a comparison that fails never stops the repair
        logger.warning("repair: %s could not be looked at (%s)", db.name, exc)
        return False


def _counter_left_as_it_is(db: Path) -> int | None:
    """``db``'s counter, read so that no file is made or changed beside it (the swap refuses a ``-wal`` beside a temp file);
    None when it cannot be read."""
    try:
        return stored_counter(db, untouched_uri_options(db))
    except (OSError, *integrity_retry.DATABASE_FAULTS):
        return None


def _found_words(found: recovery.Found) -> str:
    """What a row says of the comparison before a restore (B65)."""
    words = ""
    if found.memories or found.links or not found.unsure:
        # SQLite drops a damaged ``-wal`` from the fault on without a word, so the numbers claim no more than what was read.
        # Accepted edge (P4, B77): a memory or link that stood only there, with no record, is lost.
        words = (
            f"; only the replaced file holds {_number(found.memories, 'memory', 'memories')} and "
            f"{_number(found.links, 'link', 'links')}, as far as that file could be read"
        )
    if found.unsure:
        words += "; it cannot be told whether changes that were never recorded are lost with the replaced file"
    return words


def _swap(
    persona_dir: Path,
    names: list[str],
    temps: list[Path],
    stamp: str,
    aside: _KeptAside,
    older: object = None,
    *,
    replayed: bool = False,
) -> None:
    """Keep the databases of one group aside in the dated folder ``stamp`` and rename ``temps`` over them (spec 8.7 step 3
    (d)). Nothing is kept when all that lies in place is kept already (``aside``, build answer B66); of a database that is
    kept in that folder already only the side files go there (B83). ``older`` is the name of the database whose kept file the
    note is to say; ``replayed``, that ``temps`` hold the change log."""
    databases = [persona_dir / name for name in names]
    for temp in temps:  # after the last thing that writes them: a replay, a check's mend or the salvage
        for suffix in dev_constants.DATABASE_SIDECAR_SUFFIXES[:2]:  # the journal and the -wal hold what the rename would lose
            if stat_path(temp.with_name(temp.name + suffix)) is not None:
                raise OSError(f"a file was left beside the new file: {temp.name}{suffix}")
    again = aside.already(databases)
    if not again:
        aside.folders.add(f"{dev_constants.DAMAGED_FILES_DIRNAME}/{stamp}")
    for name, db in zip(names, databases, strict=True):  # all kept aside before the first rename: a failure swaps nothing
        if again:
            for suffix in dev_constants.DATABASE_SIDECAR_SUFFIXES:  # empty ones and a -shm, which hold nothing
                delete_file(db.with_name(db.name + suffix))
        else:
            live = stat_path(db)
            dated = persona_dir / dev_constants.DAMAGED_FILES_DIRNAME / stamp
            held = live is not None and aside.holds(db, live, dated)
            # recorded as soon as the copy is made, also when a side file then cannot be moved
            kept = move_database_aside(
                db,
                persona_dir,
                replacement_follows=True,
                stamp=stamp,
                sidecars=dev_constants.DATABASE_SIDECAR_SUFFIXES if held else None,
                on_kept=None if live is None or held else partial(aside.kept, db, live.key),
            )
            if live is not None and not held and kept is None:
                raise OSError(f"a copy of the damaged file {db.name} could not be kept")
        where = aside.last.get(db)
        if name == older and where is not None:
            damage_note.set_older_kept(persona_dir, where.relative_to(persona_dir).as_posix())
        for suffix in dev_constants.DATABASE_SIDECAR_SUFFIXES:
            # a sidecar of the damaged file must not meet the new one
            if stat_path(db.with_name(db.name + suffix)) is not None:
                raise OSError(f"the file {db.name}{suffix} could not be moved out of the way")
    for db, temp in zip(databases, temps, strict=True):  # memories first, then hebbian
        key = stat_path(temp).key
        replace_file(temp, db)  # atomic-write: ok -- publishes a checked database over the damaged one by rename
        aside.put(db, key, replayed)


def _tell_of_older(persona_dir: Path, name: str, where: str, copied: str, lost: str | None) -> None:
    """The window's information notice after a newer state was put over an older database (spec 6.5, B45 Q2). ``where`` is
    where the older file is kept, as the row has it. A notice that cannot be written is logged: the repair goes on.

    Accepted edges (P4): there is none after a salvage (which does not come through here), and none when another finder wrote
    the note first, without the cause; the row in the log stays. When the note could not record the kept file's place, the
    notice names the folder of the kept files and no day."""
    try:
        until = until_words(where)
        put_back = f"The app replaced it with the hourly copy of {local_display(copied)}"
        if lost is None:
            put_back += " and redid the changes saved since then."
        else:
            put_back += ". The changes made after that time could not be redone."
        if until:
            kept = f"The older file is kept at {persona_dir / where}{until}, then deleted."
        else:
            days = dev_constants.DAMAGED_FILES_MAX_AGE_DAYS
            kept = f"The older file is kept at {persona_dir / where} for {days} days and then deleted."
        kindled = kindled_name(persona_dir)
        why = (
            f"{persona_dir / name}: This file was older than the app's own records of it. {put_back} {kept}\n"
            f"If you put the older file there on purpose and want to go back, quit the app and stop {kindled}'s background "
            f"service (in a terminal: nell supervisor stop --persona {persona_dir.name}). Then move this kindled's folder, "
            f"{persona_dir}, somewhere safe. Make an empty folder with the same name in the same place. Copy everything that "
            "is inside a complete older copy of the folder into it. Then start the app. If you put back only the single file, "
            "the app will replace it again, and may then ask whether to add its memories."
        )
        found_at = damage_note.noted_field(persona_dir, "found_at")
        question_notice.add_info(persona_dir, name, why, repaired=True, found_at=found_at)
    except (OSError, ValueError) as exc:  # json-io: ok -- #838 spec 6.5: the notice does not hold up the repair
        logger.warning("could not tell the user that %s of %s was older (%s)", name, persona_dir.name, exc)


def _hold_links(temp: Path) -> int:
    """Make ``temp``, a copy or a salvage of the peer-link database, safe to put in place: nothing in it can be sent on until the
    user resumes a link (#838 B103). Returns how many links it holds. Any failure is the attempt's."""
    with closing(KindledLinkStore(temp, integrity_check=False)) as store:  # its layout step adds what an older file lacks
        return store.hold_links(datetime.now(UTC))


def _tell_of_links(persona_dir: Path, links: int = 0, copied: str | None = None) -> None:
    """The window's information notice after the peer-link database was put back (#838 B103): from the copy of ``copied``, or
    with None from a salvage. After a restore without a link only while the settings show use, so that links made after the copy
    do not vanish without a word. A notice that cannot be written is logged: the repair goes on."""
    try:
        if copied is not None and not links:
            try:
                config = PersonaConfig.load(persona_dir / "persona_config.json", persona_dir=persona_dir)
                if not (config.kindled_link_enabled or config.kindled_relay_url):
                    return
            except (OSError, ValueError):  # json-io: ok -- #838 B103: a file that cannot be read counts as use
                pass  # accepted (P4): a damaged one with no backup reads as the defaults, so as no use
        whose = f"{kindled_name(persona_dir)}'s links to other kindled were"
        paused = (
            "Every link that could send is now paused: nothing is sent to it, and messages from it are not kept. Open Kindled "
            "Links, resume each link you still want and block the rest."
        )
        if copied is not None:
            why = (
                f"{whose} put back as they were on {local_display(copied)}. Anything you changed after that is gone, so a link "
                f"you have since blocked or revoked may show only as paused. {paused} A link made after that time, or still "
                "being set up then, has to be made again."
            )
        else:
            why = (
                f"{whose} rebuilt from a damaged file and may be missing recent changes, so a link you have blocked or revoked "
                f"may show only as paused. {paused} A link that could not be read, or was still being set up, has to be made "
                "again."
            )
        found_at = damage_note.noted_field(persona_dir, "found_at")
        question_notice.add_info(persona_dir, _LINK_DATABASE, why, repaired=True, found_at=found_at)
    except (OSError, ValueError) as exc:  # json-io: ok -- #838 spec 6.5: the notice does not hold up the repair
        logger.warning("could not tell the user about the links of %s (%s)", persona_dir.name, exc)


def _logs_there(databases: list[Path]) -> list[Path]:
    """The change logs of ``databases`` that have a file; none when a file stands where their folder belongs."""
    logs = [_change_log_path(db) for db in databases]
    if not logs[0].parent.is_dir():
        return []
    suffixes = ("", *dev_constants.DATABASE_SIDECAR_SUFFIXES)
    return [log for log in logs if any(stat_path(log.with_name(log.name + s)) is not None for s in suffixes)]


def _verified_temps(persona_dir: Path, databases: list[Path]) -> tuple[list[Path], dict]:
    """Each database's copy as a temp file beside it, checked, and the pair record used (empty for a database outside the
    pair, and for a lost record: absent, empty or unreadable). ``_NoVerifiedCopyError`` when there is none that can be used (a
    missing copy, a pair record that names copies and does not match both, a copy that is damaged or holds no table); any
    other fault is an ``OSError`` or ``sqlite3.Error`` of a failed attempt.

    A lost record refuses nothing here: the replay of the change logs brings both copies to one moment (#838 B93). Accepted
    edge (P4, the owner): with the record lost, one copy swapped by hand for an older one and exactly one cleared change
    between it and its partner, the replay goes over that break and the change is lost without a word."""
    copies = [database_copy_path(db) for db in databases]
    found = [stat_path(copy) for copy in copies]
    if any(one is None for one in found):
        raise _NoVerifiedCopyError("a backup is missing")
    record: dict = {}
    if [db.name for db in databases] == list(PAIR_DATABASES):
        path = persona_dir / dev_constants.DB_PAIR_RECORD_FILENAME
        record = read_json(path, default=dict, recover=Recovery.HEAL, expect=dict, persona_dir=persona_dir)
        for db, one in zip(databases, found, strict=True) if record else ():
            entry = record.get(db.name)
            if not isinstance(entry, dict) or entry.get("size") != one.size:
                raise _NoVerifiedCopyError("the two memory backups do not belong together")
    temps = [_temp(db) for db in databases]
    reusable = sum(left.size for temp in temps if (left := stat_path(temp)) is not None)
    if shutil.disk_usage(persona_dir).free + reusable < sum(one.size for one in found):
        raise OSError(errno.ENOSPC, "not enough free space for the restore", str(persona_dir))
    for db, copy, temp in zip(databases, copies, temps, strict=True):
        for suffix in dev_constants.DATABASE_SIDECAR_SUFFIXES:  # left by a killed check: never applied to the new temp
            delete_file(temp.with_name(temp.name + suffix))
        fresh = temp.with_name(temp.name + ".new")
        remove_database_files(fresh)
        try:
            with closing(open_copy_source(copy)) as source:  # the shared copy, which leaves its file written to the disk
                copy_database(source, fresh)
            replace_file(fresh, temp)  # atomic-write: ok -- over a temp that is there, so that it is never absent in between
            if record and stored_counter(temp) != record[db.name].get("counter"):
                raise _NoVerifiedCopyError("the two memory backups do not belong together")
            check_database_file(temp, caller="repair", mends=db)
            if not copy_holds_its_table(temp, db.name):
                raise _NoVerifiedCopyError(f"the backup of {db.name} does not hold its table")
        except UnicodeDecodeError as exc:  # from reading the counter: SQLite's error text quotes a damaged file's bytes
            raise _NoVerifiedCopyError(f"the backup of {db.name} is damaged") from exc
        except BrainIntegrityError as exc:
            if not integrity_retry.is_damage(exc):
                raise
            raise _NoVerifiedCopyError(f"the backup of {db.name} is damaged") from exc
        except sqlite3.DatabaseError as exc:  # from the copy or from reading the counter
            code = getattr(exc, "sqlite_errorcode", None)
            if code is None or code & 0xFF not in (sqlite3.SQLITE_CORRUPT, sqlite3.SQLITE_NOTADB):
                raise
            raise _NoVerifiedCopyError(f"the backup of {db.name} cannot be read as a database") from exc
    return temps, record


def _replay(databases: list[Path], temps: list[Path]) -> str | None:
    """Replay the changes logged after the copy onto the temp files of the pair (spec 8.7 step 3 (b)); None when they were, else
    why not. Both or neither: each file's transaction is committed only once both have applied. The temps then pass the
    integrity check again (step (c)). A held file, a full disk or a disk error raises: a failed attempt."""
    counters = [readable_counter(db) for db in databases]
    # each temp gets its store's own layout step first, so that a column or table a newer version added is there
    setups = [MemoryStore.layout_setup(temps[0]), HebbianMatrix.layout_setup(temps[1])]
    opened: list[sqlite3.Connection] = []
    try:
        for db, temp, setup, counter in zip(databases, temps, setups, counters, strict=True):
            profile = OpenProfile(dev_constants.SQLITE_STORE_BUSY_TIMEOUT_S, autocommit=True)  # records nothing
            opened.append(
                open_store_connection(temp, caller="replay", integrity_check=False, profile=profile, setup=setup)
            )
            replay_change_log(opened[-1], db, counter)
        for conn in opened:
            conn.commit()
    except ReplayImpossibleError as exc:  # json-io: ok -- #838 spec 8.7: the restore reports the reason
        return str(exc)
    except integrity_retry.DATABASE_FAULTS as exc:  # json-io: ok -- #838 spec 8.7: the layout step, a row or a commit; as above
        if is_not_the_files_fault(exc):
            raise
        return f"the record of changes cannot be applied: {exc}"
    finally:
        for conn in opened:
            conn.close()  # which rolls back what was not committed
    for db, temp in zip(databases, temps, strict=True):
        try:
            check_database_file(temp, caller="replay", mends=db)
        except BrainIntegrityError as exc:
            if not integrity_retry.is_damage(exc):
                raise
            return f"{db.name} failed its check after the changes were applied"
    return None


def _report(persona_dir: Path, name: str, action: AnomalyAction, detail: str, *, failed: bool = False) -> bool:
    """One row of the repair (spec 6.1); a failure (``failed``) is one row per file per throttle interval. True if a row was
    written."""
    return report_anomaly(
        persona_dir,
        BrainAnomaly(
            timestamp=datetime.now(UTC),
            file=name,
            kind="sqlite_integrity_fail",
            action=action,
            quarantine_path=None,
            likely_cause="unknown",
            detail=detail[:500],
        ),
        failure_of=persona_dir / name if failed else None,
    )


#: What the put-back has kept, for as long as this bridge runs: a pass copies no unchanged file again, also at a ``-wal`` that
#: cannot be moved (#838 8.5, build answer B96). Accepted edges (P4): a restart of the bridge keeps one set more; the 14 days
#: of a set count from its folder's last new entry, so after a swap that failed for days it can go soon after the put-back.
_put_back_aside = _KeptAside()


def put_back_rebuildable(persona_dir: Path) -> None:
    """The maintenance pass's part for a rebuildable database (spec 8.5, the baseline; S79): no note, stop or repair process.

    The ordinary open is the finding (a process's first open runs the integrity check, and every connect the test for an empty
    or missing file), so a restart between a finding and the pass loses nothing. A database whose open is refused gets one more
    look, and only if it is still broken is its set kept aside and the verified copy put in its place. With no verified copy
    the path is left empty for the next open to fill, and a copy that failed its check is kept aside with the set. A failure
    is one ``io_fault`` row, the refusal stays and the next pass tries again.

    Accepted edges (#838 step 37, P4):
    - a process that still has the old file open keeps writing to the moved one (S79);
    - damage that appears after the bridge's first open of the file is found at its next start;
    - a copy cut to zero bytes by the disk passes its check and is put back as an empty database.
    """
    for name in sorted(damage_note.REBUILDABLE_DATABASES):
        db = persona_dir / name
        try:
            if database_file_state(db) is DatabaseFile.NEW:
                end_put_back_refusal(db)  # a rebuild that failed after the move leaves nothing to refuse
                continue
            try:
                open_store_connection(
                    db, caller="put-back", integrity_check=False, profile=strict_wal_profile()
                ).close()
                continue
            except BrainIntegrityError:  # json-io: ok -- #838 spec 8.5: the refused open is the finding; looked at again below
                pass
            delete_file(_temp(db))  # a left temp would make `_is_broken` read a half-swapped pair
            if _is_broken(db):
                _put_back(persona_dir, name)
            end_put_back_refusal(db)
        except (OSError, *integrity_retry.DATABASE_FAULTS, BrainIntegrityError) as exc:
            logger.warning("could not put back %s of %s (%s)", name, persona_dir.name, exc)
            report_io_fault(persona_dir, db, exc, file=name)


def _put_back(persona_dir: Path, name: str) -> None:
    """Put the verified copy of a rebuildable database in its place, or clear the way for an empty one."""
    db = persona_dir / name
    stamp = _filename_safe_timestamp(datetime.now(UTC))
    _put_back_aside.forget_put([db])  # what an earlier put-back put there is kept like any other file
    try:
        _restore(persona_dir, [name], stamp, action="rebuildable_put_back", aside=_put_back_aside)
    except _NoVerifiedCopyError as exc:
        move_database_aside(db, persona_dir, replacement_follows=False, stamp=stamp)
        for suffix in ("", *dev_constants.DATABASE_SIDECAR_SUFFIXES):
            if stat_path(db.with_name(db.name + suffix)) is not None:
                raise OSError(f"the file {db.name}{suffix} could not be moved out of the way") from exc
        copy = database_copy_path(db)
        if stat_path(copy) is not None:  # beside the database, so the mover's decision above holds for it too
            move_aside(copy, persona_dir, stamp)  # left in place, it would make the empty path read as damage
        remove_database_files(_temp(db))
        detail = f"there is no good backup ({exc}), so an empty one is made the next time it is used"
        _report(persona_dir, name, "rebuildable_rebuilt", detail)


def _start_the_app(persona_dir: Path, sleep: Callable[[float], None]) -> None:
    """Start the bridge by the usual start (spec 8.7 (c)), again at the retry delays until one is running. ``sleep`` is the
    held offer's, so that it is tried while the app does not start."""
    args = Namespace(persona=persona_dir.name, idle_shutdown=30, client_origin="cli", attach=False)
    failures = 0
    while True:
        code, running = None, False
        try:
            if failures and daemon._ended_on_a_plain_stop(state_file.read(persona_dir)):  # noqa: SLF001
                return  # the user's plain stop is the last on record (a start of their own, or one from before the damage)
            code = daemon.cmd_start(args)
            if code == 0:
                return
        except Exception as exc:  # noqa: BLE001 - a start that raises is retried like one that fails
            report_io_fault(persona_dir, persona_dir / daemon.LOCKFILE, exc)
            logger.error("repair: the start of %s raised", persona_dir.name, exc_info=without_messages())
        try:
            running = state_file.is_running(persona_dir)
        except Exception as exc:  # noqa: BLE001 - a record that cannot be read ends no retry: taken as no bridge
            logger.warning("repair: could not tell whether a bridge of %s is running (%s)", persona_dir.name, exc)
        if running or _note_there(persona_dir, if_unseen=False):
            return  # someone else started it, or damage was found again and another repair has it
        if code is not None:  # a row of the start, not of a database
            failed = RuntimeError(f"after the repair, the start of the app ended with {code}")
            report_io_fault(persona_dir, persona_dir / daemon.LOCKFILE, failed)
        sleep(_delay(failures))
        failures += 1
