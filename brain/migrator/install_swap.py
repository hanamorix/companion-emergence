"""Install a migrated persona over a live one under the persona's start lock (#754).

`nell migrate --install-as X --force` replaces the live persona folder. A running bridge holds the start lock
(`bridge.json.lock`) for its whole life, and every rebuild runs under it, so a migrate that swaps the folders while
the lock is held lets that bridge or rebuild keep writing by path, into the newly installed persona. The migrators
call `refuse_install_over` before any migration work and swap the folders with `install_over`, which takes the lock.

`--output` goes the same way (#838 3.12): `refuse_output` before any work, then `output_build`, which builds in a new folder
beside the output folder and puts it in place with `install_over`. Nothing that is in the output folder is deleted.

An install calls `refuse_input_overlap` before any work, so it never writes into or clears the folder it reads.
"""

from __future__ import annotations

import os
import sys
import uuid
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from datetime import UTC, datetime
from pathlib import Path

from brain.bridge.daemon import LOCKFILE, acquire_lock, lock_holder, release_lock
from brain.paths import get_home
from brain.utils import file_ops

_IS_WINDOWS = sys.platform.startswith("win")

_MIGRATOR_MARKER_FILES = frozenset({"migration-report.md", "source-manifest.json", "memories.db"})


class OutputRefused(RuntimeError):  # noqa: N818 - named for what it is, as `ImportStopped`
    """A run refused for where it would write. Nothing was changed."""


# Said by every text that points to `--install-as`. PLACEHOLDER WORDING (#838): the final text is the owner's.
INSTALL_AS_NEEDS_FORCE = (
    "If a kindled of that name exists, --install-as needs --force, and the old one is then kept as a backup beside it."
)


def _holds_nothing(folder: Path) -> bool:
    """True when ``folder`` has nothing in it but the start lock, which a swap that did not happen leaves behind."""
    return set(file_ops.list_dir(folder)) <= {LOCKFILE}


def ensure_clobber_safe(path: Path, force: bool) -> None:
    """Refuse a non-empty `--output` folder without --force, and even with --force refuse one that doesn't look like a prior
    migration target (no migration-report.md / source-manifest.json / memories.db). Deletes nothing."""
    if _holds_nothing(path):
        return
    if not force:
        raise OutputRefused(f"Output directory is non-empty: {path}. Pass --force to overwrite.")
    if not any(file_ops.stat_path(path / m) for m in _MIGRATOR_MARKER_FILES):
        raise OutputRefused(
            f"Output directory {path} is not empty and does not contain any of "
            f"{sorted(_MIGRATOR_MARKER_FILES)} — refusing to clobber an "
            f"unrelated directory even with --force. Choose a different "
            f"output path or remove the directory first."
        )


def _lies_in(inner: Path, outer: Path) -> bool:
    """True when `inner` is `outer` or lies in it, told by the file system (`samefile`: another spelling, a case-blind disk)
    and, for a folder that is not there yet, by the text of the path. Both paths are resolved."""
    return inner.is_relative_to(outer) or any(file_ops.same_file(p, outer) for p in (inner, *inner.parents))


def _overlaps(a: Path, b: Path) -> bool:
    return _lies_in(a, b) or _lies_in(b, a)


def refuse_input_overlap(input_dir: Path, final_dir: Path) -> None:
    """Refuse an install whose input folder is, lies in or holds what it writes to (#838 3.12): the persona's folder, or
    `<name>.new`, which is cleared before the input is read. Writes nothing."""
    source = input_dir.resolve()
    for target in (final_dir, final_dir.with_name(f"{final_dir.name}.new")):
        if _overlaps(source, target.resolve()):
            raise OutputRefused(  # PLACEHOLDER WORDING (#838): the final text is the owner's.
                f"The input folder {input_dir} is, lies in or holds {target}, which the install writes to. Copy the input to "
                "a folder apart from the personas folder and import from there. Nothing was changed."
            )


def _output_in_use(out: Path) -> str:
    return (  # PLACEHOLDER WORDING (#838): the final text is the owner's.
        f"The output folder {out} is in use: another process holds {out / LOCKFILE} or a file in it. Stop it first, or use "
        f"--install-as <name>. {INSTALL_AS_NEEDS_FORCE} Nothing was changed."
    )


def refuse_output(out: Path, input_dir: Path, force: bool) -> None:
    """Every refusal of an `--output` run (``out`` resolved), before any work; writes nothing."""
    for path in (out, *out.parents):
        try:
            found = file_ops.stat_path(path)
        except NotADirectoryError:  # it lies under the file
            continue
        if found is not None and not found.is_dir:
            raise OutputRefused(  # PLACEHOLDER WORDING (#838): the final text is the owner's.
                f"{path} is a file, so {out} cannot be a folder. Choose another output folder. Nothing was changed."
            )
    personas = get_home() / "personas"
    entries = (personas / name for name in file_ops.list_dir(personas))
    kindled = [personas, *(p for p in entries if (st := file_ops.stat_path(p)) is not None and st.is_dir)]
    if any(_overlaps(out, folder.resolve()) for folder in kindled):
        raise OutputRefused(  # PLACEHOLDER WORDING (#838): the final text is the owner's.
            f"{out} is a kindled's own folder, lies in one or holds one (the kindleds are in {personas}). --output does not "
            f"write there. Use --install-as <name>. {INSTALL_AS_NEEDS_FORCE} Nothing was changed."
        )
    if _overlaps(out, input_dir.resolve()):
        raise OutputRefused(  # PLACEHOLDER WORDING (#838): the final text is the owner's.
            f"The input folder {input_dir} and the output folder {out} are the same folder, or one lies in the other. "
            "Choose an output folder apart from the input. Nothing was changed."
        )
    # Accepted edge: a mount this does not see (a bind mount) makes the rename at the swap fail, with nothing moved. Windows
    # does not rename a folder a process has as its current one; this process sees only its own, which is the shell's.
    if file_ops.is_mount(out) or (_IS_WINDOWS and _lies_in(Path.cwd(), out)):
        raise OutputRefused(  # PLACEHOLDER WORDING (#838): the final text is the owner's.
            f"{out} cannot be moved aside: it is a mount point, or (on Windows) the current folder lies in it. Choose "
            "another folder, or run the command from elsewhere. Nothing was changed."
        )
    # The probe that writes nothing. It reads a held lock with an unreadable process id as free; `install_over` takes the
    # lock itself before it moves anything, and refuses then (accepted: only the work is lost).
    if lock_holder(out) is not None:
        raise OutputRefused(_output_in_use(out))
    above = next(p for p in out.parents if file_ops.stat_path(p) is not None)
    if not (file_ops.is_writable(above) and file_ops.is_writable(out)):
        raise OutputRefused(  # PLACEHOLDER WORDING (#838): the final text is the owner's.
            f"No right to write {out} or the folder it is in. Nothing was changed."
        )
    ensure_clobber_safe(out, force)


def _remove_build(build: Path) -> None:
    """Delete a build folder, also one that holds a copy of a folder without write permission."""
    file_ops.make_writable_tree(build)
    file_ops.delete_tree(build)


def _name_left_backups(final_dir: Path) -> None:
    """With nothing at ``final_dir``, name the backups beside it: a run killed between the two renames of a swap leaves that."""
    if file_ops.stat_path(final_dir) is not None:
        return
    with suppress(OSError):  # a folder that cannot be listed: nothing to name, and the run goes on as it would
        for name in file_ops.list_dir(final_dir.parent):
            if name.startswith(f"{final_dir.name}.backup-"):
                print(  # PLACEHOLDER WORDING (#838): the final text is the owner's.
                    f"There is nothing at {final_dir}, and an earlier import left {final_dir.parent / name}: it holds what "
                    "was there before that import. Rename it back if you want it.",
                    file=sys.stderr,
                )


@contextmanager
def _dropped_if_stopped(build: Path) -> Iterator[None]:
    """Remove ``build`` when the block ends with an error: a stopped import leaves no half-built folder. A swap refused
    because the persona is in use keeps it: the build is finished (#754)."""
    try:
        yield
    except PersonaInUseError:
        raise
    except BaseException:
        # A build folder that cannot be removed stays behind and is named; the error that stopped the run is the one raised.
        try:
            _remove_build(build)
        except OSError as exc:  # PLACEHOLDER WORDING (#838): the final text is the owner's.
            print(f"{build} could not be removed ({exc}). Remove it by hand.", file=sys.stderr)
        raise


@contextmanager
def install_build(final_dir: Path) -> Iterator[Path]:
    """The `<name>.new` folder an install builds in: whatever was there is cleared, and it is removed if the import stops."""
    _name_left_backups(final_dir)
    build = final_dir.with_name(f"{final_dir.name}.new")
    try:
        _remove_build(build)
    except OSError as exc:
        raise OutputRefused(  # PLACEHOLDER WORDING (#838): the final text is the owner's.
            f"{build}, left by an earlier run, could not be removed ({exc}). Remove it by hand, then run again. "
            "Nothing was changed."
        ) from exc
    file_ops.make_new_dir(build)
    with _dropped_if_stopped(build):
        file_ops.copy_mode(final_dir, build)  # private while it is filled, when the kindled's folder is
        yield build


@contextmanager
def output_build(out: Path) -> Iterator[Path]:
    """A new, empty folder beside ``out`` to build an `--output` run in. When the block ends without an error it is put at
    ``out`` by `install_over`, which keeps what was there as `<name>.backup-<time>`; after any other end it is removed and
    ``out`` is as it was. The name is new at each run, so a folder that was there before is never cleared."""
    _name_left_backups(out)
    build = out.with_name(f"{out.name}.new-{uuid.uuid4().hex[:8]}")
    file_ops.make_new_dir(build)
    with _dropped_if_stopped(build):
        file_ops.copy_mode(out, build)  # private while it is filled, when `out` is
        yield build
        try:
            install_over(out, build)
        except PersonaInUseError as exc:  # a lock taken during the run; its own words speak of an installed persona
            with suppress(OSError):  # one that cannot be deleted is named by `_dropped_if_stopped`
                _remove_build(build)
            # PLACEHOLDER WORDING (#838): the final text is the owner's.
            gone = " What this run built was deleted." if file_ops.stat_path(build) is None else ""
            raise OutputRefused(_output_in_use(out) + gone) from exc


class PersonaInUseError(RuntimeError):
    """A start, rebuild or running bridge holds the persona's start lock, so the install was refused. With ``source`` the folder
    is the one being imported from, given by its path."""

    def __init__(self, final_dir: Path, os_error: OSError | None = None, *, source: bool = False) -> None:
        name = final_dir.name
        if source:
            super().__init__(  # wording: owner, end of build
                f"The folder to import from, {final_dir}, belongs to a kindled that is running or starting: another process "
                f"holds {final_dir / LOCKFILE}. Stop it first (quit the app that runs it), then run the migrate again. "
                "Nothing was copied."
            )
            return
        if os_error is None:
            why = f"Kindled `{name}` is running or starting: another process holds {final_dir / LOCKFILE}."
            fix = f"Stop it first (quit the app, or run `nell supervisor stop --persona {name}`)"
        else:
            # Windows refused to move the folder: a bridge that opened it, or Explorer, the search indexer or
            # antivirus holding a file in it.
            why = f"Kindled `{name}`'s folder {final_dir} could not be moved: it is running or starting, or a file in it is open ({os_error})."
            fix = f"Stop it (quit the app, or run `nell supervisor stop --persona {name}`) and close anything showing its folder"
        super().__init__(f"{why} {fix}, then run the migrate again. The installed persona was not changed.")


def refuse_if_in_use(final_dir: Path) -> None:
    """Raise `PersonaInUseError` when the persona's start lock is held. Takes the lock and lets it go at once.

    Nothing to check when the folder does not exist."""
    if not final_dir.is_dir():
        return
    fd = acquire_lock(final_dir)
    if fd is None:
        raise PersonaInUseError(final_dir)
    release_lock(final_dir, fd)


def refuse_install_over(final_dir: Path, force: bool) -> None:
    """An install's refusals before any work: a persona that is there without --force, or one that is in use."""
    if file_ops.stat_path(final_dir) is not None and not force:
        raise OutputRefused(  # PLACEHOLDER WORDING (#838): the final text is the owner's.
            f"A Kindled named `{final_dir.name}` already exists at {final_dir}. Re-run with --force to back up and overwrite."
        )
    refuse_if_in_use(final_dir)  # #754: install_over checks again at the swap


def _where_it_is(final_dir: Path, work_dir: Path, backup: Path) -> str:
    """What a swap that did not run to its end says about the folder that was at ``final_dir``."""
    # PLACEHOLDER WORDING (#838): the final text is the owner's.
    if file_ops.stat_path(work_dir) is None:  # the new folder was renamed
        kept = "" if file_ops.stat_path(backup) is None else f" What was there is kept at {backup}."
        return f"Stopped. The new folder is in place at {final_dir}.{kept}"
    if file_ops.stat_path(backup) is None:
        return f"Stopped. What was at {final_dir} is there as before."
    return f"Stopped. What was at {final_dir} is now at {backup}: rename it back."


def install_over(final_dir: Path, work_dir: Path) -> Path | None:
    """Move the live `final_dir` to `<name>.backup-<UTC time>` and rename `work_dir` into its place, under the start lock.
    An error or Ctrl+C between the two renames puts the old folder back, and where it is gets printed.

    Returns the backup folder, or None when there was no live folder or it held nothing (no backup is kept then). Raises
    `PersonaInUseError`, with nothing moved, while the lock is held. The lock is taken before the first rename and let go
    after the second, so no start, rebuild or bridge can run in between; the locked file moves with the old folder into the backup, and
    `release_lock` only closes the fd, so no second lock file is ever created at the path.
    """
    if not final_dir.exists():
        final_dir.parent.mkdir(parents=True, exist_ok=True)
        os.rename(work_dir, final_dir)  # atomic-write: ok -- installs a persona directory (a directory rename), not a file write
        return None
    # To the microsecond: a second swap of this folder within the same second must not meet the first one's backup.
    backup = final_dir.with_name(f"{final_dir.name}.backup-{datetime.now(UTC).strftime('%Y%m%dT%H%M%S%f')}")
    empty = _holds_nothing(final_dir)
    fd: int | None = acquire_lock(final_dir)
    if fd is None:
        raise PersonaInUseError(final_dir)
    if _IS_WINDOWS:
        # Windows won't rename a folder while a file inside it is open, our own lock handle included, so the lock is
        # let go first. A start that opens the folder in between holds a handle there, so the rename below fails.
        release_lock(final_dir, fd)
        fd = None
    try:
        try:
            os.rename(final_dir, backup)  # atomic-write: ok -- moves a persona directory aside to a backup (a directory rename), not a file write
        except PermissionError as exc:
            if not _IS_WINDOWS:
                raise
            raise PersonaInUseError(final_dir, exc) from exc
        os.rename(work_dir, final_dir)  # atomic-write: ok -- installs a persona directory (a directory rename), not a file write
        if empty:
            with suppress(OSError):  # an empty folder needs no backup beside it; one that cannot go is named below
                file_ops.delete_file(backup / LOCKFILE)
                file_ops.remove_empty_dir(backup)
                return None
        # PLACEHOLDER WORDING (#838): the final text is the owner's. On stderr, apart from a `--json` report.
        print(f"What was at {final_dir} is kept at {backup}.", file=sys.stderr)
    except BaseException:
        # A file held open in the build (antivirus on Windows) fails the second rename, and Ctrl+C can come between the
        # two: put the live folder back rather than leave its path empty. Still under the lock on POSIX. Accepted edge: a
        # second Ctrl+C, or a kill, can stop this too; the next import to that name then names the backup.
        if file_ops.stat_path(final_dir) is None:
            with suppress(OSError):
                os.rename(backup, final_dir)  # atomic-write: ok -- puts a persona directory back from its backup (a directory rename), not a file write
        print(_where_it_is(final_dir, work_dir, backup), file=sys.stderr)
        raise
    finally:
        if fd is not None:
            release_lock(backup, fd)
    return backup
