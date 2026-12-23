"""companion-emergence → companion-emergence migrator.

For v0.0.12 → v0.0.18 upgrades, or migrating a persona between machines.
The format hasn't broken since v0.0.12 — this migrator is a validated
forward-copy, not a schema transformation. Memories.db, hebbian.db,
crystallizations.db, and persona_config.json all travel as-is.

What we do:
- Validate the source dir actually IS a companion-emergence persona
  (memories.db present, persona_config.json parses).
- Detect "user pointed at the /personas parent" and suggest subdirs.
- Copy the dir with --force-backup support.
- Write source-manifest.json (forensic record of what was copied).
- Write app_config.json if NellFace doesn't have a selection yet.
"""
from __future__ import annotations

import os
import shutil
import sqlite3
import time
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from brain import app_config, dev_constants
from brain.bridge.daemon import lock_holder
from brain.health.integrity_retry import DATABASE_FAULTS
from brain.health.json_io import JsonFileError, Recovery, read_json, write_json
from brain.migrator.install_swap import (
    PersonaInUseError,
    install_build,
    install_over,
    refuse_if_in_use,
    refuse_input_overlap,
)
from brain.migrator.left_out import ImportStopped, LeftOut, left_out, stops_import
from brain.migrator.report import MigrationReport
from brain.paths import get_persona_dir
from brain.utils import file_ops
from brain.utils.sqlite_open import DatabaseFile, database_file_state, untouched_uri_options


@dataclass(frozen=True)
class CompanionEmergenceMigrateArgs:
    input_dir: Path
    install_as: str
    force: bool


def _iter_persona_dirs(parent: Path) -> Iterator[Path]:
    if not parent.is_dir():
        return
    for child in sorted(parent.iterdir()):
        if child.is_dir() and (child / "memories.db").is_file():
            yield child


def _dir_size_bytes(p: Path) -> int:
    total = 0
    for root, _, files in os.walk(p):
        for f in files:
            try:
                total += os.path.getsize(os.path.join(root, f))
            except OSError:
                pass
    return total


def _count_rows(db: Path, table: str) -> int:
    """The rows of ``table``: 0 for a database that is new (empty or not there, with no copy); sqlite3.DatabaseError, or
    OSError when the look at the file fails, when they cannot be counted (also an empty or missing one that has a copy)."""
    # another persona's folder: an empty or missing database is not connected to, and nothing there is moved (#838 8.5)
    state = database_file_state(db)
    if state is DatabaseFile.EMPTIED:
        # PLACEHOLDER WORDING (#838): the final text is the owner's.
        raise sqlite3.DatabaseError("the database is empty or missing while a copy of it is there")
    if state is not DatabaseFile.PRESENT:
        return 0
    # This only reads: a mode=ro open, outside the shared open (#838 spec 8.5), that makes and changes no file in the source
    # folder (3.12). Accepted edge (A-21): beside a `-wal` with no `-shm`, SQLite makes the `-shm` even so.
    # memdb-single-writer reader exception: only a SELECT COUNT(*) of a SOURCE persona's
    # tables (memories.db among them) for the migrate preflight. It stays outside
    # MemoryStore for now (owner ruling); the scanner is tests/unit/test_memories_db_single_writer.py.
    conn = sqlite3.connect(f"{db.absolute().as_uri()}?mode=ro{untouched_uri_options(db)}", uri=True)
    try:
        return conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
    finally:
        conn.close()


def _read_source_lived_age(input_dir: Path) -> float:
    """Read lived_age_hours from the source's felt_time_state.json without
    mutating it. 0.0 if absent (fresh-brain default); a damaged or
    unreadable one, or a value that is no number, raises."""
    data = read_json(input_dir / "felt_time_state.json", default=dict, recover=Recovery.RAISE, expect=dict)  # json-io: ok -- 3.12 (migration source)
    return float(data.get("lived_age_hours", 0.0))


_COUNTED = (
    ("memory_count", "memories.db", "memories"),
    # Hebbian edges table is named `hebbian_edges` (brain/memory/hebbian.py)
    ("hebbian_edge_count", "hebbian.db", "hebbian_edges"),
    # Soul crystallizations table is named `crystallizations` (brain/soul/store.py)
    ("crystallization_count", "crystallizations.db", "crystallizations"),
)


def preflight_companion_emergence(input_dir: Path) -> dict[str, Any]:
    """Inspect input_dir. Pure read. Returns ExistingCePreflight-shaped dict."""
    result: dict[str, Any] = {
        "ok": False,
        "persona_name": None,
        "imported_user_name": None,
        "imported_voice_template": None,
        "memory_count": None,
        "crystallization_count": None,
        "hebbian_edge_count": None,
        "source_size_bytes": 0,
        "errors": [],
        "warnings": [],
    }

    if not input_dir.exists():
        result["errors"].append({"code": "input_missing", "message": f"No folder at {input_dir}."})
        return result
    if not input_dir.is_dir():
        result["errors"].append({"code": "input_not_dir", "message": f"{input_dir} exists but isn't a folder."})
        return result

    memories_db = input_dir / "memories.db"
    if not memories_db.is_file():
        subdirs = list(_iter_persona_dirs(input_dir))
        if subdirs:
            result["errors"].append({
                "code": "pointed_at_parent",
                "message": (
                    "That's the folder that contains your Kindled, not a single Kindled. "
                    "Pick the subfolder named after your companion."
                ),
                "detail": {"suggested_subdirs": [d.name for d in subdirs]},
            })
        else:
            result["errors"].append({
                "code": "no_memories_db",
                "message": "Doesn't look like a companion-emergence persona — there's no `memories.db` here.",
            })
        return result

    config_path = input_dir / "persona_config.json"
    if not config_path.is_file():
        result["errors"].append({
            "code": "no_persona_config",
            "message": "Persona folder missing `persona_config.json`. This usually means a copy was interrupted.",
        })
        return result

    try:
        config = read_json(config_path, recover=Recovery.RAISE, expect=dict)  # json-io: ok -- 3.12 (migration source)
    except JsonFileError as exc:
        result["errors"].append({
            "code": "bad_persona_config",
            "message": f"`persona_config.json` is not valid JSON: {exc}",
        })
        return result

    result["persona_name"] = input_dir.name
    result["imported_user_name"] = config.get("user_name")
    result["imported_voice_template"] = config.get("voice_template")
    for key, name, table in _COUNTED:
        try:
            result[key] = _count_rows(input_dir / name, table)
        except (*DATABASE_FAULTS, OSError) as exc:  # json-io: ok -- 3.12: the count stays None and the database is named
            result["warnings"].append(
                {"code": "uncounted_database", "message": f"{name}: {exc}", "detail": {"database": name}}
            )
    result["source_size_bytes"] = _dir_size_bytes(input_dir)
    result["ok"] = True
    return result


def migrate_companion_emergence(args: CompanionEmergenceMigrateArgs) -> MigrationReport:
    """Copy a companion-emergence persona in as `args.install_as`, under the migrate lock for that name.

    #754: the copy is built in `<name>.new`, so a second run for the same name would delete and refill the first
    run's build while the first swaps it in. The migrate lock (as `run_migrate` takes) keeps the runs apart.
    """
    from brain.migrator.cli import _acquire_migrate_lock, _migrate_lock_path, _release_migrate_lock

    target_dir = get_persona_dir(args.install_as)
    refuse_input_overlap(args.input_dir, target_dir)
    lock_path = _migrate_lock_path(target_dir)
    lock_fd = _acquire_migrate_lock(lock_path)
    try:
        return _migrate_companion_emergence_locked(args)
    finally:
        _release_migrate_lock(lock_path, lock_fd)


def _migrate_companion_emergence_locked(args: CompanionEmergenceMigrateArgs) -> MigrationReport:
    started = time.monotonic()

    preflight = preflight_companion_emergence(args.input_dir)
    if not preflight["ok"]:
        first = preflight["errors"][0]
        # PLACEHOLDER WORDING (#838): the final text is the owner's.
        raise ImportStopped(f"{args.input_dir}: {first['code']}: {first['message']} Nothing was installed.")

    target_dir = get_persona_dir(args.install_as)
    if target_dir.exists():
        if not args.force:
            raise FileExistsError(
                f"A Kindled named `{args.install_as}` already exists at {target_dir}. "
                "Re-run with --force to back up and overwrite."
            )
        refuse_if_in_use(target_dir)  # #754: before any work; install_over checks again at the swap

    # #838 3.12: a folder copied while its app runs can hold a change log ahead of the databases beside it. The probe writes
    # nothing in the source. Accepted edges (P4): a lock whose process id cannot be read, or that cannot be opened for writing,
    # reads as free; commands are not seen; nor is an app that starts while the copy runs.
    if lock_holder(args.input_dir) is not None:
        raise PersonaInUseError(args.input_dir, source=True)

    # #754: build the copy in <name>.new and swap it in under the start lock, so nothing starts in a half-copied folder.
    with install_build(target_dir) as work_dir:
        with stops_import(args.input_dir):  # a file that cannot be copied is named in the error
            shutil.copytree(args.input_dir, work_dir, dirs_exist_ok=True)  # `install_build` made it, empty
        file_ops.make_writable_tree(work_dir)  # the copy takes the source's modes (a disc, a read-only mount): not these
        file_ops.copy_mode(target_dir, work_dir)  # #838: the folder itself keeps the mode of the kindled it replaces

        not_read: list[LeftOut] = []
        try:
            lived_age = _read_source_lived_age(args.input_dir)
        except (OSError, TypeError, ValueError) as exc:  # read only for this record: left out and named (#838 3.12)
            lived_age = 0.0
            not_read.append(left_out(args.input_dir / "felt_time_state.json", exc))

        manifest = {
            "generated_at_utc": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
            "migrated_at_utc": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
            "source_kind": "companion-emergence",
            "source_input_dir": str(args.input_dir),
            "source_size_bytes": preflight["source_size_bytes"],
            "memory_count": preflight["memory_count"],
            "crystallization_count": preflight["crystallization_count"],
            "hebbian_edge_count": preflight["hebbian_edge_count"],
            "lived_age_hours_at_migration": lived_age,
        }
        # The import record keeps the chain its fourth writer (migrator/report.py) keeps (#838 spec 7.2); the folder was
        # copied from the input folder, so the chain is empty unless that folder already held a record. [#838 E3] The write
        # also leaves `source-manifest.json.heal.lock` in the folder, which travels into the installed persona.
        write_json(
            work_dir / "source-manifest.json",
            manifest,
            indent=2,
            fsync=False,
            backups=dev_constants.BACKUP_COPIES,
            persona_dir=work_dir,
        )
        install_over(target_dir, work_dir)  # raises PersonaInUseError while the start lock is held

    app_config.write_if_missing(args.install_as)

    elapsed = time.monotonic() - started
    return MigrationReport(
        memories_migrated=preflight["memory_count"],
        memories_skipped=[],
        edges_migrated=preflight["hebbian_edge_count"],
        edges_skipped=0,
        elapsed_seconds=elapsed,
        source_manifest=[],
        next_steps_inspect_cmds=[
            f"nell status --persona {args.install_as}",
            f"nell memory list --persona {args.install_as} --limit 10",
        ],
        next_steps_install_cmd="(none — copy complete; relaunch Companion Emergence)",
        crystallizations_migrated=preflight["crystallization_count"],
        crystallizations_skipped_reason=None,
        creative_dna_migrated=False,
        creative_dna_skipped_reason="forward-copy preserves whatever existed",
        legacy_files_preserved=0,
        legacy_files_missing=0,
        legacy_skipped_reason=None,
        bytes_copied=preflight["source_size_bytes"],
        source_kind="companion-emergence",
        left_out=not_read,
        uncounted=[
            LeftOut(w["detail"]["database"], w["message"].partition(": ")[2])
            for w in preflight["warnings"]
            if w["code"] == "uncounted_database"
        ],
    )
