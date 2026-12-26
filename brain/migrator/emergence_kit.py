"""emergence-kit → companion-emergence migrator.

Imports a brain authored with the lighter `emergence-kit
<https://github.com/hanamorix/emergence-kit>`_ kit (a Python
``my_brain.py`` + a handful of JSON files) into a fresh
companion-emergence persona.

The two formats overlap heavily — emergence-kit uses
``memories_v2.json`` (or the older ``memories.json``) with the same
per-memory dict shape OG NellBrain uses (id, content, memory_type,
domain, emotions, importance, tags, active, created_at, ...) — so
the existing :func:`brain.migrator.transform.transform_memory`
function does the heavy lifting.

What emergence-kit *doesn't* ship that the OG-NellBrain migrator
otherwise expects, all handled gracefully here:

* No ``connection_matrix.npy`` — no Hebbian edges. Hebbian builds
  back up over time as the brain runs; the missing matrix isn't a
  loss, just a fresh edges database.
* No ``creative_dna.json`` — emergence-kit doesn't track a writing
  voice fingerprint.
* No ``reflex_engine.py`` / ``reflex_log.json`` — emergence-kit
  doesn't have reflex arcs.
* No ``nell_interests.json`` — emergence-kit doesn't track a
  research-interest set.

What we do read:

* ``memories_v2.json`` (or fallback ``memories.json``) — the canonical
  memory list. Every dict goes through ``transform_memory``.
* ``soul_template.json`` — emergence-kit's soul file. Schema:
  ``{"crystallizations": [...], "soul_truth": str, "first_love": ...,
  "version": int}``. Each crystallization gets imported into the
  new persona's soul store.
* ``personality.json`` (if present) — copied verbatim into the
  persona dir as ``personality.json`` for future hooks; the brain
  doesn't currently consume it but preserving it keeps the carry-
  over honest.

The result is a persona dir with memories.db, hebbian.db (empty
but valid), crystallizations.db, and a copy of the personality
file. Same shape as a fresh OG-NellBrain migration produces; the
brain doesn't care which kit the data came from.
"""

from __future__ import annotations

import shutil
import time
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from brain import dev_constants
from brain.health.json_io import (
    JsonFileError,
    Recovery,
    read_json,
    write_json,
)
from brain.memory.hebbian import HebbianMatrix
from brain.memory.store import MemoryStore
from brain.migrator.install_swap import (
    install_build,
    install_over,
    output_build,
    refuse_input_overlap,
    refuse_install_over,
    refuse_output,
)
from brain.migrator.left_out import LeftOut, dropped_entries, left_out, stops_import
from brain.migrator.report import MigrationReport
from brain.migrator.transform import SkippedMemory, transform_memory
from brain.paths import get_persona_dir
from brain.soul.crystallization import Crystallization
from brain.soul.store import SoulStore
from brain.utils import file_ops


@dataclass(frozen=True)
class EmergenceKitMigrateArgs:
    """Validated argument bundle for ``migrate_emergence_kit``."""

    input_dir: Path
    output_dir: Path | None
    install_as: str | None
    force: bool

    def __post_init__(self) -> None:
        if (self.output_dir is None) == (self.install_as is None):
            raise ValueError("Exactly one of --output or --install-as must be provided.")


def _kit_memory_file(input_dir: Path) -> Path | None:
    """The memory file the kit dir is read from, None when it has neither."""
    paths = (input_dir / "memories_v2.json", input_dir / "memories.json")
    return next((p for p in paths if p.is_file()), None)


def _read_emergence_kit_memories(input_dir: Path) -> list[dict[str, Any]]:
    """Read memories from the kit dir.

    emergence-kit's ``my_brain.py`` writes ``memories_v2.json`` by
    default. The pre-v2 layout used ``memories.json``; try that as a
    fallback so older kit snapshots still import cleanly.
    """
    path = _kit_memory_file(input_dir)
    if path is not None:
        try:
            data = read_json(path, recover=Recovery.RAISE)  # json-io: ok -- 3.12 (migration source)
        except JsonFileError as exc:
            if exc.kind == "io":
                raise  # an unreadable file propagated before; it still does
            raise ValueError(
                f"emergence-kit memory file at {path} is not valid JSON: {exc}"
            ) from exc
        if not isinstance(data, list):
            raise ValueError(
                f"emergence-kit memory file at {path} is not a JSON list "
                f"(got {type(data).__name__})"
            )
        return data
    raise FileNotFoundError(
        f"No memories_v2.json or memories.json under {input_dir}. "
        "Point --input at the directory that contains the kit's brain JSON files."
    )


def _read_emergence_kit_soul(input_dir: Path) -> dict[str, Any] | None:
    """Read ``soul_template.json`` if present. None when it is not there; an unreadable or damaged source raises."""
    path = input_dir / "soul_template.json"
    return read_json(path, default=dict, recover=Recovery.RAISE, expect=dict) or None  # json-io: ok -- 3.12 (migration source)


def _import_kit_crystallizations(
    soul: dict[str, Any] | None,
    target_db: Path,
    dropped: list[str] | None = None,
) -> tuple[int, str | None]:
    """Convert emergence-kit crystallizations → SoulStore rows.

    emergence-kit's crystallization shape is best-effort. We import
    any entry with at least an ``id`` and ``moment``; other fields
    default sensibly so a sparse import still produces valid rows. Each entry left out adds its reason to ``dropped``.
    """
    skipped_reasons: list[str] = [] if dropped is None else dropped
    if soul is None:
        return 0, "no soul_template.json found"
    crystals = soul.get("crystallizations")
    if not isinstance(crystals, list) or not crystals:
        if crystals and not isinstance(crystals, list):
            skipped_reasons.append("the crystallizations are not a list")
        return 0, "no crystallizations to import"

    imported = 0
    soul_store = SoulStore(db_path=target_db)
    try:
        for raw in crystals:
            if not isinstance(raw, dict):
                skipped_reasons.append("a crystallization in the wrong form")
                continue
            crystal_id = raw.get("id") or raw.get("crystal_id")
            moment = raw.get("moment") or raw.get("text") or raw.get("content")
            if not crystal_id or not moment:
                skipped_reasons.append("a crystallization with a part missing")
                continue
            try:
                ts_raw = raw.get("crystallized_at") or raw.get("created_at")
                if isinstance(ts_raw, str):
                    if ts_raw.endswith("Z"):
                        ts_raw = ts_raw[:-1] + "+00:00"
                    crystallized_at = datetime.fromisoformat(ts_raw)
                else:
                    crystallized_at = datetime.now(UTC)
                if crystallized_at.tzinfo is None:
                    crystallized_at = crystallized_at.replace(tzinfo=UTC)
            except (TypeError, ValueError):
                crystallized_at = datetime.now(UTC)
            try:
                resonance_val = int(round(float(raw.get("resonance", 8))))
            except (TypeError, ValueError, OverflowError):
                resonance_val = 8
            crystal = Crystallization(
                id=str(crystal_id),
                moment=str(moment),
                love_type=str(raw.get("love_type") or "tender"),
                why_it_matters=str(raw.get("why_it_matters") or ""),
                crystallized_at=crystallized_at,
                who_or_what=str(raw.get("who_or_what") or ""),
                resonance=max(1, min(10, resonance_val)),
                permanent=bool(raw.get("permanent", True)),
            )
            try:
                soul_store.create(crystal)
                imported += 1
            except Exception as exc:  # noqa: BLE001
                skipped_reasons.append(f"a crystallization that could not be saved: {exc}")
    finally:
        soul_store.close()
    skipped_summary = (
        f"skipped {len(skipped_reasons)}: {skipped_reasons[:3]}" if skipped_reasons else None
    )
    return imported, skipped_summary


def _copy_personality_file(input_dir: Path, work_dir: Path) -> bool:
    """Copy ``personality.json`` verbatim into the new persona dir. False when it is not there; a failed copy raises."""
    src = input_dir / "personality.json"
    if not src.is_file():
        return False
    shutil.copy2(src, work_dir / "personality.json")
    file_ops.make_writable(work_dir / "personality.json")  # the copy takes the source's mode; a read-only source is common
    return True


def migrate_emergence_kit(args: EmergenceKitMigrateArgs) -> MigrationReport:
    """Orchestrate an emergence-kit → companion-emergence migration, under the migrate lock for its target.

    #754: an install builds in `<name>.new`, so a second run for the same name would delete and refill the first
    run's build while the first swaps it in. The lock target is chosen as `run_migrate` chooses it.
    """
    from brain.migrator.cli import _acquire_migrate_lock, _migrate_lock_path, _release_migrate_lock

    if args.output_dir is not None:
        args = replace(args, output_dir=args.output_dir.resolve())  # resolved once (`--output .` too)
        refuse_output(args.output_dir, args.input_dir, args.force)  # before the migrate lock, a file beside the folder
        lock_target = args.output_dir
    else:
        assert args.install_as is not None
        lock_target = get_persona_dir(args.install_as)
        refuse_input_overlap(args.input_dir, lock_target)
    lock_path = _migrate_lock_path(lock_target)
    lock_fd = _acquire_migrate_lock(lock_path)
    try:
        if args.output_dir is None:
            refuse_install_over(lock_target, args.force)  # before any work
        with output_build(args.output_dir) if args.output_dir is not None else install_build(lock_target) as build:
            return _migrate_emergence_kit_locked(args, build)
    finally:
        _release_migrate_lock(lock_path, lock_fd)


def _migrate_emergence_kit_locked(args: EmergenceKitMigrateArgs, work_dir: Path) -> MigrationReport:
    """Migration body, writing into ``work_dir``, a new, empty build folder."""
    started = time.monotonic()
    finalise_target = None if args.install_as is None else get_persona_dir(args.install_as)
    if args.install_as is not None:  # the persona is there after this run: what follows is starting it
        inspect_cmds = [f"nell status --persona {args.install_as}", f"nell memory list --persona {args.install_as} --limit 10"]
        next_cmd = f"uv run nell chat --persona {args.install_as}"
    else:  # the output folder is looked at, then imported (the old app's words; the kit writes no migration-report.md)
        from brain.migrator.cli import _inspect_cmds, _install_cmd

        inspect_cmds = [cmd for cmd in _inspect_cmds(args.output_dir) if "migration-report.md" not in cmd]
        next_cmd = _install_cmd(args.input_dir, source="emergence-kit")

    memories_path = _kit_memory_file(args.input_dir) or args.input_dir
    with stops_import(memories_path):
        kit_memories = _read_emergence_kit_memories(args.input_dir)
    not_read: list[LeftOut] = []
    store = MemoryStore(db_path=work_dir / "memories.db")
    migrated_count = 0
    skipped: list[SkippedMemory] = []
    seen_ids: set[str] = set()
    try:
        for raw in kit_memories:
            with stops_import(memories_path):
                mem, sk = transform_memory(raw)
            if sk is not None:
                skipped.append(sk)
                continue
            assert mem is not None
            if mem.id in seen_ids:
                skipped.append(
                    SkippedMemory(
                        id=mem.id,
                        reason="duplicate_id",
                        field="id",
                        raw_snippet=mem.content[:120],
                    )
                )
                continue
            seen_ids.add(mem.id)
            # an import keeps the names it brings: it must not lose a feeling
            with stops_import(memories_path, UnicodeError):  # a lone surrogate in the text cannot be stored
                store.create(mem, fold=False, check_names=False)
            migrated_count += 1
    finally:
        store.close()

    # Empty Hebbian DB so the schema is in place; matrix builds back
    # up as the brain runs.
    hebbian = HebbianMatrix(db_path=work_dir / "hebbian.db")
    hebbian.close()

    # A memory id that is there twice is left out on purpose.
    not_read += dropped_entries(memories_path, [s.reason for s in skipped if s.reason != "duplicate_id"])

    soul_path = args.input_dir / "soul_template.json"
    soul_error: str | None = None
    try:
        soul = _read_emergence_kit_soul(args.input_dir)
    except OSError as exc:  # JsonFileError: damaged or unreadable; left out and named (3.12)
        soul = None
        soul_error = f"could not be converted: {exc}"
        not_read.append(left_out(soul_path, exc))
    soul_dropped: list[str] = []
    crystals_imported, soul_skipped_reason = _import_kit_crystallizations(
        soul, work_dir / "crystallizations.db", soul_dropped
    )
    soul_skipped_reason = soul_error or soul_skipped_reason
    not_read += dropped_entries(soul_path, soul_dropped)

    personality_missing_reason = "personality.json not present in source"
    try:
        personality_copied = _copy_personality_file(args.input_dir, work_dir)
    except OSError as exc:
        personality_copied = False
        personality_missing_reason = f"could not be copied: {exc}"
        not_read.append(left_out(args.input_dir / "personality.json", exc))

    # Write a small source-manifest with which kit + input dir was
    # used. Different from the OG migrator's per-file SHA manifest;
    # emergence-kit only has ~3 files, recording them by name + size
    # is enough forensic detail. It goes into the build, before the swap
    # (#754: after it, the write would land by path outside the start lock).
    _write_kit_source_manifest(
        work_dir / "source-manifest.json",
        input_dir=args.input_dir,
        memories_imported=migrated_count,
        memories_skipped=len(skipped),
        crystallizations_imported=crystals_imported,
        personality_copied=personality_copied,
        persona_dir=work_dir,
    )

    if finalise_target is not None:
        install_over(finalise_target, work_dir)  # #754: takes the start lock; raises PersonaInUseError while it is held

    elapsed = time.monotonic() - started
    return MigrationReport(
        memories_migrated=migrated_count,
        memories_skipped=skipped,
        edges_migrated=0,
        edges_skipped=0,
        elapsed_seconds=elapsed,
        source_manifest=[],
        next_steps_inspect_cmds=inspect_cmds,
        next_steps_install_cmd=next_cmd,
        crystallizations_migrated=crystals_imported,
        crystallizations_skipped_reason=soul_skipped_reason,
        creative_dna_migrated=False,
        creative_dna_skipped_reason="emergence-kit doesn't ship creative_dna.json",
        legacy_files_preserved=1 if personality_copied else 0,
        legacy_files_missing=0 if personality_copied else 1,
        legacy_skipped_reason=None if personality_copied else personality_missing_reason,
        bytes_copied=0,
        source_kind="emergence-kit",
        left_out=not_read,
        output_run=args.output_dir is not None,
    )


def _write_kit_source_manifest(
    path: Path,
    *,
    input_dir: Path,
    memories_imported: int,
    memories_skipped: int,
    crystallizations_imported: int,
    personality_copied: bool,
    persona_dir: Path | None = None,
) -> None:
    """Forensic record of the import: which kit, which dir, what landed."""
    payload = {
        "generated_at_utc": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        "migrated_at_utc": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        "source_kit": "emergence-kit",
        "source_input_dir": str(input_dir),
        "lived_age_hours_at_migration": 0.0,
        "summary": {
            "memories_imported": memories_imported,
            "memories_skipped": memories_skipped,
            "crystallizations_imported": crystallizations_imported,
            "personality_copied": personality_copied,
        },
    }
    # The import record keeps the chain its fourth writer (migrator/report.py) keeps (#838 spec 7.2).
    write_json(
        path, payload, indent=2, fsync=False, on_error="log", backups=dev_constants.BACKUP_COPIES, persona_dir=persona_dir
    )
