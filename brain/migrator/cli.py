"""`nell migrate` subcommand — safety checks + orchestration."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sqlite3
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from brain import dev_constants, process_identity
from brain.emotion import vocabulary as _vocabulary
from brain.emotion import vocabulary_file
from brain.health.json_io import write_json
from brain.memory.hebbian import HebbianMatrix
from brain.memory.store import MemoryStore
from brain.migrator.install_swap import PersonaInUseError, install_over, refuse_if_in_use
from brain.migrator.left_out import (
    ImportStopped,
    LeftOut,
    dropped_entries,
    left_out,
    stops_import,
)
from brain.migrator.og import FileManifest, OGReader
from brain.migrator.og_interests import extract_interests_from_og, extract_soul_names_best_effort
from brain.migrator.og_journal_dna import migrate_creative_dna, migrate_journal_memories
from brain.migrator.og_legacy import migrate_legacy_files
from brain.migrator.og_reflex import migrate_reflex_arcs
from brain.migrator.og_reflex_log import migrate_reflex_log
from brain.migrator.og_soul import extract_crystallizations_from_og
from brain.migrator.og_soul_candidates import migrate_soul_candidates
from brain.migrator.og_vocabulary import extract_persona_vocabulary
from brain.migrator.report import MigrationReport, format_report, write_source_manifest
from brain.migrator.transform import SkippedMemory, transform_memory
from brain.paths import get_persona_dir
from brain.utils.atomic_write import save_with_backup_text

_MIGRATOR_MARKER_FILES = frozenset({"migration-report.md", "source-manifest.json", "memories.db"})


def _migrate_lock_path(target: Path) -> Path:
    """Lockfile path for a migration target.

    Lives as a sibling of the target so rmtree of the target dir (the
    --install-as flow blows away <name>.new before re-creating it) doesn't
    take the lock with it.
    """
    return target.parent / f".{target.name}.migrate.lock"


def _acquire_migrate_lock(lock_path: Path) -> int:
    """Atomically acquire the migrate lock for a target. Returns open fd.

    Raises RuntimeError if another live process holds the lock. Stale locks
    (PID is dead, or contents are malformed) are taken over silently.

    Mirrors the brain.bridge.daemon.acquire_lock pattern: O_CREAT | O_EXCL,
    PID-liveness check on conflict.
    """
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        existing_pid: int | None = None
        existing_token: str | None = None
        try:
            lines = lock_path.read_text(encoding="utf-8").splitlines()
            existing_pid = int(lines[0].strip())
            existing_token = lines[2].strip() if len(lines) > 2 else None  # #472: holder identity (newer format)
        except (OSError, ValueError, IndexError):
            existing_pid = None
        if existing_pid is None or not process_identity.holder_alive(existing_pid, existing_token):
            # Stale or unreadable — take over.
            try:
                lock_path.unlink()
            except FileNotFoundError:
                pass
            return _acquire_migrate_lock(lock_path)
        raise RuntimeError(
            f"another migrate is in progress: pid={existing_pid} holds {lock_path}. "
            f"If you're sure no other migrate is running, remove the lockfile."
        ) from None
    # Line 1 stays the bare pid (older readers parse only it); line 3 is this process's identity token (#472).
    payload = f"{os.getpid()}\n{datetime.now(UTC).isoformat()}\n{process_identity.own_token() or ''}\n"
    os.write(fd, payload.encode("utf-8"))
    return fd


def _release_migrate_lock(lock_path: Path, fd: int) -> None:
    """Release a migrate lock acquired via _acquire_migrate_lock.

    Idempotent against double-release; tolerates the file having been removed
    out from under us.
    """
    try:
        os.close(fd)
    except OSError:
        pass
    try:
        lock_path.unlink()
    except FileNotFoundError:
        pass


@dataclass(frozen=True)
class MigrateArgs:
    """Validated argument bundle for run_migrate."""

    input_dir: Path
    output_dir: Path | None
    install_as: str | None
    force: bool
    force_preflight: bool = False

    def __post_init__(self) -> None:
        if (self.output_dir is None) == (self.install_as is None):
            raise ValueError("Exactly one of --output or --install-as must be provided.")


def run_migrate(args: MigrateArgs) -> MigrationReport:
    """Execute a full migration. Returns the MigrationReport."""
    reader = OGReader(args.input_dir)
    reader.check_preflight(force=args.force_preflight)

    # Determine the lock target. For --output the target is the output dir
    # itself; for --install-as it's the final persona dir (NOT the .new
    # working dir, since that gets rmtree'd inside the lock-held region).
    if args.output_dir is not None:
        lock_target = args.output_dir
    else:
        assert args.install_as is not None
        lock_target = get_persona_dir(args.install_as)
    lock_path = _migrate_lock_path(lock_target)
    lock_fd = _acquire_migrate_lock(lock_path)
    # The migrator is the vocabulary owner for its run (#801 section 9, SV8): no bridge serves the new work folder, so the store's
    # owner-side check (`MemoryStore.checked`) adds the migrated memories' names to that folder's file instead of asking a bridge.
    # The flag is put back to the value it had (False in the CLI process) on every way out, the error path included.
    was_owner = _vocabulary.is_bridge_owner()
    _vocabulary.set_bridge_owner(True)
    try:
        return _run_migrate_locked(args, reader)
    finally:
        _vocabulary.set_bridge_owner(was_owner)
        _release_migrate_lock(lock_path, lock_fd)


def _run_migrate_locked(args: MigrateArgs, reader: OGReader) -> MigrationReport:
    """Migration body — runs under the migrate lock."""
    # Determine the write directory.
    if args.output_dir is not None:
        work_dir = args.output_dir
        _ensure_clobber_safe(work_dir, args.force, kind="output directory")
        work_dir.mkdir(parents=True, exist_ok=True)
        finalise_target: Path | None = None
    else:
        assert args.install_as is not None
        final_dir = get_persona_dir(args.install_as)
        if final_dir.exists() and not args.force:
            raise FileExistsError(
                f"Persona directory already exists: {final_dir}. "
                "Pass --force to back up and overwrite."
            )
        refuse_if_in_use(final_dir)  # #754: before any work; install_over checks again at the swap
        # Write to <name>.new alongside the final dir for atomic rename.
        work_dir = final_dir.with_name(f"{args.install_as}.new")
        if work_dir.exists():
            shutil.rmtree(work_dir)
        work_dir.mkdir(parents=True)
        finalise_target = final_dir

    started = time.monotonic()
    not_read: list[LeftOut] = []

    memories_path = args.input_dir / "memories_v2.json"
    with stops_import(memories_path):
        og_memories = reader.read_memories()

    # ---- vocabulary (written BEFORE the memories) ----
    # One of the two noted exceptions to "only the bridge writes her vocabulary" (#801 section 9; the other is the rebuild step in
    # brain/cli.py). The migrator acts as the owner of this work folder: a fresh `<name>.new` (the install path refused a persona in
    # use before any work) or a cleared `--output` folder, which no bridge serves. It writes the new persona's first vocabulary file
    # through the shared function, so the memories created below are checked against that file and a new name is added, not
    # discarded. The folder is always empty here (`_ensure_clobber_safe` clears an `--output` folder under `--force`, and `<name>.new`
    # is removed and re-created), so the file never exists yet. `add` writes no file when no name is accepted (a source with only
    # core feelings), and refuses core feelings, which the framework holds.
    # `vocabulary_emotions_migrated` counts the entries written (0 when the file could not be written; the entries that were written
    # when only some names failed).
    # Accepted edge: when the file could not be written, the extracted descriptions, categories and half-lives are lost; the store's
    # owner-side check keeps each name tidied on its row and later reads add plain entries for them.
    vocab_target = vocabulary_file.vocabulary_path(work_dir)
    vocabulary_emotions_migrated = 0
    vocabulary_skipped_reason: str | None = None
    try:
        framework_baseline_names = {e.name for e in _vocabulary._BASELINE}
        vocab_entries = extract_persona_vocabulary(og_memories, framework_baseline_names=framework_baseline_names)
        results = vocabulary_file.add(
            vocab_target,
            [(entry["name"], {k: v for k, v in entry.items() if k != "name"}) for entry in vocab_entries],
            persona_dir=work_dir,
        )
        failed = [r.raw for r in results if r.outcome == "cannot_write"]
        if failed:
            vocabulary_skipped_reason = f"migrate_error: the vocabulary file could not be written ({len(failed)} names)"
        vocabulary_emotions_migrated = sum(1 for r in results if r.changed)  # what was written, whatever else failed
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        vocabulary_skipped_reason = f"migrate_error: {exc}"

    # ---- memories ----
    # try/finally around store.close() so a mid-loop exception on disk-backed
    # DBs doesn't leak a .db-wal file for the next run to recover from.
    store = MemoryStore(db_path=work_dir / "memories.db")
    migrated_count = 0
    skipped: list[SkippedMemory] = []
    seen_ids: set[str] = set()
    try:
        for og_mem in og_memories:
            # Checked here, once, by the store's owner-side check (this process is the owner for the run, `run_migrate`): the check runs
            # inside `transform_memory`, before the legacy importance is derived (from the kept feelings) and before the duplicate-id
            # skip below, which therefore still costs its one check.
            # A record that is not an object, or holds a value that cannot be converted, is not the store's fault.
            with stops_import(memories_path, (AttributeError, TypeError, ValueError, OverflowError)):
                mem, sk = transform_memory(og_mem, checked=store.checked)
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
            # The names were checked in `transform_memory` above (the importance is derived from what the check keeps), so the store
            # does not run the check a second time: one check per memory, on every path.
            with stops_import(memories_path, UnicodeError):  # a lone surrogate in the text cannot be stored
                store.create(mem, fold=False, check_names=False)
            migrated_count += 1
    finally:
        store.close()
    # A memory id that is there twice is left out on purpose.
    not_read += dropped_entries(memories_path, [s.reason for s in skipped if s.reason != "duplicate_id"])

    # ---- hebbian ----
    hebbian = HebbianMatrix(db_path=work_dir / "hebbian.db")
    edges_migrated = 0
    try:
        for a, b, w in reader.iter_nonzero_upper_edges():
            hebbian.strengthen(a, b, delta=float(w))
            edges_migrated += 1
    finally:
        hebbian.close()

    # ---- reflex arcs ----
    # --input points at OG's data/ dir, but reflex_engine.py sits one level
    # up at NellBrain root. Try both locations so the migrator works whether
    # the user points at NellBrain/ or NellBrain/data/.
    _candidate_reflex_paths = [
        args.input_dir / "reflex_engine.py",
        args.input_dir.parent / "reflex_engine.py",
    ]
    og_reflex_path = next((p for p in _candidate_reflex_paths if p.exists()), None)

    reflex_arcs_target = work_dir / "reflex_arcs.json"
    reflex_arcs_migrated = 0
    reflex_arcs_skipped_reason: str | None = None

    if og_reflex_path is not None:
        if reflex_arcs_target.exists() and not args.force:
            reflex_arcs_skipped_reason = "existing_file_not_overwritten"
        else:
            dropped: list[str] = []
            with stops_import(og_reflex_path):  # a file that does not parse (SyntaxError) stops the import (3.12)
                try:
                    og_arcs = migrate_reflex_arcs(
                        persona_dir=work_dir,
                        og_reflex_engine_path=og_reflex_path,
                        force=args.force,
                        dropped=dropped,
                    )
                    reflex_arcs_migrated = len(og_arcs)
                except (OSError, ValueError) as exc:
                    reflex_arcs_skipped_reason = f"extract_error: {exc}"
                    not_read.append(left_out(og_reflex_path, exc))
            not_read += dropped_entries(og_reflex_path, dropped)
    else:
        reflex_arcs_skipped_reason = "og_reflex_engine_py_not_found"

    # ---- interests ----
    _candidate_interests_paths = [
        args.input_dir / "nell_interests.json",
        args.input_dir / "data" / "nell_interests.json",
        args.input_dir.parent / "nell_interests.json",
    ]
    og_interests_path = next((p for p in _candidate_interests_paths if p.exists()), None)
    interests_target = work_dir / "interests.json"
    interests_migrated = 0
    interests_skipped_reason: str | None = None

    if og_interests_path is not None:
        if interests_target.exists() and not args.force:
            interests_skipped_reason = "existing_file_not_overwritten"
        else:
            dropped = []
            try:
                soul_names = extract_soul_names_best_effort(args.input_dir)
                og_interests = extract_interests_from_og(og_interests_path, soul_names=soul_names, dropped=dropped)
                # One chain per file: the interests file's other writers keep one (#838 spec 7.2).
                write_json(
                    interests_target,
                    {"version": 1, "interests": og_interests},
                    fsync=False,
                    backups=dev_constants.BACKUP_COPIES,
                    persona_dir=work_dir,
                )
                interests_migrated = len(og_interests)
            except Exception as exc:  # noqa: BLE001 — skipped and named, whatever the file holds (3.12)
                interests_skipped_reason = f"migrate_error: {exc}"
                not_read.append(left_out(og_interests_path, exc))
            not_read += dropped_entries(og_interests_path, dropped)
    else:
        interests_skipped_reason = "og_nell_interests_json_not_found"

    # ---- soul crystallizations ----
    # nell_soul.json lives in the OG data/ dir (same dir as memories_v2.json).
    # Unlike reflex/interests we don't need a parent-dir fallback — the OG
    # soul file has a single canonical location.
    from brain.soul.store import SoulStore

    soul_db_path = work_dir / "crystallizations.db"
    crystallizations_migrated = 0
    crystallizations_skipped_reason: str | None = None

    if soul_db_path.exists() and not args.force:
        crystallizations_skipped_reason = "existing_file_not_overwritten"
    else:
        soul_path = args.input_dir / "nell_soul.json"
        with stops_import(soul_path):
            soul_crystals, soul_skipped = extract_crystallizations_from_og(args.input_dir)
        # A revoked entry is left out on purpose.
        dropped = [s["reason"] for s in soul_skipped if s["reason"] != "revoked"]
        soul_store = SoulStore(db_path=soul_db_path)
        try:
            for crystal in soul_crystals:
                try:
                    with stops_import(soul_path, UnicodeError):  # a lone surrogate in the text cannot be stored
                        soul_store.create(crystal)
                except sqlite3.IntegrityError:
                    dropped.append("an id that is there twice")
                    continue
                crystallizations_migrated += 1
        finally:
            soul_store.close()
        not_read += dropped_entries(soul_path, dropped)

    # ---- creative_dna ----
    creative_dna_migrated = False
    creative_dna_skipped_reason: str | None = None
    creative_dna_path = args.input_dir.parent / "data" / "nell_creative_dna.json"
    dropped = []
    try:
        creative_dna_migrated = migrate_creative_dna(
            persona_dir=work_dir,
            og_root=args.input_dir.parent,
            dropped=dropped,
        )
        if not creative_dna_migrated:
            creative_dna_skipped_reason = "og file not present"
    except Exception as exc:  # noqa: BLE001 — skipped and named, whatever the file holds (3.12)
        creative_dna_skipped_reason = f"migrate_error: {exc}"
        not_read.append(left_out(creative_dna_path, exc))
    not_read += dropped_entries(creative_dna_path, dropped)

    # ---- journal memories (reflex_journal -> journal_entry retag) ----
    journal_memories_retagged = 0
    journal_memories_skipped_reason: str | None = None
    journal_store = MemoryStore(db_path=work_dir / "memories.db")
    try:
        journal_memories_retagged = migrate_journal_memories(
            persona_dir=work_dir,
            store=journal_store,
        )
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        journal_memories_skipped_reason = f"migrate_error: {exc}"
    finally:
        journal_store.close()

    # ---- legacy preservation ----
    legacy_files_preserved = 0
    legacy_files_missing = 0
    legacy_integrity_issues: list[str] = []
    legacy_skipped_reason: str | None = None
    try:
        preserved, missing, integrity_issues = migrate_legacy_files(
            og_data_dir=args.input_dir,
            persona_dir=work_dir,
            unread=not_read,
        )
        legacy_files_preserved = len(preserved)
        legacy_files_missing = len(missing)
        # Format integrity issues as report-ready strings. Non-fatal: the
        # legacy preserve-broken-bytes design intent stands; this is a
        # diagnostic surfacing the rare COPY-time truncation case.
        legacy_integrity_issues = [
            f"{i.name}: src {i.src_size}B sha256={i.src_sha256[:12]} != "
            f"dest {i.dest_size}B sha256={i.dest_sha256[:12]}"
            for i in integrity_issues
        ]
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        legacy_skipped_reason = f"copy_error: {exc}"
        not_read.append(left_out(args.input_dir, exc))

    # ---- soul_candidates schema migration ----
    soul_candidates_migrated = 0
    soul_candidates_skipped_missing_memory_id = 0
    soul_candidates_skipped_reason: str | None = None
    soul_candidates_path = args.input_dir / "soul_candidates.jsonl"
    dropped = []
    try:
        sc_migrated, sc_skipped = migrate_soul_candidates(
            og_data_dir=args.input_dir,
            persona_dir=work_dir,
            dropped=dropped,
        )
        soul_candidates_migrated = sc_migrated
        soul_candidates_skipped_missing_memory_id = sc_skipped
    except Exception as exc:  # noqa: BLE001 — skipped and named, whatever the file holds (3.12)
        soul_candidates_skipped_reason = f"migrate_error: {exc}"
        not_read.append(left_out(soul_candidates_path, exc))
    not_read += dropped_entries(soul_candidates_path, dropped)

    # ---- reflex_log schema migration ----
    reflex_log_fires_migrated = 0
    reflex_log_skipped_reason: str | None = None
    reflex_log_path = args.input_dir / "nell_reflex_log.json"
    dropped = []
    try:
        reflex_log_fires_migrated = migrate_reflex_log(
            og_data_dir=args.input_dir,
            persona_dir=work_dir,
            dropped=dropped,
        )
    except Exception as exc:  # noqa: BLE001 — skipped and named, whatever the file holds (3.12)
        reflex_log_skipped_reason = f"migrate_error: {exc}"
        not_read.append(left_out(reflex_log_path, exc))
    not_read += dropped_entries(reflex_log_path, dropped)

    elapsed = time.monotonic() - started

    # ---- post-run source re-stat (detect OG mutation during the run) ----
    manifest = reader.manifest()
    _verify_sources_unchanged(args.input_dir, manifest)

    # ---- report + manifest artefacts ----
    inspect_cmds = _inspect_cmds(work_dir) if args.output_dir is not None else []
    install_cmd = _install_cmd(args.input_dir) if args.output_dir is not None else ""
    report = MigrationReport(
        memories_migrated=migrated_count,
        memories_skipped=skipped,
        edges_migrated=edges_migrated,
        edges_skipped=0,
        elapsed_seconds=elapsed,
        source_manifest=manifest,
        next_steps_inspect_cmds=inspect_cmds,
        next_steps_install_cmd=install_cmd,
        reflex_arcs_migrated=reflex_arcs_migrated,
        reflex_arcs_skipped_reason=reflex_arcs_skipped_reason,
        interests_migrated=interests_migrated,
        interests_skipped_reason=interests_skipped_reason,
        vocabulary_emotions_migrated=vocabulary_emotions_migrated,
        vocabulary_skipped_reason=vocabulary_skipped_reason,
        crystallizations_migrated=crystallizations_migrated,
        crystallizations_skipped_reason=crystallizations_skipped_reason,
        creative_dna_migrated=creative_dna_migrated,
        creative_dna_skipped_reason=creative_dna_skipped_reason,
        journal_memories_retagged=journal_memories_retagged,
        journal_memories_skipped_reason=journal_memories_skipped_reason,
        legacy_files_preserved=legacy_files_preserved,
        legacy_files_missing=legacy_files_missing,
        legacy_skipped_reason=legacy_skipped_reason,
        legacy_integrity_issues=legacy_integrity_issues,
        soul_candidates_migrated=soul_candidates_migrated,
        soul_candidates_skipped_missing_memory_id=soul_candidates_skipped_missing_memory_id,
        soul_candidates_skipped_reason=soul_candidates_skipped_reason,
        reflex_log_fires_migrated=reflex_log_fires_migrated,
        reflex_log_skipped_reason=reflex_log_skipped_reason,
        bytes_copied=0,
        source_kind="nellbrain",
        left_out=not_read,
    )
    write_source_manifest(work_dir / "source-manifest.json", manifest, persona_dir=work_dir)
    report_text = format_report(report)
    # Atomic write: a SIGINT between print() and a torn write_text would leave
    # a half-written migration-report.md and the operator wouldn't know the
    # SQLite DBs already committed successfully.
    save_with_backup_text(work_dir / "migration-report.md", report_text, persona_dir=work_dir)

    # ---- finalise install-as: back up the live folder and rename the build in, under the start lock ----
    if finalise_target is not None:
        install_over(finalise_target, work_dir)  # #754: takes the start lock; raises PersonaInUseError while it is held

    print(report_text)  # after the swap: a refused install prints only its refusal (#754 review)
    return report


def _ensure_clobber_safe(path: Path, force: bool, kind: str) -> None:
    """Refuse to clobber a non-empty dir without --force, and even with --force
    refuse to clobber a directory that doesn't look like a prior migration
    target (no migration-report.md / source-manifest.json / memories.db).

    `kind` is a short noun phrase used in the error message (e.g.
    "output directory"). Lowercase by contract — the function uppercases
    the first character only, so mid-word capitalization is preserved.
    """
    label = kind[:1].upper() + kind[1:] if kind else kind
    if not path.exists():
        return
    if not any(path.iterdir()):
        return  # empty dir is safe to use
    if not force:
        raise FileExistsError(f"{label} is non-empty: {path}. Pass --force to overwrite.")
    # --force: only clobber if the directory looks like a prior migration target
    has_marker = any((path / m).exists() for m in _MIGRATOR_MARKER_FILES)
    if not has_marker:
        raise FileExistsError(
            f"{label} {path} is not empty and does not contain any of "
            f"{sorted(_MIGRATOR_MARKER_FILES)} — refusing to clobber an "
            f"unrelated directory even with --force. Choose a different "
            f"output path or remove the directory first."
        )
    # --force + has marker: safe to clobber
    for child in path.iterdir():
        if child.is_dir():
            shutil.rmtree(child)
        else:
            child.unlink()


def _verify_sources_unchanged(og_dir: Path, manifest: list[FileManifest]) -> None:
    """Re-stat + re-hash each source file; abort if size or SHA-256 differs.

    Size mismatch catches the obvious case (file truncated/grown). SHA-256
    catches the harder case where same-byte-length content was mutated
    during the migration window (e.g., a stale OG bridge writing fresh
    JSON of identical length). The hash was computed by OGReader during
    the initial manifest pass; we just compare it.
    """
    import hashlib

    for m in manifest:
        path = og_dir / m.relative_path
        st = path.stat()
        if st.st_size != m.size_bytes:
            raise RuntimeError(
                f"Source file {path} changed size during migration "
                f"(was {m.size_bytes}, now {st.st_size}). Aborting."
            )
        current_sha = hashlib.sha256(path.read_bytes()).hexdigest()
        if current_sha != m.sha256:
            raise RuntimeError(
                f"Source file {path} changed content during migration "
                f"(SHA-256 mismatch: was {m.sha256[:12]}..., now "
                f"{current_sha[:12]}...). Aborting."
            )


def _inspect_cmds(work_dir: Path) -> list[str]:
    p = work_dir
    return [
        f'sqlite3 "{p / "memories.db"}" "SELECT COUNT(*) FROM memories;"',
        f'sqlite3 "{p / "memories.db"}" "SELECT domain, COUNT(*) FROM memories GROUP BY domain;"',
        f'sqlite3 "{p / "hebbian.db"}" "SELECT COUNT(*) FROM hebbian_edges;"',
        f'cat "{p / "migration-report.md"}"',
    ]


def _install_cmd(input_dir: Path) -> str:
    return f"uv run nell migrate --input {input_dir} --install-as <persona-name>"


def build_parser(subparsers: argparse._SubParsersAction | None = None) -> argparse.ArgumentParser:
    """Build the `migrate` argparse subparser.

    If `subparsers` is provided, adds to it; otherwise builds a standalone parser.
    """
    if subparsers is not None:
        p = subparsers.add_parser(
            "migrate",
            help="Port an existing brain (NellBrain or emergence-kit) into a new persona.",
        )
    else:
        p = argparse.ArgumentParser(
            prog="nell migrate",
            description="Port an existing brain into a new persona.",
        )
    p.add_argument(
        "--source",
        choices=["nellbrain", "emergence-kit", "companion-emergence"],
        default="nellbrain",
        help=(
            "Source format. ``nellbrain`` (default) expects a full OG "
            "NellBrain data/ directory with memories_v2.json, "
            "connection_matrix.npy, nell_soul.json, etc. ``emergence-kit`` "
            "expects the lighter github.com/hanamorix/emergence-kit layout: "
            "memories_v2.json + soul_template.json (+ optional personality.json)."
        ),
    )
    p.add_argument(
        "--input",
        dest="input_dir",
        type=Path,
        required=True,
        help="Path to the source brain's data directory.",
    )
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument(
        "--output",
        dest="output_dir",
        type=Path,
        help="Write migrated artefacts to this directory for inspection.",
    )
    g.add_argument(
        "--install-as",
        dest="install_as",
        type=str,
        help="Install migrated data as this persona name.",
    )
    g.add_argument(
        "--preflight",
        action="store_true",
        default=False,
        help=(
            "Run preflight checks only — inspect source dir and emit JSON report; do NOT copy. "
            "Only valid for --source companion-emergence."
        ),
    )
    p.add_argument(
        "--force",
        action="store_true",
        help="Overwrite non-empty output dir / existing persona (with backup).",
    )
    p.add_argument(
        "--force-preflight",
        action="store_true",
        help=(
            "Skip the OG live-bridge live-lock detection. Use only when "
            "you're certain no OG bridge is running (lock file is from a "
            "prior crash, etc.)."
        ),
    )
    p.add_argument(
        "--json",
        action="store_true",
        help="Emit MigrationReport as JSON on stdout. Default when stdout is not a TTY.",
    )
    p.set_defaults(func=_dispatch)
    return p


def _dispatch(args: argparse.Namespace) -> int:
    """Argparse-compatible handler: convert Namespace → run the right
    migrator for the chosen ``--source`` (nellbrain or emergence-kit).

    A forced install over a persona in use (#754), and a source that stops the import (#838 3.12), end with their plain
    message and exit 1, not a traceback.
    """
    import sys as _sys

    try:
        return _dispatch_source(args)
    except (PersonaInUseError, ImportStopped) as exc:
        print(exc, file=_sys.stderr)
        return 1


def _dispatch_source(args: argparse.Namespace) -> int:
    """Run the migrator for ``args.source``; `_dispatch` turns a refused install or a stopped import into exit 1."""
    import sys as _sys

    emit_json = getattr(args, "json", False) or not _sys.stdout.isatty()

    source = getattr(args, "source", "nellbrain")
    if source == "companion-emergence":
        from brain.migrator.companion_emergence import (
            CompanionEmergenceMigrateArgs,
            migrate_companion_emergence,
            preflight_companion_emergence,
        )
        from brain.migrator.report import format_report as _format_report

        if getattr(args, "preflight", False):
            result = preflight_companion_emergence(args.input_dir)
            print(json.dumps(result, default=str))
            return 0
        if not args.install_as:
            import sys as _sys2
            _sys2.exit("--install-as is required for a non-preflight companion-emergence migrate")
        report = migrate_companion_emergence(CompanionEmergenceMigrateArgs(
            input_dir=args.input_dir,
            install_as=args.install_as,
            force=args.force,
        ))
        if emit_json:
            print(report.to_json())
        else:
            print(_format_report(report))
        return 0

    if source == "emergence-kit":
        from brain.migrator.emergence_kit import (
            EmergenceKitMigrateArgs,
            migrate_emergence_kit,
        )
        from brain.migrator.report import format_report

        kit_args = EmergenceKitMigrateArgs(
            input_dir=args.input_dir,
            output_dir=args.output_dir,
            install_as=args.install_as,
            force=args.force,
        )
        report = migrate_emergence_kit(kit_args)
        if emit_json:
            print(report.to_json())
        else:
            print(format_report(report))
        return 0

    migrate_args = MigrateArgs(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        install_as=args.install_as,
        force=args.force,
        force_preflight=args.force_preflight,
    )
    report = run_migrate(migrate_args)
    if emit_json:
        print(report.to_json())
    return 0
