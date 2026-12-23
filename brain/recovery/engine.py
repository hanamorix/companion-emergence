"""Recovery engine."""
from __future__ import annotations

import shutil
import sqlite3
import time
from contextlib import closing, nullcontext
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from brain import dev_constants
from brain.emotion.vocabulary import VOCABULARY_FILENAME
from brain.forgetting import graveyard
from brain.health import question_notice
from brain.health.json_io import DryRunReads, Recovery, read_json, write_json
from brain.memory.hebbian import HebbianMatrix
from brain.memory.store import Memory, MemoryStore
from brain.recovery.report import RecoveryReport
from brain.recovery.source_reader import read_source_edges, read_source_memories
from brain.utils.sqlite_open import (
    PAIR_DATABASES,
    copy_database,
    look_before_connect,
    open_copy_source,
    remove_database_files,
)


@dataclass
class RestorePlan:
    mode: str = "source"
    missing: dict[str, Memory] = field(default_factory=dict)
    unfade: dict[str, str] = field(default_factory=dict)
    missing_summaries: dict[str, Memory] = field(default_factory=dict)
    source_edges: list = field(default_factory=list)
    graveyard_neighbors: dict = field(default_factory=dict)
    skipped_no_timestamp: int = 0


def _build_restore_plan(
    persona_dir: Path, *, source_dir: Path | None, dry_reads: DryRunReads | None = None, read_only: bool = False
) -> RestorePlan:
    """``dry_reads`` is a dry run's collector; ``read_only`` (the wizard's preflight) writes no alarm-log row, as a dry run
    does not either."""
    read_only = read_only or dry_reads is not None
    store = MemoryStore(persona_dir / "memories.db", dry_reads=dry_reads)
    try:
        rows = store._conn.execute("SELECT id, state FROM memories").fetchall()
    finally:
        store.close()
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
    plan.source_edges = read_source_edges(source_dir)
    for mid, mem in read_source_memories(source_dir).items():
        if mid not in current_ids:
            plan.missing[mid] = mem
        elif mid in faded_ids:
            plan.unfade[mid] = mem.content
    return plan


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
            for a, b, w in plan.source_edges:
                if a in valid and b in valid and hebbian.ensure_edge(a, b, w):
                    repaired += 1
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


def _apply_memory_restores(persona_dir: Path, plan: RestorePlan) -> dict[str, int]:
    counts = {"restored_full": 0, "restored_summary": 0, "unfaded": 0}
    store = MemoryStore(persona_dir / "memories.db")
    try:
        now = datetime.now(UTC)
        for mem in plan.missing.values():
            mem.last_accessed_at = now
            # a restore keeps the names it had: it must not lose a feeling
            store.create(mem, fold=False, check_names=False)
            counts["restored_full"] += 1
        for mem in plan.missing_summaries.values():
            mem.last_accessed_at = now
            store.create(mem, fold=False, check_names=False)
            counts["restored_summary"] += 1
        for mid, original in plan.unfade.items():
            store.update(mid, content=original)
            store.set_active_clear_snapshot(mid)
            counts["unfaded"] += 1
    finally:
        store.close()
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
        except sqlite3.Error as exc:
            raise sqlite3.DatabaseError(f"{src_file} could not be copied, nothing was restored: {exc}") from exc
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
