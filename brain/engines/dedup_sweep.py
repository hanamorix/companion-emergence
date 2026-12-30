"""dedup_sweep.py — one-time retroactive duplicate cleanup (P3 retention
rework, Change 4).

Reuses the consolidation gate's exact-normalize equivalence class
(``_normalize``: whitespace-collapse + casefold) over the whole active
corpus, so an existing near-duplicate pair created before the gate existed
(or that slipped past it) gets merged in one pass. Loss-preserving: every
removed row's full pre-image is archived to the same
``consolidation_archive.jsonl`` the gate's merge path writes to (reason
``"dedup_sweep"``) BEFORE the row is removed. Idempotent: re-running finds
no exact-normalize group of one merge type (see below) with more than one
surviving member.

Rows merge only within one merge type, the gate's rule (#619:
``consolidation.merge_type``, ``consolidation.matchable_types``): the types of
``MONOLOGUE_MERGE_TYPES`` are one merge type, and an ``observation`` may merge into a
``fact`` but a ``fact`` never into an ``observation``. Rows of other
different types are never merged, even with identical text.

An optional near-dup layer accepts an injectable ``judge`` (same
duplicate/distinct classifier shape as the gate's Haiku classifier),
default OFF — the sweep is deterministic and fully testable without a
provider unless a judge is explicitly supplied.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from brain.engines.consolidation import _ARCHIVE_FILENAME, _normalize, matchable_types, merge_type
from brain.health.json_io import append_jsonl, iter_jsonl
from brain.memory.pending import PendingQueue
from brain.memory.store import Memory, MemoryStore

logger = logging.getLogger(__name__)

_REPORT_FILENAME = "dedup_sweep_report.jsonl"

# (candidate, canonical) -> "duplicate" | "distinct". Same shape as the
# consolidation gate's Pass-2 classifier judgement, scoped to a binary call.
Judge = Callable[[Memory, Memory], str]


@dataclass
class MergeRecord:
    canonical_id: str
    removed_id: str
    content_preview: str


@dataclass
class Report:
    groups_merged: int = 0
    rows_removed: int = 0
    archive_path: str = ""
    merges: list[MergeRecord] = field(default_factory=list)

    def as_log(self) -> dict:
        return {
            "groups_merged": self.groups_merged,
            "rows_removed": self.rows_removed,
            "archive_path": self.archive_path,
            "merges": [
                {
                    "canonical_id": m.canonical_id,
                    "removed_id": m.removed_id,
                    "content_preview": m.content_preview,
                }
                for m in self.merges
            ],
        }


def _archive_preimage(persona_dir: Path, target: Memory) -> None:
    """Append the pre-removal memory to the plain consolidation archive
    (reason "dedup_sweep") BEFORE it is removed — loss-preserving (C4.1).
    Same archive file + shape as the gate's ``_archive_preimage``, a
    distinct reason so the two sources are distinguishable on read."""
    rec = {
        "archived_at": datetime.now(UTC).isoformat(),
        "reason": "dedup_sweep",
        "target": target.to_dict(),
    }
    path = persona_dir / _ARCHIVE_FILENAME
    append_jsonl(path, rec, nonfinite="null")


def removed_lines(persona_dir: Path) -> Iterator[tuple[object, object]]:
    """(memory id, when) for each memory the sweep archived before removing it. The gate's merge lines in the same file are not
    given: their target lives on. The file is never rotated, so it is streamed."""
    for record in iter_jsonl(persona_dir / _ARCHIVE_FILENAME, persona_dir=persona_dir):
        target = record.get("target")
        if record.get("reason") == "dedup_sweep" and isinstance(target, dict):
            yield target.get("id"), record.get("archived_at")


def _write_report(persona_dir: Path, report: Report) -> None:
    path = persona_dir / _REPORT_FILENAME
    rec = {"run_at": datetime.now(UTC).isoformat(), **report.as_log()}
    append_jsonl(path, rec)


def _pick_canonical(members: list[Memory], exempt: set[str]) -> Memory:
    """Keep an exempt member (soul-linked or waiting showing) if there is one (#431, #1065), then the highest
    importance; ties broken by oldest created_at (the longest-standing record
    wins a tie)."""
    ordered = sorted(
        members, key=lambda m: (m.id not in exempt, -float(m.importance), m.created_at)
    )
    return ordered[0]


def _may_merge(keep: Memory, drop: Memory) -> bool:
    """True when ``drop`` may be merged into ``keep`` by type (#619): ``keep``'s type is one ``drop`` may match
    (its own merge type, or ``fact`` for an ``observation``). Directed: a ``fact`` is never merged into an ``observation``."""
    return keep.memory_type in matchable_types(drop.memory_type)


def _live_row(store: MemoryStore, memory_id: str) -> Memory | None:
    """The row as stored now, or None if it was deleted or deactivated (#505). Never a recall."""
    row = store.get(memory_id, bump=False)
    return row if row is not None and row.active else None


def _load_exempt_ids(persona_dir: Path) -> set[str]:
    """The ids forgetting exempts, which the sweep never deletes (#431): those the soul depends on
    (crystallised, under review, and their merge targets) and waiting showings (#1065).
    Raises ``SoulExemptionsUnavailableError`` when they cannot be read, before any
    row is touched: a failed read is not "nothing is exempt"."""
    # lazy: forgetting is heavier
    from brain.forgetting import SoulExemptionsUnavailableError, _load_soul_linked_ids

    # Fails closed (#431): an unreadable exemption set raises here, so nothing is deleted; the CLI
    # reports it as "dedup-sweep stopped, nothing was deleted" and exits 1 (#502). The set is a snapshot taken once: a row crystallised
    # mid-pass is not exempt until the next run, and a showing queued mid-pass is not seen either.
    # Forgetting loads its exemptions once per pass the same way. The sweep is a one-shot CLI run,
    # and re-reading per row would cost a soul-file read each time.
    crystallised, under_review = _load_soul_linked_ids(persona_dir, caller="dedup_sweep")
    try:
        waiting = PendingQueue(persona_dir).waiting_showings()
    except OSError as exc:
        raise SoulExemptionsUnavailableError(f"could not read the pending queue: {exc}") from exc
    return crystallised | under_review | waiting


def run_dedup_sweep(
    store: MemoryStore,
    persona_dir: str | Path,
    *,
    judge: Judge | None = None,
) -> Report:
    """One-time sweep merging existing near-duplicates. Run once over a
    persona's corpus (e.g. via the CLI entry).

    Exemptions (#431, #1065): before any row is touched, the sweep loads the exempt ids
    (``_load_exempt_ids``: soul-linked and waiting showings). An exempt row is never
    archived or deleted. If those sets cannot be read, ``SoulExemptionsUnavailableError`` propagates and
    nothing is archived, deleted or reported (#392: a failed read is not
    "nothing is exempt").

    Primary layer (always on): exact-normalize grouping over ``store.list_active()``
    rows, keyed by text and merge type — zero false-merge risk, deterministic. One
    text held by ``fact`` and ``observation`` rows is a single group, and its
    canonical is chosen among the ``fact`` rows only (an exempt ``observation``
    stays beside it). For each group of size > 1 the
    canonical is an exempt member if there is one, else the
    highest-importance member (ties: oldest). Every other member that is not
    exempt is archived (full pre-image, reason "dedup_sweep") then
    hard-deleted, and the canonical's importance is raised to the max of itself
    and the rows actually merged into it. Each row is re-read first: one that
    vanished, was deactivated, no longer normalises to the canonical, or was
    retyped so that it may no longer merge into the canonical (#619) is
    skipped, and a canonical that vanished ends its group (#505). A group that
    removed nothing is not counted as merged.

    Optional near-dup layer: when ``judge`` is supplied, canonical survivors
    left after the exact-normalize pass are compared pairwise, only pairs of one
    merge type or of one ``fact`` and one ``observation`` (#619); a "duplicate"
    verdict merges the later-created of the pair into the earlier the same
    way (archive-then-delete, carry max importance). If the later one is
    exempt, the earlier one is removed instead; a pair of exempt
    rows is left alone. In a ``fact`` and ``observation`` pair the ``observation``
    is the row removed whichever is later, and an exempt ``observation``
    leaves the pair alone. Off by default so the sweep needs no provider to be
    fully deterministic and testable.

    Returns a Report (groups merged, rows removed, archive path, per-merge
    canonical/removed ids) and appends it to ``dedup_sweep_report.jsonl``.
    """
    persona_dir = Path(persona_dir)
    exempt = _load_exempt_ids(persona_dir)
    memories = store.list_active()

    groups: dict[tuple[str, str], list[Memory]] = {}
    for mem in memories:
        norm = _normalize(mem.content)
        if not norm:
            continue
        groups.setdefault((norm, merge_type(mem.memory_type)), []).append(mem)
    # One text held by fact and observation rows is one group: an observation may merge into a fact (#619).
    for norm, mtype in list(groups):
        if mtype == "observation" and (norm, "fact") in groups:
            groups[(norm, "fact")].extend(groups.pop((norm, mtype)))

    report = Report(archive_path=str(persona_dir / _ARCHIVE_FILENAME))
    canonicals: list[Memory] = []

    for members in groups.values():
        if len(members) < 2:
            canonicals.append(members[0])
            continue
        # The kept row is never an observation while a fact of the group exists (#619); only a fact group holds both.
        keepable = [m for m in members if m.memory_type != "observation"] or members
        canonical = _pick_canonical(keepable, exempt)
        # An exempt row always stays (#431); if every other member is one, nothing merges.
        removable = [m for m in members if m.id != canonical.id and m.id not in exempt]
        removed: list[Memory] = []
        for dup in removable:
            # Re-read the canonical and this row just before removing it (#505): the group comes from
            # the opening ``list_active`` snapshot, and another writer may have deleted or deactivated
            # either since. A gone canonical ends the group (nothing may be merged into it); a gone
            # duplicate is skipped, never archived from the stale copy or deleted. So is one rewritten
            # since so that it no longer normalises to the canonical: it is not a duplicate any more. And one
            # retyped since so that it may no longer merge into the canonical (#619): a type rule, not a text one.
            canonical_live = _live_row(store, canonical.id)
            if canonical_live is None:
                break
            dup_now = _live_row(store, dup.id)
            if dup_now is None:
                logger.warning(
                    "dedup_sweep: skipping %s (duplicate of %s): it vanished or was deactivated mid-pass",
                    dup.id,
                    canonical.id,
                )
                continue
            if _normalize(dup_now.content) != _normalize(canonical_live.content):
                logger.warning(
                    "dedup_sweep: skipping %s: its content changed mid-pass, no longer a duplicate of %s",
                    dup.id,
                    canonical.id,
                )
                continue
            if not _may_merge(canonical_live, dup_now):
                logger.warning(
                    "dedup_sweep: skipping %s: its type changed mid-pass, it may no longer merge into %s",
                    dup.id,
                    canonical.id,
                )
                continue
            _archive_preimage(persona_dir, dup_now)
            store.hard_delete(dup_now.id)
            report.merges.append(
                MergeRecord(
                    canonical_id=canonical.id,
                    removed_id=dup_now.id,
                    content_preview=dup_now.content[:120],
                )
            )
            report.rows_removed += 1
            removed.append(dup_now)
        # Count only a group that removed a row (#431, #505): a group of exempt rows, or one whose
        # duplicates all vanished, would otherwise read as "merged" on every re-run.
        if removed:
            report.groups_merged += 1
        canonical_now = _live_row(store, canonical.id)
        if canonical_now is None:
            logger.warning(
                "dedup_sweep: skipping the rest of the group of %s: it vanished or was deactivated mid-pass",
                canonical.id,
            )
            continue
        # Carry the max of the rows actually merged into it (#505: not of rows skipped as gone, nor of
        # exempt rows that stay and keep their own importance).
        max_importance = max(float(m.importance) for m in [canonical_now, *removed])
        if max_importance > canonical_now.importance:
            store.update(canonical_now.id, importance=max_importance)
            canonical_now = store.get(canonical_now.id, bump=False) or canonical_now
        canonicals.append(canonical_now)

    if judge is not None:
        _near_dup_pass(store, persona_dir, canonicals, judge, report, exempt)

    _write_report(persona_dir, report)
    return report


def _near_dup_pass(
    store: MemoryStore,
    persona_dir: Path,
    canonicals: list[Memory],
    judge: Judge,
    report: Report,
    exempt: set[str],
) -> None:
    """Optional near-dup layer (off by default): pairwise-judge the exact-dedup
    survivors and merge any pair the judge calls "duplicate". Fail-open per
    pair (a judge fault skips that pair, never loses a row). The later of a
    pair is removed, unless it is exempt (soul-linked or waiting showing): then the earlier goes instead,
    and a pair of two exempt rows is left alone (#431). Only pairs of one merge type, or of one fact and
    one observation, are judged; of a fact and an observation the observation is the one removed (#619)."""
    # Rows this pass deleted, or found deleted (#431) or deactivated (#505) under it by another writer.
    # Never judged again: a gone ``other`` would cost every later ``cand`` a judge call, and a gone
    # ``cand`` can never merge.
    gone: set[str] = set()
    ordered = sorted(canonicals, key=lambda m: m.created_at)
    for i, cand in enumerate(ordered):
        if cand.id in gone:
            continue
        for other in ordered[i + 1 :]:
            if other.id in gone:
                continue
            if not (_may_merge(cand, other) or _may_merge(other, cand)):
                continue  # not one merge type, nor a fact with an observation (#619): never judged
            try:
                verdict = judge(other, cand)
            except Exception:  # noqa: BLE001 — a judge fault must not lose a row
                logger.exception("dedup_sweep: near-dup judge raised; skipping pair")
                continue
            if verdict != "duplicate" or (other.id in exempt and cand.id in exempt):
                continue
            if {cand.memory_type, other.memory_type} == {"fact", "observation"}:
                # The observation is the row removed, never the fact; an exempt observation stays (#619, #431).
                keep, drop = (cand, other) if cand.memory_type == "fact" else (other, cand)
                if drop.id in exempt:
                    continue
            else:
                keep, drop = (other, cand) if other.id in exempt else (cand, other)
            # Re-read both (#431): an earlier merge in this pass may have raised either one's
            # importance and the in-memory objects never see it. Stale, the carry-over below lowers
            # a raised canonical again, or drops its max with it, and the archive gets a stale pre-image.
            # A row gone since the pass listed it (a concurrent writer) is never archived from the
            # stale copy, deleted or updated: the pair is skipped and logged (#431).
            # ``_live_row`` treats a row deactivated mid-pass exactly like a deleted one (#505).
            keep_now = _live_row(store, keep.id)
            drop_now = _live_row(store, drop.id)
            vanished = {m.id for m, now in ((keep, keep_now), (drop, drop_now)) if now is None}
            if vanished:
                gone |= vanished
                logger.warning(
                    "dedup_sweep: skipping pair %s / %s: a row vanished or was deactivated mid-pass",
                    keep.id,
                    drop.id,
                )
            elif not _may_merge(keep_now, drop_now):
                # A type changed since the pass listed the rows (#619): the pair may no longer merge.
                logger.warning(
                    "dedup_sweep: skipping pair %s / %s: a type changed mid-pass, the pair may no longer merge",
                    keep.id,
                    drop.id,
                )
            else:
                _merge_pair(store, persona_dir, report, keep=keep_now, drop=drop_now)
                gone.add(drop.id)
            if cand.id in gone:
                # ``cand`` is gone (#431): comparing it further would merge later rows into a deleted
                # row and lose them, or judge a row that can never merge.
                break


def _merge_pair(
    store: MemoryStore, persona_dir: Path, report: Report, *, keep: Memory, drop: Memory
) -> None:
    """Archive then delete ``drop`` into ``keep``, carrying the max importance."""
    _archive_preimage(persona_dir, drop)
    store.hard_delete(drop.id)
    # Rows merged into ``drop`` earlier now live on in ``keep``; otherwise their records name a
    # deleted row (#431).
    for earlier in report.merges:
        if earlier.canonical_id == drop.id:
            earlier.canonical_id = keep.id
    report.merges.append(
        MergeRecord(canonical_id=keep.id, removed_id=drop.id, content_preview=drop.content[:120])
    )
    report.rows_removed += 1
    if float(drop.importance) > float(keep.importance):
        store.update(keep.id, importance=float(drop.importance))
