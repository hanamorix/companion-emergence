"""Visible inner life feed — merges five source streams into a typed
journal-voice list for the FeedPanel frontend.

The feed is read-only against existing substrate: dream + research
content come from MemoryStore; soul crystallizations from
soul_audit.jsonl; delivered outreach + voice-edit proposals from
initiate_audit.jsonl. Each entry is wrapped with a type-specific
opener phrase ("I dreamed", "I've been researching", etc.) so the
frontend renders journal prose rather than categorized logs.

No new LLM calls. No new schema. The merge is fault-isolated per
source — any one source failing leaves the others usable.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from brain import prompt_strings
from brain.health.json_io import iter_jsonl, read_jsonl
from brain.health.log_rotation import archive_rows, year_archives
from brain.maker.privacy import is_auto_surfaceable
from brain.utils.llm_output import whole_text

logger = logging.getLogger(__name__)


FeedEntryType = Literal[
    "dream",
    "research",
    "soul",
    "outreach",
    "voice_edit",
    "monologue",
    "attunement_backfill",
    "attunement_crystal",
    "pronoun_nudge",
    "file_write",
    "maker",
    "note",
    "kindled_link",
]


# Text externalized to prompt_strings.toml [bridge.feed.type_opener] (issue #129 stage 2b).
TYPE_OPENER: dict[FeedEntryType, str] = {
    "dream": prompt_strings.register("bridge.feed.type_opener.dream"),
    "research": prompt_strings.register("bridge.feed.type_opener.research"),
    "soul": prompt_strings.register("bridge.feed.type_opener.soul"),
    "outreach": prompt_strings.register("bridge.feed.type_opener.outreach"),
    "voice_edit": prompt_strings.register("bridge.feed.type_opener.voice_edit"),
    "monologue": prompt_strings.register("bridge.feed.type_opener.monologue"),
    "attunement_backfill": prompt_strings.register("bridge.feed.type_opener.attunement_backfill"),
    "attunement_crystal": prompt_strings.register("bridge.feed.type_opener.attunement_crystal"),
    "pronoun_nudge": prompt_strings.register("bridge.feed.type_opener.pronoun_nudge"),
    "file_write": prompt_strings.register("bridge.feed.type_opener.file_write"),
    "maker": prompt_strings.register("bridge.feed.type_opener.maker"),
    "note": prompt_strings.register("bridge.feed.type_opener.note"),
    "kindled_link": prompt_strings.register("bridge.feed.type_opener.kindled_link"),
}

# A declined / abandoned / unverified write isn't "I wrote to a file —": the feed renders
# "<opener> <body>", and "I wrote to a file — ...it didn't land" contradicts itself (#345).
FILE_WRITE_UNWRITTEN_OPENER = prompt_strings.register(
    "bridge.feed.type_opener.file_write_unwritten"
)


@dataclass(frozen=True)
class FeedEntry:
    """One journal entry in the visible inner life feed."""

    type: FeedEntryType
    ts: str  # ISO8601 with timezone
    opener: str  # journal-voice phrase from TYPE_OPENER
    body: str  # existing summary content (Nell's voice)
    audit_id: str | None = None  # cross-reference (outreach + voice_edit only)

    def to_dict(self) -> dict:
        return {
            "type": self.type,
            "ts": self.ts,
            "opener": self.opener,
            "body": whole_text(str(self.body)),  # an entry logged before #1001 can hold half an emoji
            "audit_id": self.audit_id,
        }


def build_dream_entries(persona_dir: Path, *, limit: int) -> list[FeedEntry]:
    """Read up to `limit` dream memories from MemoryStore, newest first."""
    from brain.memory.store import MemoryStore

    db_path = persona_dir / "memories.db"
    if not db_path.exists():
        return []

    try:
        store = MemoryStore(db_path, integrity_check=False)
    except Exception:  # json-io: ok -- #838 6.4, the shared open reports a refusal
        logger.exception("feed: opening MemoryStore for dream source failed")
        return []

    try:
        try:
            mems = store.list_by_type("dream", active_only=True, limit=limit)
        except Exception:
            logger.exception("feed: MemoryStore.list_by_type('dream') failed")
            return []
    finally:
        store.close()

    return [
        FeedEntry(
            type="dream",
            ts=mem.created_at.isoformat(),
            opener=TYPE_OPENER["dream"],
            body=mem.content,
            audit_id=None,
        )
        for mem in mems
        if mem.content
    ]


def build_file_write_entries(persona_dir: Path, *, limit: int) -> list[FeedEntry]:
    """Read up to `limit` file_write memories from MemoryStore, newest first."""
    from brain.memory.store import MemoryStore

    db_path = persona_dir / "memories.db"
    if not db_path.exists():
        return []

    try:
        store = MemoryStore(db_path, integrity_check=False)
    except Exception:  # json-io: ok -- #838 6.4, the shared open reports a refusal
        logger.exception("feed: opening MemoryStore for file_write source failed")
        return []

    try:
        try:
            mems = store.list_by_type("file_write", active_only=True, limit=limit)
        except Exception:
            logger.exception("feed: MemoryStore.list_by_type('file_write') failed")
            return []
    finally:
        store.close()

    return [
        FeedEntry(
            type="file_write",
            ts=mem.created_at.isoformat(),
            opener=(
                TYPE_OPENER["file_write"]
                if "committed" in (mem.tags or [])
                else FILE_WRITE_UNWRITTEN_OPENER
            ),
            body=mem.content,
            audit_id=None,
        )
        for mem in mems
        if mem.content
    ]


def build_note_entries(persona_dir: Path, *, limit: int) -> list[FeedEntry]:
    """Read up to `limit` note-state initiate memories from MemoryStore, newest
    first. Notes are written by brain.notes.runner via write_initiate_memory with
    state='note' (memory_type='initiate_outbound', tagged 'note'). We scope to the
    note state so ordinary outreach memories never bleed into this source."""
    from brain.memory.store import MemoryStore

    db_path = persona_dir / "memories.db"
    if not db_path.exists():
        return []

    try:
        store = MemoryStore(db_path, integrity_check=False)
    except Exception:  # json-io: ok -- #838 6.4, the shared open reports a refusal
        logger.exception("feed: opening MemoryStore for note source failed")
        return []

    try:
        try:
            mems = store.list_by_type("initiate_outbound", active_only=True, limit=limit * 3)
        except Exception:
            logger.exception("feed: MemoryStore.list_by_type('initiate_outbound') failed")
            return []
    finally:
        store.close()

    out: list[FeedEntry] = []
    for mem in mems:
        if "note" not in (mem.tags or []):
            continue
        if not mem.content:
            continue
        out.append(
            FeedEntry(
                type="note",
                ts=mem.created_at.isoformat(),
                opener=TYPE_OPENER["note"],
                body=mem.content,
                audit_id=None,
            )
        )
        if len(out) >= limit:
            break
    return out


def build_maker_entries(persona_dir: Path, *, limit: int) -> list[FeedEntry]:
    """Shared makings only — disposition=eventual_share AND shared_at set.

    Defence-in-depth: full Work objects are reconstructed and filtered through
    is_auto_surfaceable() — the privacy gate, not the SQL WHERE, is what keeps
    private + discard makings out. Even if a future schema/query change returned
    private rows, the gate drops them (privacy invariant, gate-asserted)."""
    from brain.works.location import works_db_path
    from brain.works.store import WorksStore
    db = works_db_path(persona_dir)
    if not db.exists():
        return []
    store = WorksStore(db)
    try:
        works = store.list_recent(limit=limit * 3)
    except Exception:
        logger.exception("feed: maker source query failed")
        return []
    finally:
        store.close()
    out: list[FeedEntry] = []
    for w in works:
        if w is None or not is_auto_surfaceable(w):
            continue  # the gate — private/discard/unready never pass
        out.append(FeedEntry(type="maker", ts=w.shared_at, opener=TYPE_OPENER["maker"],
                             body=w.summary or "", audit_id=None))
        if len(out) >= limit:
            break
    return out


def build_research_entries(persona_dir: Path, *, limit: int) -> list[FeedEntry]:
    """Read up to `limit` research memories from MemoryStore, newest first."""
    from brain.memory.store import MemoryStore

    db_path = persona_dir / "memories.db"
    if not db_path.exists():
        return []

    try:
        store = MemoryStore(db_path, integrity_check=False)
    except Exception:  # json-io: ok -- #838 6.4, the shared open reports a refusal
        logger.exception("feed: opening MemoryStore for research source failed")
        return []

    try:
        try:
            mems = store.list_by_type("research", active_only=True, limit=limit)
        except Exception:
            logger.exception("feed: MemoryStore.list_by_type('research') failed")
            return []
    finally:
        store.close()

    return [
        FeedEntry(
            type="research",
            ts=mem.created_at.isoformat(),
            opener=TYPE_OPENER["research"],
            body=mem.content,
            audit_id=None,
        )
        for mem in mems
        if mem.content
    ]


def build_soul_entries(persona_dir: Path, *, limit: int) -> list[FeedEntry]:
    """Read soul crystallizations from soul_audit.jsonl, newest first.

    Filters to entries where `crystallization_id` is non-null — those
    are the marked moments where a candidate became permanent soul.
    Defer / reject / parse_error rows are operational noise.
    """
    path = persona_dir / "soul_audit.jsonl"
    crystallized: list[dict] = []
    # The live log, then the year archives, newest first, until there are enough (#975).
    for log in (path, *reversed(year_archives(persona_dir, "soul_audit"))):
        if len(crystallized) >= limit:
            break
        have = [r["crystallization_id"] for r in crystallized]  # both hold a row while a rotation is unfinished
        rows = read_jsonl(log, persona_dir=persona_dir) if log == path else archive_rows(log, persona_dir)
        crystallized += [r for r in rows if r.get("crystallization_id") and r["crystallization_id"] not in have]
    crystallized.sort(key=lambda r: r.get("ts") or "", reverse=True)
    crystallized = crystallized[:limit]

    out: list[FeedEntry] = []
    for r in crystallized:
        body = r.get("candidate_text") or r.get("why_it_matters")
        ts = r.get("ts")
        if body and ts:
            out.append(
                FeedEntry(
                    type="soul",
                    ts=ts,
                    opener=TYPE_OPENER["soul"],
                    body=body,
                    audit_id=None,
                )
            )
    return out


def _read_initiate_audit(persona_dir: Path) -> list[dict]:
    """Shared helper — load initiate_audit.jsonl, fault-isolated."""
    return read_jsonl(persona_dir / "initiate_audit.jsonl", persona_dir=persona_dir)


def _is_delivered(row: dict) -> bool:
    """A row counts as 'delivered' iff decision was send_* AND delivery says so."""
    if row.get("decision") not in ("send_notify", "send_quiet"):
        return False
    delivery = row.get("delivery") or {}
    return delivery.get("current_state") == "delivered"


def build_outreach_entries(persona_dir: Path, *, limit: int) -> list[FeedEntry]:
    """Delivered, message-kind outbound initiations from initiate_audit.jsonl."""
    rows = _read_initiate_audit(persona_dir)
    keep = [r for r in rows if r.get("kind") == "message" and _is_delivered(r)]
    keep.sort(key=lambda r: r.get("ts") or "", reverse=True)
    keep = keep[:limit]

    out: list[FeedEntry] = []
    for r in keep:
        body = r.get("tone_rendered")
        ts = r.get("ts")
        if body and ts:
            out.append(
                FeedEntry(
                    type="outreach",
                    ts=ts,
                    opener=TYPE_OPENER["outreach"],
                    body=body,
                    audit_id=r.get("audit_id"),
                )
            )
    return out


def build_voice_edit_entries(persona_dir: Path, *, limit: int) -> list[FeedEntry]:
    """Delivered voice-edit proposals from initiate_audit.jsonl."""
    rows = _read_initiate_audit(persona_dir)
    keep = [r for r in rows if r.get("kind") == "voice_edit_proposal" and _is_delivered(r)]
    keep.sort(key=lambda r: r.get("ts") or "", reverse=True)
    keep = keep[:limit]

    out: list[FeedEntry] = []
    for r in keep:
        body = r.get("tone_rendered")
        ts = r.get("ts")
        if body and ts:
            out.append(
                FeedEntry(
                    type="voice_edit",
                    ts=ts,
                    opener=TYPE_OPENER["voice_edit"],
                    body=body,
                    audit_id=r.get("audit_id"),
                )
            )
    return out


def build_monologue_entries(persona_dir: Path, *, limit: int) -> list[FeedEntry]:
    """Read up to `limit` monologue digests, newest first.

    Source: `<persona_dir>/monologue_digest.jsonl` written by the pass-2
    extractor. One JSON object per line: {"ts": ISO8601, "digest": str}.
    Malformed lines are skipped.
    """
    entries: list[FeedEntry] = []
    for obj in iter_jsonl(persona_dir / "monologue_digest.jsonl", persona_dir=persona_dir):
        try:
            digest = str(obj["digest"])
            ts = str(obj["ts"])
        except (KeyError, TypeError, ValueError):
            continue
        # Tier-3 gate: surfaced (default true for legacy lines) controls Feed
        # visibility. The dev-override env var reveals withheld digests.
        surfaced = obj.get("surfaced", True)
        if not surfaced and os.environ.get("KINDLED_REVEAL_WITHHELD_MONOLOGUE") != "1":
            continue
        entries.append(
            FeedEntry(
                type="monologue",
                ts=ts,
                opener=TYPE_OPENER["monologue"],
                body=digest,
                audit_id=None,
            )
        )

    entries.sort(key=lambda e: e.ts, reverse=True)
    return entries[:limit]


def build_attunement_entries_adapter(persona_dir: Path, *, limit: int) -> list[FeedEntry]:
    """Adapter shim: calls attunement feed_source and respects the limit arg."""
    from brain.attunement.feed_source import build_attunement_entries

    return build_attunement_entries(persona_dir)[:limit]


def build_pronoun_nudge_entries_adapter(persona_dir: Path, *, limit: int) -> list[FeedEntry]:
    """Adapter shim: calls pronoun nudge feed source and respects the limit arg."""
    from brain.bridge.pronoun_nudge import build_pronoun_nudge_entries

    return build_pronoun_nudge_entries(persona_dir)[:limit]


def build_kindled_link_entries(persona_dir: Path, *, limit: int) -> list[FeedEntry]:
    """Relationship stage-up milestones + peer-key-rotation events (§14 feeds-into
    'Feed'). Reads feed_source; fail-soft (no db / no log → [])."""
    from brain.kindled_link.feed_source import (
        peer_key_rotated_entries,
        relationship_milestone_entries,
    )
    from brain.kindled_link.store import KindledLinkStore, kindled_db_path
    db = kindled_db_path(persona_dir)
    out: list[FeedEntry] = []
    if db.exists():
        store = KindledLinkStore(db, integrity_check=False)
        try:
            rows = relationship_milestone_entries(store, limit=limit)
        finally:
            store.close()
        for r in rows:
            ts = r.get("ts")
            if not ts:
                continue
            out.append(FeedEntry(
                type="kindled_link", ts=ts, opener=TYPE_OPENER["kindled_link"],
                body=f"my bond with {r['peer_id']} grew to {r['stage']}."))
    for r in peer_key_rotated_entries(persona_dir, limit=limit):
        ts = r.get("ts")
        if not ts:
            continue
        peer_id = r.get("peer_id", "unknown")
        out.append(FeedEntry(
            type="kindled_link", ts=ts, opener=TYPE_OPENER["kindled_link"],
            body=f"{peer_id} updated their identity key."))
    return out


def build_feed(persona_dir: Path, *, limit: int = 50) -> list[FeedEntry]:
    """Merge all source streams into a single ts-desc feed, capped at limit.

    Fault isolation: each per-source builder is called inside its own
    try/except so a single source's failure logs an exception and returns
    an empty list for that stream, leaving the others usable. The
    feed always returns SOMETHING (possibly empty) — never raises.
    """
    builders = (
        build_dream_entries,
        build_file_write_entries,
        build_note_entries,
        build_maker_entries,
        build_research_entries,
        build_soul_entries,
        build_outreach_entries,
        build_voice_edit_entries,
        build_monologue_entries,
        build_attunement_entries_adapter,
        build_pronoun_nudge_entries_adapter,
        build_kindled_link_entries,
    )

    merged: list[FeedEntry] = []
    for builder in builders:
        try:
            merged.extend(builder(persona_dir, limit=limit))
        except Exception:
            logger.exception("feed: source builder %s failed", builder.__name__)

    merged.sort(key=lambda e: e.ts, reverse=True)
    return merged[:limit]
