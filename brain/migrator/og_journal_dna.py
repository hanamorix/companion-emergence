"""brain.migrator.og_journal_dna — migrate OG NellBrain three-stream data.

Per spec §6: two migrations.

  1. migrate_creative_dna — convert OG nell_creative_dna.json (two schema
     variants) to companion-emergence schema with biographical metadata.
  2. migrate_journal_memories — change memory_type='reflex_journal' →
     'journal_entry' on existing memories in the persona's MemoryStore.

Both idempotent: re-running on already-migrated data is a no-op.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from brain.creative.dna import check_tendency, check_text, save_creative_dna
from brain.health.json_io import JsonFileError, read_json_result
from brain.memory.store import MemoryStore

logger = logging.getLogger(__name__)


def migrate_creative_dna(*, persona_dir: Path, og_root: Path, dropped: list[str] | None = None) -> bool:
    """Convert OG nell_creative_dna.json to the new schema. Returns True if
    migration ran, False if the OG file was missing. An unreadable file raises.
    A part that cannot be used is left out, its reason added to ``dropped``.

    Handles both OG schema variants:
      - older: tendencies = list[str] (treated as active)
      - newer: tendencies = {active, emerging, fading}
    """
    dropped = [] if dropped is None else dropped
    og_path = og_root / "data" / "nell_creative_dna.json"
    if not og_path.exists():
        return False
    read = read_json_result(og_path, default=dict, expect=dict)  # a damaged source raises and is left as it is
    if read.kind == "io":
        raise JsonFileError(og_path, "io")
    og = read.data
    if not og:
        return False

    style = og.get("writing_style", {})
    file_mtime = datetime.fromtimestamp(og_path.stat().st_mtime, tz=UTC).strftime(
        "%Y-%m-%dT%H:%M:%S.%fZ"
    )
    reasoning = "imported from OG NellBrain on migration"

    def _texts(key: str) -> list[str]:
        return _usable(list(style.get(key, [])), check_text, dropped)

    core_voice = style.get("core_voice", "")
    if not isinstance(core_voice, str):
        dropped.append("core_voice is not a text")
        core_voice = ""
    tendencies = style.get("tendencies", [])
    if not isinstance(tendencies, (list, dict)):
        dropped.append("tendencies is neither a list nor an object")
    new = {
        "version": 1,
        "core_voice": core_voice,
        "strengths": _texts("strengths"),
        "tendencies": {
            bucket: _usable(items, check_tendency, dropped)
            for bucket, items in _migrate_tendencies(tendencies, file_mtime, reasoning).items()
        },
        "influences": _texts("influences"),
        "avoid": _texts("avoid"),
    }
    save_creative_dna(persona_dir, new)
    return True


def _usable(items: list, check: Callable[[Any], None], dropped: list[str]) -> list:
    """The items the file's own check takes: a refused one is left out with a warning, never written."""
    out = []
    for item in items:
        try:
            check(item)
        except (KeyError, ValueError) as exc:
            logger.warning("creative_dna migration: an item is not usable and is left out (%s)", exc)
            dropped.append(str(exc))
            continue
        out.append(item)
    return out


def _migrate_tendencies(og_tendencies: Any, mtime: str, reasoning: str) -> dict[str, list]:
    """Coerce both OG schema variants to {active, emerging, fading}.

    Defensive against malformed OG payloads: int / str / None / anything
    other than list-or-dict returns the empty shape rather than crashing
    the migration mid-run with AttributeError. The migrator's outer
    try/except (OSError, JSONDecodeError, ValueError) does NOT catch
    AttributeError, so a single corrupted file would have killed an
    otherwise-healthy migration.
    """
    if isinstance(og_tendencies, list):
        return {
            "active": [
                {
                    "name": name,
                    "added_at": mtime,
                    "reasoning": reasoning,
                    "evidence_memory_ids": [],
                }
                for name in og_tendencies
            ],
            "emerging": [],
            "fading": [],
        }
    if not isinstance(og_tendencies, dict):
        return {"active": [], "emerging": [], "fading": []}
    return {
        "active": [
            {
                "name": name,
                "added_at": mtime,
                "reasoning": reasoning,
                "evidence_memory_ids": [],
            }
            for name in og_tendencies.get("active", [])
        ],
        "emerging": [
            {
                "name": name,
                "added_at": mtime,
                "reasoning": reasoning,
                "evidence_memory_ids": [],
            }
            for name in og_tendencies.get("emerging", [])
        ],
        "fading": [
            {
                "name": name,
                "demoted_to_fading_at": mtime,
                "last_evidence_at": mtime,
                "reasoning": reasoning,
            }
            for name in og_tendencies.get("fading", [])
        ],
    }


def migrate_journal_memories(*, persona_dir: Path, store: MemoryStore) -> int:
    """Change memory_type='reflex_journal' to 'journal_entry' on existing
    memories. Set metadata.private=True, source='reflex_arc',
    auto_generated=True. Returns count of migrated memories.

    Idempotent: re-running finds nothing to migrate.
    """
    migrated = 0
    for memory in store.list_by_type("reflex_journal", active_only=True):
        new_metadata = dict(memory.metadata or {})
        new_metadata["private"] = True
        new_metadata["source"] = "reflex_arc"
        new_metadata["auto_generated"] = True
        # Preserve existing reflex_arc_name if present, else "unknown"
        if "reflex_arc_name" not in new_metadata:
            new_metadata["reflex_arc_name"] = "unknown"

        store.update(
            memory.id,
            memory_type="journal_entry",
            metadata=new_metadata,
        )
        migrated += 1
    return migrated
