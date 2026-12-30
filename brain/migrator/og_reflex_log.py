"""brain.migrator.og_reflex_log — schema migration for OG nell_reflex_log.json.

Reads og_data_dir/nell_reflex_log.json (no version wrapper, fires array
with extra OG-only fields), strips the OG-only fields (output_preview,
output_type, days_since_human, description), wraps with
{version: 1, fires: [...]} and writes to persona_dir/reflex_log.json.
Idempotent.

The new framework's reflex_log expects an output_memory_id reference per
fire; OG didn't have that concept (it had inline output_preview text).
Migrated fires get output_memory_id=None. The full OG fire detail is
preserved verbatim in legacy/nell_reflex_log.json by Layer 2A.

Fires with missing arc or fired_at are dropped (cannot meaningfully
migrate without those).

Its design (the 2026-05-05 migrator soul-candidates and reflex-log design) was never committed and is lost (#797).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from brain.engines.reflex import ArcFire
from brain.health.json_io import Recovery, read_json, write_json
from brain.utils.log_throttle import without_messages

logger = logging.getLogger(__name__)


def migrate_reflex_log(
    *,
    og_data_dir: Path,
    persona_dir: Path,
    dropped: list[str] | None = None,
) -> int:
    """Read og_data_dir/nell_reflex_log.json, transform, write to persona_dir/reflex_log.json. A fire that cannot be used is
    left out, its reason added to ``dropped``.

    Returns:
        migrated_fires — count of fires migrated.

    Returns 0 silently if the OG file is missing or has no fires.
    """
    dropped = [] if dropped is None else dropped
    src = og_data_dir / "nell_reflex_log.json"
    # RAISE: a missing source is 0 fires; a damaged or unreadable one raises and is left as it is.
    og = read_json(src, default=dict, recover=Recovery.RAISE, expect=dict)  # json-io: ok -- 3.12 (migration source)
    if not og:
        return 0

    og_fires = og.get("fires", [])
    if not isinstance(og_fires, list):
        logger.warning("nell_reflex_log.json 'fires' is not a list; skipping")
        dropped.append("the list of fires is not a list")
        return 0

    migrated_fires: list[dict[str, Any]] = []
    for og_fire in og_fires:
        if not isinstance(og_fire, dict):
            dropped.append("a fire in the wrong form")
            continue
        if "arc" not in og_fire or "fired_at" not in og_fire:
            dropped.append("a fire with no arc or no time")
            continue
        new_fire = {
            "arc": og_fire["arc"],
            "fired_at": og_fire["fired_at"],
            "trigger_state": og_fire.get("trigger_state", {}),
            "output_memory_id": None,
        }
        try:
            ArcFire.from_dict(new_fire)  # a fire the file's own check would refuse is not written
        except (KeyError, TypeError, ValueError, AttributeError) as exc:
            text = "nell_reflex_log.json: a fire of arc %r is not usable and is left out"
            logger.warning(text, new_fire["arc"], exc_info=without_messages())
            dropped.append(f"a fire of arc {new_fire['arc']}: {exc}")
            continue
        migrated_fires.append(new_fire)

    if migrated_fires:
        write_json(
            persona_dir / "reflex_log.json",
            {"version": 1, "fires": migrated_fires},
            backups=3,
            persona_dir=persona_dir,
        )

    return len(migrated_fires)
