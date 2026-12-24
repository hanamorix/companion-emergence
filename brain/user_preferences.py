"""Per-persona user preferences — the GUI-surfaceable cadence knobs.

Lives at `{persona_dir}/user_preferences.json`. This is the *only* file the
end-user GUI reads or writes. Everything else (heartbeat_config.json,
persona_config.json, the SQLite stores) is brain-internal.

Per principle audit 2026-04-25 (PR-C): the user surfaces are name, cadence
(this file), face/body, and reading generated documents. heartbeat_config.json
holds developer-only internal calibration (decay rates, GC thresholds, gating
thresholds) that the GUI must never expose.

Currently ships only `dream_every_hours`. Future GUI cadence knobs land here
(e.g., the Phase 2a `growth_every_hours` once that lands).

When both heartbeat_config.json and user_preferences.json define the same
cadence field, user_preferences.json wins — the GUI is authoritative.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from brain.health.json_io import Recovery, read_json, read_json_result, write_json

if TYPE_CHECKING:
    from brain.health.anomaly import BrainAnomaly
    from brain.health.json_io import DryRunReads

DEFAULT_DREAM_EVERY_HOURS = 24.0

logger = logging.getLogger(__name__)


def _default_user_preferences_dict() -> dict:
    return {"dream_every_hours": DEFAULT_DREAM_EVERY_HOURS}


@dataclass
class UserPreferences:
    """GUI-surfaceable cadence preferences.

    Hand-edited corruption degrades to defaults rather than crashing —
    same UX policy as HeartbeatConfig and PersonaConfig.
    """

    dream_every_hours: float = DEFAULT_DREAM_EVERY_HOURS

    @classmethod
    def _parse_data(cls, data: object) -> UserPreferences:
        """Build instance from already-parsed JSON data (dict expected)."""
        if not isinstance(data, dict):
            return cls()
        try:
            return cls(
                dream_every_hours=float(data.get("dream_every_hours", DEFAULT_DREAM_EVERY_HOURS)),
            )
        except (TypeError, ValueError):
            return cls()

    @classmethod
    def load_with_anomaly(
        cls, path: Path, *, dry_reads: DryRunReads | None = None, persona_dir: Path | None = None
    ) -> tuple[UserPreferences, BrainAnomaly | None]:
        """Load with self-healing from .bak rotation if corrupt.

        Returns (instance, anomaly_or_None). Missing file → defaults, no anomaly.
        Corrupt file → restore from .bak1/.bak2/.bak3 or reset (kept under damaged_files/ of ``persona_dir``).
        With ``dry_reads`` (a ``--dry-run`` command's collector) nothing is repaired: the read walks and records a damaged file.
        """
        res = read_json_result(
            path, default=_default_user_preferences_dict, recover=Recovery.HEAL, dry_reads=dry_reads, persona_dir=persona_dir
        )
        return cls._parse_data(res.data), res.anomaly

    @classmethod
    def load(cls, path: Path, *, dry_reads: DryRunReads | None = None, persona_dir: Path | None = None) -> UserPreferences:
        instance, anomaly = cls.load_with_anomaly(path, dry_reads=dry_reads, persona_dir=persona_dir)
        if anomaly is not None:
            logger.warning(
                "UserPreferences anomaly detected: %s action=%s file=%s",
                anomaly.kind,
                anomaly.action,
                anomaly.file,
            )
        return instance

    def save(self, path: Path, *, persona_dir: Path | None = None) -> None:
        """Atomic save via .bak rotation (write_json)."""
        from brain.health.adaptive import compute_treatment

        payload = {"dream_every_hours": self.dream_every_hours}
        treatment = compute_treatment(path.parent, path.name)
        write_json(
            path, payload, backups=treatment.backup_count, verify=treatment.verify_after_write, persona_dir=persona_dir
        )


def read_raw_keys(path: Path, *, dry_reads: DryRunReads | None = None, persona_dir: Path | None = None) -> set[str]:
    """Return the set of keys explicitly present in user_preferences.json.

    Used by HeartbeatConfig.load to distinguish "file omits this field, fall
    back to heartbeat_config.json" from "file sets this field to its default
    value, override heartbeat_config.json". Returns empty set for a missing or unreadable file,
    corrupt JSON or a non-object payload. With ``dry_reads`` (a ``--dry-run`` command's collector) the read is the read-only walk:
    a damaged file is recorded in the collector (a later load of the same file by ``UserPreferences.load`` supplies the repair
    a yes makes) and the keys of the copy the walk read are returned; a file that cannot be read is the empty set there too.
    """
    # DEFAULT (#838 B60): a file that cannot be read is the empty set, as a missing one, so the heartbeat's tick and `nell research`
    # go on; the same holds for a fault met while a damaged file is repaired. The fault is reported as any unreadable file, and
    # nothing is written over the file.
    # Accepted edge (P4): a fault that begins between this read and UserPreferences.load's of the same file raises: one tick is lost.
    return set(
        read_json(path, default=dict, recover=Recovery.DEFAULT, expect=dict, dry_reads=dry_reads, persona_dir=persona_dir).keys()
    )
