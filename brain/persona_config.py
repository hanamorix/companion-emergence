"""Per-persona configuration — provider + searcher routing.

Lives at `{persona_dir}/persona_config.json`. The brain owns these choices:
the user surfaces in the GUI are name / cadence / face-body / generated
documents, *not* "which LLM". The framework picks `claude-cli` + `ddgs` as
sensible defaults; a persona's owner (developer, or future GUI tooling)
can override them in this file. CLI `--provider` / `--searcher` flags are
developer overrides only — they don't get written back to the file.

The principle behind this split came from the 2026-04-25 principle-alignment
audit (PR-B), which was never committed and is lost (#797).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING

from brain.health.json_io import Recovery, read_json_result, write_json

if TYPE_CHECKING:
    from brain.health.anomaly import BrainAnomaly
    from brain.health.json_io import DryRunReads

DEFAULT_PROVIDER = "claude-cli"
DEFAULT_SEARCHER = "ddgs"
DEFAULT_MCP_AUDIT_LOG_LEVEL = "redacted"
# The hosted Kindled-link relay (free CF Worker, Phase 1). NOT wired into
# PersonaConfig.load — kindled_relay_url stays None until a peer connect adopts
# a relay (Phase 2), so an un-connected persona is dormant. Used only at
# connect-code generation (default when no relay configured) + adopted at connect.
DEFAULT_KINDLED_RELAY_URL = "https://kindled-relay.kindledrelay.workers.dev"

# Allowlists for hand-edited or migrated config files. A value outside
# the set degrades to the default with a json_io HEAL anomaly logged
# rather than letting an invalid choice surface as a runtime crash at
# bridge startup or in a heartbeat. Keep these in sync with
# brain/bridge/provider.py:get_provider and brain/search/factory.py.
KNOWN_PROVIDERS = frozenset({"claude-cli", "ollama", "fake"})
KNOWN_SEARCHERS = frozenset({"ddgs", "noop"})
# The retired per-persona model keys (see ``PersonaConfig.legacy_model_settings`` and ``brain.model_migration``).
LEGACY_MODEL_KEYS = ("model", "tier_models", "derived_unavailable")

logger = logging.getLogger(__name__)


def _default_persona_config_dict() -> dict:
    return {
        "provider": DEFAULT_PROVIDER,
        "searcher": DEFAULT_SEARCHER,
        "mcp_audit_log_level": DEFAULT_MCP_AUDIT_LOG_LEVEL,
        "user_name": None,
        "user_pronouns": None,
        "notes_enabled": False,
        "notes_folder": None,
        "kindled_link_enabled": False,
        "kindled_relay_url": None,
    }


@dataclass
class PersonaConfig:
    """Per-persona routing config (currently provider + searcher). The model is NOT here: which model runs a job
    is an install-wide setting in the tunables file (``brain.bridge.model_tier``).

    Future fields (face, body, voice presets) will land here too — the
    file is the persona's "who am I" surface, separate from the heartbeat's
    internal calibration. Hand-edited config with wrong-type values
    degrades to defaults rather than crashing the CLI.

    user_name: name the persona's user/owner goes by in conversation.
    Used to disambiguate transcript extraction so the LLM doesn't
    conflate the user with historical figures referenced in soul
    crystallizations or memory context (Bug A from the 2026-05-05
    audit-3: extracted memories attributed Hana's actions to Jordan
    because both names appeared in the transcript via assistant
    references). When None, the extractor falls back to the legacy
    "user:" / "assistant:" labels — backward-compatible for forkers
    who haven't set the field yet.
    """

    provider: str = DEFAULT_PROVIDER
    searcher: str = DEFAULT_SEARCHER
    mcp_audit_log_level: str = DEFAULT_MCP_AUDIT_LOG_LEVEL
    user_name: str | None = None
    last_opened_at: str | None = None  # ISO8601 with Z suffix; written by bridge on startup
    user_pronouns: dict | None = None  # expanded PronounSet dict; None → she/her at use-time
    notes_enabled: bool = False
    notes_folder: str | None = None  # resolved cross-platform path, set on enable
    kindled_link_enabled: bool = False
    kindled_relay_url: str | None = None  # relay where this Kindled's mailbox lives; None = not wired
    # PERMANENT backward compatibility (an install can upgrade from any earlier version, now or later): the raw values
    # of the retired per-persona model keys (`model`, `tier_models`, `derived_unavailable`) exactly as the file holds
    # them, never interpreted. `save()` rebuilds the file from this dataclass, and the bridge's first config touch is
    # a load -> save, so without this field a saved model would be erased before `brain.model_migration` reads it.
    # Re-emitted by `save()` while non-empty; the migration removes the keys from the file once it has dealt with them.
    legacy_model_settings: dict = field(default_factory=dict)

    def touch_last_opened(self) -> None:
        """Set last_opened_at to current UTC time, ISO8601 with Z suffix."""
        self.last_opened_at = datetime.now(UTC).isoformat().replace("+00:00", "Z")

    @classmethod
    def _parse_data(cls, data: object) -> PersonaConfig:
        """Build instance from already-parsed JSON data (dict expected)."""
        if not isinstance(data, dict):
            return cls()
        provider_raw = data.get("provider", DEFAULT_PROVIDER)
        searcher_raw = data.get("searcher", DEFAULT_SEARCHER)
        audit_raw = data.get("mcp_audit_log_level", DEFAULT_MCP_AUDIT_LOG_LEVEL)
        user_name_raw = data.get("user_name")
        provider_str = (
            provider_raw if isinstance(provider_raw, str) and provider_raw else DEFAULT_PROVIDER
        )
        provider = provider_str if provider_str in KNOWN_PROVIDERS else DEFAULT_PROVIDER
        if provider != provider_str:
            logger.warning(
                "PersonaConfig: unknown provider %r — falling back to %r",
                provider_str,
                DEFAULT_PROVIDER,
            )
        searcher_str = (
            searcher_raw if isinstance(searcher_raw, str) and searcher_raw else DEFAULT_SEARCHER
        )
        searcher = searcher_str if searcher_str in KNOWN_SEARCHERS else DEFAULT_SEARCHER
        if searcher != searcher_str:
            logger.warning(
                "PersonaConfig: unknown searcher %r — falling back to %r",
                searcher_str,
                DEFAULT_SEARCHER,
            )
        audit_level = audit_raw.strip().lower() if isinstance(audit_raw, str) else ""
        if audit_level not in {"off", "metadata", "redacted", "full"}:
            audit_level = DEFAULT_MCP_AUDIT_LOG_LEVEL
        user_name = (
            user_name_raw.strip()
            if isinstance(user_name_raw, str) and user_name_raw.strip()
            else None
        )
        user_pronouns_raw = data.get("user_pronouns")
        user_pronouns = user_pronouns_raw if isinstance(user_pronouns_raw, dict) else None
        notes_enabled = bool(data.get("notes_enabled", False))
        kindled_link_enabled = bool(data.get("kindled_link_enabled", False))
        notes_folder_raw = data.get("notes_folder")
        notes_folder = (
            notes_folder_raw if isinstance(notes_folder_raw, str) and notes_folder_raw else None
        )
        kindled_relay_url_raw = data.get("kindled_relay_url")
        kindled_relay_url = (
            kindled_relay_url_raw
            if isinstance(kindled_relay_url_raw, str) and kindled_relay_url_raw.strip()
            else None
        )
        legacy_model_settings = {k: data[k] for k in LEGACY_MODEL_KEYS if k in data}
        last_opened_at_raw = data.get("last_opened_at")
        last_opened_at = (
            last_opened_at_raw
            if isinstance(last_opened_at_raw, str) and last_opened_at_raw.strip()
            else None
        )
        return cls(
            provider=provider,
            searcher=searcher,
            mcp_audit_log_level=audit_level,
            user_name=user_name,
            last_opened_at=last_opened_at,
            user_pronouns=user_pronouns,
            notes_enabled=notes_enabled,
            notes_folder=notes_folder,
            kindled_link_enabled=kindled_link_enabled,
            kindled_relay_url=kindled_relay_url,
            legacy_model_settings=legacy_model_settings,
        )

    @classmethod
    def load_with_anomaly(
        cls, path: Path, *, dry_reads: DryRunReads | None = None, persona_dir: Path | None = None
    ) -> tuple[PersonaConfig, BrainAnomaly | None]:
        """Load with self-healing from .bak rotation if corrupt.

        Returns (instance, anomaly_or_None). Missing file → defaults, no anomaly.
        Corrupt file → restore from .bak1/.bak2/.bak3 or reset (kept under damaged_files/ of ``persona_dir``).
        With ``dry_reads`` (a ``--dry-run`` command's collector) nothing is repaired: the read walks the file and its backups and
        records a damaged file in the collector; the anomaly is None.
        """
        res = read_json_result(
            path, default=_default_persona_config_dict, recover=Recovery.HEAL, dry_reads=dry_reads, persona_dir=persona_dir
        )
        return cls._parse_data(res.data), res.anomaly

    @classmethod
    def load(cls, path: Path, *, dry_reads: DryRunReads | None = None, persona_dir: Path | None = None) -> PersonaConfig:
        instance, anomaly = cls.load_with_anomaly(path, dry_reads=dry_reads, persona_dir=persona_dir)
        if anomaly is not None:
            logger.warning(
                "PersonaConfig anomaly detected: %s action=%s file=%s",
                anomaly.kind,
                anomaly.action,
                anomaly.file,
            )
        return instance

    def save(self, path: Path, *, persona_dir: Path | None = None) -> None:
        """Atomic save via .bak rotation (write_json)."""
        from brain.health.adaptive import compute_treatment

        payload = {
            "provider": self.provider,
            "searcher": self.searcher,
            "mcp_audit_log_level": self.mcp_audit_log_level,
            "user_name": self.user_name,
            "last_opened_at": self.last_opened_at,
            "user_pronouns": self.user_pronouns,
            "notes_enabled": self.notes_enabled,
            "notes_folder": self.notes_folder,
            "kindled_link_enabled": self.kindled_link_enabled,
            "kindled_relay_url": self.kindled_relay_url,
        }
        payload.update(self.legacy_model_settings)  # permanent pass-through, see the field's comment
        treatment = compute_treatment(path.parent, path.name)
        write_json(
            path, payload, backups=treatment.backup_count, verify=treatment.verify_after_write, persona_dir=persona_dir
        )

