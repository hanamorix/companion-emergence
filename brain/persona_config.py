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
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING

from brain.health.entries import Parts, Value
from brain.health.json_io import JsonRead, Recovery, read_json_result, write_json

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
# the set is a damaged setting, repaired by the read (from a backup, else
# the default), rather than a runtime crash at bridge startup or in a
# heartbeat. Keep these in sync with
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
        "last_main_number": 0,
    }


# One converter per setting (#838 3.13, 3.16): it is both what `_parse_data` uses and the check of that one entry. None, or a blank
# where the loader reads blank as "not set", gives the default; a value the loader could not use raises ValueError.
def _known(known: frozenset[str], default: str) -> Callable[[object], str]:
    def convert(raw: object) -> str:
        if raw is None or raw == "":
            return default
        if isinstance(raw, str) and raw in known:
            return raw
        raise ValueError(f"unknown value {raw!r}")

    return convert


def _audit_level(raw: object) -> str:
    if raw is None or raw == "":
        return DEFAULT_MCP_AUDIT_LOG_LEVEL
    level = raw.strip().lower() if isinstance(raw, str) else ""
    if level in {"off", "metadata"}:  # retired names (#1074)
        return "minimal"
    if level not in {"minimal", "redacted", "full"}:
        raise ValueError(f"unknown audit level {raw!r}")
    return level


def _optional_text(raw: object) -> str | None:
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return None
    if not isinstance(raw, str):
        raise ValueError(f"not a text: {raw!r}")
    return raw


def _user_name(raw: object) -> str | None:
    name = _optional_text(raw)
    return None if name is None else name.strip()


def _pronouns(raw: object) -> dict | None:
    if raw is None or raw == "":
        return None
    if not isinstance(raw, dict):
        raise ValueError(f"not a pronoun set: {raw!r}")
    return raw


def _main_number(raw: object) -> int:
    if raw is None:
        return 0
    if type(raw) is int and raw >= 0:  # type(): `true` is an int too
        return raw
    raise ValueError(f"not a number of main: {raw!r}")


_SETTINGS: dict[str, Callable[[object], object]] = {
    "provider": _known(KNOWN_PROVIDERS, DEFAULT_PROVIDER),
    "searcher": _known(KNOWN_SEARCHERS, DEFAULT_SEARCHER),
    "mcp_audit_log_level": _audit_level,
    "user_name": _user_name,
    "last_opened_at": _optional_text,
    "user_pronouns": _pronouns,
    "notes_enabled": bool,
    "notes_folder": _optional_text,
    "kindled_link_enabled": bool,
    "kindled_relay_url": _optional_text,
    "last_main_number": _main_number,
}


def _entries() -> Parts:
    """The entries of persona_config.json: each setting. The first version of the app wrote only ``provider`` and ``searcher``, so
    only those count as damage by being absent with no backup. Those two are put back from a backup; any other one that is removed
    takes its standard value. The legacy model keys are not settings: they are carried."""
    defaults = _default_persona_config_dict()
    parts = {}
    for name, convert in _SETTINGS.items():
        written = {
            "notes_enabled": (bool,), "kindled_link_enabled": (bool,), "user_pronouns": (dict,), "last_main_number": (int,)
        }.get(name, (str,))
        first = name in ("provider", "searcher")
        value = partial(defaults.get, name)
        parts[name] = Value(
            convert, default=value if first else None, always=first, written=written, standard=None if first else value
        )
    return Parts(parts)


_ENTRIES = _entries()


def read_persona_config(
    path: Path,
    *,
    dry_reads: DryRunReads | None = None,
    persona_dir: Path | None = None,
) -> JsonRead:
    """The one read of a persona's persona_config.json: a damaged one is repaired setting by setting."""
    return read_json_result(
        path,
        default=_default_persona_config_dict,
        recover=Recovery.HEAL,
        entries=_ENTRIES,
        dry_reads=dry_reads,
        persona_dir=persona_dir,
    )


@dataclass
class PersonaConfig:
    """Per-persona routing config (currently provider + searcher). The model is NOT here: which model runs a job
    is an install-wide setting in the tunables file (``brain.bridge.model_tier``).

    Future fields (face, body, voice presets) will land here too — the
    file is the persona's "who am I" surface, separate from the heartbeat's
    internal calibration. A hand-edited value of the wrong type is
    repaired by the read rather than crashing the CLI.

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
    user_pronouns: dict | None = None  # expanded PronounSet dict; None → they/them at use-time
    notes_enabled: bool = False
    notes_folder: str | None = None  # resolved cross-platform path, set on enable
    kindled_link_enabled: bool = False
    kindled_relay_url: str | None = None  # relay where this Kindled's mailbox lives; None = not wired
    # Main's number (#594) of the code that last ran on this folder. 0: from before this existed.
    last_main_number: int = 0
    # PERMANENT backward compatibility (an install can upgrade from any earlier version, now or later): the raw values
    # of the retired per-persona model keys (`model`, `tier_models`, `derived_unavailable`) exactly as the file holds
    # them, never interpreted. `save()` rebuilds the file from this dataclass, and the bridge's first config touch is
    # a load -> save, so without this field a saved model would be erased before `brain.model_migration` reads it.
    # Re-emitted by `save()` while non-empty; the migration removes the keys from the file once it has dealt with them.
    legacy_model_settings: dict = field(default_factory=dict)
    extra: tuple[tuple[str, object], ...] = ()  # the other settings this app does not know, written back as read (#838 3.13)

    def touch_last_opened(self) -> None:
        """Set last_opened_at to current UTC time, ISO8601 with Z suffix."""
        self.last_opened_at = datetime.now(UTC).isoformat().replace("+00:00", "Z")

    @classmethod
    def _parse_data(cls, data: dict) -> PersonaConfig:
        """Build instance from a document the read has checked (every setting passes its converter)."""
        params = {name: convert(data.get(name)) for name, convert in _SETTINGS.items()}
        return cls(
            **params,
            legacy_model_settings={k: data[k] for k in LEGACY_MODEL_KEYS if k in data},
            extra=tuple((k, v) for k, v in data.items() if k not in _SETTINGS and k not in LEGACY_MODEL_KEYS),
        )

    @classmethod
    def load_with_anomaly(
        cls, path: Path, *, dry_reads: DryRunReads | None = None, persona_dir: Path | None = None
    ) -> tuple[PersonaConfig, BrainAnomaly | None]:
        """Load with self-healing from .bak rotation if corrupt.

        Returns (instance, anomaly_or_None). Missing file → defaults, no anomaly.
        Damaged file (a wrong setting included) → repaired setting by setting (kept under damaged_files/ of ``persona_dir``).
        With ``dry_reads`` (a ``--dry-run`` command's collector) nothing is written or repaired: a damaged file is read from its
        backups and recorded in the collector; the anomaly is None.
        """
        res = read_persona_config(path, dry_reads=dry_reads, persona_dir=persona_dir)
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
            **dict(self.extra),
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
            "last_main_number": self.last_main_number,
        }
        payload.update(self.legacy_model_settings)  # permanent pass-through, see the field's comment
        treatment = compute_treatment(path.parent, path.name)
        write_json(
            path, payload, backups=treatment.backup_count, verify=treatment.verify_after_write, persona_dir=persona_dir
        )

