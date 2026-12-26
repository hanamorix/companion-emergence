"""brain.creative.dna — load/save creative_dna with default fallback.

Per spec §3.1: creative_dna is the brain's evolved writing voice (active /
emerging / fading + influences/avoid). Distinct from voice.md, which is the
authored static persona.

This module owns the file I/O. The crystallizer
(brain/growth/crystallizers/creative_dna.py) is the only auto-evolution
caller. Migration imports from OG via brain/migrator/og_journal_dna.py.

Atomic writes via write_json; reads via read_json_result (HEAL) so corruption
falls back to .bak rotation; if all backups corrupt, framework default
applies (per spec §3.2).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from brain.health import question_notice
from brain.health.adaptive import compute_treatment
from brain.health.entries import Items, Parts, Value
from brain.health.json_io import Recovery, read_json, read_json_result, write_json

logger = logging.getLogger(__name__)

CREATIVE_DNA_FILENAME = "creative_dna.json"
_DEFAULT_PATH = Path(__file__).parent / "default_creative_dna.json"


def _default_factory() -> dict[str, Any]:
    """Return the framework-shipped default. Read from the bundled JSON file."""
    return read_json(_DEFAULT_PATH, recover=Recovery.RAISE)  # json-io: ok -- 3.12 (a bundled file: absent or corrupt is an install bug)


def check_text(value: object) -> None:
    """One item of ``strengths``, ``influences`` or ``avoid``: a non-empty text."""
    if not (isinstance(value, str) and value):
        raise ValueError(f"creative style: not text: {value!r}")


def check_tendency(value: dict) -> None:
    """One tendency: what its readers use and its writers always write (#838 3.16)."""
    name = value.get("name")
    if not (isinstance(name, str) and name and isinstance(value.get("reasoning"), str)):
        raise ValueError("creative style: each tendency needs a name and a reason, both as text")


def _check_version(value: object) -> None:
    if type(value) not in (int, float):
        raise ValueError(f"creative style: the version must be a number, got {value!r}")


def _check_core_voice(value: object) -> None:
    if not isinstance(value, str):
        raise ValueError("creative style: the core voice must be text")


def _texts() -> Items:
    return Items(check_text, name=str, item=str)


# The entries of creative_dna.json (#838 3.13, 3.16). Every read of the file goes through `load_creative_dna`, which passes this.
_ENTRIES = Parts(
    {
        "version": Value(_check_version, default=lambda: 1, written=(int, float)),
        "core_voice": Value(_check_core_voice, default=lambda: "", written=(str,)),
        "strengths": _texts(),
        "tendencies": Parts(
            {
                bucket: Items(check_tendency, name=lambda raw: raw["name"], kind="tendency")
                for bucket in ("active", "emerging", "fading")
            }
        ),
        "influences": _texts(),
        "avoid": _texts(),
    }
)


def _validate_schema(data: object) -> None:
    """The writer's guard: ``save_creative_dna`` refuses a document that lacks a part. Raises ValueError."""
    if not isinstance(data, dict):
        raise ValueError("creative_dna must be a dict")
    required_keys = {"version", "core_voice", "strengths", "tendencies", "influences", "avoid"}
    missing = required_keys - data.keys()
    if missing:
        raise ValueError(f"creative_dna missing keys: {missing}")
    tendencies = data.get("tendencies", {})
    if not isinstance(tendencies, dict):
        raise ValueError("creative_dna.tendencies must be a dict")
    for bucket in ("active", "emerging", "fading"):
        if bucket not in tendencies:
            raise ValueError(f"creative_dna.tendencies missing bucket: {bucket}")
        if not isinstance(tendencies[bucket], list):
            raise ValueError(f"creative_dna.tendencies.{bucket} must be a list")


def load_creative_dna(persona_dir: Path) -> dict[str, Any]:
    """Load creative_dna.json. Falls back to framework default if missing/corrupt.

    On first-call (file missing), the default is COPIED to the persona dir so
    subsequent reads are stable. Per spec §5.7: brand-new personas grow into
    their style from this default; first crystallizer tick populates active/
    emerging from observed patterns.
    """
    path = persona_dir / CREATIVE_DNA_FILENAME

    if not path.exists():
        # Seed the persona dir with the default. Never bypass the heal
        # for live usage — but on first-creation it's a clean copy.
        default = _default_factory()
        if not question_notice.link_gone(path, persona_dir):  # B75: in memory only at a link whose target is gone
            save_creative_dna(persona_dir, default)
        return default

    _res = read_json_result(
        path, default=_default_factory, recover=Recovery.HEAL, entries=_ENTRIES, persona_dir=persona_dir
    )
    data, anomaly = _res.data, _res.anomaly
    if anomaly is not None:
        logger.warning(
            "creative_dna at %s anomaly %s (action=%s); using recovered/default",
            path,
            anomaly.kind,
            anomaly.action,
        )
    return data


def save_creative_dna(persona_dir: Path, data: dict[str, Any]) -> None:
    """Atomic write with .bak rotation. Validates schema before writing."""
    _validate_schema(data)
    path = persona_dir / CREATIVE_DNA_FILENAME
    try:
        treatment = compute_treatment(persona_dir, CREATIVE_DNA_FILENAME)
        backup_count = treatment.backup_count
    except Exception:  # noqa: BLE001
        backup_count = 3
    write_json(path, data, backups=backup_count, persona_dir=persona_dir)
